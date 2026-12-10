"""Score whole-cell comparison rules on several datasets with reference masks.

Each dataset is a folder of ``<field>.npz`` files with ``nuclei_image``,
``cell_image`` and ``ref_cells`` arrays, plus a ``manifest.json`` that lists
``fields`` (``id``, ``group``) and, where the automatic size estimate fails,
``nuclear_diameter_px``. The script runs ``compare_cell_methods`` on a
grid of whole-cell methods plus random settings, then reports how well the
current search score and the proposed boundary score rank those candidates
against the reference, and what each would pick compared with the baseline.

    uv run --no-sync python -m scripts.validation.cell_score_benchmark \
        --dataset bbbc007=/data/bbbc007 --dataset rerx16=/data/rerx16 --out report.md

The reference masks are the ground truth for the check, not for tuning: the
score has fixed, equal weights and is never fitted to them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cp_anywhere import autosegment
from cp_anywhere.segment import estimate_object_size_um

METHODS = ("propagation", "watershed_gradient", "watershed_image", "distance_n")
SUBSETS = 300
SUBSET_SIZE = 6
HARM = 0.02
RANGES = {
    "cells_threshold_correction_factor": (0.7, 1.6),
    "cells_regularization_factor": (0.01, 0.2),
    "cells_distance_to_dilate": (5.0, 20.0),
}


def load(
    folder: Path, reference_key: str = "ref_cells", nuclei_key: str | None = None
) -> tuple[dict, dict, dict, dict | None]:
    """Images, reference cells, nuclear sizes and, if asked for, fixed nuclei."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    images, reference, sizes = {}, {}, {}
    nuclei: dict | None = {} if nuclei_key else None
    for item in manifest["fields"]:
        with np.load(folder / f"{item['id']}.npz") as data:
            images[item["id"]] = {
                "nuclei": data["nuclei_image"].astype(np.float32),
                "cells": data["cell_image"].astype(np.float32),
            }
            reference[item["id"]] = {"cells": data[reference_key].astype(np.int64)}
            if nuclei is not None:
                nuclei[item["id"]] = data[nuclei_key].astype(np.int64)
        sizes[item["id"]] = manifest.get("nuclear_diameter_px") or (
            estimate_object_size_um(images[item["id"]]["nuclei"], 1.0)
        )
    return images, reference, sizes, nuclei


def random_settings(count: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        setting = {
            "cells_method": str(rng.choice(METHODS)),
            "cells_log_transform": bool(rng.integers(2)),
        }
        setting.update({k: float(rng.uniform(*r)) for k, r in RANGES.items()})
        out.append(setting)
    return out


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        out[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    a, b = ranks(first), ranks(second)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _verdict_check(rows: tuple, f1: np.ndarray) -> dict[str, dict[str, float]]:
    """For each verdict, how the candidates it covers did on the reference."""
    out: dict[str, dict[str, float]] = {}
    for verdict in sorted({c.verdict for c in rows} - {"baseline"}):
        change = np.array(
            [f1[i] - f1[0] for i, c in enumerate(rows) if c.verdict == verdict]
        )
        out[verdict] = {
            "candidates": int(change.size),
            "mean_f1_change": float(change.mean()),
            "share_better": float(np.mean(change > HARM)),
            "share_worse": float(np.mean(change < -HARM)),
        }
    return out


def evaluate(
    name: str,
    folder: Path,
    extra: int,
    seed: int,
    reference_key: str = "ref_cells",
    nuclei_key: str | None = None,
) -> dict:
    images, reference, sizes, nuclei = load(folder, reference_key, nuclei_key)
    comparison = autosegment.compare_cell_methods(
        autosegment.ClassicalPipeline(),
        images,
        channels={"nuclei": "nuclei", "cells": "cells"},
        diameters=sizes,
        reference=reference,
        methods=METHODS,
        settings=random_settings(extra, seed),
        nuclei=nuclei,
    )
    rows = comparison.candidates
    stats = [c.reference for c in rows]
    if any(item is None for item in stats):
        raise ValueError(f"{name}: every field needs reference cells")
    f1 = np.array([item.f1 for item in stats if item is not None])
    dice = np.array([item.dice for item in stats if item is not None])
    current = np.array([c.current_score for c in rows])
    proposed = np.array(
        [np.nan if c.proposed_score is None else c.proposed_score for c in rows]
    )
    rng = np.random.default_rng(seed + 1)
    picks = {"current": [], "proposed": [], "oracle": []}
    for _ in range(SUBSETS):
        chosen = np.concatenate(
            [[0], rng.choice(np.arange(1, len(rows)), SUBSET_SIZE, replace=False)]
        )
        picks["current"].append(f1[chosen[int(np.argmax(current[chosen]))]] - f1[0])
        picks["proposed"].append(
            f1[chosen[int(np.nanargmax(proposed[chosen]))]] - f1[0]
        )
        picks["oracle"].append(f1[chosen].max() - f1[0])
    return {
        "dataset": name,
        "fields": comparison.fields,
        "candidates": len(rows),
        "reference_cells": sum(
            c.reference_cells for c in (stats[0].classes.values() if stats[0] else ())
        ),
        "baseline_f1": float(f1[0]),
        "best_f1": float(f1.max()),
        "rank_f1": {
            "current": spearman(current, f1),
            "proposed": spearman(proposed, f1),
        },
        "rank_dice": {
            "current": spearman(current, dice),
            "proposed": spearman(proposed, dice),
        },
        "pick_gain": {k: float(np.mean(v)) for k, v in picks.items()},
        "pick_harm": {k: float(np.mean(np.array(v) < -HARM)) for k, v in picks.items()},
        "verdicts": _verdict_check(rows, f1),
    }


def render(results: list[dict]) -> str:
    lines = [
        "# Whole-cell score benchmark",
        "",
        "Rank agreement is Spearman correlation between a score and the reference "
        "(1 is the same order). Pick gain is the mean F1 change when the score "
        f"picks among the baseline and {SUBSET_SIZE} random candidates; harm is the "
        f"share of draws that lose more than {HARM} F1.",
        "",
        "| Dataset | Fields | Candidates | Baseline F1 | Best F1 | F1 rank: current | "
        "F1 rank: proposed | Dice rank: current | Dice rank: proposed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['dataset']} | {r['fields']} | {r['candidates']} | "
            f"{r['baseline_f1']:.3f} | {r['best_f1']:.3f} | "
            f"{r['rank_f1']['current']:.2f} | {r['rank_f1']['proposed']:.2f} | "
            f"{r['rank_dice']['current']:.2f} | {r['rank_dice']['proposed']:.2f} |"
        )
    lines += [
        "",
        "| Dataset | Gain: current | Gain: proposed | Gain: oracle | Harm: current | "
        "Harm: proposed |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        g, h = r["pick_gain"], r["pick_harm"]
        lines.append(
            f"| {r['dataset']} | {g['current']:.3f} | {g['proposed']:.3f} | "
            f"{g['oracle']:.3f} | {h['current']:.2f} | {h['proposed']:.2f} |"
        )
    lines += [
        "",
        "Each verdict against the reference. The baseline is the first candidate. "
        f"Better and worse mean an F1 change beyond {HARM}.",
        "",
        "| Dataset | Verdict | Candidates | Mean F1 change | Share better | "
        "Share worse |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        for verdict, v in r["verdicts"].items():
            lines.append(
                f"| {r['dataset']} | {verdict} | {v['candidates']} | "
                f"{v['mean_f1_change']:+.3f} | {v['share_better']:.2f} | "
                f"{v['share_worse']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument(
        "--random", type=int, default=40, help="random settings per dataset"
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--reference",
        default="ref_cells",
        help="npz key of the reference cells (for example cp_cells)",
    )
    parser.add_argument(
        "--nuclei",
        default=None,
        help="npz key of nuclei to hold fixed (for example ref_nuclei); "
        "default: segment them",
    )
    parser.add_argument("--out", type=Path, default=Path("cell_score_benchmark.md"))
    args = parser.parse_args()
    results = []
    for spec in args.dataset:
        name, _, folder = spec.partition("=")
        results.append(
            evaluate(
                name, Path(folder), args.random, args.seed, args.reference, args.nuclei
            )
        )
        print(f"done {name}", flush=True)
    args.out.write_text(render(results), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(results, indent=1), encoding="utf-8"
    )
    print(render(results))


if __name__ == "__main__":
    main()
