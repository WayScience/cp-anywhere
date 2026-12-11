"""Score nuclei, whole-cell growth and the full chain as separate stages.

Each dataset is a folder of ``<field>.npz`` files with ``nuclei_image``,
``cell_image``, ``ref_nuclei`` and ``ref_cells`` (human labels), optionally
``cp_nuclei`` and ``cp_cells`` (CellProfiler output for the same images), plus a
``manifest.json`` (see ``build_cell_benchmark.py``). The stages are kept apart so
that an error in one cannot hide in another:

1. Nuclei: AutoSegment's nuclei against the human nuclei.
2. Cells from known nuclei: the human nuclei are held fixed and each whole-cell
   candidate grows cells from them. This isolates the whole-cell step.
   With CellProfiler's nuclei held fixed, the same candidates are also scored
   against CellProfiler's own cells, which shows how close each gets to the
   original secondary-object step.
3. End to end: AutoSegment's own nuclei, then each whole-cell candidate.

CellProfiler's published masks are scored the same way as a reference line. They
are one tool's output, not independent ground truth. Automatic candidate
selection is a fourth stage, run by ``cell_score_benchmark.py``.

    uv run --no-sync python -m scripts.validation.cell_stage_benchmark \\
        --dataset helacytonuc=~/.cache/cp-anywhere/cell-benchmark/helacytonuc \\
        --out stages.md

Scores are means over fields with a 95 percent bootstrap interval over fields.
Nothing here is fitted: every setting is fixed before the images are read.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cp_anywhere import autosegment
from cp_anywhere.segment import SegmentationResult, estimate_object_size_um
from cp_anywhere.segmentation_metrics import foreground_dice, instance_f1

METHODS = ("propagation", "watershed_gradient", "watershed_image", "distance_n")
# CellProfiler's own setting, and the AutoSegment default before the whole-cell
# log transform became the default. Kept fixed so past results stay comparable.
BASELINE = ("propagation", False)
BOOTSTRAPS = 2000
SEED = 0


def grid() -> list[tuple[str, dict]]:
    """The method grid, baseline first. ``distance_n`` ignores the log transform."""
    out = [
        (f"{BASELINE[0]}", {"cells_method": BASELINE[0], "cells_log_transform": False})
    ]
    for method in METHODS:
        for log in (False, True):
            if (method, log) == BASELINE or (method == "distance_n" and log):
                continue
            label = f"{method}, log" if log else method
            out.append((label, {"cells_method": method, "cells_log_transform": log}))
    return out


def linked_reference(nuclei: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Keep the reference cells that hold most of at least one reference nucleus.

    Manual nuclei and cells are numbered separately, so they are linked by
    overlap. A cell with no annotated nucleus cannot be found by any method that
    grows cells from nuclei, so it is dropped here and counted in the ceiling.
    """
    inside = nuclei > 0
    if not inside.any():
        return np.zeros_like(cells)
    pairs = nuclei[inside].astype(np.int64) * (int(cells.max()) + 1) + cells[inside]
    codes, counts = np.unique(pairs, return_counts=True)
    stride = int(cells.max()) + 1
    best: dict[int, tuple[int, int]] = {}
    for code, count in zip(codes.tolist(), counts.tolist(), strict=True):
        nucleus, cell = divmod(code, stride)
        if count > best.get(nucleus, (0, 0))[0]:
            best[nucleus] = (count, cell)
    kept = sorted({cell for _, cell in best.values() if cell > 0})
    return np.where(np.isin(cells, kept), cells, 0)


def interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and a 95 percent bootstrap interval over fields."""
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    means = data[rng.integers(0, data.size, size=(BOOTSTRAPS, data.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(data.mean()), float(low), float(high)


def fixed_primary(labels: np.ndarray) -> SegmentationResult:
    plane = labels.astype(np.uint32)
    return SegmentationResult(
        labels=plane,
        small_removed_labels=plane,
        unedited_labels=plane,
        object_count=int(np.unique(plane[plane > 0]).size),
        threshold=0.0,
    )


def _scores(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    return {
        "f1": instance_f1(predicted, reference),
        "f1_075": instance_f1(predicted, reference, iou_threshold=0.75),
        "dice": foreground_dice(predicted, reference),
        "objects": float(np.unique(predicted[predicted > 0]).size),
    }


def _summarize(rows: list[dict[str, float]]) -> dict[str, tuple[float, float, float]]:
    return {key: interval([row[key] for row in rows]) for key in rows[0]}


def load(folder: Path) -> list[dict[str, np.ndarray]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    fields = []
    for item in manifest["fields"]:
        with np.load(folder / f"{item['id']}.npz") as data:
            fields.append({key: data[key] for key in data.files})
    return fields


def evaluate(folder: Path) -> dict:
    fields = load(folder)
    has_cp = all("cp_cells" in field for field in fields)
    pipeline = autosegment.ClassicalPipeline()
    candidates = grid()
    stage1: dict[str, list[dict[str, float]]] = {
        "AutoSegment vs human": [],
        "CellProfiler vs human": [],
        "AutoSegment vs CellProfiler": [],
    }
    stage2: dict[str, list[dict[str, float]]] = {}
    stage2_cp: dict[str, list[dict[str, float]]] = {}
    stage3: dict[str, list[dict[str, float]]] = {}
    ceiling: list[float] = []
    for field in fields:
        human_nuclei = field["ref_nuclei"].astype(np.int64)
        human_cells = field["ref_cells"].astype(np.int64)
        linked = linked_reference(human_nuclei, human_cells)
        ceiling.append(
            np.unique(linked[linked > 0]).size
            / max(np.unique(human_cells[human_cells > 0]).size, 1)
        )
        diameter = estimate_object_size_um(field["nuclei_image"], 1.0)
        sized = replace(pipeline, typical_diameter_px=diameter)
        primary = sized.run_nuclei(field["nuclei_image"])
        stage1["AutoSegment vs human"].append(_scores(primary.labels, human_nuclei))
        if has_cp:
            cp_nuclei = field["cp_nuclei"].astype(np.int64)
            stage1["CellProfiler vs human"].append(_scores(cp_nuclei, human_nuclei))
            stage1["AutoSegment vs CellProfiler"].append(
                _scores(primary.labels, cp_nuclei)
            )
        known = fixed_primary(human_nuclei)
        known_cp = fixed_primary(cp_nuclei) if has_cp else None
        for label, setting in candidates:
            candidate = replace(pipeline, overrides=setting)
            from_known = candidate.run_from_nuclei(known, field["cell_image"]).cells
            from_auto = candidate.run_from_nuclei(primary, field["cell_image"]).cells
            if known_cp is not None:
                from_cp = candidate.run_from_nuclei(known_cp, field["cell_image"]).cells
                stage2_cp.setdefault(label, []).append(
                    _scores(from_cp, field["cp_cells"].astype(np.int64))
                )
            for stage, cells in ((stage2, from_known), (stage3, from_auto)):
                rows = stage.setdefault(label, [])
                row = {
                    f"{key} (all cells)": v
                    for key, v in _scores(cells, human_cells).items()
                }
                row.update(
                    {
                        f"{key} (cells with a nucleus)": v
                        for key, v in _scores(cells, linked).items()
                    }
                )
                if has_cp and stage is stage3:
                    row.update(
                        {
                            f"{key} (vs CellProfiler cells)": v
                            for key, v in _scores(
                                cells, field["cp_cells"].astype(np.int64)
                            ).items()
                        }
                    )
                rows.append(row)
        if has_cp:
            cp_cells = field["cp_cells"].astype(np.int64)
            row = {
                f"{key} (all cells)": v
                for key, v in _scores(cp_cells, human_cells).items()
            }
            row.update(
                {
                    f"{key} (cells with a nucleus)": v
                    for key, v in _scores(cp_cells, linked).items()
                }
            )
            stage2.setdefault("CellProfiler (its own nuclei)", []).append(row)
    return {
        "fields": len(fields),
        "has_cellprofiler": has_cp,
        "ceiling": interval(ceiling),
        "stage1": {name: _summarize(rows) for name, rows in stage1.items() if rows},
        "stage2": {name: _summarize(rows) for name, rows in stage2.items()},
        "stage2_cellprofiler": {
            name: _summarize(rows) for name, rows in stage2_cp.items()
        },
        "stage3": {name: _summarize(rows) for name, rows in stage3.items()},
    }


def _cell(value: tuple[float, float, float]) -> str:
    mean, low, high = value
    return f"{mean:.3f} ({low:.3f}-{high:.3f})"


def _table(rows: dict[str, dict], keys: list[tuple[str, str]]) -> list[str]:
    head = "| Candidate | " + " | ".join(title for title, _ in keys) + " |"
    lines = [head, "| --- |" + " ---: |" * len(keys)]
    for label, row in rows.items():
        cells = [_cell(row[key]) if key in row else "-" for _, key in keys]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def render(results: dict[str, dict]) -> str:
    lines = [
        "# Staged whole-cell benchmark",
        "",
        "Each score is a mean over fields with a 95 percent bootstrap interval over "
        "fields. F1 counts one-to-one matches at IoU 0.5 (and 0.75 where marked).",
    ]
    on_all = [
        ("F1, all cells", "f1 (all cells)"),
        ("Dice, all cells", "dice (all cells)"),
        ("F1, cells with a nucleus", "f1 (cells with a nucleus)"),
        ("Dice, cells with a nucleus", "dice (cells with a nucleus)"),
    ]
    for name, result in results.items():
        lines += [
            "",
            f"## {name}: {result['fields']} fields",
            "",
            "### Stage 1: nuclei",
            "",
            "| Comparison | F1 at IoU 0.5 | F1 at IoU 0.75 | Dice | "
            "Objects per field |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for label, row in result["stage1"].items():
            lines.append(
                f"| {label} | {_cell(row['f1'])} | {_cell(row['f1_075'])} | "
                f"{_cell(row['dice'])} | {row['objects'][0]:.1f} |"
            )
        lines += [
            "",
            "### Stage 2: cells grown from the human nuclei",
            "",
            "Share of reference cells that have an annotated nucleus: "
            f"{_cell(result['ceiling'])}. No method that grows cells from nuclei can "
            "find the others, so scores on all cells are capped by that share.",
            "",
            *_table(result["stage2"], on_all),
        ]
        if result["stage2_cellprofiler"]:
            lines += [
                "",
                "### Stage 2b: cells grown from CellProfiler's nuclei, against "
                "CellProfiler's cells",
                "",
                "How close each candidate gets to the original secondary-object step "
                "when both start from the same nuclei.",
                "",
                *_table(
                    result["stage2_cellprofiler"],
                    [("F1", "f1"), ("F1 at IoU 0.75", "f1_075"), ("Dice", "dice")],
                ),
            ]
        end = list(on_all)
        if result["has_cellprofiler"]:
            end.append(("F1 vs CellProfiler cells", "f1 (vs CellProfiler cells)"))
        lines += [
            "",
            "### Stage 3: end to end, from AutoSegment's own nuclei",
            "",
            *_table(result["stage3"], end),
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, default=Path("cell_stage_benchmark.md"))
    args = parser.parse_args()
    results = {}
    for spec in args.dataset:
        name, _, folder = spec.partition("=")
        results[name] = evaluate(Path(folder).expanduser())
        print(f"done {name}", flush=True)
    args.out.write_text(render(results), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(results, indent=1), encoding="utf-8"
    )
    print(render(results))


if __name__ == "__main__":
    main()
