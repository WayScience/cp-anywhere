"""Check what the masks of a cell dataset mean before scoring against them.

For a dataset folder built by ``build_cell_benchmark.py`` (``<field>.npz`` with
``nuclei_image``, ``cell_image``, ``ref_nuclei``, ``ref_cells`` and optionally
``cp_nuclei`` and ``cp_cells``), this reports for each mask set:

- whether the cell masks include the nuclei (share of nuclear pixels inside a cell);
- how nuclei and cells pair up (nuclei with no cell, cells with no or several
  nuclei, and whether the two label numberings agree);
- whether each stain image is brighter under its own mask than under the other
  mask, which confirms the channel assignment;
- the pixel shift (within 4) that gives each mask the best contrast on its stain.
  A shift that differs from field to field and averages near zero is annotation
  noise. A shift that is the same in every field means the masks are misaligned.

    uv run --no-sync python -m scripts.validation.check_cell_masks \\
        helacytonuc=~/.cache/cp-anywhere/cell-benchmark/helacytonuc
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MAX_SHIFT = 4


def contrast(image: np.ndarray, mask: np.ndarray, dy: int = 0, dx: int = 0) -> float:
    """Mean stain under the mask (shifted by ``dy``, ``dx``) minus outside it."""
    inside = np.roll(mask > 0, (dy, dx), (0, 1))
    if not inside.any() or inside.all():
        return 0.0
    return float(image[inside].mean() - image[~inside].mean())


def best_shift(image: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    span = range(-MAX_SHIFT, MAX_SHIFT + 1)
    return max((contrast(image, mask, dy, dx), (dy, dx)) for dy in span for dx in span)[
        1
    ]


def pair_up(nuclei: np.ndarray, cells: np.ndarray) -> dict[str, float]:
    """How each nucleus sits in the cell holding most of its pixels."""
    inside = nuclei > 0
    stride = int(cells.max()) + 1
    codes, counts = np.unique(
        nuclei[inside].astype(np.int64) * stride + cells[inside], return_counts=True
    )
    best: dict[int, tuple[int, int]] = {}
    for code, count in zip(codes.tolist(), counts.tolist(), strict=True):
        nucleus, cell = divmod(code, stride)
        if count > best.get(nucleus, (0, 0))[0]:
            best[nucleus] = (count, cell)
    homes = [cell for _, cell in best.values()]
    holders = Counter(cell for cell in homes if cell > 0)
    n_cells = int(np.unique(cells[cells > 0]).size)
    return {
        "nuclei": float(len(best)),
        "cells": float(n_cells),
        "nuclei_inside_cell_mask": float(
            (inside & (cells > 0)).sum() / max(inside.sum(), 1)
        ),
        "nuclei_without_cell": float(sum(cell == 0 for cell in homes)),
        "cells_without_nucleus": float(n_cells - len(holders)),
        "cells_with_several_nuclei": float(sum(v > 1 for v in holders.values())),
        "same_label": float(
            np.mean([nucleus == cell for nucleus, (_, cell) in best.items()])
            if best
            else 0.0
        ),
    }


def check(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    sets = {
        "human": ("ref_nuclei", "ref_cells"),
        "cellprofiler": ("cp_nuclei", "cp_cells"),
    }
    totals: dict[str, defaultdict[str, float]] = {
        name: defaultdict(float) for name in sets
    }
    shifts: dict[str, dict[str, Counter]] = {
        name: {"cells": Counter(), "nuclei": Counter()} for name in sets
    }
    contrasts: dict[str, list[tuple[float, float, float, float]]] = {
        n: [] for n in sets
    }
    present = set(sets)
    for item in manifest["fields"]:
        with np.load(folder / f"{item['id']}.npz") as data:
            for name, (nuclei_key, cells_key) in sets.items():
                if nuclei_key not in data.files:
                    present.discard(name)
                    continue
                nuclei, cells = data[nuclei_key], data[cells_key]
                for key, value in pair_up(nuclei, cells).items():
                    totals[name][key] += value
                totals[name]["fields"] += 1
                stain_nuclei, stain_cells = data["nuclei_image"], data["cell_image"]
                shifts[name]["cells"][best_shift(stain_cells, cells)] += 1
                shifts[name]["nuclei"][best_shift(stain_nuclei, nuclei)] += 1
                contrasts[name].append(
                    (
                        contrast(stain_nuclei, nuclei),
                        contrast(stain_nuclei, cells),
                        contrast(stain_cells, cells),
                        contrast(stain_cells, nuclei),
                    )
                )
    report = {}
    for name in sorted(present):
        total = totals[name]
        fields = total["fields"]
        mean = np.mean(contrasts[name], axis=0)
        offsets = np.array(
            [s for s, n in shifts[name]["cells"].items() for _ in range(n)]
        )
        report[name] = {
            "fields": int(fields),
            "nuclei": int(total["nuclei"]),
            "cells": int(total["cells"]),
            "nuclei_inside_cell_mask": total["nuclei_inside_cell_mask"] / fields,
            "nuclei_without_cell": int(total["nuclei_without_cell"]),
            "cells_without_nucleus": int(total["cells_without_nucleus"]),
            "cells_with_several_nuclei": int(total["cells_with_several_nuclei"]),
            "same_label": total["same_label"] / fields,
            "nuclei_stain_under_nuclei_mask": float(mean[0]),
            "nuclei_stain_under_cell_mask": float(mean[1]),
            "cell_stain_under_cell_mask": float(mean[2]),
            "cell_stain_under_nuclei_mask": float(mean[3]),
            "cell_mask_shift_most_common": [
                [list(s), n] for s, n in shifts[name]["cells"].most_common(3)
            ],
            "nuclei_mask_shift_most_common": [
                [list(s), n] for s, n in shifts[name]["nuclei"].most_common(3)
            ],
            "cell_mask_mean_shift": offsets.mean(axis=0).tolist()
            if offsets.size
            else None,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", nargs="+", metavar="NAME=DIR")
    args = parser.parse_args()
    for spec in args.dataset:
        name, _, folder = spec.partition("=")
        print(name)
        print(json.dumps(check(Path(folder).expanduser()), indent=1))


if __name__ == "__main__":
    main()
