"""The report lists every dataset, failures and unsupported tasks, and draws examples."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from scripts.validation import benchmark_report as report
from scripts.validation import candidate_results as results
from scripts.validation import track_results as tracks

if TYPE_CHECKING:
    from pathlib import Path

_SIZE = 96
_CENTERS = ((24, 24), (24, 60), (70, 24), (70, 70))
_FIELDS = ("a1", "a2", "a3")


def _write(folder: Path) -> None:
    rows, cols = np.indices((_SIZE, _SIZE))
    distance = np.stack([np.hypot(rows - r, cols - c) for r, c in _CENTERS])
    nearest = distance.argmin(axis=0)
    nuclei = np.where(distance.min(axis=0) <= 6, nearest + 1, 0).astype(np.int32)
    cells = np.where(distance.min(axis=0) <= 14, nearest + 1, 0).astype(np.int32)
    fields = []
    for number, name in enumerate(_FIELDS):
        rng = np.random.default_rng(number)
        np.savez(
            folder / f"{name}.npz",
            nuclei_image=(
                np.where(nuclei > 0, 0.8, 0.05) + rng.normal(0, 0.01, nuclei.shape)
            ).astype(np.float32),
            cell_image=(
                np.where(cells > 0, 0.6, 0.05) + rng.normal(0, 0.01, cells.shape)
            ).astype(np.float32),
            ref_nuclei=nuclei,
            ref_cells=cells,
        )
        fields.append({"id": name, "group": f"g{number}", "condition": {}})
    (folder / "manifest.json").write_text(
        json.dumps({"fields": fields, "nuclear_diameter_px": 12.0}), encoding="utf-8"
    )


def test_the_report_keeps_failures_unsupported_tasks_and_examples(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    _write(folder)
    out = tmp_path / "results" / "synthetic"
    results.run("synthetic", folder, out, 1, 7, None, ("predicted", "reference"))
    tracks.run("synthetic", folder, out, 1, 7, None)
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    path = report.build(
        tmp_path / "results", manifests, {"synthetic": folder}, tmp_path / "report"
    )
    text = path.read_text(encoding="utf-8")
    assert "# CP Anywhere benchmark report" in text
    assert "no manifest" in text  # a dataset without a manifest is listed, not dropped
    assert "## Candidate selection: current and proposed scores" in text
    assert "proposed_score" in text
    assert "unavailable" in text  # pretrained models missing from this build
    assert "pretrained stardist" in text
    pictures = list((tmp_path / "report" / "figures").glob("*.png"))
    assert pictures
    assert all(f"figures/{p.name}" in text for p in pictures)


def test_the_markdown_table_marks_missing_numbers_instead_of_zero() -> None:
    import pandas as pd

    frame = pd.DataFrame({"name": ["a", "b"], "score": [0.5, float("nan")]})
    table = report.markdown_table(frame)
    assert "| a | 0.500 |" in table
    assert "| b | - |" in table
