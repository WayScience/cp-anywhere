"""The nuclear and foreground tracks keep unavailable candidates and merge cleanly."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from scripts.validation import candidate_results as results
from scripts.validation import track_results as tracks

if TYPE_CHECKING:
    from pathlib import Path

_SIZE = 96
_CENTERS = ((24, 24), (24, 60), (70, 24), (70, 70))
_FIELDS = ("a1", "a2")
_RANDOM = 2


def _planes() -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.indices((_SIZE, _SIZE))
    distance = np.stack([np.hypot(rows - r, cols - c) for r, c in _CENTERS])
    nearest = distance.argmin(axis=0)
    nuclei = np.where(distance.min(axis=0) <= 6, nearest + 1, 0).astype(np.int32)
    cells = np.where(distance.min(axis=0) <= 14, nearest + 1, 0).astype(np.int32)
    return nuclei, cells


def _write(folder: Path, *, instances: bool) -> None:
    nuclei, cells = _planes()
    fields = []
    for number, name in enumerate(_FIELDS):
        rng = np.random.default_rng(number)
        arrays: dict[str, Any] = {
            "nuclei_image": (
                np.where(nuclei > 0, 0.8, 0.05) + rng.normal(0, 0.01, nuclei.shape)
            ).astype(np.float32),
            "cell_image": (
                np.where(cells > 0, 0.6, 0.05) + rng.normal(0, 0.01, cells.shape)
            ).astype(np.float32),
            "ref_cell_foreground": (cells > 0).astype(np.uint8),
        }
        if instances:
            arrays["ref_nuclei"] = nuclei
            arrays["ref_cells"] = cells
        else:
            arrays["ref_nuclei_foreground"] = (nuclei > 0).astype(np.uint8)
        np.savez(folder / f"{name}.npz", **arrays)
        fields.append(
            {
                "id": name,
                "group": f"g{number}",
                "condition": {"cell_count": len(_CENTERS)},
            }
        )
    (folder / "manifest.json").write_text(
        json.dumps({"fields": fields, "nuclear_diameter_px": 12.0}), encoding="utf-8"
    )


def _run(tmp_path: Path, *, instances: bool) -> dict[str, pd.DataFrame]:
    folder = tmp_path / "data"
    folder.mkdir()
    _write(folder, instances=instances)
    return tracks.run("synthetic", folder, tmp_path / "out", _RANDOM, 7, None)


def test_instance_reference_scores_nuclear_candidates_and_keeps_models(
    tmp_path: Path,
) -> None:
    metrics = _run(tmp_path, instances=True)["candidate_metrics"]
    nuclear = metrics[metrics["task"] == "nuclear"]
    assert set(nuclear[f"{results.REFERENCE}kind"]) == {"instance"}
    assert f"{results.REFERENCE}f1" in nuclear.columns
    unavailable = nuclear[nuclear[f"{results.RUN}status"] == "unavailable"]
    assert len(unavailable["candidate_id"].unique()) == len(tracks.PRETRAINED)
    assert unavailable[f"{results.RUN}failure_reason"].str.contains("Rebuild").all()
    assert (nuclear[nuclear[f"{results.RUN}status"] == "ok"]).shape[0] > 0


def test_a_binary_reference_gets_foreground_scores_and_a_count_error(
    tmp_path: Path,
) -> None:
    metrics = _run(tmp_path, instances=False)["candidate_metrics"]
    nuclear = metrics[(metrics["task"] == "nuclear")]
    assert set(nuclear[f"{results.REFERENCE}kind"]) == {"foreground"}
    assert f"{results.REFERENCE}f1" not in nuclear.columns
    ok = nuclear[nuclear[f"{results.RUN}status"] == "ok"]
    assert (ok[f"{results.REFERENCE}n_ref"] == len(_CENTERS)).all()
    assert ok[f"{results.REFERENCE}count_error"].notna().all()


def test_cell_foreground_is_its_own_task(tmp_path: Path) -> None:
    metrics = _run(tmp_path, instances=True)["candidate_metrics"]
    cells = metrics[metrics["task"] == "cell_foreground"]
    assert len(cells["candidate_id"].unique()) == len(
        results.secondary_candidates(0, 7)
    )
    assert set(cells[f"{results.REFERENCE}kind"]) == {"foreground"}


def test_oracle_regret_is_zero_and_the_others_are_not_negative(tmp_path: Path) -> None:
    summary = _run(tmp_path, instances=True)["dataset_summary"]
    nuclear = summary[summary["task"] == "nuclear"]
    assert set(nuclear["rule"]) == {"baseline", "best_fixed", "oracle"}
    assert (
        nuclear[nuclear["rule"] == "oracle"]["regret_vs_oracle"].abs() < 1e-12
    ).all()
    assert (nuclear["regret_vs_oracle"] >= -1e-12).all()


def test_tracks_merge_into_the_whole_cell_tables_without_duplicates(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    _write(folder, instances=True)
    out = tmp_path / "out"
    results.run("synthetic", folder, out, _RANDOM, 7, None, ("predicted",))
    again = None
    for _ in range(2):
        again = tracks.run("synthetic", folder, out, _RANDOM, 7, None)
    assert again is not None
    metrics = pd.read_parquet(out / "candidate_metrics.parquet")
    assert set(metrics["task"]) == {"secondary", "nuclear", "cell_foreground"}
    keys = ["task", "image_id", "candidate_id", "nuclei_source", "reference_name"]
    assert not metrics.duplicated(keys).any()
    images = pd.read_parquet(out / "image_measurements.parquet")
    assert images["image_id"].is_unique


@pytest.mark.parametrize("kind", ["instance", "foreground"])
def test_the_primary_metric_matches_the_reference_kind(kind: str) -> None:
    assert tracks.primary_metric(kind) == (
        f"{results.REFERENCE}f1" if kind == "instance" else f"{results.REFERENCE}dice"
    )
