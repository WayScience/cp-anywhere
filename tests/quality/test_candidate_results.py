"""The candidate tables keep every candidate and keep reference columns apart."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from cp_anywhere import autosegment
from scripts.validation import candidate_results as results

if TYPE_CHECKING:
    from pathlib import Path

_SIZE = 96
_CENTERS = ((24, 24), (24, 48), (70, 24), (70, 70))
_RANDOM = 2
_GRID = 7
_FIELDS = ("a1", "a2")


def _write_dataset(folder: Path) -> None:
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
        fields.append(
            {
                "id": name,
                "group": f"plate{number}",
                "condition": {"well": f"A0{number}"},
            }
        )
    (folder / "manifest.json").write_text(
        json.dumps({"fields": fields, "nuclear_diameter_px": 12.0}), encoding="utf-8"
    )


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pd.DataFrame]:
    folder = tmp_path_factory.mktemp("data")
    _write_dataset(folder)
    out = tmp_path_factory.mktemp("out")
    return results.run(
        "synthetic", folder, out, _RANDOM, 7, None, results.NUCLEI_SOURCES
    )


def test_every_table_is_written_and_every_candidate_kept(
    tables: dict[str, pd.DataFrame],
) -> None:
    assert set(tables) == {
        "image_measurements",
        "candidate_parameters",
        "candidate_metrics",
        "selected_candidates",
        "dataset_summary",
    }
    candidates = _GRID + _RANDOM
    assert len(tables["candidate_parameters"]) == candidates
    # fields x candidates x two nuclei sources x one reference
    assert len(tables["candidate_metrics"]) == len(_FIELDS) * candidates * 2
    assert bool(tables["candidate_parameters"].iloc[0]["is_baseline"])


def test_reference_columns_never_appear_in_the_inference_columns(
    tables: dict[str, pd.DataFrame],
) -> None:
    metrics = tables["candidate_metrics"]
    assert any(c.startswith(results.REFERENCE) for c in metrics.columns)
    allowed = results.inference_columns(metrics)
    assert not any(c.startswith(results.REFERENCE) for c in allowed)
    assert not any(c.startswith(results.RUN) for c in allowed)
    assert f"{results.FEATURE}current_score" in allowed
    images = tables["image_measurements"]
    assert not any(c.startswith(results.REFERENCE) for c in images.columns)
    assert "meta_well" in images.columns
    assert images["group_id"].tolist() == ["plate0", "plate1"]


def test_regret_is_measured_against_the_best_achievable_candidate(
    tables: dict[str, pd.DataFrame],
) -> None:
    summary = tables["dataset_summary"]
    oracle = summary[summary["rule"] == "oracle"]
    assert (oracle["regret_vs_oracle"].abs() < 1e-12).all()
    assert (summary["regret_vs_oracle"] >= -1e-12).all()
    assert {"baseline", "current_score", "proposed_score", "best_fixed"} <= set(
        summary["rule"]
    )


def test_reference_nuclei_are_used_as_given(tables: dict[str, pd.DataFrame]) -> None:
    metrics = tables["candidate_metrics"]
    assert set(metrics["nuclei_source"]) == {"predicted", "reference"}
    reference = metrics[metrics["nuclei_source"] == "reference"]
    assert (reference[f"{results.RUN}nuclei_seconds"] == 0).all()


def test_the_same_inputs_give_the_same_candidates_and_picks(
    tmp_path: Path, tables: dict[str, pd.DataFrame]
) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    _write_dataset(folder)
    again = results.run(
        "synthetic", folder, tmp_path / "out", _RANDOM, 7, None, results.NUCLEI_SOURCES
    )
    pd.testing.assert_frame_equal(
        again["candidate_parameters"], tables["candidate_parameters"]
    )
    pd.testing.assert_frame_equal(
        again["selected_candidates"], tables["selected_candidates"]
    )


def test_a_dataset_without_whole_cell_labels_gives_no_secondary_rows(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    _write_dataset(folder)
    for name in _FIELDS:
        with np.load(folder / f"{name}.npz") as data:
            kept = {k: data[k] for k in data.files if k != "ref_cells"}
        np.savez(folder / f"{name}.npz", **kept)
    out = results.run("synthetic", folder, tmp_path / "out", 0, 7, None, ("predicted",))
    assert out["candidate_metrics"].empty
    assert len(out["image_measurements"]) == len(_FIELDS)
    assert len(out["candidate_parameters"]) == _GRID


def test_a_failing_candidate_stays_visible_and_is_never_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = autosegment.ClassicalPipeline.run_from_nuclei

    def fail_distance_n(
        self: autosegment.ClassicalPipeline, primary: object, cell_image: object
    ) -> autosegment.SegmentationOutcome:
        if self.overrides.get("cells_method") == "distance_n":
            raise RuntimeError("distance_n broke")
        return original(self, primary, cell_image)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(
        autosegment.ClassicalPipeline, "run_from_nuclei", fail_distance_n
    )
    folder = tmp_path / "data"
    folder.mkdir()
    _write_dataset(folder)
    out = results.run("synthetic", folder, tmp_path / "out", 0, 7, None, ("reference",))
    metrics = out["candidate_metrics"]
    failed = metrics[metrics[f"{results.RUN}status"] == "error"]
    assert not failed.empty
    assert failed[f"{results.RUN}failure_reason"].str.contains("distance_n broke").all()
    broken = set(failed["candidate_id"])
    assert not set(out["selected_candidates"]["candidate_id"]) & broken
    assert len(metrics) == len(_FIELDS) * _GRID
