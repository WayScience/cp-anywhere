"""Replay basic Distance Watershed captured from CellProfiler 4.2.8."""

import json
from pathlib import Path

import numpy as np
import pytest

import cp_anywhere as cp

DATA = Path(__file__).resolve().parents[2] / "crates/cp_anywhere/tests/data"
STEM = "watershed_distance_volume"
CASES = json.loads((DATA / f"{STEM}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: f"{c['name']}-{c['footprint']}-xy{c['downsample']}"
)
def test_volume_matches_cellprofiler(case: dict, tmp_path: Path) -> None:
    pixels = np.asarray(case["surface"], dtype=case["dtype"]).reshape(case["shape"])
    labels = np.asarray(case["labels"]).reshape(case["shape"])
    text = (DATA / f"{STEM}.cppipe").read_text(encoding="utf-8")
    np.testing.assert_array_equal(
        cp.distance_watershed(
            pixels, footprint=case["footprint"], downsample=case["downsample"]
        ),
        labels,
    )
    path = tmp_path / "distance.cppipe"
    path.write_text(
        text.replace("Footprint:8", f"Footprint:{case['footprint']}").replace(
            "Downsample:1", f"Downsample:{case['downsample']}"
        ),
        encoding="utf-8",
    )
    result = cp.load_pipeline(path).run_detailed({"Surface": pixels})
    pipeline_labels = np.asarray(case.get("pipeline_labels", case["labels"])).reshape(
        case["shape"]
    )
    np.testing.assert_array_equal(result.watershed["Cells"], pipeline_labels)
    assert result.measurements is not None
    assert result.measurements.features["Image"]["Count_Cells"] == case.get(
        "pipeline_count", case["count"]
    )


def test_downsample_is_rejected(tmp_path: Path) -> None:
    text = (DATA / f"{STEM}.cppipe").read_text(encoding="utf-8")
    path = tmp_path / "unsupported.cppipe"
    path.write_text(text.replace("Downsample:1", "Downsample:0"), encoding="utf-8")
    with pytest.raises(cp.CppipeError, match="positive downsample"):
        cp.load_pipeline(path)
    with pytest.raises(ValueError, match="positive downsample"):
        cp.distance_watershed(np.zeros((2, 2, 2)), downsample=0)
