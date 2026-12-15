"""3D marker Watershed labels from the real CellProfiler 4.2.8 module."""

import json
from pathlib import Path

import numpy as np
import pytest

import cp_anywhere as cp

ORACLE = (
    Path(__file__).resolve().parents[2]
    / "crates/cp_anywhere/tests/data/watershed_volume.json"
)


PIPELINE_CONNECTIVITY = 2
PIPELINE_COMPACTNESS = 0.25
CASES = json.loads(ORACLE.read_text(encoding="utf-8"))
PIPELINE_CASES = [
    case
    for case in CASES
    if case["connectivity"] == PIPELINE_CONNECTIVITY
    and case["compactness"] == PIPELINE_COMPACTNESS
    and case["watershed_line"]
    and case["mask"] is not None
]


@pytest.mark.parametrize("case", PIPELINE_CASES)
def test_pipeline_marker_watershed(case: dict) -> None:
    shape = case["shape"]
    images = {
        name: np.array(case[key], dtype=dtype).reshape(shape)
        for name, key, dtype in (
            ("Surface", "surface", np.float32),
            ("Seeds", "markers", np.uint32),
            ("Mask", "mask", np.bool_),
        )
    }
    result = cp.load_pipeline(ORACLE.with_suffix(".cppipe")).run_detailed(images)
    assert not result.skipped
    np.testing.assert_array_equal(
        result.watershed["Cells"], np.array(case["labels"]).reshape(shape)
    )
    assert result.measurements is not None
    assert result.measurements.features["Image"]["Count_Cells"] == case["count"]
    assert [
        entry.status for entry in cp.inspect_pipeline(ORACLE.with_suffix(".cppipe"))
    ] == ["supported", "supported"]
    for name, expected in (case["features"] | case["centers"]).items():
        np.testing.assert_allclose(
            result.measurements.features["Cells"][name],
            expected,
            atol=1e-7,
            rtol=1e-6,
            err_msg=name,
        )


@pytest.mark.parametrize("case", CASES)
def test_marker_watershed(case: dict) -> None:
    shape = case["shape"]
    mask = case["mask"]
    result = cp.marker_watershed(
        np.array(case["surface"]).reshape(shape),
        np.array(case["markers"]).reshape(shape),
        mask=None if mask is None else np.array(mask).reshape(shape),
        connectivity=case["connectivity"],
        compactness=case["compactness"],
        watershed_line=case["watershed_line"],
    )
    assert result.dtype == np.uint32
    np.testing.assert_array_equal(result, np.array(case["labels"]).reshape(shape))
    measurements = cp.measure(
        {"Surface": np.array(case["surface"]).reshape(shape)},
        {"Cells": result},
        image_id="volume",
        families=["object_intensity"],
    )
    actual = measurements.features["Cells"]
    assert actual.keys() == case["features"].keys()
    for name, expected in case["features"].items():
        np.testing.assert_allclose(
            actual[name], expected, atol=1e-7, rtol=1e-6, err_msg=name
        )
