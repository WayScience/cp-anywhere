"""MeasureImageQuality grayscale volumes against CellProfiler 4.2.8."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import load_pipeline

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/cppipe/image_quality"
ORACLE = json.loads((FIXTURES / "quality_volume.json").read_text())


@pytest.mark.parametrize("case", tuple(ORACLE))
def test_volume_quality_matches_cellprofiler(case: str) -> None:
    source = case if case in {"binary", "kapur"} else "DNA"
    pixels = np.load(FIXTURES / f"quality_volume.{source}.npy")
    mask = np.load(FIXTURES / "quality_volume.mask.npy")
    masks = (
        {"DNA": mask if case == "masked" else mask & False}
        if case in {"masked", "empty_mask"}
        else {}
    )
    if case == "kapur":
        masks = {"DNA": np.load(FIXTURES / "quality_volume.kapur_mask.npy")}
    pipe = load_pipeline(FIXTURES / "quality_volume.cppipe")
    result = pipe.run_detailed({"DNA": pixels}, scaling={"DNA": 4095}, masks=masks)
    assert result.measurements is not None
    columns = result.measurements.features["Image"]
    expected = ORACLE[case]
    assert columns.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_allclose(
            columns[name], value, rtol=1e-9, atol=1e-10, err_msg=name
        )
