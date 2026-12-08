"""Compare experiment-wide threshold measurements with CellProfiler post_run."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import run_batch, summarize_batch_image_quality
from cp_anywhere import summarize_image_quality_thresholds as summarize

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/cppipe/image_quality"
ORACLE = json.loads((FIXTURES / "quality_summary.json").read_text())["cases"]
NONFINITE = {"NaN": math.nan, "+Infinity": math.inf, "-Infinity": -math.inf}


def _decode(value: float | dict[str, str]) -> float:
    return NONFINITE[value["nonfinite"]] if isinstance(value, dict) else value


@pytest.mark.parametrize("case", ORACLE)
def test_summary_matches_cellprofiler(case: str) -> None:
    oracle = ORACLE[case]
    result = summarize(
        {k: [_decode(v) for v in x] for k, x in oracle["columns"].items()}
    )
    assert result.keys() == oracle["experiment"].keys()
    for key, value in oracle["experiment"].items():
        np.testing.assert_allclose(
            result[key], _decode(value), rtol=0, atol=1e-14, err_msg=key
        )


@pytest.mark.parametrize("workers", [1, 2])
def test_summary_from_cppipe_batch(workers: int) -> None:
    channels = {
        name: np.load(FIXTURES / f"quality_thresholds.{name}.npy")
        for name in ("DNA", "Actin")
    }
    image_sets = {
        f"field-{index}": {
            name: pixels * np.float32(scale) for name, pixels in channels.items()
        }
        for index, scale in enumerate((0.5, 0.25, 1.0, 0.75))
    }
    results = run_batch(
        FIXTURES / "quality_thresholds_all.cppipe", image_sets, workers=workers
    )
    actual = summarize_batch_image_quality(results)
    expected = ORACLE["real_images"]["experiment"]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_allclose(
            actual[key], _decode(value), rtol=1e-9, atol=1e-10, err_msg=key
        )


def test_summary_reports_invalid_input_column() -> None:
    with pytest.raises(
        ValueError, match="not a per-image MeasureImageQuality threshold column"
    ):
        summarize({"ImageQuality_TotalIntensity_DNA": [0.5]})


def test_batch_without_measurements_has_no_summary() -> None:
    assert summarize_batch_image_quality([]) == {}
