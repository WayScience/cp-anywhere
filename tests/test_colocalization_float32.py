"""Float32 images through MeasureColocalization match real CellProfiler 4.2.8.

Images read from files are float32 and NumPy then keeps float32 sums,
variances and comparisons inside the module. The crops in
`fixtures/colocalization_float32/` are real BBBC007 fields; the expected
columns come from `scripts/reference/generate_colocalization_float32.py`.

The one column that cannot match is `Slope` over a whole image. CellProfiler
solves it with a float32 LAPACK routine whose single-precision rounding error
is about 1e-5 to 3e-3 relative on these crops. cp-anywhere solves it in
float64, so these tests compare it with the exact float64 solution instead.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cp_anywhere import measure_colocalization
from cp_anywhere.colocalization import FastCostesMode

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/colocalization_float32"
_CASES = json.loads((FIXTURES / "expected.json").read_text())["cases"]
_FAST_COSTES: dict[str, FastCostesMode] = {
    "Faster": "faster",
    "Fast": "fast",
    "Accurate": "accurate",
}
_WITH_IMAGES = {"Across entire image", "Both"}
_WITH_OBJECTS = {"Within objects", "Both"}
RTOL = 1e-9
ATOL = 1e-12
CELLPROFILER_SLOPE_RTOL = 5e-3


def _run(case: dict, *, float32: bool | None = None) -> tuple[dict, dict]:
    data = np.load(FIXTURES / f"{case['crop']}.npz")
    images = {name: data[name] for name in ("DNA", "Actin")}
    settings = case["settings"]
    common: dict[str, Any] = {
        "threshold_percent": settings["thr"],
        "fast_costes": _FAST_COSTES[settings["fast_costes"]],
        "do_corr_and_slope": settings["do_corr_and_slope"],
        "do_manders": settings["do_manders"],
        "do_rwc": settings["do_rwc"],
        "do_overlap": settings["do_overlap"],
        "do_costes": settings["do_costes"],
        "_float32": float32,
    }
    image_columns: dict = {}
    object_columns: dict = {}
    if settings["images_or_objects"] in _WITH_IMAGES:
        image_columns = measure_colocalization(images, **common).image
    if settings["images_or_objects"] in _WITH_OBJECTS:
        object_columns = measure_colocalization(
            images,
            objects=data["Nuclei"],
            wants_image_measurements=False,
            wants_object_measurements=True,
            **common,
        ).objects
    return image_columns, object_columns


def _close(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == pytest.approx(want, rel=RTOL, abs=ATOL)


def _exact_slope(case: dict) -> float:
    data = np.load(FIXTURES / f"{case['crop']}.npz")
    x = data["DNA"].astype(np.float64).ravel()
    y = data["Actin"].astype(np.float64).ravel()
    design = np.stack([x, np.ones_like(x)], axis=1)
    return float(np.linalg.lstsq(design, y, rcond=None)[0][0])


@pytest.mark.parametrize("name", sorted(_CASES))
def test_float32_columns_match_cellprofiler(name: str) -> None:
    case = _CASES[name]
    image_columns, object_columns = _run(case)
    expected = case["expected"]
    assert set(image_columns) == set(expected.get("Image", {}))
    for column, (want,) in expected.get("Image", {}).items():
        if column.startswith("Correlation_Slope"):
            assert image_columns[column] == pytest.approx(
                want, rel=CELLPROFILER_SLOPE_RTOL
            )
            assert image_columns[column] == pytest.approx(_exact_slope(case), rel=RTOL)
        else:
            assert _close(image_columns[column], want), (
                column,
                image_columns[column],
                want,
            )
    assert set(object_columns) == set(expected.get("Nuclei", {}))
    for column, values in expected.get("Nuclei", {}).items():
        assert len(object_columns[column]) == len(values)
        for got, want in zip(object_columns[column], values, strict=True):
            assert _close(got, want), (column, got, want)


def test_the_float64_path_does_not_match_these_images() -> None:
    """The fixtures must keep exercising the float32 rules."""
    case = _CASES["a9_p5/faster_both"]
    image_columns, _ = _run(case, float32=False)
    costes = "Correlation_Costes_Actin_DNA"
    assert not _close(image_columns[costes], case["expected"]["Image"][costes][0])
