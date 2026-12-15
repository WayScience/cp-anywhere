"""Replay CellProfiler 4.2.8's advanced 3D Watershed through .cppipe."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere.cppipe import CppipeError, load_pipeline

_FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "crates/cp_anywhere/tests/data/watershed_advanced_volume.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", _FIXTURE["cases"], ids=lambda case: case["name"])
def test_advanced_watershed_matches_cellprofiler(case: dict, tmp_path: Path) -> None:
    """Compare exact voxel labels, including the wrapped first basin."""
    dataset = _FIXTURE["datasets"][case["dataset"]]
    images = {
        name: np.asarray(dataset["images"][name], dtype=dtype).reshape(dataset["shape"])
        for name, dtype in (
            ("Surface", np.float32),
            ("Seeds", np.uint16),
            ("Mask", np.bool_),
            ("ReferenceFloat", np.float32),
            ("ReferenceUint16", np.uint16),
            ("ReferenceBool", np.bool_),
        )
        if name in dataset["images"]
    }
    path = tmp_path / "advanced.cppipe"
    path.write_text(case["pipeline"], encoding="utf-8")
    result = load_pipeline(path).run_detailed(images)
    np.testing.assert_array_equal(result.watershed["Cells"].ravel(), case["labels"])
    assert result.measurements is not None
    assert result.measurements.features["Image"]["Count_Cells"] == case["count"]


@pytest.mark.parametrize(
    ("original", "changed", "message"),
    [
        ("Declump method:Shape", "Declump method:Other", "Shape or Intensity"),
        ("Declump method:Shape", "Declump method:Intensity", "named reference image"),
        ("seed dilation:Cube,1", "seed dilation:Disk,1", "Ball, Cube or Octahedron"),
    ],
)
def test_unsupported_advanced_watershed_settings(
    original: str, changed: str, message: str, tmp_path: Path
) -> None:
    """Do not silently substitute Shape or a 3D footprint."""
    text = _FIXTURE["cases"][0]["pipeline"]
    assert original in text
    path = tmp_path / "unsupported.cppipe"
    path.write_text(text.replace(original, changed), encoding="utf-8")
    with pytest.raises(CppipeError, match=message):
        load_pipeline(path)


@pytest.mark.parametrize("missing", [True, False])
def test_intensity_watershed_requires_reference_on_surface_grid(
    missing: bool, tmp_path: Path
) -> None:
    case = next(
        c for c in _FIXTURE["cases"] if c["name"] == "touching/unsmoothed/intensity"
    )
    dataset = _FIXTURE["datasets"][case["dataset"]]
    shape = dataset["shape"]
    images = {
        name: np.asarray(dataset["images"][name], dtype=dtype).reshape(shape)
        for name, dtype in (
            ("Surface", np.float32),
            ("Seeds", np.uint16),
            ("Mask", np.bool_),
        )
    }
    if not missing:
        images["ReferenceFloat"] = images["Surface"][:, :, :-1]
    path = tmp_path / "advanced.cppipe"
    path.write_text(case["pipeline"], encoding="utf-8")
    pipeline = load_pipeline(path)
    with pytest.raises(
        CppipeError, match="ReferenceFloat" if missing else "surface shape"
    ):
        pipeline.run_detailed(images)
