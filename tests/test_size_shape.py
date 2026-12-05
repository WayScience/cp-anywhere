"""Exercise integrated size/shape columns against real CellProfiler fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import load_pipeline, measure

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/size_shape"
CASES = sorted(FIXTURES.glob("*.json"))
# scikit-image 0.21.0 `orientation * 180 / pi` for the 4x4 object tested below.
REGIONPROPS_ORIENTATION = -89.99999999999999


def _optional(name: str) -> str:
    if name.startswith("AreaShape_Zernike_"):
        return "zernike"
    if any(part in name for part in ("Moment", "InertiaTensor")):
        return "advanced"
    return "standard"


@pytest.mark.parametrize("path", CASES, ids=lambda path: path.stem)
@pytest.mark.parametrize(
    "zernikes,advanced", [(False, False), (True, False), (False, True), (True, True)]
)
def test_every_selected_column_matches_real_reference(
    path: Path, zernikes: bool, advanced: bool, tmp_path: Path
) -> None:
    fixture = json.loads(path.read_text())
    labels = np.asarray(fixture["labels"], dtype=np.uint32)
    result = measure(
        {"DNA": np.zeros(labels.shape)},
        {"Cells": labels},
        families=["object_size_shape"],
        size_shape_calculate_zernikes=zernikes,
        size_shape_calculate_advanced=advanced,
    )
    enabled = {"standard"}
    if zernikes:
        enabled.add("zernike")
    if advanced:
        enabled.add("advanced")
    expected = {
        name: values
        for name, values in fixture["features"].items()
        if _optional(name) in enabled
    }
    assert set(result.features["Cells"]) == set(expected)
    for name, values in expected.items():
        np.testing.assert_allclose(
            result.features["Cells"][name],
            values,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
            err_msg=name,
        )
    # Every enabled column remains safe to serialize/export, including empty sets.
    result.rows()
    result.to_json(tmp_path / "measurements.json")
    assert (
        "Cells" in json.loads((tmp_path / "measurements.json").read_text())["features"]
    )


@pytest.mark.parametrize("path", CASES, ids=lambda path: path.stem)
def test_real_size_shape_pipeline_settings_are_runnable(path: Path) -> None:
    fixture = json.loads(path.read_text())
    labels = np.asarray(fixture["labels"], dtype=np.uint32)
    pipeline = load_pipeline(path.with_suffix(".cppipe"))
    assert "MeasureObjectSizeShape" not in pipeline.skipped_modules
    _, _, result = pipeline.run({"DNA": np.zeros(labels.shape), "Cells": labels})
    assert result is not None
    assert set(result.features["Cells"]) == set(fixture["features"])
    for name, values in fixture["features"].items():
        np.testing.assert_allclose(
            result.features["Cells"][name],
            values,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
            err_msg=name,
        )


def _shape_columns(labels: np.ndarray) -> dict[str, np.ndarray]:
    result = measure(
        {"DNA": np.zeros(labels.shape)},
        {"Cells": labels},
        families=["object_size_shape"],
        size_shape_calculate_advanced=True,
    )
    return {name: np.asarray(v) for name, v in result.features["Cells"].items()}


def test_sparse_shape_labels_keep_every_value_at_its_own_object_id() -> None:
    """Gapped IDs measure like the same objects renumbered, placed by ID.

    The reference packs some columns by present object and others by ID, so
    its columns do not line up when IDs have gaps. Here each object keeps its
    own row, and IDs with no pixels are NaN.
    """
    dense = np.zeros((14, 16), dtype=np.uint32)
    dense[1:5, 1:6] = 1
    dense[7:12, 2:5] = 2
    dense[2:9, 9:15] = 3
    sparse = dense.copy()
    for old, new in {1: 2, 2: 5, 3: 6}.items():
        sparse[dense == old] = new
    expected = _shape_columns(dense)
    actual = _shape_columns(sparse)
    assert actual.keys() == expected.keys()
    present = [1, 4, 5]  # zero-based positions of IDs 2, 5 and 6
    gaps = [0, 2, 3]
    for name, values in actual.items():
        assert values.shape == (6,), name
        np.testing.assert_array_equal(values[present], expected[name], err_msg=name)
        assert np.isnan(values[gaps]).all(), name
    result = measure(
        {"DNA": np.zeros(sparse.shape)},
        {"Cells": sparse},
        families=["object_size_shape"],
    )
    assert result.object_ids["Cells"].tolist() == [1, 2, 3, 4, 5, 6]
    assert len(result.rows()) > 0


def test_orientation_sign_of_a_symmetric_object_matches_regionprops() -> None:
    """Its off-diagonal inertia term is a rounding residue of about 8e-18.

    The residue is positive, so skimage's `atan2` returns just under -pi/2.
    A plain sequential sum made it negative and gave +90. The expected value
    is `regionprops(...).orientation * 180 / pi` from scikit-image 0.21.0
    (the object in BBBC007 field A9-A9-p9, label 74).
    """
    labels = np.zeros((6, 7), dtype=np.uint32)
    labels[1:5, 1:5] = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]]
    result = measure(
        {"DNA": np.zeros(labels.shape)},
        {"Cells": labels},
        families=["object_size_shape"],
    )
    orientation = np.asarray(result.features["Cells"]["AreaShape_Orientation"])
    assert orientation[0] == REGIONPROPS_ORIENTATION


def test_3d_shape_request_reports_the_explicit_gap() -> None:
    labels = np.ones((3, 4, 5), dtype=np.uint32)
    with pytest.raises(ValueError, match="2D"):
        measure(
            {"DNA": np.zeros(labels.shape)},
            {"Cells": labels},
            families=["object_size_shape"],
        )


def test_legacy_default_families_do_not_gain_shape_columns() -> None:
    labels = np.ones((4, 4), dtype=np.uint32)
    result = measure({"DNA": np.ones(labels.shape)}, {"Cells": labels})
    assert not any(name.startswith("AreaShape_") for name in result.features["Cells"])
