"""Out-of-range intensities must warn, and ``intensity_scale`` must fix them."""

from __future__ import annotations

import numpy as np
import pytest

import cp_anywhere as cp

SIDE = 64
SQUARES = 4


def _raw_counts(dtype: type = np.uint16) -> np.ndarray:
    """Four separated bright squares in raw counts (nothing inside [0, 1])."""
    image = np.full((SIDE, SIDE), 100, dtype=dtype)
    for top, left in ((8, 8), (8, 44), (44, 8), (44, 44)):
        image[top : top + 10, left : left + 10] = 4000
    return image


def _codes(result: cp.SegmentationResult) -> list[str]:
    return [warning.code for warning in result.warnings]


def test_raw_counts_under_an_explicit_unit_range_warn() -> None:
    result = cp.identify_primary_objects(
        _raw_counts(), rescale=False, threshold_range=(0.0, 1.0)
    )

    assert result.object_count == 1
    assert result.threshold == 1.0
    assert {
        "pixels_outside_threshold_range",
        "threshold_clamped_to_range",
        "no_background_left",
    } <= set(_codes(result))
    outside = next(
        w for w in result.warnings if w.code == "pixels_outside_threshold_range"
    )
    assert outside.value == 1.0
    assert "intensity_scale" in outside.message


def test_default_uint16_path_is_unchanged_and_warning_free() -> None:
    result = cp.identify_primary_objects(_raw_counts())

    assert result.object_count == SQUARES
    assert result.warnings == ()


def test_dtype_max_matches_the_default_rescale() -> None:
    image = _raw_counts()
    default = cp.identify_primary_objects(image)
    scaled = cp.identify_primary_objects(
        image, rescale=False, intensity_scale="dtype_max", threshold_range=(0.0, 1.0)
    )

    np.testing.assert_array_equal(scaled.labels, default.labels)
    assert scaled.threshold == default.threshold
    assert scaled.warnings == ()


def test_dtype_max_defaults_the_range_to_unit_so_it_cannot_warn_silently() -> None:
    result = cp.identify_primary_objects(
        _raw_counts(), rescale=False, intensity_scale="dtype_max"
    )

    assert result.object_count == SQUARES
    assert result.warnings == ()


def test_percentile_recovers_float_raw_counts() -> None:
    result = cp.identify_primary_objects(
        _raw_counts().astype(np.float64), intensity_scale="percentile"
    )

    assert result.object_count == SQUARES
    assert result.warnings == ()


def test_percentile_bounds_are_validated() -> None:
    with pytest.raises(ValueError, match="percentiles"):
        cp.identify_primary_objects(
            _raw_counts().astype(np.float64),
            intensity_scale="percentile",
            intensity_percentiles=(99.0, 1.0),
        )


def test_dtype_max_needs_an_integer_dtype() -> None:
    with pytest.raises(TypeError, match="dtype_max"):
        cp.identify_primary_objects(
            _raw_counts().astype(np.float64), intensity_scale="dtype_max"
        )


def test_rescale_and_intensity_scale_do_not_stack() -> None:
    with pytest.raises(ValueError, match="rescale"):
        cp.identify_primary_objects(_raw_counts(), intensity_scale="dtype_max")


def test_unknown_intensity_scale_is_rejected() -> None:
    with pytest.raises(ValueError, match="intensity_scale"):
        cp.identify_primary_objects(_raw_counts(), intensity_scale="sigmoid")


def test_declumping_without_a_size_warns() -> None:
    sizeless = cp.identify_primary_objects(
        _raw_counts(), unclump_method="intensity", watershed_method="intensity"
    )
    sized = cp.identify_primary_objects(
        _raw_counts(),
        min_diameter=10.0,
        unclump_method="intensity",
        watershed_method="intensity",
    )

    assert "declump_without_size" in _codes(sizeless)
    assert "declump_without_size" not in _codes(sized)
