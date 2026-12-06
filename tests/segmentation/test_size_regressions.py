"""Regression cases for raw counts, single nuclei, touching nuclei and pyramids."""

from __future__ import annotations

import numpy as np
import pytest

import cp_anywhere as cp

PYRAMID_FACTORS = (1, 2, 4)
BASE_PIXEL_SIZE_UM = 0.5
NUCLEI_IN_PYRAMID_FIELD = 8
ROUND_TRIP_TOLERANCE = 0.05


def _disks(
    shape: tuple[int, int], centers: list[tuple[int, int]], radius: float
) -> np.ndarray:
    """Round nuclei with a bright core and soft edge, values in [0, 1]."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    out = np.zeros(shape)
    for cy, cx in centers:
        distance = np.hypot(yy - cy, xx - cx)
        out = np.maximum(out, np.clip(1 - distance / radius, 0, 1) ** 0.5)
    return out


def _counts(unit: np.ndarray) -> np.ndarray:
    """Raw 16-bit camera counts: a dark offset plus the signal."""
    return (400 + unit * 3000).astype(np.uint16)


def test_one_field_read_at_several_pyramid_levels_gives_one_size_in_um() -> None:
    centers = [
        (60, 60),
        (60, 200),
        (60, 340),
        (200, 100),
        (200, 260),
        (330, 180),
        (330, 400),
        (180, 420),
    ]
    field = _counts(_disks((480, 480), centers, 14))

    sizes_um = []
    for factor in PYRAMID_FACTORS:
        side = 480 // factor
        level = field.reshape(side, factor, side, factor).mean(axis=(1, 3))
        result = cp.identify_primary_objects(
            level.astype(np.uint16),
            size=cp.SizeConfig(auto=True, pixel_size_um=BASE_PIXEL_SIZE_UM * factor),
        )
        assert result.object_count == NUCLEI_IN_PYRAMID_FIELD
        assert result.size is not None
        assert result.size.source == "estimated"
        assert result.size.estimated_diameter_px is not None
        sizes_um.append(result.size.estimated_diameter_px * BASE_PIXEL_SIZE_UM * factor)

    assert max(sizes_um) / min(sizes_um) - 1 < ROUND_TRIP_TOLERANCE, sizes_um


def test_a_single_nucleus_crop_has_no_size_to_estimate_and_says_so() -> None:
    crop = _counts(_disks((64, 64), [(32, 32)], 14))

    result = cp.identify_primary_objects(
        crop,
        unclump_method="intensity",
        watershed_method="intensity",
        size=cp.SizeConfig(auto=True),
    )

    assert result.object_count == 1
    assert result.size is not None
    assert result.size.source == "none"
    assert result.size.typical_diameter_px is None
    assert "declump_without_size" in [w.code for w in result.warnings]


def test_a_single_nucleus_crop_with_a_known_pixel_size_still_gets_a_size() -> None:
    crop = _counts(_disks((64, 64), [(32, 32)], 14))

    result = cp.identify_primary_objects(
        crop,
        unclump_method="intensity",
        watershed_method="intensity",
        size=cp.SizeConfig(auto=True, pixel_size_um=0.5),
    )

    assert result.object_count == 1
    assert result.size is not None
    assert result.size.source == "pixel_size"
    assert "declump_without_size" not in [w.code for w in result.warnings]


@pytest.mark.parametrize("gap", [14, 18, 22])
def test_touching_nuclei_are_split_with_auto_size(gap: int) -> None:
    centers = [(60, 60), (60, 60 + gap), (60, 200), (180, 60), (180, 200)]
    field = _counts(_disks((240, 260), centers, 14))

    merged = cp.identify_primary_objects(field)
    split = cp.identify_primary_objects(
        field,
        unclump_method="intensity",
        watershed_method="intensity",
        size=cp.SizeConfig(auto=True),
    )

    assert merged.object_count == len(centers) - 1, "the pair really touches"
    assert split.object_count == len(centers)
