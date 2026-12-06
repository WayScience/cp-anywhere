"""Object size as an explicit, shared input (Python binding)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import cp_anywhere as cp

SIDE = 96
SQUARE = 16
NUCLEI = 4
SQUARE_DIAMETER = 2 * math.sqrt(SQUARE * SQUARE / math.pi)
THRESHOLD = 0.4
EXPLICIT_MIN_DIAMETER = 8.0


def _nuclei() -> np.ndarray:
    """Four textured 16 px nuclei, already in [0, 1]."""
    field = np.full((SIDE, SIDE), 0.05)
    for top, left in ((10, 10), (10, 60), (60, 10), (60, 60)):
        for row in range(top, top + SQUARE):
            for col in range(left, left + SQUARE):
                field[row, col] = 0.8 + ((row * 31 + col * 17 + row * col) % 7) * 0.02
    return field


def _declump(
    *, min_diameter: float = 0.0, size: cp.SizeConfig | None = None
) -> cp.SegmentationResult:
    return cp.identify_primary_objects(
        _nuclei(),
        unclump_method="intensity",
        watershed_method="intensity",
        min_diameter=min_diameter,
        size=size,
    )


def test_estimate_object_diameter_reads_the_median_component() -> None:
    estimated = cp.estimate_object_diameter(_nuclei() > THRESHOLD)

    assert estimated == pytest.approx(SQUARE_DIAMETER, abs=1e-12)


def test_estimate_object_diameter_is_none_without_three_objects() -> None:
    assert cp.estimate_object_diameter(np.zeros((SIDE, SIDE), dtype=bool)) is None


def test_estimate_object_diameter_rejects_non_2d_input() -> None:
    with pytest.raises(ValueError, match="2D"):
        cp.estimate_object_diameter(np.zeros(10, dtype=bool))


def test_no_size_still_shreds_textured_nuclei() -> None:
    result = _declump()

    assert result.size is None
    assert result.object_count > NUCLEI * NUCLEI


def test_auto_size_recovers_the_nuclei_and_reports_its_evidence() -> None:
    result = _declump(size=cp.SizeConfig(auto=True))

    assert result.object_count == NUCLEI
    assert result.size is not None
    assert result.size.source == "estimated"
    assert result.size.typical_diameter_px == pytest.approx(SQUARE_DIAMETER)
    assert result.size.estimated_diameter_px == pytest.approx(SQUARE_DIAMETER)
    smallest = 0.7 * SQUARE_DIAMETER
    assert result.size.smoothing_filter_size == pytest.approx(2.35 * smallest / 3.5)
    assert result.size.maxima_suppression_size == pytest.approx(smallest / 1.5)
    assert result.size.min_diameter == pytest.approx(0.3 * SQUARE_DIAMETER)
    assert "declump_without_size" not in [w.code for w in result.warnings]


def test_explicit_diameter_skips_the_estimate() -> None:
    result = _declump(size=cp.SizeConfig(typical_diameter_px=SQUARE_DIAMETER))

    assert result.object_count == NUCLEI
    assert result.size is not None
    assert result.size.source == "explicit"
    assert result.size.estimated_diameter_px is None


def test_pixel_size_clamps_the_estimate_into_the_nucleus_range() -> None:
    result = _declump(size=cp.SizeConfig(auto=True, pixel_size_um=5.0))

    assert result.size is not None
    assert result.size.source == "estimated_clamped"
    assert result.size.typical_diameter_px == pytest.approx(6.0)  # 30 um / 5 um


def test_pixel_size_alone_uses_the_typical_nucleus() -> None:
    result = _declump(size=cp.SizeConfig(pixel_size_um=0.5))

    assert result.size is not None
    assert result.size.source == "pixel_size"
    assert result.size.typical_diameter_px == pytest.approx(24.0)  # 12 um / 0.5


def test_nucleus_range_is_configurable() -> None:
    result = _declump(
        size=cp.SizeConfig(auto=True, pixel_size_um=1.0, nucleus_range_um=(20.0, 40.0))
    )

    assert result.size is not None
    assert result.size.source == "estimated_clamped"
    assert result.size.typical_diameter_px == pytest.approx(20.0)


def test_an_explicit_min_diameter_is_never_overridden() -> None:
    result = _declump(
        min_diameter=EXPLICIT_MIN_DIAMETER, size=cp.SizeConfig(typical_diameter_px=40.0)
    )

    assert result.size is not None
    assert result.size.min_diameter == EXPLICIT_MIN_DIAMETER


@pytest.mark.parametrize(
    "bad",
    [
        {"typical_diameter_px": -1.0},
        {"typical_diameter_px": math.nan},
        {"pixel_size_um": 0.0},
        {"nucleus_range_um": (30.0, 6.0)},
        {"typical_nucleus_um": 0.0},
    ],
)
def test_bad_size_values_are_rejected(bad: dict[str, object]) -> None:
    size = cp.SizeConfig(auto=True, **bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match=r"must be|min <= max"):
        _declump(size=size)


def _big_nuclei(side: int = 192, nucleus: int = 32) -> np.ndarray:
    """Four round, textured nuclei, large enough to stay 16 px after halving.

    Round on purpose: the corners of a square nucleus are far enough apart
    that CellProfiler's own suppression window keeps several maxima.
    """
    field = np.full((side, side), 0.05)
    rows, cols = np.mgrid[:side, :side]
    quarter = side // 4
    texture = 0.8 + ((rows * 31 + cols * 17 + rows * cols) % 7) * 0.02
    for cy in (quarter, 3 * quarter):
        for cx in (quarter, 3 * quarter):
            inside = np.hypot(rows - cy, cols - cx) <= nucleus / 2
            field[inside] = texture[inside]
    return field


def _halve(image: np.ndarray) -> np.ndarray:
    side = image.shape[0] // 2
    return image.reshape(side, 2, side, 2).mean(axis=(1, 3))


def test_size_in_um_is_the_same_at_every_pyramid_level() -> None:
    level0 = _big_nuclei()
    level1 = _halve(level0)
    sizes = [
        cp.estimate_object_size_um(level0, 0.5),
        cp.estimate_object_size_um(level1, 1.0),
    ]

    assert None not in sizes
    assert sizes[0] == pytest.approx(sizes[1], rel=0.1)


def test_one_size_in_um_drives_every_level() -> None:
    level0 = _big_nuclei()
    level1 = _halve(level0)
    coarse_um = cp.estimate_object_size_um(level1, 1.0)
    assert coarse_um is not None

    for image, pixel_size in ((level0, 0.5), (level1, 1.0)):
        in_um = cp.identify_primary_objects(
            image,
            unclump_method="intensity",
            watershed_method="intensity",
            size=cp.SizeConfig(typical_diameter_um=coarse_um, pixel_size_um=pixel_size),
        )
        in_px = cp.identify_primary_objects(
            image,
            unclump_method="intensity",
            watershed_method="intensity",
            size=cp.SizeConfig(typical_diameter_px=coarse_um / pixel_size),
        )
        assert in_um.size is not None
        assert in_um.size.source == "explicit_um"
        assert in_um.size.typical_diameter_px == pytest.approx(coarse_um / pixel_size)
        # The conversion is the whole feature: same pixels in, same labels out.
        np.testing.assert_array_equal(in_um.labels, in_px.labels)

    # At 16 px per nucleus the sized declump recovers all four.
    coarse = cp.identify_primary_objects(
        level1,
        unclump_method="intensity",
        watershed_method="intensity",
        size=cp.SizeConfig(typical_diameter_um=coarse_um, pixel_size_um=1.0),
    )
    assert coarse.object_count == NUCLEI


def test_size_in_um_is_none_when_there_is_nothing_to_estimate() -> None:
    assert cp.estimate_object_size_um(np.zeros((64, 64)), 0.5) is None


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_size_in_um_rejects_a_bad_pixel_size(bad: float) -> None:
    with pytest.raises(ValueError, match="pixel_size_um"):
        cp.estimate_object_size_um(_big_nuclei(), bad)
