"""Real S-BIAD1323 DAPI crop: raw counts, object size, and an independent check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import _native
from cp_anywhere.autosegment import StarDistPipeline

CROP = (
    Path(__file__).resolve().parents[2]
    / "reference/vendor/s_biad1323/dapi_level1_crop.npy"
)
PIXEL_SIZE_UM = 0.688  # pyramid level 1 of the source field
# Measured once with the StarDist `2D_versatile_fluo` build; not ground truth.
STARDIST_COUNT = 138
RAW_COUNTS_AT_LEAST = 1000
COUNT_TOLERANCE = 0.2
SIZE_TOLERANCE = 0.1
SHREDDED_AT_LEAST = 10
MIN_F1_AGAINST_STARDIST = 0.7
IOU_MATCH = 0.5


def _declump(
    image: np.ndarray, size: cp.SizeConfig | None = None
) -> cp.SegmentationResult:
    return cp.identify_primary_objects(
        image, unclump_method="intensity", watershed_method="intensity", size=size
    )


@pytest.fixture(scope="module")
def crop() -> np.ndarray:
    return np.load(CROP)


def _half(image: np.ndarray) -> np.ndarray:
    side = image.shape[0] // 2
    return image.reshape(side, 2, side, 2).mean(axis=(1, 3)).astype(np.uint16)


def test_the_crop_is_raw_sixteen_bit_counts(crop: np.ndarray) -> None:
    assert crop.dtype == np.uint16
    assert crop.max() > RAW_COUNTS_AT_LEAST, "raw counts, nowhere near the 0..1 range"


def test_raw_counts_without_a_rescale_warn_instead_of_failing_silently(
    crop: np.ndarray,
) -> None:
    result = cp.identify_primary_objects(
        crop, rescale=False, threshold_range=(0.0, 1.0)
    )

    codes = {warning.code for warning in result.warnings}
    assert {"pixels_outside_threshold_range", "no_background_left"} <= codes
    assert result.object_count == 1, "one blob: every pixel was foreground"


def test_without_a_size_declumping_cuts_every_nucleus_into_pieces(
    crop: np.ndarray,
) -> None:
    result = _declump(crop)

    assert result.object_count > SHREDDED_AT_LEAST * STARDIST_COUNT
    assert "declump_without_size" in {w.code for w in result.warnings}


def test_with_a_size_the_count_is_close_to_an_independent_method(
    crop: np.ndarray,
) -> None:
    result = _declump(crop, size=cp.SizeConfig(auto=True, pixel_size_um=PIXEL_SIZE_UM))

    assert result.size is not None
    assert result.size.source == "estimated"
    assert result.object_count == pytest.approx(STARDIST_COUNT, rel=COUNT_TOLERANCE)


def test_the_same_field_at_half_the_resolution_gives_the_same_size_in_um(
    crop: np.ndarray,
) -> None:
    full = cp.estimate_object_size_um(crop, PIXEL_SIZE_UM)
    half = cp.estimate_object_size_um(_half(crop), PIXEL_SIZE_UM * 2)

    assert full is not None
    assert half is not None
    assert half == pytest.approx(full, rel=SIZE_TOLERANCE)


def test_one_size_read_at_the_coarse_level_works_at_the_fine_level(
    crop: np.ndarray,
) -> None:
    coarse_um = cp.estimate_object_size_um(_half(crop), PIXEL_SIZE_UM * 2)
    assert coarse_um is not None

    from_coarse = _declump(
        crop,
        size=cp.SizeConfig(typical_diameter_um=coarse_um, pixel_size_um=PIXEL_SIZE_UM),
    )
    own = _declump(crop, size=cp.SizeConfig(auto=True, pixel_size_um=PIXEL_SIZE_UM))

    assert from_coarse.object_count == pytest.approx(own.object_count, rel=0.1)


def _matched(first: np.ndarray, second: np.ndarray) -> tuple[int, int, int]:
    """One-to-one matches at IoU >= 0.5, then each side's object count."""
    a, b = first.ravel().astype(np.int64), second.ravel().astype(np.int64)
    both = (a > 0) & (b > 0)
    stride = int(b.max()) + 1
    pairs, inter = np.unique(a[both] * stride + b[both], return_counts=True)
    left, right = pairs // stride, pairs % stride
    area_a, area_b = np.bincount(a), np.bincount(b)
    iou = inter / (area_a[left] + area_b[right] - inter)
    used_left: set[int] = set()
    used_right: set[int] = set()
    matches = 0
    for k in np.argsort(-iou):
        if iou[k] < IOU_MATCH:
            break
        if left[k] in used_left or right[k] in used_right:
            continue
        used_left.add(int(left[k]))
        used_right.add(int(right[k]))
        matches += 1
    return matches, len(np.unique(a[a > 0])), len(np.unique(b[b > 0]))


@pytest.mark.skipif(
    not hasattr(_native, "stardist_segment"),
    reason="needs the native extension built with --features stardist-model",
)
def test_live_stardist_agrees_on_most_objects(crop: np.ndarray) -> None:
    stardist = StarDistPipeline().run(crop, crop).nuclei
    sized = _declump(crop, size=cp.SizeConfig(auto=True, pixel_size_um=PIXEL_SIZE_UM))

    matches, ours, theirs = _matched(sized.labels, stardist)

    assert theirs == pytest.approx(STARDIST_COUNT, abs=3), "pinned count is current"
    assert 2 * matches / (ours + theirs) >= MIN_F1_AGAINST_STARDIST
