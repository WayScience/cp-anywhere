"""Batch threshold evaluation vs. full segmentation runs.

``evaluate_thresholds`` must report exactly what a full
``identify_primary_objects`` run with the same threshold settings would
report -- it skips only the labeling/declumping/filtering stages.
"""

from __future__ import annotations

import numpy as np
import pytest

from cp_anywhere import segment


def _two_blob_field(shape: tuple[int, int] = (24, 24)) -> np.ndarray:
    pixels = np.zeros(shape, dtype=np.float64)
    pixels[3:11, 3:11] = 0.8
    pixels[14:22, 14:22] = 0.6
    pixels[3:11, 14:22] = 0.4
    return pixels


def test_single_default_candidate_matches_a_full_identify_run() -> None:
    image = _two_blob_field()

    full = segment.identify_primary_objects(image)
    [evaluation] = segment.evaluate_thresholds(image, [{}])

    assert evaluation["index"] == 0
    assert evaluation["threshold"] == full.threshold
    assert (
        evaluation["pre_declump_foreground_fraction"]
        == full.pre_declump_foreground_fraction
    )


@pytest.mark.parametrize(
    "candidate",
    [
        {"threshold": 0.5},
        {"threshold_smoothing_scale": 1.5},
        {"threshold_correction_factor": 0.9, "threshold_range": (0.0, 0.7)},
        {"threshold_scope": "adaptive", "adaptive_window_size": 8},
    ],
    ids=["manual", "smoothing", "correction", "adaptive"],
)
def test_every_candidate_matches_its_full_identify_run(candidate: dict) -> None:
    image = _two_blob_field()

    full = segment.identify_primary_objects(image, **candidate)
    [evaluation] = segment.evaluate_thresholds(image, [candidate])

    assert evaluation["threshold"] == full.threshold
    assert (
        evaluation["pre_declump_foreground_fraction"]
        == full.pre_declump_foreground_fraction
    )


_MANUAL_THRESHOLD = 0.5


def test_manual_candidate_fraction_is_the_thresholded_mask_area() -> None:
    image = _two_blob_field()

    [evaluation] = segment.evaluate_thresholds(
        image, [{"threshold": _MANUAL_THRESHOLD}]
    )

    assert evaluation["pre_declump_foreground_fraction"] == float(
        np.mean(image >= _MANUAL_THRESHOLD)
    )


def test_candidates_are_returned_in_order_with_their_indexes() -> None:
    image = _two_blob_field()
    candidates = [{"threshold": 0.9}, {"threshold": 0.5}, {"threshold": 0.1}]
    evaluations = segment.evaluate_thresholds(image, candidates)

    assert [evaluation["index"] for evaluation in evaluations] == [0, 1, 2]
    fractions = [
        evaluation["pre_declump_foreground_fraction"] for evaluation in evaluations
    ]
    assert fractions[0] < fractions[1] < fractions[2]


def test_masked_denominator_matches_a_masked_full_run() -> None:
    image = _two_blob_field((16, 16))
    mask = np.zeros(image.shape, dtype=bool)
    mask[2:14, 2:14] = True

    full = segment.identify_primary_objects(image, mask=mask)
    [evaluation] = segment.evaluate_thresholds(image, [{}], mask=mask)

    assert evaluation["threshold"] == full.threshold
    assert (
        evaluation["pre_declump_foreground_fraction"]
        == full.pre_declump_foreground_fraction
    )


def test_degenerate_tile_is_flagged_without_a_full_run() -> None:
    # The S-BIAD pattern, from one call -- no labeling needed at all.
    flat = np.full((16, 16), 0.5, dtype=np.float32)

    [evaluation] = segment.evaluate_thresholds(flat, [{}])

    assert evaluation["pre_declump_foreground_fraction"] == 1.0


def test_declump_keys_are_rejected_not_silently_ignored() -> None:
    image = _two_blob_field()

    with pytest.raises(ValueError, match="unsupported threshold-candidate keys"):
        segment.evaluate_thresholds(image, [{"unclump_method": "shape"}])


def test_otsu_integer_candidate_is_not_supported() -> None:
    image = _two_blob_field()

    with pytest.raises(NotImplementedError, match="otsu_integer"):
        segment.evaluate_thresholds(image, [{"threshold": "otsu_integer"}])


def test_empty_candidate_list_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be nonempty"):
        segment.evaluate_thresholds(_two_blob_field(), [])
