"""Scores in the benchmark tables mean what their definitions say."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.validation import segmentation_scores as scores


def _two_squares() -> np.ndarray:
    plane = np.zeros((40, 40), dtype=np.int64)
    plane[5:15, 5:15] = 1
    plane[22:34, 22:34] = 2
    return plane


def test_identical_images_score_perfectly() -> None:
    plane = _two_squares()
    result = scores.instance_scores(plane, plane)
    for key in ("f1", "f1_075", "precision", "recall", "dice", "iou", "boundary_f1"):
        assert result[key] == pytest.approx(1.0), key
    assert result["count_error"] == 0
    assert result["mean_best_iou"] == pytest.approx(1.0)
    assert result["merge_rate"] == 0
    assert result["split_rate"] == 0


def test_label_numbers_do_not_matter() -> None:
    plane = _two_squares()
    renumbered = np.where(plane == 1, 9, np.where(plane == 2, 4, 0))
    assert scores.instance_scores(renumbered, plane)["f1"] == pytest.approx(1.0)


def test_a_missed_object_lowers_recall_but_not_precision() -> None:
    plane = _two_squares()
    found = np.where(plane == 1, 1, 0)
    result = scores.instance_scores(found, plane)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)
    assert result["count_error"] == -1


def test_an_extra_object_lowers_precision_but_not_recall() -> None:
    plane = _two_squares()
    extra = plane.copy()
    extra[0:4, 30:38] = 3
    result = scores.instance_scores(extra, plane)
    assert result["recall"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["count_error"] == 1


def test_one_prediction_over_several_reference_objects_is_a_merge() -> None:
    reference = np.zeros((40, 40), dtype=np.int64)
    reference[10:20, 5:15] = 1
    reference[10:20, 15:25] = 2
    reference[10:20, 25:35] = 3
    predicted = np.where(reference > 0, 1, 0)
    result = scores.instance_scores(predicted, reference)
    assert result["merge_rate"] == pytest.approx(1.0)
    assert result["f1"] == 0


def test_two_predictions_inside_one_reference_object_are_a_split() -> None:
    reference = np.zeros((40, 40), dtype=np.int64)
    reference[10:30, 10:30] = 1
    predicted = np.zeros_like(reference)
    predicted[10:30, 10:20] = 1
    predicted[10:30, 20:30] = 2
    assert scores.instance_scores(predicted, reference)["split_rate"] == pytest.approx(
        1.0
    )


def test_a_one_pixel_shift_stays_within_the_boundary_tolerance() -> None:
    plane = _two_squares()
    shifted = np.roll(plane, 1, axis=0)
    assert scores.boundary_scores(shifted, plane)["boundary_f1"] == pytest.approx(1.0)
    far = np.roll(plane, 6, axis=0)
    assert scores.boundary_scores(far, plane)["boundary_f1"] < 1.0


def test_foreground_scores_work_with_a_binary_reference() -> None:
    reference = np.zeros((20, 20), dtype=np.uint8)
    reference[:, :10] = 1
    predicted = np.zeros((20, 20), dtype=np.int64)
    predicted[:, :5] = 7
    result = scores.foreground_scores(predicted, reference)
    assert result["dice"] == pytest.approx(2 * 100 / (100 + 200))
    assert result["iou"] == pytest.approx(0.5)
    assert result["pixel_precision"] == pytest.approx(1.0)
    assert result["pixel_recall"] == pytest.approx(0.5)
    assert result["confluence_error"] == pytest.approx(-0.25)


def test_scores_that_cannot_be_computed_are_nan_not_zero() -> None:
    plane = _two_squares()
    empty = np.zeros_like(plane)
    result = scores.instance_scores(empty, plane)
    assert math.isnan(result["precision"])
    assert result["recall"] == 0
    blank = scores.instance_scores(empty, empty)
    assert math.isnan(blank["recall"])
    assert math.isnan(blank["mean_best_iou"])
