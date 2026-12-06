"""Tests for the label metrics used to assess segmentation quality."""

from collections.abc import Callable

import numpy as np
import pytest

from cp_anywhere.segmentation_metrics import foreground_dice, instance_f1


@pytest.mark.parametrize(
    ("predicted", "reference", "expected"),
    [
        ([0, 0, 0], [0, 0, 0], 1.0),
        ([], [], 1.0),
        ([0, 0, 0], [0, 7, 0], 0.0),
        ([4, 0, 0], [0, 0, 0], 0.0),
        ([4, 0, 0], [0, 7, 0], 0.0),
        ([4, 4, 0], [8, 9, 0], 1.0),
        ([4, 4, 0], [0, 9, 0], 2 / 3),
    ],
)
def test_foreground_dice(
    predicted: list[int], reference: list[int], expected: float
) -> None:
    assert foreground_dice(
        np.array(predicted, dtype=np.int32), np.array(reference, dtype=np.int32)
    ) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [foreground_dice, instance_f1])
@pytest.mark.parametrize(
    ("invalid", "error", "message"),
    [
        (np.zeros((1, 2), dtype=int), ValueError, "shape"),
        (np.zeros(2, dtype=float), TypeError, "integer"),
        (np.zeros(2, dtype=bool), TypeError, "integer"),
        (np.zeros(2, dtype="timedelta64[D]"), TypeError, "integer"),
        (np.array([0, -1]), ValueError, "negative"),
    ],
)
def test_metrics_reject_invalid_labels(
    metric: Callable[[np.ndarray, np.ndarray], float],
    invalid: np.ndarray,
    error: type[Exception],
    message: str,
) -> None:
    labels = np.zeros(2, dtype=np.uint32)
    with pytest.raises(error, match=message):
        metric(invalid, labels)
    with pytest.raises(error, match=message):
        metric(labels, invalid)


@pytest.mark.parametrize(
    ("predicted", "reference", "expected"),
    [
        ([0, 0, 0], [0, 0, 0], 1.0),
        ([], [], 1.0),
        ([0, 0, 0], [0, 7, 0], 0.0),
        ([4, 0, 0], [0, 0, 0], 0.0),
        ([4, 0, 0], [0, 7, 0], 0.0),
        ([4, 4, 0], [8, 8, 0], 1.0),
        ([4, 4, 0], [8, 9, 0], 2 / 3),  # Merge, with both IoUs at 0.5.
        ([8, 9, 0], [4, 4, 0], 2 / 3),  # Split, with both IoUs at 0.5.
        ([4, 4, 5, 0], [8, 8, 0, 9], 0.5),  # One extra and one missing instance.
    ],
)
def test_instance_f1(
    predicted: list[int], reference: list[int], expected: float
) -> None:
    assert instance_f1(
        np.array(predicted, dtype=np.int32), np.array(reference, dtype=np.int32)
    ) == pytest.approx(expected)


def test_instance_f1_maximizes_the_number_of_matches() -> None:
    predicted = np.array([1] * 10 + [2] * 3)
    reference = np.array([1] * 7 + [2] * 3 + [1] * 3)

    # The highest-IoU pair (1, 1) would block both 0.3-IoU pairs.
    assert instance_f1(predicted, reference, iou_threshold=0.3) == 1.0
    one_match_f1 = 2 / 4
    assert (
        instance_f1(predicted, reference, iou_threshold=np.nextafter(0.3, 1))
        == one_match_f1
    )


def test_instance_f1_zero_threshold_includes_disjoint_pairs() -> None:
    predicted = np.array([1, 2, 0])
    reference = np.array([0, 0, 7])

    assert instance_f1(predicted, reference, iou_threshold=0.0) == pytest.approx(2 / 3)


def test_instance_f1_accepts_sparse_mixed_integer_dtypes() -> None:
    high = np.iinfo(np.uint64).max
    predicted = np.array([[2**60, 0], [2**60 + 1, 0]], dtype=np.int64)
    reference = np.array([[high - 1, high], [0, 0]], dtype=np.uint64).T

    assert instance_f1(predicted, reference, iou_threshold=1.0) == 1.0


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf])
def test_instance_f1_rejects_invalid_iou_threshold(threshold: float) -> None:
    labels = np.zeros(2, dtype=np.uint32)
    with pytest.raises(ValueError, match="iou_threshold"):
        instance_f1(labels, labels, iou_threshold=threshold)
