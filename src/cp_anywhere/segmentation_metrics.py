"""Compare segmentation label arrays against a reference."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _native


def _label_pair(
    predicted: ArrayLike, reference: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(predicted)
    ref = np.asarray(reference)
    if pred.shape != ref.shape:
        raise ValueError("predicted and reference must have the same shape")
    for name, labels in (("predicted", pred), ("reference", ref)):
        if labels.dtype.kind not in "iu":
            raise TypeError(f"{name} must have an integer dtype")
        if labels.dtype.kind == "i" and labels.size and labels.min() < 0:
            raise ValueError(f"{name} must not contain negative labels")
    return pred, ref


def foreground_dice(predicted: ArrayLike, reference: ArrayLike) -> float:
    """Return the Dice score for the foreground pixels, ignoring instance IDs.

    Inputs must have the same shape and contain nonnegative integers. Zero is
    background. The score is twice the number of shared foreground pixels divided
    by the sum of the foreground pixel counts. If neither input has foreground,
    the score is 1.0. If only one input has foreground, the score is 0.0.
    """
    pred, ref = _label_pair(predicted, reference)
    return float(_native.foreground_dice(*_flat_u32(pred, ref)))


def instance_f1(
    predicted: ArrayLike, reference: ArrayLike, *, iou_threshold: float = 0.5
) -> float:
    """Return the F1 score for one-to-one matches between instances.

    Inputs must have the same shape and contain nonnegative integers. Zero is
    background. Each distinct positive label is one instance, even if its
    pixels are disconnected. The label IDs do not need to agree across inputs.

    Intersection over union (IoU) is the shared size divided by the union size
    of two instances. A pair is eligible if its IoU is at least
    ``iou_threshold``, which must be in [0, 1]. At zero, even disjoint pairs
    are eligible. The score is twice the maximum number of one-to-one matches
    divided by the total number of instances in both inputs.

    If neither input has instances, the score is 1.0. If only one input has
    instances, the score is 0.0.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1 inclusive")
    pred, ref = _label_pair(predicted, reference)
    return float(_native.instance_f1(*_flat_u32(pred, ref), iou_threshold))


def _flat_u32(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validated label arrays flattened row-major as contiguous uint64."""
    first = np.ascontiguousarray(pred.ravel(), dtype=np.uint64)
    second = np.ascontiguousarray(ref.ravel(), dtype=np.uint64)
    return first, second
