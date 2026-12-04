"""Compare segmentation label arrays against a reference."""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike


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
    pred_foreground = pred != 0
    ref_foreground = ref != 0
    total = np.count_nonzero(pred_foreground) + np.count_nonzero(ref_foreground)
    if not total:
        return 1.0
    return 2 * np.count_nonzero(pred_foreground & ref_foreground) / total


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
    pred_foreground = pred != 0
    ref_foreground = ref != 0
    pred_labels, pred_sizes = np.unique(pred[pred_foreground], return_counts=True)
    ref_labels, ref_sizes = np.unique(ref[ref_foreground], return_counts=True)
    total = pred_labels.size + ref_labels.size
    if not total:
        return 1.0
    if iou_threshold == 0.0:
        return 2 * min(pred_labels.size, ref_labels.size) / total

    overlap = pred_foreground & ref_foreground
    if not overlap.any():
        return 0.0
    # Count only observed foreground pairs, with compact indices for each side.
    # Keeping the label types separate prevents promotion of mixed integers to float.
    pred_index = np.searchsorted(pred_labels, pred[overlap])
    ref_index = np.searchsorted(ref_labels, ref[overlap])
    pairs, intersections = np.unique(
        np.column_stack((pred_index, ref_index)), axis=0, return_counts=True
    )
    unions = pred_sizes[pairs[:, 0]] + ref_sizes[pairs[:, 1]] - intersections
    eligible = pairs[intersections / unions >= iou_threshold]
    neighbors: dict[int, list[int]] = {}
    for left, right in eligible.tolist():
        neighbors.setdefault(left, []).append(right)

    matched: dict[int, int] = {}
    for left in neighbors:
        _augment(left, neighbors, matched)
    return 2 * len(matched) / total


def _augment(
    start: int, neighbors: dict[int, list[int]], matched: dict[int, int]
) -> None:
    """Find an augmenting path from an unmatched prediction, if one exists."""
    frontier: deque[tuple[int, int | None]] = deque([(start, None)])
    predecessor: dict[int, tuple[int, int | None]] = {}
    while frontier:
        left, previous = frontier.popleft()
        for right in neighbors[left]:
            if right in predecessor:
                continue
            predecessor[right] = left, previous
            if right in matched:
                frontier.append((matched[right], right))
                continue
            # The path ends at a free reference. Flip its matches from end to start.
            current: int | None = right
            while current is not None:
                left, previous = predecessor[current]
                matched[current] = left
                current = previous
            return
