"""Segmentation scores with explicit meanings, for the benchmark tables.

Every score compares a predicted label image with a reference label image. Objects
are matched by overlap, never by label number. Zero is background.

- ``f1``, ``precision``, ``recall``: one-to-one matches with intersection over
  union (IoU) of at least 0.5. ``f1_075`` uses 0.75. A reference object counts as
  found once, and so does a predicted object.
- ``dice``, ``iou``: foreground against foreground, ignoring which object a pixel
  belongs to.
- ``mean_best_iou``: for each reference object, the IoU with the predicted object
  it overlaps best (zero if none), averaged over reference objects.
- ``merge_rate``, ``split_rate``, ``matched_rate``: shares of reference objects
  that do not touch the image border. Merged: one predicted object covers most of
  this object and most of another. Split: two or more predicted objects each lie
  mostly inside it. See ``cp_anywhere._cell_boundary.reference_matches``.
- ``boundary_f1``: the share of boundary pixels within ``tolerance_px`` (square
  window) of a boundary pixel of the other label image, as the harmonic mean of
  both directions. A boundary pixel is a labeled pixel next to a different label.
- ``count_error``: predicted minus reference object count, and its relative size.
- ``confluence_error``: predicted minus reference foreground fraction.

A score that cannot be computed (for example precision with no predictions) is
``nan``, not zero, so it cannot pass for a bad result.
"""

from __future__ import annotations

import math

import numpy as np

from cp_anywhere._cell_boundary import reference_matches
from cp_anywhere.segmentation_metrics import foreground_dice, instance_f1

NAN = float("nan")
TOLERANCE_PX = 2


def _count(labels: np.ndarray) -> int:
    return int(np.unique(labels[labels > 0]).size)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else NAN


def boundary(labels: np.ndarray) -> np.ndarray:
    """Labeled pixels with a 4-neighbor that has a different label."""
    padded = np.pad(labels, 1, mode="edge")
    center = padded[1:-1, 1:-1]
    edge = np.zeros(labels.shape, dtype=bool)
    for shifted in (
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    ):
        edge |= shifted != center
    return edge & (labels > 0)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Grow a boolean mask by ``radius`` pixels in a square window."""
    grown = mask.copy()
    rows, cols = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            grown[max(dy, 0) : rows + min(dy, 0), max(dx, 0) : cols + min(dx, 0)] |= (
                mask[max(-dy, 0) : rows + min(-dy, 0), max(-dx, 0) : cols + min(-dx, 0)]
            )
    return grown


def boundary_scores(
    predicted: np.ndarray, reference: np.ndarray, tolerance_px: int = TOLERANCE_PX
) -> dict[str, float]:
    pred_edge, ref_edge = boundary(predicted), boundary(reference)
    if not pred_edge.any() or not ref_edge.any():
        both_empty = not pred_edge.any() and not ref_edge.any()
        value = 1.0 if both_empty else 0.0
        return {
            "boundary_precision": value,
            "boundary_recall": value,
            "boundary_f1": value,
        }
    precision = float(
        (pred_edge & dilate(ref_edge, tolerance_px)).sum() / pred_edge.sum()
    )
    recall = float((ref_edge & dilate(pred_edge, tolerance_px)).sum() / ref_edge.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
    }


def mean_best_iou(predicted: np.ndarray, reference: np.ndarray) -> float:
    """Average over reference objects of the best IoU with any predicted object."""
    ref_ids = np.unique(reference[reference > 0])
    if ref_ids.size == 0:
        return NAN
    area_ref = np.bincount(reference.ravel().astype(np.int64))
    area_pred = np.bincount(predicted.ravel().astype(np.int64))
    both = (reference > 0) & (predicted > 0)
    best = np.zeros(area_ref.size)
    if both.any():
        stride = int(predicted.max()) + 1
        codes, shared = np.unique(
            reference[both].astype(np.int64) * stride + predicted[both],
            return_counts=True,
        )
        ref_of, pred_of = np.divmod(codes, stride)
        union = area_ref[ref_of] + area_pred[pred_of] - shared
        np.maximum.at(best, ref_of, shared / union)
    return float(best[ref_ids].mean())


def foreground_scores(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Pixel agreement of two foregrounds. Works with binary reference masks."""
    pred, ref = predicted > 0, reference > 0
    shared = float((pred & ref).sum())
    union = float((pred | ref).sum())
    return {
        "dice": foreground_dice(pred.astype(np.uint8), ref.astype(np.uint8)),
        "iou": shared / union if union else 1.0,
        "pixel_precision": _ratio(shared, float(pred.sum())),
        "pixel_recall": _ratio(shared, float(ref.sum())),
        "confluence_error": float(pred.mean() - ref.mean()),
    }


def instance_scores(
    predicted: np.ndarray, reference: np.ndarray, tolerance_px: int = TOLERANCE_PX
) -> dict[str, float]:
    """Every instance score for one field. See the module notes for meanings."""
    n_pred, n_ref = _count(predicted), _count(reference)
    f1 = instance_f1(predicted, reference)
    true_positives = f1 * (n_pred + n_ref) / 2
    matches = reference_matches(predicted, reference)
    found = len(matches["ids"])
    scores = {
        "n_pred": float(n_pred),
        "n_ref": float(n_ref),
        "count_error": float(n_pred - n_ref),
        "relative_count_error": _ratio(float(n_pred - n_ref), float(n_ref)),
        "f1": f1,
        "f1_075": instance_f1(predicted, reference, iou_threshold=0.75),
        "precision": _ratio(true_positives, n_pred),
        "recall": _ratio(true_positives, n_ref),
        "mean_best_iou": mean_best_iou(predicted, reference),
        "matched_rate": _ratio(sum(matches["matched"]), found),
        "split_rate": _ratio(sum(matches["split"]), found),
        "merge_rate": _ratio(sum(matches["merged"]), found),
        **foreground_scores(predicted, reference),
        **boundary_scores(predicted, reference, tolerance_px),
    }
    return {key: (NAN if math.isinf(v) else v) for key, v in scores.items()}
