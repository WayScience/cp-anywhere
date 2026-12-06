"""The native label metrics must match the original numpy reference."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from cp_anywhere import _native

THRESHOLDS = (0.0, 0.3, 0.5, 0.9)


def _oracle_dice(predicted: np.ndarray, reference: np.ndarray) -> float:
    left = predicted != 0
    right = reference != 0
    total = np.count_nonzero(left) + np.count_nonzero(right)
    return 1.0 if total == 0 else 2 * np.count_nonzero(left & right) / total


def _maximum_matches(
    predicted: np.ndarray, reference: np.ndarray, iou_threshold: float
) -> int:
    """Maximum one-to-one eligible matches: the pre-delegation numpy oracle."""
    pred_labels, pred_sizes = np.unique(predicted[predicted != 0], return_counts=True)
    ref_labels, ref_sizes = np.unique(reference[reference != 0], return_counts=True)
    overlap = (predicted != 0) & (reference != 0)
    if not overlap.any():
        return 0
    pred_index = np.searchsorted(pred_labels, predicted[overlap])
    ref_index = np.searchsorted(ref_labels, reference[overlap])
    pairs, intersections = np.unique(
        np.column_stack((pred_index, ref_index)), axis=0, return_counts=True
    )
    unions = pred_sizes[pairs[:, 0]] + ref_sizes[pairs[:, 1]] - intersections
    eligible = pairs[intersections / unions >= iou_threshold]
    neighbors: dict[int, list[int]] = {}
    for left, right in eligible.tolist():
        neighbors.setdefault(int(left), []).append(int(right))
    matched: dict[int, int] = {}
    for left in neighbors:
        frontier: deque[tuple[int, int | None]] = deque([(left, None)])
        predecessor: dict[int, tuple[int, int | None]] = {}
        while frontier:
            current_left, previous = frontier.popleft()
            for right in neighbors[current_left]:
                if right in predecessor:
                    continue
                predecessor[right] = current_left, previous
                if right in matched:
                    frontier.append((matched[right], right))
                    continue
                current: int | None = right
                while current is not None:
                    owner, previous = predecessor[current]
                    matched[current] = owner
                    current = previous
                break
            else:
                continue
            break
    return len(matched)


def _oracle_f1(
    predicted: np.ndarray, reference: np.ndarray, iou_threshold: float
) -> float:
    pred_labels, _ = np.unique(predicted[predicted != 0], return_counts=True)
    ref_labels, _ = np.unique(reference[reference != 0], return_counts=True)
    if pred_labels.size + ref_labels.size == 0:
        return 1.0
    total = pred_labels.size + ref_labels.size
    if iou_threshold == 0.0:
        return 2 * min(pred_labels.size, ref_labels.size) / total
    return 2 * _maximum_matches(predicted, reference, iou_threshold) / total


def _sample(seed: int) -> tuple[np.ndarray, np.ndarray]:
    # The binding contract is contiguous uint64 label arrays.
    rng = np.random.default_rng(seed)
    shape = tuple(rng.integers(2, 9, size=2))
    predicted = np.ascontiguousarray(rng.integers(0, 4, size=shape), dtype=np.uint64)
    reference = np.ascontiguousarray(rng.integers(0, 4, size=shape), dtype=np.uint64)
    if seed % 4 == 0:
        predicted = np.zeros(shape, dtype=np.uint64)
    if seed % 4 == 1:
        reference = np.zeros(shape, dtype=np.uint64)
    return predicted, reference


@pytest.mark.parametrize("seed", range(48))
def test_native_metrics_match_the_numpy_oracle(seed: int) -> None:
    predicted, reference = _sample(seed)
    assert _native.foreground_dice(predicted, reference) == pytest.approx(
        _oracle_dice(predicted, reference)
    )
    for threshold in THRESHOLDS:
        assert _native.instance_f1(predicted, reference, threshold) == pytest.approx(
            _oracle_f1(predicted, reference, threshold)
        )


def test_the_native_surface_takes_contiguous_uint64() -> None:
    predicted = np.ascontiguousarray([[1, 1], [2, 2]], dtype=np.uint64)
    reference = np.ascontiguousarray([[1, 1], [1, 1]], dtype=np.uint64)
    assert _native.foreground_dice(predicted, reference) == pytest.approx(1.0)
    # A float64 array is Python-wrapper validation's business; passed
    # directly the binding rejects the dtype conversion.
    with pytest.raises(TypeError):
        _native.foreground_dice(
            np.array([[1.5]], dtype=np.float64),
            predicted,
        )
