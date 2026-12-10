"""The staged benchmark's helpers: linking manual nuclei to cells, grid, intervals."""

from __future__ import annotations

import numpy as np

from scripts.validation import build_cell_benchmark as build
from scripts.validation import cell_stage_benchmark as stages

_GRID_SIZE = 7
_KEPT = 5
_SPLIT = 3
_TWO = 2


def _plane(*boxes: tuple[int, int, int, int, int]) -> np.ndarray:
    """Labeled squares as ``(row0, row1, col0, col1, label)``."""
    plane = np.zeros((20, 20), dtype=np.int64)
    for row0, row1, col0, col1, label in boxes:
        plane[row0:row1, col0:col1] = label
    return plane


def test_a_cell_is_kept_when_it_holds_most_of_a_nucleus() -> None:
    cells = _plane((0, 8, 0, 8, 5), (10, 18, 10, 18, 7))
    nuclei = _plane((2, 5, 2, 5, 1))
    kept = stages.linked_reference(nuclei, cells)
    assert set(np.unique(kept)) == {0, _KEPT}
    assert (kept == _KEPT).sum() == (cells == _KEPT).sum()


def test_a_nucleus_mostly_outside_every_cell_links_nothing() -> None:
    cells = _plane((0, 4, 0, 4, 3))
    nuclei = _plane((2, 10, 2, 10, 1))
    assert not stages.linked_reference(nuclei, cells).any()


def test_two_nuclei_in_one_cell_keep_that_cell_once() -> None:
    cells = _plane((0, 10, 0, 10, 2))
    nuclei = _plane((1, 3, 1, 3, 1), (6, 8, 6, 8, 2))
    assert np.array_equal(stages.linked_reference(nuclei, cells), cells)


def test_no_nuclei_means_no_linked_cells() -> None:
    cells = _plane((0, 5, 0, 5, 1))
    assert not stages.linked_reference(np.zeros_like(cells), cells).any()


def test_the_grid_starts_at_the_baseline_and_runs_distance_n_once() -> None:
    labels = [label for label, _ in stages.grid()]
    assert labels[0] == "propagation"
    assert len(labels) == len(set(labels)) == _GRID_SIZE
    assert labels.count("distance_n") == 1
    assert "watershed_gradient, log" in labels


def test_the_interval_is_repeatable_and_collapses_for_equal_scores() -> None:
    values = [0.2, 0.5, 0.9, 0.4]
    assert stages.interval(values) == stages.interval(values)
    mean, low, high = stages.interval(values)
    assert low <= mean <= high
    assert stages.interval([0.5] * 5) == (0.5, 0.5, 0.5)


def test_a_wrapped_label_on_far_apart_objects_is_split_by_connectivity() -> None:
    wrapped = _plane((0, 3, 0, 3, 7), (10, 13, 10, 13, 7), (15, 18, 0, 3, 8))
    split = build.split_disconnected(wrapped)
    assert len(np.unique(split[split > 0])) == _SPLIT
    assert ((split > 0) == (wrapped > 0)).all()
    assert split[1, 1] != split[11, 11]


def test_touching_pieces_of_one_label_stay_together() -> None:
    plane = _plane((0, 4, 0, 4, 5), (4, 8, 0, 4, 5))
    assert len(np.unique(build.split_disconnected(plane))) == _TWO


def test_known_nuclei_become_a_primary_result_as_given() -> None:
    nuclei = _plane((0, 3, 0, 3, 4), (8, 11, 8, 11, 9))
    primary = stages.fixed_primary(nuclei)
    assert primary.object_count == _TWO
    assert np.array_equal(primary.labels, nuclei)
    assert np.array_equal(primary.unedited_labels, nuclei)
