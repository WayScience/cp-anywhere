"""Compare whole-cell methods on fixed nuclei: behavior of the opt-in step."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from cp_anywhere import _native, autosegment, quality

if TYPE_CHECKING:
    from pathlib import Path

    _Data = tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]

_SIZE = 96
_CENTERS = ((24, 24), (24, 48), (70, 24), (70, 70))
_NUCLEUS_RADIUS = 6
_CELL_RADIUS = 14
_FIELDS = ("f1", "f2")
_METHODS = ("propagation", "watershed_gradient", "distance_n")
_CANDIDATES = 5  # distance_n ignores the log transform, so it appears once
_ALL_CANDIDATES = 7  # three methods with and without log, plus distance_n
_CHANNELS = {"nuclei": "DNA", "cells": "AGP"}
_MIN_CELLS = 20


def _field(shift: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rows, cols = np.indices((_SIZE, _SIZE))
    distance = np.stack([np.hypot(rows - r, cols - c) for r, c in _CENTERS])
    nearest = distance.argmin(axis=0)
    inside = distance.min(axis=0) <= _CELL_RADIUS
    truth = np.where(inside, nearest + 1, 0).astype(np.int64)
    nuclei = np.where(distance.min(axis=0) <= _NUCLEUS_RADIUS, 0.8, 0.05)
    rng = np.random.default_rng(shift)
    cells = np.where(inside, 0.6, 0.05) + rng.normal(0, 0.01, nuclei.shape)
    return {"DNA": nuclei, "AGP": cells}, truth


@pytest.fixture(scope="module")
def data() -> _Data:
    images, reference = {}, {}
    for number, name in enumerate(_FIELDS):
        images[name], truth = _field(number)
        reference[name] = {"cells": truth}
    return images, reference


def _compare(data: _Data, **kwargs: Any) -> autosegment.CellComparison:  # noqa: ANN401
    images, _ = data
    return autosegment.compare_cell_methods(
        autosegment.ClassicalPipeline(),
        images,
        channels=_CHANNELS,
        methods=_METHODS,
        **kwargs,
    )


def test_every_method_and_log_choice_is_a_candidate_and_the_baseline_leads(
    data: _Data,
) -> None:
    comparison = _compare(data)
    labels = [c.label for c in comparison.candidates]
    assert len(labels) == _CANDIDATES
    assert len(set(labels)) == len(labels)
    assert comparison.candidates[0].is_baseline
    assert comparison.candidates[0].label == "propagation, log"
    assert "watershed_gradient, log" in labels
    assert "watershed_gradient" in labels


def test_nuclei_are_segmented_once_per_field(
    data: _Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    original = autosegment.ClassicalPipeline.run_nuclei

    def counting(self: autosegment.ClassicalPipeline, image: object) -> object:
        calls.append(1)
        return original(self, image)

    monkeypatch.setattr(autosegment.ClassicalPipeline, "run_nuclei", counting)
    _compare(data)
    assert len(calls) == len(_FIELDS)


def test_reference_scores_and_rank_agreement_are_reported_only_with_a_reference(
    data: _Data,
) -> None:
    _, reference = data
    without = _compare(data)
    assert all(c.reference is None for c in without.candidates)
    assert without.rank_agreement == {}
    with_reference = _compare(data, reference=reference)
    first = with_reference.candidates[0].reference
    assert first is not None
    assert 0.0 <= first.dice <= 1.0
    assert set(first.classes) == {"isolated", "touching"}
    assert set(with_reference.rank_agreement) == {"current", "proposed"}


def test_the_current_score_uses_the_same_ranking_rule_as_the_search(
    data: _Data,
) -> None:
    images, _ = data
    comparison = _compare(data)
    pipeline = autosegment.ClassicalPipeline()
    outcomes = {
        name: pipeline.run(images[name]["DNA"], images[name]["AGP"]) for name in _FIELDS
    }
    expected = autosegment._score_trial(outcomes)
    assert comparison.candidates[0].current_score == pytest.approx(expected)


def test_the_recommendation_never_switches_the_baseline_on_its_own(
    data: _Data, tmp_path: Path
) -> None:
    comparison = _compare(data, reference=data[1])
    assert comparison.recommendation.startswith(("Keep the baseline", "Review"))
    assert "Keep the baseline" in comparison.recommendation
    target = tmp_path / "cells.md"
    comparison.report(target)
    text = target.read_text(encoding="utf-8")
    assert "propagation" in text
    assert "Baseline" in text
    assert "isolated" in text
    assert "touching" in text
    assert "<html" not in text.lower()
    assert json.dumps(comparison.to_dict(), allow_nan=False)
    assert comparison.to_dict()["candidates"][0]["label"] == "propagation, log"


def test_extra_settings_join_the_grid_after_the_methods(data: _Data) -> None:
    extra = [
        {"cells_method": "propagation", "cells_regularization_factor": 0.1},
        {"cells_method": "distance_n", "cells_distance_to_dilate": 6.0},
    ]
    comparison = _compare(data, settings=extra)
    labels = [c.label for c in comparison.candidates]
    assert labels[-2:] == ["setting 1", "setting 2"]
    assert len(labels) == _CANDIDATES + len(extra)
    assert comparison.candidates[-2].parameters == extra[0]
    assert comparison.candidates[0].label == "propagation, log"


def test_known_nuclei_are_used_as_given_and_never_segmented(
    data: _Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    images, reference = data
    blank = {
        name: {**fields, "DNA": np.zeros((_SIZE, _SIZE))}
        for name, fields in images.items()
    }
    seeds = {}
    for name, truth in ((n, r["cells"]) for n, r in reference.items()):
        rows, cols = np.indices(truth.shape)
        seeds[name] = np.where(
            np.hypot(rows - _CENTERS[0][0], cols - _CENTERS[0][1]) <= _NUCLEUS_RADIUS,
            1,
            0,
        ).astype(np.int64)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("nuclei must not be segmented")

    monkeypatch.setattr(autosegment.ClassicalPipeline, "run_nuclei", refuse)
    comparison = autosegment.compare_cell_methods(
        autosegment.ClassicalPipeline(),
        blank,
        channels=_CHANNELS,
        methods=_METHODS,
        nuclei=seeds,
        reference=reference,
    )
    assert len(comparison.candidates) == _CANDIDATES
    # One nucleus per field, so a candidate can match at most that one cell.
    assert all(
        c.reference is not None and c.reference.dice < 1.0
        for c in comparison.candidates
    )


def test_known_nuclei_must_fit_the_images(data: _Data) -> None:
    images, _ = data
    good = {name: np.ones((_SIZE, _SIZE), dtype=np.int64) for name in images}
    with pytest.raises(ValueError, match="same fields"):
        _compare(data, nuclei={"f1": good["f1"]})
    with pytest.raises(ValueError, match="size of the image"):
        _compare(data, nuclei={**good, "f1": np.ones((4, 4), dtype=np.int64)})
    with pytest.raises(ValueError, match="size of the image"):
        _compare(data, nuclei={**good, "f1": good["f1"].astype(float)})
    with pytest.raises(ValueError, match="negative"):
        _compare(data, nuclei={**good, "f1": -good["f1"]})


def test_a_border_rule_is_recorded_in_the_result(data: _Data) -> None:
    images, _ = data
    pipeline = replace(
        autosegment.ClassicalPipeline(),
        policy=autosegment.ObjectPolicy(cells_discard_edge=True),
    )
    comparison = autosegment.compare_cell_methods(
        pipeline, images, channels=_CHANNELS, methods=_METHODS
    )
    assert comparison.cells_discard_edge is True


def test_a_search_result_compares_from_its_own_starting_point(data: _Data) -> None:
    images, _ = data
    result = autosegment.auto(
        images,
        channels=_CHANNELS,
        quality_profile=quality.QcProfile.from_criteria(
            name="test",
            version="v1",
            criteria=[
                quality.QcCriterion(
                    channel="DNA", metric="PercentMaximal", maximum=100.0
                )
            ],
        ),
        pipelines=("classical",),
        trials=3,
        seed=1,
    )
    comparison = result.compare_cell_methods(images)
    assert len(comparison.candidates) == _ALL_CANDIDATES
    assert comparison.candidates[0].label == "propagation, log"
    assert comparison.candidates[0].is_baseline


# The judging rules live in the shared core. These drive it with made-up checks.


def _cells(n: int, spill: float) -> dict[str, list[Any]]:
    return {
        "missed": [0.0] * n,
        "spill": [spill] * n,
        "inner": [None] * n,
        "edge_hi": [None] * n,
    }


def _field_data(
    isolated: tuple[int, float],
    touching: tuple[int, float],
    *,
    splits: int = 0,
    merges: int = 0,
    reference: bool = False,
) -> dict[str, Any]:
    """Class scores are ``1 - spill``, since the edge and inner parts are absent."""
    (n_iso, s_iso), (n_touch, s_touch) = isolated, touching
    parts = [_cells(n_iso, 1 - s_iso), _cells(n_touch, 1 - s_touch)]
    field: dict[str, Any] = {
        "crowded": [False] * n_iso + [True] * n_touch,
        **{key: parts[0][key] + parts[1][key] for key in parts[0]},
        "reference": None,
    }
    if reference:
        n = n_iso + n_touch
        field["reference"] = {
            "dice": 0.9,
            "f1": 0.9,
            "touching": [False] * n_iso + [True] * n_touch,
            "matched": [True] * n,
            "split": [i < splits for i in range(n)],
            "merged": [i < merges for i in range(n)],
        }
    return field


def _judge(base: dict[str, Any], other: dict[str, Any]) -> tuple[str, list[str]]:
    request = {
        "cells_discard_edge": False,
        "crowded_spacing": 3.0,
        "candidates": [
            {
                "label": "base",
                "parameters": {},
                "is_baseline": True,
                "current_score": 1.0,
                "fields": [base],
            },
            {
                "label": "other",
                "parameters": {},
                "is_baseline": False,
                "current_score": 1.0,
                "fields": [other],
            },
        ],
    }
    result = json.loads(_native.assemble_cell_comparison(json.dumps(request)))
    row = result["candidates"][1]
    return row["verdict"], row["notes"]


def test_helping_isolated_but_hurting_touching_cells_is_flagged_for_review() -> None:
    base = _field_data((_MIN_CELLS, 0.70), (_MIN_CELLS, 0.70))
    mixed = _field_data((_MIN_CELLS, 0.80), (_MIN_CELLS, 0.60))
    verdict, notes = _judge(base, mixed)
    assert verdict == "review"
    assert any("touching" in note for note in notes)


def test_a_clear_gain_everywhere_is_better_but_small_changes_are_not() -> None:
    base = _field_data((_MIN_CELLS, 0.70), (_MIN_CELLS, 0.70))
    assert (
        _judge(base, _field_data((_MIN_CELLS, 0.80), (_MIN_CELLS, 0.75)))[0] == "better"
    )
    assert (
        _judge(base, _field_data((_MIN_CELLS, 0.71), (_MIN_CELLS, 0.69)))[0]
        == "no clear difference"
    )
    assert (
        _judge(base, _field_data((_MIN_CELLS, 0.50), (_MIN_CELLS, 0.50)))[0] == "worse"
    )


def test_a_better_score_that_adds_splits_or_merges_needs_review() -> None:
    base = _field_data((_MIN_CELLS, 0.70), (_MIN_CELLS, 0.70), reference=True)
    split = _field_data(
        (_MIN_CELLS, 0.85), (_MIN_CELLS, 0.85), splits=2, reference=True
    )
    verdict, notes = _judge(base, split)
    assert verdict == "review"
    assert any("0 -> 2" in note for note in notes)


def test_too_few_cells_is_weak_evidence_not_a_win() -> None:
    base = _field_data((3, 0.70), (3, 0.70))
    verdict, notes = _judge(base, _field_data((3, 0.90), (3, 0.90)))
    assert verdict == "weak evidence"
    assert any(str(_MIN_CELLS) in note for note in notes)


def test_splits_and_merges_in_a_tiny_reference_class_are_not_judged() -> None:
    few = 3  # touching reference cells: too few to judge
    flags = [False] * (2 * _MIN_CELLS - few) + [True] * few
    base = _field_data((_MIN_CELLS, 0.70), (_MIN_CELLS, 0.70), reference=True)
    other = _field_data((_MIN_CELLS, 0.90), (_MIN_CELLS, 0.90), reference=True)
    for field in (base, other):
        field["reference"]["touching"] = flags
    other["reference"]["split"] = [False] * (2 * _MIN_CELLS - few) + [True] * few
    assert _judge(base, other)[0] == "better"
    # The same splits among plenty of reference cells do count.
    other["reference"]["touching"] = [False] * _MIN_CELLS + [True] * _MIN_CELLS
    base["reference"]["touching"] = [False] * _MIN_CELLS + [True] * _MIN_CELLS
    other["reference"]["split"] = [False] * _MIN_CELLS + [True] * _MIN_CELLS
    assert _judge(base, other)[0] == "review"


def test_the_recommendation_lists_every_better_candidate_not_just_one() -> None:
    request = {
        "cells_discard_edge": False,
        "crowded_spacing": 3.0,
        "candidates": [
            {
                "label": label,
                "parameters": {},
                "is_baseline": label == "base",
                "current_score": 1.0,
                "fields": [_field_data((_MIN_CELLS, score), (_MIN_CELLS, score))],
            }
            for label, score in (("base", 0.6), ("a", 0.8), ("b", 0.9))
        ],
    }
    result = json.loads(_native.assemble_cell_comparison(json.dumps(request)))
    assert "a, b" in result["recommendation"]
    assert "Keep the baseline" in result["recommendation"]
