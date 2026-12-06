"""Fit nuclei and then cells against separated reference fields."""

from __future__ import annotations

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import autosegment, quality

NUCLEUS_RADIUS = 10
CELL_RADIUS = 15


def _inputs() -> tuple[
    dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]
]:
    y, x = np.indices((108, 108))
    distance = np.minimum.reduce(
        [np.hypot(y - cy, x - cx) for cy, cx in ((25, 25), (25, 78), (75, 50))]
    )
    dna = 0.02 + 0.65 * (distance < NUCLEUS_RADIUS)
    marker = 0.04 + 0.001 * np.cos(x) + 0.65 * (distance < CELL_RADIUS)
    nuclei = cp.identify_primary_objects(dna).labels
    cells = cp.identify_secondary_objects(
        marker, nuclei, method="distance_n", distance_to_dilate=5
    ).labels
    images = {k: {"DNA": dna, "Cell": marker} for k in ("a1", "a2", "b1", "b2")}
    labels = {k: {"nuclei": nuclei, "cells": cells} for k in images}
    return images, labels


def _profile() -> quality.QcProfile:
    return quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
    )


def test_reference_fit_scores_tuning_and_held_out_groups() -> None:
    images, labels = _inputs()
    # Deliberately different held-out cells: their score must not leak into tuning.
    labels["b1"]["cells"] = np.zeros_like(labels["b1"]["cells"])
    labels["b2"]["cells"] = np.zeros_like(labels["b2"]["cells"])
    result = autosegment.auto(
        images,
        channels={"nuclei": "DNA", "cells": "Cell"},
        quality_profile=_profile(),
        reference=labels,
        acquisition_groups={key: key[0] for key in images},
    )
    assert result.status == "selected"
    assert result.tuning_ids == ("a1", "a2")
    assert result.validation_ids == ("b1", "b2")
    assert result.reference_scores["tuning"]["nuclei_f1"] == 1.0
    assert result.reference_scores["held_out"]["nuclei_f1"] == 1.0
    assert result.reference_scores["tuning"]["cells_dice"] > 0.8  # noqa: PLR2004
    assert result.reference_scores["held_out"]["cells_dice"] == 0.0
    assert {row.phase for row in result.evaluations} >= {
        "nuclei_tuning",
        "cells_tuning",
        "held_out",
    }


def test_reference_fit_checks_every_cell_method_in_short_search() -> None:
    images, labels = _inputs()
    for image_id, image in images.items():
        target = cp.identify_secondary_objects(
            image["Cell"],
            labels[image_id]["nuclei"],
            method="distance_n",
        )
        labels[image_id]["cells"] = target.labels

    result = autosegment.auto(
        images,
        channels={"nuclei": "DNA", "cells": "Cell"},
        quality_profile=_profile(),
        reference=labels,
        trials=4,
    )
    assert result.selected_parameters is not None
    assert result.selected_parameters["cells_method"] == "distance_n"
    assert result.reference_scores["held_out"]["cells_dice"] == 1.0


def test_reference_requires_labels_for_all_accepted_images() -> None:
    images, labels = _inputs()
    del labels["b1"]
    with pytest.raises(ValueError, match="b1"):
        autosegment.auto(
            images,
            channels={"nuclei": "DNA", "cells": "Cell"},
            quality_profile=_profile(),
            reference=labels,
        )


def test_capability_ladder_separates_policy_from_threshold_changes() -> None:
    images, labels = _inputs()
    result = autosegment.auto(
        images,
        channels={"nuclei": "DNA", "cells": "Cell"},
        quality_profile=_profile(),
        reference=labels,
    )
    ladder = result.capability_ladder(
        {"b1": images["b1"]},
        labels,
        nuclei_size_range_px=(0.5, 1.5),
        threshold_overrides={"nuclei_threshold_range_min": 0.95},
    )
    assert list(ladder) == ["autoseg", "border", "size", "threshold"]
    assert ladder["autoseg"]["nuclei_f1"] == ladder["size"]["nuclei_f1"] == 1.0
    assert ladder["threshold"]["nuclei_f1"] == 0.0
