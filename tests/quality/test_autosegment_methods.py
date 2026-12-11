"""AutoSegment method selection and fixed object policies."""

from __future__ import annotations

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import autosegment, quality

DIAMETER = 18.0
SIZE_RANGE = (0.75, 1.25)
RADIUS = 9
SMALL_RADIUS = 5


def field() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((80, 96))
    dna = 0.03 + 0.8 * (
        (np.hypot(y - 13, x - 2) < RADIUS)
        | (np.hypot(y - 32, x - 30) < RADIUS)
        | (np.hypot(y - 58, x - 70) < RADIUS)
        | (np.hypot(y - 23, x - 73) < SMALL_RADIUS)
    )
    return dna, 0.05 + 0.0001 * x


def profile() -> quality.QcProfile:
    return quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
    )


def test_classical_pipeline_runs_chosen_methods() -> None:
    dna, cells = field()
    params = {
        "nuclei_threshold": "li",
        "nuclei_unclump_method": "intensity",
        "nuclei_watershed_method": "intensity",
        "cells_method": "distance_n",
    }
    pipeline = autosegment.ClassicalPipeline(overrides=params)
    outcome = pipeline.run(dna, cells)
    primary = cp.identify_primary_objects(
        dna,
        threshold="li",
        min_diameter=10,
        unclump_method="intensity",
        watershed_method="intensity",
    )
    expected = cp.identify_secondary_objects(
        cells,
        primary.labels,
        primary_labels_in=primary.unedited_labels,
        method="distance_n",
    )
    np.testing.assert_array_equal(outcome.cells, expected.labels)
    np.testing.assert_array_equal(outcome.nuclei, primary.labels)


def test_mixed_search_reaches_each_cell_method() -> None:
    samples = [
        autosegment._sample_parameters(seed, autosegment.CLASSICAL_PARAMETER_SPACE)
        for seed in range(64)
    ]
    assert {p["cells_method"] for p in samples} == {
        "propagation",
        "watershed_gradient",
        "watershed_image",
        "distance_n",
    }
    assert {p["cells_log_transform"] for p in samples} == {False, True}


def test_fixed_policies_apply_in_selection_and_replay() -> None:
    dna, cells = field()
    channels = {"nuclei": "DNA", "cells": "Cell"}
    sample = {name: {"DNA": dna, "Cell": cells} for name in ("a", "b")}
    result = autosegment.auto(
        sample,
        channels=channels,
        quality_profile=profile(),
        pixel_size_um=1.0,
        typical_diameter_um=DIAMETER,
        nuclei_exclude_border=True,
        cells_discard_edge=True,
        nuclei_size_range_px=SIZE_RANGE,
    )
    outcome = result.segment(sample)["a"]
    assert outcome.nuclei[13, 2] == 0
    assert outcome.nuclei[23, 73] == 0
    assert outcome.nuclei[32, 30] > 0
    assert not outcome.cells[[0, -1], :].any()
    assert not outcome.cells[:, [0, -1]].any()


def test_size_bounds_do_not_freeze_the_declumping_scale() -> None:
    dna, _ = field()
    pipeline = autosegment.ClassicalPipeline(
        overrides={"nuclei_diameter_scale": 1.4},
        typical_diameter_px=DIAMETER,
    )
    unbounded = pipeline.run_nuclei(dna)
    bounded = autosegment.ClassicalPipeline(
        overrides=pipeline.overrides,
        typical_diameter_px=DIAMETER,
        policy=autosegment.ObjectPolicy(nuclei_size_range_px=SIZE_RANGE),
    ).run_nuclei(dna)
    assert unbounded.size is not None and bounded.size is not None
    assert bounded.size.min_diameter == DIAMETER * SIZE_RANGE[0]
    assert bounded.size.smoothing_filter_size == pytest.approx(
        unbounded.size.smoothing_filter_size
    )
    assert bounded.size.maxima_suppression_size == pytest.approx(
        unbounded.size.maxima_suppression_size
    )


def test_size_off_with_calibration_warns() -> None:
    dna, cells = field()
    with pytest.warns(UserWarning, match="object_size='off'"):
        autosegment.auto(
            {"a": {"DNA": dna, "Cell": cells}},
            channels={"nuclei": "DNA", "cells": "Cell"},
            quality_profile=profile(),
            pixel_size_um=1.0,
            object_size="off",
            trials=1,
        )


def test_the_classical_default_switches_the_log_transform_on_for_cells() -> None:
    # HeLaCytoNuc, BBBC018, BBBC007 and BBBC020 all scored higher with it on.
    assert autosegment.ClassicalPipeline().defaults()["cells_log_transform"] is True
    assert autosegment.ClassicalPipeline().parameters()["cells_log_transform"] is True
    staining = autosegment.StainingAwarePipeline()
    assert staining.defaults()["cells_log_transform"] is True


def test_an_override_still_turns_the_log_transform_off() -> None:
    pipeline = autosegment.ClassicalPipeline(overrides={"cells_log_transform": False})
    assert pipeline.parameters()["cells_log_transform"] is False
