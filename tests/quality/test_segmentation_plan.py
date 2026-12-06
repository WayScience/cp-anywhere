"""QuPath-style channel roles and targets over AutoSegment (additive)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import autosegment, quality
from cp_anywhere import segmentation_plan as sp


def _channels() -> list[dict[str, object]]:
    return [
        {"image": "DAPI", "role": "nuclear", "marker": "DAPI"},
        {"image": "Membrane", "role": "membrane", "marker": "WGA"},
    ]


NUCLEUS_RADIUS = 9
MEMBRANE_RADIUS = 14


def _field(seed: float) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((72, 96))
    nuclei = 0.03 + 0.7 * (
        (np.hypot(y - 12, x - 10) < NUCLEUS_RADIUS)
        | (np.hypot(y - 40, x - 70) < NUCLEUS_RADIUS)
    )
    membrane = (
        0.05
        + 0.1 * x / 96
        + 0.0001 * seed * y
        + 0.4 * (np.hypot(y - 12, x - 10) < MEMBRANE_RADIUS)
        + 0.4 * (np.hypot(y - 40, x - 70) < MEMBRANE_RADIUS)
    )
    return nuclei, membrane


def _sample(seed: float) -> dict[str, dict[str, np.ndarray]]:
    nuclei, membrane = _field(seed)
    return {"site": {"DAPI": nuclei, "Membrane": membrane}}


def _profile() -> quality.QcProfile:
    return quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[
            quality.QcCriterion(c, "PercentMaximal", maximum=100.0)
            for c in ("DAPI", "Membrane")
        ],
    )


def test_roles_and_targets_map_onto_untyped_auto() -> None:
    sample = _sample(1.0)
    plan = sp.auto_segment(sample, channels=_channels(), quality_profile=_profile())
    base = autosegment.auto(
        sample,
        channels={"nuclei": "DAPI", "cells": "Membrane"},
        quality_profile=_profile(),
    )
    assert plan.result.status == base.status
    labels = plan.segment(sample)
    plain = base.segment(sample)
    for target in ("nuclei", "cells", "cytoplasm"):
        np.testing.assert_array_equal(
            labels["site"][target], plain["site"].__getattribute__(target)
        )
    assert plan.plan["selected"] == (
        base.selected_pipeline_name,
        base.selected_parameters,
    )


def test_plan_records_provenance_and_saves(tmp_path: Path) -> None:
    plan = sp.auto_segment(
        _sample(1.0), channels=_channels(), quality_profile=_profile()
    )
    assert plan.plan["plan_version"] == sp.PLAN_VERSION
    assert plan.plan["channels"] == {"nuclei": "DAPI", "cells": "Membrane"}
    assert plan.plan["channel_roles"] == {"membrane": "Membrane", "nuclear": "DAPI"}
    assert plan.provenance["cp_anywhere_version"]
    assert plan.relationships and all(
        {"nuclei", "cells"} <= set(entry) for entry in plan.relationships
    )
    path = tmp_path / "plan.json"
    plan.save(path)
    saved = json.loads(path.read_text())
    assert saved["plan"]["plan_version"] == sp.PLAN_VERSION
    assert saved["selected"] == [
        plan.result.selected_pipeline_name,
        plan.result.selected_parameters,
    ]


def test_roles_are_validated_and_requested_targets_supported() -> None:
    with pytest.raises(ValueError, match="role"):
        sp.auto_segment(
            _sample(1.0),
            channels=[{"image": "DAPI", "role": "nucleus"}],
            quality_profile=_profile(),
        )
    with pytest.raises(NotImplementedError, match="puncta"):
        sp.auto_segment(
            _sample(1.0),
            channels=_channels(),
            targets=("nuclei", "puncta"),
            quality_profile=_profile(),
        )
    with pytest.raises(ValueError, match="cells"):
        sp.auto_segment(
            _sample(1.0),
            channels=[{"image": "DAPI", "role": "nuclear"}],
            targets=("nuclei", "cells"),
            quality_profile=_profile(),
        )
    with pytest.raises(NotImplementedError, match="brightfield"):
        sp.auto_segment(
            _sample(1.0),
            channels=_channels(),
            modality="brightfield",
            quality_profile=_profile(),
        )


def test_prefer_classical_constraint_selects_only_classical() -> None:
    plan = sp.auto_segment(
        _sample(1.0),
        channels=_channels(),
        quality_profile=_profile(),
        constraints={"prefer_classical": True},
    )
    assert plan.result.selected_pipeline_name in ("classical", "classical_staining")
