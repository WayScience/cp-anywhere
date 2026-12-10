"""The shared-Rust review, report, and config documents match Python byte for byte.

``_native.render_report``, ``review_apply``, ``new_review`` and
``segmentation_config_json`` take the evidence a finished
``autosegment.auto`` run holds and must write exactly what
``AutoSegmentResult.report``, ``save_review`` and ``save`` write.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import _native, autosegment, quality

# Sibling test helpers are imported by path. The node checks run this file
# outside pytest, and the CellProfiler checkout ships its own `tests` package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_auto_classical_parity import case

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/cppipe/secondary_border_discard/watershed_image.cppipe"
)
MODES = ("unsized", "estimated", "explicit", "reference", "blocked")
MODELS = ("stardist", "instanseg", "splinedist", "cellpose")
NUCLEUS_RADIUS = 8.0
CELL_RADIUS = 12.0


class FixedNow:
    """Stands in for ``datetime`` so decisions carry caller-supplied stamps."""

    stamps: ClassVar[list[str]] = []

    def __init__(self, text: str) -> None:
        self.text = text

    def isoformat(self) -> str:
        return self.text

    @classmethod
    def now(cls, _tz: object = None) -> FixedNow:
        return cls(cls.stamps.pop(0))


def write_text(method: Callable[[Path], None], tmp_path: Path) -> str:
    path = tmp_path / "out"
    method(path)
    return path.read_text()


def evidence_for(result: autosegment.AutoSegmentResult) -> dict[str, Any]:
    """The report evidence a caller reads off a finished run."""
    return {
        "status": result.status,
        "selected_pipeline_name": result.selected_pipeline_name,
        "selected_parameters": result.selected_parameters,
        "stage0_profile": {
            "name": result.stage0.profile_name,
            "version": result.stage0.profile_version,
        },
        "stage0": {
            report.image_id: {
                "status": report.status.name.lower(),
                "criteria_failed": report.criteria_failed,
            }
            for report in result.stage0.reports
        },
        "size": result.size.to_dict(),
        "candidates": [
            {
                "pipeline_name": name,
                "parameters": dict(trial.parameters),
                "score": trial.score,
            }
            for name, trial in result.candidates.items()
        ],
        "reference_scores": result.reference_scores,
        "channels": result.channels,
        "seed": result.seed,
        "cp_anywhere_version": result.cp_anywhere_version,
    }


def config_for(result: autosegment.AutoSegmentResult) -> dict[str, Any]:
    """The ``segmentation-config.json`` fields a caller reads off a run."""
    payload: dict[str, Any] = {
        "cp_anywhere_version": result.cp_anywhere_version,
        "status": result.status,
        "selected_pipeline": result.selected_pipeline_name,
        "parameters": result.selected_parameters,
        "channels": result.channels,
        "seed": result.seed,
        "stage0_accepted": list(result.stage0.accepted),
        "stage0_rejected": list(result.stage0.rejected),
        "stage0_review": list(result.stage0.review),
        "size": result.size.to_dict(),
        "reference_scores": result.reference_scores,
        "object_policy": {
            "nuclei_exclude_border": result.policy.nuclei_exclude_border,
            "cells_discard_edge": result.policy.cells_discard_edge,
            "nuclei_size_range_px": result.policy.nuclei_size_range_px,
        },
    }
    if result.cppipe is not None and result.selected_parameters is not None:
        pipeline = autosegment.ClassicalPipeline(
            overrides=result.selected_parameters, cppipe=result.cppipe
        )
        primary, secondary = pipeline.seeded_settings()
        payload["cppipe_settings"] = {
            "primary": primary,
            "secondary": secondary,
            "shrink_primary": result.cppipe.shrink_primary,
        }
    return payload


@pytest.fixture(scope="module")
def results() -> dict[str, autosegment.AutoSegmentResult]:
    return {mode: case(mode)[1] for mode in MODES}


@pytest.mark.parametrize("mode", MODES)
def test_config_matches_save(
    mode: str, results: dict[str, autosegment.AutoSegmentResult], tmp_path: Path
) -> None:
    result = results[mode]
    expected = write_text(result.save, tmp_path)
    assert _native.segmentation_config_json(json.dumps(config_for(result))) == expected


@pytest.mark.parametrize("model", MODELS)
def test_config_model_blocks_match_save(
    model: str, results: dict[str, autosegment.AutoSegmentResult], tmp_path: Path
) -> None:
    result = dataclasses.replace(results["estimated"], selected_pipeline_name=model)
    expected = write_text(result.save, tmp_path)
    assert '"model"' in expected
    assert _native.segmentation_config_json(json.dumps(config_for(result))) == expected


def test_config_matches_save_for_a_cppipe_seeded_run(tmp_path: Path) -> None:
    plan = cp.load_pipeline(FIXTURE)
    y, x = np.indices((64, 64))
    distances = np.minimum(np.hypot(y - 6, x - 9), np.hypot(y - 36, x - 36))
    image = {
        "DNA": 0.03 + 0.8 * (distances < NUCLEUS_RADIUS),
        "Stain": 0.04 + 0.6 * (distances < CELL_RADIUS),
    }
    primary, secondary, _ = plan.run(image)
    profile = quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
    )
    result = autosegment.auto(
        {"site": image},
        channels={"nuclei": "DNA", "cells": "Stain"},
        quality_profile=profile,
        seed_cppipe=FIXTURE,
        trials=1,
        reference={
            "site": {
                "nuclei": primary["Nuclei"].labels,
                "cells": secondary["Cells"].labels,
            }
        },
    )
    expected = write_text(result.save, tmp_path)
    assert "cppipe_settings" in expected
    payload = config_for(result)
    assert "cppipe_settings" in payload
    assert _native.segmentation_config_json(json.dumps(payload)) == expected
    report = write_text(result.report, tmp_path)
    review = _native.new_review("optional", "not_reviewed")
    assert _native.render_report(json.dumps(evidence_for(result)), review) == report


@pytest.mark.parametrize("mode", MODES)
def test_report_matches_report(
    mode: str, results: dict[str, autosegment.AutoSegmentResult], tmp_path: Path
) -> None:
    result = results[mode]
    review = write_text(result.save_review, tmp_path)
    assert review == _native.new_review(result.review.review_mode, result.review.status)
    html = _native.render_report(json.dumps(evidence_for(result)), review)
    assert html == write_text(result.report, tmp_path)


def test_review_decisions_match_python(
    results: dict[str, autosegment.AutoSegmentResult],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = dataclasses.replace(
        results["explicit"],
        review=autosegment.ReviewState("required", "awaiting_approval"),
    )
    monkeypatch.setattr(autosegment, "datetime", FixedNow)
    ops = [
        {
            "action": "override",
            "timestamp": "2026-01-02T03:04:05+00:00",
            "selected": "classical",
            "reviewer": "ann",
            "reason": "clearer \u00e9 <edges>",
        },
        {"action": "reject", "timestamp": "2026-01-02T03:05:00+00:00", "reason": "no"},
        {"action": "accept", "timestamp": "2026-01-03T00:00:00Z", "reviewer": None},
    ]
    FixedNow.stamps = [str(op["timestamp"]) for op in ops]
    text = _native.new_review("required", "awaiting_approval")
    assert text == write_text(result.save_review, tmp_path)
    for op in ops:
        fields = {k: v for k, v in op.items() if k not in {"action", "timestamp"}}
        getattr(result.review, str(op["action"]))(**fields)
        text = _native.review_apply(text, json.dumps(op))
        assert text == write_text(result.save_review, tmp_path)
    html = _native.render_report(json.dumps(evidence_for(result)), text)
    assert html == write_text(result.report, tmp_path)


def test_disabled_review_errors_like_python(
    results: dict[str, autosegment.AutoSegmentResult],
) -> None:
    review = autosegment.ReviewState("disabled", "not_reviewed")
    with pytest.raises(ValueError, match="disabled") as python_error:
        review.accept()
    text = _native.new_review("disabled", "not_reviewed")
    op = json.dumps({"action": "accept", "timestamp": "t"})
    with pytest.raises(ValueError, match="disabled") as native_error:
        _native.review_apply(text, op)
    assert str(native_error.value) == str(python_error.value)


def test_bad_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="review mode"):
        _native.new_review("maybe", "not_reviewed")
    with pytest.raises(ValueError, match="invalid"):
        _native.segmentation_config_json("{}")
    with pytest.raises(ValueError, match="selected"):
        _native.review_apply(
            _native.new_review("optional", "not_reviewed"),
            json.dumps({"action": "override", "timestamp": "t"}),
        )
    with pytest.raises(ValueError, match="invalid report evidence"):
        _native.render_report("{}", _native.new_review("optional", "not_reviewed"))
