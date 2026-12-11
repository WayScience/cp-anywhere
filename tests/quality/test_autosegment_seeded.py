"""A seeded AutoSegment run replays, exports, and saves the same in shared Rust.

``auto_classical`` with a ``cppipe`` request is compared to Python's
``auto(seed_cppipe=...)`` in ``test_auto_classical_parity``. These tests cover
what happens afterwards: replay on new fields, writing the selected settings
back into the pipeline, and the ``segmentation-config.json`` block.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import _native, autosegment

# Sibling test helpers are imported by path. The node checks run this file
# outside pytest, and the CellProfiler checkout ships its own `tests` package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_auto_classical_parity import case, images_from_request
from test_autosegment_documents import config_for, write_text

SEEDED = ("seeded", "seeded_reference", "seeded_shrink")


@pytest.mark.parametrize("mode", SEEDED)
def test_replay_applies_the_seed_pipeline_to_a_new_field(mode: str) -> None:
    request, expected = case(mode)
    selection = autosegment.auto_classical(request)["configuration"]
    assert selection["cppipe"] == request["cppipe"]
    new_field = dict(request["fields"][0], id="new-field")
    replay = {"fields": [new_field], "configuration": selection}
    actual = autosegment.apply_classical(replay)
    images = images_from_request({**replay, "channels": request["channels"]})
    masks = expected.segment(images)["new-field"]
    assert actual["new-field"]["stats"] == masks.stats
    for role in ("nuclei", "cells", "cytoplasm"):
        assert actual["new-field"][role] == getattr(masks, role).ravel().tolist()


@pytest.mark.parametrize("mode", SEEDED)
def test_exported_pipeline_matches_python(mode: str, tmp_path: Path) -> None:
    request, expected = case(mode)
    selection = autosegment.auto_classical(request)["configuration"]
    path = tmp_path / "selected.cppipe"
    expected.write_cppipe(path)
    # Compare bytes, so a changed line ending would show.
    assert _native.export_cppipe(json.dumps(selection)) == path.read_bytes().decode()


@pytest.mark.parametrize("mode", SEEDED)
def test_config_block_matches_save(mode: str, tmp_path: Path) -> None:
    request, expected = case(mode)
    selection = autosegment.auto_classical(request)["configuration"]
    payload = config_for(expected)
    assert "cppipe_settings" in payload
    del payload["cppipe_settings"]
    actual = _native.segmentation_config_json_for(
        json.dumps(payload), json.dumps(selection)
    )
    assert actual == write_text(expected.save, tmp_path)


@pytest.mark.parametrize("mode", SEEDED)
def test_a_seeded_pipeline_keeps_its_own_log_transform_without_an_override(
    mode: str,
) -> None:
    # The classical default turns the whole-cell log transform on. A seed
    # pipeline's own value must not be replaced by that default.
    _, expected = case(mode)
    seed = expected.cppipe
    assert seed is not None
    pipeline = autosegment.ClassicalPipeline(cppipe=seed)
    assert pipeline.parameters() == {}
    _, secondary = pipeline.seeded_settings()
    assert secondary["log_transform"] is seed.secondary["log_transform"]
    assert secondary["log_transform"] is False


def test_export_needs_a_seeded_selection() -> None:
    request, _ = case("unsized")
    selection = autosegment.auto_classical(request)["configuration"]
    with pytest.raises(ValueError, match="requires a selected result from seed_cppipe"):
        _native.export_cppipe(json.dumps(selection))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pipelines": ["classical", "classical_staining"]}, "requires the classical"),
        ({"nuclei_size_range_px": [0.5, 2.0]}, "fixes border and size"),
        ({"typical_diameter_um": 5.0}, "fixes border and size"),
        ({"channels": {"nuclei": "x", "cells": "y"}}, "must match the seed cppipe"),
    ],
)
def test_seed_request_errors_match_python(change: dict, message: str) -> None:
    request, _ = case("seeded")
    with pytest.raises(ValueError, match=message):
        autosegment.auto_classical({**request, **change})


def test_capability_ladder_matches_python() -> None:
    request, expected = case("reference")
    selection = autosegment.auto_classical(request)["configuration"]
    images = images_from_request(request)
    overrides = {"nuclei_threshold_correction_factor": 0.9, "cells_log_transform": True}
    bounds = (0.6, 1.5)
    reference = {
        field["id"]: {
            role: np.asarray(labels).reshape(field["rows"], field["cols"])
            for role, labels in field["reference"].items()
        }
        for field in request["fields"]
    }
    wanted = expected.capability_ladder(
        images,
        reference,
        nuclei_size_range_px=bounds,
        threshold_overrides=overrides,
    )
    actual = autosegment.capability_ladder(
        {
            "fields": request["fields"],
            "configuration": selection,
            "nuclei_size_range_px": bounds,
            "threshold_overrides": overrides,
        }
    )
    assert actual == wanted
    assert len(set(map(str, wanted.values()))) > 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"threshold_overrides": {"cells_method": "distance_n"}},
            "only threshold settings",
        ),
        ({"fields": []}, "needs images and selected settings"),
    ],
)
def test_capability_ladder_errors_match_python(change: dict, message: str) -> None:
    request, _ = case("reference")
    selection = autosegment.auto_classical(request)["configuration"]
    body = {
        "fields": request["fields"],
        "configuration": selection,
        "nuclei_size_range_px": (0.6, 1.5),
        "threshold_overrides": {},
        **change,
    }
    with pytest.raises(ValueError, match=message):
        autosegment.capability_ladder(body)
