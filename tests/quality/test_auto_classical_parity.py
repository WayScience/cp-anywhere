"""Compare the portable classical workflow with Python AutoSegment."""

import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cp_anywhere import _native, autosegment, quality

_PIPELINES = ("classical_staining", "classical")
_PRETRAINED_PIPELINES = (
    "classical",
    "stardist",
    "instanseg",
    "cellpose",
    "splinedist",
)
_NUCLEUS_RADIUS = 6
_CELL_RADIUS = 10
_PIXEL_DTYPES = {
    "f32": np.float32,
    "f64": np.float64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
}


def case(  # noqa: PLR0915
    mode: str, *, seed: int = 42, max_seconds: float | None = None
) -> tuple[dict[str, Any], autosegment.AutoSegmentResult]:
    """Evaluate Python on a multi-object field and a held-out acquisition."""
    seed_text = _seed_text(mode)
    names = (
        {"nuclei": "DAPI", "cells": "Membrane"}
        if seed_text
        else {"nuclei": "nuclei", "cells": "cells"}
    )
    row, col = np.indices((64, 80))
    dist = np.minimum.reduce(
        [
            (row - r) ** 2 + (col - c) ** 2
            for r, c in ((14, 15), (26, 39), (45, 22), (45, 63))
        ]
    )
    nuclei = np.where(dist <= _NUCLEUS_RADIUS**2, 0.85, 0.03) + col * 0.0001
    cells = np.where(dist <= _CELL_RADIUS**2, 0.75, 0.05) + row * 0.0001
    nuclei_encoding = cells_encoding = "f64"
    other = None
    pipelines, trials = _PIPELINES, 5
    if mode == "pretrained":
        pipelines, trials = _PRETRAINED_PIPELINES, 3
    if mode == "raw":
        crop = Path(__file__).resolve().parents[2] / (
            "reference/vendor/s_biad1323/dapi_level1_crop.npy"
        )
        nuclei = np.load(crop)[::2, ::2]
        # Replay one real signal in both roles; not a whole-cell accuracy test.
        cells = nuclei
        nuclei_encoding = cells_encoding = "u16"
    elif mode == "pretrained":
        crop = Path(__file__).resolve().parents[2] / (
            "reference/vendor/s_biad1323/dapi_level1_crop.npy"
        )
        full = np.load(crop)
        nuclei = cells = full[::2, ::2]
        # A different, same-sized view for the held-out acquisition.
        other = full[1::2, 1::2]
        nuclei_encoding = cells_encoding = "u16"
    elif mode == "mixed":
        # Different channel encodings must not share a normalization divisor.
        nuclei = nuclei.astype(np.float32)
        cells = (cells * np.iinfo(np.uint32).max).astype(np.uint32)
        nuclei_encoding, cells_encoding = "f32", "u32"
    elif mode == "u8":
        nuclei = (nuclei * np.iinfo(np.uint8).max).astype(np.uint8)
        cells = (cells * np.iinfo(np.uint8).max).astype(np.uint8)
        nuclei_encoding = cells_encoding = "u8"
    planes = {"a": (nuclei, cells), "b": (nuclei, cells)}
    if other is not None:
        planes["b"] = (other, other)
    images = {
        i: {names["nuclei"]: n, names["cells"]: c} for i, (n, c) in planes.items()
    }
    profile = quality.QcProfile.from_criteria(
        name="parity",
        version="1",
        blur_scale=0,
        criteria=[quality.QcCriterion(names["nuclei"], "PercentMaximal", maximum=99)],
    )
    groups = {"a": "train", "b": "validate"}
    chosen = autosegment.ClassicalPipeline().run(nuclei, cells)
    reference = (
        {i: {"nuclei": chosen.nuclei, "cells": chosen.cells} for i in images}
        if mode in ("reference", "seeded_reference")
        else None
    )
    if seed_text:
        pipelines = ("classical",)
    size_mode = "off" if mode == "unsized" else "auto"
    pixel_size = {"a": 0.5, "b": 0.6} if mode in ("reference", "explicit") else None
    typical_um = 6.0 if mode == "explicit" else None
    bounds = (0.6, 1.5) if mode == "explicit" else None
    review = "required" if mode == "explicit" else "optional"
    minimum = 3 if mode == "blocked" else 1
    with tempfile.TemporaryDirectory() as folder:
        seed_path = None
        if seed_text:
            seed_path = Path(folder) / "seed.cppipe"
            seed_path.write_text(seed_text, newline="")
        expected = autosegment.auto(
            images,
            channels=names,
            quality_profile=profile,
            pipelines=pipelines,
            trials=trials,
            seed=seed,
            acquisition_groups=groups,
            object_size=size_mode,
            pixel_size_um=pixel_size,
            typical_diameter_um=typical_um,
            nuclei_size_range_px=bounds,
            nuclei_exclude_border=bool(bounds),
            cells_discard_edge=bool(bounds),
            review_mode=review,
            minimum_accepted=minimum,
            reference=reference,
            seed_cppipe=seed_path,
            max_field_seconds=max_seconds,
        )
    fields = [
        {
            "id": i,
            "group": group,
            "rows": planes[i][0].shape[0],
            "cols": planes[i][0].shape[1],
            "nuclei": planes[i][0].ravel().tolist(),
            "cells": planes[i][1].ravel().tolist(),
            "nuclei_encoding": nuclei_encoding,
            "cells_encoding": cells_encoding,
            "reference": {
                role: labels.ravel().tolist() for role, labels in reference[i].items()
            }
            if reference
            else None,
        }
        for i, group in groups.items()
    ]
    request = {
        "fields": fields,
        "quality": {
            "profile": {"blur_scale": 0, "flag": asdict(profile.flag)},
            "minimum_accepted": minimum,
        },
        "pipelines": pipelines,
        "trials": trials,
        "seed": seed,
        "object_size": size_mode,
        "pixel_size_um": pixel_size,
        "typical_diameter_um": typical_um,
        "nuclei_size_range_px": bounds,
        "nuclei_exclude_border": bool(bounds),
        "cells_discard_edge": bool(bounds),
        "review_mode": review,
        "max_field_seconds": max_seconds,
    }
    if seed_text:
        request["cppipe"] = seed_text
        request["channels"] = names
    return request, expected


def _seed_text(mode: str) -> str | None:
    """A saved pipeline for the seeded modes, with the image names remapped."""
    folder = Path(__file__).resolve().parents[2] / "fixtures" / "cppipe"
    name = {
        "seeded": "secondary/identify_secondary_objects_propagation.cppipe",
        "seeded_reference": "secondary/identify_secondary_objects_propagation.cppipe",
        "seeded_shrink": "tertiary/shrink.cppipe",
    }.get(mode)
    if name is None:
        return None
    text = (
        (folder / name)
        .read_text(encoding="utf-8")
        .replace("image:DNA", "image:DAPI")
        .replace("image:Stain", "image:Membrane")
    )
    # An upper bound below 1 limits the floor the search may choose.
    return text.replace(
        "Lower and upper bounds on threshold:0.0,1.0",
        "Lower and upper bounds on threshold:0.0,0.85",
        1,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "unsized",
        "estimated",
        "explicit",
        "reference",
        "raw",
        "mixed",
        "u8",
        "blocked",
        "seeded",
        "seeded_reference",
        "seeded_shrink",
        pytest.param(
            "pretrained",
            marks=pytest.mark.skipif(
                not all(
                    hasattr(_native, name)
                    for name in (
                        "stardist_segment",
                        "instanseg_segment",
                        "cellpose_segment",
                        "splinedist_segment",
                    )
                ),
                reason="needs a build with every pretrained-model feature",
            ),
        ),
    ],
)
def test_auto_matches_python_workflow(mode: str) -> None:
    request, expected = case(mode)
    assert_workflow_matches(request, expected, blocked=mode == "blocked")


def assert_workflow_matches(
    request: dict[str, Any],
    expected: autosegment.AutoSegmentResult,
    *,
    blocked: bool = False,
) -> None:
    """Compare portable evidence and outputs with the Python workflow."""
    actual = autosegment.auto_classical(request)
    assert actual["status"] == expected.status
    assert actual["selected_pipeline_name"] == expected.selected_pipeline_name
    assert actual["selected_parameters"] == expected.selected_parameters
    assert actual["size"] == expected.size.to_dict()
    assert actual["tuning_ids"] == list(expected.tuning_ids)
    assert actual["held_out_ids"] == list(expected.validation_ids)
    assert actual["reference_scores"] == expected.reference_scores
    for report in expected.stage0.reports:
        row = report.row()
        del row["image_id"]
        assert actual["stage0"][report.image_id] == row
    assert _timeless(actual["evaluations"]) == _timeless(
        [asdict(row) for row in expected.evaluations]
    )
    candidates = {trial["pipeline_name"]: trial for trial in actual["candidates"]}
    assert candidates.keys() == expected.candidates.keys()
    for name, trial in expected.candidates.items():
        assert candidates[name]["parameters"] == trial.parameters
        assert candidates[name]["score"] == trial.score
        assert (candidates[name]["reference_scores"] or {}) == trial.reference_scores
    if blocked:
        assert actual["status"] == "review_required"
        assert actual["configuration"] is None
        assert actual["outcomes"] == {}
        return
    assert expected.selected_pipeline_name is not None
    images = images_from_request(request)
    for image_id, masks in expected.segment(images).items():
        assert actual["outcomes"][image_id]["stats"] == masks.stats
        for role in ("nuclei", "cells", "cytoplasm"):
            assert (
                actual["outcomes"][image_id][role]
                == getattr(masks, role).ravel().tolist()
            )


@pytest.mark.parametrize(
    "seed",
    [
        pytest.param((1 << 64) - 1, id="carry"),
        pytest.param(-(1 << 20480), id="borrow"),
        -2,
    ],
)
def test_trial_seed_preserves_python_integer_arithmetic(seed: int) -> None:
    request, expected = case("unsized", seed=seed)
    assert_workflow_matches(request, expected)


def _timeless(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows without the measured run time, which differs between runs."""
    return [
        {
            key: [
                re.sub(r"\d\S*s ran against", "T ran against", text) for text in value
            ]
            if key == "failures"
            else value
            for key, value in row.items()
            if key != "runtime_seconds"
        }
        for row in rows
    ]


def images_from_request(request: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Reconstruct Python's structured input from the transport fields."""
    names = request.get("channels") or {"nuclei": "nuclei", "cells": "cells"}
    return {
        field["id"]: {
            names[role]: np.asarray(
                field[role],
                dtype=_PIXEL_DTYPES[field.get(f"{role}_encoding", "f64")],
            ).reshape(field["rows"], field["cols"])
            for role in ("nuclei", "cells")
        }
        for field in request["fields"]
    }


def test_apply_saved_selection_to_a_new_field_at_a_new_resolution() -> None:
    request, expected = case("explicit")
    selection = autosegment.auto_classical(request)["configuration"]
    new_field = dict(request["fields"][0], id="new-field")
    new_request = {"fields": [new_field], "configuration": selection}
    with pytest.raises(ValueError, match="pixel_size_um"):
        autosegment.apply_classical(new_request)
    new_request["pixel_size_um"] = 0.4
    actual = autosegment.apply_classical(new_request)
    expected_masks = expected.segment(
        images_from_request(new_request), pixel_size_um=0.4
    )
    assert actual["new-field"]["stats"] == expected_masks["new-field"].stats
    for role in ("nuclei", "cells", "cytoplasm"):
        assert (
            actual["new-field"][role]
            == getattr(expected_masks["new-field"], role).ravel().tolist()
        )


def test_invalid_saved_parameter_raises_instead_of_panicking() -> None:
    request, _ = case("unsized")
    selection = autosegment.auto_classical(request)["configuration"]
    selection["parameters"]["nuclei_min_diameter"] = "ten"
    with pytest.raises(ValueError, match=r"invalid value.*nuclei_min_diameter"):
        autosegment.apply_classical(
            {"fields": request["fields"], "configuration": selection}
        )


@pytest.mark.parametrize("mode", ["unsized", "reference"])
def test_runtime_limit_matches_python(mode: str) -> None:
    request, expected = case(mode, max_seconds=1e-9)
    assert expected.status == "review_required"
    assert any(
        "runtime limit" in row.failures[-1]
        for row in expected.evaluations
        if row.failures
    )
    assert_workflow_matches(request, expected, blocked=True)
    request, expected = case(mode, max_seconds=1e6)
    assert expected.status == "selected"
    assert_workflow_matches(request, expected)
    _, unlimited = case(mode)
    assert expected.selected_parameters == unlimited.selected_parameters
    assert all(
        row["runtime_seconds"] >= 0
        for row in autosegment.auto_classical(request)["evaluations"]
    )
