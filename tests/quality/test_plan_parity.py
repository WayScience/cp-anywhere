"""Compare the portable channel-role plan with Python's `auto_segment`."""

import json
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from cp_anywhere import quality
from cp_anywhere import segmentation_plan as sp

_RECORDED = "2026-01-02T03:04:05Z"
_NUCLEUS_RADIUS = 6
_CELL_RADIUS = 10


def _images() -> dict[str, dict[str, np.ndarray]]:
    row, col = np.indices((64, 80))
    dist = np.minimum.reduce(
        [
            (row - r) ** 2 + (col - c) ** 2
            for r, c in ((14, 15), (26, 39), (45, 22), (45, 63))
        ]
    )
    nuclei = np.where(dist <= _NUCLEUS_RADIUS**2, 0.85, 0.03) + col * 0.0001
    cells = np.where(dist <= _CELL_RADIUS**2, 0.75, 0.05) + row * 0.0001
    extra = np.full_like(nuclei, 0.2)
    return {
        "a": {"DAPI": nuclei, "Extra": extra, "Membrane": cells},
        "b": {"DAPI": nuclei[::-1], "Extra": extra, "Membrane": cells[::-1]},
        "c": {"DAPI": nuclei[:, ::-1], "Extra": extra, "Membrane": cells[:, ::-1]},
        "blank": {
            "DAPI": np.ones_like(nuclei),
            "Extra": extra,
            "Membrane": np.ones_like(cells),
        },
    }


def _channels() -> list[dict[str, object]]:
    return [
        {"image": "DAPI", "role": "nuclear", "marker": "DAPI"},
        {"image": "Membrane", "role": "membrane", "marker": "WGA"},
        {"image": "Extra", "role": "unknown"},
    ]


def _profile() -> quality.QcProfile:
    return quality.QcProfile.from_criteria(
        name="plan",
        version="1",
        blur_scale=0,
        criteria=[
            quality.QcCriterion("DAPI", "PercentMaximal", maximum=99),
            quality.QcCriterion("Extra", "PercentMaximal", maximum=100),
        ],
    )


def _request(
    images: dict[str, dict[str, np.ndarray]],
    profile: quality.QcProfile,
    **options: object,
) -> dict[str, Any]:
    return {
        "images": [
            {
                "id": image_id,
                "rows": next(iter(channels.values())).shape[0],
                "cols": next(iter(channels.values())).shape[1],
                "channels": [
                    {"name": name, "pixels": plane.ravel().tolist()}
                    for name, plane in channels.items()
                ],
            }
            for image_id, channels in images.items()
        ],
        "channels": _channels(),
        "quality": {
            "profile": {"blur_scale": profile.blur_scale, "flag": asdict(profile.flag)},
            "minimum_accepted": 1,
        },
        "cp_anywhere_version": sp._version(),
        "recorded": _RECORDED,
        **options,
    }


def _same(actual: dict[str, Any], expected: sp.PlanResult, images: dict) -> None:
    objects = actual.pop("objects")
    document = json.loads(expected.to_json())
    document["provenance"]["recorded"] = _RECORDED
    assert actual == document
    for image_id, per_target in expected.objects.items():
        shape = next(iter(images[image_id].values())).shape
        for target, labels in per_target.items():
            np.testing.assert_array_equal(
                np.asarray(objects[image_id][target]).reshape(shape), labels
            )
    assert set(objects) == set(expected.objects)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"targets": ["nuclei", "cells"], "trials": 3, "seed": 7},
        {"constraints": {"prefer_classical": True}, "seed": 2**70},
        {"strategy": {"pipeline": "classical_staining"}, "trials": 4},
        {"pixel_size_um": 0.5, "typical_diameter_um": 6.0},
        {"nuclei_exclude_border": True, "cells_discard_edge": True},
    ],
)
def test_plan_matches_python(options: dict[str, Any]) -> None:
    images, profile = _images(), _profile()
    expected = sp.auto_segment(images, _channels(), quality_profile=profile, **options)
    assert expected.warnings
    actual = sp.plan_classical(_request(images, profile, **options))
    _same(actual, expected, images)


def test_quality_failure_leaves_the_plan_unselected() -> None:
    images, profile = _images(), _profile()
    images = {"blank": images["blank"]}
    expected = sp.auto_segment(images, _channels(), quality_profile=profile)
    assert expected.result.selected_pipeline_name is None
    actual = sp.plan_classical(_request(images, profile))
    _same(actual, expected, images)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"channels": [{"image": "DAPI", "role": "nucleus"}]}, ValueError, "role"),
        ({"targets": ["nuclei", "puncta"]}, NotImplementedError, "puncta"),
        ({"modality": "brightfield"}, NotImplementedError, "brightfield"),
        ({"channels": [{"image": "DAPI", "role": "nuclear"}]}, ValueError, "cells"),
        ({"channels": [{"role": "nuclear"}]}, ValueError, "needs an 'image' key"),
        ({"constraints": {"fast": True}}, ValueError, "unknown constraint"),
        ({"strategy": {"pipeline": "nope"}}, NotImplementedError, "not implemented"),
        ({"strategy": "manual"}, NotImplementedError, "strategy must be"),
        (
            {
                "channels": [
                    {"image": "DAPI", "role": "nuclear"},
                    {"image": "Ghost", "role": "membrane"},
                ]
            },
            ValueError,
            "Ghost",
        ),
    ],
)
def test_errors_match_python(
    change: dict, error: type[Exception], message: str
) -> None:
    images, profile = _images(), _profile()
    options = {k: v for k, v in change.items() if k != "channels"}
    channels = change.get("channels", _channels())
    with pytest.raises(error, match=message):
        sp.auto_segment(images, channels, quality_profile=profile, **options)
    request = _request(images, profile, **change)
    with pytest.raises(error, match=message):
        sp.plan_classical(request)
