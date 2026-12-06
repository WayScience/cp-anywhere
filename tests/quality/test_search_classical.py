"""The shared classical search entry point in an installed Python build."""

import json
import random
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from cp_anywhere import _native, quality
from cp_anywhere.autosegment import _sample_parameters, search_classical

_SIDE = 40
_NUCLEUS_RADIUS = 5
_CELL_RADIUS = 10


def reference_request() -> dict[str, Any]:
    """Two disjoint groups, with procedural nuclei and cell masks."""
    row, col = np.indices((_SIDE, _SIDE))
    radius_sq = (row - _SIDE // 2) ** 2 + (col - _SIDE // 2) ** 2
    nuclei = (radius_sq <= _NUCLEUS_RADIUS**2).ravel()
    cells = (radius_sq <= _CELL_RADIUS**2).ravel()
    field = {
        "rows": _SIDE,
        "cols": _SIDE,
        "nuclei": np.where(nuclei, 0.9, 0.05).tolist(),
        "cells": np.where(cells, 0.9, 0.05).tolist(),
        "typical_diameter_px": 10.0,
        "reference": {
            "nuclei": nuclei.astype(int).tolist(),
            "cells": cells.astype(int).tolist(),
        },
    }
    threshold = {"threshold_method": "manual", "threshold_value": 0.5}
    return {
        "fields": [
            dict(field, id="b", group="validation"),
            dict(field, id="a", group="training"),
        ],
        "primary_candidates": [threshold],
        "cell_candidates": [
            {"method": "distance_n", "distance_to_dilate": 1.0},
            {"method": "propagation", "threshold": threshold},
        ],
    }


def test_reference_fit_keeps_held_out_group_out_of_selection() -> None:
    request = reference_request()
    field = request["fields"][0]
    field["reference"] = {"nuclei": [0] * (_SIDE**2), "cells": [0] * (_SIDE**2)}
    result = search_classical(request)
    assert result["selected"] == {"primary": 0, "cells": 1}
    assert result["tuning_ids"] == ["a"]
    assert result["held_out_ids"] == ["b"]
    assert result["reference_scores"] == {
        "tuning": {"nuclei_f1": 1.0, "cells_dice": 1.0},
        "held_out": {"nuclei_f1": 0.0, "cells_dice": 0.0},
    }
    reference = request["fields"][1]["reference"]
    assert result["outcomes"]["a"]["nuclei"] == reference["nuclei"]
    assert result["outcomes"]["a"]["cells"] == reference["cells"]


def test_wrong_shape_is_a_value_error() -> None:
    request = reference_request()
    request["fields"][0]["nuclei"].pop()
    with pytest.raises(ValueError, match=r"rows \* cols"):
        search_classical(request)


def gated_request() -> tuple[dict[str, Any], quality.QcProfile]:
    """Two accepted fields and one flat field rejected before tuning."""
    request = reference_request()
    profile = quality.QcProfile.from_criteria(
        name="shared",
        version="1",
        blur_scale=0,
        criteria=[quality.QcCriterion("nuclei", "PercentMaximal", maximum=10)],
    )
    request["quality"] = {
        "profile": {"blur_scale": profile.blur_scale, "flag": asdict(profile.flag)},
        "minimum_accepted": 2,
    }
    flat = dict(request["fields"][0], id="flat", nuclei=[0.5] * _SIDE**2)
    request["fields"].append(flat)
    return request, profile


def test_gated_search_matches_public_quality_report() -> None:
    request, profile = gated_request()
    result = search_classical(request)
    assert result["tuning_ids"] == ["a"]
    assert result["held_out_ids"] == ["b"]
    for field in request["fields"]:
        images = {
            role: np.asarray(field[role]).reshape(_SIDE, _SIDE)
            for role in ("nuclei", "cells")
        }
        expected = quality.assess_image(images, profile).row()
        del expected["image_id"]
        assert result["stage0"][field["id"]] == expected


@pytest.mark.parametrize(
    "seed",
    [0, 42, -42, (1 << 64) + 5, pytest.param(1 << 20480, id="wide-seed")],
)
def test_native_sampling_matches_python_seeded_candidates(seed: int) -> None:
    space = {
        "z": ("one",),
        "y": (-0.5, 3.5),
        "x": (False, True),
        "zz": ("a", "b", "c", "d"),
        "zzz": (0.01, 0.2),
    }
    numeric = random.Random(seed)
    categorical = random.Random(seed)
    expected = {
        "x": categorical.choice([False, True]),
        "y": numeric.uniform(-0.5, 3.5),
        "z": categorical.choice(["one"]),
        "zz": categorical.choice(["a", "b", "c", "d"]),
        "zzz": numeric.uniform(0.01, 0.2),
    }
    assert _sample_parameters(seed, space) == expected


def test_empty_choice_list_returns_an_error() -> None:
    with pytest.raises(ValueError, match="choices must not be empty"):
        _native.sample_parameters(json.dumps({"method": []}), [42])
