"""Opt-in fit seeded by a CellProfiler pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import autosegment, quality

NUCLEUS_RADIUS = 8.0
CELL_RADIUS = 12.0
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/cppipe/secondary_border_discard/watershed_image.cppipe"
)


@pytest.mark.parametrize("method", ["watershed_image", "distance_n"])
def test_seeded_fit_and_export_agree(tmp_path: Path, method: str) -> None:
    plan = cp.load_pipeline(FIXTURE)
    nuclei_channel = "DNA"
    cells_channel = "Stain"
    y, x = np.indices((64, 64))
    distances = np.minimum(np.hypot(y - 6, x - 9), np.hypot(y - 36, x - 36))
    dna = 0.03 + 0.8 * (distances < NUCLEUS_RADIUS)
    marker = 0.04 + 0.6 * (distances < CELL_RADIUS)
    image = {nuclei_channel: dna, cells_channel: marker}
    primary, secondary, _ = plan.run(image)
    nuclei = primary["Nuclei"]
    cells = secondary["Cells"].labels
    if method == "distance_n":
        cells = cp.identify_secondary_objects(
            marker,
            nuclei.labels,
            primary_labels_in=nuclei.unedited_labels,
            method=method,
            discard_edge=True,
            fill_holes=True,
        ).labels
    profile = quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[
            quality.QcCriterion(nuclei_channel, "PercentMaximal", maximum=100.0),
        ],
    )
    output = autosegment.auto(
        {"site": image},
        channels={"nuclei": nuclei_channel, "cells": cells_channel},
        quality_profile=profile,
        seed_cppipe=FIXTURE,
        trials=1 if method == "watershed_image" else 4,
        reference={"site": {"nuclei": nuclei.labels, "cells": cells}},
    )
    assert output.reference_scores["tuning"] == {"nuclei_f1": 1.0, "cells_dice": 1.0}
    path = tmp_path / "tuned.cppipe"
    output.write_cppipe(path)
    config = tmp_path / "selection.json"
    output.save(config)
    cppipe_settings = json.loads(config.read_text())["cppipe_settings"]
    assert cppipe_settings["secondary"]["method"] == method
    assert cppipe_settings["secondary"]["discard_edge"] is True
    assert cppipe_settings["primary"]["threshold"] == 0.5  # noqa: PLR2004
    exported_primary, exported_secondary, _ = cp.load_pipeline(path).run(image)
    np.testing.assert_array_equal(
        exported_primary["Nuclei"].labels, primary["Nuclei"].labels
    )
    np.testing.assert_array_equal(exported_secondary["Cells"].labels, cells)
