"""Staining-aware segmentation keeps dim and unevenly stained nuclei whole."""

from __future__ import annotations

import numpy as np
import pytest

from cp_anywhere import autosegment, quality

_CENTERS = ((43, 39), (43, 105), (43, 132), (116, 42), (116, 104), (148, 145))
_DIAMETER = 32.0
_INTERIOR_OFFSET = 7


def _field(seed: int, brightness: float = 1.0) -> np.ndarray:
    y, x = np.mgrid[:192, :192]
    rng = np.random.default_rng(seed)
    image = 0.045 + 0.015 * x / 192 + rng.normal(0, 0.008, x.shape)
    texture = 1 + 0.3 * np.cos(y * 1.1) * np.sin(x * 1.2)
    # The second and third nuclei touch. The first and fourth have a dark
    # stripe that can make thresholding cut them into two pieces.
    for index, ((cy, cx), signal) in enumerate(
        zip(_CENTERS, (0.62, 0.53, 0.49, 0.22, 0.15, 0.10), strict=True)
    ):
        radius = np.hypot(y - cy, x - cx)
        profile = np.clip((17 - radius) / 4, 0, 1)
        if index in (0, 3):
            profile *= 1 - 0.93 * np.exp(-(((x - cx) / 2.2) ** 2))
        image += signal * profile * texture
    return np.round(np.clip(brightness * image, 0, 1) * 65535).astype(np.uint16)


@pytest.fixture(scope="module")
def selection() -> autosegment.AutoSegmentResult:
    profile = quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
    )
    return autosegment.auto(
        {"train": {"DNA": _field(992)}, "validation": {"DNA": _field(993, 0.4)}},
        channels={"nuclei": "DNA", "cells": "DNA"},
        quality_profile=profile,
        pipelines=["classical", "classical_staining"],
        pixel_size_um=1.0,
        typical_diameter_um=_DIAMETER,
    )


def test_faint_nuclei_have_distinct_labels(
    selection: autosegment.AutoSegmentResult,
) -> None:
    assert selection.selected_pipeline_name == "classical_staining"
    # Apply the selected configuration to a dimmer, unseen field.
    outcome = selection.segment({"new": {"DNA": _field(994, 0.25)}}, pixel_size_um=1.0)
    labels = outcome["new"].nuclei
    centers = {int(labels[y, x]) for y, x in _CENTERS}
    assert 0 not in centers
    assert len(centers) == len(_CENTERS)


def test_dark_stripes_do_not_split_nuclei(
    selection: autosegment.AutoSegmentResult,
) -> None:
    labels = selection.segment({"train": {"DNA": _field(992)}})["train"].nuclei
    for y, x in _CENTERS:
        label = labels[y, x]
        assert label > 0
        assert labels[y, x - _INTERIOR_OFFSET] == label
        assert labels[y, x + _INTERIOR_OFFSET] == label
    assert np.count_nonzero(np.unique(labels)) == len(_CENTERS)
