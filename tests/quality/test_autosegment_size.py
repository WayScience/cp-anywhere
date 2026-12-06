"""AutoSegment reads object size from the images instead of guessing it."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import autosegment, quality
from cp_anywhere.autosegment import ClassicalPipeline
from cp_anywhere.segmentation_metrics import instance_f1

SIDE = 256
NUCLEI = 7
FIELDS = 4
TRUE_DIAMETER_PX = 38.0
TRIALS = 12
SCALE_RANGE = (0.7, 1.6)
MIN_F1_GAIN = 0.5
KNOWN_DIAMETER_UM = 19.0
SINGLE_NUCLEUS_RADIUS = 14
SEED = 7


def _field_and_labels(
    index: int, side: int = SIDE, nucleus: int = 34
) -> tuple[np.ndarray, np.ndarray]:
    """Seven bright nuclei with coarse chromatin-like texture.

    The texture makes ragged masks with holes, which is what real DAPI looks
    like and what makes a size-less declump shred each nucleus.
    """
    rng = np.random.default_rng(index)
    rows, cols = np.mgrid[:side, :side]
    image = np.full((side, side), 0.04)
    centers: list[tuple[int, int]] = []
    while len(centers) < NUCLEI:
        cy, cx = (int(v) for v in rng.integers(nucleus, side - nucleus, 2))
        if all(math.hypot(cy - a, cx - b) > nucleus * 1.3 for a, b in centers):
            centers.append((cy, cx))
    blocks = np.kron(rng.random((side // 3 + 1,) * 2), np.ones((3, 3)))[:side, :side]
    labels = np.zeros_like(image, dtype=np.uint32)
    for label, (cy, cx) in enumerate(centers, 1):
        distance = np.hypot(rows - cy, cols - cx)
        labels[distance < nucleus / 2] = label
        core = np.clip(1 - distance / (nucleus / 2 * 1.15), 0, 1) ** 0.4
        image = np.maximum(image, 0.04 + 0.8 * core * (0.2 + 0.8 * blocks))
    return (image * 65535).astype(np.uint16), labels


def _field(index: int) -> np.ndarray:
    return _field_and_labels(index)[0]


def _images(count: int = FIELDS) -> dict[str, dict[str, np.ndarray]]:
    return {f"f{i}": {"DNA": _field(i)} for i in range(count)}


def _profile() -> quality.QcProfile:
    return quality.QcProfile.from_criteria(
        name="permissive",
        version="1",
        criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
    )


def _run(**extra: object) -> autosegment.AutoSegmentResult:
    return autosegment.auto(
        _images(),
        channels={"nuclei": "DNA", "cells": "DNA"},
        quality_profile=_profile(),
        trials=TRIALS,
        seed=SEED,
        **extra,  # ty: ignore[invalid-argument-type]
    )


def _diameters(labels: np.ndarray) -> np.ndarray:
    _, counts = np.unique(labels[labels > 0], return_counts=True)
    return 2 * np.sqrt(counts / math.pi)


def test_without_size_the_search_shreds_the_nuclei_and_still_says_selected() -> None:
    """The failure this feature fixes, pinned so the opt-out stays honest."""
    result = _run(object_size="off")
    outcomes = result.segment(_images())

    assert result.status == "selected"
    assert result.size.source == "off"
    for outcome in outcomes.values():
        assert np.median(_diameters(outcome.nuclei)) < 0.3 * TRUE_DIAMETER_PX


def test_with_size_the_nuclei_come_out_whole() -> None:
    result = _run()
    outcomes = result.segment(_images())

    assert result.status == "selected"
    assert result.size.source == "estimated"
    for outcome in outcomes.values():
        found = len(np.unique(outcome.nuclei)) - 1
        assert NUCLEI - 1 <= found <= NUCLEI + 3, found
        median = float(np.median(_diameters(outcome.nuclei)))
        assert 0.7 * TRUE_DIAMETER_PX <= median <= 1.3 * TRUE_DIAMETER_PX, median


def test_size_aware_selection_beats_size_off_on_unseen_textured_nuclei() -> None:
    off = _run(object_size="off")
    sized = _run()
    image, labels = _field_and_labels(101)
    test = {"withheld": {"DNA": image}}
    before = instance_f1(off.segment(test)["withheld"].nuclei, labels)
    after = instance_f1(sized.segment(test)["withheld"].nuclei, labels)
    assert after - before >= MIN_F1_GAIN


def test_size_evidence_reports_what_was_estimated() -> None:
    result = _run()
    size = result.size

    assert size.estimated_diameter_px
    assert set(size.typical_diameter_px) == set(result.stage0.accepted)
    for value in size.typical_diameter_px.values():
        assert value == pytest.approx(TRUE_DIAMETER_PX, rel=0.25)
    assert size.typical_diameter_um is None, "no pixel size was given"


def test_the_search_range_is_a_scale_around_the_estimate_not_pixels() -> None:
    result = _run()

    assert result.selected_parameters is not None
    assert "nuclei_diameter_scale" in result.selected_parameters
    low, high = SCALE_RANGE
    assert low <= float(result.selected_parameters["nuclei_diameter_scale"]) <= high


def test_pixel_size_makes_the_size_a_length_that_survives_a_new_scale() -> None:
    result = _run(pixel_size_um=0.5)
    assert result.size.typical_diameter_um == pytest.approx(
        TRUE_DIAMETER_PX * 0.5, rel=0.25
    )

    # The same fields at half the resolution: the nuclei are half as wide in
    # pixels, and 1.0 um/px says so. Without that, the stored size would be
    # wrong by a factor of two.
    halved = {
        image_id: {
            "DNA": channels["DNA"]
            .reshape(SIDE // 2, 2, SIDE // 2, 2)
            .mean(axis=(1, 3))
            .astype(np.uint16)
        }
        for image_id, channels in _images().items()
    }
    outcomes = result.segment(halved, pixel_size_um=1.0)
    for outcome in outcomes.values():
        median = float(np.median(_diameters(outcome.nuclei)))
        assert 0.7 * TRUE_DIAMETER_PX / 2 <= median <= 1.3 * TRUE_DIAMETER_PX / 2


def test_a_size_in_um_needs_a_pixel_size_to_apply_to_new_images() -> None:
    result = _run(pixel_size_um=0.5)

    with pytest.raises(ValueError, match="pixel_size_um"):
        result.segment({"new": {"DNA": _field(99)}})


def test_a_known_size_in_um_skips_the_estimate() -> None:
    result = _run(pixel_size_um=0.5, typical_diameter_um=KNOWN_DIAMETER_UM)

    assert result.size.source == "explicit_um"
    assert result.size.typical_diameter_um == KNOWN_DIAMETER_UM
    assert not result.size.estimated_diameter_px
    for value in result.size.typical_diameter_px.values():
        assert value == pytest.approx(38.0)


def test_typical_diameter_um_without_a_pixel_size_is_an_error() -> None:
    with pytest.raises(ValueError, match="pixel_size_um"):
        _run(typical_diameter_um=19.0)


def test_object_size_must_be_auto_or_off() -> None:
    with pytest.raises(ValueError, match="object_size"):
        _run(object_size="manual")


def test_pixel_size_mapping_must_cover_every_accepted_image() -> None:
    with pytest.raises(ValueError, match="pixel_size_um"):
        _run(pixel_size_um={"f0": 0.5})


def test_nothing_to_estimate_falls_back_and_says_so() -> None:
    one_nucleus = np.full((64, 64), 0.04)
    rows, cols = np.mgrid[:64, :64]
    one_nucleus[np.hypot(rows - 32, cols - 32) < SINGLE_NUCLEUS_RADIUS] = 0.8
    images = {
        f"s{i}": {"DNA": (one_nucleus * 65535).astype(np.uint16)} for i in range(2)
    }

    result = autosegment.auto(
        images,
        channels={"nuclei": "DNA", "cells": "DNA"},
        quality_profile=_profile(),
        trials=4,
        seed=SEED,
    )

    assert result.size.source == "none"
    assert result.size.estimated_diameter_px == {}
    assert result.status == "selected"


def test_fragments_far_below_the_estimated_size_fail_a_hard_constraint() -> None:
    image = _images(1)["f0"]["DNA"]
    shredded = ClassicalPipeline(overrides={"nuclei_min_diameter": 5.9}).run(
        image, image
    )

    without = autosegment._hard_constraint_failures(shredded)
    with_size = autosegment._hard_constraint_failures(
        shredded, typical_diameter_px=TRUE_DIAMETER_PX
    )

    assert not any("estimated nucleus size" in text for text in without)
    assert any("fragments" in text for text in with_size), with_size


def test_merged_objects_far_above_the_estimated_size_fail_too() -> None:
    image = _images(1)["f0"]["DNA"]
    outcome = ClassicalPipeline().run(image, image)

    failures = autosegment._hard_constraint_failures(
        outcome, typical_diameter_px=TRUE_DIAMETER_PX / 4
    )

    assert any("merged" in text for text in failures), failures


def test_the_score_prefers_whole_nuclei_over_more_fragments() -> None:
    image = _images(1)["f0"]["DNA"]
    shredded = ClassicalPipeline(overrides={"nuclei_min_diameter": 5.9}).run(
        image, image
    )
    sized = ClassicalPipeline(typical_diameter_px=TRUE_DIAMETER_PX).run(image, image)
    shredded_count = shredded.stats["nuclei"]["object_count"]
    assert shredded_count > sized.stats["nuclei"]["object_count"]

    # Counting objects alone rewards the fragments; the size-aware score does not.
    assert autosegment._score_trial({"a": shredded}) > autosegment._score_trial(
        {"a": sized}
    )
    diameters = {"a": TRUE_DIAMETER_PX}
    assert autosegment._score_trial({"a": sized}, diameters) > autosegment._score_trial(
        {"a": shredded}, diameters
    )


def test_save_and_report_carry_the_size(tmp_path: Path) -> None:
    result = _run(pixel_size_um=0.5)
    config = tmp_path / "config.json"
    report = tmp_path / "report.html"

    result.save(config)
    result.report(report)

    saved = json.loads(config.read_text())
    assert saved["size"]["source"] == "estimated"
    assert saved["size"]["typical_diameter_um"] == pytest.approx(
        result.size.typical_diameter_um
    )
    assert "Object size" in report.read_text()
