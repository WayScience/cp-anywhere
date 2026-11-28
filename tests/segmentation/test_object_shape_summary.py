"""Per-object shape summary via the oracle-verified size/shape kernel."""

from __future__ import annotations

import numpy as np
import pytest

from cp_anywhere import autosegment, segment

_EXPECTED_KEYS = {"object_count"} | {
    f"{feature}_{stat}"
    for feature in ("solidity", "extent", "eccentricity")
    for stat in ("min", "mean", "median", "max")
}

_TWO_OBJECTS = 2.0
_THREE_OBJECTS = 3.0
_SLIVER_OBJECT_COUNT = 1.0
_SLIVER_MAX_EXTENT = 0.5
_MIN_HEALTHY_SOLIDITY = 0.5


def _labels(*, no_background: bool = False) -> np.ndarray:
    labels = np.zeros((12, 12), dtype=np.uint32)
    labels[1:5, 1:5] = 1  # full 4x4 square: solidity 1, extent 1
    labels[6:12, 6:8] = 2  # 6x2 bar: solidity 1, extent 1, elongated
    if no_background:
        labels[1:3, 9:11] = 3
    return labels


def test_summary_reports_known_shape_statistics() -> None:
    summary = segment.object_shape_summary(_labels())

    assert set(summary) == _EXPECTED_KEYS
    assert summary["object_count"] == _TWO_OBJECTS
    # Full squares and bars are convex raster regions: solidity 1.0.
    assert summary["solidity_min"] == pytest.approx(1.0)
    assert summary["solidity_max"] == pytest.approx(1.0)
    assert summary["extent_min"] == pytest.approx(1.0)
    # One near-square object and one elongated one: eccentricity spans
    # strictly between its min and 1.0.
    assert summary["eccentricity_min"] < summary["eccentricity_mean"] < 1.0


def test_summary_distinguishes_a_sliver_from_round_objects() -> None:
    # The S-BIAD discriminator, based on what the kernel actually
    # reports: a scattered one-pixel diagonal sliver keeps raster
    # solidity 1.0 (its thin hull equals its area) but is extreme in
    # extent and eccentricity, while round blobs are fat in extent.
    round_summary = segment.object_shape_summary(_labels())

    sliver = np.zeros((10, 10), dtype=np.uint32)
    for i in range(8):
        sliver[i, i] = 1
    sliver_summary = segment.object_shape_summary(sliver)

    assert sliver_summary["object_count"] == _SLIVER_OBJECT_COUNT
    assert sliver_summary["solidity_mean"] == pytest.approx(1.0)
    assert (
        sliver_summary["extent_mean"] < _SLIVER_MAX_EXTENT < round_summary["extent_min"]
    )
    assert sliver_summary["eccentricity_mean"] > round_summary["eccentricity_mean"]


_GAPPED_LABEL = 2  # filtered results can carry ID gaps like this one
_GAP_REPLACEMENT = 7


def test_non_consecutive_labels_match_consecutive_renumbering() -> None:
    labels = _labels()
    labels[labels == _GAPPED_LABEL] = _GAP_REPLACEMENT

    gapped_summary = segment.object_shape_summary(labels)
    consecutive_summary = segment.object_shape_summary(_labels())

    assert gapped_summary == consecutive_summary


def test_labels_without_background_still_renumber_to_consecutive_ids() -> None:
    labels = _labels(no_background=True)

    summary = segment.object_shape_summary(labels)

    assert summary["object_count"] == _THREE_OBJECTS
    assert summary["solidity_min"] == pytest.approx(1.0)


def test_empty_labels_report_zeroes() -> None:
    summary = segment.object_shape_summary(np.zeros((8, 8), dtype=np.uint32))

    assert set(summary) == _EXPECTED_KEYS
    assert summary["object_count"] == 0.0
    assert all(value == 0.0 for key, value in summary.items() if key != "object_count")


def _synthetic_field() -> dict[str, np.ndarray]:
    ys, xs = np.mgrid[0:48, 0:48]
    nuclei = np.full((48, 48), 0.05, dtype=np.float32)
    cells = np.full((48, 48), 0.05, dtype=np.float32)
    for cy, cx in ((12, 12), (12, 36), (36, 12), (36, 36)):
        nuclei += (np.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * 3.5**2)))).astype(
            np.float32
        )
        cells += (np.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * 9.0**2)))).astype(
            np.float32
        )
    return {"DNA": np.clip(nuclei, 0, 1), "AGP": np.clip(cells, 0, 1)}


def test_auto_candidates_carry_the_nuclei_shape_summary() -> None:
    field = _synthetic_field()
    outcomes, _failures = autosegment._run_pipeline_on_sample(
        autosegment.ClassicalPipeline(),
        {"field": (field["DNA"], field["AGP"])},
        phase="test",
        rows=[],
    )

    shape_summary = outcomes["field"].stats["nuclei_shape"]
    assert set(shape_summary) == _EXPECTED_KEYS
    assert shape_summary["object_count"] > 0.0
    # Round blob nuclei: the summary is a usable discriminator signal.
    assert shape_summary["solidity_mean"] > _MIN_HEALTHY_SOLIDITY
