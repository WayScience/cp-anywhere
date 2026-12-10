"""Quality measurements are checked against conditions the benchmark controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.validation import quality_tracks as qt

_SIZE = 64
_MONOTONE = 1.0


def _image() -> np.ndarray:
    rng = np.random.default_rng(0)
    rows, cols = np.indices((_SIZE, _SIZE))
    spots = sum(
        np.exp(-(((rows - r) ** 2 + (cols - c) ** 2) / 18.0))
        for r, c in rng.integers(8, _SIZE - 8, (12, 2))
    )
    return (spots / spots.max()).astype(np.float32)


def test_level_zero_changes_nothing() -> None:
    image = _image()
    for kind in ("blur", "noise", "illumination"):
        assert np.allclose(qt.degrade(image, kind, 0.0, 1), image)
    assert np.allclose(qt.degrade(image, "saturation", 1.0, 1), image)


def test_blur_keeps_the_total_signal_and_smooths() -> None:
    image = _image().astype(np.float64)
    blurred = qt.gaussian_blur(image, 2.0)
    assert blurred.shape == image.shape
    assert blurred.sum() == pytest.approx(image.sum(), rel=0.05)
    assert np.abs(np.diff(blurred, axis=1)).sum() < np.abs(np.diff(image, axis=1)).sum()


def test_degradations_are_repeatable_for_a_seed() -> None:
    image = _image()
    first = qt.degrade(image, "noise", 0.1, 3)
    assert np.array_equal(first, qt.degrade(image, "noise", 0.1, 3))
    assert not np.array_equal(first, qt.degrade(image, "noise", 0.1, 4))


def test_blur_lowers_focus_and_saturation_raises_percent_maximal() -> None:
    image = _image()
    sharp = qt.measurements({"nuclei": image})
    blurred = qt.measurements({"nuclei": qt.degrade(image, "blur", 3.0, 1)})
    assert (
        blurred["feat_ImageQuality_LocalFocusScore_nuclei_20"]
        < sharp["feat_ImageQuality_LocalFocusScore_nuclei_20"]
    )
    clipped = qt.measurements({"nuclei": qt.degrade(image, "saturation", 0.9, 1)})
    assert (
        clipped["feat_ImageQuality_PercentMaximal_nuclei"]
        > sharp["feat_ImageQuality_PercentMaximal_nuclei"]
    )


def test_a_measurement_that_follows_a_condition_is_found_inside_every_stack() -> None:
    rows = []
    for stack in range(3):
        for level in range(6):
            rows.append(
                {
                    "stack": stack,
                    "level": float(level - 2),
                    "feat_ImageQuality_FocusScore_nuclei": 10.0
                    - abs(level - 2)
                    + stack,
                    "feat_Intensity_Median_nuclei": float(
                        np.random.default_rng(stack * 7 + level).random()
                    ),
                }
            )
    table = pd.DataFrame(rows)
    result = qt.validate_conditions(table, "level", ["stack"]).set_index("measurement")
    tracked = result.loc["ImageQuality_FocusScore_nuclei"]
    assert tracked["within_stack_mean_spearman"] == pytest.approx(-_MONOTONE)
    assert tracked["share_of_stacks_tracking"] == _MONOTONE
    assert (
        abs(result.loc["Intensity_Median_nuclei", "within_stack_mean_spearman"]) < 0.9
    )
