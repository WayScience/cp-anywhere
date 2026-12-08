"""Experiment-wide CellProfiler image quality threshold measurements."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from . import _native

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from .batch import ImageSetResult


def summarize_image_quality_thresholds(
    columns: Mapping[str, Iterable[float]],
) -> dict[str, float]:
    """Return experiment Mean, Median and Std for per-image threshold columns.

    Each key must be a complete ``ImageQuality_Threshold...`` column name. Give
    one value per contributing image set, in experiment order. Leave missing
    values out or pass NaN. As in CellProfiler, NaN and both infinities are
    ignored, and Std is the population standard deviation. A column with no
    finite values produces three NaNs. The output keys include the statistic
    before the threshold method, e.g. ``ImageQuality_ThresholdMeanOtsu_DNA_2W``.

    Raises:
        ValueError: If a key is not a per-image threshold column name.
    """
    return _native.summarize_image_quality_thresholds(
        {k: list(v) for k, v in columns.items()}
    )


def summarize_batch_image_quality(
    results: Iterable[ImageSetResult],
) -> dict[str, float]:
    """Consume one experiment's batch results and return its threshold summaries.

    This does not keep the image sets, labels or other measurements in memory.
    A skipped field contributes only the thresholds measured before it was
    skipped. If no field emitted a column, it is absent from the result. Use
    :func:`summarize_image_quality_thresholds` with a declared empty series to
    report NaNs for an expected column with no measurements.
    """
    columns: dict[str, list[float]] = defaultdict(list)
    for result in results:
        if result.measurements is None:
            continue
        for name, value in result.measurements.features.get("Image", {}).items():
            if name.startswith("ImageQuality_Threshold"):
                columns[name].append(float(value))
    return _native.summarize_image_quality_thresholds(dict(columns))
