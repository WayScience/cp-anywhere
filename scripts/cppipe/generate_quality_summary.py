"""Record CellProfiler's experiment threshold columns and their input series.

Run with the pinned reference venv and reference checkout on PYTHONPATH:
    python scripts/cppipe/generate_quality_summary.py
"""

from __future__ import annotations

import json
import math
import warnings
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from generate_quality_thresholds import (
    Image,
    ImageSetList,
    Measurements,
    ObjectSet,
    Pipeline,
    Workspace,
    images,
    module,
)

if TYPE_CHECKING:
    from generate_quality_thresholds import MeasureImageQuality

REFERENCE = "2df090ff281cff80943fe679a1c3192fbda9cd6d"
OUT = (
    Path(__file__).resolve().parents[2]
    / "fixtures/cppipe/image_quality/quality_summary.json"
)


def encode(value: float) -> float | dict[str, str]:
    """Preserve non-finite numbers in strict JSON."""
    if math.isfinite(value):
        return float(value)
    marker = "NaN" if math.isnan(value) else "+Infinity" if value > 0 else "-Infinity"
    return {"nonfinite": marker}


def capture(quality: MeasureImageQuality, *, run_images: bool) -> dict[str, object]:
    """Get the raw inputs and real post_run outputs from Measurements."""
    quality.set_module_num(1)
    pipeline = Pipeline()
    pipeline.add_module(quality)
    image_sets = ImageSetList()
    group = quality.image_groups[0]
    columns = [
        threshold.threshold_feature_name(name)
        for name in group.image_names.value
        for threshold in quality.get_all_threshold_groups(group)
    ]
    with closing(Measurements()) as measurements:
        workspace = Workspace(
            pipeline, quality, None, ObjectSet(), measurements, image_sets
        )
        if run_images:
            # Exact binary factors avoid unrelated single-precision threshold drift.
            for index, scale in enumerate((0.5, 0.25, 1.0, 0.75)):
                measurements.next_image_set(index + 1)
                image_set = image_sets.get_image_set(index)
                workspace = Workspace(
                    pipeline, quality, image_set, ObjectSet(), measurements, image_sets
                )
                for name, pixels in images().items():
                    image_set.add(name, Image(pixels * np.float32(scale)))
                with np.errstate(invalid="ignore", divide="ignore"):
                    quality.run(workspace)
        else:
            series = (
                [0.25, np.nan, 0.875, np.inf, 0.125, -np.inf, 0.5],
                [np.nan, 0.75, np.inf, -np.inf, 0.125, np.nan, 0.25],
                [np.nan, 0.25, np.nan, np.nan, -np.inf, np.inf, np.nan],
                [np.nan, np.inf, -np.inf, np.nan, np.nan, np.nan, np.nan],
            )
            assert len(columns) == len(series)
            for column, values in zip(columns, series):
                measurements.add_all_measurements("Image", column, values)
        with warnings.catch_warnings():
            # NumPy returns NaN for the intentionally all-nonfinite series.
            if not run_images:
                warnings.simplefilter("ignore", RuntimeWarning)
            quality.post_run(workspace)
        return {
            "columns": {
                column: [
                    encode(x)
                    for x in measurements.get_all_measurements("Image", column)
                ]
                for column in columns
            },
            "experiment": {
                column: encode(measurements.get_experiment_measurement(column))
                for column in sorted(measurements.get_feature_names("Experiment"))
            },
        }


def main() -> None:
    """Write experiment results covering real image runs and nonfinite values."""
    edge = module(use_all=False)
    edge.image_groups[0].image_names.value = "Orig_DNA"
    assert edge.image_groups[0].image_names.value == ["Orig_DNA"]
    edge.image_groups[0].threshold_groups = edge.image_groups[0].threshold_groups[:4]
    data = {
        "cellprofiler_commit": REFERENCE,
        "cases": {
            "real_images": capture(module(use_all=True), run_images=True),
            "nonfinite": capture(edge, run_images=False),
        },
    }
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
