# ty: ignore[import-not-found]
"""Capture intensity and threshold image quality columns from CP 4.2.8.

Run with the reference venv and the pinned checkout on PYTHONPATH. It writes
two ``MeasureImageQuality`` pipelines (explicit threshold groups, and all
threshold methods), two small input images, and the columns that the real
module wrote for them.
"""

# ruff: noqa: E402
from __future__ import annotations

import json
from pathlib import Path

import cellprofiler_core.preferences
import numpy as np

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.measureimagequality import O_SELECT, MeasureImageQuality
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

OUT = Path(__file__).resolve().parents[2] / "fixtures/cppipe/image_quality"
# method, object fraction, class count, variance or entropy, middle class side
EXPLICIT = (
    ("Otsu", 0.1, "Three classes", "Entropy", "Background"),
    ("Otsu", 0.1, "Two classes", "Weighted variance", "Foreground"),
    ("MoG", 0.29, "Two classes", "Weighted variance", "Foreground"),
    ("Background", 0.1, "Two classes", "Weighted variance", "Foreground"),
    ("Kapur", 0.1, "Two classes", "Weighted variance", "Foreground"),
    ("MCT", 0.1, "Two classes", "Weighted variance", "Foreground"),
)


def module(*, use_all: bool) -> MeasureImageQuality:
    """Build the module for the explicit or the all-methods pipeline."""
    quality = MeasureImageQuality()
    quality.images_choice.value = O_SELECT
    group = quality.image_groups[0]
    group.image_names.value = "DNA, Actin"
    group.include_image_scalings.value = False
    group.check_blur.value = False
    group.check_saturation.value = True
    group.check_intensity.value = True
    group.calculate_threshold.value = True
    group.use_all_threshold_methods.value = use_all
    if not use_all:
        for index, (method, fraction, classes, variance, middle) in enumerate(EXPLICIT):
            if index:
                quality.add_threshold_group(group)
            target = group.threshold_groups[index]
            target.threshold_method.value = method
            target.object_fraction.value = fraction
            target.two_class_otsu.value = classes
            target.use_weighted_variance.value = variance
            target.assign_middle_to_foreground.value = middle
    return quality


def images() -> dict[str, np.ndarray]:
    """Return two deterministic float32 images."""
    rows, cols = np.indices((40, 44))
    dna = ((39 * rows + 11 * cols + 7 * rows * cols) % 53 + (rows + cols) % 5) / 256
    dna[8:20, 10:22] += 0.5
    actin = ((17 * rows + 5 * cols + 3 * rows * cols) % 31) / 40 + 0.05
    return {"DNA": dna.astype(np.float32), "Actin": actin.astype(np.float32)}


def main() -> None:
    """Write the pipelines, input images, and golden columns."""
    inputs = images()
    for name, pixels in inputs.items():
        np.save(OUT / f"quality_thresholds.{name}.npy", pixels)
    record = {}
    for label, use_all in (("explicit", False), ("all", True)):
        quality = module(use_all=use_all)
        quality.set_module_num(1)
        pipeline = Pipeline()
        pipeline.add_module(quality)
        with (OUT / f"quality_thresholds_{label}.cppipe").open(
            "w", encoding="utf-8"
        ) as handle:
            pipeline.dump(handle)
        image_sets = ImageSetList()
        image_set = image_sets.get_image_set(0)
        for name, pixels in inputs.items():
            image_set.add(name, Image(pixels))
        measurements = Measurements()
        try:
            workspace = Workspace(
                pipeline, quality, image_set, ObjectSet(), measurements, image_sets
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                quality.run(workspace)
            record[label] = {
                column: np.asarray(
                    measurements.get_current_image_measurement(column)
                ).item()
                for column in sorted(measurements.get_feature_names("Image"))
            }
        finally:
            measurements.close()
    (OUT / "quality_thresholds.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
