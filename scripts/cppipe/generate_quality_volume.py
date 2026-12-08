# ty: ignore[import-not-found]
"""Run CellProfiler 4.2.8 MeasureImageQuality on grayscale volumes."""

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
SHAPE = (9, 11, 17)
BINARY_CUTOFF = 0.4


def main() -> None:
    """Write the original pipeline, input pixels, mask, and measured columns."""
    z, y, x = np.indices(SHAPE)
    pixels = ((11 * x + 7 * y + 13 * z + x * y + 5 * z * y) % 101 + 1).astype(
        np.float32
    ) / np.float32(128)
    mask = (z + x * y) % 5 != 0
    quality = MeasureImageQuality()
    quality.set_module_num(1)
    quality.images_choice.value = O_SELECT
    group = quality.image_groups[0]
    group.image_names.value = "DNA"
    group.check_blur.value = True
    group.check_saturation.value = True
    group.check_intensity.value = True
    group.include_image_scalings.value = True
    group.calculate_threshold.value = True
    group.use_all_threshold_methods.value = True
    group.scale_groups[0].scale.value = 3
    quality.add_scale_group(group)
    group.scale_groups[1].scale.value = 5
    pipeline = Pipeline()
    pipeline.add_module(quality)
    pipeline.set_volumetric(True)
    with (OUT / "quality_volume.cppipe").open("w", encoding="utf-8") as handle:
        pipeline.dump(handle)
    record = {}
    for label, data, include in (
        ("unmasked", pixels, None),
        ("masked", pixels, mask),
        ("empty_mask", pixels, mask & False),
        ("binary", pixels > BINARY_CUTOFF, None),
        # Keep the exact pixels from a sweep that exposed wasm32 log2 rounding.
        (
            "kapur",
            np.load(OUT / "quality_volume.kapur.npy"),
            np.load(OUT / "quality_volume.kapur_mask.npy"),
        ),
    ):
        image_sets = ImageSetList()
        image_set = image_sets.get_image_set(0)
        image_set.add("DNA", Image(data, mask=include, dimensions=3, scale=4095))
        measurements = Measurements()
        try:
            workspace = Workspace(
                pipeline, quality, image_set, ObjectSet(), measurements, image_sets
            )
            with np.errstate(all="ignore"):
                quality.run(workspace)
            record[label] = {
                name: np.asarray(
                    measurements.get_current_image_measurement(name)
                ).item()
                for name in sorted(measurements.get_feature_names("Image"))
            }
        finally:
            measurements.close()
    (OUT / "quality_volume.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.save(OUT / "quality_volume.DNA.npy", pixels)
    np.save(OUT / "quality_volume.mask.npy", mask)
    np.save(OUT / "quality_volume.binary.npy", pixels > BINARY_CUTOFF)


if __name__ == "__main__":
    main()
