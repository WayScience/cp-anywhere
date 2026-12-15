# ty: ignore[import-not-found]
"""Capture CellProfiler 4.2.8 advanced 3D Watershed labels."""

# ruff: noqa: E402
import json
from io import StringIO
from pathlib import Path

import cellprofiler_core.preferences
import numpy as np

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.watershed import Watershed
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

OUT = Path(__file__).resolve().parents[2] / "crates/cp_anywhere/tests/data"
STEM = "watershed_advanced_volume"


def capture(
    pipeline: Pipeline, module: Watershed, images: dict[str, np.ndarray]
) -> dict:
    """Run both floods in CellProfiler and read the resulting objects."""
    sets = ImageSetList()
    image_set = sets.get_image_set(0)
    for name, pixels in images.items():
        image_set.add(
            name, Image(pixels, dimensions=3, convert=name.startswith("Reference"))
        )
    objects = ObjectSet()
    measurements = Measurements()
    try:
        module.run(Workspace(pipeline, module, image_set, objects, measurements, sets))
        return {
            "labels": objects.get_objects("Cells").segmented.ravel().tolist(),
            "count": int(measurements.get_current_image_measurement("Count_Cells")),
        }
    finally:
        measurements.close()


def volumes() -> dict[str, dict[str, np.ndarray]]:
    """Use round bodies, a plateau, and constant and nonzero backgrounds."""
    shape = (9, 11, 21)
    z, y, x = np.indices(shape)
    radius, left, right = 4, 5, 12
    region = ((z - 4) ** 2 + (y - 5) ** 2 + (x - left) ** 2 <= radius**2) | (
        (z - 4) ** 2 + (y - 5) ** 2 + (x - right) ** 2 <= radius**2
    )
    region[3:6, 3:6, 18:21] = True
    surface = np.where(region, 0.25 + ((z + y + x) % 4) / 16, 0).astype(np.float32)
    markers = np.zeros(shape, dtype=np.uint16)
    markers[4, 5, left] = 2
    markers[4, 5, right] = 7
    mask = region.copy()
    mask[3:6, 3, 18:21] = False
    plateau = np.zeros((5, 7, 12), dtype=bool)
    plateau[1:4, 1:6, 1:11] = True
    plateau_markers = np.zeros_like(plateau, dtype=np.uint16)
    plateau_markers[2, 3, 2] = 1
    full = np.ones((3, 4, 6), dtype=bool)
    full_markers = np.zeros_like(full, dtype=np.uint16)
    full_markers[0, 0, 0] = 1
    return {
        "touching": {
            "Surface": surface,
            "Seeds": markers,
            "Mask": mask,
            "ReferenceFloat": np.random.default_rng(428)
            .random(shape)
            .astype(np.float32)
            - np.float32(0.25),
        },
        "plateau": {
            "Surface": plateau.astype(np.float32),
            "Seeds": plateau_markers,
            "Mask": plateau,
            "ReferenceUint16": np.random.default_rng(31).integers(
                0, 65536, plateau.shape, dtype=np.uint16
            ),
        },
        "full": {
            "Surface": full.astype(np.float32),
            "Seeds": full_markers,
            "Mask": full,
            "ReferenceBool": np.indices(full.shape)[2] >= full.shape[2] // 2,
        },
        # Distance mode must threshold even nonzero original pixels in the
        # second flood. This case also omits the unused Markers and Mask inputs.
        "pedestal": {
            "Surface": surface + np.float32(0.0625),
            "ReferenceFloat": (x / shape[2] + (y % 2) * 0.125).astype(np.float32),
        },
    }


def main() -> None:
    """Run the same presets across modes and volume geometries."""
    module = Watershed()
    module.set_module_num(1)
    module.operation.value = "Markers"
    module.use_advanced.value = True
    module.x_name.value = "Surface"
    module.y_name.value = "Cells"
    module.markers_name.value = "Seeds"
    module.mask_name.value = "Mask"
    module.declump_method.value = "Shape"
    pipeline = Pipeline()
    pipeline.set_volumetric(True)
    pipeline.add_module(module)
    presets = (
        ("unsmoothed", 1, 0.0, 1, 0.0, 0, -1, "Cube,1", False),
        ("spaced", 1, 0.0, 2, 0.0, 0, -1, "Cube,1", False),
        ("smoothed", 2, 0.7, 2, 0.0, 0, -1, "Ball,1", True),
        ("even_cube", 3, 1.0, 1, 0.3, 1, -1, "Cube,2", False),
        ("limit", 1, 0.0, 3, 0.4, 1, 1, "Octahedron,1", False),
        ("no_peaks", 1, 0.0, 1, 1.0, 0, -1, "Ball,1", False),
    )
    datasets = volumes()
    cases = []
    modes = (
        ("Markers", 8, 1),
        ("Distance", 1, 1),
        ("Distance", 4, 2),
        ("Distance", 8, 3),
    )
    for mode, footprint, downsample in modes:
        module.operation.value = mode
        module.footprint.value = footprint
        module.downsample.value = downsample
        prefix = "" if mode == "Markers" else f"distance/{footprint}-xy{downsample}/"
        for (
            name,
            conn,
            sigma,
            spacing,
            threshold,
            border,
            count,
            strel,
            line,
        ) in presets:
            module.connectivity.value = conn
            module.gaussian_sigma.value = sigma
            module.min_dist.value = spacing
            module.min_intensity.value = threshold
            module.exclude_border.value = border
            module.max_seeds.value = count
            module.structuring_element.value = strel
            module.watershed_line.value = line
            for method in ("Shape", "Intensity"):
                module.declump_method.value = method
                for dataset, images in datasets.items():
                    if mode == "Markers" and "Seeds" not in images:
                        continue
                    reference = next(
                        key for key in images if key.startswith("Reference")
                    )
                    module.reference_name.value = (
                        reference if method == "Intensity" else "None"
                    )
                    handle = StringIO()
                    pipeline.dump(handle)
                    suffix = "/intensity" if method == "Intensity" else ""
                    cases.append(
                        {
                            "name": f"{prefix}{dataset}/{name}{suffix}",
                            "dataset": dataset,
                            "pipeline": handle.getvalue(),
                            **capture(pipeline, module, images),
                        }
                    )
    record = {
        "datasets": {
            dataset: {
                "shape": images["Surface"].shape,
                "images": {
                    name: pixels.ravel().tolist() for name, pixels in images.items()
                },
            }
            for dataset, images in datasets.items()
        },
        "cases": cases,
    }
    (OUT / f"{STEM}.json").write_text(
        json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print([(case["name"], case["count"]) for case in cases])


if __name__ == "__main__":
    main()
