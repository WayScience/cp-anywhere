# ty: ignore[import-not-found]
"""Capture basic 3D Distance Watershed from CellProfiler 4.2.8."""

# ruff: noqa: E402
import json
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


def volumes() -> dict[str, np.ndarray]:
    """Exercise connected basins, distant peaks, ties, and constant inputs."""
    z, y, x = np.indices((7, 8, 26))
    radius = 3
    left_x, right_x = 6, 18
    bridge_z, bridge_y = 3, 3
    left = (z - 2) ** 2 + (y - 3) ** 2 + (x - left_x) ** 2 <= radius**2
    right = (z - 3) ** 2 + (y - 4) ** 2 + (x - right_x) ** 2 <= radius**2
    bridge = (z == bridge_z) & (y == bridge_y) & (x >= left_x) & (x <= right_x)
    plateau_depth, plateau_left, plateau_right = 4, 5, 20
    return {
        "binary_bridge": left | right | bridge,
        "gray_bridge": np.where(left | right | bridge, 0.7, (x % 5) / 40).astype(
            np.float32
        ),
        "border_and_plateau": (
            (z < plateau_depth)
            & (y < plateau_depth)
            & ((x < plateau_left) | (x > plateau_right))
        ),
        "constant": np.ones((3, 4, 5), dtype=bool),
    }


def run_case(
    pipeline: Pipeline, module: Watershed, pixels: np.ndarray, *, convert: bool
) -> tuple[list[int], int]:
    """Run the module with decoded pixels or CellProfiler's usual conversion."""
    sets = ImageSetList()
    images = sets.get_image_set(0)
    images.add("Surface", Image(pixels, dimensions=3, convert=convert))
    objects = ObjectSet()
    measurements = Measurements()
    try:
        module.run(Workspace(pipeline, module, images, objects, measurements, sets))
        labels = objects.get_objects("Cells").segmented.ravel().tolist()
        count = int(measurements.get_current_image_measurement("Count_Cells"))
        return labels, count
    finally:
        measurements.close()


def main() -> None:
    """Write one original pipeline and labeled reference cases."""
    module = Watershed()
    module.set_module_num(1)
    module.operation.value = "Distance"
    module.use_advanced.value = False
    module.x_name.value = "Surface"
    module.y_name.value = "Cells"
    pipeline = Pipeline()
    pipeline.set_volumetric(True)
    pipeline.add_module(module)
    with (OUT / "watershed_distance_volume.cppipe").open(
        "w", encoding="utf-8"
    ) as handle:
        pipeline.dump(handle)
    cases = []
    precision_cases = {
        "float32_block_means": np.random.default_rng(789)
        .random((4, 10, 38))
        .astype(np.float32),
        "float64_otsu_bin_edges": np.random.default_rng(0).integers(0, 2, (3, 8, 10))
        * 0.3
        + 0.1,
    }
    settings = ((1, 1), (3, 1), (4, 1), (8, 1), (3, 2), (4, 3), (8, 5))
    for name, pixels in (volumes() | precision_cases).items():
        for footprint, downsample in ((3, 2),) if name in precision_cases else settings:
            module.footprint.value = footprint
            module.downsample.value = downsample
            labels, count = run_case(pipeline, module, pixels, convert=False)
            pipeline_labels, pipeline_count = (
                run_case(pipeline, module, pixels, convert=True)
                if pixels.dtype == np.float64
                else (labels, count)
            )
            cases.append(
                {
                    "name": name,
                    "shape": pixels.shape,
                    "surface": pixels.ravel().tolist(),
                    "dtype": pixels.dtype.name,
                    "footprint": footprint,
                    "downsample": downsample,
                    "labels": labels,
                    "count": count,
                    **(
                        {
                            "pipeline_labels": pipeline_labels,
                            "pipeline_count": pipeline_count,
                        }
                        if pixels.dtype == np.float64
                        else {}
                    ),
                }
            )
    (OUT / "watershed_distance_volume.json").write_text(
        json.dumps(cases, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Captured {len(cases)} basic Distance Watershed cases")


if __name__ == "__main__":
    main()
