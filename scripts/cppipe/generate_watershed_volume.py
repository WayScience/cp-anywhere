# ty: ignore[import-not-found]
"""Capture 3D marker Watershed labels from CellProfiler v4.2.8 (skimage 0.21.0)."""

# ruff: noqa: E402
from __future__ import annotations

import itertools
import json
from pathlib import Path

import cellprofiler_core.preferences
import numpy as np

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.measureobjectintensity import MeasureObjectIntensity
from cellprofiler.modules.watershed import Watershed
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/cp_anywhere/tests/data/watershed_volume.json"
)


def main() -> None:  # noqa: PLR0915 -- keep the reference settings and fixture together
    """Run the actual module with masks, ties, compactness and split marker IDs."""
    module = Watershed()
    module.set_module_num(1)
    module.operation.value = "Markers"
    module.use_advanced.value = False
    module.x_name.value = "Surface"
    module.y_name.value = "Cells"
    module.markers_name.value = "Seeds"
    intensity = MeasureObjectIntensity()
    intensity.set_module_num(2)
    intensity.images_list.value = "Surface"
    intensity.objects_list.value = "Cells"
    pipeline = Pipeline()
    pipeline.add_module(module)
    pipeline.add_module(intensity)
    pipeline.set_volumetric(True)
    module.connectivity.value = 2
    module.compactness.value = 0.25
    module.watershed_line.value = True
    module.mask_name.value = "Mask"
    with OUT.with_suffix(".cppipe").open("w", encoding="utf-8") as handle:
        pipeline.dump(handle)
    cases = []
    mask_remainder = 2
    for shape in ((3, 4, 5), (2, 3, 5), (3, 3, 3)):
        z, y, x = np.indices(shape)
        surface = (((2 * x + y * z) % 5) + 1).astype(np.float32) / 8
        markers = np.zeros(shape, dtype=np.uint16)
        markers.flat[0] = 9
        markers.flat[-1] = 17
        markers.flat[markers.size // 2] = 9
        mask = (x + 2 * y + 3 * z) % 5 != mask_remainder
        for connectivity, compactness, line, masked in itertools.product(
            (1, 2, 3), (0.0, 0.25), (False, True), (False, True)
        ):
            module.connectivity.value = connectivity
            module.compactness.value = compactness
            module.watershed_line.value = line
            module.mask_name.value = "Mask" if masked else "Leave blank"
            assert module.connectivity.value == connectivity
            sets = ImageSetList()
            images = sets.get_image_set(0)
            images.add("Surface", Image(surface, dimensions=3, convert=False))
            images.add("Seeds", Image(markers, dimensions=3, convert=False))
            images.add("Mask", Image(mask, dimensions=3, convert=False))
            objects = ObjectSet()
            measurements = Measurements()
            try:
                module.run(
                    Workspace(pipeline, module, images, objects, measurements, sets)
                )
                labels = objects.get_objects("Cells").segmented.copy()
                centers = {
                    name: measurements.get_current_measurement("Cells", name).tolist()
                    for name in (
                        "Location_Center_X",
                        "Location_Center_Y",
                        "Location_Center_Z",
                        "Number_Object_Number",
                    )
                }
                count = int(measurements.get_current_image_measurement("Count_Cells"))
                intensity.run(
                    Workspace(pipeline, intensity, images, objects, measurements, sets)
                )
                features = {
                    name: measurements.get_current_measurement("Cells", name).tolist()
                    for name in sorted(measurements.get_feature_names("Cells"))
                    if name.endswith("_Surface")
                }
            finally:
                measurements.close()
            cases.append(
                {
                    "shape": shape,
                    "surface": surface.ravel().tolist(),
                    "markers": markers.ravel().tolist(),
                    "mask": mask.ravel().tolist() if masked else None,
                    "connectivity": connectivity,
                    "compactness": compactness,
                    "watershed_line": line,
                    "labels": labels.ravel().tolist(),
                    "features": features,
                    "count": count,
                    "centers": centers,
                }
            )
    OUT.write_text(
        json.dumps(cases, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Captured {len(cases)} marker watershed cases")


if __name__ == "__main__":
    main()
