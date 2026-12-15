# ty: ignore[import-not-found]
"""Capture CellProfiler 4.2.8 MeasureImageAreaOccupied on ZYX grids."""

# ruff: noqa: E402
import json
from pathlib import Path

import cellprofiler_core.preferences
import numpy as np

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.measureimageareaoccupied import (
    O_BOTH,
    MeasureImageAreaOccupied,
)
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.modules.namesandtypes import LOAD_AS_MASK, NamesAndTypes
from cellprofiler_core.object import Objects, ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

OUT = Path(__file__).resolve().parents[2] / "fixtures/cppipe/area_occupied_volume"


def capture(
    pipeline: Pipeline,
    module: MeasureImageAreaOccupied,
    labels: np.ndarray,
    spacing: tuple[float, float, float] = (1, 1, 1),
) -> dict:
    sets = ImageSetList()
    images = sets.get_image_set(0)
    images.add("Binary", Image(labels != 0, dimensions=3, spacing=spacing))
    objects = ObjectSet()
    cells = Objects()
    cells.segmented = labels.copy()
    objects.add_objects(cells, "Cells")
    measurements = Measurements()
    try:
        module.run(Workspace(pipeline, module, images, objects, measurements, sets))
        return {
            name: float(measurements.get_current_image_measurement(name))
            for name in sorted(measurements.get_feature_names("Image"))
        }
    finally:
        measurements.close()


def main() -> None:
    """Write the pipeline, label data, and measurements from the real module."""
    module = MeasureImageAreaOccupied()
    module.set_module_num(1)
    module.operand_choice.value = O_BOTH
    module.images_list.value = "Binary"
    module.objects_list.value = "Cells"
    pipeline = Pipeline()
    pipeline.set_volumetric(True)
    pipeline.add_module(module)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "area.cppipe").open("w", encoding="utf-8") as handle:
        pipeline.dump(handle)

    labels = np.zeros((5, 6, 7), dtype=np.int32)
    labels[:3, 1:4, :3] = 2  # touches two boundaries
    labels[1:4, 3:5, 2:6] = 9  # adjacent to label 2
    labels[-1, -1, -1] = 2  # disconnected island of the same ID
    labels[2, 2, 1] = 0
    z, y, x = np.indices((3, 4, 5))
    checker = ((z + y + x) % 2).astype(np.int32)
    rng = np.random.default_rng(182)
    staggered = rng.integers(0, 5, size=(7, 5, 9), dtype=np.int32)
    missing_label = 3
    staggered[staggered == missing_label] = 0  # sparse IDs and ambiguous cubes
    volumes = (
        ("touching", labels),
        ("checker", checker),
        ("staggered", staggered),
        ("empty", labels * 0),
    )
    cases = []
    for name, data in volumes:
        cases.append(
            {
                "name": name,
                "shape": data.shape,
                "labels": data.ravel().tolist(),
                "features": capture(pipeline, module, data),
            }
        )
    (OUT / "oracle.json").write_text(
        json.dumps(cases, indent=2) + "\n", encoding="utf-8"
    )

    names = NamesAndTypes()
    names.set_module_num(1)
    names.single_load_as_choice.value = LOAD_AS_MASK
    names.single_image_provider.value = "Binary"
    names.process_as_3d.value = True
    names.x.value, names.y.value, names.z.value = 0.7, 1.3, 2.6
    module.set_module_num(2)
    calibrated = Pipeline()
    calibrated.set_volumetric(True)
    calibrated.add_module(names)
    calibrated.add_module(module)
    with (OUT / "area_calibrated.cppipe").open("w", encoding="utf-8") as handle:
        calibrated.dump(handle)
    # NamesAndTypes passes (Z, X, Y) to the image provider. Image.spacing
    # normalizes by the second entry; supplied objects have no parent image.
    spacing = (names.z.value, names.x.value, names.y.value)
    for index, (_, data) in enumerate(volumes):
        cases[index]["features"] = capture(calibrated, module, data, spacing=spacing)
    (OUT / "oracle_calibrated.json").write_text(
        json.dumps(cases, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
