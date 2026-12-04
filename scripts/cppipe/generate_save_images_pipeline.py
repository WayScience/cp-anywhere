# ty: ignore[import-not-found]
"""Generate a real .cppipe SaveImages module so cp_anywhere.cppipe's
translation can be checked against real CellProfiler's own literal
on-disk settings layout (see src/cp_anywhere/cppipe.py's
_SAVE_IMAGES_FIELDS and the project's standing file-format rule: never
guess a .cppipe field layout from source reading alone)."""

# ruff: noqa: E402

import json
from contextlib import closing
from pathlib import Path

import cellprofiler_core.preferences

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.saveimages import FN_FROM_IMAGE, FN_SINGLE_NAME, SaveImages
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures/cppipe/illumination"


def generate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    module = SaveImages()
    module.save_image_or_figure.value = "Image"
    module.image_name.value = "DNACorrected"
    module.file_name_method.value = FN_SINGLE_NAME
    module.single_file_name.value = "dna_corrected"
    module.file_format.value = "tiff"
    module.bit_depth.value = "16-bit integer"
    module.overwrite.value = True
    module.set_module_num(1)
    pipeline = Pipeline()
    pipeline.add_module(module)
    with (OUT / "save_images.cppipe").open("w") as stream:
        pipeline.dump(stream, save_image_plane_details=False)

    module.file_name_method.value = FN_FROM_IMAGE
    module.file_image_name.value = "DNA"
    module.wants_file_name_suffix.value = True
    module.file_name_suffix.value = "_corrected"
    module.overwrite.value = False
    with (OUT / "save_images_from_source.cppipe").open("w") as stream:
        pipeline.dump(stream, save_image_plane_details=False)

    # Read the original FileName_DNA measurement, not the array's name.
    # Run CellProfiler's real naming code without creating output directories.
    outputs = {}
    for source in ("plate.01.ome.tif", "field_without_extension", ".hidden", "μm.tif"):
        with closing(Measurements()) as measurements:
            measurements.add_image_measurement("FileName_DNA", source)
            workspace = Workspace(pipeline, module, None, None, measurements, None)
            destination = module.get_filename(
                workspace, make_dirs=False, check_overwrite=False
            )
            outputs[source] = Path(destination).name
    (OUT / "save_images_from_source.expected.json").write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    generate()
