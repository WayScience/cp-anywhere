# ty: ignore[import-not-found]
"""Capture real CellProfiler MeasureColocalization output for float32 images.

`generate_colocalization.py` feeds the module float64 arrays. Images read from
files are float32, and then NumPy keeps float32 sums, variances and
comparisons inside the module. This script runs the same module on float32
crops of real BBBC007 fields (see `fixtures/colocalization_float32/`) and
writes the expected columns next to them.

Run with the reference environment's Python and CellProfiler on PYTHONPATH:

    PYTHONPATH=$HOME/.cache/cp-anywhere/reference/cellprofiler \\
    ~/.cache/cp-anywhere/reference/venv/bin/python \\
    scripts/reference/generate_colocalization_float32.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellprofiler.modules import measurecolocalization as mc
from cellprofiler_core.image import Image
from generate_colocalization import (
    SOURCE_COMMIT,
    _default_settings,
    expected_columns,
    run_module,
)

OUT = Path(__file__).resolve().parents[2] / "fixtures/colocalization_float32"
SETTINGS = {
    "faster_both": _default_settings(images_or_objects=mc.M_IMAGES_AND_OBJECTS),
    "fast_both": _default_settings(
        images_or_objects=mc.M_IMAGES_AND_OBJECTS, fast_costes=mc.M_FAST
    ),
    "accurate_images": _default_settings(fast_costes=mc.M_ACCURATE),
    "threshold_30": _default_settings(
        thr=30.0, images_or_objects=mc.M_IMAGES_AND_OBJECTS
    ),
}


def main() -> None:
    provenance = json.loads((OUT / "provenance.json").read_text())
    cases = {}
    for crop in sorted(provenance["crops"]):
        data = np.load(OUT / f"{crop}.npz")
        images = {name: Image(data[name], convert=False) for name in ("DNA", "Actin")}
        assert all(image.pixel_data.dtype == np.float32 for image in images.values())
        for label, settings in SETTINGS.items():
            measurements, module, _ = run_module(
                images, {"Nuclei": data["Nuclei"]}, settings
            )
            cases[f"{crop}/{label}"] = {
                "crop": crop,
                "settings": settings,
                "expected": expected_columns(measurements, module, ["Nuclei"]),
            }
    provenance["reference"] = f"CellProfiler 4.2.8 @ {SOURCE_COMMIT}"
    provenance["numpy"] = np.__version__
    (OUT / "expected.json").write_text(
        json.dumps({"provenance": provenance, "cases": cases}, indent=1) + "\n"
    )
    print(f"wrote {len(cases)} cases to {OUT / 'expected.json'}")


if __name__ == "__main__":
    main()
