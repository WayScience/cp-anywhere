"""Regenerate the oracle labels for crates/cp_anywhere/tests/pretrained_parity.rs.

Runs the real Python AutoSegment pipelines (StarDist, InstanSeg, Cellpose,
SplineDist) on crops of reference/vendor/s_biad1323/dapi_level1_crop.npy and
stores their nuclei labels. Needs the native extension built with all four
model features:

    env -u CONDA_PREFIX uv run --frozen maturin develop --release --uv \
        --features stardist-model,instanseg-model,cellpose-model,splinedist-model
    env -u CONDA_PREFIX uv run --frozen python \
        crates/cp_anywhere/tests/pretrained_fixtures/generate_pretrained_labels.py
"""

from pathlib import Path

import numpy as np

from cp_anywhere.autosegment import (
    CellposePipeline,
    InstanSegPipeline,
    SplineDistPipeline,
    StarDistPipeline,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
IMAGE = np.load(ROOT / "reference/vendor/s_biad1323/dapi_level1_crop.npy")

# (case name, image slice). `full` needs no SplineDist padding (384 = 24 * 16);
# `odd` is 289 x 328, so both axes are reflect-padded.
CROPS = {
    "full": IMAGE,
    "odd": IMAGE[11:300, 5:333],
}
PIPELINES = {
    "stardist": StarDistPipeline(),
    "instanseg": InstanSegPipeline(),
    "cellpose": CellposePipeline(),
    "splinedist": SplineDistPipeline(),
    # Non-default StarDist thresholds.
    "stardist_tuned": StarDistPipeline(
        overrides={"prob_thresh": 0.6, "nms_thresh": 0.2}
    ),
}

for pipeline_name, pipeline in PIPELINES.items():
    for crop_name, crop in CROPS.items():
        crop = np.ascontiguousarray(crop)
        labels = pipeline.run(crop, crop).nuclei
        dtype = np.uint8 if labels.max() < 256 else np.uint16  # noqa: PLR2004
        np.save(OUT / f"{pipeline_name}_{crop_name}.npy", labels.astype(dtype))
        print(pipeline_name, crop_name, labels.shape, int(labels.max()))
