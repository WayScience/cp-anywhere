#  ty: ignore[import-not-found]
"""Run `.cppipe` pipelines on prepared fields with original CellProfiler 4.2.8.

This is the CellProfiler half of benchmarks/compare_cellprofiler_speed.py. It
runs in the pinned reference environment (see reference/install.sh), loads each
pipeline with CellProfiler's own loader, and runs its modules in order on one
image set per field. It reads and writes only files named in a job JSON file.
"""

# ruff: noqa: ANN001, ANN002, ANN003, ANN201, ANN202, E402, PLC0415

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cellprofiler_core.preferences
import numpy as np

cellprofiler_core.preferences.set_headless()

from cellprofiler_core.image import Image, ImageSetList, VanillaImage
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace


def install_selem_adapter() -> None:
    """Rename only the `selem` keyword to `footprint` for three skimage functions.

    CellProfiler 4.2.8's MeasureGranularity still passes `selem`, which the
    pinned scikit-image 0.21.0 no longer accepts. This is the same adapter that
    scripts/cppipe/generate_granularity_pipeline.py uses. It forwards every
    call unchanged, so the added cost is one dictionary check per call.
    """
    import functools

    import skimage.morphology

    for name in ("erosion", "dilation", "reconstruction"):
        original = getattr(skimage.morphology, name)

        @functools.wraps(original)
        def compatible(*args, _original=original, **kwargs):
            if "selem" in kwargs:
                kwargs["footprint"] = kwargs.pop("selem")
            return _original(*args, **kwargs)

        setattr(skimage.morphology, name, compatible)


# Scalar port of SLEEF 3.9.0 `acos_u35` (the non-fused `purec` path). It is the
# same arithmetic as crates/cp_anywhere/src/sleef_acos.rs, which carries the
# SLEEF license (Boost Software License 1.0, copyright Naoki Shibata and
# contributors). CellProfiler's minimum enclosing circle calls `numpy.arccos`;
# on this NumPy build that is the host's libm, which rounds differently from
# SLEEF in about one input in six. Swapping it in shows how much of a
# CellProfiler result depends on the host's math library.
_SLEEF_BRANCH = 0.5
_SLEEF_COEFFICIENTS = (
    0.166_666_666_666_649_75,
    0.075_000_000_003_785_82,
    0.044_642_856_813_771_024,
    0.030_381_959_280_381_322,
    0.022_371_761_819_320_483,
    0.017_359_569_912_236_146,
    0.013_887_151_845_016_092,
    0.012_153_605_255_773_773,
    0.006_606_077_476_277_171,
    0.019_290_454_772_679_107,
    -0.015_819_182_433_299_966,
    0.031_615_876_506_539_346,
)


def _sleef_acos(value: float) -> float:
    import math

    value = float(value)
    if not -1.0 <= value <= 1.0:
        return float("nan")
    magnitude = abs(value)
    small = magnitude < _SLEEF_BRANCH
    z = value * value if small else (1.0 - magnitude) * 0.5
    x = magnitude if small else math.sqrt(z)
    z2 = z * z
    z4 = z2 * z2
    z8 = z4 * z4
    quartets = []
    for i in range(3):
        j = i * 4
        low = z * _SLEEF_COEFFICIENTS[j + 1] + _SLEEF_COEFFICIENTS[j]
        high = z * _SLEEF_COEFFICIENTS[j + 3] + _SLEEF_COEFFICIENTS[j + 2]
        quartets.append(z2 * high + low)
    correction = (z8 * quartets[2] + (z4 * quartets[1] + quartets[0])) * (z * x)
    if small:
        return math.pi / 2 - (
            math.copysign(x, value) + math.copysign(correction, value)
        )
    angle = (x + correction) * 2.0
    return math.pi - angle if value < 0.0 else angle


def sleef_arccos(values):
    array = np.asarray(values, dtype=np.float64)
    out = np.array([_sleef_acos(v) for v in array.ravel()], dtype=np.float64)
    return out.reshape(array.shape) if array.ndim else out[()]


def arccos_difference_from_sleef(samples: int = 20000) -> float:
    """Fraction of random inputs where the host's `numpy.arccos` differs."""
    inputs = np.random.default_rng(0).uniform(-1.0, 1.0, samples)
    host = np.arccos(inputs).view(np.uint64)
    return float(np.mean(host != sleef_arccos(inputs).view(np.uint64)))


def load(path: Path) -> Pipeline:
    pipeline = Pipeline()
    pipeline.load(str(path))
    return pipeline


def run_field(pipeline: Pipeline, images: dict[str, np.ndarray]):
    """Run every enabled module once. Returns the workspace and elapsed seconds."""
    image_set_list = ImageSetList()
    image_set = image_set_list.get_image_set(0)
    for name, pixels in images.items():
        image_set.providers.append(
            VanillaImage(name, Image(pixels, convert=True, dimensions=2))
        )
    workspace = Workspace(
        pipeline, None, image_set, ObjectSet(), Measurements(), image_set_list
    )
    start = time.perf_counter()
    for module in pipeline.modules():
        if not module.enabled:
            continue
        workspace.set_module(module)
        module.run(workspace)
    return workspace, time.perf_counter() - start


def summary(workspace: Workspace) -> dict:
    """Labels, and every numeric measurement keyed by `object|feature`."""
    objects = {
        name: workspace.object_set.get_objects(name).segmented.copy()
        for name in workspace.object_set.get_object_names()
    }
    values = {}
    for scope in (*objects, "Image"):
        for feature in workspace.measurements.get_feature_names(scope):
            found = workspace.measurements.get_current_measurement(scope, feature)
            try:
                values[f"{scope}|{feature}"] = np.asarray(found, dtype=np.float64)
            except (TypeError, ValueError):
                continue  # text columns such as file names
    return {"objects": objects, "values": values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="job JSON written by the driver")
    job_path = parser.parse_args().job
    job = json.loads(job_path.read_text())
    work = Path(job["work_dir"])
    repeats, warmups = job["repeats"], job["warmups"]
    import cellprofiler

    install_selem_adapter()
    arccos = job.get("arccos", "host")
    results = work / job.get("results_dir", "cellprofiler")
    results.mkdir(exist_ok=True)
    host_arccos_differs = arccos_difference_from_sleef()
    if arccos == "sleef":
        np.arccos = sleef_arccos  # ty: ignore[invalid-assignment]
    report = {
        "arccos": arccos,
        "host_arccos_differs_from_sleef": host_arccos_differs,
        "engine": "CellProfiler 4.2.8 (original, headless)",
        "cellprofiler_version": getattr(cellprofiler, "__version__", "unknown"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "warmups": warmups,
        "repeats": repeats,
        "runs": [],
    }
    for case in job["cases"]:
        pipeline = load(Path(case["pipeline"]))
        fields = {
            name: {k: np.load(work / v) for k, v in channels.items()}
            for name, channels in case["fields"].items()
        }
        seconds: dict[str, list[float]] = {name: [] for name in fields}
        for turn in range(warmups + repeats):
            for name, images in fields.items():
                workspace, elapsed = run_field(pipeline, images)
                if turn >= warmups:
                    seconds[name].append(elapsed)
                if turn == 0:
                    found = summary(workspace)
                    stem = results / f"{case['id']}-{name}"
                    np.savez(f"{stem}.npz", **found["objects"])
                    np.savez(f"{stem}-measurements.npz", **found["values"])
        report["runs"].append(
            {
                "id": case["id"],
                "pipeline": case["pipeline"],
                "seconds": seconds,
                "median_seconds": {k: statistics.median(v) for k, v in seconds.items()},
            }
        )
        print(
            f"cellprofiler {case['id']}: "
            f"{sum(statistics.median(v) for v in seconds.values()):.3f} s total",
            flush=True,
        )
    Path(job["out"]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
