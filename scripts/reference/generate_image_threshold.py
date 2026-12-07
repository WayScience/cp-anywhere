# ty: ignore[import-not-found]
"""Capture intensity and threshold measurements from CellProfiler 4.2.8.

Run with the reference venv and the pinned checkout on PYTHONPATH. Each case
drives the real ``MeasureImageQuality`` module twice on one supplied image:
once with ``Calculate intensity metrics`` and ``Use all thresholding methods``
turned on, and once with the explicit threshold groups in ``EXPLICIT``. The
pixels come from a small integer hash that the Rust test repeats exactly, so
no pixel data is stored. See ``image_quality_data/README.md``.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
from subprocess import check_output

import cellprofiler
import cellprofiler_core.preferences
import numpy as np
from numpy.typing import NDArray

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.measureimagequality import O_SELECT, MeasureImageQuality
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

SOURCE = "2df090ff281cff80943fe679a1c3192fbda9cd6d"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/cp_anywhere/tests/image_quality_data/threshold_oracle.tsv"
CHANNEL = "Orig_DNA"
PINNED = {
    "cellprofiler-core": "4.2.8",
    "centrosome": "1.2.3",
    "numpy": "1.23.5",
    "scipy": "1.9.3",
}
# Setting values: method, object fraction, class count, variance or entropy,
# middle class side. The Rust test repeats this list.
EXPLICIT = (
    ("MoG", 0.29, "Two classes", "Weighted variance", "Foreground"),
    ("MoG", 0.5, "Two classes", "Weighted variance", "Foreground"),
    ("MoG", 0.01, "Two classes", "Weighted variance", "Foreground"),
    ("Otsu", 0.1, "Three classes", "Entropy", "Background"),
    ("Kapur", 0.1, "Two classes", "Weighted variance", "Foreground"),
)
MASK = 0xFFFFFFFF


def hashed(count: int, seed: int, salt: int) -> NDArray[np.float64]:
    """Return ``count`` values in [0, 1) from a 32-bit integer hash."""
    x = np.arange(count, dtype=np.uint64)
    x = (x * 0x9E3779B1 + (seed * 7 + salt) * 0x85EBCA6B + 0x165667B1) & MASK
    x ^= x >> 15
    x = (x * 0x2C1B3C6D) & MASK
    x ^= x >> 12
    x = (x * 0x297A2D39) & MASK
    x ^= x >> 15
    return x.astype(np.float64) / 4294967296.0


def pixels_for(kind: str, shape: tuple[int, int], seed: int) -> NDArray[np.float64]:
    """Build the float64 source values; the Rust test repeats these formulas."""
    count = shape[0] * shape[1]
    u0, u1, u2 = (hashed(count, seed, salt) for salt in range(3))
    if kind == "uniform":
        values = u0
    elif kind == "bimodal":
        values = np.where(u1 < 0.15, 0.55 + 0.35 * u0, 0.04 + 0.12 * u2)
    elif kind == "trimodal":
        values = np.where(u1 < 0.1, 0.8 + 0.15 * u0, np.where(u1 < 0.4, 0.4 * u2, 0.1))
        values = values + 0.02 * u0
    elif kind == "dim":
        values = u0 * 0.01
    elif kind == "int8":
        values = np.floor(u0 * 256) / 255
    elif kind == "int16":
        values = np.floor(u0 * 65536) / 65535
    elif kind == "sparse":
        values = np.where(u1 < 0.02, 0.5 + 0.5 * u0, 0.0)
    elif kind == "negative":
        values = u0 - 0.5
    elif kind == "big":
        values = u0 * 5
    elif kind == "skew":
        values = u0 * u0 * u0
    elif kind == "saturated":
        values = np.where(u1 < 0.3, 1.0, u0)
    elif kind == "ramp":
        rows, cols = np.indices(shape)
        values = (((rows * 7 + cols * 3) % 97) / 96).reshape(-1)
    elif kind == "const":
        values = np.full(count, 0.25)
    elif kind == "zero":
        values = np.zeros(count)
    elif kind == "nan":
        values = np.where(u1 < 0.05, np.nan, u0)
    elif kind == "inf":
        values = np.where(u1 < 0.05, np.inf, u0)
    else:
        raise ValueError(kind)
    return np.asarray(values, dtype=np.float64).reshape(shape)


def mask_for(kind: str, shape: tuple[int, int], seed: int) -> NDArray[np.bool_] | None:
    """Build the mask; the Rust test repeats these formulas."""
    count = shape[0] * shape[1]
    if kind == "none":
        return None
    if kind == "random":
        return (hashed(count, seed, 3) < 0.7).reshape(shape)
    if kind == "all":
        return np.ones(shape, dtype=bool)
    if kind == "empty":
        return np.zeros(shape, dtype=bool)
    if kind == "single":
        flat = np.zeros(count, dtype=bool)
        flat[count // 2] = True
        return flat.reshape(shape)
    raise ValueError(kind)


def oracle(
    pixels: NDArray[np.floating],
    mask: NDArray[np.bool_] | None,
    *,
    explicit: bool,
) -> dict[str, float]:
    """Run the module and return the image-level columns it wrote."""
    module = MeasureImageQuality()
    module.set_module_num(1)
    module.images_choice.value = O_SELECT
    group = module.image_groups[0]
    group.image_names.value = CHANNEL
    group.include_image_scalings.value = False
    group.check_blur.value = False
    group.check_saturation.value = False
    group.check_intensity.value = not explicit
    group.calculate_threshold.value = True
    group.use_all_threshold_methods.value = not explicit
    if explicit:
        for index, spec in enumerate(EXPLICIT):
            if index:
                module.add_threshold_group(group)
            target = group.threshold_groups[index]
            method, fraction, classes, variance, middle = spec
            target.threshold_method.value = method
            target.object_fraction.value = fraction
            target.two_class_otsu.value = classes
            target.use_weighted_variance.value = variance
            target.assign_middle_to_foreground.value = middle
            assert target.threshold_method.value == method
            assert target.object_fraction.value == fraction
    pipeline = Pipeline()
    pipeline.add_module(module)
    image_sets = ImageSetList()
    image_set = image_sets.get_image_set(0)
    image_set.add(CHANNEL, Image(pixels, mask=mask, convert=False))
    measurements = Measurements()
    try:
        workspace = Workspace(
            pipeline, module, image_set, ObjectSet(), measurements, image_sets
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            module.run(workspace)
        return {
            name: float(
                np.asarray(measurements.get_current_image_measurement(name)).item()
            )
            for name in sorted(measurements.get_feature_names("Image"))
            if name.startswith("ImageQuality_")
        }
    finally:
        measurements.close()


# name, shape, dtype, kind, seed, mask kind
CASES = (
    ("uniform_small", (20, 30), "float32", "uniform", 1, "none"),
    ("uniform_f64", (20, 30), "float64", "uniform", 1, "none"),
    ("uniform_mask", (31, 29), "float32", "uniform", 2, "random"),
    ("uniform_mask_f64", (31, 29), "float64", "uniform", 2, "random"),
    ("bimodal", (48, 52), "float32", "bimodal", 3, "none"),
    ("bimodal_f64", (48, 52), "float64", "bimodal", 3, "none"),
    ("bimodal_mask", (48, 52), "float32", "bimodal", 4, "random"),
    ("trimodal", (60, 61), "float32", "trimodal", 5, "none"),
    ("trimodal_f64", (60, 61), "float64", "trimodal", 5, "none"),
    ("trimodal_mask", (60, 61), "float32", "trimodal", 6, "random"),
    ("dim", (40, 40), "float32", "dim", 7, "none"),
    ("int8", (64, 64), "float32", "int8", 8, "none"),
    ("int8_mask", (64, 64), "float32", "int8", 9, "random"),
    ("int16", (50, 70), "float32", "int16", 10, "none"),
    ("sparse", (80, 90), "float32", "sparse", 11, "none"),
    ("sparse_mask", (80, 90), "float32", "sparse", 12, "random"),
    ("negative", (30, 30), "float32", "negative", 13, "none"),
    ("negative_mask", (30, 30), "float64", "negative", 14, "random"),
    ("big", (35, 33), "float32", "big", 15, "none"),
    ("skew", (45, 55), "float32", "skew", 16, "none"),
    ("skew_f64", (45, 55), "float64", "skew", 16, "none"),
    ("saturated", (50, 50), "float32", "saturated", 17, "none"),
    ("saturated_mask", (50, 50), "float32", "saturated", 18, "random"),
    ("ramp", (64, 64), "float32", "ramp", 19, "none"),
    ("ramp_mask", (64, 64), "float32", "ramp", 20, "random"),
    ("const", (32, 32), "float32", "const", 21, "none"),
    ("const_f64", (32, 32), "float64", "const", 21, "none"),
    ("const_mask", (32, 32), "float32", "const", 22, "random"),
    ("zero", (32, 32), "float32", "zero", 23, "none"),
    ("one_pixel", (1, 1), "float32", "uniform", 24, "none"),
    ("two_pixels", (1, 2), "float32", "uniform", 25, "none"),
    ("three_pixels", (1, 3), "float32", "uniform", 26, "none"),
    ("four_pixels", (2, 2), "float32", "uniform", 27, "none"),
    ("nine_pixels", (3, 3), "float32", "uniform", 28, "none"),
    ("row", (1, 200), "float32", "uniform", 29, "none"),
    ("column", (150, 1), "float64", "bimodal", 30, "none"),
    ("small_odd", (7, 9), "float32", "uniform", 31, "none"),
    ("small_odd_f64", (7, 9), "float64", "uniform", 31, "none"),
    ("all_true_mask", (30, 30), "float32", "bimodal", 32, "all"),
    ("empty_mask", (30, 30), "float32", "uniform", 33, "empty"),
    ("single_mask", (30, 30), "float32", "uniform", 34, "single"),
    ("nan", (30, 31), "float32", "nan", 35, "none"),
    ("inf", (30, 31), "float32", "inf", 36, "none"),
    ("large_mog_sample", (513, 513), "float32", "bimodal", 37, "none"),
    ("large_mask", (400, 700), "float32", "trimodal", 38, "random"),
    ("wide_sort", (130, 140), "float64", "skew", 39, "none"),
)


KINDS = (
    "uniform",
    "bimodal",
    "trimodal",
    "dim",
    "int8",
    "int16",
    "sparse",
    "negative",
    "big",
    "skew",
    "saturated",
    "ramp",
    "const",
    "zero",
    "inf",
)
MASKS = ("none", "none", "random", "random", "all", "empty", "single")


def sweep_cases(count: int) -> list[tuple[str, tuple[int, int], str, str, int, str]]:
    """Draw seeded random cases for a wider, uncommitted comparison."""
    rng = np.random.RandomState(20261207)
    cases = []
    for index in range(count):
        shape = (int(rng.randint(1, 90)), int(rng.randint(1, 90)))
        cases.append(
            (
                f"sweep{index}",
                shape,
                str(rng.choice(["float32", "float64"])),
                str(rng.choice(KINDS)),
                int(rng.randint(1, 1000)),
                str(rng.choice(MASKS)),
            )
        )
    return cases


def main() -> None:
    """Write the compact golden table for the Rust test."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=int, default=0, help="random cases instead")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    source = cellprofiler.__file__
    assert source is not None
    checkout = Path(source).resolve().parents[1]
    head = check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if head != SOURCE or any(version(key) != pin for key, pin in PINNED.items()):
        msg = "Use the pinned CellProfiler checkout and reference/requirements.lock"
        raise RuntimeError(msg)
    rows = [
        f"# CellProfiler {SOURCE}; NumPy {np.__version__}; SciPy {version('scipy')}; "
        f"centrosome {version('centrosome')}",
    ]
    for name, shape, dtype, kind, seed, mask_kind in (
        sweep_cases(args.sweep) if args.sweep else CASES
    ):
        pixels = pixels_for(kind, shape, seed).astype(dtype)
        mask = mask_for(mask_kind, shape, seed)
        values: dict[str, float] = {}
        for explicit in (False, True):
            try:
                values.update(oracle(pixels, mask, explicit=explicit))
            except Exception as error:
                # CellProfiler itself fails here; record that it failed.
                values[f"ERROR_{'explicit' if explicit else 'all'}"] = float("nan")
                print(f"{name} explicit={explicit}: {type(error).__name__}: {error}")
        row = (
            name,
            *shape,
            dtype,
            kind,
            seed,
            mask_kind,
            *(f"{key}={value!r}" for key, value in values.items()),
        )
        rows.append("\t".join(map(str, row)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
