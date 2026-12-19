"""Python gives the same bits as the locked outputs of the speed-ups.

``locks.json`` holds the exact outputs of granularity, colocalization and image
quality from before they were made faster (see ``generate_locks.py``). The Rust
test and ``scripts/wasm/check_performance_locks.mjs`` replay the same file, so
the three runtimes agree with each other and with the old results.
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import _native

LOCK_DIR = (
    Path(__file__).resolve().parents[1]
    / "crates/cp_anywhere/tests/fixtures/performance_locks"
)
# The spectral slope's FFT rounds differently in the last place; see the Rust test.
SLOPE_RELATIVE_TOLERANCE = 1e-12


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "generate_locks", LOCK_DIR / "generate_locks.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _generator()
LOCKS = json.loads((LOCK_DIR / "locks.json").read_text(encoding="utf-8"))


def _value(text: str) -> float:
    return struct.unpack(">d", bytes.fromhex(text))[0]


def _same(actual: float, locked: str, what: str) -> None:
    want = _value(locked)
    if math.isnan(want):
        assert math.isnan(actual), f"{what}: got {actual!r}, locked NaN"
    else:
        assert struct.pack(">d", float(actual)) == struct.pack(">d", want), (
            f"{what}: got {actual!r}, locked {want!r}"
        )


def _same_all(actual: object, locked: list[str], what: str) -> None:
    values = np.asarray(actual, dtype=np.float64).ravel()
    assert values.size == len(locked), f"{what}: length"
    for index, (value, text) in enumerate(zip(values, locked, strict=True)):
        _same(float(value), text, f"{what}[{index}]")


@pytest.mark.parametrize("case", LOCKS["granularity"], ids=lambda c: f"seed{c['seed']}")
def test_granularity_gives_the_locked_bits(case: dict) -> None:
    rows, cols = case["rows"], case["cols"]
    pixels = np.array(gen.image(rows, cols, case["seed"])).reshape(rows, cols)
    objects = {
        "Nuclei": np.array(gen.labels(rows, cols, 12, 3), dtype=np.uint32).reshape(
            rows, cols
        ),
        "Cells": np.array(gen.labels(rows, cols, 12, 5), dtype=np.uint32).reshape(
            rows, cols
        ),
    }
    result = cp.measure_granularity(
        pixels,
        objects=objects,
        subsample_size=case["subsample_size"],
        image_sample_size=case["image_sample_size"],
        element_size=case["element_size"],
        granular_spectrum_length=case["granular_spectrum_length"],
        _float32=case["float32"],
    )
    _same_all(result.image, case["image"], "image")
    for name, scales in case["objects"].items():
        assert len(result.objects[name]) == len(scales)
        for index, locked in enumerate(scales):
            _same_all(result.objects[name][index], locked, f"{name} scale {index}")


@pytest.mark.parametrize("case", LOCKS["colocalization"], ids=lambda c: c["name"])
def test_colocalization_gives_the_locked_bits(case: dict) -> None:
    rows, cols = case["rows"], case["cols"]
    arrays = {
        name: np.array(gen.image(rows, cols, 100 + index)).reshape(rows, cols)
        for index, name in enumerate(case["images"])
    }
    holes = {"B": (10, 30, 8, 40), "D": (40, 60, 20, 50)}
    masks = {}
    for name in case["masks"]:
        r0, r1, c0, c1 = holes[name]
        mask = np.ones((rows, cols), dtype=bool)
        mask[r0:r1, c0:c1] = False
        masks[name] = mask
    labels = np.array(gen.labels(rows, cols, 16, 6), dtype=np.uint32).reshape(
        rows, cols
    )
    kwargs: dict[str, Any] = {
        "objects": labels,
        "wants_object_measurements": True,
        "do_costes": case["do_costes"],
        "do_rwc": case["do_rwc"],
        "threshold_percent": case["threshold_percent"],
        "_float32": case["float32"],
    }
    if masks:
        kwargs["masks"] = masks
    result = cp.measure_colocalization(arrays, **kwargs)
    assert sorted(result.image) == sorted(case["image"])
    for key, locked in case["image"].items():
        _same(result.image[key], locked, f"image {key}")
    assert sorted(result.objects) == sorted(case["objects"])
    for key, locked in case["objects"].items():
        _same_all(result.objects[key], locked, f"objects {key}")


@pytest.mark.parametrize(
    "case", LOCKS["quality"], ids=lambda c: f"{c['rows']}x{c['cols']}"
)
def test_image_quality_gives_the_locked_bits(case: dict) -> None:
    rows, cols = case["rows"], case["cols"]
    if case["seed"] is None:
        pixels = np.full((rows, cols), 0.25)
    else:
        pixels = np.array(gen.image(rows, cols, case["seed"])).reshape(rows, cols)
    mask = None
    if case["masked"]:
        mask = np.ones((rows, cols), dtype=bool)
        mask[5:20, 7:30] = False
    metrics = _native.measure_image_quality(
        np.ascontiguousarray(pixels),
        "X",
        [3, 5],
        True,
        True,
        2.0,
        case["float32"],
        intensity=True,
        all_thresholds=True,
        mask=mask,
    )
    assert sorted(metrics) == sorted(case["metrics"])
    for key, locked in case["metrics"].items():
        if "PowerLogLogSlope" in key and math.isfinite(metrics[key]):
            want = _value(locked)
            assert abs(metrics[key] - want) <= SLOPE_RELATIVE_TOLERANCE * max(
                abs(want), 1.0
            )
        else:
            _same(metrics[key], locked, key)
