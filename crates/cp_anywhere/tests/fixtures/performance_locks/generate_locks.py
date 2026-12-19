"""Write `locks.json`: exact outputs of granularity, colocalization and image quality.

These are accuracy locks for performance work, not CellProfiler oracles. The
outputs come from the implementation as it stood before the speed-ups, so a
faster implementation must reproduce every float bit for bit. Inputs are made
from integers with a splitmix64 stream, so the Rust test rebuilds them exactly
without any file of pixels. Rerun this only to change what is locked, and say
why in the commit, because it moves the baseline.

    uv run python crates/cp_anywhere/tests/fixtures/performance_locks/generate_locks.py
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

import cp_anywhere as cp
from cp_anywhere import _native

OUT = Path(__file__).with_name("locks.json")
MASK64 = (1 << 64) - 1
MAX_U16 = 65535
BLOBS = 6


class Stream:
    """splitmix64, mirrored by `Stream` in `tests/performance_locks.rs`."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        return self.next() % n


def image(rows: int, cols: int, seed: int) -> list[float]:
    """Blobs plus noise from integer arithmetic, scaled to 0..1 by one division."""
    stream = Stream(seed)
    blobs = []
    for _ in range(BLOBS):
        blobs.append(
            (
                stream.below(rows),
                stream.below(cols),
                3000 + stream.below(40000),
                20 + stream.below(max(rows, cols) * 4),
            )
        )
    pixels = []
    for r in range(rows):
        for c in range(cols):
            value = 0
            for br, bc, peak, radius2 in blobs:
                distance2 = (r - br) ** 2 + (c - bc) ** 2
                value = max(value, peak - distance2 * (peak // radius2))
            value += stream.below(1500)
            pixels.append(min(max(value, 0), MAX_U16) / MAX_U16)
    return pixels


def labels(rows: int, cols: int, step: int, radius: int) -> list[int]:
    out = []
    per_row = (cols + step - 1) // step
    for r in range(rows):
        for c in range(cols):
            gr, gc = r // step, c // step
            cr, cc = gr * step + step // 2, gc * step + step // 2
            inside = (r - cr) ** 2 + (c - cc) ** 2 <= radius**2
            out.append(gr * per_row + gc + 1 if inside else 0)
    return out


def bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def bits_all(values) -> list[str]:
    return [bits(float(v)) for v in values]


def granularity_cases() -> list[dict]:
    specs = [
        (60, 52, 0.5, 0.5, 3, 8, False, 11),
        (64, 64, 1.0, 1.0, 2, 6, True, 12),
        (90, 70, 0.5, 0.25, 4, 10, False, 13),
        (45, 61, 0.75, 0.5, 5, 7, True, 14),
    ]
    cases = []
    for rows, cols, sub, back, element, length, f32, seed in specs:
        pixels = np.array(image(rows, cols, seed)).reshape(rows, cols)
        objects = {
            "Nuclei": np.array(labels(rows, cols, 12, 3), dtype=np.uint32).reshape(
                rows, cols
            ),
            "Cells": np.array(labels(rows, cols, 12, 5), dtype=np.uint32).reshape(
                rows, cols
            ),
        }
        result = cp.measure_granularity(
            pixels,
            objects=objects,
            subsample_size=sub,
            image_sample_size=back,
            element_size=element,
            granular_spectrum_length=length,
            _float32=f32,
        )
        cases.append(
            {
                "rows": rows,
                "cols": cols,
                "seed": seed,
                "subsample_size": sub,
                "image_sample_size": back,
                "element_size": element,
                "granular_spectrum_length": length,
                "float32": f32,
                "image": bits_all(result.image),
                "objects": {
                    name: [bits_all(scale) for scale in result.objects[name]]
                    for name in sorted(objects)
                },
            }
        )
    return cases


def colocalization_cases() -> list[dict]:
    rows, cols = 72, 64
    names = ["A", "B", "C", "D"]
    arrays = {
        name: np.array(image(rows, cols, 100 + i)).reshape(rows, cols)
        for i, name in enumerate(names)
    }
    lab = np.array(labels(rows, cols, 16, 6), dtype=np.uint32).reshape(rows, cols)
    hole_b = np.ones((rows, cols), dtype=bool)
    hole_b[10:30, 8:40] = False
    hole_d = np.ones((rows, cols), dtype=bool)
    hole_d[40:60, 20:50] = False
    variants = [
        ("plain", {}, False),
        ("masks_float32", {"masks": {"B": hole_b, "D": hole_d}}, True),
        ("costes", {"do_costes": True}, False),
        ("no_rwc", {"do_rwc": False, "threshold_percent": 25.0}, False),
    ]
    cases = []
    for name, extra, f32 in variants:
        kwargs = {
            "objects": lab,
            "wants_object_measurements": True,
            "_float32": f32,
            **extra,
        }
        kwargs.setdefault("do_costes", False)
        result = cp.measure_colocalization(arrays, **kwargs)
        cases.append(
            {
                "name": name,
                "rows": rows,
                "cols": cols,
                "images": names,
                "float32": f32,
                "masks": sorted(extra.get("masks", {})),
                "do_costes": bool(kwargs["do_costes"]),
                "do_rwc": bool(kwargs.get("do_rwc", True)),
                "threshold_percent": float(kwargs.get("threshold_percent", 15.0)),
                "image": {k: bits(float(v)) for k, v in sorted(result.image.items())},
                "objects": {k: bits_all(v) for k, v in sorted(result.objects.items())},
            }
        )
    return cases


def quality_cases() -> list[dict]:
    specs = [
        (64, 48, False, False, 21),
        (75, 60, False, True, 22),
        (77, 66, True, False, 23),
        (33, 29, False, False, 24),
        (40, 40, False, False, None),
    ]
    cases = []
    for rows, cols, f32, masked, seed in specs:
        if seed is None:
            pixels = np.full((rows, cols), 0.25)
        else:
            pixels = np.array(image(rows, cols, seed)).reshape(rows, cols)
        mask = None
        if masked:
            mask = np.ones((rows, cols), dtype=bool)
            mask[5:20, 7:30] = False
        raw = _native.measure_image_quality(
            np.ascontiguousarray(pixels),
            "X",
            [3, 5],
            True,
            True,
            2.0,
            f32,
            intensity=True,
            all_thresholds=True,
            mask=mask,
        )
        cases.append(
            {
                "rows": rows,
                "cols": cols,
                "seed": seed,
                "float32": f32,
                "masked": masked,
                "metrics": {k: bits(float(v)) for k, v in sorted(raw.items())},
            }
        )
    return cases


def main() -> None:
    data = {
        "about": "Bit-exact outputs of the code before the speed-ups; see generate_locks.py.",
        "granularity": granularity_cases(),
        "colocalization": colocalization_cases(),
        "quality": quality_cases(),
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
