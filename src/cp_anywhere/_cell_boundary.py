"""Whole-cell boundary checks from the shared Rust core.

The numbers come from ``cp_anywhere._native``, the same code the WASM build
runs. ``scripts/parity/cell_boundary_reference.py`` is the NumPy specification
that the tests compare against. The checks are experimental: validate them on
hand-reviewed fields before relying on them.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import _native

_IMAGE_NDIM = 2


def _labels(array: object, name: str) -> np.ndarray:
    labels = np.asarray(array)
    if labels.ndim != _IMAGE_NDIM or labels.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a 2D integer array")
    if labels.size and labels.min() < 0:
        raise ValueError(f"{name} must not contain negative labels")
    return np.ascontiguousarray(labels, dtype=np.uint32)


def unit_scale(image: object) -> np.ndarray:
    """A float64 copy of ``image``. Unsigned integers are divided by their maximum."""
    pixels = np.asarray(image)
    if pixels.ndim != _IMAGE_NDIM:
        raise ValueError("image must be a 2D array")
    if pixels.dtype.kind == "u":
        return np.ascontiguousarray(
            pixels.astype(np.float64) / float(np.iinfo(pixels.dtype).max)
        )
    return np.ascontiguousarray(pixels, dtype=np.float64)


def field_checks(
    cells: object,
    nuclei: object,
    image: object,
    *,
    reach_px: int,
    spacing: float = 3.0,
) -> dict[str, Any]:
    """Per-cell checks for one field.

    Returns ``ids``, ``crowded``, ``missed``, ``spill``, ``inner`` and
    ``edge_hi``, one entry per cell that does not touch the image border. A
    check with no value is ``None``. ``reach_px`` is how far outside a cell to
    look for signal it missed. ``spacing`` is how many median nuclear diameters
    apart two nuclei must be to count as separate.
    """
    result: dict[str, Any] = json.loads(
        _native.cell_field_checks(
            _labels(cells, "cells"),
            _labels(nuclei, "nuclei"),
            unit_scale(image),
            int(reach_px),
            float(spacing),
        )
    )
    return result


def reference_matches(predicted: object, reference: object) -> dict[str, Any]:
    """How each reference cell fared: ``matched``, ``split`` or ``merged``."""
    result: dict[str, Any] = json.loads(
        _native.cell_reference_matches(
            _labels(predicted, "predicted"), _labels(reference, "reference")
        )
    )
    return result
