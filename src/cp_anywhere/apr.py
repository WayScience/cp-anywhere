"""Adaptive particle storage for 2D and 3D unsigned 16-bit images."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from . import _native

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class AprInfo:
    """Original shape, absolute error bound, and stored particle count."""

    shape: tuple[int, ...]
    tolerance: int
    particle_count: int


def _uint16(value: int, name: str) -> int:
    integer = index(value)
    if not 0 <= integer <= np.iinfo(np.uint16).max:
        raise ValueError(f"{name} must be an integer in [0, 65535]")
    return integer


def encode_apr(image: NDArray[np.uint16], *, tolerance: int = 0) -> bytes:
    """Encode a uint16 ``(Y, X)`` image or ``(Z, Y, X)`` stack as CPA-APR v1.

    ``tolerance`` is the maximum absolute error in raw sample units. Zero
    preserves every sample. Encoding does not rescale or clip the input.
    """
    if image.dtype.kind != "u" or image.dtype.itemsize != np.dtype(np.uint16).itemsize:
        raise TypeError("APR input must have dtype uint16")
    return _native.encode_apr(
        np.ascontiguousarray(image, dtype=np.uint16), _uint16(tolerance, "tolerance")
    )


def inspect_apr(data: bytes) -> AprInfo:
    """Validate a CPA-APR image and read its shape and particle count."""
    shape, tolerance, count = _native.inspect_apr(data)
    return AprInfo(tuple(shape), tolerance, count)


def decode_apr(data: bytes) -> NDArray[np.uint16]:
    """Reconstruct a CPA-APR image as a uint16 array of its original shape."""
    shape, pixels = _native.decode_apr(data)
    return pixels.reshape(shape)


def segment_apr(data: bytes, *, threshold: int) -> NDArray[np.uint32]:
    """Group particles at or above ``threshold`` that share a face.

    Return a ``uint32`` label image with background zero. No dense intensity
    image is created. This does not split touching foreground objects.
    """
    shape, labels = _native.segment_apr(data, _uint16(threshold, "threshold"))
    return labels.reshape(shape)
