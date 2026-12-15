"""Marker-controlled segmentation of grayscale ZYX volumes."""

import numpy as np

from cp_anywhere import _native
from cp_anywhere.api import _convert_mask, _image_array

VOLUME_NDIM = 3


def distance_watershed(
    surface: object, *, footprint: int = 8, downsample: int = 1
) -> np.ndarray:
    """Run basic 3D Distance Watershed.

    Pass a finite grayscale ZYX volume. The result is a ZYX uint32 label
    array. The footprint is the width of the cube used to find seeds.
    Downsampling averages blocks along Y and X only and resizes labels back
    to the original grid. A factor of one leaves the input grid unchanged.
    """
    array = np.asarray(surface)
    pixels = _image_array(
        array.astype(np.uint8) if array.dtype.kind == "b" else array, None
    )
    if pixels.ndim != VOLUME_NDIM:
        raise ValueError("distance_watershed requires a 3D ZYX surface")
    if not 0 < footprint <= np.iinfo(np.int32).max:
        raise ValueError(
            "distance_watershed requires a positive footprint fitting int32"
        )
    if not 0 < downsample <= np.iinfo(np.int32).max:
        raise ValueError(
            "distance_watershed requires a positive downsample factor fitting int32"
        )
    return _native.distance_watershed_volume(
        pixels.ravel(), pixels.shape, footprint, downsample, array.dtype == np.float32
    ).reshape(pixels.shape)


def marker_watershed(  # noqa: PLR0913 -- expose the three CellProfiler settings directly
    surface: object,
    markers: object,
    *,
    mask: object | None = None,
    connectivity: int = 1,
    compactness: float = 0.0,
    watershed_line: bool = False,
) -> np.ndarray:
    """Run CellProfiler 4.2.8's non-advanced marker Watershed on a volume.

    Pass a finite grayscale surface and nonnegative integer markers with the
    same ZYX shape. Zero is background; positive IDs mark seed voxels. The
    optional boolean mask limits the flood. Connectivity 1, 2 and 3 include
    face, face/edge and face/edge/corner neighbors, respectively.

    The result is a ZYX uint32 array. Connected regions are numbered in
    raster order, so output IDs need not match the input marker IDs.
    """
    pixels = _image_array(surface, None)
    if pixels.ndim != VOLUME_NDIM:
        raise ValueError("marker_watershed requires a 3D ZYX surface")
    seeds = np.asarray(markers)
    if seeds.shape != pixels.shape or seeds.dtype.kind not in "iu":
        raise ValueError("markers must be an integer array with the surface shape")
    if seeds.min() < 0 or seeds.max() > np.iinfo(np.int32).max:
        raise ValueError("marker IDs must be nonnegative and fit int32")
    include = _convert_mask(mask, pixels.shape)
    labels = _native.marker_watershed_volume(
        pixels.ravel(),
        np.ascontiguousarray(seeds, dtype=np.uint32).ravel(),
        pixels.shape,
        None if include is None else include.ravel(),
        connectivity,
        compactness,
        watershed_line,
    )
    return labels.reshape(pixels.shape)
