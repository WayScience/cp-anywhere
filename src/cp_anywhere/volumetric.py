"""Optional 3D volumetric features, run through the external zedprofiler package.

`ZedProfiler <https://github.com/WayScience/ZedProfiler>`_ measures the
morphology of objects inside 3D volumetric (z-stack) images: intensity,
volume size and shape, neighbors, texture, granularity, and two-channel
colocalization. This module is a thin adapter. It sends your channels
and compartments to ZedProfiler and packs the per-object measurements
into a :class:`cp_anywhere.MeasurementResult`, so 3D features land in
the same tables as every other family -- :meth:`to_sqlite`,
:meth:`to_duckdb`, :meth:`to_parquet`, and :meth:`rows` all work
unchanged.

The package is an optional dependency. Install it with the extra
``pip install "cp-anywhere[zedprofiler]"``; without it,
:func:`measure_volumetric` raises an ``ImportError`` that names the
extra. These features are ZedProfiler's own, not CellProfiler
measurements, and carry no CellProfiler-parity claim. Column names keep
ZedProfiler's own convention
(``<Compartment>_<Channel>_<FeatureType>_<Measurement>``, such as
``Cells_DNA_Intensity_MeanIntensity``) unchanged, so tables from this
call can be matched against ZedProfiler's own Parquet outputs.

Channels and compartments are ``(z, y, x)`` arrays on one shared grid,
and ``spacing`` is the ``(z, y, x)`` voxel size in one consistent unit.
Every selected feature type runs once per channel and compartment,
matching ZedProfiler's own command-line dispatch. Volume size and shape
values do not depend on the channel, so those columns repeat per
channel name. Colocalization runs once per ordered channel pair.

Python only: this family calls the external package directly and has
no Rust core or WASM port. It is a named exception to the project's
cross-compatibility rule, chosen because the feature source is itself a
separate Python package.

Usage::

    from cp_anywhere import measure_volumetric

    result = measure_volumetric(
        {"DNA": dna_stack, "Actin": actin_stack},
        {"Cells": cell_labels},
        spacing=(1.0, 0.4, 0.4),
        image_id="PLATE01_A01_f1",
    )
    mean = result.features["Cells"]["Cells_DNA_Intensity_MeanIntensity"]
    result.to_sqlite("field.sqlite")

``spacing`` is the ``(z, y, x)`` voxel size; ZedProfiler's anisotropy
handling models one z over xy ratio, so the z size must be at least the
transverse sizes and the two transverse sizes must be equal
(``z >= y == x``).
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

from .api import MeasurementResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    import pandas as pd

__all__ = ["VOLUMETRIC_FEATURE_TYPES", "measure_volumetric"]

#: Feature types :func:`measure_volumetric` can run, in dispatch order.
VOLUMETRIC_FEATURE_TYPES = (
    "intensity",
    "volume_size_shape",
    "neighbors",
    "texture",
    "granularity",
    "colocalization",
)

_INSTALL_HINT = (
    "measure_volumetric needs the external zedprofiler package, an "
    'optional dependency. Install it with "pip install '
    '\'cp-anywhere[zedprofiler]\'" (or "uv sync --group extras" inside '
    "a checkout)."
)
_ID_COLUMN = "Metadata_Object_ObjectID"
# ZedProfiler's per-image bookkeeping columns, dropped by exact name
# (not by prefix, so a compartment genuinely named "Metadata" keeps its
# real features); the object-ID column is the merge key, not a feature.
_BOOKKEEPING_COLUMNS = frozenset(
    {
        "Metadata_Object_ObjectID",
        "Metadata_Experiment_ImageSet",
        "Metadata_Imaging_ImageID",
    }
)
_ID_COLUMN = "Metadata_Object_ObjectID"
# ZedProfiler's per-image bookkeeping columns, dropped by exact name
# (not by prefix, so a compartment genuinely named "Metadata" keeps its
# real features); the object-ID column is the merge key, not a feature.
_BOOKKEEPING_COLUMNS = frozenset(
    {
        "Metadata_Object_ObjectID",
        "Metadata_Experiment_ImageSet",
        "Metadata_Imaging_ImageID",
    }
)
_RESERVED_COMPARTMENT = "Image"
_EXPECTED_NDIM = 3
_EXPECTED_SPACING_LENGTH = 3


def measure_volumetric(
    images: Mapping[str, object],
    objects: Mapping[str, object],
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    image_id: str = "",
    feature_types: Iterable[str] | None = None,
) -> MeasurementResult:
    """Measure ZedProfiler's 3D features for one field of view.

    ``images`` maps channel names to ``(z, y, x)`` arrays and ``objects``
    maps compartment names to matching 3D label arrays (positive object
    IDs, zero for background). ``spacing`` is the ``(z, y, x)`` voxel
    size; ZedProfiler uses it to correct anisotropic measurements and
    requires ``z >= y == x``. ``feature_types`` selects from
    :data:`VOLUMETRIC_FEATURE_TYPES` (all of them by default).

    The result holds one feature scope per compartment, with the object
    IDs in ``result.object_ids`` aligned to every column, and column
    names exactly as ZedProfiler writes them.
    """

    try:
        from zedprofiler.featurization import (
            colocalization,
            granularity,
            intensity,
            neighbors,
            texture,
            volumesizeshape,
        )
        from zedprofiler.IO import loading_classes
    except ImportError as error:
        raise ImportError(_INSTALL_HINT) from error

    image_arrays = {name: np.asarray(value) for name, value in images.items()}
    object_arrays = {name: np.asarray(value) for name, value in objects.items()}
    _validate_inputs(image_arrays, object_arrays, spacing)
    requested = (
        tuple(feature_types) if feature_types is not None else VOLUMETRIC_FEATURE_TYPES
    )
    _validate_feature_types(requested)

    runners: dict[str, Callable[..., pd.DataFrame]] = {
        "intensity": lambda loader, obj: intensity.compute_intensity(obj),
        "volume_size_shape": (
            lambda loader, obj: volumesizeshape.compute_volume_size_shape(
                image_set_loader=loader, object_loader=obj
            )
        ),
        "neighbors": lambda loader, obj: neighbors.compute_neighbors(obj),
        "texture": lambda loader, obj: texture.compute_texture(obj),
        "granularity": lambda loader, obj: granularity.compute_granularity(obj),
    }

    loader = loading_classes.ImageSetLoader.from_image_dict(
        {**image_arrays, **object_arrays},
        anisotropy_spacing=tuple(spacing),
        image_set_name=image_id or None,
        label_key_names=list(object_arrays),
    )
    features: dict[str, dict[str, float | int | np.ndarray]] = {}
    object_ids: dict[str, np.ndarray] = {}
    channels = list(image_arrays)
    if not (
        any(feature_type != "colocalization" for feature_type in requested)
        or ("colocalization" in requested and len(channels) > 1)
    ):
        raise ValueError(
            "feature_types selects nothing runnable: give at least one "
            'single-channel type, or "colocalization" with at least two '
            "channels"
        )
    for compartment in object_arrays:
        frames = []
        for channel in channels:
            object_loader = loading_classes.ObjectLoader(loader, channel, compartment)
            frames.extend(
                runners[feature_type](loader, object_loader)
                for feature_type in requested
                if feature_type != "colocalization"
            )
        if "colocalization" in requested and len(channels) > 1:
            for first, second in itertools.permutations(channels, 2):
                two_loader = loading_classes.TwoObjectLoader(
                    loader, compartment, first, second
                )
                frames.append(
                    # zedprofiler 0.1.4's SupportsTwoObjectLoader protocol
                    # declares Sequence[int] object IDs while its own
                    # TwoObjectLoader exposes an ndarray; the call is
                    # correct at runtime
                    colocalization.compute_colocalization(
                        two_loader,  # ty: ignore[invalid-argument-type]
                        channel1=first,
                        channel2=second,
                    )
                )
        merged = _merge_frames(frames)
        object_ids[compartment] = merged[_ID_COLUMN].to_numpy(dtype=np.uint32)
        features[compartment] = _feature_columns(merged)
    return MeasurementResult(
        image_id=image_id,
        features=features,
        object_ids=object_ids,
        relationships=[],
    )


def _feature_columns(merged: pd.DataFrame) -> dict[str, float | int | np.ndarray]:
    """The merged table's feature columns as one ID-aligned column dict,
    with ZedProfiler's per-image bookkeeping columns left out (the image
    ID lives on the :class:`MeasurementResult` itself)."""
    return {
        column: merged[column].to_numpy(dtype=np.float64)
        for column in merged.columns
        if column not in _BOOKKEEPING_COLUMNS
    }


def _merge_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Outer-join every featurizer's table on the object ID column.

    ZedProfiler's per-image bookkeeping columns are dropped first, by
    exact name: they repeat identically in every table (the image ID
    already lives on the :class:`MeasurementResult` itself), and pandas
    refuses to merge duplicate column names. Every featurizer iterates
    the same compartment object list, so the join is one-to-one in
    practice; an outer join keeps an object that one featurizer
    dropped, with NaN where its value is missing, and ``sort=True``
    keeps rows in ascending object ID order.
    """
    kept = [
        frame.drop(
            columns=[
                column
                for column in frame.columns
                if column in _BOOKKEEPING_COLUMNS and column != _ID_COLUMN
            ]
        )
        for frame in frames
    ]
    merged = kept[0]
    for frame in kept[1:]:
        merged = merged.merge(frame, on=_ID_COLUMN, how="outer", sort=True)
    return merged


def _validate_inputs(
    images: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
    spacing: tuple[float, float, float],
) -> None:
    if not images:
        raise ValueError("images must name at least one channel")
    if not objects:
        raise ValueError("objects must name at least one compartment")
    shared = set(images) & set(objects)
    if shared:
        raise ValueError(
            "channel and compartment names must be distinct; "
            f"{sorted(shared)} are used as both"
        )
    if _RESERVED_COMPARTMENT in objects:
        raise ValueError(
            '"Image" is MeasurementResult\'s reserved whole-image scope; '
            'use a compartment name such as "Cells"'
        )
    shape: tuple[int, ...] | None = None
    for kind, arrays in (("channel", images), ("compartment", objects)):
        for name, array in arrays.items():
            if array.ndim != _EXPECTED_NDIM or 0 in array.shape:
                raise ValueError(
                    f"{kind} {name!r} must be a nonempty 3D (z, y, x) array"
                )
            if shape is None:
                shape = array.shape
            elif array.shape != shape:
                raise ValueError(
                    f"{kind} {name!r} shape {array.shape} does not match {shape}"
                )
    _validate_spacing(spacing)


def _validate_spacing(spacing: tuple[float, float, float]) -> None:
    if len(spacing) != _EXPECTED_SPACING_LENGTH or not all(
        np.isfinite(value) and value > 0 for value in spacing
    ):
        raise ValueError(
            f"spacing must be three positive (z, y, x) voxel sizes, got {spacing!r}"
        )
    if spacing[0] < spacing[1] or spacing[1] != spacing[2]:
        raise ValueError(
            "ZedProfiler's anisotropy handling models a single z "
            "over xy ratio and requires "
            f"spacing[0] >= spacing[1] == spacing[2] (z >= y == x), "
            f"got {spacing!r}"
        )


def _validate_feature_types(requested: tuple[str, ...]) -> None:
    if not requested:
        raise ValueError("feature_types must name at least one feature type")
    unknown = [name for name in requested if name not in VOLUMETRIC_FEATURE_TYPES]
    if unknown:
        raise ValueError(
            f"unknown feature types {unknown}; "
            f"choose from {list(VOLUMETRIC_FEATURE_TYPES)}"
        )
    duplicates = sorted({name for name in requested if requested.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate feature types {duplicates}")
