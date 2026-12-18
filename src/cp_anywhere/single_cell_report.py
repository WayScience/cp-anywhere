"""Build a static, GitHub Pages-ready report for any single-cell dataset.

The input is what cp-anywhere already produces: one
:class:`~cp_anywhere.api.MeasurementResult` per image, plus the image and
label arrays (or file paths) the measurements came from. The output is one
directory that opens straight from disk and publishes unchanged on a static
host:

* ``index.html``: the whole viewer, with its data embedded, so it needs no
  server, packages, CDN or network access.
* ``assets/crops``: fixed-size, object-centered grayscale JPEG crops, one per
  object and channel. Every channel of a report uses one display scale, which
  is recorded in the manifest, so crops can be compared between objects.
* ``assets/outlines``: a transparent PNG outline of each object's exact mask.
* ``data/cells.parquet``: the displayed objects with their metadata, plot
  coordinates and every measured feature.
* ``data/image_assets.parquet``: the path, size and SHA-256 of every asset.
* ``manifest.json``: what was used to build the page, with file hashes.

The page is generated from the inputs. Its channel toggles, "color by"
choices, measurement summary and provenance panel come from the channels,
metadata and features actually present, and from the options used.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .io import load_array
from .projection import METHODS, FeatureProjection, project_features, rank_features

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .api import MeasurementResult

REPORT_SCHEMA_VERSION = 1
DEFAULT_REPOSITORY_URL = "https://github.com/WayScience/cp-anywhere"
_WEB_DIR = Path(__file__).parent / "_report_web"
_CHANNEL_COLORS = (
    "#4f9dff",
    "#46d17b",
    "#ff6b6b",
    "#ff7ae0",
    "#46d9e8",
    "#f5c542",
)
_MIN_OBJECTS = 3
_PERCENT = 100
_MAX_CATEGORIES = 40
_MIN_CROP_SIZE = 16
_MAX_CROP_SIZE = 512
_IMAGE_DIMENSIONS = 2
_SAMPLE_PIXELS = 100_000
_OUTLINE_RGBA = (255, 196, 0, 255)
_TOKEN = re.compile(r"__REPORT_(?:TITLE|CSS|JS|DATA)__")


@dataclass(frozen=True)
class ReportField:
    """One image's measurements and the pixels they came from.

    ``images`` maps channel names to 2D arrays or file paths, and ``objects``
    maps object-set names (``"Nuclei"``) to 2D label arrays or file paths.
    Paths are read only for images that contribute displayed objects, so a
    large dataset need not sit in memory. ``metadata`` is shown beside each
    object and can be used to color the plot (plate, well, treatment...).
    """

    result: MeasurementResult
    images: Mapping[str, object]
    objects: Mapping[str, object]
    metadata: Mapping[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class ReportOptions:
    """Settings for :func:`build_single_cell_report`.

    ``scope`` is the object set shown (one point per object). ``projection``
    is ``"umap"`` (the default) or ``"pca"``, both computed by the shared Rust
    kernel (see :mod:`cp_anywhere.projection`); ``n_neighbors``, ``min_dist``
    and ``n_epochs`` tune UMAP. ``coordinates`` replaces both with
    coordinates you computed, keyed by ``(image_id, object_id)``. When there
    are more than ``max_objects`` objects, a random sample is shown, chosen
    with ``seed``. ``display_percentiles`` set the shared per-channel
    intensity range used for every crop unless ``display_ranges`` gives it.
    ``settings`` records what was used to produce the measurements (for
    example the segmentation method); it is shown as written.
    """

    title: str = "Single-cell report"
    scope: str = "Nuclei"
    channels: tuple[str, ...] | None = None
    crop_size: int = 96
    max_objects: int = 2000
    seed: int = 0
    projection: str = "umap"
    n_neighbors: int = 15
    min_dist: float = 0.1
    n_epochs: int | None = None
    coordinates: Mapping[tuple[str, int], tuple[float, float]] | None = None
    coordinates_label: str = "Supplied coordinates"
    color_features: tuple[str, ...] | None = None
    max_color_features: int = 40
    display_percentiles: tuple[float, float] = (1.0, 99.5)
    display_ranges: Mapping[str, tuple[float, float]] | None = None
    outlines: bool = True
    jpeg_quality: int = 90
    settings: Mapping[str, object] | None = None
    repository_url: str = DEFAULT_REPOSITORY_URL
    sources: tuple[tuple[str, str], ...] = ()
    max_site_bytes: int = 950_000_000
    overwrite: bool = False


@dataclass(frozen=True)
class ReportBuild:
    """Where a report was written and what it contains."""

    path: Path
    objects: int
    images: int
    files: int
    bytes: int
    manifest: dict[str, Any]


def build_single_cell_report(
    fields: Sequence[ReportField],
    output: str | Path,
    options: ReportOptions | None = None,
) -> ReportBuild:
    """Write a static report for ``fields`` to the new directory ``output``.

    The directory is staged beside ``output`` and moved into place only after
    every file is written, read back and hashed, so an interrupted or failed
    build leaves no partial report. An existing ``output`` is an error unless
    ``options.overwrite`` is set. Raises ``ValueError`` for inputs that cannot
    make a trustworthy report (mismatched channels or shapes, duplicate image
    IDs, missing scope, too few objects) instead of dropping data silently.
    """
    opts = options or ReportOptions()
    output = Path(output)
    staging = output.with_name(f".{output.name}.partial")
    _check_options(opts)
    if staging.exists() or staging.is_symlink():
        raise ValueError(f"remove the leftover staging directory first: {staging}")
    if (output.exists() or output.is_symlink()) and not opts.overwrite:
        raise ValueError(f"refusing to replace {output}; pass overwrite=True")

    plan = _plan(list(fields), opts)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    try:
        build = _write_report(plan, opts, staging)
        if build.bytes > opts.max_site_bytes:
            raise ValueError(
                f"report is {build.bytes} bytes, over max_site_bytes="
                f"{opts.max_site_bytes}; lower max_objects or crop_size"
            )
        if output.exists() or output.is_symlink():
            if not opts.overwrite:
                raise ValueError(f"output appeared during the build: {output}")
            shutil.rmtree(output)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return ReportBuild(
        path=output,
        objects=build.objects,
        images=build.images,
        files=build.files,
        bytes=build.bytes,
        manifest=build.manifest,
    )


# --------------------------------------------------------------------------
# Validation and planning
# --------------------------------------------------------------------------


def _check_options(opts: ReportOptions) -> None:
    _check_numbers(opts)
    if not opts.title.strip():
        raise ValueError("title must not be empty")
    if opts.scope == "Image":
        raise ValueError("scope must be an object set, not the Image scope")
    if opts.coordinates is None and opts.projection not in METHODS:
        raise ValueError(f"projection must be one of {METHODS}")
    for label, url in opts.sources:
        if not label or not _is_http_url(url):
            raise ValueError(f"source {label!r} needs an http(s) URL, got {url!r}")
    if not _is_http_url(opts.repository_url):
        raise ValueError("repository_url must be an http(s) URL")


def _is_http_url(url: str) -> bool:
    return bool(re.fullmatch(r"https?://[^\s\"'<>]+", url))


def _check_numbers(opts: ReportOptions) -> None:
    if not _MIN_CROP_SIZE <= opts.crop_size <= _MAX_CROP_SIZE or opts.crop_size % 2:
        raise ValueError(
            f"crop_size must be an even number from {_MIN_CROP_SIZE} to "
            f"{_MAX_CROP_SIZE}, got {opts.crop_size}"
        )
    if opts.max_objects < _MIN_OBJECTS:
        raise ValueError(f"max_objects must be at least {_MIN_OBJECTS}")
    if opts.max_color_features < 0:
        raise ValueError("max_color_features must not be negative")
    low, high = opts.display_percentiles
    if not 0 <= low < high <= _PERCENT:
        raise ValueError("display_percentiles must satisfy 0 <= low < high <= 100")
    if not 1 <= opts.jpeg_quality <= _PERCENT:
        raise ValueError("jpeg_quality must be from 1 to 100")


@dataclass
class _Plan:
    empty_ids: int
    fields: list[ReportField]
    channels: list[str]
    features: list[str]
    picked: list[tuple[int, int]]  # (field index, row within the field's scope)
    population: int
    object_ids: list[int]
    matrix: NDArray[np.float64]
    metadata_columns: list[str]
    metadata: list[dict[str, str]]


def _plan(fields: list[ReportField], opts: ReportOptions) -> _Plan:
    if not fields:
        raise ValueError("fields must contain at least one image")
    seen: set[str] = set()
    for item in fields:
        image_id = item.result.image_id
        if image_id in seen:
            raise ValueError(f"image_id {image_id!r} appears more than once")
        seen.add(image_id)
        if opts.scope not in item.result.features or (
            opts.scope not in item.result.object_ids
        ):
            raise ValueError(
                f"scope {opts.scope!r} is not measured for image {image_id!r}; "
                f"measured: {sorted(item.result.object_ids)}"
            )
        if opts.scope not in item.objects:
            raise ValueError(
                f"image {image_id!r} has no label image for scope {opts.scope!r}"
            )

    channels = list(opts.channels or fields[0].images)
    if opts.channels is None:
        for item in fields[1:]:
            if set(item.images) != set(channels):
                raise ValueError(
                    f"image {item.result.image_id!r} has channels "
                    f"{sorted(item.images)} but the first image has "
                    f"{sorted(channels)}; set ReportOptions.channels to choose"
                )
    if not channels:
        raise ValueError("no image channels to show")
    if len(set(channels)) != len(channels):
        raise ValueError("channels must not repeat")
    for item in fields:
        missing = [name for name in channels if name not in item.images]
        if missing:
            raise ValueError(
                f"image {item.result.image_id!r} is missing channels {missing}"
            )

    names = [
        [n for n, v in item.result.features[opts.scope].items() if np.ndim(v) == 1]
        for item in fields
    ]
    common = [n for n in names[0] if all(n in other for other in names[1:])]
    if not common:
        raise ValueError(f"no feature is measured in every image for {opts.scope!r}")

    rows, empty_ids = _collect_rows(fields, opts.scope, common)
    population = len(rows)
    if population < _MIN_OBJECTS:
        raise ValueError(f"need at least {_MIN_OBJECTS} objects, found {population}")
    if population > opts.max_objects:
        rng = np.random.default_rng(opts.seed)
        keep = np.sort(rng.choice(population, opts.max_objects, replace=False))
        rows = [rows[int(k)] for k in keep]

    columns = [
        np.concatenate(
            [
                np.asarray(item.result.features[opts.scope][name], dtype=np.float64)
                for item in fields
            ]
        )
        for name in common
    ]
    offsets = np.cumsum([0] + [len(f.result.object_ids[opts.scope]) for f in fields])
    flat = np.array([offsets[i] + r for i, r in rows], dtype=np.int64)
    matrix = np.column_stack([column[flat] for column in columns])
    matrix = np.where(np.isfinite(matrix), matrix, np.nan)
    object_ids = [int(fields[i].result.object_ids[opts.scope][r]) for i, r in rows]
    metadata_columns, metadata = _metadata(fields, rows)
    return _Plan(
        empty_ids=empty_ids,
        fields=fields,
        channels=channels,
        features=[common[j] for j in range(len(common))],
        picked=rows,
        population=population,
        object_ids=object_ids,
        matrix=matrix,
        metadata_columns=metadata_columns,
        metadata=metadata,
    )


def _collect_rows(
    fields: list[ReportField], scope: str, common: list[str]
) -> tuple[list[tuple[int, int]], int]:
    """List (field, row) for every real object, and count the ids that are not."""
    rows: list[tuple[int, int]] = []
    empty_ids = 0
    for index, item in enumerate(fields):
        columns = item.result.features[scope]
        ids = item.result.object_ids[scope]
        count = len(ids)
        for name in common:
            if np.asarray(columns[name]).size != count:
                raise ValueError(
                    f"{name!r} has {np.asarray(columns[name]).size} values for {count} "
                    f"objects in image {item.result.image_id!r}"
                )
        # measure() reports every id up to the largest label, so a label image
        # with gaps has rows for ids that are not objects. Leave those out.
        present = _present_ids(item, scope)
        kept = [row for row in range(count) if int(ids[row]) in present]
        if count and not kept:
            raise ValueError(
                f"none of the {count} measured objects of image "
                f"{item.result.image_id!r} has pixels in its label image; "
                "check that the labels match the measurements"
            )
        empty_ids += count - len(kept)
        rows.extend((index, row) for row in kept)
    return rows, empty_ids


def _present_ids(item: ReportField, scope: str) -> set[int]:
    labels = _plane(
        item.objects[scope], f"labels {scope!r} of {item.result.image_id!r}"
    )
    if labels.dtype.kind not in "iu":
        raise ValueError(
            f"labels {scope!r} of {item.result.image_id!r} must be integers"
        )
    return {int(value) for value in np.unique(labels) if value > 0}


def _metadata(
    fields: list[ReportField], rows: list[tuple[int, int]]
) -> tuple[list[str], list[dict[str, str]]]:
    per_field: list[dict[str, str]] = []
    for item in fields:
        converted: dict[str, str] = {}
        for key, value in item.metadata.items():
            if not isinstance(key, str) or not key:
                raise ValueError("metadata names must be non-empty strings")
            if not isinstance(value, (str, int, float, bool)):
                raise TypeError(
                    f"metadata {key!r} must be a string, number or bool, "
                    f"got {type(value).__name__}"
                )
            converted[key] = str(value)
        per_field.append(converted)
    columns = sorted({key for entry in per_field for key in entry})
    reserved = {"image_id", "object_id"} & set(columns)
    if reserved:
        raise ValueError(f"metadata names {sorted(reserved)} are reserved")
    metadata = [{k: per_field[i].get(k, "") for k in columns} for i, _ in rows]
    return columns, metadata


# --------------------------------------------------------------------------
# Projection and feature ranking
# --------------------------------------------------------------------------


def _project(
    plan: _Plan, opts: ReportOptions, ids: list[str]
) -> tuple[NDArray[np.float64], dict[str, Any], list[int]]:
    """Return coordinates, a description of them, and the features ranked by
    how well each tracks the plot axes."""
    if opts.coordinates is not None:
        keys = list(zip(ids, plan.object_ids, strict=True))
        lookup = opts.coordinates
        missing = [key for key in keys if key not in lookup]
        if missing:
            raise ValueError(
                f"coordinates are missing for {len(missing)} displayed objects, "
                f"for example {missing[0]}"
            )
        coords = np.array([lookup[key] for key in keys], dtype=np.float64)
        if coords.shape != (len(keys), 2) or not np.isfinite(coords).all():
            raise ValueError("coordinates must be finite (x, y) pairs")
        info = {
            "method": "supplied",
            "label": opts.coordinates_label,
            "axes": ["Coordinate 1", "Coordinate 2"],
            "explained_variance": None,
            "parameters": {},
        }
        return coords, info, list(rank_features(plan.matrix, coords))
    fit = project_features(
        plan.matrix,
        method=opts.projection,
        n_neighbors=opts.n_neighbors,
        min_dist=opts.min_dist,
        n_epochs=opts.n_epochs,
        seed=opts.seed,
    )
    return fit.coordinates, _describe(fit, opts), list(fit.ranked)


def _describe(fit: FeatureProjection, opts: ReportOptions) -> dict[str, Any]:
    common = {
        "implementation": "cp-anywhere shared Rust kernel",
        "features_used": len(fit.kept),
        "missing_values": "column median",
    }
    if fit.explained_variance is not None:
        first, second = fit.explained_variance
        return {
            "method": "pca",
            "label": "PCA of standardized features",
            "axes": [
                f"PC 1 ({first:.0%} of variance)",
                f"PC 2 ({second:.0%} of variance)",
            ],
            "explained_variance": [round(first, 6), round(second, 6)],
            "parameters": common,
        }
    assert fit.curve is not None
    return {
        "method": "umap",
        "label": "UMAP of standardized features",
        "axes": ["UMAP 1", "UMAP 2"],
        "explained_variance": None,
        "parameters": {
            **common,
            "n_neighbors": fit.neighbors,
            "min_dist": opts.min_dist,
            "n_epochs": fit.epochs,
            "random_state": opts.seed,
            "curve_a": round(fit.curve[0], 6),
            "curve_b": round(fit.curve[1], 6),
            "neighbors": "exact",
            "initialization": "PCA",
        },
    }


def _color_features(ranked: list[int], plan: _Plan, opts: ReportOptions) -> list[int]:
    """Pick the features offered for coloring, as indexes into ``plan.features``."""
    if opts.color_features is not None:
        index = {name: i for i, name in enumerate(plan.features)}
        unknown = [name for name in opts.color_features if name not in index]
        if unknown:
            raise ValueError(f"unknown color_features: {unknown[:5]}")
        return [index[name] for name in opts.color_features]
    return ranked[: opts.max_color_features]


# --------------------------------------------------------------------------
# Pixels
# --------------------------------------------------------------------------


def _plane(source: object, label: str) -> NDArray[Any]:
    array = np.asarray(load_array(source))
    if array.ndim != _IMAGE_DIMENSIONS:
        raise ValueError(
            f"{label} must be a 2D plane, got shape {array.shape}; reduce 3D "
            "volumes to a plane first"
        )
    return array


def _load_field(
    item: ReportField, plan: _Plan, scope: str
) -> tuple[dict[str, NDArray[Any]], NDArray[Any]]:
    image_id = item.result.image_id
    planes = {
        name: _plane(item.images[name], f"channel {name!r} of {image_id!r}")
        for name in plan.channels
    }
    labels = _plane(item.objects[scope], f"labels {scope!r} of {image_id!r}")
    if labels.dtype.kind not in "iu":
        raise ValueError(f"labels {scope!r} of {image_id!r} must be integers")
    for name, plane in planes.items():
        if plane.shape != labels.shape:
            raise ValueError(
                f"channel {name!r} of {image_id!r} has shape {plane.shape}, "
                f"labels have {labels.shape}"
            )
        if plane.dtype.kind not in "uif":
            raise ValueError(f"channel {name!r} of {image_id!r} is not numeric")
    return planes, labels


def _display_ranges(plan: _Plan, opts: ReportOptions) -> dict[str, tuple[float, float]]:
    if opts.display_ranges is not None:
        missing = [n for n in plan.channels if n not in opts.display_ranges]
        if missing:
            raise ValueError(f"display_ranges is missing channels {missing}")
        return {
            n: (float(opts.display_ranges[n][0]), float(opts.display_ranges[n][1]))
            for n in plan.channels
        }
    used = sorted({i for i, _ in plan.picked})
    samples: dict[str, list[NDArray[np.float64]]] = {n: [] for n in plan.channels}
    for index in used:
        planes, _ = _load_field(plan.fields[index], plan, opts.scope)
        for name, plane in planes.items():
            flat = plane.ravel()
            step = max(1, flat.size // _SAMPLE_PIXELS)
            values = flat[::step].astype(np.float64)
            samples[name].append(values[np.isfinite(values)])
    ranges: dict[str, tuple[float, float]] = {}
    low_q, high_q = opts.display_percentiles
    for name, parts in samples.items():
        values = np.concatenate(parts) if parts else np.zeros(1)
        if values.size == 0:
            values = np.zeros(1)
        low, high = (float(v) for v in np.percentile(values, [low_q, high_q]))
        ranges[name] = (low, high if high > low else low + 1.0)
    return ranges


def _bounding_boxes(
    labels: NDArray[Any], wanted: Sequence[int]
) -> dict[int, tuple[int, int, int, int]]:
    flat = labels.ravel()
    index = np.flatnonzero(flat)
    values = flat[index]
    order = np.argsort(values, kind="stable")
    index, values = index[order], values[order]
    width = labels.shape[1]
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for object_id in wanted:
        start = np.searchsorted(values, object_id, side="left")
        stop = np.searchsorted(values, object_id, side="right")
        if start == stop:
            raise ValueError(
                f"object {object_id} is measured but has no pixels in its label image"
            )
        rows, cols = np.divmod(index[start:stop], width)
        boxes[object_id] = (
            int(rows.min()),
            int(rows.max()),
            int(cols.min()),
            int(cols.max()),
        )
    return boxes


def _window(array: NDArray[Any], top: int, left: int, size: int) -> NDArray[Any]:
    out = np.zeros((size, size), dtype=array.dtype)
    r0, r1 = max(top, 0), min(top + size, array.shape[0])
    c0, c1 = max(left, 0), min(left + size, array.shape[1])
    if r0 < r1 and c0 < c1:
        out[r0 - top : r1 - top, c0 - left : c1 - left] = array[r0:r1, c0:c1]
    return out


def _jpeg(pixels: NDArray[np.uint8], quality: int) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(pixels, "L").save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def _outline_png(mask: NDArray[np.bool_]) -> bytes:
    from PIL import Image

    padded = np.pad(mask, 1)
    inside = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    edge = mask & ~inside
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[edge] = _OUTLINE_RGBA
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "x"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _version(package: str) -> str | None:
    try:
        return _package_version(package)
    except PackageNotFoundError:
        return None


def _number(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return float(f"{value:.6g}")


@dataclass
class _Built:
    objects: int
    images: int
    files: int
    bytes: int
    manifest: dict[str, Any]


def _write_assets(
    plan: _Plan,
    opts: ReportOptions,
    root: Path,
    ranges: dict[str, tuple[float, float]],
    stems: list[str],
) -> tuple[list[dict[str, Any]], int]:
    """Write every crop and outline; return the catalog rows and clipped count."""
    assets: list[dict[str, Any]] = []
    clipped = 0
    size, half = opts.crop_size, opts.crop_size // 2
    by_field: dict[int, list[int]] = {}
    for position, (index, _) in enumerate(plan.picked):
        by_field.setdefault(index, []).append(position)
    for index, positions in sorted(by_field.items()):
        item = plan.fields[index]
        planes, labels = _load_field(item, plan, opts.scope)
        boxes = _bounding_boxes(labels, [plan.object_ids[p] for p in positions])
        for position in positions:
            object_id = plan.object_ids[position]
            r0, r1, c0, c1 = boxes[object_id]
            top = (r0 + r1) // 2 - half
            left = (c0 + c1) // 2 - half
            clipped += int(r1 - r0 + 1 > size or c1 - c0 + 1 > size)
            for ch_index, name in enumerate(plan.channels):
                low, high = ranges[name]
                crop = _window(planes[name], top, left, size).astype(np.float64)
                scaled = np.rint(np.clip((crop - low) / (high - low), 0, 1) * 255)
                data = _jpeg(scaled.astype(np.uint8), opts.jpeg_quality)
                path = (
                    f"assets/crops/{_channel_dir(ch_index, name)}/{stems[position]}.jpg"
                )
                _store(root, path, data, assets, plan, position, name)
            if opts.outlines:
                mask = _window(labels, top, left, size) == object_id
                path = f"assets/outlines/{stems[position]}.png"
                _store(
                    root, path, _outline_png(mask), assets, plan, position, "outline"
                )
    return assets, clipped


def _channel_dir(index: int, name: str) -> str:
    return f"{index:02d}_{_slug(name)}"


def _store(
    root: Path,
    path: str,
    data: bytes,
    assets: list[dict[str, Any]],
    plan: _Plan,
    position: int,
    channel: str,
) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    index, _ = plan.picked[position]
    assets.append(
        {
            "image_id": plan.fields[index].result.image_id,
            "object_id": plan.object_ids[position],
            "channel": channel,
            "path": path,
            "bytes": len(data),
            "sha256": _sha(data),
        }
    )


def _write_report(plan: _Plan, opts: ReportOptions, root: Path) -> _Built:
    image_ids = [plan.fields[i].result.image_id for i, _ in plan.picked]
    coords, projection, ranked = _project(plan, opts, image_ids)
    shown = _color_features(ranked, plan, opts)
    ranges = _display_ranges(plan, opts)
    stems = [
        f"{_slug(image_id)}-{_sha(image_id.encode())[:8]}"
        f"_{_slug(opts.scope)}_{object_id:06d}"
        for image_id, object_id in zip(image_ids, plan.object_ids, strict=True)
    ]
    if len(set(stems)) != len(stems):
        raise ValueError("two displayed objects map to the same asset name")
    assets, clipped = _write_assets(plan, opts, root, ranges, stems)
    cell_ids = [
        f"{image}:{opts.scope}:{obj}"
        for image, obj in zip(image_ids, plan.object_ids, strict=True)
    ]
    files = _write_tables(plan, opts, root, cell_ids, image_ids, coords, assets)
    payload = _payload(
        plan, opts, projection, coords, shown, ranges, stems, cell_ids, clipped
    )
    page = _render_page(opts, payload)
    (root / "index.html").write_text(page, encoding="utf-8")
    (root / ".nojekyll").touch()
    files.update({"index.html": _sha(page.encode("utf-8"))})
    manifest = _manifest(plan, opts, payload, assets, files)
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return _Built(
        objects=len(cell_ids),
        images=len({i for i, _ in plan.picked}),
        files=sum(1 for p in root.rglob("*") if p.is_file()),
        bytes=total,
        manifest=manifest,
    )


def _write_tables(
    plan: _Plan,
    opts: ReportOptions,
    root: Path,
    cell_ids: list[str],
    image_ids: list[str],
    coords: NDArray[np.float64],
    assets: list[dict[str, Any]],
) -> dict[str, str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    reserved = {"cell_id", "image_id", "scope", "object_id", "projection_1"}
    clash = reserved & set(plan.features)
    if clash:
        raise ValueError(f"feature names {sorted(clash)} clash with report columns")
    table: dict[str, Any] = {
        "cell_id": cell_ids,
        "image_id": image_ids,
        "scope": [opts.scope] * len(cell_ids),
        "object_id": pa.array(plan.object_ids, pa.int64()),
    }
    for name in plan.metadata_columns:
        table[f"Metadata_{name}"] = [row[name] for row in plan.metadata]
    table["projection_1"] = pa.array(coords[:, 0], pa.float64())
    table["projection_2"] = pa.array(coords[:, 1], pa.float64())
    for j, name in enumerate(plan.features):
        table[name] = pa.array(plan.matrix[:, j], pa.float64(), from_pandas=True)
    (root / "data").mkdir()
    pq.write_table(pa.table(table), root / "data" / "cells.parquet")
    catalog = {
        "cell_id": [f"{a['image_id']}:{opts.scope}:{a['object_id']}" for a in assets],
        "channel": [a["channel"] for a in assets],
        "path": [a["path"] for a in assets],
        "bytes": pa.array([a["bytes"] for a in assets], pa.int64()),
        "sha256": [a["sha256"] for a in assets],
    }
    pq.write_table(pa.table(catalog), root / "data" / "image_assets.parquet")
    # Read both back: a written file is not a verified file.
    cells = pq.read_table(root / "data" / "cells.parquet")
    listed = pq.read_table(root / "data" / "image_assets.parquet")
    if cells.num_rows != len(cell_ids) or listed.num_rows != len(assets):
        raise ValueError("read-back of the data tables found the wrong row count")
    return {
        "data/cells.parquet": _sha((root / "data" / "cells.parquet").read_bytes()),
        "data/image_assets.parquet": _sha(
            (root / "data" / "image_assets.parquet").read_bytes()
        ),
    }


def _families(plan: _Plan) -> list[dict[str, Any]]:
    """Count measured features by scope and family (the name before ``_``)."""
    first = plan.fields[0].result
    rows: list[dict[str, Any]] = []
    for scope, columns in first.features.items():
        counts: dict[str, int] = {}
        for name in columns:
            family = name.split("_", 1)[0] if "_" in name else name
            counts[family] = counts.get(family, 0) + 1
        rows.extend(
            {"scope": scope, "family": family, "features": count}
            for family, count in sorted(counts.items())
        )
    return rows


def _payload(
    plan: _Plan,
    opts: ReportOptions,
    projection: dict[str, Any],
    coords: NDArray[np.float64],
    shown: list[int],
    ranges: dict[str, tuple[float, float]],
    stems: list[str],
    cell_ids: list[str],
    clipped: int,
) -> dict[str, Any]:
    n = len(cell_ids)
    image_ids = [plan.fields[i].result.image_id for i, _ in plan.picked]
    unique_images = sorted(set(image_ids))
    meta_columns = (
        [_encode_column("image_id", image_ids)]
        if (1 < len(unique_images) <= _MAX_CATEGORIES)
        else []
    )
    meta_columns.extend(
        _encode_column(name, [row[name] for row in plan.metadata])
        for name in plan.metadata_columns
    )
    colorable = [
        {
            "name": plan.features[j],
            "values": [_number(float(v)) for v in plan.matrix[:, j]],
        }
        for j in shown
    ]
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "title": opts.title,
        "repository_url": opts.repository_url,
        "sources": [{"label": a, "url": b} for a, b in _sources(opts, projection)],
        "scope": opts.scope,
        "crop_size": opts.crop_size,
        "outlines": opts.outlines,
        "channels": [
            {
                "name": name,
                "dir": _channel_dir(i, name),
                "color": _CHANNEL_COLORS[i % len(_CHANNEL_COLORS)]
                if len(plan.channels) > 1
                else "#ffffff",
                "low": ranges[name][0],
                "high": ranges[name][1],
            }
            for i, name in enumerate(plan.channels)
        ],
        "projection": projection,
        "points": {
            "cell_id": cell_ids,
            "stem": stems,
            "image_id": image_ids,
            "object_id": plan.object_ids,
            "x": [round(float(v), 6) for v in coords[:, 0]],
            "y": [round(float(v), 6) for v in coords[:, 1]],
        },
        "meta_columns": meta_columns,
        "features": colorable,
        "measurements": _families(plan),
        "summary": {
            "displayed": n,
            "population": plan.population,
            "images": len(unique_images),
            "images_total": len(plan.fields),
            "features_total": len(plan.features),
            "clipped_objects": clipped,
            "empty_ids": plan.empty_ids,
        },
        "sampling": {
            "seed": opts.seed,
            "max_objects": opts.max_objects,
            "sampled": plan.population > opts.max_objects,
        },
        "settings": [
            [str(k), str(v)] for k, v in sorted((opts.settings or {}).items())
        ],
        "provenance": _provenance(opts),
    }


def _encode_column(name: str, values: list[str]) -> dict[str, Any]:
    """Dictionary-encode one metadata column; flag it if it suits coloring."""
    unique = sorted(set(values))
    code = {value: index for index, value in enumerate(unique)}
    return {
        "name": name,
        "values": unique,
        "codes": [code[v] for v in values],
        "colorable": 1 < len(unique) <= _MAX_CATEGORIES,
    }


def _sources(opts: ReportOptions, projection: dict[str, Any]) -> list[tuple[str, str]]:
    base = [
        ("cp-anywhere", opts.repository_url),
        ("CellProfiler 4", "https://doi.org/10.1186/s12859-021-04344-9"),
    ]
    if projection["method"] == "umap":
        base.append(("UMAP", "https://arxiv.org/abs/1802.03426"))
    return base + list(opts.sources)


def _provenance(opts: ReportOptions) -> list[list[str]]:
    rows = [
        ["cp-anywhere", _version("cp-anywhere") or "development build"],
        ["Python", ".".join(map(str, sys.version_info[:3]))],
        [
            "Crop size",
            f"{opts.crop_size} x {opts.crop_size} pixels, centered on the object",
        ],
        [
            "Crop display",
            f"shared per-channel range, {opts.display_percentiles[0]:g}"
            f"-{opts.display_percentiles[1]:g} percentile of the pixels"
            if opts.display_ranges is None
            else "supplied per-channel ranges",
        ],
        ["Crop JPEG quality", str(opts.jpeg_quality)],
        [
            "Outlines",
            "exact mask of the focused object" if opts.outlines else "not included",
        ],
    ]
    return rows


def _render_page(opts: ReportOptions, payload: dict[str, Any]) -> str:
    template = (_WEB_DIR / "template.html").read_text(encoding="utf-8")
    embedded = json.dumps(
        payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    embedded = embedded.replace("<", "\\u003c").replace(">", "\\u003e")
    embedded = embedded.replace("&", "\\u0026")
    replacements = {
        "__REPORT_TITLE__": html.escape(opts.title),
        "__REPORT_CSS__": (_WEB_DIR / "style.css").read_text(encoding="utf-8"),
        "__REPORT_JS__": (_WEB_DIR / "app.js").read_text(encoding="utf-8"),
        "__REPORT_DATA__": embedded,
    }
    if any(template.count(token) != 1 for token in replacements):
        raise ValueError("report template must contain each placeholder exactly once")
    return _TOKEN.sub(lambda match: replacements[match.group()], template)


def _manifest(
    plan: _Plan,
    opts: ReportOptions,
    payload: dict[str, Any],
    assets: list[dict[str, Any]],
    files: dict[str, str],
) -> dict[str, Any]:
    listing = "\n".join(
        f"{a['path']}\t{a['sha256']}" for a in sorted(assets, key=lambda a: a["path"])
    )
    options = {
        "scope": opts.scope,
        "channels": plan.channels,
        "crop_size": opts.crop_size,
        "max_objects": opts.max_objects,
        "seed": opts.seed,
        "projection": payload["projection"]["method"],
        "n_neighbors": opts.n_neighbors,
        "min_dist": opts.min_dist,
        "n_epochs": opts.n_epochs,
        "display_percentiles": list(opts.display_percentiles),
        "outlines": opts.outlines,
        "jpeg_quality": opts.jpeg_quality,
        "color_features": [f["name"] for f in payload["features"]],
    }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "title": opts.title,
        "summary": payload["summary"],
        "options": options,
        "projection": payload["projection"],
        "channels": payload["channels"],
        "settings": payload["settings"],
        "provenance": payload["provenance"],
        "files": dict(sorted(files.items())),
        "assets": {
            "count": len(assets),
            "listing_sha256": _sha(listing.encode("utf-8")),
        },
    }
