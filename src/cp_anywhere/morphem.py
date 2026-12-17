"""Optional MorphEm ViT-Small per-object embeddings.

MorphEm (`CaicedoLab/MorphEm`, a ViT-Small "Bag of Channels" DINO model)
embeds one image channel at a time into a 384-dim CLS-token vector. For
every object in a compartment :func:`measure_morphem` extracts one square
crop per channel around the object's centroid, applies the model card's
transform stack (8-bit rescale, seeded uniform noise on saturated pixels,
per-crop instance normalization, bilinear upscale to 224x224), and embeds
each crop. The features are packed into a
:class:`cp_anywhere.MeasurementResult` as one column per embedding
dimension and channel, named ``MorphEm_FeatureNNN_<Channel>`` and aligned
to ``object_ids`` like every other object feature family -- :meth:`to_sqlite`,
:meth:`to_duckdb`, :meth:`to_parquet`, and :meth:`rows` all work unchanged
(:meth:`to_parquet` with ``mode="array"`` reads the whole embedding back
as one dense array).

The numeric kernel is one Rust implementation behind the opt-in
``morphem-model`` Cargo feature (tract ONNX, no torch). The native
extension is rebuilt into the current environment with
``maturin develop --features morphem-model``; when it is missing,
:func:`measure_morphem` raises an ``ImportError`` naming that command
rather than falling back. The same kernel backs the WASM runtime, so
native, browser, and the pinned ONNX oracle stay close to each other
(the fixture's cross-engine gate is 5e-5 absolute plus 1e-5 relative;
see ``crates/cp_anywhere/tests/morphem_fixtures/``).

Nothing downloads unless you ask: the graph is never shipped with the
package. Pass ``model`` as bytes or a graph file path, or leave ``None``
to use the cached default graph, which by convention lives at
``~/.cache/cp_anywhere/morphem/morphem-vit-s.onnx`` on macOS and Linux
and ``%LOCALAPPDATA%/cp_anywhere/morphem/morphem-vit-s.onnx`` on Windows
(when the file is absent, :func:`measure_morphem` raises a ``ValueError``
naming the missing path). :func:`fetch_morphem_model` downloads the
pinned revision's graph once into a directory you choose (defaulting to
that cache), verifies its SHA-256 before saving, and never overwrites an
existing file.

Crop values keep the camera's 16-bit scale: pixels at ``65535`` are
camera-saturated and rescale to exactly ``255.0``, everything else maps
linearly below it, and per-crop instance normalization absorbs any
remaining linear scale. The saturation noise is seeded with the
caller's integer ``seed`` (default 7) through a portable MT19937 stream,
one fresh generator per crop, so results are reproducible without
torch's own RNG.

Usage::

    from cp_anywhere import measure_morphem, fetch_morphem_model

    graph = fetch_morphem_model(URL, SHA256)  # explicit download, verified
    result = measure_morphem(
        {"DNA": dna_image, "Actin": actin_image},
        {"Nuclei": nuclei_labels},
        model=graph,
        image_id="PLATE01_A01_f1",
    )
    features = result.features["Nuclei"]["MorphEm_Feature000_DNA"]
    result.to_parquet("field.parquet", mode="array")
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import _native
from .api import MeasurementResult

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

__all__ = ["MORPHEM_GRAPH_SHA256", "fetch_morphem_model", "measure_morphem"]

#: SHA-256 of the pinned MorphEm ViT-Small ONNX graph (opset 18,
#: weights inlined). See ``src/cp_anywhere/data/morphem/NOTICE.md``.
MORPHEM_GRAPH_SHA256 = (
    "b3aa5f4889a00eacf993bd85931383376edad1d091cd4515d1e0588fc3492881"
)

_DEFAULT_GRAPH_FILENAME = "morphem-vit-s.onnx"
_FEATURE_PREFIX = "MorphEm_Feature"
_IMAGE_NDIM = 2
_RESERVED_SCOPE = "Image"


def _channel_of_feature_name(feature_name: str) -> str:
    """The channel part of ``MorphEm_FeatureNNN_<Channel>`` (the last
    ``_``-separated token; channel names must not contain ``_``)."""
    return feature_name.rsplit("_", maxsplit=1)[-1]


_BUILD_HINT = (
    "The native extension does not include MorphEm. Rebuild it with "
    "`maturin develop --features morphem-model`."
)


def _require_morphem() -> Callable[..., dict[str, Any]]:
    """Return the native kernel, or raise the rebuild gap precisely."""
    if not hasattr(_native, "measure_morphem"):
        raise ImportError(_BUILD_HINT)
    return _native.measure_morphem


def default_model_cache_dir() -> Path:
    """The directory :func:`measure_morphem` looks in with ``model=None``.

    ``~/.cache/cp_anywhere/morphem`` on macOS and Linux,
    ``%LOCALAPPDATA%/cp_anywhere/morphem`` on Windows (an approximation
    of the per-app cache convention, documented here once and relied on
    by :func:`fetch_morphem_model`'s default destination).
    """
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData"
        return base / "cp_anywhere" / "morphem"
    return Path.home() / ".cache" / "cp_anywhere" / "morphem"


def fetch_morphem_model(
    url: str,
    sha256: str,
    destination: str | Path | None = None,
) -> Path:
    """Download the pinned MorphEm graph and verify it before saving.

    Streams ``url``, computes the SHA-256 of the downloaded bytes, and
    only writes ``destination`` (default: ``<default cache
    directory>/<url file name>``) when the digest matches ``sha256``
    exactly. It refuses a mismatch with the computed hash in the
    message and never overwrites an existing file, so a partial or
    tampered download cannot replace a good graph.

    Returns the path of the saved graph.

    Raises
    ------
    FileExistsError
        ``destination`` (or the default path) already exists.
    ValueError
        The download's SHA-256 does not match ``sha256``.
    """
    import urllib.request  # the only pull in the network stack; deferred

    if destination is None:
        destination = (
            default_model_cache_dir() / Path(url.split("?", maxsplit=1)[0]).name
        )
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite an existing model file: {destination} -- "
            "pass a different destination or delete the file first"
        )
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, io.BytesIO() as buffer:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            buffer.write(chunk)
        payload = buffer.getvalue()
    computed = digest.hexdigest()
    if computed != sha256:
        raise ValueError(
            f"downloaded model from {url} has SHA-256 {computed}, expected "
            f"{sha256}: refusing to save it (delete the source or fetch a "
            "fresh copy)"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: a concurrent fetch loses the race here rather
    # than truncating the winner's file (write_bytes would).
    with destination.open("xb") as stream:
        stream.write(payload)
    return destination


def measure_morphem(
    images: Mapping[str, object],
    objects: Mapping[str, object],
    model: str | Path | bytes | None = None,
    *,
    crop_size: int = 96,
    seed: int = 7,
    image_id: str = "",
    wide: bool = False,
) -> MeasurementResult | MorphemEmbeddings:
    """Embed every object of every compartment through MorphEm.

    ``images`` maps channel names to 2D arrays on one shared grid,
    keeping the camera's 16-bit scale (see the module docstring).
    ``objects`` maps compartment names to matching 2D label arrays
    (positive object IDs, zero for background); each compartment's
    crops are centered on its own labels. ``model`` is the pinned ONNX
    graph as bytes or a file path; ``None`` uses the cached default
    graph and raises ``ValueError`` naming the missing file when it is
    not there. ``crop_size`` is the square crop side (96 by the model
    card's convention) and ``seed`` starts the saturation-noise stream.

    The default output is a :class:`~cp_anywhere.api.MeasurementResult`
    holding one feature scope per compartment: the 384 embedding
    dimensions per channel as ``MorphEm_FeatureNNN_<Channel>`` columns
    (one column per feature, aligned to ``result.object_ids``, which is
    ascending per compartment), and no relationships. With
    ``wide=True`` the same values are returned as a
    :class:`MorphemEmbeddings` instead: one embedding column per
    channel, each a fixed-size ``(384,)`` float vector per object, for
    wide Per-compartment tables whose rows join to the measurement
    tables on ``(image_id, object_id)``.
    """
    kernel = _require_morphem()

    image_arrays = {name: np.asarray(value) for name, value in images.items()}
    object_arrays = {name: np.asarray(value) for name, value in objects.items()}
    _validate_inputs(image_arrays, object_arrays)

    model_bytes = _model_bytes(model)
    raw = kernel(
        {
            name: np.ascontiguousarray(array, dtype=np.float32)
            for name, array in image_arrays.items()
        },
        {
            name: np.ascontiguousarray(array, dtype=np.uint32)
            for name, array in object_arrays.items()
        },
        model_bytes,
        crop_size,
        seed,
        image_id,
    )
    object_ids = {
        scope: np.asarray(values, dtype=np.uint32)
        for scope, values in raw["object_ids"].items()
    }
    if wide:
        # One (object_count, 384) embedding per (scope, channel). The
        # kernel's columns for one channel hold consecutive embedding
        # dimensions (MorphEm_Feature000..., 001..., in order), so
        # stacking them column-wise reconstructs each object's vector.
        embeddings: dict[str, dict[str, np.ndarray]] = {}
        for scope, columns in raw["features"].items():
            channels: dict[str, np.ndarray] = {}
            for name, column in columns.items():
                channel = _channel_of_feature_name(name)
                stacked = channels.setdefault(
                    channel, np.empty((len(column), 0), dtype=np.float64)
                )
                channels[channel] = np.column_stack(
                    (stacked, np.asarray(column, dtype=np.float64))
                )
            embeddings[scope] = channels
        return MorphemEmbeddings(
            image_id=image_id,
            object_ids=object_ids,
            embeddings=embeddings,
        )
    return MeasurementResult(
        image_id=image_id,
        features={
            scope: {
                name: np.asarray(column, dtype=np.float64)
                for name, column in columns.items()
            }
            for scope, columns in raw["features"].items()
        },
        object_ids=object_ids,
        relationships=[],
    )


def _model_bytes(model: str | Path | bytes | None) -> bytes:
    """Resolve the ``model`` argument to graph bytes.

    ``None`` means the cached default graph; its bytes are verified
    against the NOTICE pin, mirroring the other model families'
    checksummed bytes (an explicit path or bytes object is used as
    given, so re-exports stay possible).
    """
    if isinstance(model, bytes | bytearray):
        return bytes(model)
    path = Path(model) if model is not None else _default_graph_path()
    if not path.is_file():
        if model is None:
            raise ValueError(
                "measure_morphem needs the pinned MorphEm graph and the "
                f"default cache has no file at {path}. Fetch it with "
                "cp_anywhere.fetch_morphem_model(<url>, sha256) or build it "
                "with scripts/morphem/convert.py, then pass model=<path>."
            )
        raise ValueError(f"model file not found: {path}")
    payload = path.read_bytes()
    if model is None:
        computed = hashlib.sha256(payload).hexdigest()
        if computed != MORPHEM_GRAPH_SHA256:
            raise ValueError(
                f"the cached MorphEm graph {path} has SHA-256 {computed}, "
                f"expected {MORPHEM_GRAPH_SHA256}: refusing to use it (see "
                "src/cp_anywhere/data/morphem/NOTICE.md)"
            )
    return payload


def _default_graph_path() -> Path:
    return default_model_cache_dir() / _DEFAULT_GRAPH_FILENAME


def _validate_inputs(
    images: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
) -> None:
    if not images:
        raise ValueError("images must name at least one channel")
    if not objects:
        raise ValueError("objects must name at least one compartment")
    if _RESERVED_SCOPE in objects:
        raise ValueError(
            '"Image" is MeasurementResult\'s reserved whole-image scope; '
            'use a compartment name such as "Nuclei"'
        )
    shared = set(images) & set(objects)
    if shared:
        raise ValueError(
            "channel and compartment names must be distinct; "
            f"{sorted(shared)} are used as both"
        )
    shapes = {array.shape for array in images.values()} | {
        array.shape for array in objects.values()
    }
    if len(shapes) != 1:
        raise ValueError(
            "every channel and compartment must be a 2D array on one "
            f"shared grid; got shapes {sorted(shapes)}"
        )
    (rows, cols) = shapes.pop()
    _validate_channels(images, rows, cols)
    _validate_compartments(objects, rows, cols)


def _validate_channels(
    images: Mapping[str, np.ndarray],
    rows: int,
    cols: int,
) -> None:
    for name, array in images.items():
        if array.ndim != _IMAGE_NDIM or array.shape != (rows, cols):
            raise ValueError(
                f"channel {name!r} must be a 2D array on the shared grid "
                f"({rows} x {cols})"
            )
        if array.dtype.kind not in "buif" or not np.isfinite(array).all():
            raise ValueError(f"channel {name!r} needs finite real-valued pixels")


def _validate_compartments(
    objects: Mapping[str, np.ndarray],
    rows: int,
    cols: int,
) -> None:
    for scope, array in objects.items():
        if array.ndim != _IMAGE_NDIM or array.shape != (rows, cols):
            raise ValueError(
                f"compartment {scope!r} must be a 2D label array on the "
                f"shared grid ({rows} x {cols})"
            )
        if array.dtype.kind not in "ui":
            raise ValueError(f"compartment {scope!r} needs integer labels")
        if (np.asarray(array) < 0).any():
            raise ValueError(f"compartment {scope!r} labels must be positive")
        if (np.asarray(array) > np.iinfo(np.uint32).max).any():
            raise ValueError(
                f"compartment {scope!r} labels must fit unsigned 32-bit "
                "(a larger label would wrap and merge objects)"
            )


@dataclass(frozen=True)
class MorphemEmbeddings:
    """The wide format of one MorphEm run: one embedding column per channel.

    ``embeddings`` maps each compartment scope to its channel names and
    each channel to a ``(object_count, 384)`` float array whose rows
    align to ``object_ids[scope]``. ``to_parquet`` writes the arrays as
    fixed-size list columns, so every row is one object's full embedding
    vector; the columns join to the same-named measurement tables on
    ``(image_id, object_id)``.

    This is the optional, wide shape of :func:`measure_morphem`'s output
    (``wide=True``); the default stays a
    :class:`~cp_anywhere.api.MeasurementResult` with one
    ``MorphEm_FeatureNNN_<Channel>`` column per embedding dimension.
    """

    image_id: str
    object_ids: dict[str, np.ndarray]
    embeddings: dict[str, dict[str, np.ndarray]]

    def to_parquet(self, path: str | Path, *, if_exists: str = "append") -> None:
        """Write one ``Per_<scope>_<image_id>.parquet`` file per
        compartment into the ``path`` dataset directory: ``image_id``,
        ``object_id``, and one fixed-size list column
        (``list<float64>[384]``) per channel named ``MorphEm_<Channel>``,
        one row per object. Each embedding column's field metadata
        carries its compartment, its ordered
        ``MorphEm_FeatureNNN_<Channel>`` position names, and the model's
        revision pin, so a file stays self-describing without a sidecar.

        ``if_exists`` is ``"append"`` (the default: refuse to overwrite
        an existing same-named image file) or ``"replace"`` (clear the
        dataset directory first). Read a written file back with
        :func:`read_morphem_embeddings`.
        """

        import pyarrow as pa
        import pyarrow.parquet

        if if_exists not in ("append", "replace"):
            raise ValueError("if_exists must be 'append' or 'replace'")
        dataset = Path(path)
        if if_exists == "replace":
            for child in dataset.glob("*"):
                if child.is_file():
                    child.unlink()
        dataset.mkdir(parents=True, exist_ok=True)
        safe_image_id = self.image_id.replace("/", "_")
        for scope, channels in self.embeddings.items():
            file_path = dataset / f"Per_{scope}_{safe_image_id}.parquet"
            if file_path.exists() or file_path.is_symlink():
                raise FileExistsError(
                    f"refusing to overwrite an existing MorphEm wide file: "
                    f"{file_path} (this image_id was already written; "
                    "pass a new dataset or delete the file)"
                )
            fields = [
                pa.field("image_id", pa.string()),
                pa.field("object_id", pa.uint32()),
            ]
            arrays = {
                "image_id": pa.array([self.image_id] * len(self.object_ids[scope])),
                "object_id": pa.array(self.object_ids[scope], type=pa.uint32()),
            }
            for channel, values in channels.items():
                width = values.shape[1]
                dim_names = [
                    f"MorphEm_Feature{position:03d}_{channel}"
                    for position in range(width)
                ]
                fields.append(
                    pa.field(
                        f"MorphEm_{channel}",
                        pa.list_(pa.float64(), width),
                        metadata={
                            b"cp_anywhere.morphem_scope": scope.encode("utf-8"),
                            b"cp_anywhere.feature_names": json.dumps(dim_names).encode(
                                "utf-8"
                            ),
                            b"cp_anywhere.morphem_graph_sha256": (
                                MORPHEM_GRAPH_SHA256.encode("utf-8")
                            ),
                        },
                    )
                )
                arrays[f"MorphEm_{channel}"] = pa.FixedSizeListArray.from_arrays(
                    pa.array(values.reshape(-1), type=pa.float64()), width
                )
            pyarrow.parquet.write_table(
                pa.table(arrays, schema=pa.schema(fields)),
                str(file_path),
                compression="zstd",
            )


def read_morphem_embeddings(path: str | Path) -> MorphemEmbeddings:
    """Read one ``Per_<scope>_<image_id>.parquet`` file written by
    :meth:`MorphemEmbeddings.to_parquet` back into the wide format. The
    compartment, channel, and embedding position names come from the
    file's own field metadata."""

    import pyarrow.parquet

    table = pyarrow.parquet.read_table(Path(path))
    image_id = table.column("image_id").to_pylist()[0]
    object_ids: dict[str, np.ndarray] = {}
    embeddings: dict[str, dict[str, np.ndarray]] = {}
    for field_name in table.schema.names:
        if field_name in ("image_id", "object_id") or not field_name.startswith(
            "MorphEm_"
        ):
            continue
        field = table.schema.field(field_name)
        metadata = field.metadata or {}
        scope = metadata[b"cp_anywhere.morphem_scope"].decode("utf-8")
        channel = field_name[len("MorphEm_") :]
        width = len(json.loads(metadata[b"cp_anywhere.feature_names"].decode("utf-8")))
        values = table.column(field_name).combine_chunks()
        flat = np.asarray(values.flatten(), dtype=np.float64)
        row_ids = table.column("object_id").to_pylist()
        embeddings.setdefault(scope, {})[channel] = flat.reshape((-1, width))
        object_ids.setdefault(scope, np.asarray(row_ids, dtype=np.uint32))
    return MorphemEmbeddings(
        image_id=image_id, object_ids=object_ids, embeddings=embeddings
    )
