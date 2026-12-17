"""Optional SAM-Med3D per-object token embeddings for 3D label volumes.

SAM-Med3D (https://github.com/uni-medical/SAM-Med3D, Apache-2.0) is a
promptable 3D segmenter whose encoder/prompt/decoder stack yields deeply
learned, prompt-conditioned object features. :func:`measure_sammed3d`
extracts, for every labeled object of every compartment, one 3D crop per
channel centered on the object centroid, prompts the pinned
``sam_med3d_turbo`` graph with one foreground point at the centroid, and
returns the graph's five output-token embeddings (IoU token then the four
mask tokens, flattened to ``SAM3D_FeatureNNNN_<Channel>``) plus its four
raw IoU logits (``SAM3D_IoULogit{i}_<Channel>``) -- one
:class:`~cp_anywhere.api.MeasurementResult`-shaped table joinable to the
measurements like any other feature family.

Nothing downloads or ships the model: the kernel (Rust + ``tract``) is
behind the opt-in ``sammed3d-model`` Cargo feature and the pinned ONNX
graph comes from the caller (explicit path/bytes, or
:func:`fetch_sammed3d_model`, which verifies the SHA-256 before saving and
never overwrites). Without the feature, or without a graph in the default
cache, the functions raise with the missing artifact named. See
``src/cp_anywhere/data/sammed3d/NOTICE.md`` for provenance, licenses, and
the graph hash, and ``scripts/sammed3d/convert.py`` for the verified
export/fixture pipeline.

Crop conventions mirror the upstream preprocessing exactly (pinned by the
kernel's fixture): a ``crop_size``-sided cube centered on the object's
centroid, clipped at the volume borders and zero-padded there; rescale
16-bit values so only camera-saturated voxels reach 255 with seeded
MT19937 noise on those saturated voxels; then the upstream global
normalization ``(x - 123.675) / 58.395``; finally zero padding into the
graph's 128 cube -- upstream pads volumes and never resizes, so
``crop_size`` above 128 is a ``ValueError``, not a silent resize. Volumes
keep the camera's 16-bit scale; a compartment's labels must be positive
object IDs on one shared ``(planes, rows, cols)`` grid with its channels.
Each inference is prompt-conditioned but deterministic: the same crop,
prompt, and graph always yield the same features.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from .api import MeasurementResult

if TYPE_CHECKING:
    from collections.abc import Callable

SAMMED3D_GRAPH_SHA256 = (
    "1cfbbcddf776e8e7c7b36f0cefa2d3aeca72253e1f87f3a434ad1ad178d0a3ce"
)
_DEFAULT_GRAPH_FILENAME = "sam-med3d-turbo.onnx"

# The pinned reference: see NOTICE.md for the source and revision.
RECOMMENDED_MODEL_SOURCE = (
    "https://huggingface.co/blueyo0/SAM-Med3D/resolve/"
    "fc482a040ea69cdc9ae576a1d6bd9db02ab1994c"
)

_INPUT_SIZE = 128
_VOLUME_DIMS = 3
_TOKEN_DIM = 384
_TOKEN_COUNT = 5
_IOU_LOGIT_COUNT = 4


def sammed3d_graph_sha256() -> str:
    """The pinned graph's SHA-256 (the NOTICE's exported-graph pin)."""
    return SAMMED3D_GRAPH_SHA256


def _require_sammed3d() -> Callable[..., dict]:
    """The compiled kernel, or the ImportError that names the rebuild."""
    try:
        from cp_anywhere._native import measure_sammed3d
    except ImportError as error:  # pragma: no cover - exercised via packaging
        raise ImportError(
            "measure_sammed3d needs the optional kernel: rebuild the "
            "extension with `maturin develop --features sammed3d-model` "
            "in a checkout of cp-anywhere (the native module is missing "
            "or lacks the feature)."
        ) from error
    return measure_sammed3d


def default_model_cache_dir() -> Path:
    """The platform's per-user cp-anywhere model cache (sam3d subtree)."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData"
        return base / "cp_anywhere" / "sammed3d"
    return Path.home() / ".cache" / "cp_anywhere" / "sammed3d"


def fetch_sammed3d_model(
    url: str,
    sha256: str,
    destination: str | Path | None = None,
) -> Path:
    """Download the pinned SAM-Med3D graph and verify it before saving.

    Streams ``url``, computes the SHA-256 of the downloaded bytes, and
    only writes ``destination`` (default: ``<default model cache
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


def measure_sammed3d(
    volumes: Mapping[str, object],
    objects: Mapping[str, object],
    model: str | Path | bytes | None = None,
    *,
    crop_size: int = _INPUT_SIZE,
    seed: int = 7,
    image_id: str = "",
) -> MeasurementResult:
    """Embed every object of every compartment through SAM-Med3D.

    ``volumes`` maps channel names to 3D ``(planes, rows, cols)`` arrays
    on one shared grid, keeping the camera's 16-bit scale. ``objects``
    maps compartment names to matching 3D label volumes (positive object
    IDs, zero for background); each compartment's crops are centered on
    its own labels and prompted with one foreground point at each
    object's centroid. ``model`` is the pinned ONNX graph as bytes or a
    file path; ``None`` uses the cached default graph and raises
    ``ValueError`` naming the missing file when it is not there.
    ``crop_size`` is the cubic crop side -- at most the graph's 128 cube
    (upstream pads without resizing) -- and ``seed`` starts the
    saturation-noise stream.

    Returns one feature scope per compartment: per channel the
    ``SAM3D_FeatureNNNN_<Channel>`` columns (the 5 x 384 output-token
    embeddings, IoU token first) and the ``SAM3D_IoULogit{i}_<Channel>``
    columns (the raw IoU logits), aligned to ``result.object_ids``, which
    is ascending per compartment, and no relationships.
    """
    kernel_path = _require_sammed3d  # resolved lazily below the model check

    volume_arrays = {name: np.asarray(value) for name, value in volumes.items()}
    object_arrays = {name: np.asarray(value) for name, value in objects.items()}
    _validate_inputs(volume_arrays, object_arrays, crop_size)

    # The model is resolved (and hash-checked) before the kernel, so a
    # caller without the graph sees the graph error, and one without the
    # compiled extension sees the graph errors too when both are missing.
    model_bytes = _model_bytes(model)
    kernel = _require_sammed3d()
    raw = kernel(
        {
            name: np.ascontiguousarray(array, dtype=np.float32)
            for name, array in volume_arrays.items()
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
    return MeasurementResult(
        image_id=image_id,
        features={
            scope: {
                name: np.asarray(column, dtype=np.float64)
                for name, column in columns.items()
            }
            for scope, columns in raw["features"].items()
        },
        object_ids={
            scope: np.asarray(values, dtype=np.uint32)
            for scope, values in raw["object_ids"].items()
        },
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
                "measure_sammed3d needs the pinned SAM-Med3D graph and the "
                f"default cache has no file at {path}. Fetch it with "
                "cp_anywhere.fetch_sammed3d_model(<url>, sha256) or build "
                "it with scripts/sammed3d/convert.py, then pass "
                "model=<path>."
            )
        raise ValueError(f"model file not found: {path}")
    payload = path.read_bytes()
    if model is None:
        computed = hashlib.sha256(payload).hexdigest()
        if computed != SAMMED3D_GRAPH_SHA256:
            raise ValueError(
                f"the cached SAM-Med3D graph {path} has SHA-256 {computed}, "
                f"expected {SAMMED3D_GRAPH_SHA256}: refusing to use it (see "
                "src/cp_anywhere/data/sammed3d/NOTICE.md)"
            )
    return payload


def _default_graph_path() -> Path:
    return default_model_cache_dir() / _DEFAULT_GRAPH_FILENAME


def _validate_inputs(
    volumes: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
    crop_size: int,
) -> None:
    """The documented Python-side validation, before the kernel runs."""
    if not volumes:
        raise ValueError("volumes must name at least one channel")
    if not objects:
        raise ValueError("objects must name at least one compartment")
    if not 0 < crop_size <= _INPUT_SIZE:
        raise ValueError(
            f"crop_size must be in [1, {_INPUT_SIZE}]: upstream pads the "
            f"{_INPUT_SIZE} cube without resizing"
        )
    _validate_volumes(volumes)
    _validate_objects(volumes, objects)


def _validate_volumes(volumes: Mapping[str, np.ndarray]) -> None:
    channels = list(volumes.items())
    first_name, first_array = channels[0]
    grid_shape = np.asarray(first_array).shape
    if np.asarray(first_array).ndim != _VOLUME_DIMS:
        raise ValueError(f"channel {first_name!r} must be a {_VOLUME_DIMS}D volume")
    for name, array in channels:
        if np.asarray(array).ndim != _VOLUME_DIMS:
            raise ValueError(f"channel {name!r} must be a {_VOLUME_DIMS}D volume")
        if np.asarray(array).shape != grid_shape:
            raise ValueError(f"channel {name!r} must share the grid {grid_shape}")
        if not np.all(np.isfinite(np.asarray(array, dtype=np.float64))):
            raise ValueError(f"channel {name!r} values must be finite")


def _validate_objects(
    volumes: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
) -> None:
    grid_shape = next(iter(volumes.values())).shape
    for scope, labels in objects.items():
        if np.asarray(labels).ndim != _VOLUME_DIMS:
            raise ValueError(
                f"compartment {scope!r} must be a {_VOLUME_DIMS}D label volume"
            )
        if np.asarray(labels).shape != grid_shape:
            raise ValueError(
                f"compartment {scope!r} must share the volume grid {grid_shape}"
            )
        if (np.asarray(labels) > np.iinfo(np.uint32).max).any():
            raise ValueError(
                f"compartment {scope!r} labels must fit unsigned 32-bit "
                "(a larger label would wrap and merge objects)"
            )
