"""Register Cellpose models, including your own, and segment with them.

A model is data: a JSON manifest plus the ONNX network it names. Registering
one checks the manifest, the artifact's size and SHA-256, the graph's operators
and tensor shapes, and runs the network once on a small probe tile. It does
not say anything about how well the model segments your images; test that on
labels you trust (see :meth:`ModelRegistry.check_reference`).

The registry, the checks and the decode run in the shared Rust core, so Python,
Rust and WebAssembly accept and reject the same models and give the same
labels. Nothing is downloaded, and no PyTorch or Cellpose is needed to run a
model. Convert a trusted checkpoint to ONNX offline with
``scripts/cellpose/export_model.py``.

Models are identified by ``id`` and the SHA-256 of their network. A custom id
is ``namespace/name``; built-in ids such as ``nuclei`` and ``cyto3`` cannot be
registered. Save ``ModelInfo.identity`` with your results so a run can be
replayed with the exact same weights.

This needs a native build with the ``cellpose-model`` feature:
``maturin develop --features cellpose-model``.

Not supported yet, and refused rather than guessed: anything other than
two-channel Cellpose 2.x and 3.x networks, custom ONNX operators, external
weight files, static input shapes, and normalization other than the upstream
1st and 99th percentile default.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from . import _native

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ModelError",
    "ModelInfo",
    "ModelRegistry",
    "ModelSegmentation",
    "check_reference",
    "default_registry",
    "get",
    "list_models",
    "register",
    "register_builtin_nuclei",
    "segment",
]

_DEFAULT_MAX_ARTIFACT_BYTES: Final = 512 << 20
_NUCLEI_FILE: Final = (
    Path(__file__).with_name("data") / "cellpose" / "nucleitorch_0.onnx"
)
_PLANE_DIMENSIONS: Final = 2
_KEEP: Final = object()


class ModelError(ValueError):
    """A registry call failed. ``code`` is stable and safe to branch on.

    Codes: ``invalid_manifest``, ``reserved_id``, ``unknown_model``,
    ``ambiguous_model``, ``conflict``, ``missing_artifact``, ``digest_mismatch``,
    ``unsupported_architecture``, ``unsupported_option``, ``invalid_channels``,
    ``invalid_parameter``, ``invalid_input``, ``resource_limit`` and ``runtime``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _raised(error: ValueError) -> ModelError:
    """Turn the core's ``[code] message`` text into a :class:`ModelError`."""
    text = str(error)
    if text.startswith("[") and "] " in text:
        code, _, message = text[1:].partition("] ")
        return ModelError(code, message)
    return ModelError("runtime", text)


def _require_native() -> Any:
    if not hasattr(_native, "ModelRegistry"):
        raise RuntimeError(
            "The native extension does not include the Cellpose model registry. "
            "Rebuild it with `maturin develop --features cellpose-model`."
        )
    return _native.ModelRegistry


@dataclass(frozen=True)
class ModelInfo:
    """What the registry knows about one model."""

    id: str
    digest: str
    identity: str
    manifest_sha256: str
    display_name: str
    adapter: str
    adapter_version: int
    origin: str
    target: str
    secondary_channel: str
    defaults: dict[str, Any]
    upstream: dict[str, Any]
    provenance: dict[str, Any]
    capability: dict[str, Any]
    raw: dict[str, Any] = field(repr=False, compare=False)

    @classmethod
    def from_json(cls, text: str) -> ModelInfo:
        raw = json.loads(text)
        return cls(
            id=raw["id"],
            digest=raw["digest"],
            identity=raw["identity"],
            manifest_sha256=raw["manifest_sha256"],
            display_name=raw["display_name"],
            adapter=raw["adapter"]["name"],
            adapter_version=raw["adapter"]["version"],
            origin=raw["provenance"]["origin"],
            target=raw["target"],
            secondary_channel=raw["channels"]["secondary"],
            defaults=raw["defaults"],
            upstream=raw["upstream"],
            provenance=raw["provenance"],
            capability=raw["capability"],
            raw=raw,
        )


@dataclass(frozen=True)
class ModelSegmentation:
    """Labels from one run, plus the settings it used.

    ``labels`` is ``uint32``, 0 for background and consecutive from 1.
    ``effective`` records the model id and digest, the adapter version, the
    diameter and thresholds actually used, how the channels were filled, and the
    image shape. Save it with your results.
    """

    labels: NDArray[np.uint32]
    object_count: int
    effective: dict[str, Any]


def _manifest_source(
    manifest: str | bytes | os.PathLike[str] | Mapping[str, Any],
) -> tuple[str, Path | None]:
    """Return the manifest text and, when it came from a file, that file's path."""
    if isinstance(manifest, bytes):
        return manifest.decode("utf-8"), None
    if isinstance(manifest, str):
        if manifest.lstrip().startswith(("{", "[")):
            return manifest, None
        path = Path(manifest)
        if path.is_file():
            return path.read_text(encoding="utf-8"), path
        if manifest.endswith(".json") and "\n" not in manifest:
            message = f"manifest file not found: {manifest}"
            raise FileNotFoundError(message)
        return manifest, None  # not JSON; the core reports it as invalid_manifest
    if isinstance(manifest, os.PathLike):
        path = Path(manifest)
        return path.read_text(encoding="utf-8"), path
    # A mapping is written with sorted keys so its text, and so its hash, is stable.
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")), None


def _read_artifact(path: Path, limit: int, label: str) -> bytes:
    size = path.stat().st_size
    if size > limit:
        raise ModelError(
            "resource_limit", f"{label} is {size} bytes; the limit is {limit}"
        )
    return path.read_bytes()


def _package_artifacts(manifest_path: Path, text: str, limit: int) -> dict[str, bytes]:
    """Read the files a manifest names from its own folder, and nowhere else."""
    folder = manifest_path.resolve().parent
    try:
        declared = json.loads(text).get("artifacts")
    except (ValueError, AttributeError):
        raise ModelError(
            "invalid_manifest", "the manifest is not a JSON object"
        ) from None
    if not isinstance(declared, dict):
        raise ModelError("invalid_manifest", "the manifest has no artifacts table")
    found: dict[str, bytes] = {}
    for key, entry in declared.items():
        name = entry.get("file") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in {"", ".", ".."}
        ):
            raise ModelError(
                "invalid_manifest",
                f"artifact `{key}` must name a plain file next to the manifest",
            )
        candidate = (folder / name).resolve()
        if candidate.parent != folder:
            raise ModelError(
                "invalid_manifest",
                f"artifact `{key}` resolves outside the model folder",
            )
        if not candidate.is_file():
            raise ModelError(
                "missing_artifact", f"artifact `{key}` ({name}) is not in {folder}"
            )
        found[key] = _read_artifact(candidate, limit, f"artifact `{key}`")
    return found


def _plane(name: str, values: ArrayLike) -> NDArray[np.float32]:
    array = np.asarray(values)
    if array.ndim != _PLANE_DIMENSIONS or array.size == 0:
        raise ModelError("invalid_input", f"{name} must be a non-empty 2-D array")
    if array.dtype.kind not in "uifb":
        raise ModelError("invalid_input", f"{name} must be numeric")
    return np.ascontiguousarray(array, dtype=np.float32)


class ModelRegistry:
    """Models held for this process, keyed by id and network digest."""

    def __init__(
        self,
        *,
        max_models: int | None = None,
        max_pixels: int | None = None,
        max_artifact_bytes: int | None = None,
    ) -> None:
        self._core = _require_native()(max_models, max_pixels, max_artifact_bytes)
        self._max_artifact_bytes = max_artifact_bytes or _DEFAULT_MAX_ARTIFACT_BYTES

    def register(
        self,
        manifest: str | bytes | os.PathLike[str] | Mapping[str, Any],
        artifacts: Mapping[str, bytes | str | os.PathLike[str]] | None = None,
    ) -> ModelInfo:
        """Register a model from its manifest and artifacts.

        ``manifest`` is a path to ``model.json``, its JSON text, or a mapping.
        ``artifacts`` maps the manifest's artifact keys (``"network"``) to bytes
        or file paths. When it is omitted and ``manifest`` is a path, the files
        the manifest names are read from the manifest's own folder.

        Registering the same model twice returns the first entry. Raises
        :class:`ModelError` with a stable ``code`` when the model is refused.
        """
        text, manifest_path = _manifest_source(manifest)
        limit = self._max_artifact_bytes
        if artifacts is None:
            if manifest_path is None:
                raise ModelError(
                    "missing_artifact",
                    "pass artifacts, or give the manifest as a path to read "
                    "them from its folder",
                )
            loaded = _package_artifacts(manifest_path, text, limit)
        else:
            loaded = {
                key: value
                if isinstance(value, bytes)
                else _read_artifact(Path(value), limit, f"artifact `{key}`")
                for key, value in artifacts.items()
            }
        try:
            return ModelInfo.from_json(self._core.register(text, loaded))
        except ValueError as error:
            raise _raised(error) from None

    def register_builtin_nuclei(self) -> ModelInfo:
        """Register the bundled ``nuclei`` model (checked against its pinned hash)."""
        try:
            return ModelInfo.from_json(
                self._core.register_builtin_nuclei(_NUCLEI_FILE.read_bytes())
            )
        except ValueError as error:
            raise _raised(error) from None

    def models(self) -> list[ModelInfo]:
        """Every registered model, in registration order."""
        return [
            ModelInfo.from_json(json.dumps(raw))
            for raw in json.loads(self._core.models_json())
        ]

    def get(self, model_id: str, digest: str | None = None) -> ModelInfo:
        """One model. ``digest`` is needed when an id has several networks."""
        try:
            return ModelInfo.from_json(self._core.get_json(model_id, digest))
        except ValueError as error:
            raise _raised(error) from None

    @staticmethod
    def _settings(
        model: str | ModelInfo,
        digest: str | None,
        target: str | None,
        values: dict[str, Any],
    ) -> str:
        if isinstance(model, ModelInfo):
            model_id, digest = model.id, digest or model.digest
        else:
            model_id = model
        settings: dict[str, Any] = {"model": model_id}
        if digest is not None:
            settings["digest"] = digest
        if target is not None:
            settings["target"] = target
        for key, value in values.items():
            if value is not _KEEP and (value is not None or key == "flow_threshold"):
                settings[key] = value
        return json.dumps(settings)

    def segment(
        self,
        image: ArrayLike,
        model: str | ModelInfo,
        *,
        digest: str | None = None,
        secondary: ArrayLike | None = None,
        target: str | None = None,
        diameter: float | None = None,
        cellprob_threshold: float | None = None,
        flow_threshold: float | object | None = _KEEP,
        min_size: int | None = None,
        max_size_fraction: float | None = None,
        niter: int | None = None,
    ) -> ModelSegmentation:
        """Segment a 2-D image with a registered model.

        ``image`` is the plane to segment and ``secondary`` an optional nuclear
        anchor, as the model's manifest allows. Settings you leave out come
        from the manifest; ``flow_threshold=None`` switches the flow check off.
        ``diameter`` is in pixels and is required when the manifest records none.
        """
        settings = self._settings(
            model,
            digest,
            target,
            {
                "diameter": diameter,
                "cellprob_threshold": cellprob_threshold,
                "flow_threshold": flow_threshold,
                "min_size": min_size,
                "max_size_fraction": max_size_fraction,
                "niter": niter,
            },
        )
        first = _plane("image", image)
        second = None if secondary is None else _plane("secondary", secondary)
        try:
            raw = self._core.segment(settings, first, second)
        except ValueError as error:
            raise _raised(error) from None
        labels = np.asarray(raw["labels"], dtype=np.uint32).reshape(
            raw["rows"], raw["cols"]
        )
        return ModelSegmentation(
            labels=labels,
            object_count=int(raw["object_count"]),
            effective=json.loads(raw["effective"]),
        )

    def check_reference(
        self,
        image: ArrayLike,
        expected: ArrayLike,
        model: str | ModelInfo,
        *,
        digest: str | None = None,
        secondary: ArrayLike | None = None,
        target: str | None = None,
        diameter: float | None = None,
        cellprob_threshold: float | None = None,
        flow_threshold: float | object | None = _KEEP,
        min_size: int | None = None,
        max_size_fraction: float | None = None,
        niter: int | None = None,
    ) -> dict[str, Any]:
        """Segment ``image`` and compare with labels you trust.

        Returns ``exact``, ``mismatched_pixels``, both object counts and the
        foreground IoU. This reports agreement with your reference, not whether
        either is right.
        """
        settings = self._settings(
            model,
            digest,
            target,
            {
                "diameter": diameter,
                "cellprob_threshold": cellprob_threshold,
                "flow_threshold": flow_threshold,
                "min_size": min_size,
                "max_size_fraction": max_size_fraction,
                "niter": niter,
            },
        )
        first = _plane("image", image)
        second = None if secondary is None else _plane("secondary", secondary)
        wanted = np.asarray(expected)
        if wanted.shape != first.shape or wanted.dtype.kind not in "ui":
            raise ModelError(
                "invalid_input",
                "expected labels must be integers shaped like the image",
            )
        if wanted.size and int(wanted.min()) < 0:
            raise ModelError("invalid_input", "expected labels must not be negative")
        try:
            return json.loads(
                self._core.check_reference(
                    settings,
                    first,
                    np.ascontiguousarray(wanted, dtype=np.uint32),
                    second,
                )
            )
        except ValueError as error:
            raise _raised(error) from None


_default: ModelRegistry | None = None


def default_registry() -> ModelRegistry:
    """The process-wide registry used by the module-level functions."""
    global _default  # noqa: PLW0603
    if _default is None:
        _default = ModelRegistry()
    return _default


def register(
    manifest: str | bytes | os.PathLike[str] | Mapping[str, Any],
    artifacts: Mapping[str, bytes | str | os.PathLike[str]] | None = None,
) -> ModelInfo:
    """Register a model in the default registry. See :meth:`ModelRegistry.register`."""
    return default_registry().register(manifest, artifacts)


def register_builtin_nuclei() -> ModelInfo:
    """Register the bundled ``nuclei`` model in the default registry."""
    return default_registry().register_builtin_nuclei()


def list_models() -> list[ModelInfo]:
    """Models in the default registry."""
    return default_registry().models()


def get(model_id: str, digest: str | None = None) -> ModelInfo:
    """One model from the default registry."""
    return default_registry().get(model_id, digest)


def segment(
    image: ArrayLike, model: str | ModelInfo, **settings: Any
) -> ModelSegmentation:
    """Segment with a model in the default registry.

    See :meth:`ModelRegistry.segment`.
    """
    return default_registry().segment(image, model, **settings)


def check_reference(
    image: ArrayLike,
    expected: ArrayLike,
    model: str | ModelInfo,
    **settings: Any,
) -> dict[str, Any]:
    """Compare a registered model's labels with trusted ones."""
    return default_registry().check_reference(image, expected, model, **settings)
