"""M1/M2/M3/M4: pipeline wrappers plus a two-stage AutoSegment selector.

M1 wraps this project's existing, oracle-verified classical primitives
(:func:`cp_anywhere.identify_primary_objects`,
:func:`cp_anywhere.identify_secondary_objects`,
:func:`cp_anywhere.identify_tertiary_objects`) into one named
``Nuclei -> Cells -> Cytoplasm`` pipeline. **No new segmentation
algorithm is implemented here.**

M2 uses the pretrained StarDist ``2D_versatile_fluo`` model for nuclei.
ONNX inference and polygon decoding run in Rust. M2.5 adds the
pretrained InstanSeg ``single_channel_nuclei`` model the same way
(tract-run ONNX plus the native port of upstream's deterministic
postprocessing). M3 adds the pretrained SplineDist ``bbbc038_10``
model the same way (tract-run ONNX heads plus the native port of
upstream's spline decode), and the pretrained Cellpose
``nucleitorch_0`` model the same way (tract-run ONNX head plus the
native transliteration of upstream's dynamics decode). All four
candidates use classical
propagation and subtraction for cells and cytoplasm, and all require
opt-in native features: ``stardist-model``, ``instanseg-model``,
``cellpose-model``, and ``splinedist-model`` respectively.

The selector uses QC exclusion, hard constraints, and a seeded parameter
search over the requested candidates. It returns ``review_required`` if
none passes.

M4 implements Stage 3 (apply the selected configuration) and a reduced
Stage 4 (a self-contained, offline HTML report, plus ``review.json``
provenance for accept/override/reject decisions). It does not yet
include response-surface plots, a failure gallery, or the full
literature technique catalog.

M5 (external scientific validation against expert-reviewed masks) is
out of scope for this module; it needs real annotated data this release
does not ship.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from . import _native
from ._autosegment_cppipe import CppipeSeed, load_seed, write_cppipe
from ._autosegment_gallery import (
    choose_configs,
    choose_fields,
    write_gallery,
)
from ._autosegment_report import render_decision_report, summarize_field_review
from ._cell_comparison import CellComparison, compare
from .quality import QcProfile, QualityGateResult, assess
from .segment import (
    SegmentationResult,
    SizeConfig,
    estimate_object_diameter,
    identify_primary_objects,
    identify_secondary_objects,
    identify_tertiary_objects,
    object_shape_summary,
)
from .segmentation_metrics import foreground_dice, instance_f1

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ._autosegment_gallery import ReviewGallery

__all__ = [
    "AutoSegmentResult",
    "CellComparison",
    "CellposePipeline",
    "ClassicalPipeline",
    "EvaluationRow",
    "InstanSegPipeline",
    "ReviewState",
    "SegmentationOutcome",
    "SizeEvidence",
    "StainingAwarePipeline",
    "StarDistPipeline",
    "apply_classical",
    "auto",
    "auto_classical",
    "capability_ladder",
    "compare_cell_methods",
    "export_cppipe",
    "search_classical",
    "summarize_field_review",
]


def _model_kwargs(pipelines: Sequence[str]) -> dict[str, bytes]:
    """Packaged, checksum-pinned model bytes for the requested pipelines."""
    models: dict[str, bytes] = {}
    if "stardist" in pipelines:
        models["stardist"] = _stardist_model_bytes()
    if "instanseg" in pipelines:
        models["instanseg_fcn"] = _instanseg_model_bytes(
            "instanseg_fcn.onnx", _INSTANSEG_FCN_SHA256
        )
        models["instanseg_classifier"] = _instanseg_model_bytes(
            "instanseg_pixel_classifier.onnx", _INSTANSEG_CLASSIFIER_SHA256
        )
    if "cellpose" in pipelines:
        models["cellpose"] = _cellpose_model_bytes()
    if "splinedist" in pipelines:
        models["splinedist"] = _splinedist_model_bytes(
            "splinedist.onnx", _SPLINEDIST_MODEL_SHA256
        )
        models["splinedist_phi"] = _splinedist_model_bytes(
            "phi_basis.npy", _SPLINEDIST_PHI_SHA256
        )
    return models


def auto_classical(request: Mapping[str, Any]) -> dict[str, Any]:
    """Run the portable AutoSegment workflow with a JSON-compatible request.

    The request supplies flattened image planes and a calibrated quality
    profile. The result includes the selected configuration, size evidence,
    evaluation records, and masks. This API also runs in Rust and WASM.
    Pretrained pipelines use the models packaged with cp-anywhere.
    """
    payload = dict(request)
    seed = payload.get("seed")
    if isinstance(seed, int):
        payload["seed"] = {"negative": seed < 0, "words": _seed_words(seed)}
    result: dict[str, Any] = json.loads(
        _native.auto_classical(
            json.dumps(payload, allow_nan=False),
            **_model_kwargs(payload.get("pipelines", ("classical",))),
        )
    )
    return result


def apply_classical(request: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the saved configuration from :func:`auto_classical` to new fields."""
    pipeline = request["configuration"]["pipeline_name"]
    result: dict[str, Any] = json.loads(
        _native.apply_classical(
            json.dumps(dict(request), allow_nan=False), **_model_kwargs((pipeline,))
        )
    )
    return result


def export_cppipe(configuration: Mapping[str, Any]) -> str:
    """Write a seeded selection's settings into a copy of its `.cppipe` text.

    ``configuration`` is the ``configuration`` entry of an
    :func:`auto_classical` result that was given a ``cppipe`` request.
    """
    text: str = _native.export_cppipe(json.dumps(dict(configuration), allow_nan=False))
    return text


def capability_ladder(request: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Score a saved classical selection after each cumulative policy change.

    The request has ``fields`` with reference labels, the saved
    ``configuration``, ``nuclei_size_range_px``, and ``threshold_overrides``.
    The stages are ``autoseg``, ``border``, ``size`` and ``threshold``.
    """
    scores: dict[str, dict[str, float]] = json.loads(
        _native.capability_ladder(json.dumps(dict(request), allow_nan=False))
    )
    return scores


def search_classical(request: Mapping[str, Any]) -> dict[str, Any]:
    """Search explicit classical settings with the shared Rust/WASM engine.

    Pass fields with flattened row-major images and optional reference labels,
    plus ``primary_candidates`` and ``cell_candidates`` lists. Include
    ``quality`` to run the image-quality gate before splitting the fields.
    Unlike ``auto``, this function does not generate candidate settings.
    """
    result: dict[str, Any] = json.loads(
        _native.search_classical(json.dumps(dict(request), allow_nan=False))
    )
    return result


def _cp_anywhere_version() -> str:
    try:
        return _package_version("cp-anywhere")
    except PackageNotFoundError:
        return "unknown"


_DEFAULT_TRIALS = 16
_DEFAULT_TOP_K = 2
_REVIEW_MODES = ("optional", "required", "disabled")
_SUPPORTED_PIPELINES = (
    "classical",
    "classical_staining",
    "stardist",
    "instanseg",
    "cellpose",
    "splinedist",
)
_MAX_CELL_COVERAGE = 0.98
_OBJECT_SIZE_MODES = ("auto", "off")
# Size-aware checks, as multiples of the estimated typical nucleus diameter.
# A search that returns a median object below _FRAGMENT_RATIO of the typical
# size has cut each nucleus into pieces; above _MERGED_RATIO it has merged
# neighbors. The score counts only objects inside _PLAUSIBLE_RATIO.
_FRAGMENT_RATIO = 0.5
_MERGED_RATIO = 2.0
_PLAUSIBLE_RATIO = (0.6, 2.0)
# From the shipped model's own thresholds.json/config.json -- not invented.
_STARDIST_MODEL_NAME = "2D_versatile_fluo"
_STARDIST_MODEL_SHA256 = (
    "4d0c5663417544c88a6be2abaf09c4052f1202a71577425baa408d1a2d73741d"
)
_STARDIST_N_RAYS = 32
_STARDIST_GRID = (2, 2)
_IMAGE_NDIM = 2
_STARDIST_DEFAULT_PROB_THRESH = 0.479071463157368
_STARDIST_DEFAULT_NMS_THRESH = 0.3

# InstanSeg (opt-in `instanseg-model` build): sha256 values are pins of the
# shipped ONNX files under data/instanseg/ (verified at first use), the
# upstream TorchScript model inside the release ZIP, and the release URL.
# See data/instanseg/NOTICE.md for the full provenance and licensing story.
_INSTANSEG_MODEL_NAME = "single_channel_nuclei"
# NOTE: the pinned fcn ONNX is the byte-exact shipped artifact; its sha256
# matches data/instanseg/NOTICE.md and the parity fixture details.json.
_INSTANSEG_FCN_SHA256 = (
    "5707bb92e3ddc097f32498c4507a9739280c506ed0a4bf782561a77b9e8aaeb7"
)
_INSTANSEG_CLASSIFIER_SHA256 = (
    "a77cde586576ab480d2e2f2dbeae3ba8bcc569494426fa77aa7590435e97c80d"
)
_INSTANSEG_TORCHSCRIPT_SHA256 = (
    "118066231fb7753ffb048bcd2164186397bcc5c8fc4ad7f826efe928b515794c"
)

# Cellpose (opt-in `cellpose-model` build): the shipped ONNX is converted
# from the maintainers' `nucleitorch_0` CPnet weights (cellpose 3.1.1.1,
# BSD-3-Clause; weights sha256 pinned in data/cellpose/NOTICE.md).
# See data/cellpose/NOTICE.md for the provenance and licensing story.
_CELLPOSE_MODEL_NAME = "nucleitorch_0"
_CELLPOSE_ONNX_SHA256 = (
    "a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0"
)
_CELLPOSE_WEIGHTS_SHA256 = (
    "89ca45e4a45048d5010d29621466b1274b91b3dcb9714dce9f9e90a9a8671303"
)
_CELLPOSE_SOURCE_URL = "https://www.cellpose.org/models/nucleitorch_0"
_INSTANSEG_SOURCE_URL = (
    "https://github.com/instanseg/instanseg/releases/download/"
    "instanseg_models_v0.1.2/single_channel_nuclei.zip"
)

# SplineDist (opt-in `splinedist-model` build): the uhlmanngroup/splinedist
# "bbbc038_10" fluorescence-nuclei model (trained on DSB2018/BBBC038),
# converted to ONNX from the pinned Zenodo record 7193306 weights. The
# sha256 pins below are verified at first use (model + phi basis) and
# mirror the fixtures' details.json provenance. See
# data/splinedist/NOTICE.md for the full licensing story (BSD-3-Clause
# code, CC-BY-4.0 weights, StarDist built).
_SPLINEDIST_MODEL_NAME = "bbbc038_10"
_SPLINEDIST_MODEL_SHA256 = (
    "c36989c35bdbdcf42f2a750439316a1d109b64fba1cc3f64740089179cbb8953"
)
_SPLINEDIST_PHI_SHA256 = (
    "fe1dc838c73a5a461b2bbc3432c74ae6059efcf03a676417f81a3c87e97e829c"
)
_SPLINEDIST_WEIGHTS_SHA256 = (
    "4c1bf5547d91f95ebd9723a03a75ec605c0d117cdec0272c10936125a03b9995"
)
_SPLINEDIST_SOURCE_URL = (
    "https://zenodo.org/records/7193306/files/splinedist_models.zip"
)
# Upstream-frozen decode thresholds, from the shipped model's own
# thresholds.json (recorded in the fixtures' details.json and verified
# against the real predict_instances oracle they produced). These are
# calibration evidence pinned to this exact model -- not tunables -- so
# the parameter search space for splinedist is empty by design.
_SPLINEDIST_DEFAULT_PROB_THRESH = 0.4775366187095642
_SPLINEDIST_DEFAULT_NMS_THRESH = 0.3
# csbdeep's SplineDistPadAndCropResizer pads by reflection to a multiple
# of the network's 16-voxel divisibility (axes_div_by 16x16) and crops
# back after inference.
_SPLINEDIST_AXES_DIV_BY = 16

# Stage 2's search space: sensible method-specific ranges,
# not a Cartesian grid. Keys match ClassicalPipeline's own override names.
Parameter = float | str | bool
ParameterSpace = Mapping[str, tuple[float, float] | tuple[str | bool, ...]]
_CLASSICAL_NAMES = ("classical", "classical_staining")

CLASSICAL_PARAMETER_SPACE: ParameterSpace = {
    "cells_method": (
        "propagation",
        "watershed_gradient",
        "watershed_image",
        "distance_n",
    ),
    "cells_log_transform": (False, True),
    "nuclei_threshold": ("otsu", "robust_background", "li"),
    "nuclei_unclump_method": ("shape", "intensity"),
    "nuclei_watershed_method": ("shape", "intensity"),
    "nuclei_threshold_correction_factor": (0.7, 1.6),
    # Absolute floor on the computed threshold (RxRx19a-reanalysis PR#18
    # calibrates 0.038 against DNA-channel bleedthrough; the range stays
    # dataset-agnostic and the CellProfiler default 0.0 stays in it).
    "nuclei_threshold_range_min": (0.0, 0.05),
    "nuclei_min_diameter": (4.0, 16.0),
    "cells_threshold_correction_factor": (0.7, 1.6),
    "cells_regularization_factor": (0.01, 0.2),
    "cells_distance_to_dilate": (5.0, 20.0),
}

# With an estimated object size the pixel range for ``nuclei_min_diameter`` is
# replaced by a scale around that size, so the search works at any resolution.
CLASSICAL_SIZED_PARAMETER_SPACE: ParameterSpace = {
    **{
        k: v for k, v in CLASSICAL_PARAMETER_SPACE.items() if k != "nuclei_min_diameter"
    },
    "nuclei_diameter_scale": (0.7, 1.6),
}


@dataclass(frozen=True)
class ObjectPolicy:
    """Fixed border and size choices, not part of the search."""

    nuclei_exclude_border: bool = False
    cells_discard_edge: bool = False
    nuclei_size_range_px: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.nuclei_size_range_px is not None:
            low, high = self.nuclei_size_range_px
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
                raise ValueError(
                    "nuclei_size_range_px must contain positive, ordered "
                    "diameter scales"
                )


@dataclass(frozen=True)
class SegmentationOutcome:
    """One field's Nuclei/Cells/Cytoplasm labels plus reproducibility data."""

    nuclei: np.ndarray
    cells: np.ndarray
    cytoplasm: np.ndarray
    pipeline_name: str
    parameters: Mapping[str, Parameter]
    stats: dict[str, dict[str, float]]


@dataclass(frozen=True)
class SizeEvidence:
    """Where AutoSegment's object size came from (``AutoSegmentResult.size``)."""

    source: str
    """``"estimated"`` (read off the tuning images), ``"explicit_um"`` (given
    as ``typical_diameter_um``), ``"none"`` (nothing could be estimated, so
    the size-less search ran), or ``"off"`` (``object_size="off"``)."""

    typical_diameter_um: float | None = None
    """The typical nucleus diameter in micrometers, when pixel sizes are known."""

    pooled_diameter_px: float | None = None
    """The typical diameter in pixels when no pixel size was given; every
    image is then assumed to share one scale."""

    typical_diameter_px: Mapping[str, float] = field(default_factory=dict)
    """The diameter used for each accepted image, in that image's pixels."""

    estimated_diameter_px: Mapping[str, float] = field(default_factory=dict)
    """What each tuning image's own mask said (the evidence)."""

    pixel_size_um: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "typical_diameter_um": self.typical_diameter_um,
            "pooled_diameter_px": self.pooled_diameter_px,
            "typical_diameter_px": dict(self.typical_diameter_px),
            "estimated_diameter_px": dict(self.estimated_diameter_px),
            "pixel_size_um": dict(self.pixel_size_um),
        }


def _compartment_stats(labels: np.ndarray) -> dict[str, float]:
    """Fast, mask-only plausibility numbers -- not a morphology measurement."""
    ids, counts = np.unique(labels, return_counts=True)
    keep = ids != 0
    ids, counts = ids[keep], counts[keep]
    total = labels.size
    border = np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    border_touching = len(set(border.tolist()) - {0})
    return {
        "object_count": float(ids.size),
        "median_area": float(np.median(counts)) if counts.size else 0.0,
        "coverage_fraction": float(counts.sum() / total) if total else 0.0,
        "border_touching_count": float(border_touching),
    }


@dataclass(frozen=True)
class ClassicalPipeline:
    """CellProfiler-compatible Nuclei -> Cells -> Cytoplasm, one named pipeline.

    The whole-cell step runs with the log transform by default
    (``cells_log_transform=True``). CellProfiler's own setting is ``False``; pass
    it in ``overrides`` to get that back.
    """

    name: str = "classical"
    overrides: Mapping[str, Parameter] = field(default_factory=dict)
    typical_diameter_px: float | None = None
    """The typical nucleus diameter for the image being run. When set, the
    declump settings come from it (see :class:`cp_anywhere.SizeConfig`) and
    ``nuclei_min_diameter`` is not used."""
    policy: ObjectPolicy = field(default_factory=ObjectPolicy)
    cppipe: CppipeSeed | None = None

    _staining_aware = False

    def defaults(self) -> dict[str, Parameter]:
        return {
            "nuclei_threshold": "otsu",
            "nuclei_unclump_method": "shape",
            "nuclei_watershed_method": "shape",
            "cells_method": "propagation",
            "cells_log_transform": True,
            "nuclei_threshold_correction_factor": 1.0,
            "nuclei_threshold_range_min": 0.0,
            "nuclei_min_diameter": 10.0,
            "nuclei_diameter_scale": 1.0,
            "cells_threshold_correction_factor": 1.0,
            "cells_regularization_factor": 0.05,
            "cells_distance_to_dilate": 10.0,
        }

    def parameters(self) -> dict[str, Parameter]:
        if self.cppipe is not None:
            return dict(self.overrides)
        merged = self.defaults()
        merged.update(self.overrides)
        return merged

    def seeded_settings(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return effective Identify kwargs without changing the seed policy."""
        if self.cppipe is None:
            raise ValueError("no CellProfiler pipeline supplied")
        primary: dict[str, Any] = dict(self.cppipe.primary)
        secondary: dict[str, Any] = dict(self.cppipe.secondary)
        for key, value in self.overrides.items():
            stage, setting = key.split("_", 1)
            if stage == "nuclei" and setting == "threshold_range_min":
                primary["threshold_range"] = (value, primary["threshold_range"][1])
            elif stage == "nuclei":
                primary[setting] = value
            elif setting == "distance_to_dilate":
                # CellProfiler stores a whole-pixel expansion distance.
                secondary[setting] = round(float(value))
            else:
                secondary[setting] = value
        return primary, secondary

    def run_nuclei(self, nuclei_image: object) -> SegmentationResult:
        """Segment nuclei once; their labels can seed several cell methods."""
        if self.cppipe is not None:
            primary_settings, _ = self.seeded_settings()
            return identify_primary_objects(nuclei_image, **primary_settings)
        params = self.parameters()
        diameter_px = (
            self.typical_diameter_px * float(params["nuclei_diameter_scale"])
            if self.typical_diameter_px
            else None
        )
        size = (
            SizeConfig(typical_diameter_px=diameter_px)
            if diameter_px is not None
            else None
        )
        # Smooth before finding foreground, so dark streaks do not split
        # the mask before watershed. The scale follows the image resolution.
        threshold_smoothing = 0.0
        if self._staining_aware:
            threshold_smoothing = 0.1 * (
                diameter_px
                if diameter_px is not None
                else float(params["nuclei_min_diameter"])
            )
        min_diameter = 0.0 if size else float(params["nuclei_min_diameter"])
        max_diameter = math.inf
        smoothing = suppression = None
        bounds = self.policy.nuclei_size_range_px
        if bounds is not None:
            if self.typical_diameter_px is None or diameter_px is None:
                raise ValueError(
                    "nuclei_size_range_px requires a typical nucleus diameter"
                )
            low, high = bounds
            min_diameter = low * self.typical_diameter_px
            max_diameter = high * self.typical_diameter_px
            # Match SizeConfig's defaults (segmentation/size.rs), but use the
            # tuned size for declumping and the fixed bounds for filtering.
            declump_diameter = 0.7 * diameter_px
            smoothing = 2.35 * declump_diameter / 3.5
            suppression = declump_diameter / 1.5
        return identify_primary_objects(
            nuclei_image,
            threshold=str(params["nuclei_threshold"]),
            log_transform=self._staining_aware,
            threshold_smoothing_scale=threshold_smoothing,
            threshold_correction_factor=float(
                params["nuclei_threshold_correction_factor"]
            ),
            threshold_range=(float(params["nuclei_threshold_range_min"]), 1.0),
            exclude_border_objects=self.policy.nuclei_exclude_border,
            unclump_method=str(params["nuclei_unclump_method"]),
            watershed_method=str(params["nuclei_watershed_method"]),
            size=size,
            exclude_size=bounds is not None,
            min_diameter=min_diameter,
            max_diameter=max_diameter,
            smoothing_filter_size=smoothing,
            maxima_suppression_size=suppression,
        )

    def run(self, nuclei_image: object, cell_image: object) -> SegmentationOutcome:
        """Run the full Nuclei -> Cells -> Cytoplasm chain on one field."""
        return self.run_from_nuclei(self.run_nuclei(nuclei_image), cell_image)

    def run_from_nuclei(
        self, primary: SegmentationResult, cell_image: object
    ) -> SegmentationOutcome:
        """Keep the primary labels fixed while growing cells."""
        params = self.parameters()
        secondary_settings: dict[str, Any]
        if self.cppipe is not None:
            _, secondary_settings = self.seeded_settings()
        else:
            secondary_settings = {
                "method": str(params["cells_method"]),
                "log_transform": bool(params["cells_log_transform"]),
                "discard_edge": self.policy.cells_discard_edge,
                "threshold_correction_factor": float(
                    params["cells_threshold_correction_factor"]
                ),
                "regularization_factor": float(params["cells_regularization_factor"]),
                "distance_to_dilate": float(params["cells_distance_to_dilate"]),
            }
        secondary = identify_secondary_objects(
            cell_image,
            primary.labels,
            primary_labels_in=primary.unedited_labels,
            **secondary_settings,
        )
        tertiary = identify_tertiary_objects(
            primary.labels,
            secondary.labels,
            shrink_primary=self.cppipe.shrink_primary
            if self.cppipe is not None
            else False,
        )
        stats = {
            "nuclei": _compartment_stats(primary.labels),
            "cells": _compartment_stats(secondary.labels),
            "cytoplasm": _compartment_stats(tertiary.labels),
        }
        # Watershed conserves pixel count, so no area/count statistic of
        # the *final* labels can distinguish a meaningful split from
        # fragments of one undifferentiated blob -- keep the root-cause
        # signal instead (see SegmentationResult's field docs).
        stats["nuclei"]["pre_declump_foreground_fraction"] = (
            primary.pre_declump_foreground_fraction
        )
        return SegmentationOutcome(
            nuclei=primary.labels,
            cells=secondary.labels,
            cytoplasm=tertiary.labels,
            pipeline_name=self.name,
            parameters=params,
            stats=stats,
        )


@dataclass(frozen=True)
class StainingAwarePipeline(ClassicalPipeline):
    """Classical segmentation with a log threshold and size-based smoothing."""

    name: str = "classical_staining"
    _staining_aware = True


@cache
def _stardist_model_bytes() -> bytes:
    model_dir = Path(__file__).with_name("data") / "stardist"
    path = model_dir / f"{_STARDIST_MODEL_NAME}.onnx"
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != _STARDIST_MODEL_SHA256:
        raise RuntimeError(f"StarDist model checksum mismatch: {path}")
    return model


def _require_stardist() -> Callable[..., dict[str, Any]]:
    if not hasattr(_native, "stardist_segment"):
        raise RuntimeError(
            "The native extension does not include StarDist. "
            "Rebuild it with `maturin develop --features stardist-model`."
        )
    return _native.stardist_segment


def _instanseg_model_bytes(name: str, sha256: str) -> bytes:
    model_dir = Path(__file__).with_name("data") / "instanseg"
    path = model_dir / name
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != sha256:
        raise RuntimeError(f"InstanSeg model checksum mismatch: {path}")
    return model


def _cellpose_model_bytes() -> bytes:
    model_dir = Path(__file__).with_name("data") / "cellpose"
    path = model_dir / "nucleitorch_0.onnx"
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != _CELLPOSE_ONNX_SHA256:
        raise RuntimeError(f"Cellpose model checksum mismatch: {path}")
    return model


def _require_cellpose() -> Callable[..., dict[str, Any]]:
    if not hasattr(_native, "cellpose_segment"):
        raise RuntimeError(
            "The native extension does not include Cellpose. "
            "Rebuild it with `maturin develop --features cellpose-model`."
        )
    return _native.cellpose_segment


def _require_splinedist() -> Callable[..., dict[str, Any]]:
    if not hasattr(_native, "splinedist_segment"):
        raise RuntimeError(
            "The native extension does not include SplineDist. "
            "Rebuild it with `maturin develop --features splinedist-model`."
        )
    return _native.splinedist_segment


def _splinedist_model_bytes(name: str, sha256: str) -> bytes:
    model_dir = Path(__file__).with_name("data") / "splinedist"
    path = model_dir / name
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != sha256:
        raise RuntimeError(f"SplineDist model checksum mismatch: {path}")
    return model


def _splinedist_normalize(image: np.ndarray) -> np.ndarray:
    """Scale an image by its 1st and 99.8th percentiles, csbdeep-style.

    Mirrors upstream's default normalizer (``normalize_perc`` with the
    shipped model's ``(1, 99.8)`` percentiles): ``axes=(0, 1)`` statistics
    over the whole 2D frame and the ``max(eps, pmax - pmin)`` denominator
    (csbdeep ``eps=1e-20``). Verified against the recorded network input
    in the converter's parity run.
    """
    values = image.astype(np.float64, copy=False)
    lo, hi = np.percentile(values, (1.0, 99.8))
    return np.ascontiguousarray(
        (values - lo) / np.maximum(1e-20, hi - lo), dtype=np.float32
    )


def _splinedist_normalize_and_pad(image: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Normalize, then reflect-pad to the network's 16-voxel divisibility.

    Mirrors ``SplineDistPadAndCropResizer.before``: statistics BEFORE
    padding (upstream normalizes the unpadded image), then reflect padding
    by the minimal amount that makes both axes divisible by 16. The native
    call receives the padded frame plus the real rows/cols and crops the
    network output back itself, exactly like the resizer's ``.after``.
    """
    normalized = _splinedist_normalize(image)
    rows, cols = normalized.shape
    pad_rows = -rows % _SPLINEDIST_AXES_DIV_BY
    pad_cols = -cols % _SPLINEDIST_AXES_DIV_BY
    if pad_rows or pad_cols:
        normalized = np.ascontiguousarray(
            np.pad(normalized, ((0, pad_rows), (0, pad_cols)), mode="reflect")
        )
    return normalized, rows, cols


def _require_instanseg() -> Callable[..., dict[str, Any]]:
    if not hasattr(_native, "instanseg_segment"):
        raise RuntimeError(
            "The native extension does not include InstanSeg. "
            "Rebuild it with `maturin develop --features instanseg-model`."
        )
    return _native.instanseg_segment


def _percentile_normalize(image: np.ndarray) -> np.ndarray:
    """Scale a fluorescence image by its 1st and 99.8th percentiles."""
    values = image.astype(np.float64, copy=False)
    lo, hi = np.percentile(values, (1.0, 99.8))
    # Do not clip: pixels beyond the two percentiles retain their relative value.
    return np.ascontiguousarray((values - lo) / (hi - lo + 1e-20), dtype=np.float32)


def _instanseg_normalize(image: np.ndarray) -> np.ndarray:
    """Scale an image by its 0.1st and 99.9th percentiles.

    Mirrors the shipped model's bioimage-io ``scale_range`` preprocessing
    pin: 0.1/99.9 percentiles with eps 1e-6 (``max(eps, pmax - pmin)``).
    Verified byte-exact against upstream's own preprocessed test input.
    """
    values = image.astype(np.float64, copy=False)
    lo, hi = np.percentile(values, (0.1, 99.9))
    scale = max(1e-6, hi - lo)
    return np.ascontiguousarray((values - lo) / scale, dtype=np.float32)


@dataclass(frozen=True)
class StarDistPipeline:
    """Nuclei via the pretrained StarDist model; Cells/Cytoplasm stay classical.

    Requires the native extension to have been built with
    cp-anywhere's `stardist-model` Cargo feature (off by default --
    see the module docstring). Raises ``RuntimeError`` naming that gap
    if it was not, rather than silently falling back to the classical
    nuclei threshold.
    """

    name: str = "stardist"
    overrides: dict[str, float] = field(default_factory=dict)

    def defaults(self) -> dict[str, float]:
        return {
            "prob_thresh": _STARDIST_DEFAULT_PROB_THRESH,
            "nms_thresh": _STARDIST_DEFAULT_NMS_THRESH,
            "cells_threshold_correction_factor": 1.0,
            "cells_regularization_factor": 0.05,
            "cells_distance_to_dilate": 10.0,
        }

    def parameters(self) -> dict[str, float]:
        merged = self.defaults()
        merged.update(self.overrides)
        return merged

    def run(self, nuclei_image: object, cell_image: object) -> SegmentationOutcome:
        stardist_segment = _require_stardist()
        params = self.parameters()
        array = np.asarray(nuclei_image)
        if array.ndim != _IMAGE_NDIM or array.size == 0:
            raise ValueError("StarDist needs a nonempty 2D nuclei image")
        if array.dtype.kind not in "buif" or not np.isfinite(array).all():
            raise ValueError("StarDist needs a finite real-valued nuclei image")
        rows, cols = array.shape
        normalized = _percentile_normalize(array)
        raw = stardist_segment(
            normalized,
            rows,
            cols,
            _stardist_model_bytes(),
            _STARDIST_N_RAYS,
            _STARDIST_GRID[0],
            _STARDIST_GRID[1],
            params["prob_thresh"],
            params["nms_thresh"],
            2,
        )
        nuclei_labels = raw["labels"].reshape(rows, cols).astype(np.uint32)
        secondary = identify_secondary_objects(
            cell_image,
            nuclei_labels,
            primary_labels_in=nuclei_labels,
            method="propagation",
            threshold_correction_factor=params["cells_threshold_correction_factor"],
            regularization_factor=params["cells_regularization_factor"],
            distance_to_dilate=params["cells_distance_to_dilate"],
        )
        tertiary = identify_tertiary_objects(
            nuclei_labels, secondary.labels, shrink_primary=False
        )
        stats = {
            "nuclei": _compartment_stats(nuclei_labels),
            "cells": _compartment_stats(secondary.labels),
            "cytoplasm": _compartment_stats(tertiary.labels),
        }
        return SegmentationOutcome(
            nuclei=nuclei_labels,
            cells=secondary.labels,
            cytoplasm=tertiary.labels,
            pipeline_name=self.name,
            parameters=params,
            stats=stats,
        )


# Classical propagation/subtraction knobs for InstanSeg's Cells and
# Cytoplasm compartments: InstanSeg itself only produces nuclei labels,
# so the downstream compartments reuse the classical kernels with the
# same frozen, non-searchable values StarDist's pipeline uses.
_INSTANSEG_CELLS_THRESHOLD_CORRECTION = 1.0
_INSTANSEG_CELLS_REGULARIZATION = 0.05
_INSTANSEG_CELLS_DISTANCE_TO_DILATE = 10.0


@dataclass(frozen=True)
class InstanSegPipeline:
    """Nuclei via the pretrained InstanSeg model; Cells/Cytoplasm stay classical.

    Requires the native extension to have been built with
    cp-anywhere's `instanseg-model` Cargo feature (off by default -- see
    the module docstring). Raises ``RuntimeError`` naming that gap if it
    was not, rather than silently falling back to the classical nuclei
    threshold.

    The parameter search space is intentionally empty: upstream
    instanseg/instanseg's released ``single_channel_nuclei`` graph pins
    its own postprocessing parameters (min_size, mask_threshold,
    seed_threshold, peak_distance, overlap_threshold, fg_threshold,
    window_size, cleanup_fragments -- frozen to the released model's
    own saved values in v0.1.2), and exposing any of them as tunables
    would break the oracle-verified parity proven in
    ``crates/cp_anywhere/tests/instanseg_parity.rs``. Declared gap: the
    upstream cells-and-nuclei model variant is not implemented; this
    pipeline always produces nuclei only, then grows Cells/Cytoplasm
    classically like every other pipeline here.
    """

    name: str = "instanseg"
    overrides: dict[str, float] = field(default_factory=dict)

    def defaults(self) -> dict[str, float]:
        # See the class docstring: empty parameter space by design.
        return {}

    def parameters(self) -> dict[str, float]:
        merged = self.defaults()
        merged.update(self.overrides)
        return merged

    def run(self, nuclei_image: object, cell_image: object) -> SegmentationOutcome:
        instanseg_segment = _require_instanseg()
        params = self.parameters()
        array = np.asarray(nuclei_image)
        if array.ndim != _IMAGE_NDIM or array.size == 0:
            raise ValueError("InstanSeg needs a nonempty 2D nuclei image")
        if array.dtype.kind not in "buif" or not np.isfinite(array).all():
            raise ValueError("InstanSeg needs a finite real-valued nuclei image")
        rows, cols = array.shape
        normalized = _instanseg_normalize(array)
        raw = instanseg_segment(
            normalized,
            rows,
            cols,
            _instanseg_model_bytes("instanseg_fcn.onnx", _INSTANSEG_FCN_SHA256),
            _instanseg_model_bytes(
                "instanseg_pixel_classifier.onnx", _INSTANSEG_CLASSIFIER_SHA256
            ),
        )
        nuclei_labels = raw["labels"].reshape(rows, cols).astype(np.uint32)
        secondary = identify_secondary_objects(
            cell_image,
            nuclei_labels,
            primary_labels_in=nuclei_labels,
            method="propagation",
            threshold_correction_factor=_INSTANSEG_CELLS_THRESHOLD_CORRECTION,
            regularization_factor=_INSTANSEG_CELLS_REGULARIZATION,
            distance_to_dilate=_INSTANSEG_CELLS_DISTANCE_TO_DILATE,
        )
        tertiary = identify_tertiary_objects(
            nuclei_labels, secondary.labels, shrink_primary=False
        )
        stats = {
            "nuclei": _compartment_stats(nuclei_labels),
            "cells": _compartment_stats(secondary.labels),
            "cytoplasm": _compartment_stats(tertiary.labels),
        }
        return SegmentationOutcome(
            nuclei=nuclei_labels,
            cells=secondary.labels,
            cytoplasm=tertiary.labels,
            pipeline_name=self.name,
            parameters=params,
            stats=stats,
        )


@dataclass(frozen=True)
class CellposePipeline:
    """Nuclei via the pretrained Cellpose model; Cells/Cytoplasm stay classical.

    Requires the native extension to have been built with
    cp-anywhere's `cellpose-model` Cargo feature (off by default -- see
    the module docstring). Raises ``RuntimeError`` naming that gap if it
    was not, rather than silently falling back to the classical nuclei
    threshold.

    The parameter search space is intentionally empty: the shipped ONNX
    is converted from the maintainers' `nucleitorch_0` CPnet weights, and
    the decode is transliterated from cellpose 3.1.1.1 with its upstream
    default parameters (cellprob_threshold 0, flow_threshold 0.4,
    min_size 15, max_size_fraction 0.4) frozen -- the oracle-verified
    parity proven in ``crates/cp_anywhere/tests/cellpose_parity.rs``
    holds for those values. Declared gap: the size-model rescale path
    (`diameter != diam_mean`) and flow-QC on knife-edge masks carry
    documented runtime-noise tolerances (see the NOTICE and the parity
    test); this pipeline always produces nuclei only, then grows
    Cells/Cytoplasm classically like every other pipeline here.
    """

    name: str = "cellpose"
    overrides: dict[str, float] = field(default_factory=dict)

    def defaults(self) -> dict[str, float]:
        # See the class docstring: empty parameter space by design.
        return {}

    def parameters(self) -> dict[str, float]:
        merged = self.defaults()
        merged.update(self.overrides)
        return merged

    def run(self, nuclei_image: object, cell_image: object) -> SegmentationOutcome:
        cellpose_segment = _require_cellpose()
        params = self.parameters()
        array = np.asarray(nuclei_image, dtype=np.float32)
        if array.ndim != _IMAGE_NDIM or array.size == 0:
            raise ValueError("Cellpose needs a nonempty 2D nuclei image")
        if not np.isfinite(array).all():
            raise ValueError("Cellpose needs a finite real-valued nuclei image")
        rows, cols = array.shape
        raw = cellpose_segment(array, rows, cols, _cellpose_model_bytes())
        nuclei_labels = raw["labels"].reshape(rows, cols).astype(np.uint32)
        secondary = identify_secondary_objects(
            cell_image,
            nuclei_labels,
            primary_labels_in=nuclei_labels,
            method="propagation",
            # Same classical growth recipe as every other pipeline here;
            # see _INSTANSEG_CELLS_* for the chosen values and why.
            threshold_correction_factor=_INSTANSEG_CELLS_THRESHOLD_CORRECTION,
            regularization_factor=_INSTANSEG_CELLS_REGULARIZATION,
            distance_to_dilate=_INSTANSEG_CELLS_DISTANCE_TO_DILATE,
        )
        tertiary = identify_tertiary_objects(
            nuclei_labels, secondary.labels, shrink_primary=False
        )
        stats = {
            "nuclei": _compartment_stats(nuclei_labels),
            "cells": _compartment_stats(secondary.labels),
            "cytoplasm": _compartment_stats(tertiary.labels),
        }
        return SegmentationOutcome(
            nuclei=nuclei_labels,
            cells=secondary.labels,
            cytoplasm=tertiary.labels,
            pipeline_name=self.name,
            parameters=params,
            stats=stats,
        )


@dataclass(frozen=True)
class SplineDistPipeline:
    """Nuclei via the pretrained SplineDist model; Cells/Cytoplasm stay classical.

    Requires the native extension to have been built with
    cp-anywhere's `splinedist-model` Cargo feature (off by default -- see
    the module docstring). Raises ``RuntimeError`` naming that gap if it
    was not, rather than silently falling back to the classical nuclei
    threshold.

    The parameter search space is intentionally empty: the shipped
    ``bbbc038_10`` model freezes its own decode thresholds
    (``prob`` 0.4775366187095642, ``nms`` 0.3 -- the model's own
    ``thresholds.json``, verified against the real `predict_instances`
    oracle they produced in ``crates/cp_anywhere/tests/splinedist_parity.rs``),
    and exposing them as tunables would break that oracle-verified
    parity. Declared gap: only the DSB2018 fluorescence-nuclei model is
    shipped; upstream's H&E ``conic`` model variants exist but are not
    implemented. This pipeline always produces nuclei only, then grows
    Cells/Cytoplasm classically like every other pipeline here.
    """

    name: str = "splinedist"
    overrides: dict[str, float] = field(default_factory=dict)

    def defaults(self) -> dict[str, float]:
        # See the class docstring: empty parameter space by design. The
        # shipped thresholds are constants inside the native decode.
        return {}

    def parameters(self) -> dict[str, float]:
        merged = self.defaults()
        merged.update(self.overrides)
        return merged

    def run(self, nuclei_image: object, cell_image: object) -> SegmentationOutcome:
        splinedist_segment = _require_splinedist()
        params = self.parameters()
        array = np.asarray(nuclei_image)
        if array.ndim != _IMAGE_NDIM or array.size == 0:
            raise ValueError("SplineDist needs a nonempty 2D nuclei image")
        if array.dtype.kind not in "buif" or not np.isfinite(array).all():
            raise ValueError("SplineDist needs a finite real-valued nuclei image")
        padded, rows, cols = _splinedist_normalize_and_pad(array)
        raw = splinedist_segment(
            padded,
            padded.shape[0],
            padded.shape[1],
            _splinedist_model_bytes("splinedist.onnx", _SPLINEDIST_MODEL_SHA256),
            _splinedist_model_bytes("phi_basis.npy", _SPLINEDIST_PHI_SHA256),
            real_rows=rows,
            real_cols=cols,
        )
        nuclei_labels = raw["labels"].reshape(rows, cols).astype(np.uint32)
        secondary = identify_secondary_objects(
            cell_image,
            nuclei_labels,
            primary_labels_in=nuclei_labels,
            method="propagation",
            threshold_correction_factor=_INSTANSEG_CELLS_THRESHOLD_CORRECTION,
            regularization_factor=_INSTANSEG_CELLS_REGULARIZATION,
            distance_to_dilate=_INSTANSEG_CELLS_DISTANCE_TO_DILATE,
        )
        tertiary = identify_tertiary_objects(
            nuclei_labels, secondary.labels, shrink_primary=False
        )
        stats = {
            "nuclei": _compartment_stats(nuclei_labels),
            "cells": _compartment_stats(secondary.labels),
            "cytoplasm": _compartment_stats(tertiary.labels),
        }
        return SegmentationOutcome(
            nuclei=nuclei_labels,
            cells=secondary.labels,
            cytoplasm=tertiary.labels,
            pipeline_name=self.name,
            parameters=params,
            stats=stats,
        )


_PIPELINE_FACTORIES = {
    "classical": ClassicalPipeline,
    "classical_staining": StainingAwarePipeline,
    "stardist": StarDistPipeline,
    "instanseg": InstanSegPipeline,
    "cellpose": CellposePipeline,
    "splinedist": SplineDistPipeline,
}
_PARAMETER_SPACES: dict[str, ParameterSpace] = {
    "classical": CLASSICAL_PARAMETER_SPACE,
    "classical_staining": CLASSICAL_PARAMETER_SPACE,
    # StarDist's architecture/weights are fixed (pretrained); only its two
    # decision thresholds are tunable, within a narrow band around the
    # model's own calibrated defaults ("sensible,
    # method-specific ranges").
    "stardist": {
        "prob_thresh": (0.3, 0.7),
        "nms_thresh": (0.1, 0.5),
    },
    # InstanSeg's released single_channel_nuclei graph freezes every
    # upstream postprocessing parameter (min_size, mask_threshold,
    # seed_threshold, peak_distance, overlap_threshold, fg_threshold,
    # window_size, cleanup_fragments) to the model's own saved v0.1.2
    # values, so this search space is empty by design -- see
    # InstanSegPipeline's docstring for the honest why.
    "instanseg": {},
    # SplineDist's shipped model freezes its own decode thresholds
    # (prob 0.4775366187095642, nms 0.3 -- the model's own
    # thresholds.json, verified against the real predict_instances
    # oracle they produced), so this search space is empty by design --
    # see SplineDistPipeline's docstring for the honest why.
    "splinedist": {},
    # Cellpose's shipped ONNX freezes the upstream decode defaults
    # (cellprob_threshold, flow_threshold, min_size, max_size_fraction),
    # so this search space is empty by design -- see CellposePipeline's
    # docstring for the honest why.
    "cellpose": {},
}


def _hard_constraint_failures(
    outcome: SegmentationOutcome,
    typical_diameter_px: float | None = None,
    *,
    cells_discard_edge: bool = False,
) -> list[str]:
    """Plan section 5.4: invalid labels, broken parent-child, unreasonable coverage.

    With ``typical_diameter_px`` (the estimated nucleus size for this image) a
    median object far below it means each nucleus was cut into pieces, and far
    above it means neighbors were merged. Both pass every other check.
    """
    failures = []
    if outcome.stats["nuclei"]["object_count"] == 0:
        failures.append("no nuclei detected")
    elif typical_diameter_px:
        median_area = outcome.stats["nuclei"]["median_area"]
        median_diameter = 2 * math.sqrt(median_area / math.pi)
        ratio = median_diameter / typical_diameter_px
        detail = (
            f"median object diameter {median_diameter:.1f} px is {ratio:.0%} of "
            f"the estimated nucleus size ({typical_diameter_px:.1f} px)"
        )
        if ratio < _FRAGMENT_RATIO:
            failures.append(f"nuclei look like fragments: {detail}")
        elif ratio > _MERGED_RATIO:
            failures.append(f"nuclei look merged: {detail}")
    # A degenerate threshold (no background left before declumping) makes
    # every later count/size/coverage statistic plausible-looking but
    # structurally meaningless -- watershed conserves pixel count, so
    # area-based checks alone can never catch it. This is the
    # root-cause signal, not an invented cutoff.
    fraction = outcome.stats["nuclei"].get("pre_declump_foreground_fraction")
    if fraction is not None and fraction >= 1.0:
        failures.append(
            "nuclei threshold left no background (every pixel is foreground "
            "before declumping; the resulting split is meaningless fragments "
            "of one blob)"
        )
    coverage = outcome.stats["cells"]["coverage_fraction"]
    if coverage == 0.0:
        failures.append("whole-cell mask is empty")
    elif coverage > _MAX_CELL_COVERAGE:
        failures.append("whole-cell mask covers nearly the entire image")
    nucleus_ids = set(np.unique(outcome.nuclei).tolist()) - {0}
    cell_ids = set(np.unique(outcome.cells).tolist()) - {0}
    if not cells_discard_edge and not nucleus_ids <= cell_ids:
        failures.append("a nucleus has no matching cell (broken parent-child link)")
    return failures


def _seed_words(seed: int) -> list[int]:
    """Return an integer's magnitude in little-endian 32-bit words."""
    magnitude = abs(int(seed))
    return [
        (magnitude >> shift) & 0xFFFF_FFFF
        for shift in range(0, magnitude.bit_length(), 32)
    ]


def _sample_parameters(seed: int, space: ParameterSpace) -> dict[str, Parameter]:
    sampled: dict[str, Parameter] = json.loads(
        _native.sample_parameters(json.dumps(dict(space)), _seed_words(seed))
    )
    return sampled


def _make_pipeline(
    name: str,
    overrides: Mapping[str, Parameter],
    policy: ObjectPolicy,
    cppipe: CppipeSeed | None = None,
) -> (
    ClassicalPipeline
    | StarDistPipeline
    | InstanSegPipeline
    | CellposePipeline
    | SplineDistPipeline
):
    if name in _CLASSICAL_NAMES:
        factory = (
            StainingAwarePipeline if name == "classical_staining" else ClassicalPipeline
        )
        return factory(name=name, overrides=overrides, policy=policy, cppipe=cppipe)
    return _PIPELINE_FACTORIES[name](
        name=name,
        overrides={key: float(value) for key, value in overrides.items()},
    )


@dataclass(frozen=True)
class EvaluationRow:
    """One candidate-pipeline run against one image in one selection phase."""

    image_id: str
    phase: str
    pipeline_name: str
    runtime_seconds: float
    failures: list[str]


@dataclass(frozen=True)
class _TrialEvidence:
    pipeline: str
    phase: str
    index: int
    parameters: Mapping[str, Parameter]
    score: float | None
    passed: int
    failures: Mapping[str, list[str]]


@dataclass
class _Trial:
    parameters: Mapping[str, Parameter]
    score: float
    outcomes: dict[str, SegmentationOutcome]
    failures: dict[str, list[str]]
    reference_scores: dict[str, float] = field(default_factory=dict)


def _size_aware_count(labels: np.ndarray, typical_diameter_px: float) -> float:
    """Plausible objects, discounted by how many objects are not plausible.

    ``plausible**2 / total``: whole nuclei count in full, and every fragment
    or merged blob lowers the result. A plain count of plausible objects
    would let a run with 7 whole nuclei and 55 fragments tie with a clean one.
    """
    _, areas = np.unique(labels[labels > 0], return_counts=True)
    if areas.size == 0:
        return 0.0
    diameters = 2 * np.sqrt(areas / math.pi)
    low, high = _PLAUSIBLE_RATIO
    plausible = np.sum(
        (diameters >= low * typical_diameter_px)
        & (diameters <= high * typical_diameter_px)
    )
    return float(plausible**2 / areas.size)


def _score_trial(
    outcomes: Mapping[str, SegmentationOutcome],
    diameters: Mapping[str, float] | None = None,
) -> float:
    """Higher is better: more detected objects, less degenerate coverage.

    With ``diameters`` (the estimated nucleus size per image) only objects of
    a plausible size count, and fragments and merged blobs lower the score
    (see ``_size_aware_count``), so cutting nuclei into pieces no longer
    raises it. A simple, documented ranking, not a literature-backed
    composite score.
    """
    counts = [
        _size_aware_count(o.nuclei, diameters[image_id])
        if diameters and diameters.get(image_id)
        else o.stats["nuclei"]["object_count"]
        for image_id, o in outcomes.items()
    ]
    coverage = [o.stats["cells"]["coverage_fraction"] for o in outcomes.values()]
    if not counts:
        return float("-inf")
    balance = 1.0 - abs(0.5 - (sum(coverage) / len(coverage)))
    return float(sum(counts) / len(counts)) * balance


def _split_tuning_validation(
    image_ids: Sequence[str],
    acquisition_groups: Mapping[str, str] | None,
) -> tuple[list[str], list[str]]:
    """Split accepted images into tuning and held-out sets.

    Disjointedness is enforced at the acquisition-group level: every image
    sharing a group with a tuning image is kept out of held-out evidence,
    so plate-to-plate drift cannot leak between selection and validation.
    Without group metadata the split alternates the sorted image IDs,
    which guarantees only image-level disjointedness.
    """
    if acquisition_groups:
        group_of = {
            image_id: acquisition_groups.get(image_id, image_id)
            for image_id in image_ids
        }
        tuning_groups = sorted(set(group_of.values()))[::2]
        tuning = sorted(
            image_id for image_id in image_ids if group_of[image_id] in tuning_groups
        )
        validation = sorted(
            image_id
            for image_id in image_ids
            if group_of[image_id] not in tuning_groups
        )
    else:
        ordered = sorted(image_ids)
        tuning = ordered[::2]
        validation = ordered[1::2]
    return tuning, validation


def _run_pipeline_on_sample(  # noqa: PLR0913
    pipeline: ClassicalPipeline
    | StarDistPipeline
    | InstanSegPipeline
    | CellposePipeline
    | SplineDistPipeline,
    sample: Mapping[str, tuple[object, object]],
    *,
    phase: str,
    rows: list[EvaluationRow],
    max_field_seconds: float | None = None,
    diameters: Mapping[str, float] | None = None,
    primary_results: Mapping[str, SegmentationResult] | None = None,
    fit_reference: bool = False,
    diagnostics: dict[str, Mapping[str, Mapping[str, float]]] | None = None,
) -> tuple[dict[str, SegmentationOutcome], dict[str, list[str]]]:
    """Run one configuration over a sample, timing each image.

    Every run appends one ``EvaluationRow`` per image -- including images
    that fail a hard constraint or the optional ``max_field_seconds``
    runtime bound.
    """
    outcomes: dict[str, SegmentationOutcome] = {}
    failures: dict[str, list[str]] = {}
    for image_id, (nuclei_image, cell_image) in sample.items():
        started = time.perf_counter()
        typical = diameters.get(image_id) if diameters else None
        image_pipeline = (
            replace(pipeline, typical_diameter_px=typical)
            if typical and isinstance(pipeline, ClassicalPipeline)
            else pipeline
        )
        if primary_results is not None and isinstance(
            image_pipeline, ClassicalPipeline
        ):
            outcome = image_pipeline.run_from_nuclei(
                primary_results[image_id], cell_image
            )
        else:
            outcome = image_pipeline.run(nuclei_image, cell_image)
        # Per-object shape statistics ride along with every candidate's
        # stats (for all pipelines, on their own nuclei labels): a
        # diagnostic for auto-selection logic that wants to penalize
        # scattered irregular slivers, with no built-in cutoff.
        outcome.stats["nuclei_shape"] = object_shape_summary(outcome.nuclei)
        runtime_seconds = time.perf_counter() - started
        problems = (
            []
            if fit_reference
            else _hard_constraint_failures(
                outcome,
                typical,
                cells_discard_edge=(
                    isinstance(image_pipeline, ClassicalPipeline)
                    and image_pipeline.policy.cells_discard_edge
                ),
            )
        )
        if max_field_seconds is not None and runtime_seconds > max_field_seconds:
            problems = [
                *problems,
                "runtime limit exceeded: "
                f"{runtime_seconds:.3g}s ran against the "
                f"{max_field_seconds:.3g}s maximum",
            ]
        rows.append(
            EvaluationRow(
                image_id=image_id,
                phase=phase,
                pipeline_name=outcome.pipeline_name,
                runtime_seconds=runtime_seconds,
                failures=problems,
            )
        )
        if diagnostics is not None:
            diagnostics[image_id] = outcome.stats
        if problems:
            failures[image_id] = problems
            continue
        outcomes[image_id] = outcome
    return outcomes, failures


def _search_space(
    name: str, diameters: Mapping[str, float] | None, cppipe: CppipeSeed | None = None
) -> ParameterSpace:
    space = (
        CLASSICAL_SIZED_PARAMETER_SPACE
        if name in _CLASSICAL_NAMES and diameters
        else _PARAMETER_SPACES[name]
    )
    if cppipe is not None:
        space = {
            key: value for key, value in space.items() if key != "nuclei_min_diameter"
        }
        if cppipe.primary.get("threshold_scope") == "adaptive":
            space.pop("nuclei_threshold", None)
        if "threshold" not in cppipe.secondary:
            # Distance-N does not use a threshold; do not invent inactive settings.
            for key in (
                "cells_method",
                "cells_log_transform",
                "cells_threshold_correction_factor",
                "cells_regularization_factor",
            ):
                space.pop(key, None)
        bounds = cppipe.primary.get("threshold_range")
        if isinstance(bounds, tuple):
            _, high = bounds
            space["nuclei_threshold_range_min"] = (0.0, min(float(high), 0.05))
        return space
    if name == "classical_staining":
        # An absolute intensity floor can erase dim fields wholesale.
        return {k: v for k, v in space.items() if k != "nuclei_threshold_range_min"}
    return space


ReferenceLabels = Mapping[str, Mapping[str, ArrayLike]]


def _reference_scores(
    outcomes: Mapping[str, SegmentationOutcome], reference: ReferenceLabels
) -> dict[str, float]:
    return {
        "nuclei_f1": float(
            np.mean(
                [
                    instance_f1(o.nuclei, reference[i]["nuclei"])
                    for i, o in outcomes.items()
                ]
            )
        ),
        "cells_dice": float(
            np.mean(
                [
                    foreground_dice(o.cells, reference[i]["cells"])
                    for i, o in outcomes.items()
                ]
            )
        ),
    }


def _validate_reference(
    sample: Mapping[str, tuple[object, object]], reference: ReferenceLabels
) -> None:
    for image_id, images in sample.items():
        for role, image in zip(("nuclei", "cells"), images, strict=True):
            if image_id not in reference or role not in reference[image_id]:
                raise ValueError(f"missing {role} reference labels for {image_id!r}")
            labels = np.asarray(reference[image_id][role])
            if (
                labels.ndim != _IMAGE_NDIM
                or labels.shape != np.asarray(image).shape
                or labels.dtype.kind not in "iu"
                or np.any(labels < 0)
            ):
                raise ValueError(
                    f"reference {role} labels for {image_id!r} must be "
                    "matching 2D nonnegative integers"
                )


@dataclass
class _ReferenceSearch:
    name: str
    sample: Mapping[str, tuple[object, object]]
    reference: ReferenceLabels
    rows: list[EvaluationRow]
    diameters: Mapping[str, float] | None
    policy: ObjectPolicy
    max_field_seconds: float | None
    cppipe: CppipeSeed | None = None

    def _primary(
        self, overrides: Mapping[str, Parameter]
    ) -> dict[str, SegmentationResult]:
        pipeline = _make_pipeline(self.name, overrides, self.policy, self.cppipe)
        assert isinstance(pipeline, ClassicalPipeline)
        results = {}
        for image_id, (image, _) in self.sample.items():
            started = time.perf_counter()
            typical = self.diameters.get(image_id) if self.diameters else None
            primary = replace(pipeline, typical_diameter_px=typical).run_nuclei(image)
            elapsed = time.perf_counter() - started
            failures = []
            if self.max_field_seconds is not None and elapsed > self.max_field_seconds:
                failures.append("runtime limit exceeded during nuclei tuning")
            else:
                results[image_id] = primary
            self.rows.append(
                EvaluationRow(image_id, "nuclei_tuning", self.name, elapsed, failures)
            )
        return results

    def tune(
        self, trials: int, seed: int, evidence: list[_TrialEvidence]
    ) -> _Trial | None:
        space = _search_space(self.name, self.diameters, self.cppipe)
        nuclei_space = {
            key: value for key, value in space.items() if key.startswith("nuclei_")
        }
        cells_space = {
            key: value for key, value in space.items() if key.startswith("cells_")
        }
        best_nuclei: dict[str, SegmentationResult] = {}
        nuclei_settings: dict[str, Parameter] = {}
        best_f1 = -1.0
        for index in range(trials):
            overrides = _sample_parameters(seed + index, nuclei_space) if index else {}
            start = len(self.rows)
            primaries = self._primary(overrides)
            if len(primaries) != len(self.sample) or not primaries:
                failures = {
                    row.image_id: row.failures
                    for row in self.rows[start:]
                    if row.failures
                }
                evidence.append(
                    _TrialEvidence(
                        self.name,
                        "nuclei_tuning",
                        index,
                        overrides,
                        None,
                        len(primaries),
                        failures,
                    )
                )
                continue
            f1 = float(
                np.mean(
                    [
                        instance_f1(primary.labels, self.reference[i]["nuclei"])
                        for i, primary in primaries.items()
                    ]
                )
            )
            evidence.append(
                _TrialEvidence(
                    self.name, "nuclei_tuning", index, overrides, f1, len(primaries), {}
                )
            )
            if f1 > best_f1:
                best_f1, nuclei_settings, best_nuclei = f1, overrides, primaries
        if not best_nuclei:
            return None
        best: _Trial | None = None
        base_method = (
            self.cppipe.secondary["method"]
            if self.cppipe is not None
            else "propagation"
        )
        other_methods = tuple(
            method
            for method in cells_space.get("cells_method", ())
            if method != base_method
        )
        for index in range(trials):
            # Compare the cell methods at the same settings before random
            # tuning. Otherwise a short search can miss a method entirely.
            if index == 0:
                overrides = {}
            elif index <= len(other_methods):
                overrides = {"cells_method": other_methods[index - 1]}
            else:
                overrides = _sample_parameters(seed + index, cells_space)
            pipeline = _make_pipeline(
                self.name, {**nuclei_settings, **overrides}, self.policy, self.cppipe
            )
            outcomes, failures = _run_pipeline_on_sample(
                pipeline,
                self.sample,
                phase="cells_tuning",
                rows=self.rows,
                max_field_seconds=self.max_field_seconds,
                diameters=self.diameters,
                primary_results=best_nuclei,
                fit_reference=True,
            )
            parameters = pipeline.parameters()
            if failures or not outcomes:
                evidence.append(
                    _TrialEvidence(
                        self.name,
                        "cells_tuning",
                        index,
                        parameters,
                        None,
                        len(outcomes),
                        failures,
                    )
                )
                continue
            dice = float(
                np.mean(
                    [
                        foreground_dice(o.cells, self.reference[i]["cells"])
                        for i, o in outcomes.items()
                    ]
                )
            )
            evidence.append(
                _TrialEvidence(
                    self.name,
                    "cells_tuning",
                    index,
                    parameters,
                    dice,
                    len(outcomes),
                    {},
                )
            )
            if best is None or dice > best.score:
                best = _Trial(
                    parameters,
                    dice,
                    outcomes,
                    failures,
                    {"nuclei_f1": best_f1, "cells_dice": dice},
                )
        return best


def _search_pipeline(  # noqa: PLR0913
    name: str,
    sample: Mapping[str, tuple[object, object]],
    *,
    trials: int,
    seed: int,
    phase: str,
    rows: list[EvaluationRow],
    evidence: list[_TrialEvidence],
    max_field_seconds: float | None = None,
    diameters: Mapping[str, float] | None = None,
    policy: ObjectPolicy = ObjectPolicy(),
    cppipe: CppipeSeed | None = None,
) -> _Trial | None:
    """Stage 2: a bounded, reproducible random search over one pipeline."""
    best: _Trial | None = None
    space = _search_space(name, diameters, cppipe)
    for trial_index in range(trials):
        # Score the default staining-aware configuration before tuning it,
        # as with StarDist. InstanSeg and SplineDist have no tunables.
        overrides = (
            {}
            if trial_index == 0
            and (
                cppipe is not None
                or name in ("classical_staining", "stardist", "instanseg", "splinedist")
            )
            else _sample_parameters(seed + trial_index, space)
        )
        pipeline = _make_pipeline(name, overrides, policy, cppipe)
        outcomes, failures = _run_pipeline_on_sample(
            pipeline,
            sample,
            phase=phase,
            rows=rows,
            max_field_seconds=max_field_seconds,
            diameters=diameters,
        )
        score = _score_trial(outcomes, diameters) if outcomes else None
        parameters = pipeline.parameters()
        evidence.append(
            _TrialEvidence(
                name, phase, trial_index, parameters, score, len(outcomes), failures
            )
        )
        if score is None:
            continue
        trial = _Trial(parameters, score, outcomes, failures)
        if best is None or trial.score > best.score:
            best = trial
    return best


def compare_cell_methods(  # noqa: PLR0913
    pipeline: ClassicalPipeline,
    images: Mapping[str, Mapping[str, object]],
    *,
    channels: Mapping[str, str],
    diameters: Mapping[str, float | None] | None = None,
    reference: Mapping[str, Mapping[str, ArrayLike]] | None = None,
    methods: Sequence[str] | None = None,
    log_transforms: Sequence[bool] = (False, True),
    baseline: tuple[str, bool] | None = None,
    crowded_spacing: float = 3.0,
    settings: Sequence[Mapping[str, Parameter]] = (),
    nuclei: Mapping[str, ArrayLike] | None = None,
) -> CellComparison:
    """Opt-in: compare whole-cell methods on the same nuclei, then judge them.

    Nuclei are segmented once per field with ``pipeline`` and held fixed, unless
    ``nuclei`` gives known labels per field, which are then used as given. Each
    whole-cell method runs on those nuclei, with and without the log transform,
    so you can see how much each contributes. The pipeline's ``policy`` is the
    explicit border rule for every candidate. The result ranks the candidates
    with the search's current score and with boundary checks that treat
    isolated and touching cells separately. With ``reference`` (cell labels
    per field, as ``{field: {"cells": labels}}``) it also reports Dice, F1,
    splits and merges.

    ``baseline`` is the ``(method, log_transform)`` to keep unless the evidence
    is clear. By default it is the pipeline's own setting. A candidate is never
    adopted on its own: a gain in one class of cells with a loss in the other
    is marked ``review``, and classes with too few cells are not judged. The
    checks are unvalidated, so confirm them against hand-reviewed fields.
    ``crowded_spacing`` sets how close two nuclei must be, in median nuclear
    diameters, for their cells to count as touching in the checks. ``settings``
    adds candidates beyond the method grid: each is a dict of the pipeline's
    ``cells_*`` overrides, such as ``{"cells_method": "propagation",
    "cells_regularization_factor": 0.1}``.
    """
    known = {image_id: d for image_id, d in (diameters or {}).items() if d}
    return compare(
        pipeline,
        images,
        channels=channels,
        methods=tuple(methods or map(str, CLASSICAL_PARAMETER_SPACE["cells_method"])),
        log_transforms=tuple(log_transforms),
        baseline=baseline,
        diameters=diameters,
        reference=reference,
        crowded_spacing=crowded_spacing,
        settings=settings,
        nuclei=nuclei,
        score_current=lambda outcomes: _score_trial(outcomes, known or None),
    )


@dataclass
class ReviewState:
    """Stage 4's human-judgment provenance."""

    review_mode: str
    status: str
    decisions: list[dict[str, object]] = field(default_factory=list)

    def _record(self, action: str, **fields: object) -> None:
        if self.review_mode == "disabled":
            raise ValueError("review controls are disabled for this run")
        self.decisions.append(
            {
                "action": action,
                "timestamp": datetime.now(UTC).isoformat(),
                **fields,
            }
        )
        if action in ("accept", "override"):
            self.status = "accepted"
        elif action == "reject":
            self.status = "rejected"

    def accept(self, *, reviewer: str | None = None, reason: str = "") -> None:
        self._record("accept", reviewer=reviewer, reason=reason)

    def override(
        self, *, selected: str, reviewer: str | None = None, reason: str = ""
    ) -> None:
        self._record("override", selected=selected, reviewer=reviewer, reason=reason)

    def reject(self, *, reviewer: str | None = None, reason: str = "") -> None:
        self._record("reject", reviewer=reviewer, reason=reason)

    def to_dict(self) -> dict[str, object]:
        return {
            "review_mode": self.review_mode,
            "status": self.status,
            "decisions": self.decisions,
        }


@dataclass
class AutoSegmentResult:
    """Everything Stage 0-2 produced, plus Stage 3/4 entry points."""

    status: str
    stage0: QualityGateResult
    selected_pipeline_name: str | None
    selected_parameters: Mapping[str, Parameter] | None
    candidates: dict[str, _Trial]
    channels: dict[str, str]
    seed: int
    review: ReviewState
    cp_anywhere_version: str = field(default_factory=_cp_anywhere_version)
    evaluations: list[EvaluationRow] = field(default_factory=list)
    tuning_ids: tuple[str, ...] = ()
    validation_ids: tuple[str, ...] = ()
    policy: ObjectPolicy = field(default_factory=ObjectPolicy)
    reference_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    cppipe: CppipeSeed | None = field(default=None, repr=False)
    size: SizeEvidence = field(default_factory=lambda: SizeEvidence("off"))
    """Where the object size came from and what it was."""
    acquisition_groups: dict[str, str] = field(default_factory=dict)
    trial_evidence: list[_TrialEvidence] = field(default_factory=list, repr=False)
    fit_reference: bool = False
    held_out_stats: dict[str, Mapping[str, Mapping[str, float]]] = field(
        default_factory=dict, repr=False
    )
    held_out_agreement: dict[str, dict[str, float]] = field(default_factory=dict)

    def _diameter_for(
        self,
        image_id: str,
        pixel_size_um: float | Mapping[str, float] | None,
    ) -> float | None:
        """The typical nucleus diameter, in pixels, for one image to segment."""
        size = self.size
        if size.source in ("off", "none"):
            return None
        if size.typical_diameter_um is None:
            return size.pooled_diameter_px
        given = (
            pixel_size_um.get(image_id)
            if isinstance(pixel_size_um, Mapping)
            else pixel_size_um
        )
        pixel = given or size.pixel_size_um.get(image_id)
        if not pixel:
            raise ValueError(
                "the object size is stored in micrometers; pass pixel_size_um "
                f"for image {image_id!r}"
            )
        return size.typical_diameter_um / pixel

    def segment(
        self,
        images: Mapping[str, Mapping[str, object]],
        *,
        pixel_size_um: float | Mapping[str, float] | None = None,
    ) -> dict[str, SegmentationOutcome]:
        """Stage 3: apply the selected configuration to (possibly new) images.

        When the object size was found in micrometers, give the new images'
        ``pixel_size_um`` (one number, or a mapping by image ID) unless they
        were part of the search.
        """
        if self.selected_pipeline_name is None or self.selected_parameters is None:
            raise ValueError("no pipeline was selected; status is review_required")
        diameters = {
            image_id: self._diameter_for(image_id, pixel_size_um) for image_id in images
        }
        return self._segment_with(
            self.selected_pipeline_name, self.selected_parameters, images, diameters
        )

    def _segment_with(
        self,
        name: str,
        parameters: Mapping[str, Parameter],
        images: Mapping[str, Mapping[str, object]],
        diameters: Mapping[str, float | None],
    ) -> dict[str, SegmentationOutcome]:
        """Run any tested configuration with this result's channels and policy."""
        pipeline = _make_pipeline(name, parameters, self.policy, self.cppipe)
        results = {}
        for image_id, channels in images.items():
            nuclei_image = channels[self.channels["nuclei"]]
            cell_image = channels[self.channels["cells"]]
            diameter = diameters[image_id]
            image_pipeline = (
                replace(pipeline, typical_diameter_px=diameter)
                if diameter and isinstance(pipeline, ClassicalPipeline)
                else pipeline
            )
            results[image_id] = image_pipeline.run(nuclei_image, cell_image)
        return results

    def compare_cell_methods(  # noqa: PLR0913
        self,
        images: Mapping[str, Mapping[str, object]],
        *,
        pixel_size_um: float | Mapping[str, float] | None = None,
        reference: Mapping[str, Mapping[str, ArrayLike]] | None = None,
        methods: Sequence[str] | None = None,
        log_transforms: Sequence[bool] = (False, True),
        crowded_spacing: float = 3.0,
        settings: Sequence[Mapping[str, Parameter]] = (),
        nuclei: Mapping[str, ArrayLike] | None = None,
    ) -> CellComparison:
        """Opt-in: compare whole-cell methods on this result's fixed nuclei.

        The nuclei and the other cell settings come from the selected
        configuration. The baseline is where the search started: the seed
        pipeline's method, or ``propagation`` with the log transform.
        See :func:`compare_cell_methods`.
        """
        if self.selected_pipeline_name not in _CLASSICAL_NAMES:
            raise ValueError("only the classical pipelines have a whole-cell step")
        pipeline = _make_pipeline(
            self.selected_pipeline_name,
            self.selected_parameters or {},
            self.policy,
            self.cppipe,
        )
        assert isinstance(pipeline, ClassicalPipeline)
        start = (
            (
                str(self.cppipe.secondary["method"]),
                bool(self.cppipe.secondary.get("log_transform", False)),
            )
            if self.cppipe is not None
            else (
                str(pipeline.defaults()["cells_method"]),
                bool(pipeline.defaults()["cells_log_transform"]),
            )
        )
        return compare_cell_methods(
            pipeline,
            images,
            channels=self.channels,
            diameters={i: self._diameter_for(i, pixel_size_um) for i in images},
            reference=reference,
            methods=methods,
            log_transforms=log_transforms,
            baseline=start,
            crowded_spacing=crowded_spacing,
            settings=settings,
            nuclei=nuclei,
        )

    def capability_ladder(  # noqa: PLR0913
        self,
        images: Mapping[str, Mapping[str, object]],
        reference: ReferenceLabels,
        *,
        nuclei_size_range_px: tuple[float, float],
        threshold_overrides: Mapping[str, Parameter],
        nuclei_exclude_border: bool = True,
        cells_discard_edge: bool = True,
        pixel_size_um: float | Mapping[str, float] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Measure cumulative changes against labels, without refitting."""
        if (
            self.selected_pipeline_name not in _CLASSICAL_NAMES
            or self.cppipe is not None
        ):
            raise ValueError("capability_ladder needs an unseeded classical selection")
        if not images or self.selected_parameters is None:
            raise ValueError("capability_ladder needs images and selected settings")
        sample = {
            image_id: (
                channels[self.channels["nuclei"]],
                channels[self.channels["cells"]],
            )
            for image_id, channels in images.items()
        }
        _validate_reference(sample, reference)
        if not set(threshold_overrides) <= {
            "nuclei_threshold",
            "nuclei_threshold_correction_factor",
            "nuclei_threshold_range_min",
            "cells_log_transform",
            "cells_threshold_correction_factor",
        }:
            raise ValueError("threshold_overrides must contain only threshold settings")
        border = replace(
            self.policy,
            nuclei_exclude_border=nuclei_exclude_border,
            cells_discard_edge=cells_discard_edge,
        )
        size = replace(border, nuclei_size_range_px=nuclei_size_range_px)
        stages = {
            "autoseg": self,
            "border": replace(self, policy=border),
            "size": replace(self, policy=size),
            "threshold": replace(
                self,
                policy=size,
                selected_parameters={**self.selected_parameters, **threshold_overrides},
            ),
        }
        return {
            stage: _reference_scores(
                result.segment(images, pixel_size_um=pixel_size_um), reference
            )
            for stage, result in stages.items()
        }

    def write_cppipe(self, path: str | Path) -> None:
        """Write the selected Identify settings into a copy of the seed pipeline."""
        if self.cppipe is None or self.selected_parameters is None:
            raise ValueError("write_cppipe requires a selected result from seed_cppipe")
        pipeline = ClassicalPipeline(
            overrides=self.selected_parameters, cppipe=self.cppipe
        )
        primary, secondary = pipeline.seeded_settings()
        write_cppipe(path, self.cppipe, primary, secondary)

    def save(self, path: str | Path) -> None:
        """``segmentation-config.json``: selected pipeline, settings, provenance."""
        payload = {
            "cp_anywhere_version": self.cp_anywhere_version,
            "status": self.status,
            "selected_pipeline": self.selected_pipeline_name,
            "parameters": self.selected_parameters,
            "channels": self.channels,
            "seed": self.seed,
            "stage0_accepted": list(self.stage0.accepted),
            "stage0_rejected": list(self.stage0.rejected),
            "stage0_review": list(self.stage0.review),
            "size": self.size.to_dict(),
            "reference_scores": self.reference_scores,
            "object_policy": {
                "nuclei_exclude_border": self.policy.nuclei_exclude_border,
                "cells_discard_edge": self.policy.cells_discard_edge,
                "nuclei_size_range_px": self.policy.nuclei_size_range_px,
            },
        }
        if self.cppipe is not None and self.selected_parameters is not None:
            pipeline = ClassicalPipeline(
                overrides=self.selected_parameters, cppipe=self.cppipe
            )
            primary, secondary = pipeline.seeded_settings()
            payload["cppipe_settings"] = {
                "primary": primary,
                "secondary": secondary,
                "shrink_primary": self.cppipe.shrink_primary,
            }
        if self.selected_pipeline_name == "stardist":
            payload["model"] = {
                "name": _STARDIST_MODEL_NAME,
                "sha256": _STARDIST_MODEL_SHA256,
            }
        if self.selected_pipeline_name == "instanseg":
            payload["model"] = {
                "name": _INSTANSEG_MODEL_NAME,
                "sha256": _INSTANSEG_FCN_SHA256,
                "torchscript_sha256": _INSTANSEG_TORCHSCRIPT_SHA256,
                "source_url": _INSTANSEG_SOURCE_URL,
            }
        if self.selected_pipeline_name == "splinedist":
            payload["model"] = {
                "name": _SPLINEDIST_MODEL_NAME,
                "sha256": _SPLINEDIST_MODEL_SHA256,
                "weights_sha256": _SPLINEDIST_WEIGHTS_SHA256,
                "source_url": _SPLINEDIST_SOURCE_URL,
            }
        if self.selected_pipeline_name == "cellpose":
            payload["model"] = {
                "name": _CELLPOSE_MODEL_NAME,
                "sha256": _CELLPOSE_ONNX_SHA256,
                "weights_sha256": _CELLPOSE_WEIGHTS_SHA256,
                "source_url": _CELLPOSE_SOURCE_URL,
            }
        Path(path).write_text(json.dumps(payload, indent=2))

    def save_review(self, path: str | Path) -> None:
        """``review.json``: review mode, status, decisions, audit trail."""
        Path(path).write_text(json.dumps(self.review.to_dict(), indent=2))

    def report(
        self,
        path: str | Path,
        images: Mapping[str, Mapping[str, object]] | None = None,
        *,
        pixel_size_um: float | Mapping[str, float] | None = None,
        fields: Sequence[str] | None = None,
        max_fields: int = 6,
    ) -> None:
        """Write a review report (.md or .txt), or the legacy HTML report.

        A ``.md`` report leads with overlay pictures when you pass the same
        ``images`` you gave to :func:`auto`. The pictures go in a
        ``<name>_overlays`` folder beside the report. They show the raw crop,
        then the recommended settings, the baseline, an alternative and the
        lowest-scoring trial on the same fields. ``fields`` picks fields by
        ID. Otherwise up to ``max_fields`` are chosen: those that failed a
        check, then typical, most-crowded and sparsest fields for each plate.
        A ``.txt`` report has no pictures. Give ``pixel_size_um`` when the
        search stored the object size in micrometers.
        """
        target = Path(path)
        if target.suffix.lower() not in {".md", ".txt"}:
            target.write_text(_render_report(self), encoding="utf-8")
            return
        seeded_settings = None
        if self.cppipe is not None and self.selected_parameters is not None:
            seeded_settings = ClassicalPipeline(
                overrides=self.selected_parameters, cppipe=self.cppipe
            ).seeded_settings()
        note = (
            "Overlays were not written. To see the segmentations beside the raw "
            "images, write a `.md` report and pass `images=` (the mapping you gave "
            "to `auto`)."
        )
        gallery = None
        if images is not None and target.suffix.lower() == ".md":
            gallery = self._review_gallery(
                target, images, pixel_size_um, fields, max_fields
            )
            note = "No configuration was selected, so there is nothing to draw."
        elif images is not None:
            note = "Overlays are written only for `.md` reports."
        text = render_decision_report(
            self, seeded_settings=seeded_settings, gallery=gallery, overlay_note=note
        )
        target.write_text(text, encoding="utf-8")

    def _review_gallery(
        self,
        target: Path,
        images: Mapping[str, Mapping[str, object]],
        pixel_size_um: float | Mapping[str, float] | None,
        fields: Sequence[str] | None,
        max_fields: int,
    ) -> ReviewGallery | None:
        configs = choose_configs(self)
        if not configs:
            return None
        chosen = choose_fields(self, fields, max_fields)
        missing = [c.image_id for c in chosen if c.image_id not in images]
        if missing:
            raise ValueError(f"images has no entry for field {missing[0]!r}")
        diameters = {
            c.image_id: self._diameter_for(c.image_id, pixel_size_um) for c in chosen
        }
        outcomes: dict[str, dict[str, SegmentationOutcome | str]] = {}
        for config in configs:
            outcomes[config.label] = {}
            for choice in chosen:
                one = {choice.image_id: images[choice.image_id]}
                try:
                    outcomes[config.label][choice.image_id] = self._segment_with(
                        config.pipeline, config.parameters, one, diameters
                    )[choice.image_id]
                except Exception as error:
                    outcomes[config.label][choice.image_id] = (
                        f"{type(error).__name__}: {error}"
                    )
        directory = target.with_name(f"{target.stem}_overlays")
        return write_gallery(self, images, configs, chosen, outcomes, directory)


def _escape(text: object) -> str:
    return html.escape(str(text))


def _size_text(size: SizeEvidence) -> str:
    if size.typical_diameter_um is not None:
        return f"{size.typical_diameter_um:.1f} um"
    if size.pooled_diameter_px is not None:
        return f"{size.pooled_diameter_px:.1f} px (no pixel size given)"
    return "none"


def _render_report(result: AutoSegmentResult) -> str:
    stage0_rows = "".join(
        f"<tr><td>{_escape(r.image_id)}</td><td>{_escape(r.status.name.lower())}</td>"
        f"<td>{_escape(json.dumps(r.criteria_failed))}</td></tr>"
        for r in result.stage0.reports
    )
    candidate_rows = "".join(
        f"<tr><td>{_escape(name)}</td><td>{_escape(round(trial.score, 4))}</td>"
        f"<td>{_escape(json.dumps(trial.parameters))}</td></tr>"
        for name, trial in result.candidates.items()
    )
    reference_note = ""
    if result.reference_scores:
        rows = "".join(
            f"<tr><td>{label}</td><td>{scores['nuclei_f1']:.4f}</td>"
            f"<td>{scores['cells_dice']:.4f}</td></tr>"
            if (scores := result.reference_scores.get(phase)) is not None
            else f'<tr><td>{label}</td><td colspan="2">Not available</td></tr>'
            for phase, label in (("tuning", "Tuning"), ("held_out", "Held out"))
        )
        reference_note = (
            "<h2>Reference agreement</h2>"
            "<table><tr><th>Split</th><th>Nuclei F1 (IoU 0.5)</th>"
            f"<th>Cells foreground Dice</th></tr>{rows}</table>"
        )
    model_note = ""
    if "stardist" in result.candidates:
        model_note = (
            f"<p>StarDist model: {_escape(_STARDIST_MODEL_NAME)}. "
            f"SHA-256: {_escape(_STARDIST_MODEL_SHA256)}.</p>"
        )
    if "instanseg" in result.candidates:
        model_note += (
            f"<p>InstanSeg model: {_escape(_INSTANSEG_MODEL_NAME)}. "
            f"SHA-256: {_escape(_INSTANSEG_FCN_SHA256)}.</p>"
        )
    if "splinedist" in result.candidates:
        model_note += (
            f"<p>SplineDist model: {_escape(_SPLINEDIST_MODEL_NAME)}. "
            f"SHA-256: {_escape(_SPLINEDIST_MODEL_SHA256)}.</p>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>cp-anywhere AutoSegment report</title></head>
<body>
<h1>cp-anywhere AutoSegment report</h1>

<h2>Image-quality gate</h2>
<p>Profile: {_escape(result.stage0.profile_name)}
({_escape(result.stage0.profile_version)}).
Accepted: {len(result.stage0.accepted)}. Rejected: {len(result.stage0.rejected)}.
Review: {len(result.stage0.review)}.</p>
<table><tr><th>Image</th><th>Status</th><th>Criteria failed</th></tr>
{stage0_rows}</table>

<h2>Decision summary</h2>
<p>Status: {_escape(result.status)}. Selected pipeline:
{_escape(result.selected_pipeline_name or "none")}.
Seed: {_escape(result.seed)}. Channels: {_escape(json.dumps(result.channels))}.</p>

<h2>Object size</h2>
<p>Source: {_escape(result.size.source)}.
Typical diameter: {_escape(_size_text(result.size))}.</p>

<h2>Parameter search</h2>
<table><tr><th>Pipeline</th><th>Score</th><th>Parameters</th></tr>{candidate_rows}</table>
{reference_note}

<h2>Human review</h2>
<p>Review mode: {_escape(result.review.review_mode)}.
Status: {_escape(result.review.status)}.
Decisions: {_escape(len(result.review.decisions))}.</p>

<h2>Reproducibility</h2>
<p>cp-anywhere {_escape(result.cp_anywhere_version)}. Seed {_escape(result.seed)}.</p>
{model_note}
<p>This report embeds no remote resources. The method catalog and
literature references are not yet included in this reduced report.</p>
</body>
</html>
"""


def _pixel_sizes(
    pixel_size_um: float | Mapping[str, float] | None, image_ids: Sequence[str]
) -> dict[str, float]:
    """One pixel size per accepted image, or ``{}`` when none was given."""
    if pixel_size_um is None:
        return {}
    if isinstance(pixel_size_um, Mapping):
        missing = [image_id for image_id in image_ids if image_id not in pixel_size_um]
        if missing:
            raise ValueError(
                f"pixel_size_um must give a size for every accepted image; "
                f"missing {missing}"
            )
        sizes = {image_id: float(pixel_size_um[image_id]) for image_id in image_ids}
    else:
        sizes = {image_id: float(pixel_size_um) for image_id in image_ids}
    if not all(math.isfinite(v) and v > 0 for v in sizes.values()):
        raise ValueError("pixel_size_um values must be finite and positive")
    return sizes


def _resolve_size(  # noqa: PLR0913
    *,
    mode: str,
    nuclei_images: Mapping[str, object],
    tuning_ids: Sequence[str],
    accepted_ids: Sequence[str],
    pixel_sizes: Mapping[str, float],
    typical_diameter_um: float | None,
) -> SizeEvidence:
    """Find the typical nucleus diameter from the tuning images alone.

    Estimating needs no labels, only each tuning image's own thresholded
    mask, so the held-out images stay unseen. With pixel sizes the size is a
    length in micrometers and each image gets its own pixel diameter.
    """
    if mode == "off":
        return SizeEvidence("off")
    if typical_diameter_um is not None:
        return SizeEvidence(
            "explicit_um",
            typical_diameter_um=typical_diameter_um,
            typical_diameter_px={
                image_id: typical_diameter_um / pixel_sizes[image_id]
                for image_id in accepted_ids
            },
            pixel_size_um=dict(pixel_sizes),
        )
    estimates: dict[str, float] = {}
    for image_id in tuning_ids:
        mask = identify_primary_objects(nuclei_images[image_id]).labels > 0
        diameter = estimate_object_diameter(mask)
        if diameter is not None:
            estimates[image_id] = diameter
    if not estimates:
        return SizeEvidence("none", pixel_size_um=dict(pixel_sizes))
    if pixel_sizes:
        um = float(np.median([d * pixel_sizes[i] for i, d in estimates.items()]))
        return SizeEvidence(
            "estimated",
            typical_diameter_um=um,
            typical_diameter_px={i: um / pixel_sizes[i] for i in accepted_ids},
            estimated_diameter_px=estimates,
            pixel_size_um=dict(pixel_sizes),
        )
    pooled = float(np.median(list(estimates.values())))
    return SizeEvidence(
        "estimated",
        pooled_diameter_px=pooled,
        typical_diameter_px=dict.fromkeys(accepted_ids, pooled),
        estimated_diameter_px=estimates,
    )


def auto(  # noqa: C901, PLR0912, PLR0913, PLR0915
    images: Mapping[str, Mapping[str, object]],
    *,
    channels: Mapping[str, str],
    quality_profile: QcProfile,
    pipelines: Sequence[str] = ("classical",),
    top_k: int = _DEFAULT_TOP_K,
    trials: int = _DEFAULT_TRIALS,
    device: str = "cpu",
    seed: int = 42,
    minimum_accepted: int = 1,
    review_mode: str = "optional",
    acquisition_groups: Mapping[str, str] | None = None,
    max_field_seconds: float | None = None,
    object_size: str = "auto",
    pixel_size_um: float | Mapping[str, float] | None = None,
    typical_diameter_um: float | None = None,
    nuclei_exclude_border: bool = False,
    cells_discard_edge: bool = False,
    nuclei_size_range_px: tuple[float, float] | None = None,
    reference: ReferenceLabels | None = None,
    seed_cppipe: str | Path | None = None,
) -> AutoSegmentResult:
    """Stage 0 through Stage 2: assess quality, select, and tune a pipeline.

    ``channels`` maps the segmentation roles ``"nuclei"`` and ``"cells"``
    to channel names present in every image's own mapping.
    ``"classical_staining"`` is an opt-in classical candidate for uneven
    nuclear staining. It computes the threshold on a log-transformed image
    and smooths the image used to apply that threshold. Smoothing scales
    with the nucleus diameter. See the module docstring for the native
    build requirements of the learned pipelines. An unknown candidate raises
    ``NotImplementedError`` naming the specific gap. ``device`` only
    accepts ``"cpu"`` in this release -- every underlying primitive is a
    native CPU Rust kernel; no GPU path
    exists to dispatch to.

    ``acquisition_groups`` optionally maps image IDs to acquisition
    groups (e.g. plates). The tuning and held-out splits never share a
    group, so held-out evidence always comes from acquisitions unseen
    during tuning; when it is omitted the split
    alternates the sorted image IDs instead. Every candidate run's
    per-image outcome, phase, and runtime is recorded on the result's
    ``evaluations``, and ``max_field_seconds`` optionally bounds each
    image's runtime: runs exceeding it fail with a "runtime limit"
    failure and the image is excluded from that candidate's evidence.

    ``object_size="auto"`` (the default) reads the typical nucleus diameter
    off the tuning images' own thresholded masks and uses it three ways: the
    classical search tunes a scale around that size instead of a pixel
    ``min_diameter``, the score counts only objects of a plausible size, and
    a candidate whose median object is far below (fragments) or above
    (merged) that size fails a hard constraint. Without it a high-resolution
    image is cut into thousands of tiny pieces that still pass every check.
    ``pixel_size_um`` (one number or a mapping by image ID, in micrometers
    per pixel) makes the size a length that holds at any resolution;
    without it all images are assumed to share one scale.
    ``typical_diameter_um`` states the size instead of estimating it and
    needs ``pixel_size_um``. The evidence is on the result's ``size``. With
    nothing to estimate (fewer than three objects) ``size.source`` is
    ``"none"`` and the size-less search runs. ``object_size="off"`` always
    runs the size-less search.

    The classical border flags are fixed, not searched. Despite its name,
    ``nuclei_size_range_px`` takes two multiples of the typical diameter;
    each field's equivalent pixel bounds are fixed before the search.
    """
    policy = ObjectPolicy(
        nuclei_exclude_border, cells_discard_edge, nuclei_size_range_px
    )
    if (policy != ObjectPolicy() or reference is not None) and any(
        name not in _CLASSICAL_NAMES for name in pipelines
    ):
        raise ValueError(
            "reference fitting and fixed border/size policies require "
            "classical pipelines"
        )
    cppipe = None
    if seed_cppipe is not None:
        if tuple(pipelines) != ("classical",):
            raise ValueError("seed_cppipe requires the classical pipeline")
        if policy != ObjectPolicy() or typical_diameter_um is not None:
            raise ValueError(
                "seed_cppipe fixes border and size; do not supply another policy"
            )
        cppipe = load_seed(seed_cppipe)
        if (channels.get("nuclei"), channels.get("cells")) != (
            cppipe.nuclei_image,
            cppipe.cells_image,
        ):
            raise ValueError("channels must match the seed cppipe Identify input names")
        policy = ObjectPolicy(
            nuclei_exclude_border=bool(cppipe.primary.get("exclude_border_objects")),
            cells_discard_edge=bool(cppipe.secondary.get("discard_edge")),
        )
    if object_size == "off" and nuclei_size_range_px is not None:
        raise ValueError("nuclei_size_range_px needs object_size='auto'")
    if object_size == "off" and pixel_size_um is not None:
        warnings.warn(
            "object_size='off' ignores the known pixel size and can over-split nuclei",
            stacklevel=2,
        )
    if object_size not in _OBJECT_SIZE_MODES:
        raise ValueError(f"object_size must be one of {_OBJECT_SIZE_MODES}")
    if typical_diameter_um is not None:
        if object_size == "off":
            raise ValueError("typical_diameter_um conflicts with object_size='off'")
        if pixel_size_um is None:
            raise ValueError("typical_diameter_um needs pixel_size_um")
        if not (math.isfinite(typical_diameter_um) and typical_diameter_um > 0):
            raise ValueError("typical_diameter_um must be finite and positive")
    if device != "cpu":
        raise NotImplementedError(
            f'device={device!r} is not supported; only "cpu" is implemented'
        )
    if review_mode not in _REVIEW_MODES:
        raise ValueError(f"review_mode must be one of {_REVIEW_MODES}")
    unsupported = set(pipelines) - set(_SUPPORTED_PIPELINES)
    if unsupported:
        raise NotImplementedError(
            f"pipeline(s) {sorted(unsupported)!r} are not implemented in this "
            f"release. Only {_SUPPORTED_PIPELINES!r} are available."
        )
    if "stardist" in pipelines:
        _require_stardist()
    if "instanseg" in pipelines:
        _require_instanseg()
    if "cellpose" in pipelines:
        _require_cellpose()
    if "splinedist" in pipelines:
        _require_splinedist()
    for role in ("nuclei", "cells"):
        if role not in channels:
            raise ValueError(f"channels must map {role!r} to a channel name")

    stage0 = assess(images, quality_profile)
    review = ReviewState(review_mode=review_mode, status="not_reviewed")
    tuning_ids, validation_ids = _split_tuning_validation(
        stage0.accepted, acquisition_groups
    )
    accepted_sample = {
        image_id: (
            images[image_id][channels["nuclei"]],
            images[image_id][channels["cells"]],
        )
        for image_id in stage0.accepted
    }
    tuning_sample = {image_id: accepted_sample[image_id] for image_id in tuning_ids}
    validation_sample = {
        image_id: accepted_sample[image_id] for image_id in validation_ids
    }
    size_evidence = SizeEvidence("off")
    reference_scores: dict[str, dict[str, float]] = {}
    trial_evidence: list[_TrialEvidence] = []
    held_out_stats: dict[str, Mapping[str, Mapping[str, float]]] = {}
    held_out_agreement: dict[str, dict[str, float]] = {}

    def _result(
        status: str,
        *,
        selected_name: str | None = None,
        selected_parameters: Mapping[str, Parameter] | None = None,
        candidates: dict[str, _Trial] | None = None,
        evaluations: list[EvaluationRow] | None = None,
    ) -> AutoSegmentResult:
        return AutoSegmentResult(
            status=status,
            stage0=stage0,
            selected_pipeline_name=selected_name,
            selected_parameters=selected_parameters,
            candidates=candidates or {},
            channels=dict(channels),
            seed=seed,
            review=review,
            tuning_ids=tuple(tuning_ids),
            validation_ids=tuple(validation_ids),
            evaluations=evaluations or [],
            size=size_evidence,
            policy=policy,
            reference_scores=reference_scores,
            cppipe=cppipe,
            acquisition_groups=dict(acquisition_groups or {}),
            trial_evidence=trial_evidence,
            fit_reference=reference is not None,
            held_out_stats=held_out_stats,
            held_out_agreement=held_out_agreement,
        )

    if len(stage0.accepted) < minimum_accepted:
        return _result("review_required")

    size_evidence = (
        SizeEvidence("cppipe")
        if cppipe is not None
        else _resolve_size(
            mode=object_size,
            nuclei_images={i: accepted_sample[i][0] for i in accepted_sample},
            tuning_ids=tuning_ids,
            accepted_ids=list(stage0.accepted),
            pixel_sizes=_pixel_sizes(pixel_size_um, list(stage0.accepted)),
            typical_diameter_um=typical_diameter_um,
        )
    )
    diameters = size_evidence.typical_diameter_px or None
    if policy.nuclei_size_range_px is not None and not diameters:
        raise ValueError(
            "nuclei_size_range_px requires an estimated or supplied typical diameter"
        )
    evaluations: list[EvaluationRow] = []
    candidates: dict[str, _Trial] = {}
    if reference is not None:
        _validate_reference(accepted_sample, reference)
    for name in pipelines:
        if reference is not None:
            fit = _ReferenceSearch(
                name,
                tuning_sample,
                reference,
                evaluations,
                diameters,
                policy,
                max_field_seconds,
                cppipe,
            )
            trial = fit.tune(trials, seed, trial_evidence)
            if trial is not None:
                candidates[name] = trial
            continue
        # Stage 1 screens each candidate's published defaults, Stage 2 tunes.
        screen_pipeline = _make_pipeline(name, {}, policy, cppipe)
        _run_pipeline_on_sample(
            screen_pipeline,
            tuning_sample,
            phase="screen",
            rows=evaluations,
            max_field_seconds=max_field_seconds,
            diameters=diameters,
        )
        trial = _search_pipeline(
            name,
            tuning_sample,
            trials=trials,
            seed=seed,
            phase="tuning",
            rows=evaluations,
            evidence=trial_evidence,
            max_field_seconds=max_field_seconds,
            diameters=diameters,
            policy=policy,
            cppipe=cppipe,
        )
        if trial is not None:
            candidates[name] = trial

    if not candidates:
        return _result("review_required", evaluations=evaluations)

    ranked = sorted(
        candidates.items(),
        key=lambda item: (
            item[1].reference_scores.get("nuclei_f1", 0.0),
            item[1].score,
        ),
        reverse=True,
    )
    best_name, best_trial = ranked[: top_k or len(ranked)][0]
    if reference is not None:
        reference_scores["tuning"] = best_trial.reference_scores

    status = "selected"
    if review_mode == "required":
        status = "awaiting_approval"

    # Stage 2 validation: rerun the tuned configuration on held-out
    # acquisitions so selection confidence rests on unseen evidence.
    if validation_sample:
        tuned_pipeline = _make_pipeline(
            best_name, best_trial.parameters, policy, cppipe
        )
        held_out, _held_out_failures = _run_pipeline_on_sample(
            tuned_pipeline,
            validation_sample,
            phase="held_out",
            rows=evaluations,
            max_field_seconds=max_field_seconds,
            diameters=diameters,
            fit_reference=reference is not None,
            diagnostics=held_out_stats,
        )
        if reference is not None:
            for image_id, outcome in held_out.items():
                held_out_agreement[image_id] = _reference_scores(
                    {image_id: outcome}, reference
                )
            if len(held_out) == len(validation_sample):
                reference_scores["held_out"] = {
                    metric: float(
                        np.mean([row[metric] for row in held_out_agreement.values()])
                    )
                    for metric in ("nuclei_f1", "cells_dice")
                }
        if not held_out or (
            reference is not None and len(held_out) != len(validation_sample)
        ):
            return _result(
                "review_required", candidates=candidates, evaluations=evaluations
            )

    return _result(
        status,
        selected_name=best_name,
        selected_parameters=best_trial.parameters,
        candidates=candidates,
        evaluations=evaluations,
    )
