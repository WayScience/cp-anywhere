"""QuPath-style planning layer over AutoSegment: roles, targets, plans.

Implements phase 1 of the repo's channel- and compartment-aware
auto-segmentation planning proposal. It adds a user-facing metadata layer
(channel **roles** such as nuclear and membrane, and target
**compartments** such as nuclei, cells, and cytoplasm) on top of the
existing, unchanged :mod:`cp_anywhere.autosegment` API, and records the
plan it selected -- method choice, parameters, reasons, provenance, and
relationships -- so results stay reproducible and reviewable. The
influence is QuPath's emphasis on stain roles, calibrated units, and
spatial relationships; the algorithms are untouched and no new
segmentation method is implemented here.

Unsupported scope raises ``NotImplementedError`` naming the gap: puncta
and tissue-region targets, brightfield/H&E color deconvolution, and
fixed-parameter plans (explicit tuning is not wired yet).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import _native, autosegment, quality

__all__ = [
    "PLAN_VERSION",
    "PlanResult",
    "auto_segment",
    "plan_classical",
]

_CHANNEL_ROLE_KEY = "role"
_CHANNEL_IMAGE_KEY = "image"
_CHANNEL_ROLES: tuple[str, ...] = (
    "nuclear",
    "membrane",
    "cytoplasmic",
    "organelle",
    "tissue_stain",
    "unknown",
)
_CELL_ROLES: tuple[str, ...] = ("membrane", "cytoplasmic", "organelle")
_NUCLEI_ROLES: tuple[str, ...] = ("nuclear",)
PLAN_VERSION = 1
_MODALITIES: tuple[str, ...] = ("fluorescence",)
_TARGETS: tuple[str, ...] = ("nuclei", "cells", "cytoplasm")


def _version() -> str:
    try:
        return package_version("cp-anywhere")
    except PackageNotFoundError:
        return "unknown"


def _roles_for(targets: Sequence[str]) -> dict[str, list[str]]:
    """The channel roles each requested target needs, in priority order."""
    roles: dict[str, list[str]] = {}
    for target in targets:
        if target == "nuclei":
            roles[target] = list(_NUCLEI_ROLES)
        else:
            # Cytoplasm is whole cells minus nuclei: it uses the same image.
            roles[target] = list(_CELL_ROLES)
    # Cytoplasm cannot exceed the cell resolution: resolve it like cells.
    deduped: dict[str, list[str]] = {}
    seen: set[tuple[str, ...]] = set()
    for target, wanted in roles.items():
        key = tuple(wanted)
        if key in seen:
            continue
        seen.add(key)
        deduped[target] = wanted
    return deduped


def _map_channels(  # noqa: C901
    channels: Sequence[Mapping[str, object]], targets: Sequence[str]
) -> dict[str, str]:
    """Assign images to AutoSegment's nuclei/cells slots by declared role."""
    declared: list[tuple[str, str]] = []
    for spec in channels:
        role = str(spec.get(_CHANNEL_ROLE_KEY, "unknown"))
        if role not in _CHANNEL_ROLES:
            raise ValueError(
                f"unknown channel role {role!r}; expected one of {_CHANNEL_ROLES}"
            )
        image = spec.get(_CHANNEL_IMAGE_KEY)
        if image is None and spec.get("marker") is not None:
            image = spec["marker"]
        if image is None:
            raise ValueError(
                "each channel needs an 'image' key naming the key in every "
                f"image's channel mapping (got {spec!r})"
            )
        declared.append((role, str(image)))
    wanted = _roles_for(targets)
    channel_names: dict[str, str] = {}
    for target in sorted(wanted, key=lambda name: 0 if name == "nuclei" else 1):
        for role in wanted[target]:
            for declared_role, image in declared:
                if declared_role == role and image not in channel_names.values():
                    channel_names[target] = image
                    break
            if target in channel_names:
                break
        if target not in channel_names:
            raise ValueError(
                f"the {target!r} target needs a "
                f"{' or '.join(wanted[target])} channel role; declare one with "
                "{'image': ..., 'role': ...}"
            )
    return channel_names


def _validate_targets(targets: Sequence[str]) -> tuple[str, ...]:
    unsupported = [target for target in targets if target not in _TARGETS]
    if unsupported:
        raise NotImplementedError(
            f"target(s) {unsupported} are not implemented in this release; "
            f"only {_TARGETS} are. Puncta and tissue-region strategies are "
            "the planning proposal's phase 2-3 work."
        )
    return tuple(targets)


def _validate_strategy(
    strategy: object, constraints: Mapping[str, object] | None
) -> tuple[dict[str, object], object]:
    kwargs: dict[str, object] = {}
    if constraints is not None:
        unknown = set(constraints) - {"prefer_classical"}
        if unknown:
            raise ValueError(f"unknown constraint(s) {sorted(unknown)}")
        if constraints.get("prefer_classical"):
            kwargs["pipelines"] = ("classical", "classical_staining")
    if strategy == "auto":
        return kwargs, "auto"
    if isinstance(strategy, Mapping) and set(strategy) <= {"pipeline"}:
        kwargs["pipelines"] = (str(strategy["pipeline"]),)
        return kwargs, dict(strategy)
    raise NotImplementedError(
        "strategy must be 'auto' or {'pipeline': name}; an explicitly "
        "parameterized plan is the planning proposal's phase 1-2 work."
    )


def _relationships(nuclei: np.ndarray, cells: np.ndarray) -> list[dict[str, int]]:
    """Majority-overlap parent-child links, newest-first by nucleus id."""
    both = (nuclei > 0) & (cells > 0)
    stride = int(cells.max()) + 1 if cells.size else 1
    pairs, counts = np.unique(
        nuclei[both].astype(np.int64) * stride + cells[both], return_counts=True
    )
    nucleus_ids = (pairs // stride).astype(int)
    cell_ids = (pairs % stride).astype(int)
    best: dict[int, int] = {}
    for nucleus_id, cell_id, count in zip(nucleus_ids, cell_ids, counts, strict=True):
        if nucleus_id not in best or count > best[nucleus_id]:
            best[nucleus_id] = cell_id
    return [
        {"nuclei": int(nucleus_id), "cells": int(cell_id)}
        for nucleus_id, cell_id in sorted(best.items())
    ]


def _measurements(labels: np.ndarray) -> dict[str, float | int]:
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    return {
        "object_count": int(ids.size),
        "median_area_px": float(np.median(counts)) if counts.size else 0.0,
        "median_diameter_px": (
            float(2 * np.sqrt(np.median(counts) / np.pi)) if counts.size else 0.0
        ),
    }


@dataclass
class PlanResult:
    """A selected AutoSegment run plus the plan that produced it."""

    result: autosegment.AutoSegmentResult
    channels: dict[str, str]
    targets: tuple[str, ...]
    modality: str
    constraints: Mapping[str, object]
    plan: dict[str, Any]
    provenance: dict[str, Any]
    labels_by_target: dict[str, np.ndarray] = field(default_factory=dict)
    """Per-target labels, filled only when the planning sample was one image."""
    objects: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    """Per image, per requested target: the planning run's label arrays."""
    relationships: list[dict[str, int | str]] = field(default_factory=list)
    measurements: dict[str, dict[str, dict[str, float | int]]] = field(
        default_factory=dict
    )
    """Per image, per target: object count, median area, median diameter."""
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def segment(
        self,
        images: Mapping[str, Mapping[str, object]],
        *,
        pixel_size_um: float | Mapping[str, float] | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Apply the planned configuration to new images, per image and target."""
        if "cytoplasm" in self.targets and not self.result.selected_pipeline_name:
            raise ValueError("no pipeline was selected; status is review_required")
        outcomes = self.result.segment(images, pixel_size_um=pixel_size_um)
        tables: dict[str, dict[str, np.ndarray]] = {}
        for image_id, outcome in outcomes.items():
            tables[image_id] = {}
            for target in self.targets:
                if target == "nuclei":
                    tables[image_id][target] = np.asarray(outcome.nuclei)
                elif target == "cells":
                    tables[image_id][target] = np.asarray(outcome.cells)
                else:
                    tables[image_id][target] = np.asarray(outcome.cytoplasm)
        return tables

    def to_json(self) -> str:
        """Plan, provenance, warnings, and selection, as one JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_version": PLAN_VERSION,
            "plan": self.plan,
            "provenance": self.provenance,
            "selected": (
                self.result.selected_pipeline_name,
                dict(self.result.selected_parameters)
                if self.result.selected_parameters is not None
                else None,
            ),
            "status": self.result.status,
            "channels": self.channels,
            "targets": list(self.targets),
            "modality": self.modality,
            "constraints": dict(self.constraints),
            "warnings": list(self.warnings),
            "relationships": self.relationships,
            "measurements": self.measurements,
            "diagnostics": self.diagnostics,
            "tuning_ids": list(self.result.tuning_ids),
            "validation_ids": list(self.result.validation_ids),
            "reference_scores": self.result.reference_scores,
        }

    def save(self, path: str | Path) -> None:
        """``segmentation-plan.json``: plan, provenance, and diagnostics."""
        Path(path).write_text(self.to_json())


def auto_segment(  # noqa: C901, PLR0912, PLR0913
    images: Mapping[str, Mapping[str, object]],
    channels: Sequence[Mapping[str, object]],
    *,
    targets: Sequence[str] = ("nuclei", "cells", "cytoplasm"),
    modality: str = "fluorescence",
    strategy: object = "auto",
    constraints: Mapping[str, object] | None = None,
    quality_profile: quality.QcProfile,
    pixel_size_um: float | Mapping[str, float] | None = None,
    typical_diameter_um: float | None = None,
    nuclei_exclude_border: bool = False,
    cells_discard_edge: bool = False,
    nuclei_size_range_px: tuple[float, float] | None = None,
    reference: autosegment.ReferenceLabels | None = None,
    seed: int | None = None,
    trials: int | None = None,
) -> PlanResult:
    """Plan, run, and record AutoSegment from roles and compartments.

    ``channels`` declares each input's **role** (nuclear, membrane,
    cytoplasmic, organelle, tissue_stain, unknown) and the key naming it
    inside every image's own channel mapping (``image``; ``marker`` is the
    fallback key). ``targets`` requests compartments; nuclei, cells, and
    cytoplasm are implemented and cytoplasm is whole cells minus nuclei.
    Only the metadata, the mapping onto :func:`cp_anywhere.autosegment.auto`,
    and the recorded plan are new: the segmentation algorithms, their
    defaults, and every AutoSegment option are untouched.

    ``modality`` accepts ``"fluorescence"`` only. ``strategy`` is ``"auto"``
    or ``{"pipeline": name}`` (the given candidates are searched);
    ``constraints`` supports ``prefer_classical``. Puncta and tissue-region
    targets, brightfield/H&E stains, and full parameterized plans raise
    ``NotImplementedError`` naming the gap instead of guessing.

    ``policy``-shaped keyword arguments (``nuclei_exclude_border`` and
    friends) forward verbatim to :func:`cp_anywhere.autosegment.auto`, so
    the planned run uses the same fixed rules the module documents.
    """
    wanted_targets = _validate_targets(targets)
    if modality not in _MODALITIES:
        raise NotImplementedError(
            f"modality={modality!r} is not implemented in this release; only "
            f"{_MODALITIES} are. Brightfield/H&E color deconvolution is the "
            "planning proposal's tissue phase."
        )
    channel_names = _map_channels(channels, wanted_targets)
    for target, image in channel_names.items():
        for image_id, image_channels in images.items():
            if image not in image_channels:
                raise ValueError(
                    f"image {image_id!r} has no channel {image!r} "
                    f"for the {target} target"
                )
    chosen, strategy_description = _validate_strategy(strategy, constraints)
    auto_kwargs: dict[str, Any] = {
        "images": {image_id: images[image_id] for image_id in images},
        "channels": channel_names,
        "quality_profile": quality_profile,
        "pixel_size_um": pixel_size_um,
        "typical_diameter_um": typical_diameter_um,
        "nuclei_exclude_border": nuclei_exclude_border,
        "cells_discard_edge": cells_discard_edge,
        "nuclei_size_range_px": nuclei_size_range_px,
        "reference": reference,
        **chosen,
    }
    if seed is not None:
        auto_kwargs["seed"] = seed
    if trials is not None:
        auto_kwargs["trials"] = trials
    result = autosegment.auto(**auto_kwargs)
    labels_by_target: dict[str, np.ndarray] = {}
    objects: dict[str, dict[str, np.ndarray]] = {}
    relationships: list[dict[str, int | str]] = []
    measurements: dict[str, dict[str, dict[str, float | int]]] = {}
    if result.selected_pipeline_name is not None:
        outcomes = result.segment(images, pixel_size_um=pixel_size_um)
        for image_id, outcome in outcomes.items():
            per_target = {
                target: np.asarray(getattr(outcome, target))
                for target in wanted_targets
            }
            objects[image_id] = per_target
            measurements[image_id] = {
                t: _measurements(a) for t, a in per_target.items()
            }
            if "cytoplasm" in wanted_targets:
                relationships.extend(
                    dict(image_id=image_id, **entry)
                    for entry in _relationships(
                        per_target["nuclei"], per_target["cells"]
                    )
                )
            else:
                relationships.extend(
                    {"image_id": image_id, **entry}
                    for entry in _relationships(
                        per_target["nuclei"], per_target["cells"]
                    )
                )
        if len(outcomes) == 1:
            labels_by_target = dict(next(iter(objects.values())))
    plan = {
        "plan_version": PLAN_VERSION,
        "modality": modality,
        "strategy": strategy_description,
        "constraints": dict(constraints) if constraints is not None else {},
        "channels": channel_names,
        "channel_roles": dict(
            sorted(
                {
                    spec.get(_CHANNEL_ROLE_KEY, "unknown"): (
                        spec.get(_CHANNEL_IMAGE_KEY) or spec.get("marker")
                    )
                    for spec in channels
                }.items()
            )
        ),
        "targets": list(wanted_targets),
        "selected": (result.selected_pipeline_name, result.selected_parameters),
        "reasons": {
            "mapping": (
                "channel roles were mapped onto AutoSegment's nuclei/cells slots"
            ),
            "selection": (
                "AutoSegment's own seeded parameter search chose the configuration"
            ),
        },
    }
    if "prefer_classical" in plan["constraints"]:
        plan["reasons"]["constraints"] = (
            "classical candidates only, per prefer_classical"
        )
    warnings_out: list[str] = []
    for report in result.stage0.reports:
        if report.status.name.lower() != "pass":
            warnings_out.append(
                f"image {report.image_id!r} passed the quality gate with status "
                f"{report.status.name.lower()} (criteria: {report.criteria_failed})"
            )
    for row in result.evaluations:
        for failure in row.failures:
            warnings_out.append(f"{row.pipeline_name} on {row.image_id!r}: {failure}")
    return PlanResult(
        result=result,
        channels=channel_names,
        targets=wanted_targets,
        modality=modality,
        constraints=dict(constraints) if constraints is not None else {},
        plan=plan,
        provenance={
            "cp_anywhere_version": _version(),
            "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": result.seed,
        },
        labels_by_target=labels_by_target,
        objects=objects,
        relationships=relationships,
        measurements=measurements,
        warnings=warnings_out,
        diagnostics={
            "stage0": {
                "accepted": list(result.stage0.accepted),
                "rejected": list(result.stage0.rejected),
                "review": list(result.stage0.review),
            },
            "evaluations": len(result.evaluations),
            "size": result.size.to_dict(),
        },
    )


def plan_classical(request: Mapping[str, Any]) -> dict[str, Any]:
    """Plan and run AutoSegment from a JSON-compatible request.

    This is the portable form of :func:`auto_segment`, and it also runs in
    Rust and WASM. Each image lists its channels in order as ``{name, pixels,
    encoding}``, with its ``rows`` and ``cols``. The other keys are the
    arguments of :func:`auto_segment`. ``cp_anywhere_version`` and ``recorded``
    default to this package's version and the current UTC time. The result is
    the plan document, plus ``objects``: label planes per image and target.
    """
    payload = dict(request)
    payload.setdefault("cp_anywhere_version", _version())
    payload.setdefault("recorded", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    seed = payload.get("seed")
    if isinstance(seed, int):
        payload["seed"] = {
            "negative": seed < 0,
            "words": autosegment._seed_words(seed),
        }
    strategy = payload.get("strategy")
    pipelines = (
        [strategy["pipeline"]]
        if isinstance(strategy, Mapping) and "pipeline" in strategy
        else ["classical"]
    )
    text: str = _native.plan_classical(
        json.dumps(payload, allow_nan=False),
        **autosegment._model_kwargs(pipelines),
    )
    result: dict[str, Any] = json.loads(text)
    stored = result["provenance"]["seed"]
    if isinstance(stored, dict):
        magnitude = sum(word << (32 * i) for i, word in enumerate(stored["words"]))
        result["provenance"]["seed"] = -magnitude if stored["negative"] else magnitude
    return result
