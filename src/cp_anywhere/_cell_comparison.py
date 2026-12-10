"""Compare whole-cell methods with the nuclei held fixed.

Python segments each candidate. The native core, the same code the WASM build
runs, does the checks, the pooling, the judging and the recommendation. This
module only builds the request, wraps the answer, and writes the Markdown.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _native
from ._cell_boundary import field_checks, reference_matches, unit_scale
from .segment import SegmentationResult
from .segmentation_metrics import foreground_dice, instance_f1

if TYPE_CHECKING:
    from .autosegment import ClassicalPipeline, SegmentationOutcome

MIN_CELLS = 20
"""Fewest cells a class needs before a difference is judged."""
MARGIN = 0.02
"""Smallest change in a class score that counts as a real difference."""

_CLASSES = ("isolated", "touching")
_DEFAULT_REACH_PX = 10
_MIN_REACH_PX = 3
_REACH_PER_DIAMETER = 0.5
_NO_LOG_METHODS = ("distance_n",)


@dataclass(frozen=True)
class ClassReference:
    """Reference cells in one class and what happened to them."""

    reference_cells: int
    matched: int
    split_cells: int
    merged_cells: int


@dataclass(frozen=True)
class ClassStats:
    """Boundary checks for one class of cells, pooled over fields."""

    cells: int
    missed: float | None
    spill: float | None
    inner: float | None
    edge_hi: float | None
    score: float | None
    reference: ClassReference | None = None


@dataclass(frozen=True)
class ReferenceStats:
    """Agreement with reference cells: foreground Dice and one-to-one F1."""

    dice: float
    f1: float
    classes: Mapping[str, ClassReference]


@dataclass(frozen=True)
class CandidateResult:
    """One whole-cell setting, scored two ways and judged against the baseline."""

    label: str
    parameters: Mapping[str, object]
    is_baseline: bool
    current_score: float
    proposed_score: float | None
    classes: Mapping[str, ClassStats]
    reference: ReferenceStats | None
    verdict: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class CellComparison:
    """Whole-cell candidates on the same nuclei, with a never-automatic verdict."""

    candidates: tuple[CandidateResult, ...]
    fields: int
    cells_discard_edge: bool
    crowded_spacing: float
    rank_agreement: Mapping[str, float | None]
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        """The comparison as the core returns it. Missing values are ``None``."""
        return asdict(self)

    def report(self, path: str | Path) -> None:
        """Write the comparison as Markdown."""
        Path(path).write_text(_render(self), encoding="utf-8")


def _reference(raw: Mapping[str, Any] | None) -> ClassReference | None:
    return None if raw is None else ClassReference(**raw)


def _wrap(raw: Mapping[str, Any]) -> CellComparison:
    """Build the result classes from the core's JSON."""
    candidates = []
    for item in raw["candidates"]:
        classes = {}
        for name in _CLASSES:
            raw_stats = dict(item["classes"][name])
            raw_stats["reference"] = _reference(raw_stats["reference"])
            classes[name] = ClassStats(**raw_stats)
        ref = item["reference"]
        stats = (
            None
            if ref is None
            else ReferenceStats(
                ref["dice"],
                ref["f1"],
                {name: ClassReference(**ref["classes"][name]) for name in _CLASSES},
            )
        )
        candidates.append(
            CandidateResult(
                item["label"],
                item["parameters"],
                item["is_baseline"],
                item["current_score"],
                item["proposed_score"],
                classes,
                stats,
                item["verdict"],
                tuple(item["notes"]),
            )
        )
    return CellComparison(
        tuple(candidates),
        raw["fields"],
        raw["cells_discard_edge"],
        raw["crowded_spacing"],
        raw["rank_agreement"] or {},
        raw["recommendation"],
    )


def _label(method: str, log: bool) -> str:
    return method + (", log" if log and method not in _NO_LOG_METHODS else "")


def _current_cells(pipeline: ClassicalPipeline) -> tuple[str, bool]:
    if pipeline.cppipe is not None:
        _, secondary = pipeline.seeded_settings()
        return str(secondary["method"]), bool(secondary.get("log_transform", False))
    params = pipeline.parameters()
    return str(params["cells_method"]), bool(params["cells_log_transform"])


def _grid(
    methods: Sequence[str],
    log_transforms: Sequence[bool],
    baseline: tuple[str, bool],
    settings: Sequence[Mapping[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """The baseline first, then each method with and without log, then extras."""
    grid: dict[str, dict[str, Any]] = {}
    for method, log in [baseline] + [(m, g) for m in methods for g in log_transforms]:
        grid.setdefault(
            _label(method, log), {"cells_method": method, "cells_log_transform": log}
        )
    for number, extra in enumerate(settings, start=1):
        grid[f"setting {number}"] = dict(extra)
    return list(grid.items())


def _reach(diameter: float | None) -> int:
    if not diameter:
        return _DEFAULT_REACH_PX
    return max(_MIN_REACH_PX, round(_REACH_PER_DIAMETER * diameter))


def compare(  # noqa: PLR0913
    pipeline: ClassicalPipeline,
    images: Mapping[str, Mapping[str, object]],
    *,
    channels: Mapping[str, str],
    methods: Sequence[str],
    log_transforms: Sequence[bool],
    baseline: tuple[str, bool] | None,
    diameters: Mapping[str, float | None] | None,
    reference: Mapping[str, Mapping[str, object]] | None,
    crowded_spacing: float,
    settings: Sequence[Mapping[str, Any]],
    nuclei: Mapping[str, object] | None = None,
    score_current: Callable[[Mapping[str, SegmentationOutcome]], float],
) -> CellComparison:
    """Segment nuclei once per field, then run each whole-cell setting on them.

    ``nuclei`` (labels per field) replaces the segmentation: the labels are used
    as given, so no border or size rule edits them.
    """
    sizes = diameters or {}
    if nuclei is not None and set(nuclei) != set(images):
        raise ValueError("nuclei must have the same fields as images")
    primaries = {
        image_id: _fixed_primary(nuclei[image_id], fields[channels["nuclei"]])
        if nuclei is not None
        else replace(pipeline, typical_diameter_px=sizes.get(image_id)).run_nuclei(
            fields[channels["nuclei"]]
        )
        for image_id, fields in images.items()
    }
    grid = _grid(
        methods, log_transforms, baseline or _current_cells(pipeline), settings
    )
    candidates = []
    for number, (label, setting) in enumerate(grid):
        candidate = replace(pipeline, overrides={**pipeline.overrides, **setting})
        outcomes = {
            image_id: candidate.run_from_nuclei(
                primaries[image_id], fields[channels["cells"]]
            )
            for image_id, fields in images.items()
        }
        per_field = []
        for image_id, outcome in outcomes.items():
            image = unit_scale(images[image_id][channels["cells"]])
            checks = field_checks(
                outcome.cells,
                primaries[image_id].labels,
                image,
                reach_px=_reach(sizes.get(image_id)),
                spacing=crowded_spacing,
            )
            entry: dict[str, Any] = {
                key: checks[key]
                for key in ("crowded", "missed", "spill", "inner", "edge_hi")
            }
            entry["reference"] = None
            if reference is not None:
                truth = np.asarray(reference[image_id]["cells"])
                found = reference_matches(outcome.cells, truth)
                entry["reference"] = {
                    "dice": foreground_dice(outcome.cells, truth),
                    "f1": instance_f1(outcome.cells, truth),
                    **{
                        key: found[key]
                        for key in ("touching", "matched", "split", "merged")
                    },
                }
            per_field.append(entry)
        candidates.append(
            {
                "label": label,
                "parameters": setting,
                "is_baseline": number == 0,
                "current_score": float(score_current(outcomes)),
                "fields": per_field,
            }
        )
    request = {
        "cells_discard_edge": pipeline.policy.cells_discard_edge,
        "crowded_spacing": crowded_spacing,
        "candidates": candidates,
    }
    return _wrap(
        json.loads(
            _native.assemble_cell_comparison(json.dumps(request, allow_nan=False))
        )
    )


def _fixed_primary(labels: object, image: object) -> SegmentationResult:
    """Known nuclei as a primary result, used as given."""
    plane = np.asarray(labels)
    if plane.shape != np.asarray(image).shape or plane.dtype.kind not in "iu":
        raise ValueError("fixed nuclei must be integer labels the size of the image")
    if plane.size and plane.min() < 0:
        raise ValueError("fixed nuclei labels must not be negative")
    plane = plane.astype(np.uint32)
    return SegmentationResult(
        labels=plane,
        small_removed_labels=plane,
        unedited_labels=plane,
        object_count=int(np.unique(plane[plane > 0]).size),
        threshold=0.0,
    )


def _number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _ranks(values: Sequence[float | None]) -> list[str]:
    """Rank 1 is the highest score. Equal scores share a rank."""
    kept = [v for v in values if v is not None and not math.isnan(v)]
    return [
        "-"
        if value is None or math.isnan(value)
        else str(1 + sum(other > value for other in kept))
        for value in values
    ]


def _render(comparison: CellComparison) -> str:
    rows = comparison.candidates
    edge = (
        "The pipeline removes cells that touch the image border."
        if comparison.cells_discard_edge
        else "The pipeline keeps cells that touch the image border."
    )
    lines = [
        "# Whole-cell method comparison",
        "",
        f"{comparison.fields} fields. Nuclei are segmented once per field and held "
        f"fixed, so only the whole-cell step changes. {edge} The checks always "
        "leave out cells cut off by the image border.",
        "",
        "## Recommendation",
        "",
        comparison.recommendation,
        "",
        "## Ranking",
        "",
        "Rank 1 is best. The current score is the search's own score. The proposed "
        "score averages three parts over isolated and touching cells: one minus "
        "spill, the share of the outer edge on a steep gradient, and the in-cell "
        "gradient (capped at twice the image mean). Each part is between 0 and 1. "
        "Missed signal is shown but not scored.",
        "",
        "| Candidate | Current score | Rank | Proposed score | Rank | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    current = _ranks([c.current_score for c in rows])
    proposed = _ranks([c.proposed_score for c in rows])
    for row, a, b in zip(rows, current, proposed, strict=True):
        name = f"{row.label} (Baseline)" if row.is_baseline else row.label
        lines.append(
            f"| {name} | {_number(row.current_score)} | {a} | "
            f"{_number(row.proposed_score)} | {b} | {row.verdict} |"
        )
    lines += [
        "",
        "## Boundary checks by cell type",
        "",
        "Lower spill is better, and so are higher edge and inner values. Missed "
        "signal is context only.",
        "",
        "| Candidate | Class | Cells | Missed signal | Spill | Edge on gradient | "
        "Inner gradient |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        for name in _CLASSES:
            stats = row.classes[name]
            lines.append(
                f"| {row.label} | {name} | {stats.cells} | {_number(stats.missed)} | "
                f"{_number(stats.spill)} | {_number(stats.edge_hi)} | "
                f"{_number(stats.inner)} |"
            )
    if rows and rows[0].reference is not None:
        lines += [
            "",
            "## Against the reference masks",
            "",
            "Dice measures foreground overlap. F1 counts one-to-one cell matches. "
            "A reference cell is split if two or more predicted cells sit mostly "
            "inside it, and merged if one predicted cell covers most of it and "
            "another.",
            "",
            "| Candidate | Dice | F1 | Class | Reference cells | Matched | Split | "
            "Merged |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
        for row in rows:
            ref = row.reference
            if ref is None:
                continue
            for name in _CLASSES:
                part = ref.classes[name]
                lines.append(
                    f"| {row.label} | {_number(ref.dice)} | {_number(ref.f1)} | "
                    f"{name} | {part.reference_cells} | {part.matched} | "
                    f"{part.split_cells} | {part.merged_cells} |"
                )
        lines += [
            "",
            "Rank agreement with reference F1 (1 means the same order): "
            f"current {_number(comparison.rank_agreement.get('current'))}, "
            f"proposed {_number(comparison.rank_agreement.get('proposed'))}.",
        ]
    notes = [(row.label, note) for row in rows for note in row.notes]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {label}: {note}" for label, note in notes]
    lines += [
        "",
        "## Limits",
        "",
        "- Signal is every pixel above Otsu's threshold of the log of the "
        "cell-stain image.",
        "- The checks see coverage and edges, not which of two touching cells a "
        "pixel belongs to. Two methods can score alike and still differ in "
        "splits and merges. Only reference masks show that.",
        "- The blind classes come from the fixed nuclei: a cell is touching if "
        f"another nucleus lies within {comparison.crowded_spacing:g} nuclear "
        "diameters. The reference classes use real contact between reference "
        "cells.",
        "- These checks are not ground truth. Confirm them on a small set of "
        "hand-reviewed isolated, touching and dim cells before you trust them.",
        f"- A class needs {MIN_CELLS} cells before a difference counts. A change "
        f"under {MARGIN:.2f} in a class score is treated as no difference.",
    ]
    return "\n".join(lines) + "\n"
