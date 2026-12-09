"""Choose settings and fields, and draw overlays, for AutoSegment's review report."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from .preview import preview_segmentation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from .autosegment import AutoSegmentResult, Parameter, SegmentationOutcome

UNKNOWN_GROUP = "no plate given"
CROP_PX = 256
_HEADER_PX = 16
_GAP_PX = 2
_BACKGROUND = (24, 24, 24)
_LABEL_BACKGROUND = (0, 0, 0)
_TEXT = (255, 255, 255)
_LOW_PERCENTILE = 1.0
_HIGH_PERCENTILE = 99.8
_MIN_STRIDE = 16
_STRIDE_DIVISOR = 8
_PIXELS_PER_CHAR = 7
_MAX_SLUG = 60
_SHOWN_DIFFERENCES = 4
_ROLES = ("nuclei", "cells")


@dataclass(frozen=True)
class GalleryConfig:
    """One set of settings drawn as a picture column."""

    label: str
    pipeline: str
    parameters: Mapping[str, Parameter]
    score: float
    trial: int | None
    differs: str


@dataclass(frozen=True)
class FieldChoice:
    """One field to show, and why it was picked."""

    image_id: str
    group: str
    split: str
    reason: str


@dataclass(frozen=True)
class RenderedField:
    """A written picture and the numbers printed beside it."""

    image_id: str
    group: str
    split: str
    reason: str
    file_name: str
    nuclei_count: float | None
    median_area: float | None
    coverage: float | None
    errors: tuple[str, ...]


@dataclass(frozen=True)
class ReviewGallery:
    """Everything the Markdown report needs to show the overlays."""

    folder: str
    configs: tuple[GalleryConfig, ...]
    fields: tuple[RenderedField, ...]


def _value(value: object) -> str:
    if value is None:
        return "starting setting"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _differences(
    recommended: GalleryConfig, pipeline: str, parameters: Mapping[str, Parameter]
) -> str:
    if pipeline != recommended.pipeline:
        return f"different pipeline: {pipeline}"
    changed = [
        f"{key}: {_value(parameters.get(key))}"
        for key in sorted(set(parameters) | set(recommended.parameters))
        if parameters.get(key) != recommended.parameters.get(key)
    ]
    shown = "; ".join(changed[:_SHOWN_DIFFERENCES])
    return shown + ("; ..." if len(changed) > _SHOWN_DIFFERENCES else "")


def choose_configs(result: AutoSegmentResult) -> list[GalleryConfig]:
    """The recommended settings, the baseline, an alternative, and the lowest score.

    These show the range of tested trials, not every trial. The trial log in the
    appendix lists all of them.
    """
    name = result.selected_pipeline_name
    if name is None or name not in result.candidates:
        return []
    params = dict(result.selected_parameters or {})
    scored = [
        (trial.score, trial)
        for trial in result.trial_evidence
        if trial.pipeline == name and trial.score is not None
    ]
    final = (
        "cells_tuning"
        if any(trial.phase == "cells_tuning" for _, trial in scored)
        else "tuning"
    )
    scored = [(score, trial) for score, trial in scored if trial.phase == final]
    picked = next((t for _, t in scored if dict(t.parameters) == params), None)
    configs = [
        GalleryConfig(
            "Recommended",
            name,
            params,
            result.candidates[name].score,
            None if picked is None else picked.index + 1,
            "",
        )
    ]

    def add(
        label: str,
        pipeline: str,
        parameters: Mapping[str, Parameter],
        *,
        score: float,
        trial: int | None,
    ) -> bool:
        values = dict(parameters)
        if any(
            c.pipeline == pipeline and dict(c.parameters) == values for c in configs
        ):
            return False
        differs = _differences(configs[0], pipeline, values)
        configs.append(GalleryConfig(label, pipeline, values, score, trial, differs))
        return True

    baseline = next(((s, t) for s, t in scored if t.index == 0), None)
    if baseline is not None:
        if dict(baseline[1].parameters) == params:
            configs[0] = replace(configs[0], label="Recommended (also the baseline)")
        else:
            add("Baseline", name, baseline[1].parameters, score=baseline[0], trial=1)
    others = sorted(
        ((n, t) for n, t in result.candidates.items() if n != name),
        key=lambda item: (-item[1].score, item[0]),
    )
    if others:
        other, trial = others[0]
        add("Alternative", other, trial.parameters, score=trial.score, trial=None)
    else:
        for score, row in sorted(scored, key=lambda item: (-item[0], item[1].index)):
            if add(
                "Alternative", name, row.parameters, score=score, trial=row.index + 1
            ):
                break
    if scored:
        score, low = min(scored, key=lambda item: (item[0], -item[1].index))
        add("Lowest scoring", name, low.parameters, score=score, trial=low.index + 1)
    return configs


def _recommended_counts(result: AutoSegmentResult) -> tuple[dict[str, float], set[str]]:
    trial = result.candidates.get(result.selected_pipeline_name or "")
    counts: dict[str, float] = {}
    failed: set[str] = set()
    for image_id in result.tuning_ids:
        outcome = trial.outcomes.get(image_id) if trial else None
        if outcome is None:
            failed.add(image_id)
        else:
            counts[image_id] = outcome.stats["nuclei"]["object_count"]
    held_out = {r.image_id: r for r in result.evaluations if r.phase == "held_out"}
    for image_id in result.validation_ids:
        row = held_out.get(image_id)
        stats = result.held_out_stats.get(image_id, {})
        if row is None or row.failures or "nuclei" not in stats:
            failed.add(image_id)
        else:
            counts[image_id] = stats["nuclei"]["object_count"]
    return counts, failed


def choose_fields(
    result: AutoSegmentResult, requested: Sequence[str] | None, limit: int
) -> list[FieldChoice]:
    """Pick fields that failed checks, then typical, crowded, and sparse ones."""
    split_of = dict.fromkeys(result.tuning_ids, "tuning") | dict.fromkeys(
        result.validation_ids, "held-out"
    )

    def group_of(image_id: str) -> str:
        return result.acquisition_groups.get(image_id, UNKNOWN_GROUP)

    if requested is not None:
        unknown = [i for i in requested if i not in split_of]
        if unknown:
            msg = (
                f"{unknown[0]!r} is not a field AutoSegment segmented. "
                "Choose from its tuning or held-out IDs."
            )
            raise ValueError(msg)
        order = [(i, "chosen by you") for i in dict.fromkeys(requested)]
    else:
        counts, failed = _recommended_counts(result)
        order = [(i, "failed a segmentation check") for i in sorted(failed)]
        groups: dict[str, list[str]] = defaultdict(list)
        for image_id in counts:
            groups[group_of(image_id)].append(image_id)
        ranked = {
            g: sorted(ids, key=lambda i: (counts[i], i)) for g, ids in groups.items()
        }
        names = sorted(
            ranked, key=lambda g: (all(split_of[i] == "tuning" for i in ranked[g]), g)
        )
        order += [(ranked[g][len(ranked[g]) // 2], "typical count") for g in names]
        # Hard cases next: the sparsest and most crowded fields overall, then
        # each plate's own extremes.
        everyone = sorted(counts, key=lambda i: (counts[i], i))
        if everyone:
            order += [(everyone[0], "fewest nuclei"), (everyone[-1], "most nuclei")]
        order += [(ranked[g][0], "fewest nuclei") for g in names]
        order += [(ranked[g][-1], "most nuclei") for g in names]
        unique: dict[str, str] = {}
        for image_id, why in order:
            unique.setdefault(image_id, why)
        order = list(unique.items())[:limit]
    chosen = [FieldChoice(i, group_of(i), split_of[i], why) for i, why in order]
    return sorted(chosen, key=lambda c: (c.group, c.split, c.image_id))


def _slug(image_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", image_id).strip("_")[:_MAX_SLUG] or "field"


def _gray(image: object) -> np.ndarray:
    """Stretch 1-99.8 percent to 8 bits so dim nuclei stay visible."""
    pixels = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(pixels)
    if not finite.any():
        return np.zeros(pixels.shape, dtype=np.uint8)
    low, high = np.percentile(pixels[finite], [_LOW_PERCENTILE, _HIGH_PERCENTILE])
    if high <= low:
        low, high = float(pixels[finite].min()), float(pixels[finite].max())
    if high <= low:
        return np.zeros(pixels.shape, dtype=np.uint8)
    scaled = (np.where(finite, pixels, low) - low) / (high - low) * 255
    return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8)


def _window(labels: np.ndarray | None, shape: tuple[int, int]) -> tuple[int, int, int]:
    """Top, left, and size of the crop with the most nuclei centers."""
    rows, cols = shape
    size = min(CROP_PX, rows, cols)
    center = ((rows - size) // 2, (cols - size) // 2, size)
    if labels is None or not labels.any():
        return center
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    sizes = np.bincount(ids)
    present = sizes > 0
    cy = np.bincount(ids, weights=ys, minlength=sizes.size)[present] / sizes[present]
    cx = np.bincount(ids, weights=xs, minlength=sizes.size)[present] / sizes[present]
    stride = max(_MIN_STRIDE, size // _STRIDE_DIVISOR)
    best, best_count = center, -1
    for top in range(0, rows - size + 1, stride):
        for left in range(0, cols - size + 1, stride):
            count = int(
                np.count_nonzero(
                    (cy >= top) & (cy < top + size) & (cx >= left) & (cx < left + size)
                )
            )
            if count > best_count:
                best, best_count = (top, left, size), count
    return best


def _label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, width: int) -> None:
    limit = max(1, (width - 4) // _PIXELS_PER_CHAR)
    if len(text) > limit:
        text = text[: max(1, limit - 1)] + "."
    box = draw.textbbox((x, y), text)
    draw.rectangle(box, fill=_LABEL_BACKGROUND)
    draw.text((x, y), text, fill=_TEXT)


def _picture(
    result: AutoSegmentResult,
    images: Mapping[str, Mapping[str, object]],
    choice: FieldChoice,
    configs: Sequence[GalleryConfig],
    outcomes: Sequence[SegmentationOutcome | str],
) -> Image.Image:
    gray = {
        role: _gray(images[choice.image_id][result.channels[role]]) for role in _ROLES
    }
    recommended = outcomes[0]
    top, left, size = _window(
        None if isinstance(recommended, str) else recommended.nuclei,
        gray["nuclei"].shape,
    )
    columns = ["Raw", *(config.label.split(" (")[0] for config in configs)]
    width = len(columns) * size + (len(columns) - 1) * _GAP_PX
    height = _HEADER_PX + len(_ROLES) * size + (len(_ROLES) - 1) * _GAP_PX
    canvas = Image.new("RGB", (width, height), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for column, text in enumerate(columns):
        x = column * (size + _GAP_PX)
        _label(draw, x + 2, 2, text, size)
        for row, role in enumerate(_ROLES):
            y = _HEADER_PX + row * (size + _GAP_PX)
            if column == 0:
                shown = np.repeat(gray[role][..., None], 3, axis=-1)
            elif isinstance(outcomes[column - 1], str):
                shown = None
            else:
                labels = getattr(outcomes[column - 1], role)
                shown = preview_segmentation(labels, gray[role])
            if shown is not None:
                crop = shown[top : top + size, left : left + size]
                canvas.paste(Image.fromarray(crop), (x, y))
            else:
                _label(draw, x + 2, y + 2, "could not segment", size)
            if column == 0:
                _label(draw, x + 2, y + 2, f"{role}: {result.channels[role]}", size)
    return canvas


def write_gallery(  # noqa: PLR0913, PLR0917
    result: AutoSegmentResult,
    images: Mapping[str, Mapping[str, object]],
    configs: Sequence[GalleryConfig],
    chosen: Sequence[FieldChoice],
    outcomes: Mapping[str, Mapping[str, SegmentationOutcome | str]],
    directory: Path,
) -> ReviewGallery:
    """Write one PNG per field: raw crops, then each configuration's outlines."""
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("[0-9][0-9]_*.png"):
        stale.unlink()
    rendered = []
    for number, choice in enumerate(chosen, start=1):
        per_config = [outcomes[config.label][choice.image_id] for config in configs]
        name = f"{number:02d}_{_slug(choice.image_id)}.png"
        _picture(result, images, choice, configs, per_config).save(directory / name)
        first = per_config[0]
        stats = {} if isinstance(first, str) else first.stats
        rendered.append(
            RenderedField(
                choice.image_id,
                choice.group,
                choice.split,
                choice.reason,
                name,
                stats.get("nuclei", {}).get("object_count"),
                stats.get("nuclei", {}).get("median_area"),
                stats.get("cells", {}).get("coverage_fraction"),
                tuple(
                    f"{config.label}: {item}"
                    for config, item in zip(configs, per_config, strict=True)
                    if isinstance(item, str)
                ),
            )
        )
    return ReviewGallery(directory.name, tuple(configs), tuple(rendered))
