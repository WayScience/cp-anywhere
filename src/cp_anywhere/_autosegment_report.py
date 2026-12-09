"""Text reports for the Python AutoSegment search workflow."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ._autosegment_gallery import ReviewGallery
    from .autosegment import AutoSegmentResult, _Trial, _TrialEvidence

_DECISIONS = ("Good enough", "Routine QC", "Revisit segmentation")
_ISSUES = {
    "nuclei": ("missed", "split", "merged"),
    "cells": ("missed", "split", "merged", "boundary off"),
}
_FIELD_MARK = re.compile(r"^<!-- field: (\{.*\}) -->$")
_ROLE_LINE = re.compile(r"^- (Nuclei|Cells) \(.*?\): (\[.*)$")
_CHECKED = re.compile(r"\[[xX]\]\s*([^|]+)")


def _text(value: object) -> str:
    """Keep input labels on one line and prevent Markdown HTML injection."""
    line = " ".join(str(value).splitlines())
    return (
        re.sub(r"([\\`*_\[\]<>|&])", r"\\\1", line)
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _settings(settings: Mapping[str, object]) -> list[str]:
    return [f"- `{key}`: `{value!r}`" for key, value in sorted(settings.items())] or [
        "- No overrides."
    ]


def _decision(result: AutoSegmentResult) -> list[str]:
    lines = ["## Decision", "", f"- Status: {result.status}."]
    if result.selected_pipeline_name is not None:
        name = result.selected_pipeline_name
        lines.append(f"- Selected: {name}. One configuration for all fields.")
        lines.append(
            "- This was the best tested on tuning fields, not a proven all-plate "
            "optimum."
        )
    else:
        lines.append(
            "- No configuration selected. Do not apply this run to all plates."
        )
        if result.candidates:
            lines.append(
                "- The leading configuration did not clear the held-out check."
            )
        elif result.evaluations:
            lines.append("- No trial produced eligible tuning evidence.")
        else:
            lines.append("- Too few fields passed image quality to start the search.")
    if result.fit_reference:
        lines.extend(
            [
                "- Ranking: tune nuclei first by mean one-to-one F1 (IoU ≥ 0.5). "
                "Keep those nuclei fixed while tuning cells by mean foreground Dice. "
                "Between pipelines, nuclei F1 ranks first and cell Dice breaks ties.",
                "- Dice measures foreground overlap, not cell splits or merges. "
                "Reference agreement is not an accuracy estimate unless the "
                "reference is a suitable ground truth.",
                "- Reference fitting skips the blind segmentation checks.",
            ]
        )
    else:
        lines.extend(
            [
                "- Ranking: mean nucleus count, discounted for implausible sizes "
                "when size is known, times a factor favoring cell coverage near "
                "50%. This is a plausibility score, not an accuracy estimate.",
                "- Only passing tuning fields count toward the score. A higher "
                "score on fewer fields does not mean fewer plate-wide problems.",
            ]
        )
    lines.extend(
        [
            "- Ties keep the first tested settings. Held-out fields check the "
            "leading configuration; they do not rank the alternatives.",
            "- No consensus masks or per-plate retuning were used.",
        ]
    )
    return lines


def _field_lines(
    image_id: str,
    stats: Mapping[str, Mapping[str, float]],
    failures: list[str],
    agreement: Mapping[str, float],
) -> list[str]:
    status = "; ".join(map(_text, failures)) if failures else "completed"
    lines = [f"  - {_text(image_id)}: {status}"]
    for role in ("nuclei", "cells"):
        if role in stats:
            data = stats[role]
            count = data["object_count"]
            lines.append(
                f"    - {role.capitalize()}: {count:.0f} objects; "
                f"median area {data['median_area']:.1f} px²; "
                f"coverage {data['coverage_fraction']:.1%}."
            )
    if agreement:
        lines.append(
            f"    - Reference: nuclei F1 {agreement['nuclei_f1']:.4f}; "
            f"cell Dice {agreement['cells_dice']:.4f}."
        )
    return lines


def _approach(result: AutoSegmentResult) -> list[str]:
    lines = [
        "## Approach",
        "",
        "AutoSegment checks image quality first. It compares configurations on "
        "the tuning fields, then checks the leading configuration on any "
        "held-out fields.[1]",
        "The trial budget limits the search. The random seed fixes the sequence "
        "of sampled configurations so you can run the search again.[1]",
        "",
        "## Terms in this report",
        "",
        "- Field: one microscope view. A plate can contribute several fields.",
        "- Tuning fields: images used to choose a configuration.[1]",
        "- Held-out fields: images set aside until after selection. Supply plate IDs "
        "as acquisition groups to keep fields from the same plate together.[1]",
        "- Coverage: the percentage of image pixels assigned to an object. "
        "Median area is the middle object area, in square pixels.",
        "- Threshold: an intensity cutoff for separating objects from background. "
        "A threshold floor sets the lowest permitted cutoff.[2]",
        "- Declumping: separating touching objects that look like one region. "
        "Watershed can mark boundaries between regions grown from starting points.[2]",
    ]
    if result.fit_reference:
        lines.extend(
            [
                "- Reference labels: masks supplied for comparison. They can come "
                "from another pipeline rather than from hand annotation.[1]",
                "- Intersection over union (IoU): shared area divided by total area "
                "covered by either object.[3]",
                "- Nucleus F1: twice the number of one-to-one matches divided by the "
                "total nuclei in both sets. AutoSegment uses IoU ≥ 0.5.[1][3]",
                "- Foreground Dice: twice the shared foreground area divided by the "
                "sum of both foreground areas. It ignores object IDs.[4]",
                "- F1 and Dice range from 0 to 1. Higher means more agreement.[3][4]",
                "",
                "The papers describe the metrics, not AutoSegment's search. "
                "Caicedo et al. evaluate several IoU cutoffs. "
                "AutoSegment uses one.[1][3]",
            ]
        )
    else:
        lines.append(
            "- Plausibility score: a ranking based on nuclei counts, cell coverage, "
            "and nucleus size when available. It does not use reference masks.[1]"
        )
    return lines


def _sources(*, fit_reference: bool) -> list[str]:
    lines = [
        "## Sources",
        "",
        "[1] [cp-anywhere AutoSegment: workflow and scoring]"
        "(https://raw.githubusercontent.com/WayScience/cp-anywhere/"
        "da86424d5085411a316946bc0b2c5627a56084d7/docs/autosegment.md)",
        "",
        "[2] [CellProfiler 4.2.8 manual: Object Processing]"
        "(https://cellprofiler-manual.s3.amazonaws.com/CellProfiler-4.2.8/"
        "modules/objectprocessing.html)",
    ]
    if fit_reference:
        lines.extend(
            [
                "",
                "[3] [Caicedo et al. (2019), Evaluation of Deep Learning Strategies "
                "for Nucleus Segmentation in Fluorescence Images]"
                "(https://doi.org/10.1002/cyto.a.23863)",
                "",
                "[4] [Taha and Hanbury (2015), Metrics for evaluating 3D medical "
                "image segmentation](https://doi.org/10.1186/s12880-015-0068-x)",
            ]
        )
    return lines


def _ranking(result: AutoSegmentResult) -> list[str]:
    lines = ["## How the alternatives ranked", ""]
    ranked = sorted(
        result.candidates.items(),
        key=lambda item: (
            item[1].reference_scores.get("nuclei_f1", 0.0),
            item[1].score,
        ),
        reverse=True,
    )
    for name, trial in ranked:
        score = (
            f"nuclei F1 {trial.reference_scores['nuclei_f1']:.4f}; "
            f"cell Dice {trial.score:.4f}"
            if trial.reference_scores
            else f"plausibility score {trial.score:.4f}"
        )
        lines.append(
            f"- {name}: {score}; {len(trial.outcomes)}/{len(result.tuning_ids)} "
            "eligible tuning fields."
        )
    for name in sorted(
        {trial.pipeline for trial in result.trial_evidence} - result.candidates.keys()
    ):
        lines.append(f"- {name}: no eligible configuration.")
    if not ranked:
        lines.append("No candidate scores to rank.")
    for split, scores in result.reference_scores.items():
        label = split.replace("_", " ").capitalize()
        lines.append(
            f"- {label} (leading configuration): nuclei F1 {scores['nuclei_f1']:.4f}; "
            f"cell Dice {scores['cells_dice']:.4f}."
        )
    return lines


def _tuning_field(image_id: str, selected: _Trial) -> list[str]:
    outcome = selected.outcomes.get(image_id)
    return _field_lines(
        image_id,
        outcome.stats if outcome is not None else {},
        selected.failures.get(image_id, []),
        {},
    )


def _holdout(result: AutoSegmentResult) -> list[str]:
    held_out = {
        row.image_id: row for row in result.evaluations if row.phase == "held_out"
    }
    selected = result.candidates.get(result.selected_pipeline_name or "")
    lines = [
        "## Evidence by acquisition and channel",
        "",
        "Groups are caller-supplied; ungrouped fields are listed individually."
        if result.acquisition_groups
        else "No acquisition groups supplied. The split is by field, not by plate.",
        "",
    ]
    for tuning, ids in (
        (True, result.tuning_ids),
        (False, result.validation_ids),
    ):
        split = "Tuning" if tuning else "Held out"
        lines.extend([f"### {split}", ""])
        groups: dict[str, list[str]] = defaultdict(list)
        for image_id in ids:
            groups[result.acquisition_groups.get(image_id, image_id)].append(image_id)
        if not groups:
            lines.append("- No fields in this split.")
        for group, members in sorted(groups.items()):
            if tuning and selected is not None:
                count = sum(image_id in selected.outcomes for image_id in members)
                lines.append(f"- {_text(group)}: {count}/{len(members)} eligible.")
                for image_id in members:
                    lines.extend(_tuning_field(image_id, selected))
            elif not tuning and held_out:
                rows = [held_out[i] for i in members if i in held_out]
                count = sum(not row.failures for row in rows)
                lines.append(f"- {_text(group)}: {count}/{len(members)} eligible.")
                for row in rows:
                    lines.extend(
                        _field_lines(
                            row.image_id,
                            result.held_out_stats.get(row.image_id, {}),
                            row.failures,
                            result.held_out_agreement.get(row.image_id, {}),
                        )
                    )
            else:
                lines.append(f"- {_text(group)}: {len(members)} fields; not scored.")
        lines.append("")
    return lines


def _trials(result: AutoSegmentResult) -> list[str]:
    lines = [
        "## Trial history",
        "",
        "Settings were tested together. To attribute a gain to one setting, "
        "compare one change at a time.",
        "",
    ]
    groups: dict[tuple[str, str], list[_TrialEvidence]] = defaultdict(list)
    for trial in result.trial_evidence:
        groups[trial.pipeline, trial.phase].append(trial)
    for (name, phase), trials in groups.items():
        phase_label = phase.replace("_", " ")
        eligible = [trial for trial in trials if trial.score is not None]
        best = max(eligible, key=lambda trial: float(trial.score or 0.0), default=None)
        for trial in trials:
            score = "not ranked" if trial.score is None else f"score {trial.score:.6g}"
            count = f"{trial.passed}/{len(result.tuning_ids)}"
            decision = (
                " — best in this stage for this pipeline" if trial is best else ""
            )
            lines.extend(
                [
                    f"### Trial {trial.index + 1}: {name}, {phase_label}{decision}",
                    "",
                    f"- {count} eligible fields; {score}.",
                ]
            )
            lines.extend(
                f"- {_text(image_id)}: {'; '.join(map(_text, failures))}"
                for image_id, failures in sorted(trial.failures.items())
            )
            lines.extend(_settings(trial.parameters))
            lines.append("")
    if not groups:
        lines.append("No trials recorded.")
    return lines


def _boxes(options: tuple[str, ...]) -> str:
    return " | ".join(f"[ ] {option}" for option in options)


def _demote(lines: list[str]) -> list[str]:
    """Move every heading one level down so the pictures can lead."""
    return [f"#{line}" if line.startswith("#") else line for line in lines]


def _recommendation(result: AutoSegmentResult) -> list[str]:
    lines = ["## Recommendation", ""]
    name = result.selected_pipeline_name
    if name is None:
        return [
            *lines,
            f"- No configuration was selected (status: {result.status}). "
            "The appendix gives the reasons.",
        ]
    selected = dict(result.selected_parameters or {})
    trial = next(
        (
            t
            for t in result.trial_evidence
            if t.pipeline == name
            and t.score is not None
            and dict(t.parameters) == selected
        ),
        None,
    )
    where = f", trial {trial.index + 1}" if trial else ""
    basis = (
        "the best agreement with the supplied reference masks among the tested "
        "configurations. Agreement is not accuracy"
        if result.fit_reference
        else "the highest plausibility score among the tested configurations. "
        "The score is not accuracy"
    )
    lines.append(
        f"- Start with one fixed configuration: **{_text(name)}**{where}. "
        f"It had {basis}."
    )
    chosen = result.candidates[name]
    held_rows = [r for r in result.evaluations if r.phase == "held_out"]
    held_ok = sum(not row.failures for row in held_rows)
    held = (
        f"{held_ok}/{len(result.validation_ids)} held-out fields"
        if result.validation_ids
        else "no held-out fields"
    )
    screened = len(result.stage0.rejected) + len(result.stage0.review)
    lines.append(
        f"- It passed the segmentation checks on {len(chosen.outcomes)}/"
        f"{len(result.tuning_ids)} tuning fields and {held}. "
        f"{screened} fields did not pass the image-quality screen."
    )
    lines.append(
        "- Scores rank settings; they do not show that the masks are correct. "
        "Use the pictures to decide whether the remaining errors are small enough "
        "for your single-cell QC."
    )
    return lines


def _field_mark(image_id: str, group: str, split: str) -> str:
    payload = json.dumps({"id": image_id, "group": group, "split": split})
    # Keep the JSON valid, but never let it contain a Markdown comment end.
    return "<!-- field: " + payload.replace("--", "-\\u002d") + " -->"


def _review(
    result: AutoSegmentResult, gallery: ReviewGallery | None, overlay_note: str
) -> list[str]:
    lines = ["## Review the segmentations", ""]
    if gallery is None:
        return [*lines, overlay_note]
    labels = ", ".join(config.label for config in gallery.configs)
    lines.extend(
        [
            "Each picture shows one field cropped at full resolution where the most "
            "nuclei sit: the raw image, then the same crop under each "
            f"configuration ({labels}). Rows are the nuclei and cells channels. "
            "Look for missed nuclei, splits, merges, and cell outlines that miss "
            "the signal. Fields cover each plate: typical, most and fewest nuclei, "
            "and any that failed a check.",
            "",
            "| Column | Pipeline | Trial | Score | How it differs from Recommended |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for config in gallery.configs:
        trial = "-" if config.trial is None else str(config.trial)
        lines.append(
            f"| {_text(config.label)} | {_text(config.pipeline)} | {trial} | "
            f"{config.score:.4g} | {_text(config.differs) or '-'} |"
        )
    lines.append("")
    folder = quote(gallery.folder)
    for field in gallery.fields:
        stats = (
            f"{field.nuclei_count:.0f} nuclei, median area {field.median_area:.0f} "
            f"px², cell coverage {field.coverage:.0%} under the recommended settings."
            if field.nuclei_count is not None
            and field.median_area is not None
            and field.coverage is not None
            else "The recommended settings could not be run on this field."
        )
        lines.extend(
            [
                _field_mark(field.image_id, field.group, field.split),
                f"### {_text(field.group)} · {_text(field.image_id)} "
                f"({field.split}; {field.reason})",
                "",
                f"![{_text(field.image_id)}: raw, then {_text(labels)}]"
                f"({folder}/{quote(field.file_name)})",
                "",
                stats,
                *(f"- Could not segment: {_text(error)}" for error in field.errors),
                "",
                f"- Decision: {_boxes(_DECISIONS)}",
                *(
                    f"- {role.capitalize()} ({_text(result.channels[role])}): "
                    f"{_boxes(options)}"
                    for role, options in _ISSUES.items()
                ),
                "",
            ]
        )
    return lines


def _checked(line: str) -> list[str]:
    return [match.strip().lower() for match in _CHECKED.findall(line)]


def summarize_field_review(path: str | Path) -> dict[str, Any]:
    """Count the boxes a reviewer checked in a Markdown report, by plate.

    Returns ``{"fields": {id: {...}}, "by_plate": {plate: {...}}}``. Each field
    has its plate, split, decision (or ``None`` if unmarked), and the checked
    issues for the nuclei and cells channels. Each plate lists how many fields
    it has, the decisions made, and how often each issue was marked.

    Raises:
        ValueError: If a field has more than one decision checked.
    """
    fields: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    field_id = ""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        mark = _FIELD_MARK.match(line)
        role = _ROLE_LINE.match(line)
        if mark:
            meta = json.loads(mark.group(1))
            field_id = meta["id"]
            current = {
                "plate": meta["group"],
                "split": meta["split"],
                "decision": None,
                "issues": {"nuclei": [], "cells": []},
            }
            fields[field_id] = current
        elif current is not None and line.startswith("- Decision:"):
            checked = _checked(line)
            if len(checked) > 1:
                msg = f"field {field_id!r}: more than one decision is checked"
                raise ValueError(msg)
            current["decision"] = checked[0] if checked else None
        elif current is not None and role:
            current["issues"][role.group(1).lower()] = _checked(line)
    by_plate: dict[str, dict[str, Any]] = {}
    for row in fields.values():
        plate = by_plate.setdefault(
            row["plate"],
            {
                "fields": 0,
                "decisions": Counter(
                    {d.lower(): 0 for d in (*_DECISIONS, "not reviewed")}
                ),
                "issues": Counter(),
            },
        )
        plate["fields"] += 1
        plate["decisions"][row["decision"] or "not reviewed"] += 1
        for kind, found in row["issues"].items():
            plate["issues"].update(f"{kind} {issue}" for issue in found)
    for plate in by_plate.values():
        plate["decisions"] = dict(plate["decisions"])
        plate["issues"] = dict(plate["issues"])
    return {"fields": fields, "by_plate": by_plate}


def render_decision_report(
    result: AutoSegmentResult,
    *,
    seeded_settings: tuple[Mapping[str, object], Mapping[str, object]] | None,
    gallery: ReviewGallery | None = None,
    overlay_note: str = "",
) -> str:
    """Lead with the pictures; keep how the decision was made in an appendix."""
    lines = [
        "# cp-anywhere AutoSegment review",
        "",
        *_recommendation(result),
        "",
        *_review(result, gallery, overlay_note),
        "## Appendix: how the decision was made",
        "",
        *_demote(_appendix(result, seeded_settings)),
    ]
    return "\n".join(lines) + "\n"


def _appendix(
    result: AutoSegmentResult,
    seeded_settings: tuple[Mapping[str, object], Mapping[str, object]] | None,
) -> list[str]:
    """Explain the existing selection without changing the ranking or masks."""
    lines = [
        *_decision(result),
        "",
        *_approach(result),
        "",
        *_ranking(result),
        "",
    ]
    lines.extend(
        [
            "## Selected configuration",
            "",
            f"- Nuclei: {_text(result.channels.get('nuclei', 'not supplied'))}.",
            f"- Cells: {_text(result.channels.get('cells', 'not supplied'))}.",
            "- Cytoplasm uses the nuclei and cell masks; it is not fitted separately.",
            f"- Nucleus size source: {result.size.source}.",
            f"- Exclude border nuclei: {result.policy.nuclei_exclude_border}.",
            f"- Discard edge cells: {result.policy.cells_discard_edge}.",
            "",
        ]
    )
    if result.selected_parameters is not None:
        if seeded_settings is None:
            lines.extend(_settings(result.selected_parameters))
        else:
            for label, settings in zip(
                ("Nuclei", "Cells"), seeded_settings, strict=True
            ):
                lines.extend(
                    [
                        f"### {label}: effective CellProfiler settings",
                        "",
                        *_settings(settings),
                        "",
                    ]
                )
    lines.extend(["", "## Image quality before segmentation", ""])
    gate = result.stage0
    lines.append(
        f"Profile: {_text(gate.profile_name)} ({_text(gate.profile_version)}). "
        f"Accepted: {len(gate.accepted)}; rejected: {len(gate.rejected)}; "
        f"review: {len(gate.review)}."
    )
    for report in result.stage0.reports:
        lines.extend(["", f"- {_text(report.image_id)}: {report.status.name.lower()}."])
        lines.extend(f"  - {_text(reason.detail)}" for reason in report.reasons)
        lines.extend(
            f"  - {_text(key)}: {value:.6g}"
            for key, value in sorted(report.metrics.items())
        )
        lines.extend(
            f"  - Failed criterion: {_text(key)}"
            for key, failed in sorted(report.criteria_failed.items())
            if failed
        )
    lines.extend(["", *_holdout(result), "## Next step", ""])
    lines.append(
        "Review overlays on held-out plates, including dim and crowded fields. "
        "Check missed nuclei, splits, merges, and cell boundaries. Compare plate "
        "failure rates before adopting one configuration. Consider consensus only "
        "if the single-method baseline leaves systematic errors."
    )
    lines.extend(["", *_trials(result), "## Reproducibility", ""])
    lines.append(
        f"cp-anywhere {result.cp_anywhere_version}; search seed {result.seed}."
    )
    lines.append(f"Human review: {result.review.review_mode}; {result.review.status}.")
    lines.extend(
        f"- {_text(json.dumps(decision))}" for decision in result.review.decisions
    )
    lines.extend(["", *_sources(fit_reference=result.fit_reference)])
    return lines
