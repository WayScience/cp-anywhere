"""Check the visual review gallery in AutoSegment Markdown reports."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from cp_anywhere import autosegment, quality
from cp_anywhere._autosegment_gallery import choose_configs, choose_fields

if TYPE_CHECKING:
    from pathlib import Path

_CENTERS = [(12, 12), (12, 36), (36, 12), (36, 36)]
_PANEL = 48
_FIELDS = ("a1", "a2", "b1", "b2")
_GROUPS = {"a1": "plate-a", "a2": "plate-a", "b1": "plate-b", "b2": "plate-b"}
_MAX_FIELDS = 3
_MIN_COLUMNS = 3
_PLATE_A_FIELDS = 2
_REVIEWED_FIELDS = 2


def _bump(radius: float) -> np.ndarray:
    ys, xs = np.mgrid[0:_PANEL, 0:_PANEL]
    field = np.full((_PANEL, _PANEL), 0.05)
    for cy, cx in _CENTERS:
        field += np.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * radius**2)))
    return np.clip(field, 0.0, 1.0).astype(np.float32)


def _images() -> dict[str, dict[str, np.ndarray]]:
    return {name: {"DNA": _bump(3.5), "AGP": _bump(9.0)} for name in _FIELDS}


def _profile() -> quality.QcProfile:
    return quality.QcProfile.from_criteria(
        name="test",
        version="v1",
        criteria=[
            quality.QcCriterion(channel="DNA", metric="PercentMaximal", maximum=99.0)
        ],
    )


def _run() -> autosegment.AutoSegmentResult:
    return autosegment.auto(
        _images(),
        channels={"nuclei": "DNA", "cells": "AGP"},
        quality_profile=_profile(),
        acquisition_groups=_GROUPS,
        trials=4,
        seed=3,
    )


@pytest.fixture(scope="module")
def result() -> autosegment.AutoSegmentResult:
    return _run()


def test_markdown_report_leads_with_overlays_and_a_review_form(
    result: autosegment.AutoSegmentResult, tmp_path: Path
) -> None:
    report = tmp_path / "review.md"
    result.report(report, images=_images(), max_fields=_MAX_FIELDS)
    text = report.read_text()

    assert text.index("## Recommendation") < text.index("## Review the segmentations")
    assert text.index("## Review the segmentations") < text.index("## Appendix")
    assert "plausibility score" in text
    assert "not accuracy" in text
    assert "Recommended" in text
    assert "baseline" in text.lower()
    links = re.findall(r"!\[[^\]]*\]\(([^)]+\.png)\)", text)
    assert 1 <= len(links) <= _MAX_FIELDS
    for link in links:
        picture = Image.open(report.parent / link)
        assert picture.size[0] >= _MIN_COLUMNS * _PANEL // 2
    assert text.count("- Decision: [ ] Good enough | [ ] Routine QC") == len(links)
    assert text.count("- Nuclei (DNA): [ ] missed") == len(links)
    assert text.count("- Cells (AGP): [ ] missed") == len(links)
    # The long explanation moved behind the pictures.
    assert text.index("## Review the segmentations") < text.index("Held-out fields:")


def test_text_report_and_missing_images_do_not_write_pictures(
    result: autosegment.AutoSegmentResult, tmp_path: Path
) -> None:
    plain = tmp_path / "review.txt"
    result.report(plain, images=_images())
    assert "![" not in plain.read_text()
    assert not list(tmp_path.glob("*_overlays"))

    without = tmp_path / "bare.md"
    result.report(without)
    text = without.read_text()
    assert "pass `images=`" in text
    assert "![" not in text
    assert not list(tmp_path.glob("bare_overlays"))


def test_chosen_fields_override_and_unsafe_ids_stay_inside_the_folder(
    tmp_path: Path,
) -> None:
    images = {name.replace("a1", "../a/1"): value for name, value in _images().items()}
    groups: dict[str, str] = {
        name.replace("a1", "../a/1"): _GROUPS[name] for name in _FIELDS
    }
    unsafe = autosegment.auto(
        images,
        channels={"nuclei": "DNA", "cells": "AGP"},
        quality_profile=_profile(),
        acquisition_groups=groups,
        trials=3,
        seed=3,
    )
    report = tmp_path / "unsafe.md"
    unsafe.report(report, images=images, fields=["../a/1"])
    written = list((tmp_path / "unsafe_overlays").glob("*.png"))
    assert len(written) == 1
    assert written[0].resolve().parent == (tmp_path / "unsafe_overlays").resolve()
    assert "../a/1" in report.read_text()

    with pytest.raises(ValueError, match="not-a-field"):
        unsafe.report(tmp_path / "bad.md", images=images, fields=["not-a-field"])


def test_gallery_is_reproducible_and_does_not_change_the_selection(
    result: autosegment.AutoSegmentResult, tmp_path: Path
) -> None:
    before = (result.selected_pipeline_name, dict(result.selected_parameters or {}))
    first, second = tmp_path / "one.md", tmp_path / "two.md"
    result.report(first, images=_images(), max_fields=_MAX_FIELDS)
    result.report(second, images=_images(), max_fields=_MAX_FIELDS)

    pictures_one = sorted((tmp_path / "one_overlays").glob("*.png"))
    pictures_two = sorted((tmp_path / "two_overlays").glob("*.png"))
    assert [p.name for p in pictures_one] == [p.name for p in pictures_two]
    for one, two in zip(pictures_one, pictures_two, strict=True):
        assert one.read_bytes() == two.read_bytes()
    assert before == (
        result.selected_pipeline_name,
        dict(result.selected_parameters or {}),
    )


def test_review_marks_are_counted_by_plate_and_channel(
    result: autosegment.AutoSegmentResult, tmp_path: Path
) -> None:
    report = tmp_path / "marked.md"
    result.report(report, images=_images(), fields=["a1", "a2", "b1"])
    lines = report.read_text().splitlines()
    decisions = [i for i, line in enumerate(lines) if line.startswith("- Decision:")]
    lines[decisions[0]] = lines[decisions[0]].replace("[ ] Good", "[x] Good")
    lines[decisions[1]] = lines[decisions[1]].replace("[ ] Routine", "[x] Routine")
    nuclei = next(i for i, line in enumerate(lines) if line.startswith("- Nuclei"))
    lines[nuclei] = lines[nuclei].replace("[ ] missed", "[x] missed")
    for i, line in enumerate(lines):
        if line.startswith("- Cells"):
            lines[i] = line.replace("[ ] boundary", "[x] boundary")
    text = "\n".join(lines) + "\n"
    report.write_text(text)

    summary = autosegment.summarize_field_review(report)

    assert summary["by_plate"]["plate-a"]["fields"] == _PLATE_A_FIELDS
    assert summary["by_plate"]["plate-b"]["fields"] == 1
    decided = [row["decision"] for row in summary["fields"].values()]
    assert (
        decided.count("good enough") + decided.count("routine qc") == _REVIEWED_FIELDS
    )
    assert decided.count(None) == 1
    issues = {key for plate in summary["by_plate"].values() for key in plate["issues"]}
    assert "nuclei missed" in issues
    assert "cells boundary off" in issues


def test_two_checked_decisions_for_one_field_are_rejected(
    result: autosegment.AutoSegmentResult, tmp_path: Path
) -> None:
    report = tmp_path / "conflict.md"
    result.report(report, images=_images(), fields=["a1"])
    text = report.read_text().replace(
        "- Decision: [ ] Good enough | [ ] Routine QC | [ ] Revisit",
        "- Decision: [x] Good enough | [x] Routine QC | [ ] Revisit",
    )
    report.write_text(text)
    with pytest.raises(ValueError, match="a1"):
        autosegment.summarize_field_review(report)


def test_hard_cases_are_shown_before_every_plate_repeats(
    result: autosegment.AutoSegmentResult,
) -> None:
    picked = choose_fields(result, None, 3)
    assert len(picked) == _MAX_FIELDS
    assert {c.reason for c in picked} & {"fewest nuclei", "most nuclei"}


def test_baseline_columns_name_the_starting_settings(
    result: autosegment.AutoSegmentResult,
) -> None:
    differences = " ".join(config.differs for config in choose_configs(result))
    assert "None" not in differences
