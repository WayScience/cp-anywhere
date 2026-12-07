"""Check FlagImage object, rules, and last-cycle behavior against CellProfiler 4.2.8.

The fixtures come from ``scripts/cppipe/generate_flag_image_sources.py``, which
drives the real ``FlagImage`` module and the real ``Rules`` class.
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from typing_extensions import cast

from cp_anywhere import run_batch
from cp_anywhere.cppipe import CppipeError, Pipeline, load_pipeline
from cp_anywhere.flag_rules import (
    closest_measurement_name,
    parse_rules,
    score_rules,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/cppipe/flag_image"
HEADER = (
    "CellProfiler Pipeline: http://www.cellprofiler.org\nVersion:5\n"
    "DateRevision:428\nGitHash:\nModuleCount:1\nHasImagePlaneDetails:False\n\n"
)


@cache
def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def decode(value: object) -> object:
    if value == "NaN":
        return math.nan
    if value == "Infinity":
        return math.inf
    if value == "-Infinity":
        return -math.inf
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        return {key: decode(item) for key, item in value.items()}
    return value


def load_body(tmp_path: Path, body: str, **options: object) -> Pipeline:
    path = tmp_path / "case.cppipe"
    path.write_text(HEADER + body + "\n", encoding="utf-8")
    return load_pipeline(path, **options)  # ty: ignore[invalid-argument-type]


def rules_text(*names: str) -> dict[str, str]:
    return {name: (FIXTURES / name).read_text(encoding="utf-8") for name in names}


def test_rules_parser_matches_cellprofiler() -> None:
    for case in fixture("rules_parse")["cases"]:
        expected = case["expected"]
        if "error" in expected:
            with pytest.raises(ValueError):
                parse_rules(case["text"])
            continue
        rules = parse_rules(case["text"])
        assert len(rules) == len(expected["rules"]), case["text"]
        for rule, want in zip(rules, expected["rules"], strict=True):
            assert (rule.object_name, rule.feature, rule.comparitor) == (
                want["object"],
                want["feature"],
                want["comparitor"],
            )
            np.testing.assert_array_equal(rule.threshold, decode(want["threshold"]))
            assert len(rule.weights) == len(want["weights"])
            for row, want_row in zip(rule.weights, want["weights"], strict=True):
                np.testing.assert_array_equal(row, decode(want_row))


def test_fuzzy_names_match_cellprofiler() -> None:
    cases = fixture("fuzzy")["cases"]
    assert any(case["expected"] for case in cases)
    for case in cases:
        got = closest_measurement_name(
            [tuple(column) for column in case["columns"]],
            case["object"],
            case["feature"],
            full=case["full"],
            allow_fuzzy=case["fuzzy"],
        )
        assert got == case["expected"], case


def test_rule_scores_match_cellprofiler() -> None:
    for case in fixture("rules_score")["cases"]:
        rules = parse_rules(rules_text(case["rules"])[case["rules"]])
        table: dict[str, dict[str, object]] = cast(dict, decode(case["table"]))
        expected = case["expected"]
        if "error" in expected:
            with pytest.raises(ValueError):
                score_rules(rules, table, allow_fuzzy=case["fuzzy"])
            continue
        got = score_rules(rules, table, allow_fuzzy=case["fuzzy"])
        np.testing.assert_array_equal(
            got, cast(list[float], decode(expected["scores"]))[0]
        )


def test_object_tables_match_cellprofiler(tmp_path: Path) -> None:
    for case in fixture("object_tables")["cases"]:
        pipeline = load_body(tmp_path, case["body"])
        (step,) = pipeline.flag_image_steps
        table = cast(dict[str, dict[str, object]], decode(case["table"]))
        objects = {
            name: {k: np.asarray(v, dtype=float) for k, v in columns.items()}
            for name, columns in table.items()
            if name != "Image"
        }
        stats = cast(dict[str, float], decode(case["stats"]))
        values = objects["Nuclei"]["AreaShape_Area"]
        if len(values):
            assert np.mean(values) == stats["mean"] or math.isnan(stats["mean"])
        flags, skip = step.evaluate(table.get("Image", {}), objects=objects)
        assert (flags, skip) == (
            case["expected"]["flags"],
            case["expected"]["skip"],
        ), case["body"]


def test_last_cycle_skip_matches_cellprofiler(tmp_path: Path) -> None:
    cases = fixture("last_cycle")["cases"]
    for case in cases:
        step = load_body(tmp_path, case["body"]).flag_image_steps[0]
        position, length = case["group"]
        got = step.evaluate(case["table"]["Image"], last_image_set=position == length)
        assert got == (case["expected"]["flags"], case["expected"]["skip"])
    assert {c["expected"]["skip"] for c in cases} == {False, True}


def test_rules_flags_match_cellprofiler(tmp_path: Path) -> None:
    data = fixture("rules_flags")
    errors = 0
    for case in data["cases"]:
        pipeline_case = data["pipelines"][case["pipeline"]]
        step = load_body(
            tmp_path, pipeline_case["body"], rules_directory=FIXTURES
        ).flag_image_steps[0]
        table = cast(dict[str, float | int], cast(dict, decode(case["table"]))["Image"])
        if "error" in case["expected"]:
            errors += 1
            with pytest.raises(CppipeError):
                step.evaluate(table, rules=rules_text(pipeline_case["rules_file"]))
            continue
        got = step.evaluate(table, rules=rules_text(pipeline_case["rules_file"]))
        assert got == (case["expected"]["flags"], case["expected"]["skip"]), case
    assert errors


def test_pipeline_flags_match_cellprofiler(tmp_path: Path) -> None:
    data = fixture("end_to_end")
    for case in data["cases"]:
        path = tmp_path / f"{case['pipeline']}.cppipe"
        path.write_text(data["pipelines"][case["pipeline"]], encoding="utf-8")
        pipeline = load_pipeline(path, rules_directory=FIXTURES)
        labels = np.asarray(case["labels"], dtype=np.uint32)
        pixels = np.asarray(case["pixels"], dtype=np.uint8)
        last = case["group"] is not None and case["group"][0] == case["group"][1]
        result = pipeline.run_detailed(
            {"DNA": pixels}, objects={"Nuclei": labels}, last_image_set=last
        )
        assert result.skipped == case["expected"]["skip"], case["pipeline"]
        assert result.measurements is not None
        image = result.measurements.features["Image"]
        for name, value in case["expected"]["flags"].items():
            assert image[name] == value, (case["pipeline"], name)


def test_loaded_rules_can_be_replaced_per_run(tmp_path: Path) -> None:
    data = fixture("rules_flags")
    key = "ties_c1_exact"
    pipeline = load_body(
        tmp_path, data["pipelines"][key]["body"], rules_directory=FIXTURES
    )
    assert pipeline.rules_text["ties.txt"] == (FIXTURES / "ties.txt").read_text()
    table = {
        "Intensity_MeanIntensity_DNA": 0.4,
        "Intensity_MaxIntensity_DNA": 0.6,
    }
    other = "IF (Image_Intensity_MeanIntensity_DNA < 0.5, [-5, 5], [5, -5])\n"
    (step,) = pipeline.flag_image_steps
    assert step.evaluate(table, rules=pipeline.rules_text)[0] == {"QC_Rule": 1}
    assert step.evaluate(table, rules={"ties.txt": other})[0] == {"QC_Rule": 0}
    with pytest.raises(CppipeError, match=r"ties\.txt"):
        step.evaluate(table, rules={})


def test_classifier_source_is_rejected(tmp_path: Path) -> None:
    body = fixture("rules_flags")["pipelines"]["slope_c1_exact"]["body"]
    assert "Flag is based on:Rules" in body
    body = body.replace("Flag is based on:Rules", "Flag is based on:Classifier")
    with pytest.raises(CppipeError, match=r"FlagImage.*Classifier"):
        load_body(tmp_path, body, rules_directory=FIXTURES)


def test_rules_file_location_is_explicit(tmp_path: Path) -> None:
    body = fixture("rules_flags")["pipelines"]["slope_c1_exact"]["body"]
    # Default: the file sits next to the pipeline.
    with pytest.raises(CppipeError, match=r"slope\.txt"):
        load_body(tmp_path, body)
    (tmp_path / "slope.txt").write_text((FIXTURES / "slope.txt").read_text())
    assert load_body(tmp_path, body).rules_text["slope.txt"]
    # A directory named inside the pipeline must stay under the base folder.
    for bad in ("Elsewhere...|/etc", "Default Input Folder sub-folder|../x"):
        escaped = body.replace("Default Input Folder|", bad)
        with pytest.raises(CppipeError, match=r"FlagImage.*(folder|directory)"):
            load_body(tmp_path, escaped)
    # An explicit caller folder replaces the setting.
    escaped = body.replace("Default Input Folder|", "Elsewhere...|/etc")
    assert load_body(tmp_path, escaped, rules_directory=FIXTURES).rules_text
    # Rules that describe objects are rejected when a flag is evaluated,
    # like CellProfiler's scoring does.
    objects = fixture("rules_flags")["pipelines"]["objects_c1_exact"]["body"]
    step = load_body(tmp_path, objects, rules_directory=FIXTURES).flag_image_steps[0]
    with pytest.raises(CppipeError, match="objects"):
        step.evaluate(
            {},
            rules={"objects.txt": (FIXTURES / "objects.txt").read_text()},
        )


def test_object_flag_must_follow_measurement_modules(tmp_path: Path) -> None:
    data = fixture("end_to_end")
    text = next(
        t for t in data["pipelines"].values() if "Measurements for all objects" in t
    )
    header, intensity, shape, flag = text.split("\n\n")[:4]
    assert flag.startswith("FlagImage")
    path = tmp_path / "early.cppipe"
    path.write_text("\n\n".join([header, intensity, flag, shape]), encoding="utf-8")
    with pytest.raises(
        CppipeError, match=r"MeasureObjectSizeShape cannot follow a FlagImage"
    ):
        load_pipeline(path, rules_directory=FIXTURES)
    # Nothing that measures or prepares images may follow a late FlagImage.
    path.write_text("\n\n".join([header, shape, flag, intensity]), encoding="utf-8")
    with pytest.raises(
        CppipeError, match=r"MeasureImageIntensity cannot follow a FlagImage"
    ):
        load_pipeline(path, rules_directory=FIXTURES)


def test_late_flag_keeps_measurements_when_it_skips(tmp_path: Path) -> None:
    data = fixture("end_to_end")
    case = next(
        c
        for c in data["cases"]
        if c["expected"]["skip"]
        and "Measurements for all" in data["pipelines"][c["pipeline"]]
    )
    path = tmp_path / "skip.cppipe"
    path.write_text(data["pipelines"][case["pipeline"]], encoding="utf-8")
    pipeline = load_pipeline(path, rules_directory=FIXTURES)
    result = pipeline.run_detailed(
        {"DNA": np.asarray(case["pixels"], dtype=np.uint8)},
        objects={"Nuclei": np.asarray(case["labels"], dtype=np.uint32)},
    )
    assert result.skipped
    assert result.measurements is not None
    assert "AreaShape_Area" in result.measurements.features["Nuclei"]


def test_run_batch_marks_the_last_image_set(tmp_path: Path) -> None:
    quality = (
        Path(__file__).resolve().parents[2]
        / "fixtures/cppipe/image_quality/quality_flag.cppipe"
    ).read_text(encoding="utf-8")
    assert "Skip image set if flagged?:Yes" in quality
    flagged = quality.replace(
        "Ignore flag skips on last cycle?:No", "Ignore flag skips on last cycle?:Yes"
    )
    assert flagged != quality
    path = tmp_path / "last.cppipe"
    path.write_text(flagged, encoding="utf-8")
    pixels = np.full((64, 80), 0.25, dtype=np.float32)
    sets = {name: {"DNA": pixels} for name in ("a", "b", "c")}
    assert [r.skipped for r in run_batch(path, sets)] == [True, True, False]
    # With the setting off, every flagged set is skipped.
    path.write_text(quality, encoding="utf-8")
    assert [r.skipped for r in run_batch(path, sets)] == [True, True, True]
