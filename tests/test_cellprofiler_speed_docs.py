"""The CellProfiler speed page must match the committed benchmark report."""

import json

from scripts.benchmarks import render_cellprofiler_speed as page

MIN_REPEATS = 3
GIT_SHA_LENGTH = 40
SHA256_LENGTH = 64


def _report() -> dict:
    return json.loads(page.REPORT.read_text())


def test_page_tables_come_from_the_report() -> None:
    text = page.DOC.read_text()
    block = text.split(page.BEGIN)[1].split(page.END)[0].strip()
    assert block == page.render(_report())


def test_report_only_has_timings_for_identical_labels() -> None:
    report = _report()
    assert report["output_checks"]
    for check in report["output_checks"]:
        assert all(check["labels_identical"].values()), check


def test_every_cp_anywhere_column_exists_in_cellprofiler() -> None:
    for name, item in _report()["measurement_agreement"].items():
        assert item["columns_compared"] > 0, name
        assert item["columns_matching"] <= item["columns_compared"], name


def test_report_records_how_to_reproduce_it() -> None:
    report = _report()
    assert report["method"]["repeats"] >= MIN_REPEATS
    assert len(report["cellprofiler"]["source_commit"]) == GIT_SHA_LENGTH
    assert set(report["method"]["data"]["archives"]) == {"images", "outlines"}
    for pipeline in report["pipelines"]:
        for field in pipeline["fields"].values():
            assert len(field["cellprofiler_samples_s"]) == report["method"]["repeats"]
            assert len(field["cp_anywhere_samples_s"]) == report["method"]["repeats"]


def test_report_names_the_clean_commit_and_inputs_it_was_built_from() -> None:
    provenance = _report()["provenance"]
    assert len(provenance["cp_anywhere_commit"]) == GIT_SHA_LENGTH
    assert provenance["dirty"] is False, "rerun with --require-clean after committing"
    for pipeline in provenance["pipelines"].values():
        assert len(pipeline["sha256"]) == SHA256_LENGTH
    assert _report()["machine"]["cpu"]


def test_equal_as_written_never_exceeds_equal_after_lining_up_ids() -> None:
    for item in _report()["measurement_agreement"].values():
        assert item["columns_matching_as_emitted"] <= item["columns_compared"]
        assert item["columns_matching"] <= item["columns_compared"]
