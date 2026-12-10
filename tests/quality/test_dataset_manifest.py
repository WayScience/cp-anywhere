"""The committed dataset manifests are sound, and the validator catches bad ones."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from scripts.validation import dataset_manifest as manifests

_FOLDER = Path(__file__).resolve().parents[2] / "benchmarks" / "datasets" / "manifests"
_FILES = sorted(_FOLDER.glob("*.json"))


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.stem)
def test_committed_manifests_are_sound(path: Path) -> None:
    assert manifests.validate(manifests.load(path)) == []


def _good() -> dict[str, Any]:
    return copy.deepcopy(manifests.load(_FOLDER / "helacytonuc.json"))


def test_there_are_manifests_to_check() -> None:
    assert {p.stem for p in _FILES} >= {"helacytonuc", "bbbc007", "bbbc020"}


def test_a_missing_license_is_reported() -> None:
    manifest = _good()
    manifest["license"] = ""
    assert any("license" in problem for problem in manifests.validate(manifest))


def test_a_task_cannot_be_supported_without_its_reference() -> None:
    manifest = _good()
    manifest["annotations"]["nuclei"] = {
        "present": False,
        "kind": "none",
        "provenance": "none",
        "format": "",
        "notes": "",
    }
    problems = manifests.validate(manifest)
    assert any("nuclear_segmentation" in p for p in problems)
    assert any("secondary_with_reference_nuclei" in p for p in problems)


def test_an_unsupported_task_needs_a_reason() -> None:
    manifest = _good()
    manifest["supported_tasks"]["cytoplasm_segmentation"]["reason"] = ""
    assert any("cytoplasm_segmentation" in p for p in manifests.validate(manifest))


def test_a_downloadable_archive_needs_a_checksum() -> None:
    manifest = _good()
    manifest["access"]["archives"][0]["sha256"] = "abc"
    assert any("SHA-256" in p for p in manifests.validate(manifest))
    manifest["access"]["archives"][0]["pinned_members"] = "bbbc006_pins.json"
    assert manifests.validate(manifest) == []


def test_present_and_kind_must_agree() -> None:
    manifest = _good()
    manifest["annotations"]["cells"]["kind"] = "none"
    assert any("disagree" in p for p in manifests.validate(manifest))


def test_a_missing_task_is_reported() -> None:
    manifest = _good()
    del manifest["supported_tasks"]["end_to_end"]
    assert any("end_to_end" in p for p in manifests.validate(manifest))
