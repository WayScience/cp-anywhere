"""Check MeasureImageQuality intensity and threshold columns against CP 4.2.8."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere.cppipe import CppipeError, load_pipeline

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/cppipe/image_quality"
ORACLE = json.loads((FIXTURES / "quality_thresholds.json").read_text())


def _images() -> dict[str, np.ndarray]:
    return {
        name: np.load(FIXTURES / f"quality_thresholds.{name}.npy")
        for name in ("DNA", "Actin")
    }


@pytest.mark.parametrize("label", ["explicit", "all"])
def test_intensity_and_threshold_columns_match_cellprofiler(label: str) -> None:
    pipeline = load_pipeline(FIXTURES / f"quality_thresholds_{label}.cppipe")
    assert pipeline.skipped_modules == []
    result = pipeline.run_detailed(_images())
    assert result.measurements is not None
    columns = result.measurements.features["Image"]
    expected = ORACLE[label]
    assert columns.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_allclose(
            columns[name], value, rtol=1e-9, atol=1e-10, err_msg=name
        )
    # Counts are exact.
    assert columns["ImageQuality_TotalArea_DNA"] == 1760


def test_all_methods_expand_to_fifteen_groups_per_image() -> None:
    columns = ORACLE["all"]
    thresholds = [name for name in columns if "_Threshold" in name]
    assert len(thresholds) == 2 * 15


def _edited(tmp_path: Path, old: str, new: str, *, count: int = 1) -> Path:
    text = (FIXTURES / "quality_thresholds_explicit.cppipe").read_text()
    assert old in text
    path = tmp_path / "edited.cppipe"
    path.write_text(text.replace(old, new, count))
    return path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "Select a thresholding method:Otsu",
            "Select a thresholding method:Manual",
            r"MeasureImageQuality.*thresholding method",
        ),
        (
            "Typical fraction of the image covered by objects:0.29",
            "Typical fraction of the image covered by objects:1.0",
            r"MeasureImageQuality.*object fraction",
        ),
        (
            "Typical fraction of the image covered by objects:0.29",
            "Typical fraction of the image covered by objects:abc",
            r"MeasureImageQuality.*object fraction",
        ),
        (
            "Two-class or three-class thresholding?:Three classes",
            "Two-class or three-class thresholding?:Four classes",
            r"MeasureImageQuality.*class",
        ),
        (
            "Minimize the weighted variance or the entropy?:Entropy",
            "Minimize the weighted variance or the entropy?:Median",
            r"MeasureImageQuality.*weighted variance or entropy",
        ),
        (
            "Assign pixels in the middle intensity class to the foreground or "
            "the background?:Background",
            "Assign pixels in the middle intensity class to the foreground or "
            "the background?:Middle",
            r"MeasureImageQuality.*foreground or background",
        ),
        (
            "Use all thresholding methods?:No",
            "Use all thresholding methods?:Maybe",
            r"MeasureImageQuality.*Yes/No",
        ),
    ],
)
def test_bad_threshold_settings_are_rejected(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(CppipeError, match=message):
        load_pipeline(_edited(tmp_path, old, new))


def test_duplicate_threshold_columns_are_rejected(tmp_path: Path) -> None:
    # CellProfiler refuses to validate a module that writes a column twice.
    path = _edited(
        tmp_path,
        "Select a thresholding method:Kapur",
        "Select a thresholding method:Background",
    )
    with pytest.raises(CppipeError, match=r"MeasureImageQuality.*twice"):
        load_pipeline(path)


def test_unused_threshold_groups_are_not_validated_when_thresholds_are_off(
    tmp_path: Path,
) -> None:
    path = _edited(tmp_path, "Calculate thresholds?:Yes", "Calculate thresholds?:No")
    text = path.read_text().replace(
        "Select a thresholding method:Otsu", "Select a thresholding method:Manual"
    )
    path.write_text(text)
    pipeline = load_pipeline(path)
    (step,) = pipeline.image_quality_steps
    (group,) = step.groups
    assert group.thresholds == ()
    assert group.all_thresholds is False
    assert group.intensity is True


def test_missing_cppipe_fixture_copy_is_loadable(tmp_path: Path) -> None:
    copy = tmp_path / "copy.cppipe"
    shutil.copy(FIXTURES / "quality_thresholds_all.cppipe", copy)
    (step,) = load_pipeline(copy).image_quality_steps
    assert step.groups[0].all_thresholds is True
