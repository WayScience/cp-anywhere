"""Replay the CellProfiler image order and ImageMath output."""

import json
from pathlib import Path

import numpy as np

from cp_anywhere import load_pipeline

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/cppipe/illumination/image_math_order.cppipe"
)


def test_image_math_runs_in_file_order() -> None:
    pipeline = load_pipeline(FIXTURE)
    inputs = {
        "Raw": np.array([[0.0, 0.25, 0.5], [0.75, 1.0, np.nan]], dtype=np.float32),
        "Flat": np.full((2, 3), 0.5, dtype=np.float32),
    }
    expected = json.loads(FIXTURE.with_suffix(".json").read_text())
    assert not pipeline.skipped_modules
    assert pipeline.run(inputs) == ({}, {}, None)
    actual = pipeline.prepare_images(inputs)
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values)
    np.testing.assert_array_equal(inputs["Raw"], [[0, 0.25, 0.5], [0.75, 1, np.nan]])


def _invert_pipeline_text() -> tuple[str, str]:
    header, _, remainder = FIXTURE.read_text().split("\n\n", 2)
    module = remainder.split("\n\n", 1)[0].replace("Operation:None", "Operation:Invert")
    return header, module.replace("module_num:2", "module_num:1")


def test_image_math_invert_applies_input_factor_before_inversion(
    tmp_path: Path,
) -> None:
    header, module = _invert_pipeline_text()
    path = tmp_path / "invert.cppipe"
    path.write_text(f"{header.replace('ModuleCount:4', 'ModuleCount:1')}\n\n{module}\n")
    pixels = np.array([[-2, 0, 0.25], [0.5, 1, np.nan]], dtype=np.float32)

    images = load_pipeline(path).prepare_images({"PreDNA": pixels})

    # Factor 1.5, then invert, then scale by 0.5 and subtract 0.125.
    np.testing.assert_array_equal(images["DNA"], [[1, 0.375, 0.1875], [0, 0, 0]])
    assert images["DNA"].dtype == np.float32
    np.testing.assert_array_equal(pixels, [[-2, 0, 0.25], [0.5, 1, np.nan]])


def test_image_quality_reports_inverted_images_acquisition_scale(
    tmp_path: Path,
) -> None:
    quality_path = FIXTURE.parent.parent / "image_quality/quality_flag.cppipe"
    _, quality, _ = quality_path.read_text().split("\n\n", 2)
    quality = quality.replace("module_num:1", "module_num:2").replace(
        "Calculate blur metrics?:Yes", "Calculate blur metrics?:No"
    )
    header, module = _invert_pipeline_text()
    path = tmp_path / "invert_and_measure.cppipe"
    path.write_text(
        f"{header.replace('ModuleCount:4', 'ModuleCount:2')}\n\n{module}\n\n{quality}\n"
    )
    pixels = np.array([[0, 16384], [32768, 65535]], dtype=np.uint16)
    acquisition_scale = 65535

    result = load_pipeline(path).run_detailed(
        {"PreDNA": pixels}, scaling={"PreDNA": acquisition_scale}
    )

    assert result.measurements is not None
    columns = result.measurements.features["Image"]
    assert columns["ImageQuality_Scaling_DNA"] == acquisition_scale
