"""Replay area and perimeter values from CellProfiler 4.2.8."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import CppipeError, inspect_pipeline, load_pipeline

PIPE = """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureImageAreaOccupied:[variable_revision_number:5|enabled:True]
    Measure the area occupied by:Both
    Select binary images to measure:Binary
    Select object sets to measure:Cells
"""


def test_area_occupied_measures_binary_image_and_sparse_objects(tmp_path: Path) -> None:
    path = tmp_path / "area.cppipe"
    path.write_text(PIPE, encoding="utf-8")
    assert inspect_pipeline(path)[0].status == "missing_dependency"
    assert inspect_pipeline(path, available_objects=["Cells"])[0].status == "supported"
    labels = np.array(
        [[0, 2, 2, 0, 0], [0, 2, 2, 9, 0], [0, 2, 9, 9, 0], [0, 0, 9, 0, 0]]
    )
    _, _, result = load_pipeline(path).run(
        {"Binary": labels > 0}, objects={"Cells": labels}
    )
    assert result is not None
    assert result.features == {
        "Image": pytest.approx(
            {
                "AreaOccupied_AreaOccupied_Cells": 9.0,
                "AreaOccupied_Perimeter_Cells": 9.0,
                "AreaOccupied_TotalArea_Cells": 20.0,
                "AreaOccupied_AreaOccupied_Binary": 9.0,
                "AreaOccupied_Perimeter_Binary": 8.242640687119284,
                "AreaOccupied_TotalArea_Binary": 20.0,
            }
        )
    }


def test_area_occupied_rejects_a_nonbinary_image(tmp_path: Path) -> None:
    path = tmp_path / "area.cppipe"
    path.write_text(PIPE.replace("by:Both", "by:Binary Image"), encoding="utf-8")
    with pytest.raises(CppipeError, match=r"MeasureImageAreaOccupied.*binary"):
        load_pipeline(path).run({"Binary": np.full((4, 5), 0.5)})


VOLUME_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures/cppipe/area_occupied_volume"
)
VOLUME_CASES = json.loads((VOLUME_FIXTURE / "oracle.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", VOLUME_CASES, ids=lambda case: case["name"])
def test_area_occupied_volume_matches_cellprofiler(case: dict) -> None:
    labels = np.array(case["labels"], dtype=np.uint32).reshape(case["shape"])
    _, _, result = load_pipeline(VOLUME_FIXTURE / "area.cppipe").run(
        {"Binary": labels > 0}, objects={"Cells": labels}
    )
    assert result is not None
    assert result.features == {
        "Image": pytest.approx(case["features"], rel=1e-7, abs=1e-7)
    }


CALIBRATED = json.loads(
    (VOLUME_FIXTURE / "oracle_calibrated.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", CALIBRATED, ids=lambda case: case["name"])
def test_calibrated_volume_matches_cellprofiler(case: dict) -> None:
    labels = np.asarray(case["labels"], dtype=np.uint32).reshape(case["shape"])
    _, _, result = load_pipeline(VOLUME_FIXTURE / "area_calibrated.cppipe").run(
        {"Binary": labels != 0}, objects={"Cells": labels}
    )
    assert result is not None
    assert result.features == {
        "Image": pytest.approx(case["features"], abs=1e-10, rel=1e-10)
    }


def test_nonvolumetric_names_and_types_ignores_spacing(tmp_path: Path) -> None:
    path = tmp_path / "area.cppipe"
    text = (VOLUME_FIXTURE / "area_calibrated.cppipe").read_text(encoding="utf-8")
    path.write_text(
        text.replace("Process as 3D?:Yes", "Process as 3D?:No"), encoding="utf-8"
    )
    assert load_pipeline(path).voxel_spacing_zyx is None


def test_invalid_volume_spacing_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "area.cppipe"
    text = (VOLUME_FIXTURE / "area_calibrated.cppipe").read_text(encoding="utf-8")
    path.write_text(
        text.replace("spacing in X:0.7", "spacing in X:0"), encoding="utf-8"
    )
    with pytest.raises(CppipeError, match=r"NamesAndTypes.*voxel spacing"):
        load_pipeline(path)
