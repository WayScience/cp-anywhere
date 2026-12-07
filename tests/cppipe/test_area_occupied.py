"""Replay area and perimeter values from CellProfiler 4.2.8."""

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
