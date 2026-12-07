"""Replay branch and endpoint counts from CellProfiler 4.2.8."""

from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import CppipeError, inspect_pipeline, load_pipeline

PIPE = """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureImageSkeleton:[variable_revision_number:1|enabled:True]
    Select an image to measure:Skel
"""


@pytest.mark.parametrize(
    ("pixels", "branches", "endpoints"),
    [
        # The pinned SciPy filter rounds one endpoint's count below one.
        (
            [
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
            ],
            5,
            3,
        ),
        (np.eye(5, dtype=bool), 0, 2),
        (np.zeros((2, 3), dtype=bool), 0, 0),
        (np.ones((1, 1), dtype=bool), 0, 0),
        ([[[1, 0], [0, 0]], [[0, 0], [0, 1]]], 0, 2),
    ],
)
def test_image_skeleton(
    tmp_path: Path, pixels: object, branches: int, endpoints: int
) -> None:
    path = tmp_path / "skeleton.cppipe"
    path.write_text(PIPE, encoding="utf-8")
    assert inspect_pipeline(path)[0].status == "supported"
    _, _, result = load_pipeline(path).run({"Skel": np.asarray(pixels, dtype=bool)})
    assert result is not None
    assert result.features == {
        "Image": {
            "Skeleton_Branches_Skel": branches,
            "Skeleton_Endpoints_Skel": endpoints,
        }
    }


def test_skeleton_missing_image(tmp_path: Path) -> None:
    path = tmp_path / "skeleton.cppipe"
    path.write_text(PIPE, encoding="utf-8")
    with pytest.raises(CppipeError, match="MeasureImageSkeleton needs image 'Skel'"):
        load_pipeline(path).run({"Other": np.ones((2, 2), dtype=bool)})
