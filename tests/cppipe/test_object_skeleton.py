"""Measure skeleton branches against the pinned CellProfiler module."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import CppipeError, inspect_pipeline, load_pipeline

PIPE = """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureObjectSkeleton:[variable_revision_number:3|enabled:True]
    Seed objects:Seed
    Skeleton image:Skel
    Branchpoint image?:No
    Output name:BranchpointImage
    Fill holes?:Yes
    Maximum hole size:10
    Export graph?:No
    Intensity image:None
    Directory:Default Output Folder|
    Vertex file:vertices.csv
    Edge file:edges.csv
"""


def test_seeded_object_skeleton(tmp_path: Path) -> None:
    path = tmp_path / "skeleton.cppipe"
    path.write_text(PIPE, encoding="utf-8")
    assert inspect_pipeline(path)[0].status == "missing_dependency"
    labels = np.zeros((14, 16), dtype=np.uint32)
    labels[5:8, 5:8] = 4
    skeleton = np.zeros(labels.shape, dtype=bool)
    skeleton[:12, 6] = True
    skeleton[3, 6:13] = True
    skeleton[10, 2:7] = True
    skeleton[12:, 12] = True  # not connected to the seed
    _, _, result = load_pipeline(path).run({"Skel": skeleton}, objects={"Seed": labels})
    assert result is not None
    cols = result.features["Seed"]
    np.testing.assert_array_equal(result.object_ids["Seed"], [1, 2, 3, 4])
    for name, value in (
        ("NumberBranchEnds", 4),
        ("NumberNonTrunkBranches", 1),
        ("NumberTrunks", 3),
        ("TotalObjectSkeletonLength", 12.828427195549011),
    ):
        np.testing.assert_array_equal(
            cols[f"ObjectSkeleton_{name}_Skel"], [0, 0, 0, value]
        )


ORACLE = (
    Path(__file__).resolve().parents[2] / "fixtures/overlap_and_skeleton/reference.json"
)


@pytest.mark.parametrize(
    "case", json.loads(ORACLE.read_text())["cases"], ids=lambda c: f"oracle-{c['case']}"
)
def test_object_skeleton_reference(tmp_path: Path, case: dict) -> None:
    path = tmp_path / "skeleton.cppipe"
    fill = case["max_hole"]
    pipe = (
        PIPE.replace("Fill holes?:Yes", "Fill holes?:No")
        if fill is None
        else PIPE.replace("Maximum hole size:10", f"Maximum hole size:{fill}")
    )
    path.write_text(pipe, encoding="utf-8")
    labels = np.array([list(row) for row in case["truth"]], dtype=np.uint32)
    skeleton = np.array([list(row) for row in case["skeleton"]], dtype=np.uint8).astype(
        bool
    )
    _, _, result = load_pipeline(path).run({"Skel": skeleton}, objects={"Seed": labels})
    assert result is not None
    columns = result.features["Seed"]
    assert columns.keys() == case["skeleton_features"].keys()
    for key, values in case["skeleton_features"].items():
        np.testing.assert_array_equal(columns[key], values, err_msg=key)


def test_object_skeleton_rejects_graph_output(tmp_path: Path) -> None:
    path = tmp_path / "skeleton.cppipe"
    path.write_text(
        PIPE.replace("Export graph?:No", "Export graph?:Yes"), encoding="utf-8"
    )
    with pytest.raises(CppipeError, match="graph"):
        load_pipeline(path)
