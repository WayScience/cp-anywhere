"""Optional outputs measured against CellProfiler 4.2.8."""

import csv
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import load_pipeline


@pytest.mark.parametrize(
    ("module", "revision"), [("MeasureImageOverlap", 5), ("MeasureObjectOverlap", 2)]
)
@pytest.mark.parametrize(("penalty", "expected"), [("No", 1), ("Yes", 11)])
def test_emd(
    tmp_path: Path, module: str, revision: int, penalty: str, expected: int
) -> None:
    path = tmp_path / "emd.cppipe"
    path.write_text(
        f"""CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

{module}:[variable_revision_number:{revision}|enabled:True]
    Ground truth:Truth
    Test:Test
    Calculate EMD:Yes
    Maximum points:250
    Decimation:K Means
    Maximum distance:10
    Penalize missing:{penalty}
""",
        encoding="utf-8",
    )
    truth = np.array([[1, 1, 0, 0], [1, 0, 2, 2], [0, 0, 2, 0]])
    test = np.array([[3, 4, 0, 0], [3, 4, 4, 4], [0, 0, 0, 5]])
    arrays = {"Truth": truth, "Test": test}
    if module == "MeasureImageOverlap":
        _, _, result = load_pipeline(path).run({k: v > 0 for k, v in arrays.items()})
        suffix = "Test"
    else:
        _, _, result = load_pipeline(path).run({}, objects=arrays)
        suffix = "Truth_Test"
    assert result is not None
    assert result.features["Image"][f"Overlap_EarthMoversDistance_{suffix}"] == expected


def test_graph_and_branchpoint_image(tmp_path: Path) -> None:
    path = tmp_path / "graph.cppipe"
    path.write_text(
        """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureObjectSkeleton:[variable_revision_number:3|enabled:True]
    Seed objects:Seed
    Skeleton image:Skel
    Branchpoint image?:Yes
    Output name:Branchpoints
    Fill holes?:Yes
    Maximum hole size:10
    Export graph?:Yes
    Intensity image:Intensity
    Directory:Default Output Folder|
    Vertex file:vertices.csv
    Edge file:edges.csv
""",
        encoding="utf-8",
    )
    labels = np.zeros((14, 16), dtype=np.uint32)
    labels[5:8, 5:8] = 4
    skeleton = np.zeros(labels.shape, dtype=bool)
    skeleton[:12, 6] = True
    skeleton[3, 6:13] = True
    skeleton[10, 2:7] = True
    skeleton[12:, 12] = True
    intensity = (
        np.arange(labels.size, dtype=np.float32).reshape(labels.shape) / labels.size
    )
    result = load_pipeline(path).run_detailed(
        {"Skel": skeleton, "Intensity": intensity}, objects={"Seed": labels}
    )
    rgb = result.derived_images["Branchpoints"]
    assert rgb.shape == (14, 16, 3)
    np.testing.assert_allclose(rgb[5, 5], [0.1] * 3)
    np.testing.assert_array_equal(rgb[3, 6], [1, 0, 0])
    np.testing.assert_array_equal(rgb[0, 6], [0, 0, 1])
    np.testing.assert_array_equal(rgb[12, 12], [1, 1, 1])
    vertices, edges = tmp_path / "vertices.csv", tmp_path / "edges.csv"
    assert not vertices.exists() and not edges.exists()
    (graph,) = result.skeleton_graphs
    graph.write(vertices, edges)
    v = list(csv.DictReader(vertices.read_text().splitlines()))
    e = list(csv.DictReader(edges.read_text().splitlines()))
    assert [(int(r["i"]), int(r["j"]), r["kind"]) for r in v] == [
        (0, 6, "E"),
        (3, 6, "T"),
        (3, 12, "E"),
        (4, 7, "T"),
        (9, 6, "T"),
        (10, 2, "E"),
        (10, 5, "B"),
        (11, 6, "E"),
    ]
    assert [(int(r["v1"]), int(r["v2"]), int(r["length"])) for r in e] == [
        (1, 2, 4),
        (2, 4, 2),
        (3, 4, 6),
        (2, 5, 7),
        (4, 5, 6),
        (5, 7, 2),
        (6, 7, 4),
        (7, 8, 2),
    ]
    np.testing.assert_allclose(
        [float(r["total_intensity"]) for r in e],
        [
            0.5357142686843872,
            0.5580357313156128,
            1.6116071939468384,
            3.151785671710968,
            2.982142895460129,
            1.40625,
            2.919642925262451,
            1.5491070747375488,
        ],
        atol=0,
        rtol=1e-7,
    )
