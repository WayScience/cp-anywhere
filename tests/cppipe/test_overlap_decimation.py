"""Decimated EMD, image masks, and crop semantics from CellProfiler 4.2.8."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import CppipeError, _native, load_pipeline

ORACLE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/overlap_and_skeleton/skeleton_emd_and_masks.json"
)
CASES = json.loads(ORACLE.read_text())
# CellProfiler keeps the default of 250 for any "Maximum # of points" below 100.
MIN_POINTS = 100
DEFAULT_POINTS = 250


@pytest.mark.parametrize("case", CASES["emd"], ids=range(len(CASES["emd"])))
def test_skeleton_decimation_emd(case: dict) -> None:
    truth = np.array(case["gt"], dtype=np.uint32)
    test = np.array(case["test"], dtype=np.uint32)
    columns = _native.measure_object_overlap(
        truth,
        test,
        "GT",
        "ID",
        ("skeleton", case["max_points"], case["max_distance"], case["penalize"]),
    )
    if isinstance(case["emd"], dict):  # upstream crashes; we mirror its message
        with pytest.raises(ValueError, match="adjacency"):
            _native.measure_object_overlap(
                truth,
                test,
                "GT",
                "ID",
                (
                    "skeleton",
                    case["max_points"],
                    case["max_distance"],
                    case["penalize"],
                ),
            )
        return
    assert columns["Overlap_EarthMoversDistance_GT_ID"] == case["emd"]


@pytest.mark.parametrize("case", CASES["masked"], ids=range(len(CASES["masked"])))
def test_image_overlap_masks(tmp_path: Path, case: dict) -> None:
    path = tmp_path / "overlap.cppipe"
    path.write_text(
        f"""CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureImageOverlap:[variable_revision_number:5|enabled:True]
    Ground truth image:Truth
    Test image:Test
    Calculate EMD:Yes
    Maximum points:{case["max_points"]}
    Decimation:{"K Means" if case["decimation"] == "kmeans" else "Skeleton"}
    Maximum distance:{case["max_distance"]}
    Penalize missing:{"Yes" if case["penalize"] else "No"}
""",
        encoding="utf-8",
    )
    truth = np.array(case["truth"], dtype=bool)
    test = np.array(case["test"], dtype=bool)
    truth_mask = np.array(case["truth_mask"], dtype=bool).ravel()
    test_mask = np.array(case["test_mask"], dtype=bool).ravel()
    # "Maximum # of points" silently reverts to 250 below its minval of 100.
    effective_points = (
        DEFAULT_POINTS if case["max_points"] < MIN_POINTS else case["max_points"]
    )
    needs_sklearn = (
        case["decimation"] == "kmeans"
        and int((truth.ravel() & truth_mask).sum())
        + int((test.ravel() & test_mask).sum())
        > effective_points
    )
    if needs_sklearn:  # scikit-learn's KMeans decimation is an explicit gap.
        with pytest.raises(CppipeError, match="K Means"):
            load_pipeline(path).run(
                {"Truth": truth, "Test": test},
                masks={
                    "Truth": np.array(case["truth_mask"]),
                    "Test": np.array(case["test_mask"]),
                },
            )
        return
    _, _, result = load_pipeline(path).run(
        {"Truth": truth, "Test": test},
        masks={
            "Truth": np.array(case["truth_mask"]),
            "Test": np.array(case["test_mask"]),
        },
    )
    assert result is not None
    for name, value in case["metrics"].items():
        actual = result.features["Image"][name]
        assert actual == value or (math.isnan(value) and math.isnan(actual)), name


@pytest.mark.parametrize(
    ("truth", "test", "message"),
    [
        ((3, 4), (5, 6), "Image to be cropped is smaller"),
        ((5, 6), (3, 4), "no crop mask available"),
    ],
)
def test_overlap_crop_metadata_errors(
    tmp_path: Path, truth: tuple, test: tuple, message: str
) -> None:
    path = tmp_path / "overlap.cppipe"
    path.write_text(
        """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureImageOverlap:[variable_revision_number:5|enabled:True]
    Ground truth image:Truth
    Test image:Test
    Calculate EMD:No
    Maximum points:250
    Decimation:K Means
    Maximum distance:250
    Penalize missing:No
""",
        encoding="utf-8",
    )
    with pytest.raises(CppipeError, match=message):
        load_pipeline(path).run({"Truth": np.zeros(truth), "Test": np.zeros(test)})


def test_mask_shape_and_missing_name_errors(tmp_path: Path) -> None:
    path = tmp_path / "overlap.cppipe"
    path.write_text(
        """CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

MeasureImageOverlap:[variable_revision_number:5|enabled:True]
    Ground truth image:Truth
    Test image:Test
    Calculate EMD:No
    Maximum points:250
    Decimation:K Means
    Maximum distance:250
    Penalize missing:No
""",
        encoding="utf-8",
    )
    pipeline = load_pipeline(path)
    ones = {"Truth": np.ones((4, 4)), "Test": np.ones((4, 4))}
    with pytest.raises(CppipeError, match=r"mask.*Truth"):
        pipeline.run(ones, masks={"Truth": np.ones((4, 5))})
    with pytest.raises(CppipeError, match=r"mask.*Missing"):
        pipeline.run(ones, masks={"Missing": np.ones((4, 4))})
