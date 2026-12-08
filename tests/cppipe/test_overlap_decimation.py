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
KMEANS_CASES = json.loads(ORACLE.with_name("kmeans_emd.json").read_text())["cases"]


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


def _rows(rows: list[str], dtype: type) -> np.ndarray:
    return np.array([list(row) for row in rows], dtype=np.uint32).astype(dtype)


@pytest.mark.parametrize("case", KMEANS_CASES)
def test_kmeans_object_overlap_above_cap(case: dict) -> None:
    truth = _rows(case["truth"], np.uint32)
    test = _rows(case["test"], np.uint32)
    assert np.count_nonzero(truth) + np.count_nonzero(test) > case["max_points"]
    columns = _native.measure_object_overlap(
        truth,
        test,
        "Truth",
        "Test",
        ("kmeans", case["max_points"], case["max_distance"], case["penalize"]),
    )
    assert columns["Overlap_EarthMoversDistance_Truth_Test"] == case["object_emd"]


@pytest.mark.parametrize("case", KMEANS_CASES)
def test_kmeans_image_overlap_above_cap(tmp_path: Path, case: dict) -> None:
    masks = (
        dict(
            zip(
                ("Truth", "Test"),
                (_rows(rows, bool) for rows in case["masks"]),
                strict=True,
            )
        )
        if case["masks"] is not None
        else {}
    )
    run_image_overlap(
        tmp_path,
        {
            **case,
            "truth": _rows(case["truth"], bool),
            "test": _rows(case["test"], bool),
            "truth_mask": masks.get("Truth"),
            "test_mask": masks.get("Test"),
            "decimation": "kmeans",
            "metrics": {"Overlap_EarthMoversDistance_Test": case["image_emd"]},
        },
    )


@pytest.mark.parametrize("case", CASES["masked"], ids=range(len(CASES["masked"])))
def test_image_overlap_masks(tmp_path: Path, case: dict) -> None:
    run_image_overlap(tmp_path, case)


def run_image_overlap(tmp_path: Path, case: dict) -> None:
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
    _, _, result = load_pipeline(path).run(
        {"Truth": truth, "Test": test},
        masks={
            name: np.array(case[key], dtype=bool)
            for name, key in (("Truth", "truth_mask"), ("Test", "test_mask"))
            if case[key] is not None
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
