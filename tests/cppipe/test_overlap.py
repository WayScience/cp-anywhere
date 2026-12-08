"""Overlap measurements from the pinned CellProfiler 4.2.8 modules."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import load_pipeline

TRUTH = np.array([[1, 1, 0, 0], [1, 0, 2, 2], [0, 0, 2, 0]])
TEST = np.array([[3, 4, 0, 0], [3, 4, 4, 4], [0, 0, 0, 5]])
NAMES = (
    "Ffactor",
    "Precision",
    "Recall",
    "TruePosRate",
    "FalsePosRate",
    "TrueNegRate",
    "FalseNegRate",
    "RandIndex",
    "AdjustedRandIndex",
)


def pipeline(module: str, revision: int, *, emd: str = "No") -> str:
    return f"""CellProfiler Pipeline: http://www.cellprofiler.org
Version:5
ModuleCount:1

{module}:[variable_revision_number:{revision}|enabled:True]
    Ground truth:Truth
    Test:Test
    Calculate EMD:{emd}
    Maximum points:250
    Decimation:K Means
    Maximum distance:250
    Penalize missing:No
"""


@pytest.mark.parametrize("volume", [False, True])
def test_binary_overlap(tmp_path: Path, volume: bool) -> None:
    path = tmp_path / "overlap.cppipe"
    path.write_text(pipeline("MeasureImageOverlap", 5), encoding="utf-8")
    images = {"Truth": TRUTH > 0, "Test": TEST > 0}
    if volume:
        images = {name: p.reshape(3, 1, 4) for name, p in images.items()}
    _, _, result = load_pipeline(path).run(images)
    assert result is not None
    expected = (
        10 / 13,
        5 / 7,
        5 / 6,
        5 / 6,
        1 / 3,
        2 / 3,
        1 / 6,
        0.5909090909090909,
        0.1772853185595568,
    )
    assert result.features["Image"] == pytest.approx(
        {f"Overlap_{name}_Test": val for name, val in zip(NAMES, expected, strict=True)}
    )


def test_object_overlap(tmp_path: Path) -> None:
    path = tmp_path / "overlap.cppipe"
    path.write_text(pipeline("MeasureObjectOverlap", 2), encoding="utf-8")
    _, _, result = load_pipeline(path).run({}, objects={"Truth": TRUTH, "Test": TEST})
    assert result is not None
    expected = (8 / 11, 0.8, 2 / 3, 4 / 7, 0.2, 0.8, 3 / 7, 2 / 3, 0.19063545150501662)
    assert result.features["Image"] == pytest.approx(
        {
            f"Overlap_{name}_Truth_Test": val
            for name, val in zip(NAMES, expected, strict=True)
        }
    )


ORACLE = (
    Path(__file__).resolve().parents[2] / "fixtures/overlap_and_skeleton/reference.json"
)


@pytest.mark.parametrize(
    "case", json.loads(ORACLE.read_text())["cases"], ids=lambda c: f"oracle-{c['case']}"
)
def test_overlap_reference(tmp_path: Path, case: dict) -> None:
    path = tmp_path / "overlap.cppipe"
    pipe = pipeline("MeasureImageOverlap", 5).replace("ModuleCount:1", "ModuleCount:2")
    pipe += "\n" + pipeline("MeasureObjectOverlap", 2).split("\n\n", 1)[1]
    path.write_text(pipe, encoding="utf-8")
    labels = {
        name: np.array([list(row) for row in case[name.lower()]], dtype=np.uint32)
        for name in ("Truth", "Test")
    }
    binary = {name: values > 0 for name, values in labels.items()}
    _, _, result = load_pipeline(path).run(binary, objects=labels)
    assert result is not None
    expected = case["overlap"]
    cols = result.features["Image"]
    assert cols.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_allclose(
            cols[key],
            np.nan if value is None else value,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
            err_msg=key,
        )


def test_identical_objects_have_zero_kmeans_emd_above_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "overlap.cppipe"
    path.write_text(pipeline("MeasureObjectOverlap", 2, emd="Yes"), encoding="utf-8")
    truth = np.zeros((30, 30), dtype=np.uint32)
    truth[2:5, 2:26] = 1
    truth[6:9, 2:26] = 2
    truth[10:13, 2:26] = 3
    _, _, result = load_pipeline(path).run({}, objects={"Truth": truth, "Test": truth})
    assert result is not None
    assert result.features["Image"]["Overlap_EarthMoversDistance_Truth_Test"] == 0
