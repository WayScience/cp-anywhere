"""Replay real CellProfiler 4.2.8 size/shape measurements on ZYX labels."""

import json
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import load_pipeline, measure

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/size_shape_volume"
CASES = json.loads((FIXTURES / "oracle.json").read_text())["cases"]


@pytest.mark.parametrize("name", list(CASES))
def test_volume_shape_matches_real_reference(name: str) -> None:
    case = CASES[name]
    labels = np.asarray(case["labels"], dtype=np.uint32).reshape(case["shape"])
    image = np.zeros(labels.shape, dtype=np.float32)
    if "error" in case:
        expected = (
            "nonempty 3D labels require"
            if name == "singleton_axis"
            else "Surface level must be within volume data range"
        )
        with pytest.raises(ValueError, match=expected):
            measure({"DNA": image}, {"Cells": labels}, families=["object_size_shape"])
        return
    # The geometry-only module ignores even an all-false image mask.
    result = measure(
        {"DNA": image},
        {"Cells": labels},
        mask=np.zeros(labels.shape, dtype=bool),
        families=["object_size_shape"],
    )
    assert result.features["Cells"].keys() == case["columns"].keys()
    present = np.unique(labels)
    present = present[present != 0]
    ids = np.arange(1, int(labels.max()) + 1)
    np.testing.assert_array_equal(result.object_ids["Cells"], ids)
    gaps = ~np.isin(ids, present)
    for key, reference in case["columns"].items():
        actual = np.asarray(result.features["Cells"][key])
        assert actual.shape == ids.shape, key
        assert np.isnan(actual[gaps]).all(), key
        if name == "tunnel_and_gap" and key == "AreaShape_MinorAxisLength":
            # The rank-one object gets a tiny positive LAPACK residue in CP.
            assert actual[-1] == 0.0
            np.testing.assert_allclose(
                actual[~gaps][:-1], reference[:-1], rtol=1e-10, atol=1e-10
            )
        else:
            np.testing.assert_allclose(
                actual[~gaps], reference, rtol=1e-10, atol=1e-10, err_msg=key
            )


@pytest.mark.parametrize("advanced", [False, True])
def test_real_volume_pipeline_measures_the_supplied_label_grid(advanced: bool) -> None:
    case = CASES["shapes"]
    labels = np.asarray(case["labels"], dtype=np.uint32).reshape(case["shape"])
    stem = "measure_volume_advanced" if advanced else "measure_volume"
    pipeline = load_pipeline(FIXTURES / f"{stem}.cppipe")
    assert "MeasureObjectSizeShape" not in pipeline.skipped_modules
    _, _, result = pipeline.run({"Cells": labels, "DNA": np.zeros((3, 4))})
    assert result is not None
    columns = dict(case["columns"])
    if advanced:
        columns["AreaShape_Solidity"] = np.asarray(case["solidity"], dtype=float)
    assert result.features["Cells"].keys() == columns.keys()
    for key, reference in columns.items():
        np.testing.assert_allclose(
            result.features["Cells"][key],
            reference,
            rtol=1e-10,
            atol=1e-10,
            err_msg=key,
        )


@pytest.mark.parametrize(
    "name", [name for name, case in CASES.items() if "solidity" in case]
)
def test_advanced_volume_solidity_matches_cellprofiler(name: str) -> None:
    case = CASES[name]
    labels = np.asarray(case["labels"], dtype=np.uint32).reshape(case["shape"])
    result = measure(
        {"DNA": labels},
        {"Cells": labels},
        families=["object_size_shape"],
        size_shape_calculate_advanced=True,
    )
    columns = result.features["Cells"]
    assert columns.keys() == {*case["columns"], "AreaShape_Solidity"}
    present = np.unique(labels)
    ids = result.object_ids["Cells"]
    gaps = ~np.isin(ids, present)
    actual = np.asarray(columns["AreaShape_Solidity"])
    assert np.isnan(actual[gaps]).all()
    np.testing.assert_array_equal(
        actual[~gaps], np.asarray(case["solidity"], dtype=float)
    )
