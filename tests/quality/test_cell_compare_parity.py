"""Hold the Python binding to the shared whole-cell fixture.

Rust (``crates/cp_anywhere/tests/cell_compare.rs``) and WASM
(``scripts/wasm/check_cell_compare.mjs``) read the same file, so all three
runtimes are compared with one NumPy specification and one end-to-end output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cp_anywhere import _native

_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "cell_compare"
    / "cell_compare.json"
)
_DATA = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_RTOL = 1e-9
_ATOL = 1e-12


def _same(actual: Any, expected: Any, path: str = "") -> None:  # noqa: ANN401
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key, value in expected.items():
            _same(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _same(a, e, f"{path}[{index}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=_RTOL, abs=_ATOL), path
    else:
        assert actual == expected, path


def _plane(values: list[int], case: dict[str, Any], dtype: type) -> np.ndarray:
    return np.array(values, dtype=dtype).reshape(case["rows"], case["cols"])


@pytest.mark.parametrize("case", _DATA["field_checks"], ids=lambda c: c["name"])
def test_field_checks(case: dict[str, Any]) -> None:
    actual = _native.cell_field_checks(
        _plane(case["cells"], case, np.uint32),
        _plane(case["nuclei"], case, np.uint32),
        _plane(case["image"], case, np.float64),
        case["reach_px"],
        case["spacing"],
    )
    _same(json.loads(actual), case["expected"], case["name"])


@pytest.mark.parametrize("case", _DATA["reference_matches"], ids=lambda c: c["name"])
def test_reference_matches(case: dict[str, Any]) -> None:
    actual = _native.cell_reference_matches(
        _plane(case["predicted"], case, np.uint32),
        _plane(case["reference"], case, np.uint32),
    )
    _same(json.loads(actual), case["expected"], case["name"])


@pytest.mark.parametrize("case", _DATA["assemble"], ids=lambda c: c["name"])
def test_assemble_matches_the_independent_specification(case: dict[str, Any]) -> None:
    actual = _native.assemble_cell_comparison(json.dumps(case["request"]))
    _same(json.loads(actual), case["expected"], case["name"])


def test_end_to_end_comparison_matches_the_golden_output() -> None:
    case = _DATA["compare"]
    actual = _native.compare_cell_candidates(json.dumps(case["request"]))
    _same(json.loads(actual), case["expected"], "compare")


def test_fixed_nuclei_comparison_matches_the_golden_output() -> None:
    case = _DATA["compare_fixed_nuclei"]
    actual = _native.compare_cell_candidates(json.dumps(case["request"]))
    _same(json.loads(actual), case["expected"], "compare_fixed_nuclei")


def test_the_generator_still_writes_this_fixture(tmp_path: Path) -> None:
    from scripts.parity import (
        generate_cell_compare_fixture as generator,
    )

    rebuilt = json.loads(json.dumps(generator.build()))
    for section in (
        "field_checks",
        "reference_matches",
        "assemble",
        "compare",
        "compare_fixed_nuclei",
    ):
        _same(rebuilt[section], _DATA[section], section)
