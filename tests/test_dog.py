"""Tests for the optional whole-image DoG family (:mod:`cp_anywhere.dog`).

These tests exercise the real external dogscope package, so they skip
when it is not installed (install the ``dogscope`` extra, or sync the
``extras`` dependency group, to run them). CI runs them in the
dedicated ``optional_families_check`` job.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import measure, measure_dog
from cp_anywhere.api import MeasurementResult

pytest.importorskip("dogscope")

# dogscope's default octave count (4) needs the shortest image side to
# be at least 5 * 2**3 = 40 pixels; 64 leaves headroom.
_SIDE = 64


def _channels() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    row, col = np.indices((_SIDE, _SIDE))
    dna = (0.5 + 0.5 * np.sin(row / 3) * np.cos(col / 4)).astype(np.float32)
    actin = rng.uniform(0.1, 1.0, size=(_SIDE, _SIDE)).astype(np.float32)
    return {"DNA": dna, "Actin": actin}


def _labels() -> np.ndarray:
    labels = np.zeros((_SIDE, _SIDE), dtype=np.uint32)
    labels[8:28, 8:28] = 1
    labels[36:56, 36:56] = 2
    return labels


def test_returns_whole_image_columns() -> None:
    result = measure_dog(_channels(), image_id="PLATE01_A01_f1")

    assert isinstance(result, MeasurementResult)
    assert result.image_id == "PLATE01_A01_f1"
    assert list(result.features) == ["Image"]
    assert result.object_ids == {}
    for name in result.features["Image"]:
        assert name.startswith("DoG_"), name
        assert name.endswith(("_DNA", "_Actin")), name
    assert "DoG_BrightBlobCount_DNA" in result.features["Image"]


def test_rows_report_the_image_scope() -> None:
    result = measure_dog(_channels())
    rows = result.rows()
    assert rows
    assert all(row["scope"] == "Image" for row in rows)
    assert all(row["object_id"] == 0 for row in rows)


def test_scale_columns_adds_per_scale_counts() -> None:
    channels = _channels()
    default = measure_dog(channels)
    scaled = measure_dog(channels, scale_columns=True)
    assert len(scaled.features["Image"]) > len(default.features["Image"])


def test_dog_columns_merge_into_a_measure_result_table() -> None:
    channels = _channels()
    result = measure(channels, {"Cells": _labels()}, families=["image_intensity"])
    dog = measure_dog(channels)
    result.features["Image"].update(dog.features["Image"])

    path = Path(__file__).parent / "_dog.sqlite"
    try:
        result.to_sqlite(path, if_exists="replace")
        with sqlite3.connect(path) as connection:
            row = connection.execute(
                "SELECT Intensity_MeanIntensity_DNA, DoG_BrightBlobCount_DNA "
                "FROM Per_Image"
            ).fetchone()
    finally:
        path.unlink()
    assert row is not None
    assert np.isfinite(row[0])
    assert np.isfinite(row[1])


def test_rejects_empty_images() -> None:
    with pytest.raises(ValueError, match="at least one channel"):
        measure_dog({})


def test_missing_package_error_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "dogscope", None)
    with pytest.raises(ImportError, match=r"cp-anywhere\[dogscope\]"):
        measure_dog(_channels())
