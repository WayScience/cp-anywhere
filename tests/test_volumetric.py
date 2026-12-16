"""Tests for the optional 3D volumetric family (:mod:`cp_anywhere.volumetric`).

These tests exercise the real external zedprofiler package, so they skip
when it is not installed (install the ``zedprofiler`` extra, or sync the
``extras`` dependency group, to run them). CI runs them in the dedicated
``optional_families_check`` job.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import MeasurementResult, measure_volumetric

zedprofiler = pytest.importorskip("zedprofiler")

# zedprofiler's own detectors need a working volume bigger than a few
# voxels; 8 x 16 x 16 with two 4 x 4 x 6 objects is comfortably enough.
_Z, _Y, _X = 8, 16, 16
_OBJECT_COUNT = 2


def _field() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    dna = rng.uniform(0.1, 1.0, size=(_Z, _Y, _X)).astype(np.float32)
    actin = rng.uniform(0.1, 1.0, size=(_Z, _Y, _X)).astype(np.float32)
    cells = np.zeros((_Z, _Y, _X), dtype=np.uint16)
    cells[1:5, 2:8, 2:8] = 1
    cells[2:6, 8:14, 8:14] = 2
    return {"DNA": dna, "Actin": actin}, {"Cells": cells}


def test_returns_a_measurement_result_with_aligned_columns() -> None:
    images, objects = _field()
    result = measure_volumetric(images, objects, image_id="PLATE01_A01_f1")

    assert isinstance(result, MeasurementResult)
    assert result.image_id == "PLATE01_A01_f1"
    assert list(result.object_ids) == ["Cells"]
    assert result.object_ids["Cells"].tolist() == [1, 2]
    columns = result.features["Cells"]
    assert "Cells_DNA_Intensity_MeanIntensity" in columns
    assert "Cells_DNA_VolumeSizeShape_Volume" in columns
    assert "Cells_DNA_Texture_Contrast-1-00-256" in columns
    assert "Cells_DNA_Granularity_1" in columns
    assert "Cells_DNA-Actin_Colocalization_Correlation" in columns
    for name in columns:
        assert len(np.asarray(columns[name])) == _OBJECT_COUNT, name


def test_features_are_finite_for_a_dense_field() -> None:
    images, objects = _field()
    result = measure_volumetric(images, objects)
    for name in result.features["Cells"]:
        values = np.asarray(result.features["Cells"][name])
        assert len(values) == _OBJECT_COUNT, name
        if name.startswith("Cells_DNA_Intensity_"):
            # a dense field guarantees the intensity measurements exist;
            # other families can legitimately report NaN for tiny
            # objects (zedprofiler's own SurfaceArea does)
            assert np.isfinite(values).all(), name


def test_feature_types_selection_limits_the_columns() -> None:
    images, objects = _field()
    result = measure_volumetric(
        images, objects, feature_types=["intensity", "volume_size_shape"]
    )
    columns = result.features["Cells"]
    assert "Cells_DNA_Intensity_MeanIntensity" in columns
    assert "Cells_DNA_VolumeSizeShape_Volume" in columns
    assert not any(name.startswith("Cells_DNA_Texture_") for name in columns)
    assert not any("Colocalization" in name for name in columns)


def test_unknown_feature_type_is_rejected() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="unknown feature types"):
        measure_volumetric(images, objects, feature_types=["intensity", "nonsense"])


def test_stores_in_the_standard_sqlite_tables() -> None:
    images, objects = _field()
    result = measure_volumetric(images, objects, image_id="PLATE01_A01_f1")
    path = Path(__file__).parent / "_volumetric.sqlite"
    try:
        result.to_sqlite(path, if_exists="replace")
        with sqlite3.connect(path) as connection:
            rows = connection.execute(
                "SELECT object_id, Cells_DNA_Intensity_MeanIntensity "
                "FROM Per_Cells ORDER BY object_id"
            ).fetchall()
    finally:
        path.unlink()
    assert [row[0] for row in rows] == [1, 2]
    assert all(np.isfinite(row[1]) for row in rows)


def test_rejects_2d_arrays() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="nonempty 3D"):
        measure_volumetric({"DNA": np.zeros((16, 16), dtype=np.float32)}, objects)
    with pytest.raises(ValueError, match="nonempty 3D"):
        measure_volumetric(images, {"Cells": np.zeros((16, 16), dtype=np.uint16)})


def test_rejects_mismatched_shapes_and_shared_names() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="does not match"):
        measure_volumetric(
            images, {"Cells": objects["Cells"], "Nuclei": np.zeros((4, 8, 8))}
        )
    with pytest.raises(ValueError, match="distinct"):
        measure_volumetric({"Cells": images["DNA"]}, objects)


def test_rejects_bad_spacing() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="three positive"):
        measure_volumetric(images, objects, spacing=(1.0, 1.0, 0.0))


def test_rejects_a_finer_z_than_transverse_spacing() -> None:
    images, objects = _field()
    # zedprofiler's anisotropy model is a single z-over-xy ratio and
    # also requires equal y/x spacing; this example runs locally but
    # fails inside zedprofiler before anything is measured
    with pytest.raises(ValueError, match=r"z >= y == x"):
        measure_volumetric(images, objects, spacing=(0.4, 1.0, 1.0))
    with pytest.raises(ValueError, match=r"z >= y == x"):
        measure_volumetric(images, objects, spacing=(1.0, 0.4, 0.5))


def test_rejects_a_reserved_image_compartment() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="reserved whole-image scope"):
        measure_volumetric(images, {"Image": objects["Cells"]})


def test_rejects_duplicate_feature_types() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="duplicate feature types"):
        measure_volumetric(images, objects, feature_types=["intensity", "intensity"])


def test_rejects_a_selection_with_nothing_runnable() -> None:
    images, objects = _field()
    with pytest.raises(ValueError, match="at least one feature type"):
        measure_volumetric(images, objects, feature_types=[])
    with pytest.raises(ValueError, match="nothing runnable"):
        measure_volumetric(
            {"DNA": images["DNA"]}, objects, feature_types=["colocalization"]
        )


def test_a_metadata_compartment_keeps_its_features() -> None:
    """Bookkeeping columns are dropped by exact name, not by prefix: a
    compartment genuinely named "Metadata" names real features such as
    ``Metadata_DNA_Intensity_MeanIntensity``, and those must survive."""
    images, _ = _field()
    labels = np.zeros((_Z, _Y, _X), dtype=np.uint16)
    labels[1:5, 2:8, 2:8] = 1
    labels[2:6, 8:14, 8:14] = 2
    result = measure_volumetric(
        images, {"Metadata": labels}, feature_types=["intensity"]
    )
    columns = result.features["Metadata"]
    assert "Metadata_DNA_Intensity_MeanIntensity" in columns
    bookkeeping = {
        "Metadata_Object_ObjectID",
        "Metadata_Experiment_ImageSet",
        "Metadata_Imaging_ImageID",
    }
    assert not bookkeeping & set(columns)
    assert result.object_ids["Metadata"].tolist() == [1, 2]


def test_missing_package_error_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    # nulling only the top module is not enough: submodules already
    # imported by earlier tests stay in sys.modules and satisfy the
    # `from zedprofiler.IO import ...` without touching the parent
    monkeypatch.setitem(sys.modules, "zedprofiler", None)
    for name in [n for n in sys.modules if n.startswith("zedprofiler.")]:
        monkeypatch.setitem(sys.modules, name, None)
    images, objects = _field()
    with pytest.raises(ImportError, match=r"cp-anywhere\[zedprofiler\]"):
        measure_volumetric(images, objects)
