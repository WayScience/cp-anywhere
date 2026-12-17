"""Tests for the iceberg-bioimage warehouse export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet
import pytest

import cp_anywhere
from cp_anywhere import MorphemEmbeddings, WarehouseTable, measure
from cp_anywhere.warehouse import (
    _ALLOWED_ROLES,
    VENDORED_SPEC_PATH,
    WAREHOUSE_MANIFEST_NAME,
    WAREHOUSE_SPEC_URL,
    WAREHOUSE_SPEC_VERSION,
    read_warehouse_manifest,
    read_warehouse_table,
    validate_warehouse,
    write_warehouse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_PILOT_OBJECT_COUNT = 2
_PILOT_ID_COUNT = 2
_EMBEDDING_OBJECT_COUNT = 3


def small_result() -> cp_anywhere.api.MeasurementResult:
    rng = np.random.default_rng(4)
    image = rng.uniform(0, 60000, size=(24, 24))
    labels = np.zeros((24, 24), dtype=np.uint32)
    labels[4:12, 6:14] = 1
    labels[14:22, 12:20] = 2
    return measure(
        {"DNA": image, "FITC": image * 0.5},
        {"Nuclei": labels},
        families=("image_intensity", "object_intensity"),
        image_id="PLATE01_A01_f1",
    )


def wide_embeddings() -> MorphemEmbeddings:
    values = np.arange(3 * 8, dtype=np.float64).reshape((3, 8)) / 8.0
    return MorphemEmbeddings(
        image_id="PLATE01_A01_f1",
        object_ids={"Nuclei": np.asarray([1, 2, 3], dtype=np.uint32)},
        embeddings={"Nuclei": {"DNA": values}},
    )


def test_warehouse_layout_namespaces_and_manifest(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    written = write_warehouse(root, small_result())

    assert written == ["profiles.image_profiles", "profiles.nuclei_profiles"]
    assert (root / "profiles" / "image_profiles" / "part-0000.parquet").is_file()
    assert (root / "profiles" / "nuclei_profiles" / "part-0000.parquet").is_file()
    manifest = json.loads((root / WAREHOUSE_MANIFEST_NAME).read_text())
    assert manifest["warehouse_spec_version"] == WAREHOUSE_SPEC_VERSION
    assert manifest["warehouse_spec_url"] == WAREHOUSE_SPEC_URL
    entries = {entry["table_name"]: entry for entry in manifest["tables"]}
    image_entry = entries["profiles.image_profiles"]
    assert image_entry["role"] == "profiles"
    assert image_entry["format"] == "parquet"
    assert image_entry["join_keys"] == ["image_id"]
    assert image_entry["profile_level"] == "image"
    assert "image_id" in image_entry["columns"]
    nuclei_entry = entries["profiles.nuclei_profiles"]
    assert nuclei_entry["role"] == "profiles"
    assert nuclei_entry["join_keys"] == ["image_id", "object_id"]
    assert nuclei_entry["profile_level"] == "object"
    assert nuclei_entry["compartment"] == "Nuclei"
    assert nuclei_entry["row_count"] == _PILOT_OBJECT_COUNT
    assert "object_id" in nuclei_entry["columns"]


def test_warehouse_tables_read_back_with_metadata(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(root, small_result(), joined=True)

    table = read_warehouse_table(root, "profiles.nuclei_profiles")
    assert table.num_rows == _PILOT_OBJECT_COUNT
    assert "image_id" in table.column_names
    assert "object_id" in table.column_names

    # The schema metadata carries the analysis level, so a reader can
    # decide compatibility without looking at the data.
    schema = pyarrow.parquet.read_schema(
        root / "profiles" / "image_profiles" / "part-0000.parquet"
    )
    assert schema.metadata[b"cp_anywhere.profile_level"] == b"image"

    joined = read_warehouse_table(root, "profiles.joined_profiles")
    assert joined.num_rows == _PILOT_OBJECT_COUNT
    assert "Nuclei_" in joined.column_names[0] or any(
        name.startswith("Nuclei_") for name in joined.column_names
    )
    manifest = read_warehouse_manifest(root)
    names = {entry["table_name"]: entry["role"] for entry in manifest["tables"]}
    assert names["profiles.joined_profiles"] == "joined_profiles"


def test_warehouse_accumulates_across_images(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    first = small_result()
    second = cp_anywhere.api.MeasurementResult(
        image_id="PLATE01_A02_f1",
        features=first.features,
        object_ids=first.object_ids,
        relationships=[],
    )
    write_warehouse(root, [first, second])

    manifest = read_warehouse_manifest(root)
    nuclei_entry = next(
        entry
        for entry in manifest["tables"]
        if entry["table_name"] == "profiles.nuclei_profiles"
    )
    assert nuclei_entry["row_count"] == (_PILOT_OBJECT_COUNT * _PILOT_ID_COUNT)
    assert len(nuclei_entry["files"]) == _PILOT_ID_COUNT

    table = read_warehouse_table(root, "profiles.nuclei_profiles")
    ids = table.column("image_id").to_pylist()
    assert sorted(set(ids)) == ["PLATE01_A01_f1", "PLATE01_A02_f1"]


def test_warehouse_embeddings_table(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    written = write_warehouse(root, small_result(), embeddings=wide_embeddings())

    assert "embeddings.nuclei_morphem_embeddings" in written
    manifest = read_warehouse_manifest(root)
    entries = {entry["table_name"]: entry for entry in manifest["tables"]}
    entry = entries["embeddings.nuclei_morphem_embeddings"]
    assert entry["role"] == "embeddings"
    assert entry["join_keys"] == ["image_id", "object_id"]
    assert entry["row_count"] == _EMBEDDING_OBJECT_COUNT
    assert "MorphEm_DNA" in entry["columns"]

    table = read_warehouse_table(root, "embeddings.nuclei_morphem_embeddings")
    assert table.num_rows == _EMBEDDING_OBJECT_COUNT


def test_warehouse_extra_quality_control_table(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(
        root,
        small_result(),
        extra_tables=[
            WarehouseTable(
                name="quality_control.blur_flags",
                data=[
                    {"image_id": "PLATE01_A01_f1", "passed": True},
                    {"image_id": "PLATE01_B02_f1", "passed": False},
                    {"image_id": "PLATE01_C03_f1", "passed": True},
                ],
            )
        ],
    )
    manifest = read_warehouse_manifest(root)
    entry = next(
        entry
        for entry in manifest["tables"]
        if entry["table_name"] == "quality_control.blur_flags"
    )
    assert entry["role"] == "quality_control"
    assert entry["join_keys"] == ["image_id"]
    table = read_warehouse_table(root, "quality_control.blur_flags")
    qc_flag_count = 3
    assert table.num_rows == qc_flag_count


def test_validate_warehouse_returns_the_manifest(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(root, small_result(), embeddings=wide_embeddings())
    manifest = validate_warehouse(root)
    assert manifest["warehouse_spec_version"] == WAREHOUSE_SPEC_VERSION

    # Missing manifest: not a conforming root.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="warehouse_manifest"):
        validate_warehouse(empty)

    # A declared file that does not exist fails conformance.
    manifest = read_warehouse_manifest(root)
    manifest["tables"][0]["files"].append("part-9999.parquet")
    (root / WAREHOUSE_MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing file"):
        validate_warehouse(root)


def test_semver_and_missing_required_fields_fail_fast(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(root, small_result())
    manifest_path = root / WAREHOUSE_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["warehouse_spec_version"] = "not-semver"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="semantic versioning"):
        validate_warehouse(root)

    manifest["warehouse_spec_version"] = "0.1.0"
    del manifest["tables"][0]["join_keys"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="join_keys"):
        validate_warehouse(root)


def test_the_vendored_spec_carries_the_module_contract() -> None:
    """The vendored spec is present, pinned, and matches the module's contract.

    The module declares a ``warehouse_spec_version`` for the vendored
    revision, and the spec text contains the conformance requirements the
    writer/validator implement (manifest fields, namespaces, roles). If
    either changes, this test fails until they are updated together.
    """
    spec_text = (REPO_ROOT / VENDORED_SPEC_PATH).read_text()
    for marker in (
        "Upstream revision: ``07279c13ab0ea1e4e787ea2dc6a733926e339b73``",
        "warehouse_manifest.json",
        "`warehouse_spec_version`",
    ):
        assert marker in spec_text
    # The controlled role vocabulary appears in the vendored spec text.
    for role in _ALLOWED_ROLES:
        assert role in spec_text, f"role {role!r} not in the vendored spec"


def test_write_refuses_to_overwrite_a_manifest(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(root, small_result())
    with pytest.raises(ValueError, match="existing manifest"):
        write_warehouse(root, small_result())
