"""Tests for the warehouse export."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow.parquet
import pytest

import cp_anywhere
import cp_anywhere.warehouse as warehouse_module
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
    assert "iceberg" not in (root / WAREHOUSE_MANIFEST_NAME).read_text().lower()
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

    The module declares a `warehouse_spec_version` for the vendored
    revision, and the spec text contains the conformance requirements the
    writer/validator implement (manifest fields, namespaces, roles). If
    either changes, this test fails until they are updated together.
    """
    spec_text = (REPO_ROOT / VENDORED_SPEC_PATH).read_text()
    for marker in (
        "Upstream revision: `07279c13ab0ea1e4e787ea2dc6a733926e339b73`",
        "warehouse_manifest.json",
        "warehouse_spec_version",
        "partition_keys",
        "validation_status",
        "run_id",
        f"declared `warehouse_spec_version` for this text: `{WAREHOUSE_SPEC_VERSION}`",
    ):
        assert marker in spec_text
    # Nothing in the rules themselves depends on Apache Iceberg. The header
    # may still name the upstream repository it came from.
    body = spec_text.split("# Cytomining Warehouse Specification (RFC 2119)", 1)[1]
    assert "iceberg" not in body.lower()
    assert "iceberg" not in (REPO_ROOT / "README.md").read_text().lower()
    # The controlled role vocabulary appears in the vendored spec text.
    for role in _ALLOWED_ROLES:
        assert role in spec_text, f"role {role!r} not in the vendored spec"


def test_write_refuses_to_overwrite_a_manifest(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(root, small_result())
    with pytest.raises(ValueError, match="existing manifest"):
        write_warehouse(root, small_result())


def _plates() -> list[dict]:
    return [
        {"image_id": "A01_f1", "experiment": "HRCE-1", "plate": 25, "score": 0.5},
        {"image_id": "A02_f1", "experiment": "HRCE-1", "plate": 25, "score": 0.7},
        {"image_id": "B01_f1", "experiment": "HRCE-1", "plate": 26, "score": 0.1},
        {"image_id": "C01_f1", "experiment": "HRCE 2", "plate": 3, "score": 0.9},
    ]


def _partitioned(tmp_path: Path) -> Path:
    root = tmp_path / "warehouse"
    write_warehouse(
        root,
        small_result(),
        extra_tables=[
            WarehouseTable(
                name="quality_control.plate_scores",
                data=_plates(),
                partition_by=("experiment", "plate"),
            )
        ],
    )
    return root


def test_a_partitioned_table_keeps_hive_directories_and_reads_back(
    tmp_path: Path,
) -> None:
    root = _partitioned(tmp_path)
    table_dir = root / "quality_control" / "plate_scores"
    assert (table_dir / "experiment=HRCE-1" / "plate=25" / "part-0.parquet").is_file()
    # A value that needs escaping is escaped in the directory name.
    assert (table_dir / "experiment=HRCE%202" / "plate=3" / "part-0.parquet").is_file()
    # The partition values are in the path, not in the files.
    one = pyarrow.parquet.read_schema(
        table_dir / "experiment=HRCE-1/plate=25/part-0.parquet"
    )
    assert one.names == ["image_id", "score"]

    entry = next(
        item
        for item in read_warehouse_manifest(root)["tables"]
        if item["table_name"] == "quality_control.plate_scores"
    )
    assert entry["partition_keys"] == ["experiment", "plate"]
    assert entry["columns"] == ["image_id", "score", "experiment", "plate"]
    assert entry["row_count"] == len(_plates())
    assert entry["column_count"] == len(entry["columns"])
    assert all("=" in name for name in entry["files"])
    assert validate_warehouse(root)["validation_status"] == "pass"

    table = read_warehouse_table(root, "quality_control.plate_scores")
    assert table.column_names == ["image_id", "score", "experiment", "plate"]
    assert table.schema.field("plate").type == pyarrow.int64()
    rows = {
        row["image_id"]: (row["experiment"], row["plate"], row["score"])
        for row in table.to_pylist()
    }
    assert rows == {
        item["image_id"]: (item["experiment"], item["plate"], item["score"])
        for item in _plates()
    }


def test_partition_columns_must_be_real_and_without_nulls(tmp_path: Path) -> None:
    def attempt(rows: list[dict], keys: tuple[str, ...]) -> None:
        write_warehouse(
            tmp_path / f"w{len(list(tmp_path.iterdir()))}",
            small_result(),
            extra_tables=[
                WarehouseTable(name="quality_control.q", data=rows, partition_by=keys)
            ],
        )

    with pytest.raises(ValueError, match="not a column"):
        attempt(_plates(), ("nope",))
    with pytest.raises(ValueError, match="holds nulls"):
        attempt(
            [{"image_id": "a", "plate": None}, {"image_id": "b", "plate": 1}],
            ("plate",),
        )
    with pytest.raises(ValueError, match="twice"):
        attempt(_plates(), ("plate", "plate"))
    with pytest.raises(ValueError, match="every column"):
        attempt([{"plate": 1}], ("plate",))


def test_the_validator_catches_a_broken_partitioned_table(tmp_path: Path) -> None:
    root = _partitioned(tmp_path)
    path = root / WAREHOUSE_MANIFEST_NAME
    good = json.loads(path.read_text())

    def broken(change: Callable[[dict], object]) -> str:
        manifest = json.loads(json.dumps(good))
        entry = next(
            item
            for item in manifest["tables"]
            if item["table_name"] == "quality_control.plate_scores"
        )
        change(entry)
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError) as raised:
            validate_warehouse(root)
        return str(raised.value)

    assert "partition directories" in broken(
        lambda e: e.update(partition_keys=["plate", "experiment"])
    )
    assert "partition directories" in broken(
        lambda e: e.update(partition_keys=["experiment"])
    )
    assert "do not match" in broken(lambda e: e["columns"].reverse())
    assert "path inside the table" in broken(
        lambda e: e.update(files=["../../../profiles/image_profiles/part-0000.parquet"])
    )
    assert "row_count" in broken(lambda e: e.update(row_count=99))
    assert "column_count" in broken(lambda e: e.update(column_count=1))
    path.write_text(json.dumps(good))
    validate_warehouse(root)


def test_the_manifest_records_provenance_and_a_read_back_status(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(
        root,
        small_result(),
        run_id="pilot-2026-12-18",
        git_commit="493e865",
        source_image_root="plates/HRCE-1",
    )
    manifest = read_warehouse_manifest(root)
    assert manifest["run_id"] == "pilot-2026-12-18"
    assert manifest["git_commit"] == "493e865"
    assert manifest["source_image_root"] == "plates/HRCE-1"
    assert manifest["validation_status"] == "pass"
    assert {entry["validation_status"] for entry in manifest["tables"]} == {"pass"}
    assert manifest["warehouse_spec_version"] == "0.2.0"

    # Provenance you do not give is not written.
    bare = tmp_path / "bare"
    write_warehouse(bare, small_result())
    bare_manifest = read_warehouse_manifest(bare)
    for name in ("run_id", "git_commit", "source_image_root"):
        assert name not in bare_manifest


def test_a_failed_status_is_not_conforming(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    write_warehouse(root, small_result())
    path = root / WAREHOUSE_MANIFEST_NAME
    manifest = json.loads(path.read_text())
    manifest["validation_status"] = "fail"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="validation_status"):
        validate_warehouse(root)
    manifest["validation_status"] = "pass"
    manifest["tables"][0]["validation_status"] = "fail"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="validation_status"):
        validate_warehouse(root)


def test_a_manifest_from_another_writer_without_files_still_validates(
    tmp_path: Path,
) -> None:
    root = _partitioned(tmp_path)
    path = root / WAREHOUSE_MANIFEST_NAME
    manifest = json.loads(path.read_text())
    for entry in manifest["tables"]:
        del entry["files"]
        for optional in ("row_count", "column_count", "validation_status"):
            entry.pop(optional, None)
    del manifest["validation_status"]
    path.write_text(json.dumps(manifest))
    assert validate_warehouse(root)["tables"]


def test_a_write_that_fails_its_own_check_publishes_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(root: object, entry: object) -> None:
        raise ValueError("forced")

    monkeypatch.setattr(warehouse_module, "_check_entry", refuse)
    root = tmp_path / "warehouse"
    with pytest.raises(ValueError, match="forced"):
        write_warehouse(root, small_result())
    assert not (root / WAREHOUSE_MANIFEST_NAME).exists()
