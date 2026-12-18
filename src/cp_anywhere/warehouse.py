"""Optional warehouse export and validation.

This module maps :class:`~cp_anywhere.api.MeasurementResult` (and the
MorphEm wide embeddings) onto the portable warehouse contract specified by
the Cytomining Warehouse Specification, as vendored in-repo at
``spec/warehouse-spec.md``. The tables are plain Parquet files; no catalog
or table-format service is needed to read them:

* Tables live in namespace-qualified directories,
  ``<warehouse_root>/<namespace>/<table>/`` (so ``profiles.cells_profiles``
  is ``<root>/profiles/cells_profiles/``), keeping the canonical
  ``<namespace>.<table>`` dotted identifier.
* This module implements the spec revision vendored in-repo at
  ``spec/warehouse-spec.md`` (upstream revision and provenance recorded in
  its header), so the rules this module abides by can evolve with the spec
  as an explicit, versioned fork rather than an external dependency.
* Profile tables are stored distinctly per biological object level with
  ``profiles.*`` names that say what they hold
  (``profiles.image_profiles``, ``profiles.cells_profiles``), the joined
  ``CytoTable``-style table stores as ``profiles.joined_profiles`` when
  requested, and MorphEm wide embeddings store as ``embeddings.*`` tables.
* Every table's Parquet schema carries ``cp_anywhere.profile_level`` and
  ``cp_anywhere.compartment`` metadata so a reader can determine the
  analysis level without opening the data.
* The root carries a ``warehouse_manifest.json`` with the declared
  ``warehouse_spec_version`` and, per table, the canonical dotted
  ``table_name``, the controlled-vocabulary ``role`` (``profiles``,
  ``joined_profiles``, ``embeddings``), the ``format``, the ``join_keys``,
  the ordered ``columns``, row counts, and producer provenance; the
  manifest is published last, after every table file is written and read
  back, so readers never see a manifest for a partial warehouse.
* A table directory may hold Hive-style partition directories
  (``experiment=HRCE-1/plate=25/part-0.parquet``). The manifest names the
  keys in ``partition_keys`` and the files by their path inside the table.
  ``read_warehouse_table`` adds the partition values as columns.
* The manifest may record run provenance (``run_id``, ``git_commit``,
  ``source_image_root``). ``write_warehouse`` reads every table back and
  checks the manifest against the files before it writes
  ``validation_status: "pass"``, at the top level and for each table.

Nothing here changes the existing ``to_sqlite``/``to_duckdb``/
``to_parquet`` behavior or their CellProfiler-style table naming: the
warehouse layout is an additional export target for users who want
warehouse-style organization and a manifest instead of (or alongside) the
CellProfiler convention.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

WAREHOUSE_MANIFEST_NAME = "warehouse_manifest.json"
# 0.2.0 adds, as backward-compatible optional parts: Hive-style partition
# directories inside a table, and run provenance plus a read-back
# `validation_status` in the manifest. A 0.1.0 reader still understands
# every required field.
WAREHOUSE_SPEC_VERSION = "0.2.0"
WAREHOUSE_SPEC_URL = (
    "https://github.com/WayScience/cp-anywhere/blob/main/spec/warehouse-spec.md"
)
# The spec is vendored in-repo (spec/warehouse-spec.md, with its upstream
# revision recorded in the header) so the rules this module abides by can
# evolve as an explicit, versioned fork rather than an external dependency.
# The URL names that vendored text, the one this module conforms to.
VENDORED_SPEC_PATH = Path("spec/warehouse-spec.md")

_METADATA_PROFILE_LEVEL = b"cp_anywhere.profile_level"
_METADATA_COMPARTMENT = b"cp_anywhere.compartment"

# The controlled role vocabulary from the specification's Role Vocabulary
# section ("Standard roles" + "Standard optional roles").
_ALLOWED_ROLES = frozenset(
    {
        "profiles",
        "image_assets",
        "chunk_index",
        "joined_profiles",
        "quality_control",
        "image_crops",
        "source_images",
        "embeddings",
        "annotations",
        "reports",
    }
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    import pyarrow as pa

    from .api import MeasurementResult
    from .morphem import MorphemEmbeddings


@dataclass(frozen=True)
class WarehouseTable:
    """One generic warehouse table, for tables outside the built-ins.

    ``name`` is the canonical dotted identifier (``quality_control.my_qc``).
    ``data`` is the payload written to
    ``<root>/<namespace>/<table>/part-0000.parquet``: a pyarrow ``Table``
    or a list of dictionaries. Use this to store QC tables
    (``quality_control.*``), crop indexes (``images.image_crops``), or any
    other spec-role table; the built-in result and embedding writers
    handle profiles and embeddings for you. ``role`` defaults to the
    namespace's spec role (``quality_control`` under ``quality_control``,
    ``image_crops`` under ``images``).

    ``partition_by`` names columns to split the table on, as Hive-style
    directories (``<column>=<value>/``) in the order given. The partition
    values live in the directory names, not in the files, and a partition
    column must not hold nulls. A reader gets them back as columns.
    """

    name: str
    data: object
    role: str | None = None
    join_keys: tuple[str, ...] | None = None
    compartment: str | None = None
    partition_by: tuple[str, ...] = ()


def _semver_parts(version: str) -> tuple[int, int, int]:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(
            f"warehouse spec version {version!r} is not semantic versioning "
            "(MAJOR.MINOR.PATCH; readers should fail fast on an "
            "uninterpretable declared version)"
        )
    parts = version.split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


_NAMEPARTS = 2  # "<namespace>.<table>" has exactly two dotted parts


def _namespace_and_table(name: str) -> tuple[str, str]:
    parts = name.split(".")
    if len(parts) != _NAMEPARTS or not all(parts):
        raise ValueError(
            f"table name {name!r} must be the canonical dotted form "
            "'<namespace>.<table>'"
        )
    return parts[0], parts[1]


def _table_label(scope: str) -> str:
    """The lowercase biological-object label for a compartment scope."""
    known = {
        "Nuclei": "nuclei",
        "Cells": "cells",
        "Image": "image",
        "Cytoplasm": "cytoplasm",
    }
    return known.get(scope, scope.lower())


def _default_role_for(name: str) -> str:
    namespace = _namespace_and_table(name)[0]
    if name == "profiles.joined_profiles":
        return "joined_profiles"
    if namespace == "profiles":
        return "profiles"
    if namespace == "embeddings":
        return "embeddings"
    if namespace == "quality_control":
        return "quality_control"
    if namespace == "images":
        return "image_crops"
    raise ValueError(
        f"cannot infer a manifest role for table {name!r}; pass one explicitly"
    )


def _join_keys_for(compartment: str | None) -> tuple[str, ...]:
    if compartment == "Image":
        return ("image_id",)
    return ("image_id", "object_id")


def _parquet_compartment(path: Path) -> str | None:
    import pyarrow.parquet

    metadata = pyarrow.parquet.read_schema(path).metadata or {}
    value = metadata.get(_METADATA_COMPARTMENT, b"").decode("utf-8")
    return value or None


def _table_metadata(
    profile_level: str | None, compartment: str | None
) -> dict[bytes, bytes]:
    metadata: dict[bytes, bytes] = {}
    if profile_level:
        metadata[_METADATA_PROFILE_LEVEL] = profile_level.encode("utf-8")
    if compartment:
        metadata[_METADATA_COMPARTMENT] = compartment.encode("utf-8")
    return metadata


def write_warehouse(
    root: str | Path,
    results: MeasurementResult | Sequence[MeasurementResult],
    *,
    embeddings: MorphemEmbeddings | Sequence[MorphemEmbeddings] | None = None,
    extra_tables: list[WarehouseTable] | None = None,
    joined: bool = False,
    warehouse_spec_version: str = WAREHOUSE_SPEC_VERSION,
    producer_version: str | None = None,
    producer_extra: Mapping[str, str] | None = None,
    run_id: str | None = None,
    git_commit: str | None = None,
    source_image_root: str | None = None,
) -> list[str]:
    """Export results (and embeddings) as a spec-conforming warehouse.

    ``results`` is one :class:`~cp_anywhere.api.MeasurementResult` or a
    list of results; every scope becomes its own ``profiles.*`` table
    named for the biological object it holds: the ``Image`` scope writes
    ``profiles.image_profiles`` (``profile_level="image"``) and each
    object scope writes ``profiles.<scope>_profiles``
    (``profile_level="object"``, ``compartment`` set). Results with
    distinct ``image_id`` values sharing the same scopes append into the
    same tables. With ``joined=True`` the single joined
    ``CytoTable``-style table (see
    :meth:`~cp_anywhere.api.MeasurementResult.to_parquet`'s
    ``mode="joined"``) also writes as ``profiles.joined_profiles`` with
    the ``joined_profiles`` role. ``embeddings`` accepts the MorphEm wide
    result(s); each compartment scope becomes
    ``embeddings.<scope>_morphem_embeddings`` with the ``embeddings``
    role. ``extra_tables`` carries anything else via
    :class:`WarehouseTable` (for example a ``quality_control`` table).

    Each table lands in ``<root>/<namespace>/<table>/`` as one or more
    ``part-NNNN.parquet`` files whose schema metadata records the profile
    level and compartment; ``warehouse_manifest.json`` lands in the root
    declaring the ``warehouse_spec_version`` and, per table, the canonical
    dotted name, controlled-vocabulary ``role``, ``format``, ``join_keys``,
    ordered ``columns``, ``row_count``, the per-table file list, and
    producer provenance. Every table file is read back before the
    manifest is written, and the manifest is published last, so readers
    never observe a manifest for a partial warehouse.

    ``run_id``, ``git_commit`` and ``source_image_root`` are optional
    provenance and appear at the top level of the manifest only when given;
    ``source_image_root`` is written as you pass it, so give a path you are
    willing to share. Before the manifest is written, the tables are checked
    against it exactly as :func:`validate_warehouse` does, and only then is
    ``validation_status`` set to ``"pass"``, at the top level and per table.
    A table that fails the check raises and no manifest is written.

    Returns the list of written table identifiers.
    """
    _semver_parts(warehouse_spec_version)
    root = Path(root)
    manifest_path = root / WAREHOUSE_MANIFEST_NAME
    if manifest_path.exists():
        raise ValueError(
            f"refusing to overwrite an existing manifest at {manifest_path}: "
            "pass a fresh warehouse root (replacing a table in place must "
            "preserve identifier stability per the specification)"
        )

    entries: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as staging:
        staging_path = Path(staging)

        results_list = list(results) if isinstance(results, Sequence) else [results]
        profile_tables, profile_compartments = _write_profile_tables(
            staging_path, list(results_list), joined=joined
        )
        for name in sorted(profile_tables):
            namespace, table = _namespace_and_table(name)
            compartment = profile_compartments.get(name)
            level: str | None = None
            if compartment == "Image":
                level = "image"
            elif compartment:
                level = "object"
            entry = _finish_table(
                root / namespace / table,
                staging_path / namespace / table,
                role=_default_role_for(name),
                compartment=compartment if compartment != "joined" else None,
                profile_level=level,
                join_keys=_join_keys_for(compartment),
            )
            entry["table_name"] = name
            entries[name] = entry

        if embeddings is not None:
            embedding_list = (
                list(embeddings) if isinstance(embeddings, Sequence) else [embeddings]
            )
            for name in _write_embeddings_tables(staging_path, list(embedding_list)):
                namespace, table = _namespace_and_table(name)
                entry = _finish_table(
                    root / namespace / table,
                    staging_path / namespace / table,
                    role="embeddings",
                    compartment=None,
                    profile_level=None,
                    join_keys=("image_id", "object_id"),
                )
                entry["table_name"] = name
                entries[name] = entry

        for extra in extra_tables or []:
            namespace, table = _namespace_and_table(extra.name)
            files, row_count, columns = _write_table_data(
                staging_path / namespace / table,
                extra.data,
                partition_by=extra.partition_by,
            )
            entry = _finish_table(
                root / namespace / table,
                staging_path / namespace / table,
                role=extra.role or _default_role_for(extra.name),
                files=files,
                row_count=row_count,
                columns=columns,
                join_keys=extra.join_keys or ("image_id",),
                compartment=extra.compartment,
                profile_level=("image" if extra.compartment == "Image" else None),
                partition_keys=extra.partition_by,
            )
            entry["table_name"] = extra.name
            entries[extra.name] = entry

        # Every table is on the root now. Check each one against its entry
        # the way `validate_warehouse` will, and only then claim "pass".
        for key in sorted(entries):
            _check_entry(root, entries[key])
            entries[key]["validation_status"] = "pass"
        provenance = {
            name: value
            for name, value in (
                ("run_id", run_id),
                ("git_commit", git_commit),
                ("source_image_root", source_image_root),
            )
            if value is not None
        }
        manifest = {
            "warehouse_spec_version": warehouse_spec_version,
            "warehouse_spec_url": WAREHOUSE_SPEC_URL,
            "producer": {
                "name": "cp-anywhere",
                "version": producer_version,
                **(producer_extra or {}),
            },
            **provenance,
            "validation_status": "pass",
            "tables": [entries[key] for key in sorted(entries)],
        }
        # Publish the manifest last so a reader never observes a manifest
        # for a partial warehouse.
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    return sorted(entries)


def _write_table_data(
    table_dir: Path, data: object, *, partition_by: Sequence[str] = ()
) -> tuple[list[str], int, list[str]]:
    """Write a :class:`WarehouseTable` payload into ``table_dir``.

    Returns ``(files, row_count, columns)``; ``data`` may be a pyarrow
    table or a list of dictionaries. With ``partition_by`` the files sit in
    ``<key>=<value>/`` directories, ``files`` are paths inside the table,
    and ``columns`` are the file columns followed by the partition keys.
    """
    import pyarrow as pa
    import pyarrow.parquet

    if isinstance(data, pa.Table):
        table = data
    elif isinstance(data, list | tuple):
        table: pa.Table = pa.Table.from_pylist(list(data))
    else:
        raise TypeError(
            f"unsupported warehouse table payload {type(data)!r}; use a "
            "pyarrow Table or a list of dictionaries"
        )
    table_dir.mkdir(parents=True, exist_ok=True)
    if partition_by:
        return _write_partitioned(table_dir, table, tuple(partition_by))
    target = table_dir / "part-0000.parquet"
    pyarrow.parquet.write_table(table, str(target))
    return [target.name], table.num_rows, list(table.column_names)


def _write_partitioned(
    table_dir: Path, table: pa.Table, keys: tuple[str, ...]
) -> tuple[list[str], int, list[str]]:
    """Write ``table`` as Hive-style partitions, one directory level per key."""
    import pyarrow.dataset

    if len(set(keys)) != len(keys):
        raise ValueError(f"partition_by names a column twice: {list(keys)}")
    for key in keys:
        if key not in table.column_names:
            raise ValueError(
                f"partition column {key!r} is not a column of the table "
                f"({table.column_names})"
            )
        if table.column(key).null_count:
            raise ValueError(
                f"partition column {key!r} holds nulls; a directory name "
                "cannot record a missing value"
            )
    if len(keys) == len(table.column_names):
        raise ValueError("partition_by uses every column, so the files would be empty")
    pyarrow.dataset.write_dataset(
        table,
        str(table_dir),
        format="parquet",
        partitioning=pyarrow.dataset.partitioning(
            table.select(list(keys)).schema, flavor="hive"
        ),
        basename_template="part-{i}.parquet",
        existing_data_behavior="error",
    )
    files = sorted(
        path.relative_to(table_dir).as_posix() for path in table_dir.rglob("*.parquet")
    )
    columns = [name for name in table.column_names if name not in keys]
    return files, table.num_rows, [*columns, *keys]


def _write_profile_tables(
    staging_path: Path,
    results: list[MeasurementResult],
    *,
    joined: bool,
) -> tuple[dict[str, list[Path]], dict[str, str]]:
    """Write every result's per-scope (and optionally joined) table.

    Returns ``{staged parquet path or dir: canonical table name}`` keyed
    by the staged location for relocation into the root. Each result
    writes its ``Image`` scope into ``profiles.image_profiles`` and each
    object scope into ``profiles.<scope>_profiles``.
    """
    staged: dict[str, list[Path]] = {}
    compartments: dict[str, str] = {}

    def note(name: str, moved: Path, compartment: str) -> None:
        staged.setdefault(name, []).append(moved)
        compartments.setdefault(name, compartment)

    for result in results:
        scopes = sorted(result.features)
        with tempfile.TemporaryDirectory(dir=staging_path) as temp:
            temp_path = Path(temp)
            result.to_parquet(temp_path, mode="wide", if_exists="replace")
            written = {path.name: path for path in sorted(temp_path.glob("*.parquet"))}
            image_file = written.pop("Per_Image.parquet", None)
            if image_file is not None:
                target = staging_path / "profiles" / "image_profiles"
                target.mkdir(parents=True, exist_ok=True)
                note(
                    "profiles.image_profiles",
                    _move_parquet(image_file, target),
                    "Image",
                )
            for scope in scopes:
                source = written.pop(f"Per_{scope}.parquet", None)
                if source is None:
                    continue
                target = staging_path / "profiles" / f"{_table_label(scope)}_profiles"
                target.mkdir(parents=True, exist_ok=True)
                note(
                    f"profiles.{_table_label(scope)}_profiles",
                    _move_parquet(source, target),
                    scope,
                )
            if joined:
                source = temp_path / "joined.parquet"
                result.to_parquet(source, mode="joined", if_exists="replace")
                target = staging_path / "profiles" / "joined_profiles"
                target.mkdir(parents=True, exist_ok=True)
                note(
                    "profiles.joined_profiles",
                    _move_parquet(source, target),
                    "joined",
                )
    return staged, compartments


def _write_embeddings_tables(
    staging_path: Path,
    embedding_results: list[MorphemEmbeddings],
) -> list[str]:
    """Stage MorphEm wide embeddings as one table per compartment scope.

    Returns the staged table directory paths (relative to ``staging_path``
    as ``embeddings/<scope>_morphem_embeddings``); each image's files land
    in its scope's table directory.
    """
    staged_tables: list[str] = []
    for embedding_result in embedding_results:
        scopes = sorted(embedding_result.embeddings)
        with tempfile.TemporaryDirectory(dir=staging_path) as temp:
            temp_path = Path(temp)
            embedding_result.to_parquet(temp_path, if_exists="append")
            seen = set()
            for path in sorted(temp_path.glob("*.parquet")):
                scope = next(
                    (
                        candidate
                        for candidate in scopes
                        if path.name.startswith(f"Per_{candidate}_")
                    ),
                    None,
                )
                if scope is None:
                    raise ValueError(
                        f"staged embedding file {path.name} does not name a "
                        "compartment; the wide writer's Per_<scope>_<image_id> "
                        "layout is the contract"
                    )
                label = _table_label(scope)
                table_dir = staging_path / "embeddings" / f"{label}_morphem_embeddings"
                table_dir.mkdir(parents=True, exist_ok=True)
                _move_parquet(path, table_dir)
                manifest_name = f"embeddings.{label}_morphem_embeddings"
                if manifest_name not in seen:
                    staged_tables.append(manifest_name)
                    seen.add(manifest_name)
    return staged_tables


def _move_parquet(source: Path, table_dir: Path) -> Path:
    """Move one staged parquet file into a table directory, uniquely named."""
    existing = len(list(table_dir.glob("part-*.parquet")))
    target = table_dir / f"part-{existing:04d}.parquet"
    shutil.move(str(source), str(target))
    return target


def _finish_table(
    table_dir: Path,
    staged_dir: Path,
    *,
    role: str,
    compartment: str | None,
    profile_level: str | None,
    join_keys: tuple[str, ...],
    files: list[str] | None = None,
    row_count: int | None = None,
    columns: list[str] | None = None,
    partition_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Relocate a staged table to the root and read it back.

    The manifest entry is built from what is actually on disk (the read
    back schemas and row counts), not what was intended, so it cannot
    drift; ``profile_level``/``compartment`` also go into each file's
    schema metadata.
    """
    import pyarrow.parquet

    table_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(staged_dir.rglob("*.parquet"))
    flat_index = 0
    for source in sources:
        if source.parent == staged_dir:
            target = table_dir / f"part-{flat_index:04d}.parquet"
            flat_index += 1
        else:  # a partition directory keeps its place inside the table
            target = table_dir / source.relative_to(staged_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        if profile_level is not None or compartment is not None:
            # The profile level/compartment go into the file's own schema
            # metadata, per the specification's analysis-level metadata
            # guidance ("readers determine role, analysis level, and
            # profile compatibility without inspecting table contents").
            schema = pyarrow.parquet.read_schema(target)
            metadata = dict(schema.metadata or {})
            metadata.update(_table_metadata(profile_level, compartment))
            schema = schema.with_metadata(metadata)
            table = pyarrow.parquet.read_table(target)
            pyarrow.parquet.write_table(
                table.replace_schema_metadata(metadata), str(target)
            )
    actual_columns: list[str] = []
    actual_rows = 0
    read_files: list[str] = []
    for path in sorted(table_dir.rglob("*.parquet")):
        schema = pyarrow.parquet.read_schema(path)
        if not actual_columns:
            actual_columns = [*schema.names, *partition_keys]
        actual_rows += int(pyarrow.parquet.read_metadata(path).num_rows)
        read_files.append(path.relative_to(table_dir).as_posix())
    final_columns = columns if columns is not None else actual_columns
    entry: dict[str, Any] = {
        "table_name": None,  # keyed by the caller
        "role": role,
        "format": "parquet",
        "join_keys": list(join_keys),
        "columns": final_columns,
        "column_count": len(final_columns),
        "row_count": row_count if row_count is not None else actual_rows,
        "files": files if files is not None else read_files,
        "profile_level": profile_level,
        "compartment": compartment,
    }
    if partition_keys:
        entry["partition_keys"] = list(partition_keys)
    return entry


def _partition_values(relative: Path) -> dict[str, str]:
    """The ``key=value`` directory names above a file, as text, in order."""
    values: dict[str, str] = {}
    for part in relative.parts[:-1]:
        key, separator, value = part.partition("=")
        if not separator or not key:
            raise ValueError(
                f"directory {part!r} inside a table is not a Hive-style "
                "'<key>=<value>' partition"
            )
        values[key] = unquote(value)
    return values


def _partition_column(values: list[str], length_per_file: list[int]) -> pa.Array:
    """One partition column over all files: integers if they all are, else text."""
    import pyarrow as pa

    as_int = all(re.fullmatch(r"-?\d+", value) for value in values)
    typed: list[Any] = [int(value) for value in values] if as_int else values
    column: list[Any] = []
    for value, length in zip(typed, length_per_file, strict=True):
        column.extend([value] * length)
    return pa.array(column, type=pa.int64() if as_int else pa.string())


def read_warehouse_table(root: str | Path, table_name: str) -> pa.Table:
    """Read one warehouse table (all its parquet files) into one table.

    Parquet files may sit in Hive-style partition directories
    (``plate=25/part-0.parquet``). Each ``key=value`` directory becomes a
    column after the file's own columns: an integer column when every value
    is an integer, a text column otherwise.
    """
    import pyarrow
    import pyarrow.parquet

    namespace, table = _namespace_and_table(table_name)
    table_dir = Path(root) / namespace / table
    files = sorted(table_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"warehouse table {table_name!r} has no parquet files under {table_dir}"
        )
    tables = [pyarrow.parquet.read_table(path) for path in files]
    per_file = [_partition_values(path.relative_to(table_dir)) for path in files]
    keys = list(per_file[0])
    for path, values in zip(files, per_file, strict=True):
        if list(values) != keys:
            raise ValueError(
                f"{path} sits under partition keys {list(values)}, but the "
                f"table's other files use {keys}"
            )
    lengths = [item.num_rows for item in tables]
    for key in keys:
        if any(key in item.column_names for item in tables):
            raise ValueError(
                f"partition key {key!r} is also a column inside the files of "
                f"{table_name!r}; the two cannot both be kept"
            )
    columns = {
        key: _partition_column([values[key] for values in per_file], lengths)
        for key in keys
    }
    start = 0
    for index, length in enumerate(lengths):
        for key in keys:
            tables[index] = tables[index].append_column(
                key, columns[key].slice(start, length)
            )
        start += length
    return pyarrow.concat_tables(tables, promote_options="default")


def read_warehouse_manifest(root: str | Path) -> dict[str, Any]:
    """Read the warehouse root's manifest, checking the required fields."""
    manifest_path = Path(root) / WAREHOUSE_MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"no {WAREHOUSE_MANIFEST_NAME} at {manifest_path}: this is not a "
            "conforming warehouse root (the manifest is published last, "
            "after every table, per the specification)"
        )
    manifest = json.loads(manifest_path.read_bytes())
    _semver_parts(str(manifest.get("warehouse_spec_version", "")))
    tables = manifest.get("tables")
    if not isinstance(tables, list) or not tables:
        raise ValueError("the manifest must carry a non-empty 'tables' list")
    names: set[str] = set()
    for entry in tables:
        for field_name in ("table_name", "role", "format", "join_keys", "columns"):
            if field_name not in entry:
                raise ValueError(
                    f"manifest entry {entry!r} is missing the required field "
                    f"{field_name!r} (table_name, role, format, join_keys, "
                    "columns are all REQUIRED by the specification)"
                )
        if entry["table_name"] in names:
            raise ValueError(f"duplicate manifest table {entry['table_name']!r}")
        names.add(entry["table_name"])
    return manifest


def _check_file(
    table_dir: Path, file_name: str, entry: dict[str, Any], keys: list[str]
) -> int:
    """Check one file of a table and return its row count."""
    import pyarrow.parquet

    name = entry["table_name"]
    relative = PurePosixPath(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"table {name!r} lists the file {file_name!r}, which is not a "
            "path inside the table"
        )
    file_path = table_dir / relative
    if not file_path.is_file():
        raise ValueError(f"manifest lists missing file {file_path} for table {name!r}")
    directories = relative.parts[:-1]
    if len(directories) != len(keys) or any(
        not directory.startswith(f"{key}=")
        for directory, key in zip(directories, keys, strict=True)
    ):
        raise ValueError(
            f"file {file_name!r} of table {name!r} does not sit under the "
            f"partition directories for keys {keys}"
        )
    schema_names = [*pyarrow.parquet.read_schema(file_path).names, *keys]
    if schema_names != entry["columns"]:
        raise ValueError(
            f"manifest columns for {name!r} do not match the table's "
            f"schema: {schema_names}"
        )
    return int(pyarrow.parquet.read_metadata(file_path).num_rows)


def _check_entry(root: str | Path, entry: dict[str, Any]) -> None:
    """Check one manifest entry against the files on disk."""
    name = entry["table_name"]
    if entry["role"] not in _ALLOWED_ROLES:
        raise ValueError(
            f"table {name!r} declares role {entry['role']!r}, which is "
            "outside the specification's controlled vocabulary"
        )
    namespace, table = _namespace_and_table(name)
    table_dir = Path(root) / namespace / table
    declared = entry.get("files")
    if declared is None:  # a writer that lists no files: find them
        declared = sorted(
            path.relative_to(table_dir).as_posix()
            for path in table_dir.rglob("*.parquet")
        )
    if not declared:
        raise ValueError(f"table {name!r} has no parquet files")
    keys = list(entry.get("partition_keys", []))
    rows = sum(_check_file(table_dir, file, entry, keys) for file in declared)
    for field_name, actual in (
        ("row_count", rows),
        ("column_count", len(entry["columns"])),
    ):
        if field_name in entry and entry[field_name] != actual:
            raise ValueError(
                f"manifest {field_name} for {name!r} is {entry[field_name]}, "
                f"but the files give {actual}"
            )
    for join_key in entry["join_keys"]:
        if join_key not in entry["columns"]:
            raise ValueError(f"join key {join_key!r} is not a column of table {name!r}")
    status = entry.get("validation_status", "pass")
    if status != "pass":
        raise ValueError(
            f"table {name!r} records validation_status {status!r}; only "
            "'pass' means the table was read back and checked"
        )


def validate_warehouse(root: str | Path) -> dict[str, Any]:
    """Validate a warehouse root and return its manifest.

    Checks the specification's conformance core: the manifest exists and
    parses with a semver ``warehouse_spec_version``; every entry carries
    the required fields with a unique dotted ``table_name``; the ``role``
    comes from the controlled vocabulary; every declared file exists, sits
    under the table's partition directories and reads back; the manifest
    ``columns`` (the file columns, then any ``partition_keys``) match each
    file's schema; ``row_count`` and ``column_count``, when given, match the
    files; every ``join_key`` is a column; and a recorded
    ``validation_status`` is ``"pass"``. A manifest that lists no ``files``
    for a table is checked against the parquet files found in its directory.
    """
    manifest = read_warehouse_manifest(root)
    status = manifest.get("validation_status", "pass")
    if status != "pass":
        raise ValueError(
            f"the manifest records validation_status {status!r}; only "
            "'pass' means the warehouse was read back and checked"
        )
    for entry in manifest["tables"]:
        _check_entry(root, entry)
    return manifest
