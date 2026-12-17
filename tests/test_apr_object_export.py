"""Round-trip real Parquet and DuckDB rows with optional CPA-APR crops."""

from pathlib import Path
from typing import TypedDict

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import cp_anywhere as cp
from cp_anywhere.object_export import decode_mask_rle, read_objects_parquet

IMAGE = np.array(
    [[0, 0, 4, 0], [0, 1001, 1002, 0], [0, 1000, 1001, 9000]], dtype=np.uint16
)
LABELS = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 2]], dtype=np.uint32)


class AprOptions(TypedDict, total=False):
    apr_tolerance: int


@pytest.fixture
def result() -> cp.MeasurementResult:
    return cp.measure(
        {"DNA": IMAGE},
        {"Nuclei": LABELS},
        image_id="field",
        families=("object_intensity",),
    )


@pytest.mark.parametrize("backend", ["parquet", "duckdb"])
@pytest.mark.parametrize(
    "options", [{}, {"apr_tolerance": 1}], ids=["exact", "bounded-error"]
)
def test_apr_object_crops_round_trip(
    result: cp.MeasurementResult, tmp_path: Path, backend: str, options: AprOptions
) -> None:
    path = tmp_path / f"objects.{backend}"
    write = (
        result.to_objects_parquet if backend == "parquet" else result.to_objects_duckdb
    )
    write(
        path,
        images={"DNA": IMAGE},
        objects={"Nuclei": LABELS},
        image_format="apr",
        **options,
    )
    if backend == "parquet":
        table = read_objects_parquet(path)
        assert table.schema.field("image_apr").type == pa.binary()
    else:
        with duckdb.connect(str(path), read_only=True) as db:
            table = db.sql("select * from SegmentationObjects").to_arrow_table()
    assert "image_jpeg" not in table.column_names
    rows = sorted(table.to_pylist(), key=lambda row: row["object_id"])
    assert [
        (r["image_id"], r["scope"], r["object_id"], r["channels"]) for r in rows
    ] == [("field", "Nuclei", 1, "DNA"), ("field", "Nuclei", 2, "DNA")]
    tolerance = options.get("apr_tolerance", 0)
    for row in rows:
        box = np.s_[
            row["row_min"] : row["row_max"] + 1, row["col_min"] : row["col_max"] + 1
        ]
        crop = IMAGE[box]
        blob = row["image_apr"]
        assert blob == cp.encode_apr(crop, tolerance=tolerance)
        decoded = cp.decode_apr(blob)
        assert decoded.dtype == np.uint16
        if tolerance == 0:
            np.testing.assert_array_equal(decoded, crop)
        else:
            assert np.max(np.abs(decoded.astype(np.int32) - crop)) <= tolerance
        np.testing.assert_array_equal(
            decode_mask_rle(row["mask_rle"], crop.shape),
            LABELS[box] == row["object_id"],
        )


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (("apr", ["DNA", "Actin"], np.uint16, 0), "one channel"),
        (("apr", ["DNA"], np.float32, 0), "uint16"),
        (("apr", ["DNA"], np.uint16, -1), "apr_tolerance"),
        (("apr", ["DNA"], np.uint16, 65536), "apr_tolerance"),
        (("jpeg", ["DNA"], np.uint16, 1), "apr_tolerance"),
    ],
)
def test_crop_export_rejects_invalid_apr_options(
    result: cp.MeasurementResult,
    tmp_path: Path,
    options: tuple[str, list[str], type[np.generic], int],
    match: str,
) -> None:
    image_format, channels, dtype, tolerance = options
    path = tmp_path / "invalid.parquet"
    with pytest.raises(ValueError, match=match):
        result.to_objects_parquet(
            path,
            images={"DNA": IMAGE.astype(dtype), "Actin": IMAGE},
            objects={"Nuclei": LABELS},
            channels=channels,
            image_format=image_format,
            apr_tolerance=tolerance,
        )
    assert not path.exists()


@pytest.mark.parametrize("backend", ["parquet", "duckdb"])
def test_appending_a_different_codec_does_not_hide_or_mislabel_crops(
    result: cp.MeasurementResult, tmp_path: Path, backend: str
) -> None:
    path = tmp_path / ("objects" if backend == "parquet" else "objects.duckdb")
    write = (
        result.to_objects_parquet if backend == "parquet" else result.to_objects_duckdb
    )
    write(path, images={"DNA": IMAGE}, objects={"Nuclei": LABELS})
    with pytest.raises(ValueError, match="image_apr"):
        write(
            path, images={"DNA": IMAGE}, objects={"Nuclei": LABELS}, image_format="apr"
        )
    if backend == "parquet":
        blobs = read_objects_parquet(path)["image_jpeg"].to_pylist()
    else:
        with duckdb.connect(str(path), read_only=True) as db:
            blobs = [
                blob
                for (blob,) in db.execute(
                    "SELECT image_jpeg FROM SegmentationObjects"
                ).fetchall()
            ]
    assert len(blobs) == len(result.object_ids["Nuclei"])
    assert all(blob.startswith(b"\xff\xd8") for blob in blobs)
