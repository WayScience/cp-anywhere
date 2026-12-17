"""Public APR byte, file, label, and warehouse interoperability."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import cp_anywhere as cp

# A readable independent fixture, also replayed through the WASM package.
FIELD = np.asarray(
    [[9, 9, 0, 0], [9, 9, 0, 0], [9, 0, 9, 0], [0, 9, 9, 9]],
    dtype=np.uint16,
)
LABELS = np.asarray(
    [[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 2, 0], [0, 2, 2, 2]],
    dtype=np.uint32,
)
PARTICLES = 10
FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "crates/cp_anywhere/tests/fixtures/apr/particle_cases.json"
)
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_shared_byte_and_label_fixture(case: dict[str, Any]) -> None:
    shape = tuple(case["shape"])
    samples = np.asarray(case["samples"], dtype=np.uint16).reshape(shape)
    expected = bytes.fromhex(case["hex"])
    assert cp.encode_apr(samples, tolerance=case["tolerance"]) == expected
    assert cp.inspect_apr(expected) == cp.AprInfo(
        shape, case["tolerance"], case["particle_count"]
    )
    np.testing.assert_array_equal(cp.decode_apr(expected).ravel(), case["decoded"])
    np.testing.assert_array_equal(
        cp.segment_apr(expected, threshold=case["threshold"]).ravel(), case["labels"]
    )


def test_apr_round_trip_preserves_shape_dtype_and_labels() -> None:
    encoded = cp.encode_apr(FIELD)
    assert cp.inspect_apr(encoded) == cp.AprInfo(FIELD.shape, 0, PARTICLES)
    restored = cp.decode_apr(encoded)
    assert restored.dtype == np.uint16
    np.testing.assert_array_equal(restored, FIELD)
    labels = cp.segment_apr(encoded, threshold=9)
    assert labels.dtype == np.uint32
    np.testing.assert_array_equal(labels, LABELS)


def test_encoding_accepts_noncontiguous_unsigned_planes() -> None:
    plane = FIELD.T
    assert not plane.flags.c_contiguous
    np.testing.assert_array_equal(cp.decode_apr(cp.encode_apr(plane)), plane)


def test_apr_is_not_an_implicit_conversion_for_other_dtypes() -> None:
    with pytest.raises(TypeError, match="uint16"):
        cp.encode_apr(FIELD.astype(np.float64))


def test_load_array_reads_cpa_apr_files(tmp_path: Path) -> None:
    path = tmp_path / "field.cpa-apr"
    path.write_bytes(cp.encode_apr(FIELD))
    np.testing.assert_array_equal(cp.load_array(path), FIELD)


def test_apr_payloads_round_trip_through_the_warehouse(tmp_path: Path) -> None:
    image_id = "demo_field_01"
    blob = cp.encode_apr(FIELD)
    meta = cp.inspect_apr(blob)
    measurements = cp.measure(
        {"DNA": FIELD},
        {"Nuclei": LABELS},
        image_id=image_id,
        families=("image_intensity", "object_intensity"),
    )
    ids = {"dataset_id": "demo", "image_id": image_id, "channel": "DNA"}
    cp.write_warehouse(
        tmp_path / "warehouse",
        measurements,
        extra_tables=[
            cp.WarehouseTable(
                name="images.image_assets",
                role="image_assets",
                data=[
                    {
                        **ids,
                        "shape": list(meta.shape),
                        "dtype": "uint16",
                        "encoding": "cpa-apr-v1",
                        "tolerance": meta.tolerance,
                    }
                ],
            ),
            cp.WarehouseTable(
                name="images.source_images",
                role="source_images",
                data=[{**ids, "image_bytes": blob}],
            ),
        ],
    )
    root = tmp_path / "warehouse"
    manifest = cp.validate_warehouse(root)
    assert {entry["table_name"] for entry in manifest["tables"]} >= {
        "images.image_assets",
        "images.source_images",
        "profiles.nuclei_profiles",
    }
    (row,) = cp.read_warehouse_table(root, "images.source_images").to_pylist()
    assert row["image_id"] == image_id
    np.testing.assert_array_equal(cp.decode_apr(row["image_bytes"]), FIELD)


def test_apr_rejects_untrusted_bytes() -> None:
    blob = cp.encode_apr(FIELD)
    with pytest.raises(ValueError, match="truncated"):
        cp.decode_apr(blob[:-1])
    with pytest.raises(ValueError, match="trailing"):
        cp.segment_apr(blob + b"\0", threshold=9)


def test_apr_scalar_arguments_do_not_wrap() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        cp.encode_apr(FIELD, tolerance=-1)
    with pytest.raises(ValueError, match="threshold"):
        cp.segment_apr(cp.encode_apr(FIELD), threshold=65536)
