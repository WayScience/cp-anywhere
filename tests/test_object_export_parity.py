"""The object-crop export, held to the shared fixture.

Boxes, areas and masks must equal the NumPy specification. Lossless crops must
decode to the source pixels with independent readers (Pillow and tifffile). JPEG
crops must decode to the scaled crop within quantisation. The image bytes must
equal the bytes the fixture pins, which the WASM check holds to as well.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from cp_anywhere import _native
from cp_anywhere.object_export import (
    build_object_rows,
    encode_object_image_jpeg,
    encode_object_image_png,
    encode_object_image_tiff,
)

FIXTURE = json.loads(
    (
        Path(__file__).resolve().parent.parent
        / "fixtures"
        / "object_export"
        / "object_export.json"
    ).read_text()
)
# The fixture crops are white noise, the hardest input for JPEG. Pillow at
# quality 85 without chroma subsampling gives a mean error of 7.6 to 8.2 and a
# worst pixel of 41 to 49 on these same crops, so these bounds sit just above it.
SCALING_EPS = 1e-30
JPEG_MEAN_ERROR = 9.0
JPEG_MAX_ERROR = 50.0


def _run(case: dict) -> tuple[dict, list[bytes], list[bytes]]:
    pixels = base64.b64decode(case["pixels_b64"])
    labels = np.frombuffer(base64.b64decode(case["labels_b64"]), dtype="<u4")
    summary, images, masks = _native.export_object_crops(
        json.dumps(case["request"]), pixels, labels
    )
    return json.loads(summary), images, masks


def _planes(case: dict) -> list[np.ndarray]:
    request = case["request"]
    size = request["rows"] * request["cols"]
    raw = base64.b64decode(case["pixels_b64"])
    out = []
    at = 0
    for channel in request["channels"]:
        dtype = np.dtype(channel["dtype"]).newbyteorder("<")
        end = at + size * dtype.itemsize
        out.append(
            np.frombuffer(raw[at:end], dtype=dtype).reshape(
                request["rows"], request["cols"]
            )
        )
        at = end
    return out


def _scaled(crop: np.ndarray) -> np.ndarray:
    values = np.where(np.isfinite(crop), crop, np.nan).astype(np.float64)
    if not np.isfinite(values).any():
        return np.zeros(values.shape)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if hi - lo <= SCALING_EPS:
        return np.zeros(values.shape)
    scaled = np.rint((values - lo) / (hi - lo) * 255.0).clip(0, 255)
    return np.nan_to_num(scaled, nan=0.0)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["name"])
def test_the_export_matches_the_fixture_and_its_decoders(case: dict) -> None:
    summary, images, masks = _run(case)
    assert summary["image_column"] == case["image_column"]
    assert summary["channels"] == case["channels"]
    assert len(summary["rows"]) == len(case["rows"]) == len(images) == len(masks)
    planes = _planes(case)
    fmt = case["request"]["format"]
    for got, want, image, mask in zip(
        summary["rows"], case["rows"], images, masks, strict=True
    ):
        for key in (
            "scope",
            "object_id",
            "row_min",
            "row_max",
            "col_min",
            "col_max",
            "area_pixels",
        ):
            assert got[key] == want[key], (case["name"], key)
        assert zlib.decompress(mask).hex() == want["mask_packed_hex"]
        assert hashlib.sha256(mask).hexdigest() == want["mask_sha256"]
        assert hashlib.sha256(image).hexdigest() == want["image_sha256"], case["name"]
        assert len(image) == want["image_bytes"]
        r0, r1, c0, c1 = (want[k] for k in ("row_min", "row_max", "col_min", "col_max"))
        crops = [plane[r0 : r1 + 1, c0 : c1 + 1] for plane in planes]
        if fmt == "tiff":
            decoded = tifffile.imread(io.BytesIO(image))
            expected = crops[0] if len(crops) == 1 else np.stack(crops, axis=-1)
            assert decoded.dtype == expected.dtype
            assert np.array_equal(decoded, expected), case["name"]
        elif fmt == "png":
            decoded = np.asarray(Image.open(io.BytesIO(image)))
            expected = crops[0] if len(crops) == 1 else np.stack(crops, axis=-1)
            assert np.array_equal(decoded, expected), case["name"]
        else:
            decoded = np.asarray(Image.open(io.BytesIO(image))).astype(np.float64)
            expected = (
                _scaled(crops[0])
                if len(crops) == 1
                else np.stack([_scaled(c) for c in crops], axis=-1)
            )
            assert decoded.shape == expected.shape
            error = np.abs(decoded - expected)
            assert error.mean() <= JPEG_MEAN_ERROR, case["name"]
            assert error.max() <= JPEG_MAX_ERROR, case["name"]


@pytest.mark.parametrize("case", FIXTURE["refusals"], ids=lambda c: c["name"])
def test_bad_requests_are_refused_with_a_reason(case: dict) -> None:
    pixels = base64.b64decode(case["pixels_b64"])
    labels = np.frombuffer(base64.b64decode(case["labels_b64"]), dtype="<u4")
    with pytest.raises(ValueError) as caught:
        _native.export_object_crops(json.dumps(case["request"]), pixels, labels)
    assert case["error_contains"] in str(caught.value)


def test_the_same_request_gives_the_same_bytes_twice() -> None:
    for case in FIXTURE["cases"]:
        _, first, first_masks = _run(case)
        _, second, second_masks = _run(case)
        assert first == second
        assert first_masks == second_masks


def _frame_inputs() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    labels = np.zeros((6, 6), dtype=np.int64)
    labels[1:4, 1:5] = 1
    image = np.arange(36, dtype=np.int32).reshape(6, 6)
    return labels, {"A": image}


def test_jpeg_scales_any_numeric_dtype_but_lossless_formats_need_native_types() -> None:
    labels, images = _frame_inputs()
    ids = {"N": np.array([1])}
    rows = build_object_rows(
        "i", images, {"N": labels}, ["A"], ids, image_format="jpeg", jpeg_quality=85
    )
    blob = rows[0]["image_jpeg"]
    assert isinstance(blob, bytes)
    assert blob[:2] == b"\xff\xd8"
    for image_format in ("tiff", "png"):
        with pytest.raises(ValueError, match="int32"):
            build_object_rows(
                "i",
                images,
                {"N": labels},
                ["A"],
                ids,
                image_format=image_format,
                jpeg_quality=85,
            )


def test_mismatched_label_and_image_shapes_are_refused() -> None:
    labels, _ = _frame_inputs()
    images = {"A": np.zeros((6, 6))}
    with pytest.raises(ValueError, match="shape"):
        build_object_rows(
            "i",
            images,
            {"N": labels[:5]},
            ["A"],
            {"N": np.array([1])},
            image_format="tiff",
            jpeg_quality=85,
        )


def test_the_single_crop_encoders_still_work() -> None:
    crop = (np.arange(30, dtype=np.uint16) * 100).reshape(5, 6)
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(encode_object_image_png([crop])))), crop
    )
    assert np.array_equal(
        tifffile.imread(io.BytesIO(encode_object_image_tiff([crop]))), crop
    )
    assert Image.open(
        io.BytesIO(encode_object_image_jpeg([crop], quality=90))
    ).size == (
        6,
        5,
    )
    with pytest.raises(ValueError, match="1 or 3"):
        encode_object_image_jpeg([crop, crop], quality=90)
