"""Tests for the optional SAM-Med3D feature family.

The parity tests replay the committed oracle fixture
(``crates/cp_anywhere/tests/sammed3d_fixtures/sammed3d_oracle.json``)
through :func:`cp_anywhere.measure_sammed3d` with the pinned graph named
by ``SAMMED3D_ONNX`` (exported by ``scripts/sammed3d/convert.py``); they
skip when the graph is absent, like the morphem suite does with
``MORPHEM_ONNX``.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from cp_anywhere import (
    SAMMED3D_GRAPH_SHA256,
    fetch_sammed3d_model,
    measure_sammed3d,
)
from cp_anywhere.sammed3d import _INPUT_SIZE

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "crates/cp_anywhere/tests/sammed3d_fixtures/sammed3d_oracle.json"
)
FEATURE_COUNT = 5 * 384 + 4
CHANNEL = "DAPI"
SCOPE = "Nuclei"


def graph_bytes() -> bytes:
    """The pinned graph's bytes when SAMMED3D_ONNX names them."""
    path = os.environ.get("SAMMED3D_ONNX") or ""
    if not path:
        pytest.skip(
            "SAMMED3D_ONNX is not set (export with scripts/sammed3d/convert.py)"
        )
    return Path(path).read_bytes()


def fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_bytes())


def small_case() -> dict:
    """The first fixture case (lowest-volume) as a python dict."""
    return fixture()["cases"][0]


def decode_volume(case: dict) -> np.ndarray:
    shape = tuple(case["volume_shape"])
    raw = base64.b64decode(case["volume_base64"])
    return np.frombuffer(raw, dtype="<u2").reshape(shape).astype(np.float32)


def decode_labels(case: dict) -> np.ndarray:
    shape = tuple(case["volume_shape"])
    raw = base64.b64decode(case["labels_base64"])
    return np.frombuffer(raw, dtype="<u4").reshape(shape)


def decode_tokens(object_record: dict) -> np.ndarray:
    raw = base64.b64decode(object_record["token_embeddings_base64"])
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def decode_iou(object_record: dict) -> np.ndarray:
    raw = base64.b64decode(object_record["iou_logits_base64"])
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def feature_name(position: int) -> str:
    token_values = 5 * 384
    if position < token_values:
        return f"SAM3D_Feature{position:04d}_{CHANNEL}"
    return f"SAM3D_IoULogit{position - token_values}_{CHANNEL}"


def test_parity_against_the_oracle_fixture() -> None:
    model = graph_bytes()
    for case in fixture()["cases"]:
        result = measure_sammed3d(
            {CHANNEL: decode_volume(case)},
            {SCOPE: decode_labels(case)},
            model=model,
            crop_size=int(case["crop_size"]),
            seed=7,
            image_id=str(case["name"]),
        )
        assert result.image_id == case["name"]
        for object_record in case["objects"]:
            object_id = int(object_record["object_id"])
            index = [int(v) for v in result.object_ids[SCOPE]].index(object_id)
            expected_tokens = decode_tokens(object_record)
            for position, want in enumerate(expected_tokens):
                column = np.asarray(result.features[SCOPE][feature_name(position)])
                got = column[index]
                tolerance = 5e-5 + 1e-5 * abs(want)
                assert abs(got - want) <= tolerance, (
                    f"token {position} on {case['name']}: {got} vs {want}"
                )
            expected_iou = decode_iou(object_record)
            for offset, want in enumerate(expected_iou):
                column = np.asarray(
                    result.features[SCOPE][feature_name(5 * 384 + offset)]
                )
                got = column[index]
                tolerance = 5e-5 + 1e-5 * abs(want)
                assert abs(got - want) <= tolerance, (
                    f"iou {offset} on {case['name']}: {got} vs {want}"
                )


def test_feature_layout_and_object_ids() -> None:
    model = graph_bytes()
    case = small_case()
    result = measure_sammed3d(
        {CHANNEL: decode_volume(case)},
        {SCOPE: decode_labels(case)},
        model=model,
        crop_size=96,
        seed=7,
    )
    columns = list(result.features[SCOPE])
    assert len(columns) == FEATURE_COUNT
    assert columns[0] == f"SAM3D_Feature0000_{CHANNEL}"
    assert columns[5 * 384 - 1] == f"SAM3D_Feature1919_{CHANNEL}"
    assert f"SAM3D_IoULogit0_{CHANNEL}" in columns
    assert f"SAM3D_IoULogit3_{CHANNEL}" in columns
    object_ids = list(result.object_ids[SCOPE])
    assert object_ids == sorted(object_ids)
    assert 0 not in object_ids
    for name in columns:
        assert isinstance(result.features[SCOPE][name], np.ndarray)
        values = np.asarray(result.features[SCOPE][name])
        assert values.dtype == np.float64
        assert values.shape == (len(object_ids),)


def test_validation_rejects_bad_crops_grids_and_labels() -> None:
    case = small_case()
    volume = decode_volume(case)
    labels = decode_labels(case)
    model = graph_bytes()

    with pytest.raises(ValueError, match=r"crop_size must be in \[1, 128\]"):
        measure_sammed3d({CHANNEL: volume}, {SCOPE: labels}, model=model, crop_size=129)

    with pytest.raises(ValueError, match="must share the grid"):
        measure_sammed3d(
            {CHANNEL: volume, "FITC": volume[:, :4, :]},
            {SCOPE: labels},
            model=model,
        )

    with pytest.raises(ValueError, match="must be a 3D volume"):
        measure_sammed3d({CHANNEL: volume[0]}, {SCOPE: labels}, model=model)

    with pytest.raises(ValueError, match="must share the volume grid"):
        measure_sammed3d({CHANNEL: volume}, {SCOPE: labels[:, :4, :]}, model=model)

    overflow = labels.astype(np.uint64) + np.uint64(2**32)
    with pytest.raises(ValueError, match="labels must fit unsigned 32-bit"):
        measure_sammed3d({CHANNEL: volume}, {SCOPE: overflow}, model=model)


def test_missing_graph_names_the_fetch_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "cp_anywhere.sammed3d.default_model_cache_dir",
        lambda: tmp_path / "cache",
    )
    case = small_case()
    with pytest.raises(ValueError, match=r"default cache has no file at .*cache"):
        measure_sammed3d(
            {CHANNEL: decode_volume(case)},
            {SCOPE: decode_labels(case)},
            # no model, no SAMMED3D_ONNX default cache entry
        )


def test_missing_extension_names_the_rebuild(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:

    monkeypatch.setenv("SAMMED3D_ONNX", str(tmp_path / "unused.onnx"))

    module = importlib.import_module("cp_anywhere.sammed3d")
    if "cp_anywhere._native" in sys.modules and hasattr(
        sys.modules["cp_anywhere._native"], "measure_sammed3d"
    ):
        # The feature build ships the kernel; the error path is covered by
        # the packaging job that builds without the feature.
        pytest.skip("the sammed3d-model feature is built in")
    # A resolvable model argument skips the graph check, exposing the
    # kernel error itself.
    cube = np.zeros((2, 2, 2), dtype=np.float32)
    labels = np.zeros((2, 2, 2), dtype=np.uint32)
    with pytest.raises(ImportError, match="sammed3d-model"):
        module.measure_sammed3d({CHANNEL: cube}, {SCOPE: labels}, model=b"graph")


def test_fetch_verifies_and_never_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"fake graph bytes"
    digest = hashlib.sha256(payload).hexdigest()

    class FakeResponse:
        def __init__(self, data: bytes) -> None:
            self.data = data

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            self.data = b""

        def read(self, size: int) -> bytes:
            data = self.data[:size] if size else self.data
            self.data = self.data[len(data) :]
            return data

    # A mismatching download must be refused before any write happens.
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, *args, **kwargs: FakeResponse(b"tampered"),
    )
    destination = tmp_path / "graph.onnx"
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_sammed3d_model("https://example.invalid/graph.onnx", digest)
    assert not destination.exists()

    # A matching download is saved and a second fetch refuses clobber.
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, *args, **kwargs: FakeResponse(payload),
    )
    saved = fetch_sammed3d_model(
        "https://example.invalid/graph.onnx", digest, destination
    )
    assert saved == destination
    assert destination.read_bytes() == payload
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        fetch_sammed3d_model("https://example.invalid/graph.onnx", digest, destination)

    # The default destination honors the per-user cache convention.
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, *args, **kwargs: FakeResponse(payload),
    )
    monkeypatch.setattr(
        "cp_anywhere.sammed3d.default_model_cache_dir",
        lambda: tmp_path / "cache",
    )
    saved_default = fetch_sammed3d_model("https://example.invalid/other.onnx", digest)
    assert saved_default == tmp_path / "cache" / "other.onnx"


def test_the_pinned_sha_is_the_notice_pin() -> None:
    notice = (
        Path(__file__).resolve().parents[1] / "src/cp_anywhere/data/sammed3d/NOTICE.md"
    )
    assert SAMMED3D_GRAPH_SHA256 in notice.read_text()
    assert _INPUT_SIZE == 128
