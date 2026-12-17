"""Tests for the optional MorphEm family (:mod:`cp_anywhere.morphem`).

The tests are structural and error-contract only: embedding parity with
the pinned torch oracle is proven bit-for-bit in the feature-gated Rust
kernel against ``crates/cp_anywhere/tests/morphem_fixtures/`` (the pyo3
surface only marshals the same native code path), so it is not repeated
here. The embedding-path tests need the pinned graph, which is NOT
committed; they run when ``MORPHEM_ONNX`` names it (the dedicated CI job
and ``poe test-morphem`` set it) and stay quiet otherwise.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet
import pytest

from cp_anywhere import (
    MeasurementResult,
    _native,
    fetch_morphem_model,
    measure_morphem,
    read_parquet_feature_names,
)
from cp_anywhere.morphem import (
    MORPHEM_GRAPH_SHA256,
    MorphemEmbeddings,
    default_model_cache_dir,
    read_morphem_embeddings,
)

pytestmark = pytest.mark.skipif(
    not hasattr(_native, "measure_morphem"),
    reason="native build without the morphem-model cargo feature",
)

_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "crates/cp_anywhere/tests/morphem_fixtures/morphem_oracle.json"
)


# The MorphEm ViT-Small embeds every channel into a 384-dim CLS vector.
_EMBEDDING_DIM = 384


def _graph_bytes() -> bytes:
    path = os.environ.get("MORPHEM_ONNX")
    if not path:
        pytest.skip("MORPHEM_ONNX does not name the pinned graph")
    return Path(path).read_bytes()


_TEST_OBJECT_COUNT = 2


def _small_field() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(11)
    image = rng.uniform(0, 65535, size=(32, 32)).astype(np.float32)
    labels = np.zeros((32, 32), dtype=np.uint32)
    labels[4:20, 4:20] = 1
    labels[20:32, 20:32] = 2
    return {"DNA": image}, {"Nuclei": labels}


def test_missing_native_build_raises_the_rebuild_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(_native, "measure_morphem", raising=False)
    images, objects = _small_field()
    with pytest.raises(ImportError, match=r"maturin develop --features morphem-model"):
        measure_morphem(images, objects, model=b"x")


def test_missing_model_names_the_cache_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # point the default cache at this test's own empty directory so the
    # test stays independent of any graph the user may already have
    monkeypatch.setattr(
        "cp_anywhere.morphem.default_model_cache_dir",
        lambda: tmp_path,
    )
    images, objects = _small_field()
    with pytest.raises(ValueError, match="default cache has no file"):
        measure_morphem(images, objects)


def test_rejects_labels_above_the_uint32_range() -> None:
    images, _ = _small_field()
    labels = np.zeros((32, 32), dtype=np.uint64)
    labels[4:20, 4:20] = 4294967296  # one above uint32 max: would wrap to 0
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        measure_morphem(images, {"Nuclei": labels}, model=b"x")


def test_rejects_a_reserved_image_compartment() -> None:
    images, objects = _small_field()
    with pytest.raises(ValueError, match="reserved whole-image scope"):
        measure_morphem(images, {"Image": objects["Nuclei"]}, model=b"x")


def test_rejects_mismatched_or_shared_names() -> None:
    images, objects = _small_field()
    with pytest.raises(ValueError, match="one shared grid"):
        measure_morphem(
            images,
            {"Nuclei": objects["Nuclei"], "Extra": np.zeros((8, 88), np.uint32)},
            model=b"x",
        )
    with pytest.raises(ValueError, match="distinct"):
        measure_morphem(
            {"Cells": images["DNA"]}, {"Cells": objects["Nuclei"]}, model=b"x"
        )


def test_embeds_objects_and_stores_in_the_standard_tables(
    tmp_path: Path,
) -> None:
    model = _graph_bytes()
    images, objects = _small_field()
    result = measure_morphem(images, objects, model=model, image_id="PLATE01")

    assert isinstance(result, MeasurementResult)
    assert result.image_id == "PLATE01"
    assert list(result.object_ids) == ["Nuclei"]
    assert result.object_ids["Nuclei"].tolist() == [1, 2]
    columns = result.features["Nuclei"]
    assert "MorphEm_Feature000_DNA" in columns
    assert len(columns) == _EMBEDDING_DIM
    for name in columns:
        values = np.asarray(columns[name])
        assert len(values) == _TEST_OBJECT_COUNT, name
        assert np.isfinite(values).all(), name

    directory = tmp_path / "arrays"
    result.to_parquet(directory, mode="array")
    parquet = directory / "Per_Nuclei.parquet"
    names = read_parquet_feature_names(parquet)
    assert set(names) == set(columns)


def test_fixture_parity_through_the_native_path() -> None:
    """The pinned graph, through the same native kernel Python uses,
    reproduces a fixture oracle case from its raw crop."""
    fixture = json.loads(_FIXTURE.read_text())
    case = fixture["cases"][0]
    crop = np.frombuffer(base64.b64decode(case["crop_base64"]), dtype="<u2").reshape(
        case["crop_shape"]
    )
    expected = np.frombuffer(base64.b64decode(case["expected_base64"]), dtype="<f4")
    graph = _graph_bytes()

    result = measure_morphem(
        {"DNA": crop.astype(np.float32)},
        {"Cells": np.ones(crop.shape, dtype=np.uint32)},
        model=graph,
        crop_size=int(crop.shape[0]),
        seed=7,
    )
    assert isinstance(result, MeasurementResult)
    columns = result.features["Cells"]
    for dim in range(384):
        values = np.asarray(columns[f"MorphEm_Feature{dim:03d}_DNA"])
        got = float(values[0])
        want = float(expected[dim])
        assert abs(got - want) <= 5e-5 + 1e-5 * abs(want), (dim, got, want)


def test_fetch_morphem_model_verifies_and_refuses_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"graph bytes"
    digest = hashlib.sha256(payload).hexdigest()
    request_counter = {"count": 0}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            request_counter["count"] += 1
            if request_counter["count"] > 1:
                return b""
            return payload

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda _url: FakeResponse(), raising=True
    )

    destination = tmp_path / "graph.onnx"
    saved = fetch_morphem_model("file:///graph.onnx", digest, destination)
    assert saved == destination
    assert destination.read_bytes() == payload

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        fetch_morphem_model("file:///graph.onnx", digest, destination)

    with pytest.raises(ValueError, match="refusing to save"):
        fetch_morphem_model(
            "file:///graph.onnx",
            "0" * 64,
            tmp_path / "imposter.onnx",
        )


def test_default_cache_dir_documented_location() -> None:
    if os.name == "nt":
        assert "LOCALAPPDATA" in str(default_model_cache_dir()) or (
            "AppData" in str(default_model_cache_dir())
        )
    else:
        assert str(default_model_cache_dir()) == (
            str(Path.home() / ".cache" / "cp_anywhere" / "morphem")
        )


def test_the_pinned_graph_sha_is_the_NOTICE_pin() -> None:
    notice = (
        Path(__file__).resolve().parent.parent
        / "src/cp_anywhere/data/morphem/NOTICE.md"
    )
    assert MORPHEM_GRAPH_SHA256 in notice.read_text()


def test_wide_format_matches_the_flat_columns() -> None:
    model = _graph_bytes()
    images, objects = _small_field()
    flat = measure_morphem(images, objects, model=model)
    wide = measure_morphem(images, objects, model=model, wide=True)

    assert isinstance(wide, MorphemEmbeddings)
    assert wide.image_id == flat.image_id
    assert list(wide.embeddings) == ["Nuclei"]
    values = np.asarray(wide.embeddings["Nuclei"]["DNA"])
    assert values.shape == (_TEST_OBJECT_COUNT, _EMBEDDING_DIM)
    assert isinstance(flat, MeasurementResult)
    columns = flat.features["Nuclei"]
    for dim in range(_EMBEDDING_DIM):
        column = columns[f"MorphEm_Feature{dim:03d}_DNA"]
        assert np.array_equal(values[:, dim], np.asarray(column))


def test_wide_format_writes_and_round_trips(tmp_path: Path) -> None:
    model = _graph_bytes()
    images, objects = _small_field()
    wide = measure_morphem(images, objects, model=model, image_id="WIDE1", wide=True)
    assert isinstance(wide, MorphemEmbeddings)

    dataset = tmp_path / "morphem-wide"
    wide.to_parquet(dataset, if_exists="replace")
    written = sorted(path.name for path in dataset.glob("*.parquet"))
    assert written == ["Per_Nuclei_WIDE1.parquet"]

    round_trip = read_morphem_embeddings(dataset / written[0])
    assert round_trip.image_id == "WIDE1"
    assert np.array_equal(round_trip.object_ids["Nuclei"], wide.object_ids["Nuclei"])
    assert np.array_equal(
        round_trip.embeddings["Nuclei"]["DNA"], wide.embeddings["Nuclei"]["DNA"]
    )

    parquet_file = pyarrow.parquet.read_table(dataset / written[0])
    embedding_field = parquet_file.schema.field("MorphEm_DNA")
    assert str(embedding_field.type).endswith("fixed_size_list<element: double>[384]")
    positions = json.loads(
        embedding_field.metadata[b"cp_anywhere.feature_names"].decode("utf-8")
    )
    assert positions[0] == "MorphEm_Feature000_DNA"
    assert positions[-1] == "MorphEm_Feature383_DNA"

    with pytest.raises(FileExistsError, match="already written"):
        wide.to_parquet(dataset)


def test_wide_format_accumulates_across_images(tmp_path: Path) -> None:
    model = _graph_bytes()
    images, objects = _small_field()
    dataset = tmp_path / "morphem-wide"
    for image_id in ("A", "B"):
        result = measure_morphem(
            images, objects, model=model, image_id=image_id, wide=True
        )
        assert isinstance(result, MorphemEmbeddings)
        result.to_parquet(dataset)
    assert sorted(path.name for path in dataset.glob("*.parquet")) == [
        "Per_Nuclei_A.parquet",
        "Per_Nuclei_B.parquet",
    ]
    first = read_morphem_embeddings(dataset / "Per_Nuclei_A.parquet")
    assert first.image_id == "A"


def test_multi_channel_wide_format_carries_each_channel(tmp_path: Path) -> None:
    images, objects = _small_field()
    model = _graph_bytes()
    wide = measure_morphem(images, objects, model=model, wide=True)
    assert isinstance(wide, MorphemEmbeddings)
    assert sorted(wide.embeddings["Nuclei"]) == ["DNA"]
    shifted = np.roll(images["DNA"], 8, axis=0)
    two_channel = measure_morphem(
        {**images, "Actin": shifted},
        objects,
        model=model,
        image_id="MC",
        wide=True,
    )
    assert isinstance(two_channel, MorphemEmbeddings)
    assert sorted(two_channel.embeddings["Nuclei"]) == ["Actin", "DNA"]
    # the two channels embed different crops, so their columns differ
    assert not np.array_equal(
        two_channel.embeddings["Nuclei"]["DNA"][0],
        two_channel.embeddings["Nuclei"]["Actin"][0],
    )
    dataset = tmp_path / "mc"
    two_channel.to_parquet(dataset)
    round_trip = read_morphem_embeddings(dataset / "Per_Nuclei_MC.parquet")
    assert set(round_trip.embeddings["Nuclei"]) == {"Actin", "DNA"}


def test_wide_if_exists_rejects_unknown_values(tmp_path: Path) -> None:
    images, objects = _small_field()
    model = _graph_bytes()
    wide = measure_morphem(images, objects, model=model, wide=True)
    assert isinstance(wide, MorphemEmbeddings)
    with pytest.raises(ValueError, match="append"):
        wide.to_parquet(tmp_path, if_exists="clobber")
