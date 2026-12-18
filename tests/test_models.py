"""The Cellpose model registry through its Python binding.

These need a native build with the ``cellpose-model`` feature
(``maturin develop --features cellpose-model``); without it they skip.
"""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import _native, models
from cp_anywhere.models import ModelError, ModelRegistry

pytestmark = pytest.mark.skipif(
    not hasattr(_native, "ModelRegistry"),
    reason="native extension was built without the cellpose-model feature",
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "crates/cp_anywhere/tests/cellpose_fixtures"
ONNX = ROOT / "src/cp_anywhere/data/cellpose/nucleitorch_0.onnx"
NUCLEI_DIGEST = "a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0"

# Named constants (ruff PLR2004).
TWIN_SIDE = 64
DEFAULT_DIAMETER = 17.0
DEFAULT_NITER = 200
HALF_RESCALE = 0.5
MANY_BYTES = 100
SECOND_MODEL_LIMIT = 1
SHIFT = 3
SMALL_IMAGE = 32


def _manifest(
    model_id: str = "testlab/nuclei-copy",
    *,
    secondary: str = "unused",
    file: str = "model.onnx",
    display_name: str = "Copy of nuclei",
    digest: str | None = None,
    diameter: bool = True,
) -> dict:
    data = ONNX.read_bytes()
    defaults = {
        "diam_mean": 17.0,
        "cellprob_threshold": 0.0,
        "flow_threshold": 0.4,
        "min_size": 15,
        "max_size_fraction": 0.4,
    }
    if diameter:
        defaults["diameter"] = 17.0
    return {
        "schema_version": 1,
        "id": model_id,
        "display_name": display_name,
        "adapter": {"name": "cellpose-cpnet", "version": 1},
        "upstream": {
            "framework": "cellpose",
            "version": "3.1.1.1",
            "checkpoint": "test",
        },
        "provenance": {"origin": "user_supplied", "source": "internal test model"},
        "target": "nuclei",
        "channels": {"count": 2, "secondary": secondary},
        "network": {
            "artifact": "network",
            "input": {"layout": "NCHW", "dtype": "float32", "channels": 2},
            "outputs": {
                "flows": "flows",
                "style": "style",
                "flow_components": ["flow_y", "flow_x", "cell_probability"],
            },
        },
        "preprocessing": {"normalize": "percentile_1_99"},
        "tile": {"size": 224, "overlap": 0.1},
        "defaults": defaults,
        "artifacts": {
            "network": {
                "file": file,
                "sha256": digest or hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        },
    }


@pytest.fixture(scope="module")
def network() -> bytes:
    return ONNX.read_bytes()


@pytest.fixture
def registry() -> ModelRegistry:
    return ModelRegistry()


@pytest.fixture
def folder(tmp_path: Path, network: bytes) -> Path:
    """A model folder: manifest next to its ONNX file."""
    package = tmp_path / "model"
    package.mkdir()
    (package / "model.onnx").write_bytes(network)
    (package / "model.json").write_text(json.dumps(_manifest()), encoding="utf-8")
    return package


def _probe(name: str) -> tuple[np.ndarray, float]:
    image = np.load(FIXTURES / f"probe_{name}_image.npy")
    details = json.loads((FIXTURES / "details.json").read_text(encoding="utf-8"))
    return image, float(details["probes"][name]["diameter"])


def test_the_bundled_model_registers_with_its_pinned_identity(
    registry: ModelRegistry,
) -> None:
    info = registry.register_builtin_nuclei()
    assert info.id == "nuclei"
    assert info.digest == NUCLEI_DIGEST
    assert info.identity == f"nuclei@sha256:{NUCLEI_DIGEST}"
    assert (info.origin, info.target, info.secondary_channel) == (
        "official",
        "nuclei",
        "unused",
    )
    assert info.capability["status"] == "supported"
    assert info.capability["scientific_quality"] == "not_assessed"
    assert registry.models() == [info]
    assert registry.register_builtin_nuclei() == info
    assert len(registry.models()) == 1


def test_a_registered_copy_gives_the_legacy_labels_and_the_real_cellpose_masks(
    registry: ModelRegistry, folder: Path, network: bytes
) -> None:
    info = registry.register(
        folder / "model.json"
    )  # artifacts read from its own folder
    assert info.id == "testlab/nuclei-copy"
    assert info.digest == NUCLEI_DIGEST
    details = json.loads((FIXTURES / "details.json").read_text(encoding="utf-8"))
    for name in details["probes"]:
        image, diameter = _probe(name)
        result = registry.segment(image, info, diameter=diameter)
        legacy = _native.cellpose_segment(
            np.ascontiguousarray(image, dtype=np.float32),
            *image.shape,
            network,
            diameter=diameter,
        )
        legacy_labels = np.asarray(legacy["labels"], dtype=np.uint32).reshape(
            image.shape
        )
        np.testing.assert_array_equal(result.labels, legacy_labels, err_msg=name)
        assert result.object_count == legacy["object_count"]
        assert result.effective["model_digest"] == NUCLEI_DIGEST
    # Probes with no decode noise match the real Cellpose masks exactly.
    for name in ("twin_blobs", "bdbc007_dna"):
        image, diameter = _probe(name)
        oracle = np.load(FIXTURES / f"probe_{name}_oracle_masks.npy").astype(np.uint32)
        np.testing.assert_array_equal(
            registry.segment(image, "testlab/nuclei-copy", diameter=diameter).labels,
            oracle,
            err_msg=name,
        )


def test_register_accepts_a_mapping_text_bytes_and_paths(
    registry: ModelRegistry, folder: Path, network: bytes
) -> None:
    mapping = _manifest("lab/one")
    first = registry.register(mapping, {"network": network})
    from_path = registry.register(
        mapping | {"id": "lab/two"}, {"network": folder / "model.onnx"}
    )
    text = json.dumps(_manifest("lab/three"))
    from_text = registry.register(text, {"network": str(folder / "model.onnx")})
    assert [m.id for m in registry.models()] == ["lab/one", "lab/two", "lab/three"]
    assert first.digest == from_path.digest == from_text.digest == NUCLEI_DIGEST
    assert registry.register(mapping, {"network": network}) == first  # idempotent
    assert len(registry.models()) == 3  # noqa: PLR2004
    with pytest.raises(ModelError) as raised:
        registry.register(text)  # JSON text has no folder to read from
    assert raised.value.code == "missing_artifact"


def test_the_manifest_cannot_point_outside_its_folder(
    registry: ModelRegistry, tmp_path: Path, network: bytes
) -> None:
    outside = tmp_path / "outside.onnx"
    outside.write_bytes(network)
    package = tmp_path / "model"
    package.mkdir()
    for index, bad in enumerate(
        ["../outside.onnx", "sub/model.onnx", "/abs/model.onnx", ".."]
    ):
        path = package / f"bad{index}.json"
        path.write_text(json.dumps(_manifest(file=bad)), encoding="utf-8")
        with pytest.raises(ModelError) as raised:
            registry.register(path)
        assert raised.value.code == "invalid_manifest", bad
    # A symbolic link in the folder that leaves it is refused too.
    link = package / "linked.onnx"
    link.symlink_to(outside)
    path = package / "linked.json"
    path.write_text(json.dumps(_manifest(file="linked.onnx")), encoding="utf-8")
    with pytest.raises(ModelError) as raised:
        registry.register(path)
    assert raised.value.code == "invalid_manifest"
    assert "outside" in raised.value.message
    assert registry.models() == []


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda m: m.update(id="nuclei"), "reserved_id"),
        (lambda m: m.update(id="cyto3"), "reserved_id"),
        (lambda m: m.update(id="cellpose/mine"), "reserved_id"),
        (lambda m: m.update(id="no-namespace"), "invalid_manifest"),
        (lambda m: m["provenance"].update(origin="official"), "invalid_manifest"),
        (lambda m: m["adapter"].update(name="stardist"), "unsupported_architecture"),
        (lambda m: m["upstream"].update(version="4.2.0"), "unsupported_architecture"),
        (lambda m: m["preprocessing"].update(normalize="none"), "unsupported_option"),
        (lambda m: m.update(hook="run.py"), "invalid_manifest"),
        (lambda m: m["defaults"].pop("diam_mean"), "invalid_manifest"),
        (
            lambda m: m["artifacts"]["network"].update(sha256="0" * 64),
            "digest_mismatch",
        ),
        (lambda m: m["artifacts"]["network"].update(size=5), "digest_mismatch"),
    ],
)
def test_a_refused_manifest_names_its_reason(
    registry: ModelRegistry, network: bytes, change: Callable[[dict], object], code: str
) -> None:
    manifest = _manifest()
    change(manifest)
    with pytest.raises(ModelError) as raised:
        registry.register(manifest, {"network": network})
    assert raised.value.code == code
    assert str(raised.value).startswith(f"[{code}] ")
    assert isinstance(raised.value, ValueError)
    assert registry.models() == []


def test_artifacts_must_be_present_declared_and_the_declared_bytes(
    registry: ModelRegistry, network: bytes
) -> None:
    manifest = _manifest()
    with pytest.raises(ModelError) as missing:
        registry.register(manifest, {})
    assert missing.value.code == "missing_artifact"
    with pytest.raises(ModelError) as extra:
        registry.register(manifest, {"network": network, "weights": b"x"})
    assert extra.value.code == "invalid_manifest"
    changed = bytearray(network)
    changed[1000] ^= 1
    with pytest.raises(ModelError) as digest:
        registry.register(manifest, {"network": bytes(changed)})
    assert digest.value.code == "digest_mismatch"
    assert "No other model is substituted" in digest.value.message
    with pytest.raises(ModelError) as junk:
        registry.register(
            _manifest(digest=hashlib.sha256(b"junk").hexdigest()) | {},
            {"network": b"junk"},
        )
    assert (
        junk.value.code == "digest_mismatch"
    )  # the size differs before the junk is even parsed


def test_limits_bound_the_registry_and_the_image(network: bytes) -> None:
    small = ModelRegistry(max_models=SECOND_MODEL_LIMIT, max_pixels=MANY_BYTES)
    small.register(_manifest("lab/a"), {"network": network})
    with pytest.raises(ModelError) as full:
        small.register(_manifest("lab/b"), {"network": network})
    assert full.value.code == "resource_limit"
    with pytest.raises(ModelError) as big:
        small.segment(np.zeros((11, 11), np.float32), "lab/a")
    assert big.value.code == "resource_limit"
    with pytest.raises(ModelError) as heavy:
        ModelRegistry(max_artifact_bytes=MANY_BYTES).register(
            _manifest("lab/c"), {"network": network}
        )
    assert heavy.value.code == "resource_limit"


def test_effective_settings_record_what_ran_and_overrides_win(
    registry: ModelRegistry,
) -> None:
    registry.register_builtin_nuclei()
    image, _ = _probe("twin_blobs")
    kept = registry.segment(image, "nuclei").effective
    assert (kept["diameter"], kept["diam_mean"], kept["niter"]) == (
        DEFAULT_DIAMETER,
        DEFAULT_DIAMETER,
        DEFAULT_NITER,
    )
    assert kept["flow_threshold"] == pytest.approx(0.4)
    assert kept["channels"] == {"primary": "image", "secondary": "zero_filled"}
    assert kept["adapter"] == {"name": "cellpose-cpnet", "version": 1}
    assert kept["shape"] == [TWIN_SIDE, TWIN_SIDE]
    changed = registry.segment(
        image, "nuclei", diameter=34, flow_threshold=None, min_size=30, niter=123
    ).effective
    assert (changed["diameter"], changed["rescale"], changed["niter"]) == (
        34.0,
        HALF_RESCALE,
        123,
    )
    assert changed["flow_threshold"] is None
    assert changed["min_size"] == 30  # noqa: PLR2004


def test_a_model_with_no_recorded_diameter_needs_one(
    registry: ModelRegistry, network: bytes
) -> None:
    registry.register(
        _manifest("lab/needs-diameter", diameter=False), {"network": network}
    )
    image, _ = _probe("twin_blobs")
    with pytest.raises(ModelError) as raised:
        registry.segment(image, "lab/needs-diameter")
    assert raised.value.code == "invalid_parameter"
    assert registry.segment(image, "lab/needs-diameter", diameter=17).object_count == 2  # noqa: PLR2004


def test_bad_requests_raise_named_errors_not_empty_results(
    registry: ModelRegistry,
) -> None:
    registry.register_builtin_nuclei()
    plane = np.full((SMALL_IMAGE, SMALL_IMAGE), 0.25, np.float32)
    nan_plane = plane.copy()
    nan_plane[1, 1] = np.nan
    cases = [
        (lambda: registry.segment(plane, "missing/model"), "unknown_model"),
        (
            lambda: registry.segment(plane, "nuclei", target="cells"),
            "unsupported_option",
        ),
        (
            lambda: registry.segment(plane, "nuclei", secondary=plane),
            "invalid_channels",
        ),
        (lambda: registry.segment(plane, "nuclei", diameter=0), "invalid_parameter"),
        (
            lambda: registry.segment(plane, "nuclei", diameter=float("nan")),
            "invalid_parameter",
        ),
        (
            lambda: registry.segment(plane, "nuclei", cellprob_threshold=1e9),
            "invalid_parameter",
        ),
        (
            lambda: registry.segment(plane, "nuclei", flow_threshold=-1.0),
            "invalid_parameter",
        ),
        (lambda: registry.segment(plane, "nuclei", niter=0), "invalid_parameter"),
        (lambda: registry.segment(nan_plane, "nuclei"), "invalid_input"),
        (lambda: registry.segment(plane[0], "nuclei"), "invalid_input"),
        (lambda: registry.segment(np.zeros((0, 4)), "nuclei"), "invalid_input"),
        (lambda: registry.segment(np.array([["a"]]), "nuclei"), "invalid_input"),
        (lambda: registry.segment(np.zeros((2, 3, 3)), "nuclei"), "invalid_input"),
    ]
    for call, code in cases:
        with pytest.raises(ModelError) as raised:
            call()
        assert raised.value.code == code, raised.value
    # A constant image is a valid, empty result.
    empty = registry.segment(plane, "nuclei")
    assert empty.object_count == 0
    assert empty.labels.shape == plane.shape
    assert empty.labels.dtype == np.uint32


def test_a_second_plane_follows_the_manifest(
    registry: ModelRegistry, network: bytes
) -> None:
    for model_id, mode in [("lab/optional", "optional"), ("lab/required", "required")]:
        registry.register(_manifest(model_id, secondary=mode), {"network": network})
    image, _ = _probe("bdbc007_dna")
    anchor = (
        np.roll(image, -SHIFT, axis=1) * 0.5
        + np.linspace(0, 0.1, image.shape[0])[:, None]
    )
    with pytest.raises(ModelError) as needed:
        registry.segment(image, "lab/required")
    assert needed.value.code == "invalid_channels"
    both = registry.segment(image, "lab/optional", secondary=anchor)
    alone = registry.segment(image, "lab/optional")
    assert both.effective["channels"]["secondary"] == "image"
    assert alone.effective["channels"]["secondary"] == "zero_filled"
    assert not np.array_equal(both.labels, alone.labels)
    np.testing.assert_array_equal(
        both.labels, registry.segment(image, "lab/required", secondary=anchor).labels
    )
    with pytest.raises(ModelError) as wrong:
        registry.segment(image, "lab/optional", secondary=anchor[:-1])
    assert wrong.value.code == "invalid_input"


def test_two_models_may_share_a_display_name_and_one_id_may_have_two_networks(
    registry: ModelRegistry, network: bytes
) -> None:
    a = registry.register(
        _manifest("lab-a/ao", display_name="AO model"), {"network": network}
    )
    b = registry.register(
        _manifest("lab-b/ao", display_name="AO model"), {"network": network}
    )
    assert a.display_name == b.display_name
    assert a.identity != b.identity
    with pytest.raises(ModelError) as conflict:
        registry.register(
            _manifest("lab-a/ao", display_name="Renamed"), {"network": network}
        )
    assert conflict.value.code == "conflict"
    with pytest.raises(ModelError) as unknown:
        registry.get("lab-a/ao", "0" * 64)
    assert unknown.value.code == "unknown_model"
    assert registry.get("lab-a/ao", f"sha256:{a.digest}") == a


def test_check_reference_reports_agreement(registry: ModelRegistry) -> None:
    registry.register_builtin_nuclei()
    image, _ = _probe("twin_blobs")
    oracle = np.load(FIXTURES / "probe_twin_blobs_oracle_masks.npy")
    report = registry.check_reference(image, oracle, "nuclei")
    assert report["exact"] is True
    assert report["mismatched_pixels"] == 0
    wrong = oracle.copy()
    wrong[: wrong.shape[0] // 2] = 0
    worse = registry.check_reference(image, wrong, "nuclei")
    assert worse["exact"] is False
    assert worse["foreground_iou"] < 1.0
    with pytest.raises(ModelError) as shape:
        registry.check_reference(image, oracle[:-1], "nuclei")
    assert shape.value.code == "invalid_input"
    with pytest.raises(ModelError) as negative:
        registry.check_reference(image, oracle.astype(np.int64) - 1, "nuclei")
    assert negative.value.code == "invalid_input"


def test_the_module_functions_use_one_default_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models, "_default", None)
    info = cp.models.register_builtin_nuclei()
    assert cp.models.list_models() == [info]
    assert cp.models.get("nuclei") == info
    image, _ = _probe("twin_blobs")
    assert cp.models.segment(image, "nuclei").object_count == 2  # noqa: PLR2004
    assert (
        cp.models.check_reference(image, np.zeros(image.shape, np.uint32), info)[
            "exact"
        ]
        is False
    )
    assert models.default_registry() is models.default_registry()


def test_a_build_without_the_feature_says_how_to_add_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(_native, "ModelRegistry")
    with pytest.raises(RuntimeError, match="cellpose-model"):
        ModelRegistry()


# ---------------------------------------------------- shared and real fixtures

SHARED = json.loads(
    (ROOT / "crates/cp_anywhere/tests/fixtures/models/registry_cases.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize(
    "case", SHARED["register"], ids=[c["name"] for c in SHARED["register"]]
)
def test_the_shared_register_cases_give_the_same_codes_as_rust_and_webassembly(
    registry: ModelRegistry, network: bytes, case: dict
) -> None:
    artifacts: dict[str, bytes] = {
        "good": {"network": network},
        "none": {},
        "extra": {"network": network, "weights": b"x"},
        "changed": {
            "network": network[:1000] + bytes([network[1000] ^ 1]) + network[1001:]
        },
    }[case["artifact"]]
    with pytest.raises(ModelError) as raised:
        registry.register(case["manifest"], artifacts)
    assert raised.value.code == case["code"], raised.value
    assert registry.models() == []


@pytest.mark.parametrize(
    "case", SHARED["segment"], ids=[c["name"] for c in SHARED["segment"]]
)
def test_the_shared_segment_cases_give_the_same_codes_as_rust_and_webassembly(
    registry: ModelRegistry, case: dict
) -> None:
    registry.register_builtin_nuclei()
    image = case["image"]
    if image.get("length_delta"):
        pytest.skip(
            "Python takes the shape from the array, so a wrong length cannot be sent"
        )
    rows, cols = image["rows"], image["cols"]
    values = np.full(
        (rows, cols), np.nan if image.get("fill") == "nan" else 0.25, np.float32
    )
    secondary = (
        np.full((rows, cols), 0.5, np.float32) if image.get("secondary") else None
    )
    with pytest.raises(ValueError, match=r"^\[") as raised:
        registry._core.segment(json.dumps(case["settings"]), values, secondary)
    assert models._raised(raised.value).code == case["code"], raised.value


def test_a_second_plane_matches_real_cellpose_masks(
    registry: ModelRegistry, network: bytes
) -> None:
    directory = FIXTURES / "two_plane"
    details = json.loads((directory / "details.json").read_text(encoding="utf-8"))
    registry.register(
        _manifest("testlab/nuclei-optional", secondary="optional"), {"network": network}
    )
    for name, case in details["cases"].items():
        primary = np.load(directory / f"case_{name}_primary.npy")
        secondary = np.load(directory / f"case_{name}_secondary.npy")
        oracle = np.load(directory / f"case_{name}_oracle_masks.npy").astype(np.uint32)
        result = registry.segment(
            primary,
            "testlab/nuclei-optional",
            secondary=secondary,
            diameter=case["diameter"],
        )
        removed = case["stages"]["preflowqc"] - case["stages"]["postremove"]
        mismatched = int((result.labels != oracle).sum())
        if removed == 0:
            assert mismatched == 0, name
            assert result.object_count == case["oracle_labels"]
        else:  # a borderline flow-check mask may flip with runtime noise
            assert abs(result.object_count - case["oracle_labels"]) <= 1, name
            assert mismatched <= oracle.size // 20, name
        alone = registry.segment(
            primary, "testlab/nuclei-optional", diameter=case["diameter"]
        )
        assert not np.array_equal(alone.labels, result.labels), (
            f"{name}: the second plane must matter"
        )


def test_a_model_the_build_never_saw_reproduces_real_cellpose(
    registry: ModelRegistry,
) -> None:
    """Needs an exported model folder: set ``CELLPOSE_BYOM_DIR`` (see export_model.py).

    The fixtures come from the official ``cyto3`` weights, which are not
    bundled. ``CELLPOSE_REQUIRE_BYOM=1`` turns a missing folder into a failure.
    """
    folder = os.environ.get("CELLPOSE_BYOM_DIR")
    if not folder:
        if os.environ.get("CELLPOSE_REQUIRE_BYOM"):
            pytest.fail("CELLPOSE_REQUIRE_BYOM is set but CELLPOSE_BYOM_DIR is not")
        pytest.skip("set CELLPOSE_BYOM_DIR to an exported model folder")
    directory = FIXTURES / "byom_cyto3"
    details = json.loads((directory / "details.json").read_text(encoding="utf-8"))
    assert registry.models() == []
    info = registry.register(Path(folder) / "model.json")
    assert info.id == details["manifest"]["id"]
    assert info.target == "cells"
    for name, case in details["cases"].items():
        primary = np.load(directory / f"case_{name}_primary.npy")
        secondary = (
            np.load(directory / f"case_{name}_secondary.npy")
            if case["has_secondary"]
            else None
        )
        oracle = np.load(directory / f"case_{name}_oracle_masks.npy").astype(np.uint32)
        result = registry.segment(
            primary, info, secondary=secondary, diameter=case["diameter"]
        )
        np.testing.assert_array_equal(result.labels, oracle, err_msg=name)
        assert result.effective["model_digest"] == info.digest


def test_a_conversion_record_is_checked_against_the_graph(
    registry: ModelRegistry, network: bytes
) -> None:
    opset = registry.register_builtin_nuclei().capability["network"]["opset"]
    good = _manifest("lab/converted")
    good["conversion"] = {
        "tool": "torch.onnx.export",
        "tool_version": "2.8.0",
        "onnx_opset": opset,
        "source_sha256": "a" * 64,
        "environment": {"cellpose": "3.1.1.1"},
    }
    assert registry.register(good, {"network": network}).id == "lab/converted"

    wrong = _manifest("lab/converted-wrong")
    wrong["conversion"] = {"tool": "torch.onnx.export", "onnx_opset": opset + 1}
    with pytest.raises(ModelError, match=r"conversion\.onnx_opset") as raised:
        registry.register(wrong, {"network": network})
    assert raised.value.code == "invalid_manifest"

    bad_hash = _manifest("lab/converted-hash")
    bad_hash["conversion"] = {
        "tool": "x",
        "onnx_opset": opset,
        "source_sha256": "ABC",
    }
    with pytest.raises(ModelError, match="source_sha256"):
        registry.register(bad_hash, {"network": network})
