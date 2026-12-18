"""Write the cross-runtime registry fixture: manifests and requests that must
be refused, with the error code each must give.

    python crates/cp_anywhere/tests/fixtures/models/generate_cases.py

The codes below are written by hand: they are the intended behavior, not
output captured from any runtime. Rust (`tests/model_registry.rs`), Python
(`tests/test_models.py`) and WebAssembly (`scripts/wasm/check_models.mjs`)
each replay the file and must give the same code for every case.
"""

import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


class _Delete:
    pass


DELETE = _Delete()
ONNX = HERE.parents[4] / "src/cp_anywhere/data/cellpose/nucleitorch_0.onnx"


def base_manifest() -> dict:
    data = ONNX.read_bytes()
    return {
        "schema_version": 1,
        "id": "testlab/nuclei-copy",
        "display_name": "Copy of nuclei",
        "adapter": {"name": "cellpose-cpnet", "version": 1},
        "upstream": {
            "framework": "cellpose",
            "version": "3.1.1.1",
            "checkpoint": "test",
        },
        "provenance": {"origin": "user_supplied", "source": "internal test model"},
        "target": "nuclei",
        "channels": {"count": 2, "secondary": "unused"},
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
        "defaults": {
            "diam_mean": 17.0,
            "diameter": 17.0,
            "cellprob_threshold": 0.0,
            "flow_threshold": 0.4,
            "min_size": 15,
            "max_size_fraction": 0.4,
        },
        "artifacts": {
            "network": {
                "file": "model.onnx",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        },
    }


def register_cases() -> list[dict]:
    cases = []

    def add(name: str, code: str, artifact: str = "good", **edits: object) -> None:
        manifest = copy.deepcopy(base_manifest())
        for path, value in edits.items():
            node = manifest
            *parents, leaf = path.split("__")
            for part in parents:
                node = node[part]
            if value is DELETE:
                del node[leaf]
            else:
                node[leaf] = value
        cases.append(
            {
                "name": name,
                "manifest": json.dumps(manifest),
                "artifact": artifact,
                "code": code,
            }
        )

    add("reserved built-in id", "reserved_id", id="nuclei")
    add("reserved built-in id, other case", "reserved_id", id="CYTO3")
    add("reserved namespace", "reserved_id", id="cellpose/mine")
    add("no namespace", "invalid_manifest", id="plain")
    add("path in id", "invalid_manifest", id="../up/id")
    add(
        "official origin is not for custom models",
        "invalid_manifest",
        provenance__origin="official",
    )
    add("another adapter", "unsupported_architecture", adapter__name="stardist")
    add("adapter version from the future", "unsupported_option", adapter__version=2)
    add("Cellpose 4", "unsupported_architecture", upstream__version="4.2.0")
    add("three channels", "unsupported_architecture", channels__count=3)
    add("NHWC input", "unsupported_architecture", network__input__layout="NHWC")
    add("other normalization", "unsupported_option", preprocessing__normalize="none")
    add("other tile size", "unsupported_option", tile__size=256)
    add("unknown field", "invalid_manifest", hook="run.py")
    add(
        "conversion opset does not match the graph",
        "invalid_manifest",
        conversion={"tool": "torch.onnx.export", "onnx_opset": 1},
    )
    add(
        "conversion source hash is not hex",
        "invalid_manifest",
        conversion={"tool": "x", "onnx_opset": 17, "source_sha256": "ABC"},
    )
    add(
        "conversion opset out of range",
        "invalid_manifest",
        conversion={"tool": "x", "onnx_opset": 0},
    )
    add(
        "conversion with an unknown field",
        "invalid_manifest",
        conversion={"tool": "x", "onnx_opset": 17, "script": "run.py"},
    )
    add("missing diam_mean", "invalid_manifest", defaults__diam_mean=DELETE)
    add("missing flow_threshold", "invalid_manifest", defaults__flow_threshold=DELETE)
    add("negative min_size", "invalid_manifest", defaults__min_size=-1)
    add(
        "artifact in a folder",
        "invalid_manifest",
        artifacts__network__file="sub/model.onnx",
    )
    add(
        "artifact is a URL",
        "invalid_manifest",
        artifacts__network__file="https://example.org/m.onnx",
    )
    add("digest is not hex", "invalid_manifest", artifacts__network__sha256="XYZ")
    add("wrong digest", "digest_mismatch", artifacts__network__sha256="0" * 64)
    add("wrong size", "digest_mismatch", artifacts__network__size=5)
    add("no artifact supplied", "missing_artifact", artifact="none")
    add("undeclared artifact", "invalid_manifest", artifact="extra")
    add("changed bytes", "digest_mismatch", artifact="changed")
    add(
        "flows output not in the graph",
        "unsupported_architecture",
        network__outputs__flows="probabilities",
    )
    add(
        "input channels disagree with the graph",
        "invalid_manifest",
        network__input__channels=1,
    )
    cases.append(
        {
            "name": "not JSON",
            "manifest": "this is not json",
            "artifact": "good",
            "code": "invalid_manifest",
        }
    )
    cases.append(
        {
            "name": "not an object",
            "manifest": "[]",
            "artifact": "good",
            "code": "invalid_manifest",
        }
    )
    return cases


def segment_cases() -> list[dict]:
    """Requests against the bundled `nuclei` model. `fill` makes the image."""

    def case(name: str, code: str, settings: dict, **image: object) -> dict:
        return {
            "name": name,
            "code": code,
            "settings": settings,
            "image": {"rows": 32, "cols": 32, **image},
        }

    nuclei = {"model": "nuclei"}
    return [
        case("unknown model", "unknown_model", {"model": "lab/none"}),
        case(
            "unknown digest", "unknown_model", {"model": "nuclei", "digest": "0" * 64}
        ),
        case("wrong target", "unsupported_option", {**nuclei, "target": "cells"}),
        case(
            "second plane for a one-channel model",
            "invalid_channels",
            nuclei,
            secondary=True,
        ),
        case("zero diameter", "invalid_parameter", {**nuclei, "diameter": 0}),
        case("negative diameter", "invalid_parameter", {**nuclei, "diameter": -3}),
        case(
            "absurd cellprob",
            "invalid_parameter",
            {**nuclei, "cellprob_threshold": 1e9},
        ),
        case(
            "negative flow threshold",
            "invalid_parameter",
            {**nuclei, "flow_threshold": -1},
        ),
        case("zero fraction", "invalid_parameter", {**nuclei, "max_size_fraction": 0}),
        case("zero iterations", "invalid_parameter", {**nuclei, "niter": 0}),
        case(
            "min_size above the image",
            "invalid_parameter",
            {**nuclei, "min_size": 5000},
        ),
        case("unknown setting", "invalid_parameter", {**nuclei, "channels": [1, 2]}),
        case("not finite", "invalid_input", nuclei, fill="nan"),
        case("wrong length", "invalid_input", nuclei, length_delta=-1),
        case("empty", "invalid_input", nuclei, rows=0),
    ]


def main() -> None:
    document = {"register": register_cases(), "segment": segment_cases()}
    path = HERE / "registry_cases.json"
    path.write_text(
        json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {path} ({path.stat().st_size} bytes, {len(document['register'])} register cases, {len(document['segment'])} segment cases)"
    )


if __name__ == "__main__":
    main()
