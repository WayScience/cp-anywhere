# ty: ignore[import-not-found, missing-module-member]
"""Export a trusted Cellpose CPnet checkpoint to ONNX with a model manifest.

This is the maintenance-time step of bring-your-own-model (BYOM): it turns a
Cellpose 2.x or 3.x checkpoint into the two files cp-anywhere registers, with
no training and no PyTorch needed afterwards.

    model.onnx   the network, with dynamic batch/height/width axes
    model.json   the manifest (`cp_anywhere.models.register` reads it)
    export-report.json   versions, hashes and the head parity that was measured

It reuses the pinned `convert.py` export: the same eval-mode fix and the same
style-pooling adjustment. Run it in a disposable Python 3.11 environment; none
of its dependencies are cp-anywhere dependencies:

    uv venv --python 3.11 /tmp/cellpose-ref
    uv pip install --python /tmp/cellpose-ref/bin/python \\
        'torch==2.8.0' 'cellpose==3.1.1.1' 'onnx==1.17.0' onnxruntime numpy
    /tmp/cellpose-ref/bin/python scripts/cellpose/export_model.py \\
        --workdir /tmp/cellpose-work --out-dir /tmp/cyto3-export --official cyto3

An official model is downloaded from cellpose.org and checked against a pinned
SHA-256. Your own checkpoint needs `--checkpoint`, `--id namespace/name`,
`--trained-with` (the Cellpose version that trained it) and `--trusted`:

    ... --checkpoint models/CP_20220729_LC2nuclei --id mylab/ao-nuclei \\
        --trained-with 2.2.3 --target nuclei --source "internal: AO live cells" \\
        --diameter 60 --trusted

Cellpose loads checkpoints with `torch.load(weights_only=True)`, which refuses
arbitrary pickled code, but a checkpoint is still an input you chose to trust;
convert only weights you got from a source you trust. `--trained-with` must be
2.x or 3.x: other versions are refused, not assumed compatible.

The model's `diam_mean` comes from the loaded model (the value Cellpose itself
rescales with), never from this script's guess. When it was stored in the
weights file, that stored value is used. If you know the real training diameter
differs, pass `--diam-mean` and the script records both.

`--fixtures DIR` also writes oracle probes: real Cellpose masks for
two-channel inputs from `fixtures/real`, used by the BYOM tests. The script
never overwrites an existing file.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODEL_BASE_URL = "https://www.cellpose.org/models"
PINNED_CELLPOSE = "3.1.1.1"
SCHEMA_VERSION = 1
ADAPTER = {"name": "cellpose-cpnet", "version": 1}
_ID_PART = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")
_TRAINED_WITH = re.compile(r"^[23]\.\d+(\.\d+)*$")
_MAX_FLOWS_DIFF = 5e-4
_MAX_STYLE_DIFF = 1e-6
_NCHAN = 2
_ID_PARTS = 2

# Official weights this script knows. `sha256` is the downloaded file's hash.
# `diameter` is the model's own default; `secondary` is how the second input
# plane is used (cyto-style models take an optional nuclear anchor).
OFFICIAL: dict[str, dict[str, Any]] = {
    "nuclei": {
        "file": "nucleitorch_0",
        "sha256": "89ca45e4a45048d5010d29621466b1274b91b3dcb9714dce9f9e90a9a8671303",
        "target": "nuclei",
        "secondary": "unused",
    },
    "cyto3": {
        "file": "cyto3",
        "sha256": "2dc3087a8abd7da46d1ab0ddd5824639933cc3ff63b382af3fa1939a392db93c",
        "target": "cells",
        "secondary": "optional",
    },
}

CITATIONS = [
    "Stringer et al. 2021, doi:10.1038/s41592-020-01018-x",
    "Stringer and Pachitariu 2025, doi:10.1038/s41592-025-02595-5",
]


def _convert():
    """Load the pinned converter next to this file, for its export helpers."""
    spec = importlib.util.spec_from_file_location(
        "cellpose_convert", Path(__file__).with_name("convert.py")
    )
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load convert.py next to this script")
    module = importlib.util.module_from_spec(spec)
    sys.modules["cellpose_convert"] = module
    spec.loader.exec_module(module)
    return module


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_weights(args) -> tuple[Path, str, dict[str, Any]]:
    """Return the weights file, where it came from, and the official entry."""
    if args.official:
        entry = OFFICIAL[args.official]
        args.workdir.mkdir(parents=True, exist_ok=True)
        path = args.workdir / entry["file"]
        url = f"{MODEL_BASE_URL}/{entry['file']}"
        if not path.exists():
            print(f"downloading {url} ...")
            with urllib.request.urlopen(url) as response:
                path.write_bytes(response.read())
        actual = sha256_of(path)
        if entry["sha256"].startswith("PIN_"):
            raise SystemExit(
                f"{args.official}: record this SHA-256 in OFFICIAL before exporting: {actual}"
            )
        if actual != entry["sha256"]:
            raise SystemExit(
                f"{args.official}: SHA-256 {actual} does not match the pinned {entry['sha256']}"
            )
        return path, url, entry
    if not args.trusted:
        raise SystemExit(
            "a local checkpoint needs --trusted: only convert weights you trust"
        )
    path = args.checkpoint
    if not path.is_file():
        raise SystemExit(f"{path} is not a file")
    return path, args.source or f"local checkpoint {path.name}", {}


def load_model(weights: Path, official: str | None, diam_mean: float | None):
    import torch  # noqa: F401 (the pinned torch is the one cellpose uses)

    import cellpose
    from cellpose import models

    version = str(getattr(cellpose, "version", ""))
    if version != PINNED_CELLPOSE:
        raise SystemExit(
            f"cellpose {PINNED_CELLPOSE} required to convert, found {version}"
        )
    if official:
        model = models.CellposeModel(
            model_type=official, pretrained_model=str(weights), gpu=False
        )
    else:
        model = models.CellposeModel(
            pretrained_model=str(weights),
            # Cellpose's own default. A custom model's stored value replaces it
            # when the weights load, and the loaded value is what gets used.
            diam_mean=30.0 if diam_mean is None else diam_mean,
            gpu=False,
        )
    net = model.net
    if net.nchan != _NCHAN:
        raise SystemExit(
            f"this network takes {net.nchan} channels; only {_NCHAN}-channel CPnet is supported"
        )
    net.eval()
    return model


def export_onnx(net, out_dir: Path, convert) -> dict[str, Any]:
    """Export `model.onnx` with dynamic axes and measure head parity."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    onnx_path = out_dir / "model.onnx"
    if onnx_path.exists():
        raise SystemExit(f"{onnx_path} exists; this script never overwrites")

    class Head(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.net = inner

        def forward(self, x):
            flows, style, _ = self.net.forward(x)
            return flows, style

    convert.patch_style(net)
    swap = convert.style_swap_parity(net)
    with torch.no_grad():
        torch.onnx.export(
            Head(net),
            (torch.zeros((1, _NCHAN, 224, 224)),),
            str(onnx_path),
            input_names=["image"],
            output_names=["flows", "style"],
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "flows": {0: "batch", 2: "height", 3: "width"},
                "style": {0: "batch"},
            },
            opset_version=convert._OPSET,
            dynamo=False,
            training=torch.onnx.TrainingMode.EVAL,
        )
        net.eval()
    onnx.checker.check_model(onnx.load_model_from_string(onnx_path.read_bytes()))

    session = ort.InferenceSession(
        onnx_path.read_bytes(), providers=["CPUExecutionProvider"]
    )
    generator = torch.Generator().manual_seed(0)
    parity = []
    for height, width in [(224, 224), (256, 176), (80, 96), (64, 64)]:
        probe = torch.randn((1, _NCHAN, height, width), generator=generator)
        with torch.no_grad():
            torch_flows, torch_style, _ = net.forward(probe)
        flows, style = session.run(["flows", "style"], {"image": probe.numpy()})
        flows_diff = float(
            np.abs(
                flows.astype("float64") - torch_flows.numpy().astype("float64")
            ).max()
        )
        style_diff = float(
            np.abs(
                style.astype("float64") - torch_style.numpy().astype("float64")
            ).max()
        )
        if flows_diff > _MAX_FLOWS_DIFF or style_diff > _MAX_STYLE_DIFF:
            raise SystemExit(
                f"head parity beyond limits at {height}x{width}: {flows_diff:.3e} / {style_diff:.3e}"
            )
        parity.append(
            {
                "shape": [1, _NCHAN, height, width],
                "max_abs_flows_diff": flows_diff,
                "max_abs_style_diff": style_diff,
            }
        )
        print(
            f"head parity {height}x{width}: flows={flows_diff:.3e} style={style_diff:.3e}"
        )
    return {
        "path": onnx_path,
        "parity": parity,
        "style_swap": swap,
        "opset": convert._OPSET,
    }


def conversion_record(weights_sha256: str) -> dict[str, Any]:
    """Where the ONNX file came from, in the manifest's `conversion` block."""
    import cellpose
    import onnx
    import torch

    return {
        "tool": "torch.onnx.export",
        "tool_version": str(torch.__version__),
        "onnx_opset": _convert()._OPSET,
        "source_sha256": weights_sha256,
        "environment": {
            "cellpose": str(getattr(cellpose, "version", "")) or PINNED_CELLPOSE,
            "onnx": str(onnx.__version__),
            "torch": str(torch.__version__),
        },
    }


def build_manifest(
    args,
    model,
    onnx_path: Path,
    source: str,
    entry: dict[str, Any],
    *,
    weights_sha256: str,
) -> dict[str, Any]:
    official = args.official
    model_id = args.id or f"local/{official}"
    parts = model_id.split("/")
    if len(parts) != 2 or not all(_ID_PART.match(part) for part in parts):
        raise SystemExit(f"--id must be namespace/name in lowercase, got {model_id!r}")
    diam_mean = float(model.diam_mean)
    if args.diam_mean is not None and abs(args.diam_mean - diam_mean) > 1e-6:
        print(f"note: --diam-mean {args.diam_mean} overrides the model's {diam_mean}")
        diam_mean = args.diam_mean
    diameter = (
        args.diameter
        if args.diameter is not None
        else (diam_mean if official else None)
    )
    trained_with = args.trained_with or PINNED_CELLPOSE
    if not _TRAINED_WITH.match(trained_with):
        raise SystemExit(
            f"--trained-with {trained_with!r} must be a 2.x or 3.x Cellpose version"
        )
    target = args.target or entry.get("target")
    secondary = args.secondary or entry.get("secondary")
    if not target or not secondary:
        raise SystemExit("--target and --secondary are required for a local checkpoint")
    data = onnx_path.read_bytes()
    defaults: dict[str, Any] = {
        "diam_mean": diam_mean,
        "cellprob_threshold": 0.0,
        "flow_threshold": 0.4,
        "min_size": 15,
        "max_size_fraction": 0.4,
        "niter": None,
    }
    if diameter is not None:
        defaults["diameter"] = diameter
    provenance: dict[str, Any] = {
        "origin": "third_party" if official else "user_supplied",
        "source": source,
        "license": "BSD-3-Clause (code); see the training-data caveat"
        if official
        else args.license,
        "citations": CITATIONS if official else [],
        "training_data": (
            "Trained on data some of which is licensed CC-BY-NC; check current upstream guidance."
            if official
            else args.training_data
        ),
    }
    if args.terms:
        provenance["terms"] = args.terms
    provenance = {
        key: value for key, value in provenance.items() if value not in (None, [], "")
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "id": model_id,
        "display_name": args.display_name or f"{official or model_id} (CPnet)",
        "adapter": ADAPTER,
        "upstream": {
            "framework": "cellpose",
            "version": trained_with,
            "checkpoint": entry.get("file") or args.checkpoint.name,
        },
        "provenance": provenance,
        "target": target,
        "channels": {"count": _NCHAN, "secondary": secondary},
        "network": {
            "artifact": "network",
            "input": {"layout": "NCHW", "dtype": "float32", "channels": _NCHAN},
            "outputs": {
                "flows": "flows",
                "style": "style",
                "flow_components": ["flow_y", "flow_x", "cell_probability"],
            },
        },
        "preprocessing": {"normalize": "percentile_1_99"},
        "tile": {"size": 224, "overlap": 0.1},
        "defaults": defaults,
        "conversion": conversion_record(weights_sha256),
        "artifacts": {
            "network": {
                "file": onnx_path.name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        },
        "validation": {
            "notes": [
                "Exported by scripts/cellpose/export_model.py; head parity measured, "
                "segmentation quality not assessed.",
            ],
            "known_deviations": [
                "Style pooling is a global adaptive average pool: the original avg_pool2d "
                "with a dynamic kernel cannot be traced to ONNX.",
            ],
        },
    }


# ------------------------------------------------------------------ oracle


def run_oracle(
    weights: Path, official: str | None, diam_mean, *, image, diameter, channels
):
    """Real Cellpose eval, recording how many masks each decode stage kept."""
    import torch
    from cellpose import dynamics, models, utils

    stage: dict[str, int] = {}
    originals = (
        dynamics.get_masks_torch,
        dynamics.remove_bad_flow_masks,
        utils.fill_holes_and_remove_small_masks,
    )

    def get_spy(pt, inds, shape0, rpad=20, max_size_fraction=0.4, _o=originals[0]):
        mask = _o(pt, inds, shape0, rpad=rpad, max_size_fraction=max_size_fraction)
        stage["preflowqc"] = int(mask.max())
        return mask

    def remove_spy(
        masks, flows, threshold=0.4, device=torch.device("cpu"), _o=originals[1]
    ):
        out = _o(masks, flows, threshold=threshold, device=device)
        stage["postremove"] = int(out.max())
        return out

    def fill_spy(masks, min_size=15, _o=originals[2]):
        stage["prefill"] = int(masks.max())
        return _o(masks, min_size=min_size)

    (
        dynamics.get_masks_torch,
        dynamics.remove_bad_flow_masks,
        utils.fill_holes_and_remove_small_masks,
    ) = (
        get_spy,
        remove_spy,
        fill_spy,
    )
    try:
        if official:
            model = models.CellposeModel(
                model_type=official, pretrained_model=str(weights), gpu=False
            )
        else:
            model = models.CellposeModel(
                pretrained_model=str(weights), diam_mean=diam_mean, gpu=False
            )
        masks, _flows, _styles = model.eval(
            image, diameter=diameter, channels=channels, normalize=True
        )
    finally:
        (
            dynamics.get_masks_torch,
            dynamics.remove_bad_flow_masks,
            utils.fill_holes_and_remove_small_masks,
        ) = originals
    stage["final"] = int(masks.max())
    return masks.astype("uint16"), stage


def write_fixtures(
    args, weights: Path, model, onnx_path: Path | None, manifest: dict[str, Any] | None
) -> None:
    import numpy as np

    out = args.fixtures
    out.mkdir(parents=True, exist_ok=True)
    diam_mean = float(model.diam_mean)
    real = ROOT / "fixtures/real/real_bbbc007"
    actin = np.load(real / "Actin.npy").astype(np.float32)
    dna = np.load(real / "DNA.npy").astype(np.float32)
    default_diameter = args.diameter if args.diameter is not None else diam_mean
    cases: dict[str, dict[str, Any]] = {
        "bbbc007_dna_actin": {
            "doc": "BBBC007: primary Actin (cytoplasm), second plane DNA (nuclear anchor), channels [1, 2]",
            "primary": actin,
            "secondary": dna,
            "diameter": default_diameter,
            "channels": [1, 2],
        },
        "bbbc007_actin_only": {
            "doc": "BBBC007: primary Actin, no second plane (zero-filled), channels [1, 0]",
            "primary": actin,
            "secondary": None,
            "diameter": default_diameter,
            "channels": [1, 0],
        },
    }
    if args.official == "nuclei":
        # nuclei was trained with a zero second plane. A real second plane is
        # outside its training and usually removes the objects (here: one of
        # eight survives), so this case checks the plumbing -- the second plane
        # reaches the network in the order Cellpose feeds it -- not
        # segmentation quality. Quality is checked with a two-channel model.
        cases = {
            "bbbc007_dna_actin_plane": {
                "doc": "BBBC007: primary DNA, second plane Actin, channels [1, 2]; model nuclei",
                "primary": dna,
                "secondary": actin,
                "diameter": default_diameter,
                "channels": [1, 2],
            },
            "bbbc007_actin_dna_plane": {
                "doc": "BBBC007: primary Actin, second plane DNA (the planes swapped), channels [1, 2]; model nuclei",
                "primary": actin,
                "secondary": dna,
                "diameter": default_diameter,
                "channels": [1, 2],
            },
        }

    details: dict[str, Any] = {
        "model": args.official or (manifest or {}).get("id"),
        "weights_sha256": sha256_of(weights),
        "cellpose_version": PINNED_CELLPOSE,
        "diam_mean": diam_mean,
        "onnx_sha256": sha256_of(onnx_path) if onnx_path else None,
        "manifest": manifest,
        "cases": {},
    }
    for name, case in cases.items():
        image = (
            case["primary"]
            if case["secondary"] is None
            else np.stack([case["primary"], case["secondary"]], axis=-1)
        )
        masks, stages = run_oracle(
            weights,
            args.official,
            None if args.official else diam_mean,
            image=image,
            diameter=case["diameter"],
            channels=case["channels"],
        )
        for suffix, array in (
            ("primary", case["primary"]),
            ("secondary", case["secondary"]),
            ("oracle_masks", masks),
        ):
            if array is not None:
                target = out / f"case_{name}_{suffix}.npy"
                if target.exists():
                    raise SystemExit(f"{target} exists; this script never overwrites")
                np.save(target, array)
        details["cases"][name] = {
            "doc": case["doc"],
            "channels": case["channels"],
            "diameter": case["diameter"],
            "has_secondary": case["secondary"] is not None,
            "shape": list(case["primary"].shape),
            "oracle_labels": int(masks.max()),
            "stages": stages,
        }
        print(f"case {name}: {int(masks.max())} oracle labels, stages {stages}")
    target = out / "details.json"
    if target.exists():
        raise SystemExit(f"{target} exists; this script never overwrites")
    target.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


def check_arguments(args) -> None:
    """Refuse bad ids and versions now, not after a slow export."""
    if args.checkpoint:
        model_id = args.id
        parts = model_id.split("/")
        if len(parts) != _ID_PARTS or not all(_ID_PART.match(p) for p in parts):
            raise SystemExit(
                f"--id must be namespace/name in lowercase, got {model_id!r}"
            )
        if not _TRAINED_WITH.match(args.trained_with):
            raise SystemExit(
                f"--trained-with {args.trained_with!r} must be a 2.x or 3.x Cellpose version"
            )
        if not args.target or not args.secondary:
            raise SystemExit(
                "--target and --secondary are required for a local checkpoint"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a Cellpose CPnet checkpoint to ONNX with a manifest"
    )
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--fixtures", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--official", choices=sorted(OFFICIAL))
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--trusted", action="store_true", help="confirm you trust a local checkpoint"
    )
    parser.add_argument(
        "--id", help="model id, namespace/name (required for a local checkpoint)"
    )
    parser.add_argument("--display-name")
    parser.add_argument(
        "--trained-with",
        help="Cellpose version that trained a local checkpoint (2.x or 3.x)",
    )
    parser.add_argument(
        "--target", help="what the model segments, such as nuclei or cells"
    )
    parser.add_argument("--secondary", choices=["unused", "optional", "required"])
    parser.add_argument(
        "--source", help="where the weights came from (URL or internal identifier)"
    )
    parser.add_argument("--license")
    parser.add_argument("--terms")
    parser.add_argument("--training-data")
    parser.add_argument(
        "--diameter", type=float, help="the model's default object diameter, in pixels"
    )
    parser.add_argument(
        "--diam-mean", type=float, help="override the diam_mean the model reports"
    )
    args = parser.parse_args()
    if not args.out_dir and not args.fixtures:
        raise SystemExit(
            "pass --out-dir to export and/or --fixtures to write oracle probes"
        )
    if args.checkpoint and (not args.id or not args.trained_with):
        raise SystemExit("a local checkpoint needs --id and --trained-with")

    check_arguments(args)
    weights, origin, entry = resolve_weights(args)
    model = load_model(weights, args.official, args.diam_mean)
    print(
        f"weights {weights.name} sha256 {sha256_of(weights)}; model diam_mean {float(model.diam_mean)}"
    )
    manifest = None
    onnx_path = None
    if args.out_dir:
        convert = _convert()
        args.out_dir.mkdir(parents=True, exist_ok=True)
        export = export_onnx(model.net, args.out_dir, convert)
        onnx_path = export["path"]
        manifest = build_manifest(
            args,
            model,
            onnx_path,
            origin,
            entry,
            weights_sha256=sha256_of(weights),
        )
        manifest_path = args.out_dir / "model.json"
        if manifest_path.exists():
            raise SystemExit(f"{manifest_path} exists; this script never overwrites")
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        import cellpose
        import onnx
        import onnxruntime
        import torch

        report = {
            "weights_sha256": sha256_of(weights),
            "onnx_sha256": sha256_of(onnx_path),
            "cellpose": str(getattr(cellpose, "version", "")),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
            "opset": export["opset"],
            "model_diam_mean": float(model.diam_mean),
            "head_parity": export["parity"],
            "style_swap": export["style_swap"],
        }
        (args.out_dir / "export-report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {onnx_path}, model.json and export-report.json in {args.out_dir}")
    if args.fixtures:
        # The head has been patched by the export; reload an unmodified model for the oracle.
        write_fixtures(
            args,
            weights,
            load_model(weights, args.official, args.diam_mean),
            onnx_path,
            manifest,
        )
    print("done")


if __name__ == "__main__":
    main()
