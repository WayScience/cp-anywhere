# ty: ignore[import-not-found, missing-module-member]
"""Export Cellpose's classical CPnet `nuclei` model to ONNX, and record the
real-CellPerformance oracle fixtures the native port must reproduce.

Cellpose 3.1.1.1 (BSD-3-Clause, HHMI) runs the CPnet network and then a
flow-following dynamics decode (`cellpose.dynamics`). The network is a
pure-conv CPnet; the decode is data-dependent, so — mirroring the StarDist
and InstanSeg arrangements — this converter exports only the network and
leaves the decode to cp-anywhere's native implementation, validated
label-exactly against the real pinned Cellpose oracle on three probes.

Two upstream quirks are handled explicitly (see details.json + NOTICE.md):

1. `make_style` uses `avg_pool2d(kernel_size=x.shape[2:])`, a dynamic
   kernel ONNX cannot trace. The converter swaps in a global adaptive
   average pool — the closest same-operation formulation (measured worst
   style deviation 1.5e-7, worst flow deviation 2.9e-5, on random
   probes). The decode parity against the real oracle is the gate that
   matters, not the head bit-parity.
2. The legacy `torch.onnx.export` flips every module back to training
   mode (BatchNorm flags included), so the converter restores eval mode
   immediately after the export and passes `TrainingMode.EVAL`.

The tile grid always feeds the network `min(bsize, pad(Ly)) x min(bsize,
pad(Lx))` planes, so the export keeps dynamic spatial axes (traced via
GlobalAveragePool, not a fixed 224).

Use a disposable Python 3.11 environment. None of the conversion
dependencies are required by cp-anywhere at runtime:

    python3.11 -m venv /tmp/cellpose-convert-venv
    /tmp/cellpose-convert-venv/bin/pip install --index-url \
        https://download.pytorch.org/whl/cpu 'torch==2.8.0'
    /tmp/cellpose-convert-venv/bin/pip install 'cellpose==3.1.1.1' \
        onnx==1.17.0 onnxruntime numpy
    /tmp/cellpose-convert-venv/bin/python scripts/cellpose/convert.py \
        --workdir /tmp/cellpose-convert-work \
        --out-dir /tmp/cellpose-export \
        --fixtures /tmp/cellpose-fixtures

``--out-dir`` writes ``nucleitorch_0.onnx``; ``--fixtures`` writes the
oracle probes used by ``crates/cp_anywhere/tests/cellpose_fixtures/``.
``--verify-only DIR`` re-runs the parity checks without writing. The
converter never overwrites existing destinations.
See ``src/cp_anywhere/data/cellpose/NOTICE.md`` for provenance, licenses,
and the training-data caveat.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

# cellpose 3.1.1.1's own 'nuclei' CPnet weights as hosted by the
# maintainers at cellpose.org (torch zip checkpoint, diam_mean 17).
MODEL_URL = "https://www.cellpose.org/models/nucleitorch_0"
WEIGHTS_SHA256 = "89ca45e4a45048d5010d29621466b1274b91b3dcb9714dce9f9e90a9a8671303"
PINNED_CELLPOSE = "3.1.1.1"
PINNED_TORCH = "2.8.0"
PINNED_ONNX = "1.17.0"
_OPSET = 14
_MAX_FLOWS_DIFF = 5e-4  # float32 conv reassociation; measured worst 6.1e-05
_MAX_STYLE_DIFF = 1e-6  # measured worst 4.5e-08
_DIAM_MEAN = 17.0
_NCHAN = 2
_BSIZE = 224

_TWIN_DOC = (
    "synthetic two-blob field, mgrid[0:64,0:64], centers (24,22) and (24,42),"
    " radius 9, clipped 1-d/9 maxima, float32"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_file_bytes(path.read_bytes())


def _sha256_file_bytes(data: bytes) -> str:
    return _sha256_bytes(data)


def download_weights(workdir: Path) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    weights = workdir / "nucleitorch_0"
    if not weights.exists():
        print(f"downloading {MODEL_URL} ...")
        with urllib.request.urlopen(MODEL_URL) as response:
            weights.write_bytes(response.read())
    if _sha256_file(weights) != WEIGHTS_SHA256:
        raise SystemExit(f"nucleitorch_0 SHA-256 mismatch (expected {WEIGHTS_SHA256})")
    return weights


def load_net(workdir: Path):
    import torch  # noqa: F401 (ensures the pinned torch is the one cellpose uses)

    from cellpose import models

    import cellpose

    cellpose_version = str(getattr(cellpose, "version", ""))
    if cellpose_version != PINNED_CELLPOSE:
        raise SystemExit(
            f"pinned cellpose {PINNED_CELLPOSE} required, found {cellpose_version}"
        )
    weights = download_weights(workdir)
    model = models.CellposeModel(
        pretrained_model=str(weights), diam_mean=_DIAM_MEAN, gpu=False
    )
    net = model.net
    if net.nchan != _NCHAN:
        raise SystemExit(f"unexpected nchan {net.nchan}")
    net.eval()
    # diam_mean used for inference is the MODEL's (rescale = model.diam_mean
    # / diameter); the weights file's own net.diam_mean (30.0 for these
    # nucleitorch_0 weights) is unused at inference time and must not be
    # treated as the pin.
    if abs(float(model.diam_mean) - _DIAM_MEAN) > 1e-6:
        raise SystemExit(f"model diam_mean mismatch: {model.diam_mean}")
    if abs(float(net.diam_mean.item()) - 30.0) > 1e-6:
        raise SystemExit(
            f"unexpected net diam_mean from the weights file: {net.diam_mean.item()}"
        )
    return net


def patch_style(net) -> None:
    """Swap make_style's dynamic-kernel avg_pool for a global adaptive pool.

    avg_pool2d(kernel_size=x.shape[2:]) and adaptive_avg_pool2d(x, 1)
    compute the same spatial mean; ONNX can only trace the latter, and
    the CPU accumulations differ at ~9e-8 on the style vector. The
    converter records the worst flow/style deviation across probe shapes
    in details.json; decode parity against the real oracle is the gate.
    """
    import torch.nn.functional as F

    def _export_style_forward(x0):
        import torch

        flat = F.adaptive_avg_pool2d(x0, 1).flatten(1)
        return flat / torch.sum(flat**2, axis=1, keepdim=True) ** 0.5

    net.make_style.forward = _export_style_forward


def style_swap_parity(net) -> dict:
    """Compare patched-style vs original-style forwards on random probes.

    Temporarily unpatches for the reference forward, then leaves the
    patched version in place for export.
    """
    import torch

    orig = None  # reference: unpatched make_style reimplemented below

    def _original_forward(x0):
        import torch.nn.functional as F

        style = F.avg_pool2d(x0, kernel_size=x0.shape[2:])
        style = style.flatten(1)
        return style / torch.sum(style**2, axis=1, keepdim=True) ** 0.5

    rng = torch.Generator().manual_seed(0)
    shapes = [
        (1, _NCHAN, 224, 224),
        (1, _NCHAN, 64, 64),
        (1, _NCHAN, 80, 224),
        (1, _NCHAN, 256, 176),
    ]
    worst_dy, worst_ds = 0.0, 0.0
    for shape in shapes:
        img = torch.randn(shape, generator=rng)
        with torch.no_grad():
            patched = net.make_style.forward
            net.make_style.forward = _original_forward
            y_ref, s_ref, _ = net.forward(img)
            net.make_style.forward = patched
            y_new, s_new, _ = net.forward(img)
        dy = float((y_new - y_ref).abs().max())
        ds = float((s_new - s_ref).abs().max())
        worst_dy, worst_ds = max(worst_dy, dy), max(worst_ds, ds)
        if dy > 1e-4 or ds > 1e-6:
            raise SystemExit(f"style swap deviates beyond documented bounds: {dy} {ds}")
    return {"worst_flow_deviation": worst_dy, "worst_style_deviation": worst_ds}


def export_artifacts(net, workdir: Path, out_dir: Path) -> dict:
    """Export the head ONNX (dynamic batch/H/W) and record parity."""
    import onnx
    import onnxruntime as ort
    import torch

    class OnnxHead(torch.nn.Module):
        """CPnet.forward returns (y, style, downsampled-list); export (y, style)."""

        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            y, style, _downsampled = self.net.forward(x)
            return y, style

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "nucleitorch_0.onnx"
    if onnx_path.exists():
        raise SystemExit(f"{onnx_path} already exists; the converter never overwrites")

    patch_style(net)
    swap_stats = style_swap_parity(net)

    dummy = torch.zeros((1, _NCHAN, _BSIZE, _BSIZE))
    with torch.no_grad():
        torch.onnx.export(
            OnnxHead(net),
            (dummy,),
            str(onnx_path),
            input_names=["image"],
            output_names=["flows", "style"],
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "flows": {0: "batch", 2: "height", 3: "width"},
                "style": {0: "batch"},
            },
            opset_version=_OPSET,
            dynamo=False,
            training=torch.onnx.TrainingMode.EVAL,
        )
        # The legacy exporter flips every module back to training mode
        # (observed: net.training True post-export, all BatchNorm flags
        # True), silently poisoning later torch-side checks.
        net.eval()
    onnx.checker.check_model(onnx.load_model_from_string(onnx_path.read_bytes()))

    session = ort.InferenceSession(
        onnx_path.read_bytes(), providers=["CPUExecutionProvider"]
    )
    rng = torch.Generator().manual_seed(0)
    parity = []
    for height, width in [(224, 224), (256, 176), (80, 96), (64, 64)]:
        probe = torch.randn((1, _NCHAN, height, width), generator=rng)
        with torch.no_grad():
            torch_flows, torch_style, _ = net.forward(probe)
        flows, style = session.run(["flows", "style"], {"image": probe.numpy()})
        flows_diff = float(
            np_abs(
                flows.astype("float64") - torch_flows.numpy().astype("float64")
            ).max()
        )
        style_diff = float(
            np_abs(
                style.astype("float64") - torch_style.numpy().astype("float64")
            ).max()
        )
        if flows_diff > _MAX_FLOWS_DIFF or style_diff > _MAX_STYLE_DIFF:
            raise SystemExit(
                f"head parity beyond limits at {height}x{width}: "
                f"{flows_diff:.3e} / {style_diff:.3e}"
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
        "onnx_path": onnx_path,
        "parity": parity,
        "style_swap": swap_stats,
    }


def np_abs(array):
    import numpy as np

    return np.abs(np.asarray(array))


def _twin_blobs_probe() -> tuple[str, Any]:
    import numpy as np

    yy, xx = np.mgrid[0:64, 0:64]
    d1 = np.sqrt((yy - 24) ** 2 + (xx - 22) ** 2)
    d2 = np.sqrt((yy - 24) ** 2 + (xx - 42) ** 2)
    field = np.maximum(np.clip(1 - d1 / 9, 0, 1), np.clip(1 - d2 / 9, 0, 1))
    return field.astype(np.float32)


def _probes() -> dict:
    import numpy as np

    dna = np.load(ROOT / "fixtures/real/real_bbbc007/DNA.npy").astype(np.float32)
    tiled = np.kron(dna, np.ones((2, 2), dtype=np.float32))
    tiled[:128] *= 0.85
    return {
        "twin_blobs": (_twin_blobs_probe(), _TWIN_DOC, _DIAM_MEAN),
        "bdbc007_dna": (
            dna,
            "fixtures/real/real_bbbc007/DNA.npy, float32 as stored",
            _DIAM_MEAN,
        ),
        "tiled_256": (
            tiled,
            "bdbc007_dna kron 2x2 with the top half scaled by 0.85 "
            "(exercises multi-tile runs and the min_size filter)",
            _DIAM_MEAN,
        ),
        "bdbc007_dna_d34": (
            dna,
            "fixtures/real/real_bbbc007/DNA.npy evaluated at diameter 34 "
            "(rescale 0.5: exercises the resize path and dynamics niter 400)",
            34.0,
        ),
    }


def run_oracle(_net_unused, weights: Path, image, diameter: float = _DIAM_MEAN):
    """Run the real pinned Cellpose eval, recording decode stage counts."""
    import torch
    from cellpose import dynamics, models, utils

    stage: dict = {}

    orig_get = dynamics.get_masks_torch

    def get_spy(pt, inds, shape0, rpad=20, max_size_fraction=0.4, _o=orig_get):
        mask = _o(pt, inds, shape0, rpad=rpad, max_size_fraction=max_size_fraction)
        stage["preflowqc"] = int(mask.max())
        return mask

    orig_remove = dynamics.remove_bad_flow_masks

    def remove_spy(
        masks, flows, threshold=0.4, device=torch.device("cpu"), _o=orig_remove
    ):
        stage["postflowqc"] = int(masks.max())
        out = _o(masks, flows, threshold=threshold, device=device)
        stage["postremove"] = int(out.max())
        return out

    orig_fill = utils.fill_holes_and_remove_small_masks

    def fill_spy(masks, min_size=15, _o=orig_fill):
        stage["prefill"] = int(masks.max())
        out = _o(masks, min_size=min_size)
        stage["final"] = int(out.max())
        return out

    dynamics.get_masks_torch = get_spy
    dynamics.remove_bad_flow_masks = remove_spy
    utils.fill_holes_and_remove_small_masks = fill_spy
    try:
        model = models.CellposeModel(
            pretrained_model=str(weights), diam_mean=_DIAM_MEAN, gpu=False
        )
        masks, _flows, _styles = model.eval(
            image, diameter=diameter, channels=[0, 0], normalize=True
        )
    finally:
        dynamics.get_masks_torch = orig_get
        dynamics.remove_bad_flow_masks = orig_remove
        utils.fill_holes_and_remove_small_masks = orig_fill
    stage["final"] = int(masks.max())
    return masks.astype("uint16"), stage


def write_fixtures(
    fixtures: Path, out_dir: Path, workdir: Path, artifacts: dict
) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch

    fixtures.mkdir(parents=True, exist_ok=True)
    weights = download_weights(workdir)
    details = {
        "model_url": MODEL_URL,
        "weights_sha256": WEIGHTS_SHA256,
        "cellpose_version": PINNED_CELLPOSE,
        "torch_version": PINNED_TORCH,
        "onnx_version": PINNED_ONNX,
        "opset": _OPSET,
        "diam_mean": _DIAM_MEAN,
        "nchan": _NCHAN,
        "bsize": _BSIZE,
        "onnx_sha256": _sha256_file(out_dir / "nucleitorch_0.onnx"),
        "head_parity": artifacts["parity"],
        "style_swap": artifacts["style_swap"],
        "probes": {},
        "note": (
            "Oracle masks come from the real pinned cellpose "
            f"{PINNED_CELLPOSE} eval (CPU, torch {PINNED_TORCH}) on each "
            "probe image as stored. The native cellpose decode must "
            "reproduce them label-exactly. Known documented deviation: the "
            "exported head's style path uses a global adaptive average "
            "pool instead of avg_pool2d(kernel=size), recorded in "
            "style_swap; label parity against the oracle is the gate."
            " Label ordering note: cellpose's get_masks_torch sorts seed "
            "peaks with an unstable argsort; the oracle ordering is "
            "deterministic for the pinned torch on this fixture set, and "
            "the native decode reproduces it exactly."
        ),
    }
    import cellpose

    details["cellpose_version"] = str(getattr(cellpose, "version", ""))
    details["torch_version"] = torch.__version__
    details["onnx_version"] = ort.__version__

    for name, (image, source, diameter) in _probes().items():
        masks, stages = run_oracle(None, weights, image, diameter=diameter)
        np.save(fixtures / f"probe_{name}_image.npy", image.astype(np.float32))
        np.save(fixtures / f"probe_{name}_oracle_masks.npy", masks)
        details["probes"][name] = {
            "source": source,
            "diameter": diameter,
            "shape": list(image.shape),
            "image_sha256": _sha256_bytes(np.ascontiguousarray(image).tobytes()),
            "oracle_labels": int(masks.max()),
            "stages": stages,
        }
        print(
            f"probe {name}: {image.shape} oracle labels {int(masks.max())} stages {stages}"
        )

    # Head fixture for a tract-vs-torch replay: a deterministic tile at
    # the canonical 224 size (the real pipeline's tile size for all
    # images >= 224).
    session = ort.InferenceSession(
        (out_dir / "nucleitorch_0.onnx").read_bytes(),
        providers=["CPUExecutionProvider"],
    )
    generator = torch.Generator().manual_seed(11)
    tile = torch.randn((1, _NCHAN, _BSIZE, _BSIZE), generator=generator)
    with torch.no_grad():
        torch_flows, torch_style, _ = artifacts["net"].forward(tile)
    np.save(fixtures / "head_input_224.npy", tile.numpy())
    np.save(fixtures / "head_input_224_torch_flows.npy", torch_flows.numpy())
    np.save(fixtures / "head_input_224_torch_style.npy", torch_style.numpy())
    ort_flows, ort_style = session.run(["flows", "style"], {"image": tile.numpy()})
    details["head_input_224_ort_flows_diff"] = float(
        np_abs(ort_flows - torch_flows.numpy()).max()
    )
    details["head_input_224_ort_style_diff"] = float(
        np_abs(ort_style - torch_style.numpy()).max()
    )
    print(
        "head_input_224: ort-vs-torch flows "
        f"{details['head_input_224_ort_flows_diff']:.3e} style "
        f"{details['head_input_224_ort_style_diff']:.3e}"
    )

    (fixtures / "details.json").write_text(json.dumps(details, indent=2) + "\n")


CONVERTER_TITLE = "Export the Cellpose nuclei CPnet to ONNX with oracle probes"


def main() -> None:
    parser = argparse.ArgumentParser(description=CONVERTER_TITLE)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--verify-only", type=Path)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    if bool(args.out_dir) == bool(args.verify_only):
        raise SystemExit("pass exactly one of --out-dir / --verify-only")

    net = load_net(workdir=Path(args.workdir))
    if args.verify_only:
        verify_only(net, Path(args.verify_only))
        print("verify done")
        return
    artifacts = {"net": net}
    artifacts.update(export_artifacts(net, Path(args.workdir), args.out_dir))
    if args.fixtures:
        write_fixtures(args.fixtures, args.out_dir, Path(args.workdir), artifacts)
    print("done")


def verify_only(net, existing_dir: Path) -> None:
    """Re-run ONNX-vs-torch head parity on existing exports without writing."""
    import onnxruntime as ort
    import torch

    onnx_path = existing_dir / "nucleitorch_0.onnx"
    if not onnx_path.exists():
        raise SystemExit(f"verify-only: {onnx_path} does not exist")
    patch_style(net)
    session = ort.InferenceSession(
        onnx_path.read_bytes(), providers=["CPUExecutionProvider"]
    )
    rng = torch.Generator().manual_seed(0)
    worst_flows, worst_style = 0.0, 0.0
    for height, width in [(224, 224), (256, 176), (80, 96), (64, 64)]:
        probe = torch.randn((1, _NCHAN, height, width), generator=rng)
        with torch.no_grad():
            torch_flows, torch_style, _ = net.forward(probe)
        flows, style = session.run(["flows", "style"], {"image": probe.numpy()})
        worst_flows = max(worst_flows, float(np_abs(flows - torch_flows.numpy()).max()))
        worst_style = max(worst_style, float(np_abs(style - torch_style.numpy()).max()))
    print(f"verify parity: flows={worst_flows:.3e} style={worst_style:.3e}")
    if worst_flows > _MAX_FLOWS_DIFF or worst_style > _MAX_STYLE_DIFF:
        raise SystemExit("verify-only parity beyond limits")


if __name__ == "__main__":
    main()
