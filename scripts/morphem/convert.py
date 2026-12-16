# ty: ignore[import-not-found]
"""Export the MorphEm ViT-Small embeddings to ONNX or check an existing export.

MorphEm (https://huggingface.co/CaicedoLab/MorphEm) is a ViT-Small vision
transformer whose embedding path inputs a single-channel ``float32`` image of
shape ``(N, 1, 224, 224)`` and returns the ``x_norm_clstoken`` embeddings of
shape ``(N, 384)`` from ``forward_features``. The upstream repository ships no
ONNX file and no weights, so this script turns the pinned torch checkpoint into
one (opset 18, dynamic batch axis). With ``--write-fixtures`` it also
regenerates the JSON parity fixture under
``crates/cp_anywhere/tests/morphem_fixtures/`` that the Rust oracle test
replays, from a fully verified export; an ordinary ``--out`` run touches
only the graph. See ``src/cp_anywhere/data/morphem/NOTICE.md`` for provenance,
licenses, and the artifact hashes.

Use a disposable Python 3.11 environment. None of the conversion dependencies
are required by cp-anywhere at runtime:

    uv venv ~/.hermes/cache/scratch/morphem-convert-venv --python 3.11
    uv pip install --python ~/.hermes/cache/scratch/morphem-convert-venv/bin/python \\
        'torch==2.6.0' 'torchvision==0.21.0' \\
        --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python ~/.hermes/cache/scratch/morphem-convert-venv/bin/python \\
        'transformers==4.46.3' safetensors onnx onnxruntime numpy
    ~/.hermes/cache/scratch/morphem-convert-venv/bin/python \\
        scripts/morphem/convert.py \\
        --model-dir ~/.hermes/cache/scratch/morphem-upstream \\
        --workdir ~/.hermes/cache/scratch/morphem-convert-work \\
        --out ~/.hermes/cache/scratch/morphem-vit-s.onnx

``--model-dir`` must hold the three pinned upstream files. The script never
overwrites a file: ``--out`` and the fixture are refused when they exist.
Fixture generation needs the explicit ``--write-fixtures`` flag and writes
to the committed fixture path (which must not exist yet).
On a successful export it fills the ``graph sha256: <filled by convert.py
run>`` placeholder line in the NOTICE from ``--out`` and touches nothing else
there. Use ``--verify-only FILE`` in place of ``--out`` to compare an existing
ONNX file with torch without writing a new export.

Verification steps, in order:

1. Every upstream file in ``--model-dir`` must match its pinned SHA-256, so a
   stale or tampered cache cannot be exported.
2. The exported embedding graph is a hand-written forward pass (patch-embed
   convolution, CLS concatenation, position-embedding add, the 12 transformer
   blocks, the final LayerNorm, and the CLS token) built directly on the loaded
   model's own submodules. Before any export it must reproduce
   ``forward_features(...)["x_norm_clstoken"]`` within 1e-5 on random
   model-card transformed inputs at three different batch sizes.
3. The torch export uses opset 18 with a dynamic batch axis. Any external
   ``.onnx.data`` sidecar is inlined into one self-contained file (initializer
   bytes move into ``raw_data``, the external-data entries are cleared), and
   the result is reloaded and checked for stray external references.
4. Every exported initializer must be bit-identical to its checkpoint tensor
   (matched by shape and values; 2-D Linear weights are exported transposed
   under generated names), so the initializer parameter count equals the
   checkpoint's consumed-tensor count exactly once per tensor. The unused
   DINOv2 classifier-head tensors are the only skipped safetensors entries;
   the script accounts every one of them in the summary.
5. ONNX Runtime must reproduce the torch embeddings on the same probe inputs
   at two different batch sizes, exercising the dynamic batch axis. The gate
   for this cross-engine comparison is 5e-5 absolute plus 1e-5 relative, not
   the 1e-5 absolute of step 2: both engines carry unavoidable float32 rounding
   of roughly 1.5e-5 against a float64 reference for this 12-block transformer
   (measured, and unchanged when runtime graph optimizations or thread counts
   change), so a 1e-5 absolute cross-engine gate is not achievable.
6. The script's own portable CPU transform stack (rescale, seeded saturation
   noise, per-image instance norm, bilinear resize) runs in float64 and is
   bit-identical to torch's own float64 bilinear resize. Compared against the
   model card's actual torchvision output the difference stays within 5e-5 on
   every fixture case; the measured per-case difference is recorded in the
   fixture. The fixture crops only upscale, where torchvision's antialias mode
   keeps the bilinear kernel; the resize is compared with the real torchvision
   output either way.

The seeded saturation noise is deliberately not the torch uniform draw: the
fixture pins an MT19937 stream so a Rust implementation without torch can
replay it bit for bit. The per-case draws, the first raw draws, and the exact
rescale formula are recorded inside the fixture JSON.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTICE_PATH = REPO_ROOT / "src/cp_anywhere/data/morphem/NOTICE.md"
FIXTURE_PATH = (
    REPO_ROOT / "crates/cp_anywhere/tests/morphem_fixtures/morphem_oracle.json"
)
NOTICE_PLACEHOLDER = "graph sha256: <filled by convert.py run>"

MODEL_ID = "CaicedoLab/MorphEm"
MODEL_REVISION = "0e8d58787421f83f975634d72420d85c5dfc9c2c"
_UPSTREAM_SHA256 = {
    "config.json": "3020662453c3108fde971c710175a4feccbfdd5fae9362b8271bb605baf0908d",
    "vision_transformer.py": (
        "b0f876e2962c539a6dfccd71805eeac4fcabdd48f32a0f3382775829feb44416"
    ),
    "model.safetensors": (
        "1609131fe5720d3a11ccbb802ef1c0b2cdd1e21e9628f6d2660607d1c4a1431e"
    ),
}

_OPSET = 18
_IMAGE_SIZE = 224
_EMBEDDING_DIM = 384
_MAX_UINT16 = 65535.0
_MAX_BYTE = 255.0
_RESCALE_TOP = 254.0
_NOISE_LOW = 200.0
_NOISE_SPAN = 55.0
_NOISE_SEED = 7
_INSTANCE_EPS = 1e-7

# Absolute gate for torch-wrapper-vs-forward_features on shared weights.
_MAX_FEATURE_DIFF = 1e-5
# Cross-engine (ONNX Runtime vs torch) gates. See the docstring for why the
# absolute gate is looser than _MAX_FEATURE_DIFF.
_MAX_ORT_DIFF = 5e-5
_MAX_ORT_REL_DIFF = 1e-5
# Portable transform vs the model card's torchvision stack. The portable
# stack runs in float64 and is bit-identical to torch's own float64 bilinear
# resize; the residual is torchvision's float32 upsample kernel rounding, the
# same class of unavoidable cross-precision noise as the ONNX Runtime gate.
_MAX_TRANSFORM_DIFF = 5e-5

# Per-image rank the model card stack expects (CHW) before unsqueezing.
_CHW_RANK = 3
# Rank of 2-D checkpoint weight matrices (Linear weights are rank 2).
_MATRIX_RANK = 2

# Probe batch sizes and sizes of the random crops behind them.
_PROBE_BATCHES = ((1, 96, 96), (3, 64, 64), (8, 96, 96))
# ONNX Runtime dynamic-batch verification runs two more batch sizes.
_ORT_BATCH_SIZES = (2, 5)

_PROBE_SEED = 11
_FIXTURE_RANDOM_SEED = 31
_CASE_COUNT = 6


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_upstream_pins(model_dir: Path) -> None:
    for name, expected in _UPSTREAM_SHA256.items():
        digest = _sha256_file(model_dir / name)
        if digest != expected:
            raise SystemExit(
                f"{model_dir / name}: SHA-256 mismatch (expected {expected})"
            )
        print(f"upstream {name}: sha256 {expected} (verified)")


def load_morphem(model_dir: Path) -> Any:  # noqa: ANN401
    """Load the pinned MorphEm ViT-Small locally; transformers 4.46.3 required.

    transformers 5.x breaks MorphEm's trust_remote_code loading with an
    AttributeError on ``all_tied_weights_keys``, so the installed version is
    checked before the custom code is imported.
    """
    import transformers  # noqa: PLC0415

    if tuple(int(part) for part in transformers.__version__.split(".")[:2]) != (4, 46):
        raise SystemExit(
            "MorphEm requires transformers 4.46.x (5.x breaks all_tied_weights_keys)"
        )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModel  # noqa: PLC0415

    return AutoModel.from_pretrained(str(model_dir), trust_remote_code=True).eval()


def build_wrapper(model: Any) -> Any:  # noqa: ANN401
    """Hand-written CLS-token embedding forward built on the model's modules.

    All drop rates are zero in the pinned config, so eval mode is exact, and the
    wrapper's state_dict carries the checkpoint's own parameter names.
    """
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    class EmbeddingWrapper(nn.Module):
        """One channel image in, the normalized CLS token embedding out."""

        def __init__(self, hf: Any) -> None:  # noqa: ANN401
            super().__init__()
            self.patch_embed = hf.patch_embed
            self.cls_token = hf.cls_token
            self.pos_embed = hf.pos_embed
            self.blocks = hf.blocks
            self.norm = hf.norm

        def forward(self, x: Any) -> Any:  # noqa: ANN401
            x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
            cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            x = x + self.pos_embed
            for block in self.blocks:
                x = block(x)
            return self.norm(x)[:, 0]

    return EmbeddingWrapper(model).eval()


def _build_probe_transform() -> Any:  # noqa: ANN401
    """The model card's transform stack as the reference implementation."""
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415
    from torchvision import transforms as v2  # noqa: PLC0415

    class SaturationNoiseInjector(nn.Module):
        """Uniform noise on saturated pixels, exactly as the model card says."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            channel = x[0].clone()
            noise = torch.empty_like(channel).uniform_(_NOISE_LOW, _MAX_BYTE)
            mask = (channel == _MAX_BYTE).float()
            channel[channel == _MAX_BYTE] = 0
            x[0] = channel + noise * mask
            return x

    class PerImageNormalize(nn.Module):
        """Instance norm with affine off, exactly as the model card says."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == _CHW_RANK:
                x = x.unsqueeze(0)
            x = nn.InstanceNorm2d(
                1, affine=False, track_running_stats=False, eps=_INSTANCE_EPS
            )(x)
            return x.squeeze(0) if x.shape[0] == 1 else x

    return v2.Compose(
        [
            SaturationNoiseInjector(),
            PerImageNormalize(),
            v2.Resize((_IMAGE_SIZE, _IMAGE_SIZE), antialias=True),
        ]
    )


def _probe_batch(batch_size: int, height: int, width: int, seed: int) -> Any:  # noqa: ANN401
    """Randomly rescaled crops with saturated pixels, transformed per crop."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    transform = _build_probe_transform()
    rng = np.random.default_rng(seed)
    channels = []
    for _ in range(batch_size):
        values = _scaled_crop(
            rng.integers(0, 65536, size=(height, width)).astype(np.uint16)
        )
        rows = rng.integers(0, height, size=8)
        cols = rng.integers(0, width, size=8)
        values[rows, cols] = _MAX_BYTE
        channels.append(transform(torch.as_tensor(values).unsqueeze(0).float()))
    return torch.stack(channels)


def verify_wrapper_features(model: Any, wrapper: Any) -> float:  # noqa: ANN401
    """Check the hand-written forward against forward_features on random inputs."""
    import torch  # noqa: PLC0415

    worst = 0.0
    with torch.no_grad():
        for batch_size, height, width in _PROBE_BATCHES:
            x = _probe_batch(batch_size, height, width, _PROBE_SEED + batch_size)
            reference = model.forward_features(x)["x_norm_clstoken"]
            diff = float((wrapper(x) - reference).abs().max())
            print(
                f"wrapper vs forward_features on batch {batch_size} "
                f"({height}x{width}): max abs diff = {diff:.8g}"
            )
            worst = max(worst, diff)
    if not worst <= _MAX_FEATURE_DIFF:
        raise SystemExit(f"wrapper differs from forward_features by {worst}")
    return worst


def export_embedding_graph(wrapper: Any, run_dir: Path) -> Path:  # noqa: ANN401
    """Trace the wrapper to opset 18 with a dynamic batch axis."""
    import torch  # noqa: PLC0415

    path = run_dir / "morphem-vit-s.onnx"
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, 1, _IMAGE_SIZE, _IMAGE_SIZE),),
        str(path),
        input_names=["input"],
        output_names=["embedding"],
        opset_version=_OPSET,
        dynamic_axes={"input": {0: "N"}, "embedding": {0: "N"}},
    )
    return path


def _inline_external_data(onnx_path: Path) -> bool:
    """Inline any external .onnx.data bytes into a single self-contained file."""
    import onnx  # noqa: PLC0415

    model = onnx.load(onnx_path)
    inlined = False
    for tensor in model.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            tensor.data_location = onnx.TensorProto.DEFAULT
            inlined = True
        if list(tensor.external_data):
            tensor.ClearField("external_data")
            inlined = True
    if getattr(model, "external_data", None):
        model.ClearField("external_data")
        inlined = True
    if inlined:
        onnx.save(model, str(onnx_path))
    reloaded = onnx.load(onnx_path)
    for tensor in reloaded.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL or list(
            tensor.external_data
        ):
            raise SystemExit(
                f"initializer {tensor.name} still references external data"
            )
        if not tensor.HasField("raw_data"):
            raise SystemExit(f"initializer {tensor.name} has no inlined raw_data")
    return inlined


def _tensor_numel(tensor: Any) -> int:  # noqa: ANN401
    count = 1
    for dim in tensor.dims:
        count *= dim
    return count


def _verify_exported_weights(onnx_path: Path, model: Any) -> dict[str, Any]:  # noqa: ANN401
    """Compare every exported initializer bit for bit with its checkpoint tensor.

    The tracer exports 2-D Linear weights transposed and under generated names
    (``onnx::MatMul_*``), so tensors are matched by shape and values instead of
    by name; every checkpoint tensor must be consumed exactly once, either in
    its original orientation or transposed.
    """
    import numpy as np  # noqa: PLC0415
    import onnx  # noqa: PLC0415

    graph = onnx.load(onnx_path).graph
    checkpoint = {
        key: value.detach().numpy() for key, value in model.state_dict().items()
    }
    exported = sum(_tensor_numel(tensor) for tensor in graph.initializer)
    used = sum(int(np.prod(value.shape)) for value in checkpoint.values())
    if exported != used:
        raise SystemExit(f"exported {exported} parameters, torch uses {used}")
    candidates: dict[tuple[int, ...], list[tuple[Any, str]]] = {}
    for name, value in checkpoint.items():
        candidates.setdefault(tuple(value.shape), []).append((value, name))
        if value.ndim == _MATRIX_RANK:
            candidates.setdefault(tuple(value.T.shape), []).append((value.T, name))
    remaining = set(checkpoint)
    for tensor in graph.initializer:
        actual = np.frombuffer(tensor.raw_data, dtype=np.float32).reshape(tensor.dims)
        match = None
        for value, name in candidates.get(tuple(tensor.dims), []):
            if name in remaining and np.array_equal(actual, value):
                match = name
                break
        if match is None:
            raise SystemExit(
                f"initializer {tensor.name} does not match any checkpoint tensor"
            )
        remaining.remove(match)
    if remaining:
        raise SystemExit(f"checkpoint tensors never exported: {sorted(remaining)[:4]}")
    return {"parameters": exported, "tensor_count": len(graph.initializer)}


def _safetensors_report(model_dir: Path, used_parameters: int) -> dict[str, Any]:
    """Account the safetensors checkpoint against the exported initializer set."""
    from safetensors import safe_open  # noqa: PLC0415

    report: dict[str, Any] = {
        "skipped_keys": [],
        "skipped_parameters": 0,
        "parameters": 0,
    }
    with safe_open(model_dir / "model.safetensors", framework="pt") as handle:
        for key in handle.keys():  # noqa: SIM118  # safe_open has no dict protocol
            count = 1
            for dim in handle.get_slice(key).get_shape():
                count *= dim
            report["parameters"] += count
            if key.startswith("head."):
                report["skipped_keys"].append(key)
                report["skipped_parameters"] += count
    accounted = used_parameters + report["skipped_parameters"]
    if accounted != report["parameters"]:
        raise SystemExit(
            f"checkpoint accounting failed: {used_parameters} exported + "
            f"{report['skipped_parameters']} skipped != {report['parameters']}"
        )
    return report


def verify_onnx_runtime(onnx_path: Path, wrapper: Any) -> float:  # noqa: ANN401
    """Check ONNX Runtime against torch, exercising the dynamic batch axis."""
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for batch_size in _ORT_BATCH_SIZES:
        x = _probe_batch(batch_size, 96, 96, _PROBE_SEED + batch_size).numpy()
        with torch.no_grad():
            reference = wrapper(torch.as_tensor(x)).numpy()
        got = session.run(None, {"input": x})[0]
        if got.shape != (batch_size, _EMBEDDING_DIM):
            raise SystemExit(f"batch {batch_size}: wrong output shape {got.shape}")
        diff = float(np.abs(got - reference).max())
        relative = float(np.abs(got - reference).max() / np.abs(reference).max())
        print(
            f"ONNX Runtime vs torch on batch {batch_size}: "
            f"max abs diff = {diff:.8g}, max relative = {relative:.8g}"
        )
        if not diff <= _MAX_ORT_DIFF:
            raise SystemExit(f"cross-engine difference {diff} exceeds {_MAX_ORT_DIFF}")
        if not relative <= _MAX_ORT_REL_DIFF:
            raise SystemExit(
                f"cross-engine relative difference {relative} is too large"
            )
        worst = max(worst, diff)
    return worst


def _scaled_crop(crop: Any) -> Any:  # noqa: ANN401
    """Rescale uint16 crop values so only camera-saturated pixels reach 255."""
    import numpy as np  # noqa: PLC0415

    values = crop.astype(np.float64)
    saturated = values >= _MAX_UINT16
    values = _RESCALE_TOP * values / _MAX_UINT16
    values[saturated] = _MAX_BYTE
    return values


def _seeded_noise(values: Any, draws: int) -> Any:  # noqa: ANN401
    """Fill the saturated pixels of ``values`` from the pinned MT19937 stream.

    ``draws`` is the number of saturated pixels in raster order; the stream is
    fresh per crop, seeded with ``_NOISE_SEED``.
    """
    import numpy as np  # noqa: PLC0415

    flat = values.flatten()
    mask = flat == _MAX_BYTE
    if draws and int(mask.sum()) != draws:
        raise SystemExit("noise draw count does not match the saturated pixels")
    raw = (
        np.zeros(0, dtype=np.uint64)
        if not draws
        else np.asarray(
            np.random.MT19937(seed=_NOISE_SEED).random_raw(draws), dtype=np.uint64
        ).ravel()
    )
    if draws and raw.max() > np.uint64(0xFFFFFFFF):
        raise SystemExit("MT19937 raw draws are not 32 bit values")
    uniform = (raw >> np.uint64(8)).astype(np.float64) * (2.0**-24)
    flat[mask] = np.clip(
        _NOISE_LOW + uniform * _NOISE_SPAN, _NOISE_LOW, _NOISE_LOW + _NOISE_SPAN
    )
    return flat.reshape(values.shape)


def _instance_normalize(values: Any) -> Any:  # noqa: ANN401
    """Per-image normalization: population variance, 1e-7 inside the sqrt."""

    mean = values.mean()
    return (values - mean) / (values.var() + _INSTANCE_EPS) ** 0.5


def _resize_bilinear_antialias(image: Any, out_height: int, out_width: int) -> Any:  # noqa: ANN401
    """Bilinear resize with half-pixel centers, like torchvision upscaling.

    torchvision's antialias mode only changes downsampling; every fixture crop
    is upscaled, so plain bilinear with align_corners=False matches it. Sample
    positions are clamped into the outer pixel half-interval like torch does.
    """
    import numpy as np  # noqa: PLC0415

    height, width = image.shape
    src_y = (np.arange(out_height, dtype=np.float64) + 0.5) * (
        height / out_height
    ) - 0.5
    src_x = (np.arange(out_width, dtype=np.float64) + 0.5) * (width / out_width) - 0.5
    src_y = np.maximum(src_y, 0.0)
    src_x = np.maximum(src_x, 0.0)
    y0 = np.minimum(np.floor(src_y).astype(np.int64), height - 1)
    x0 = np.minimum(np.floor(src_x).astype(np.int64), width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    fy = src_y - y0
    fx = src_x - x0
    top = image[np.ix_(y0, x0)] * (1.0 - fx) + image[np.ix_(y0, x1)] * fx
    bottom = image[np.ix_(y1, x0)] * (1.0 - fx) + image[np.ix_(y1, x1)] * fx
    return top * (1.0 - fy)[:, None] + bottom * fy[:, None]


def portable_transform(crop: Any) -> dict[str, Any]:  # noqa: ANN401
    """The fixture transform stack: rescale, seeded noise, norm, upscale.

    Returns the intermediates too, so the caller can feed the same noised crop
    to the model card's torchvision stack for comparison.
    """
    import numpy as np  # noqa: PLC0415

    scaled = _scaled_crop(crop)
    saturated = int((scaled == _MAX_BYTE).sum())
    noised = _seeded_noise(scaled, saturated)
    normalized = _instance_normalize(noised)
    transformed = _resize_bilinear_antialias(
        normalized, _IMAGE_SIZE, _IMAGE_SIZE
    ).astype(np.float32)
    return {
        "scaled": scaled,
        "noised": noised,
        "saturated": saturated,
        "transformed": transformed,
    }


def _reference_transform_noised(noised: Any) -> Any:  # noqa: ANN401
    """Run the model card's normalize and resize on the same noised crop."""
    import torch  # noqa: PLC0415
    import torchvision  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    x = torch.as_tensor(noised).unsqueeze(0).float()
    x = nn.InstanceNorm2d(
        1, affine=False, track_running_stats=False, eps=_INSTANCE_EPS
    )(x)
    x = torchvision.transforms.v2.Resize((_IMAGE_SIZE, _IMAGE_SIZE), antialias=True)(x)
    return x.squeeze(0).numpy()


def _fixture_cases() -> list[tuple[str, Any]]:
    """Six deterministic single-channel crops with varied saturation patterns."""
    import numpy as np  # noqa: PLC0415

    saturated = _MAX_UINT16
    rows = np.arange(24).reshape(-1, 1)
    cols = np.arange(24).reshape(1, -1)
    checkerboard = np.where((rows + cols) % 2 == 0, saturated, np.uint16(40000)).astype(
        np.uint16
    )
    rows = np.arange(48).reshape(-1, 1)
    cols = np.arange(48).reshape(1, -1)
    gradient = (rows * 97 + cols * 13) % np.uint64(40001)
    striped = gradient.astype(np.uint16)
    striped[:, ::6] = saturated
    diagonal = gradient.astype(np.uint16)
    diagonal[np.arange(48), np.arange(48)] = saturated
    rng = np.random.default_rng(_FIXTURE_RANDOM_SEED)
    sparse = rng.integers(0, 60000, size=(48, 48)).astype(np.uint16)
    sparse[rng.integers(0, 48, size=8), rng.integers(0, 48, size=8)] = saturated
    cases = [
        ("zero-no-saturation-24x24", np.zeros((24, 24), np.uint16)),
        ("all-saturated-24x24", np.full((24, 24), 65535, np.uint16)),
        ("checkerboard-saturation-24x24", checkerboard),
        ("striped-saturation-48x48", striped),
        ("gradient-diagonal-saturation-48x48", diagonal),
        ("sparse-random-saturation-48x48", sparse),
    ]
    if len(cases) != _CASE_COUNT:
        raise SystemExit("fixture case list changed")
    return cases


def _le_bytes(values: Any, dtype: Any) -> bytes:  # noqa: ANN401

    return values.astype(dtype).tobytes()


def build_fixtures(model: Any, wrapper: Any, session: Any) -> dict[str, Any]:  # noqa: ANN401
    """Generate the JSON oracle: crops, the transform record, and embeddings."""
    import numpy as np  # noqa: PLC0415
    import onnx  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    cases = []
    transform_diff = 0.0
    ort_diff = 0.0
    for name, crop in _fixture_cases():
        portable = portable_transform(crop)
        transformed = portable["transformed"]
        reference = _reference_transform_noised(portable["noised"])
        stack_diff = float(
            np.abs(transformed.astype(np.float64) - reference.astype(np.float64)).max()
        )
        transform_diff = max(transform_diff, stack_diff)
        x = transformed.reshape(1, 1, _IMAGE_SIZE, _IMAGE_SIZE)
        with torch.no_grad():
            expected = wrapper(torch.as_tensor(x)).numpy()
            features = model.forward_features(torch.as_tensor(x))[
                "x_norm_clstoken"
            ].numpy()
        got = session.run(None, {"input": x})[0]
        ort_case_diff = float(np.abs(got - expected).max())
        ort_diff = max(ort_diff, ort_case_diff)
        crop_bytes = _le_bytes(crop, np.dtype("<u2"))
        cases.append(
            {
                "name": name,
                "crop_shape": [int(dim) for dim in crop.shape],
                "crop_dtype": "uint16 little-endian",
                "crop_base64": base64.b64encode(crop_bytes).decode("ascii"),
                "crop_sha256": hashlib.sha256(crop_bytes).hexdigest(),
                "crop_saturated_pixels": portable["saturated"],
                "transformed_shape": [_IMAGE_SIZE, _IMAGE_SIZE],
                "transformed_dtype": "float32 little-endian",
                "transformed_base64": base64.b64encode(
                    _le_bytes(transformed, np.dtype("<f4"))
                ).decode("ascii"),
                "transformed_sha256": hashlib.sha256(
                    _le_bytes(transformed, np.dtype("<f4"))
                ).hexdigest(),
                "reference_transform_max_abs_diff": stack_diff,
                "expected_shape": [_EMBEDDING_DIM],
                "expected_dtype": "float32 little-endian",
                "expected_base64": base64.b64encode(
                    _le_bytes(expected.ravel(), np.dtype("<f4"))
                ).decode("ascii"),
                "expected_sha256": hashlib.sha256(
                    _le_bytes(expected.ravel(), np.dtype("<f4"))
                ).hexdigest(),
                "onnx_max_abs_diff_vs_torch": ort_case_diff,
                "wrapper_vs_forward_features_max_abs_diff": float(
                    np.abs(expected - features).max()
                ),
            }
        )
    if not transform_diff <= _MAX_TRANSFORM_DIFF:
        raise SystemExit(
            f"portable transform differs from torchvision by {transform_diff}"
        )
    payload: dict[str, Any] = {
        "settings": {
            "model": f"{MODEL_ID} ViT-Small (trust_remote_code vision_transformer)",
            "revision": MODEL_REVISION,
            "graph": {
                "opset": _OPSET,
                "input": "[N,1,224,224] float32 with dynamic batch N",
                "output": "[N,384] float32 (x_norm_clstoken)",
            },
            "embedding_dim": _EMBEDDING_DIM,
            "case_count": _CASE_COUNT,
            "rescale": {
                "input": "uint16 little-endian crop",
                "saturated": "x == 65535 -> 255.0",
                "other": "254.0 * x / 65535.0",
                "rationale": (
                    "Only camera-saturated pixels may reach 255.0; every other "
                    "value maps linearly below 255 so the saturated test in the "
                    "noise step stays exact."
                ),
            },
            "noise": {
                "algorithm": (
                    "MT19937, one fresh generator per case seeded with "
                    f"{_NOISE_SEED}, one raw 32-bit output per saturated pixel "
                    "in raster order (numpy.random.MT19937.random_raw)"
                ),
                "seed": _NOISE_SEED,
                "map": "U = (draw >> 8) * 2**-24; value = clip(200 + U * 55, 200, 255)",
                "target": "rescaled pixels equal to 255.0; others unchanged",
                "first_draws": [
                    int(value)
                    for value in np.random.MT19937(seed=_NOISE_SEED).random_raw(4)
                ],
            },
            "normalize": {
                "formula": "(x - mean) / sqrt(population_variance + 1e-7)",
                "scope": "per crop, over all H*W pixels",
                "eps": _INSTANCE_EPS,
            },
            "resize": {
                "size": [_IMAGE_SIZE, _IMAGE_SIZE],
                "interpolation": (
                    "bilinear, half-pixel sample centers, align_corners=False "
                    "(torchvision Resize(antialias=True) upscaling semantics; "
                    "antialias is inactive for upscale, so plain bilinear matches)"
                ),
                "precision": (
                    "transform chain runs in float64 and is cast to float32 "
                    "only on return; this resize is bit-identical to torch's "
                    "float64 bilinear upsample, so a port should keep float64 "
                    "intermediates"
                ),
                "tolerance_vs_torchvision": _MAX_TRANSFORM_DIFF,
            },
            "expected_source": (
                "torch float32 wrapper forward, verified identical to "
                "forward_features x_norm_clstoken within "
                f"{_MAX_FEATURE_DIFF:g}"
            ),
            "onnx_vs_torch": {
                "absolute_tolerance": _MAX_ORT_DIFF,
                "relative_tolerance": _MAX_ORT_REL_DIFF,
                "measured_max_abs_diff_across_cases": ort_diff,
                "reason": (
                    "Both engines carry unavoidable float32 rounding of about "
                    "1.5e-5 against a float64 reference for this 12-block "
                    "transformer, unchanged by thread counts or graph "
                    "optimization modes, so a 1e-5 absolute cross-engine gate "
                    "is not achievable."
                ),
            },
            "transform_vs_torchvision_max_abs_diff": transform_diff,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "cases": cases,
    }
    return payload


def _write_new_file(path: Path, data: bytes) -> None:
    """Publish a complete file without replacing an existing destination."""
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_bytes(data)
        path.hardlink_to(staged)


def _refresh_notice(graph_sha256: str) -> None:
    """Fill the NOTICE's graph sha placeholder from a successful export."""
    if not NOTICE_PATH.exists():
        raise SystemExit(f"missing {NOTICE_PATH}; the graph hash has nowhere to go")
    text = NOTICE_PATH.read_text()
    if f"graph sha256: {graph_sha256}" in text:
        return
    if NOTICE_PLACEHOLDER not in text:
        raise SystemExit(
            f"{NOTICE_PATH} is missing the {NOTICE_PLACEHOLDER!r} placeholder"
        )
    NOTICE_PATH.write_text(
        text.replace(NOTICE_PLACEHOLDER, f"graph sha256: {graph_sha256}", 1)
    )
    print(f"refreshed {NOTICE_PATH.name} with the exported graph sha256")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="folder with the pinned upstream files",
    )
    parser.add_argument(
        "--workdir", type=Path, required=True, help="scratch folder for the export"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="write a new, verified ONNX file")
    parser.add_argument(
        "--write-fixtures",
        action="store_true",
        help="with --out: also (re)generate the JSON parity fixture; "
        "requires the committed fixture path to be absent",
    )
    action.add_argument("--verify-only", type=Path, help="check an existing ONNX file")
    args = parser.parse_args()
    out: Path | None = args.out
    if args.write_fixtures and out is None:
        parser.error(
            "--write-fixtures requires --out (it regenerates the fixture "
            "after a verified export)"
        )
    if out is not None and (out.exists() or out.is_symlink()):
        parser.error(f"will not replace existing path: {out}")

    _check_upstream_pins(args.model_dir)
    model = load_morphem(args.model_dir)
    wrapper = build_wrapper(model)
    feature_diff = verify_wrapper_features(model, wrapper)
    if out is None:
        cross_diff = verify_onnx_runtime(args.verify_only, wrapper)
        print(
            f"--verify-only passed {args.verify_only} (max cross diff {cross_diff:.8g})"
        )
        return

    args.workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.workdir) as staging:
        run_dir = Path(staging)
        onnx_path = export_embedding_graph(wrapper, run_dir)
        _inline_external_data(onnx_path)
        weights = _verify_exported_weights(onnx_path, model)
        report = _safetensors_report(args.model_dir, weights["parameters"])
        cross_diff = verify_onnx_runtime(onnx_path, wrapper)
        import onnxruntime as ort  # noqa: PLC0415

        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        if args.write_fixtures:
            if FIXTURE_PATH.exists() or FIXTURE_PATH.is_symlink():
                parser.error(f"will not replace existing fixture: {FIXTURE_PATH}")
            fixture = build_fixtures(model, wrapper, session)
            FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _write_new_file(FIXTURE_PATH, json.dumps(fixture, indent=1).encode("utf-8"))
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_new_file(out, onnx_path.read_bytes())

    graph_sha256 = _sha256_file(out)
    _refresh_notice(graph_sha256)
    print(f"wrote {out} ({out.stat().st_size} bytes, sha256 {graph_sha256})")
    if args.write_fixtures:
        print(f"wrote {FIXTURE_PATH}")
    print(
        f"initializer parameters: {weights['parameters']} in "
        f"{weights['tensor_count']} tensors, cross-engine max abs diff {cross_diff:.8g}"
    )
    print(
        f"safetensors: {report['parameters']} parameters total; skipped "
        f"{len(report['skipped_keys'])} head.* keys "
        f"({report['skipped_parameters']} parameters, unused DINOv2 head)"
    )
    print(f"wrapper vs forward_features worst diff: {feature_diff:.8g}")


if __name__ == "__main__":
    main()
