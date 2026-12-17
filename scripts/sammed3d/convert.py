# ty: ignore[import-not-found]
"""Export SAM-Med3D per-object token embeddings to ONNX or check an export.

SAM-Med3D (https://github.com/uni-medical/SAM-Med3D, Apache-2.0) is a
promptable 3D segmenter: a ViT-3D image encoder, a point/box prompt encoder,
and a two-way transformer mask decoder. The pinned checkpoint
(``sam_med3d_turbo.pth``, Hugging Face ``blueyo0/SAM-Med3D`` rev
``fc482a040ea69cdc9ae576a1d6bd9db02ab1994c``) matches the ``vit_b_ori``
builder: embedding dim 768, depth 12 over 8*8*8 tokens of a 128-cube, window
14 with global attention at blocks 2/5/8/11, and a 384-dim decoder space. The
upstream repository ships no ONNX, so this script turns the checkpoint into
one (opset 18, dynamic batch N). The graph takes the pre-normalized padded
volume ``(N, 1, 128, 128, 128)``, integer point coordinates ``(N, 1, 3)`` and
labels ``(N, 1)`` (the prompt encoder adds the 0.5 pixel-center shift), runs
the encoder, prompt encoder, and decoder, and emits the five output-token
embeddings ``(N, 5, 384)`` (IoU token first, then the four mask tokens) plus
the four IoU logits ``(N, 4)``. It never upsells: ``multimask_output=False``
style masks and IoU are verified against the upstream decoder during export
but only the token embeddings and logits are exported.

With ``--write-fixtures`` the script also regenerates the JSON parity fixture
under ``crates/cp_anywhere/tests/sammed3d_fixtures/`` that the Rust oracle
test replays, from a fully verified export; an ordinary ``--out`` run touches
only the graph. See ``src/cp_anywhere/data/sammed3d/NOTICE.md`` for
provenance, licenses, and artifact hashes.

Use a disposable Python 3.11 environment; none of the conversion dependencies
are required by cp-anywhere at runtime:

    uv pip install --python <venv> 'torch==2.6.0' --index-url
        https://download.pytorch.org/whl/cpu
    uv pip install --python <venv> onnx onnxruntime numpy

    <venv>/bin/python scripts/sammed3d/convert.py \\
        --model-dir ~/.hermes/cache/scratch/sammed3d-upstream \\
        --workdir ~/.hermes/cache/scratch/sammed3d-convert-work \\
        --out ~/.hermes/cache/scratch/sam-med3d-turbo.onnx

``--model-dir`` must hold the pinned upstream files
(``sam_med3d_turbo.pth`` and the five ``segment_anything`` python files
recorded in this script's pin table). The script never overwrites a file. The
verification steps mirror ``scripts/morphem/convert.py``: pinned upstream
files hash-check first; a hand-written forward is verified against the
loaded upstream modules before any export; every exported initializer must
match a checkpoint tensor bit for bit with exact parameter accounting; and
ONNX Runtime must reproduce torch. The per-crop transform stack (rescale,
seeded saturation noise, global normalize, zero pad) is fully specified in
the fixture so a Rust implementation without torch can replay it bit for bit.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTICE_PATH = REPO_ROOT / "src/cp_anywhere/data/sammed3d/NOTICE.md"
FIXTURE_PATH = (
    REPO_ROOT / "crates/cp_anywhere/tests/sammed3d_fixtures/sammed3d_oracle.json"
)
NOTICE_PLACEHOLDER = "graph sha256: <filled by convert.py run>"

UPSTREAM_REPO = "uni-medical/SAM-Med3D"
MODEL_ID = "blueyo0/SAM-Med3D"
MODEL_REVISION = "fc482a040ea69cdc9ae576a1d6bd9db02ab1994c"
_UPSTREAM_SHA256 = {
    "sam_med3d_turbo.pth": (
        "899a46d04d3b70f723282ceb489149373558bf0aaba389a346f5ab57da5cdd3c"
    ),
    "segment_anything/build_sam3D.py": (
        "53178647d1bc4f7482733a3c27349ca4ded84e891314fb366a9b95d0b75368b9"
    ),
    "segment_anything/modeling/common.py": (
        "6290c9d1a1c548bed5a4c7ff5861f88d881658a96bf630d5a65f9977d1bacdf2"
    ),
    "segment_anything/modeling/image_encoder3D.py": (
        "4d2ce9b5633dd71f228900a61b040cf35456c3c7bb6e028b02009cdabbaa0a3f"
    ),
    "segment_anything/modeling/mask_decoder3D.py": (
        "c32d5255d14adb4ff2fa80480f8b6a090352d48f11b2347519688375ef0bb80f"
    ),
    "segment_anything/modeling/prompt_encoder3D.py": (
        "e0a42f28028d4af48d1ce3b26c70ab2bebb5a82d678232aeed66440115defccf"
    ),
    "segment_anything/modeling/sam3D.py": (
        "ee5293c90c2093139e7fcd1f791de4310871c091dc61b54bd50bdef849436938"
    ),
}

_OPSET = 18
_IMAGE_SIZE = 128
_TOKEN_EMBEDDING_DIM = 384
_TOKEN_COUNT = 5  # iou token + 4 mask tokens (num_multimask_outputs=3 + 1)
_IOU_LOGIT_COUNT = 4
_MAX_UINT16 = 65535.0
_RESCALE_TOP = 254.0
_MAX_BYTE = 255.0
_NOISE_LOW = 200.0
_NOISE_SPAN = 55.0
_NOISE_SEED = 7
_PIXEL_MEAN = 123.675
_PIXEL_STD = 58.395

# torch graph path gate (same weights) and cross-engine gates, mirroring the
# Morphem exporter; the 3D encoder carries larger float32 rounding than the
# 2-D ViT-Small, so the cross-engine gate is verified empirically at export.
_MAX_WRAPPER_DIFF = 1e-5
_MAX_ORT_DIFF = 5e-5
_MAX_ORT_REL_DIFF = 1e-5

# Checkpoint tensors the token-embedding graph deliberately does not consume
# (mask-input downscaling, mask upscaling, and the hypernetwork MLPs): the
# tokens and IoU logits are the exported feature surface, and the mask paths
# are exercised only during the wrapper verification.
_UNUSED_PREFIXES = (
    "mask_decoder.output_upscaling",
    "mask_decoder.output_hypernetworks_mlps",
    "prompt_encoder.mask_downscaling",
)
# The output-token table is exported as one composed constant (the
# concatenation of the iou and mask token embeddings, expanded per batch), so
# these checkpoint tensors may legitimately never appear standalone.
_COMPOSED_PREFIXES = (
    "mask_decoder.iou_token",
    "mask_decoder.mask_tokens",
)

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


def load_sam_med3d_modules(
    model_dir: Path,
) -> types.SimpleNamespace:
    """Load the pinned upstream model files without running their package __init__.

    The modeling modules are loaded directly from their pinned files into a
    synthetic ``segment_anything.modeling`` package; ``sam3D.py``'s relative
    sibling imports resolve to the same loaded objects.
    """
    import importlib.util

    package = types.ModuleType("segment_anything.modeling")
    package.__path__ = []
    if "segment_anything.modeling" in sys.modules:
        del sys.modules["segment_anything.modeling"]
    sys.modules["segment_anything.modeling"] = package
    for name in (
        "common",
        "image_encoder3D",
        "prompt_encoder3D",
        "mask_decoder3D",
        "sam3D",
    ):
        module_path = model_dir / "segment_anything" / "modeling" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(
            f"segment_anything.modeling.{name}", module_path
        )
        if spec is None or spec.loader is None:
            raise SystemExit(f"{module_path} is not importable")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(package, name, module)
    return types.SimpleNamespace(
        image_encoder=package.image_encoder3D,
        prompt_encoder=package.prompt_encoder3D,
        mask_decoder=package.mask_decoder3D,
        sam3d=package.sam3D,
    )


def load_checkpoint_state_dict(checkpoint_path: Path) -> Any:
    import torch

    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or "model_state_dict" not in blob:
        raise SystemExit("checkpoint does not carry model_state_dict")
    return dict(blob["model_state_dict"].items())


def build_model(model_dir: Path) -> Any:
    """The vit_b_ori submodules with the checkpoint loaded strict per prefix.

    The Sam3D container's pixel_mean/pixel_std buffers are absent from the
    checkpoint (normalization is host-side), so the encoder, prompt encoder,
    and decoder are built directly and each carries its prefixed tensors.
    """
    from functools import partial

    import torch

    modules = load_sam_med3d_modules(Path(model_dir))
    model_dir = Path(model_dir)
    encoder = modules.image_encoder.ImageEncoderViT3D(
        depth=12,
        embed_dim=768,
        img_size=_IMAGE_SIZE,
        mlp_ratio=4,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        num_heads=12,
        patch_size=16,
        qkv_bias=True,
        use_rel_pos=True,
        global_attn_indexes=(2, 5, 8, 11),
        window_size=14,
        out_chans=384,
    )
    prompt_encoder = modules.prompt_encoder.PromptEncoder3D(
        embed_dim=384,
        image_embedding_size=(8, 8, 8),
        input_image_size=(_IMAGE_SIZE, _IMAGE_SIZE, _IMAGE_SIZE),
        mask_in_chans=16,
    )
    mask_decoder = modules.mask_decoder.MaskDecoder3D(
        num_multimask_outputs=3,
        transformer_dim=384,
        iou_head_depth=3,
        iou_head_hidden_dim=256,
    )
    state_dict = load_checkpoint_state_dict(model_dir / "sam_med3d_turbo.pth")
    prefixes = ("image_encoder.", "prompt_encoder.", "mask_decoder.")
    unprefixed = [key for key in state_dict if not key.startswith(prefixes)]
    if unprefixed:
        raise SystemExit(f"unexpected checkpoint keys: {unprefixed[:4]}")
    for prefix, module in (
        ("image_encoder.", encoder),
        ("prompt_encoder.", prompt_encoder),
        ("mask_decoder.", mask_decoder),
    ):
        owned = {
            key[len(prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        module.load_state_dict(owned, strict=True)
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return types.SimpleNamespace(
        image_encoder=encoder, prompt_encoder=prompt_encoder, mask_decoder=mask_decoder
    )


def build_wrapper(model: Any) -> Any:
    """Hand-written point-prompt feature forward built on the model's modules.

    Consumes the pre-normalized padded volume plus integer point coordinates
    and labels, and returns the output-token embeddings (iou token first) and
    the decoder's IoU logits before the multimask slice.
    """
    import torch
    from torch import nn

    class FeatureWrapper(nn.Module):
        """One preprocessed volume in, per-point learned embeddings out."""

        def __init__(self, modules: Any) -> None:
            super().__init__()
            self.image_encoder = modules.image_encoder
            self.prompt_encoder = modules.prompt_encoder
            self.mask_decoder = modules.mask_decoder

        def forward(self, x: Any, point_coords: Any, point_labels: Any) -> Any:
            image_embeddings = self.image_encoder(x)
            image_pe = self.prompt_encoder.get_dense_pe()
            points = point_coords + 0.5
            padding_point = torch.zeros((points.shape[0], 1, 3), device=points.device)
            padding_label = -torch.ones(
                (point_labels.shape[0], 1), device=point_labels.device
            )
            padded_points = torch.cat((points, padding_point), dim=1)
            padded_labels = torch.cat((point_labels, padding_label), dim=1)
            # _embed_points' boolean-mask assignment becomes a Where the
            # ONNX Runtime CPU kernel cannot broadcast for this shape, so the
            # label classes are applied with multiplicative float masks that
            # are numerically identical to the upstream embedding path.
            pe = self.prompt_encoder.pe_layer.forward_with_coords(
                padded_points, self.prompt_encoder.input_image_size
            )
            not_a = self.prompt_encoder.not_a_point_embed.weight
            negative = self.prompt_encoder.point_embeddings[0].weight
            positive = self.prompt_encoder.point_embeddings[1].weight
            mask_not = (padded_labels == -1).float().unsqueeze(-1)
            mask_neg = (padded_labels == 0).float().unsqueeze(-1)
            mask_pos = (padded_labels == 1).float().unsqueeze(-1)
            sparse = (
                pe * (mask_neg + mask_pos)
                + negative * mask_neg
                + positive * mask_pos
                + not_a * mask_not
            )
            dense = self.prompt_encoder.no_mask_embed.weight.reshape(
                1, -1, 1, 1, 1
            ).expand(1, -1, 8, 8, 8)
            output_tokens = torch.cat(
                (
                    self.mask_decoder.iou_token.weight,
                    self.mask_decoder.mask_tokens.weight,
                ),
                dim=0,
            )
            tokens = output_tokens.unsqueeze(0).expand(sparse.shape[0], -1, -1)
            full_tokens = torch.cat((tokens, sparse), dim=1)
            src = image_embeddings + dense
            hs, _ = self.mask_decoder.transformer(src, image_pe, full_tokens)
            token_embeddings = hs[:, :_TOKEN_COUNT, :]
            iou_logits = self.mask_decoder.iou_prediction_head(hs[:, 0, :])
            # The masks/iou path is verified inside the exporter against
            # MaskDecoder3D.forward; the graph keeps only token features.
            return token_embeddings, iou_logits

    return FeatureWrapper(model).eval()


def _verify_wrapper_features(model: Any, wrapper: Any, model_dir: Path) -> float:
    """Check the wrapper against upstream modules on random prompt inputs."""
    import numpy as np
    import torch

    state = load_checkpoint_state_dict(model_dir / "sam_med3d_turbo.pth")
    iou_token_used = "mask_decoder.iou_token.weight" in state
    if not iou_token_used:
        raise SystemExit("checkpoint has no iou_token")

    worst = 0.0
    rng = np.random.default_rng(_PROBE_SEED)
    for batch_size, side in ((2, 64), (1, 128)):
        volume = _probe_batch(rng, batch_size, side)
        rng_prompt = np.random.default_rng(_PROBE_SEED + 100 + batch_size)
        coords = torch.as_tensor(
            rng_prompt.integers(0, side, size=(batch_size, 1, 3)).astype(np.float32)
        )
        labels = torch.ones((batch_size, 1), dtype=torch.float32)
        with torch.no_grad():
            expected_tokens, expected_iou = wrapper(
                torch.as_tensor(volume), coords, labels
            )
        image_embeddings = model.image_encoder(torch.as_tensor(volume))
        image_pe = model.prompt_encoder.get_dense_pe()
        sparse, dense = model.prompt_encoder(
            points=(coords, labels), boxes=None, masks=None
        )
        with torch.no_grad():
            # The independent reference recomposes predict_masks with the
            # loaded modules, then checks its masks and iou against the
            # decoder's own forward (multimask_output=False).
            tokens_ref = (
                torch.cat(
                    (
                        model.mask_decoder.iou_token.weight,
                        model.mask_decoder.mask_tokens.weight,
                    ),
                    dim=0,
                )
                .unsqueeze(0)
                .expand(sparse.shape[0], -1, -1)
            )
            full_tokens = torch.cat((tokens_ref, sparse), dim=1)
            src = image_embeddings
            if image_embeddings.shape[0] != full_tokens.shape[0]:
                src = torch.repeat_interleave(
                    image_embeddings, full_tokens.shape[0], dim=0
                )
            b, c, dx, dy, dz = src.shape
            hs, keys = model.mask_decoder.transformer(
                src + dense, image_pe, full_tokens
            )
            upscaled = model.mask_decoder.output_upscaling(
                keys.transpose(1, 2).view(b, c, dx, dy, dz)
            )
            expected_tokens_ref = hs[:, :_TOKEN_COUNT, :]
            reference_iou = model.mask_decoder.iou_prediction_head(hs[:, 0, :])
            # End-to-end: the wrapper's own transformer call convention must
            # reproduce the decoder's public forward masks exactly.
            upscaled = model.mask_decoder.output_upscaling(
                keys.transpose(1, 2).view(b, c, dx, dy, dz)
            )
            hyper_in = torch.stack(
                tuple(
                    model.mask_decoder.output_hypernetworks_mlps[index](
                        hs[:, 1 + index, :]
                    )
                    for index in range(4)
                ),
                dim=1,
            )
            up_b, up_c, up_d, up_h, up_w = upscaled.shape
            replayed_masks = (
                hyper_in @ upscaled.view(up_b, up_c, up_d * up_h * up_w)
            ).view(up_b, -1, up_d, up_h, up_w)[:, 0]
            masks_single, iou_predictions = model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            mask_diff = float((replayed_masks - masks_single[:, 0]).abs().max())
            if masks_single.shape[1] != 1:
                raise SystemExit(
                    f"multimask_output=False returned {masks_single.shape}"
                )
            iou_slice_diff = float((iou_predictions - reference_iou[:, :1]).abs().max())
        token_diff = float((expected_tokens - expected_tokens_ref).abs().max())
        iou_diff = float((expected_iou - reference_iou).abs().max())
        print(
            f"wrapper batch {batch_size} (side {side}): token diff {token_diff:.3g}, "
            f"iou diff {iou_diff:.3g}, mask diff {mask_diff:.3g}, "
            f"iou slice diff {iou_slice_diff:.3g}"
        )
        if (
            not max(token_diff, iou_diff, mask_diff, iou_slice_diff)
            <= _MAX_WRAPPER_DIFF
        ):
            raise SystemExit(
                f"wrapper differs from upstream modules by "
                f"{max(token_diff, iou_diff, mask_diff, iou_slice_diff)}"
            )
        worst = max(worst, token_diff, iou_diff, mask_diff, iou_slice_diff)
    return worst


def export_feature_graph(wrapper: Any, run_dir: Path) -> Path:
    """Trace the wrapper to opset 18 with a dynamic batch axis."""
    import torch

    path = run_dir / "sam-med3d-turbo.onnx"
    torch.onnx.export(
        wrapper,
        (
            torch.zeros(1, 1, _IMAGE_SIZE, _IMAGE_SIZE, _IMAGE_SIZE),
            torch.zeros(1, 1, 3),
            torch.ones(1, 1),
        ),
        str(path),
        input_names=["input", "point_coords", "point_labels"],
        output_names=["token_embeddings", "iou_logits"],
        opset_version=_OPSET,
        dynamic_axes={
            "input": {0: "N"},
            "point_coords": {0: "N"},
            "point_labels": {0: "N"},
            "token_embeddings": {0: "N"},
            "iou_logits": {0: "N"},
        },
    )
    return path


def _inline_external_data(onnx_path: Path) -> bool:
    """Inline any external .onnx.data bytes into a single self-contained file."""
    import onnx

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


def _tensor_numel(tensor: Any) -> int:
    count = 1
    for dim in tensor.dims:
        count *= dim
    return count


def _match_or_constant(
    tensor: Any,
    candidates: dict[bytes, list[str]],
    remaining: set[str],
) -> tuple[str | None, bool]:
    """Match one exported initializer against its checkpoint content.

    Returns ``(checkpoint_name, is_tracer_constant)``; exactly one is
    set, and a ``None`` name with constant=True means a small tracer
    value constant.
    """
    import numpy as np

    actual = np.frombuffer(tensor.raw_data, dtype=np.float32)
    for name in candidates.get(actual.tobytes(), []):
        if name in remaining:
            return (name, False)
    if tensor.name.startswith("onnx::") and _tensor_numel(tensor) < 4096:
        return (None, True)
    return (None, False)


def _verify_exported_weights(onnx_path: Path, state_dict: Any) -> dict[str, Any]:
    """Compare every exported initializer byte for byte with its checkpoint data.

    Matching is content-based: the tracer exports 2-D Linear weights
    transposed under generated names and reshapes broadcast tensors
    (layer-norm weights and biases into ``(N, 1, 1, 1)`` shapes), so
    initializers and checkpoint tensors are keyed by raw float32 bytes.
    Identical-content tensors (zero-initialized biases, one-filled
    layer-norm weights) are interchangeable; every checkpoint tensor must
    still be consumed exactly once, and only the documented unused mask
    paths may remain.
    """
    import numpy as np
    import onnx

    graph = onnx.load(onnx_path).graph
    used = sum(
        int(np.prod(value.shape))
        for name, value in state_dict.items()
        if not name.startswith(_UNUSED_PREFIXES)
        and not name.startswith(_COMPOSED_PREFIXES)
    )
    skipped: dict[str, int] = {}
    for name, value in state_dict.items():
        if name.startswith(_UNUSED_PREFIXES):
            skipped[name] = int(np.prod(value.shape))
    composed = {
        name: int(np.prod(value.shape))
        for name, value in state_dict.items()
        if name.startswith(_COMPOSED_PREFIXES)
    }

    def content(tensor_or_array: Any) -> bytes:
        data = np.asarray(tensor_or_array, dtype=np.float32).tobytes()
        return data

    candidates: dict[bytes, list[str]] = {}
    for name, value in state_dict.items():
        numpy_value = np.asarray(value.detach().numpy(), dtype=np.float32)
        candidates.setdefault(content(numpy_value), []).append(name)
        if numpy_value.ndim == 2:
            transposed = np.ascontiguousarray(numpy_value.T, dtype=np.float32)
            candidates.setdefault(content(transposed), []).append(name)
    remaining = set(state_dict)
    constants: list[str] = []
    exported_parameters = 0
    for tensor in graph.initializer:
        match, is_constant = _match_or_constant(tensor, candidates, remaining)
        if match is not None:
            remaining.discard(match)
            exported_parameters += _tensor_numel(tensor)
            continue
        # The tracer also emits value constants: scale divisors, eps
        # scalars, shape tables, and small composed tables (the
        # concatenated iou/mask-token embedding table is expanded per
        # batch). They are not checkpoint tensors; keep them few and small.
        if is_constant:
            constants.append(f"{tensor.name}:{tensor.dims}")
            continue
        raise SystemExit(
            f"initializer {tensor.name} does not match any checkpoint tensor"
        )
    still_missing = [
        name
        for name in sorted(remaining)
        if not name.startswith(_UNUSED_PREFIXES)
        and not name.startswith(_COMPOSED_PREFIXES)
    ]
    if still_missing:
        raise SystemExit(f"checkpoint tensors never exported: {still_missing[:4]}")
    unused_only_leftover = [
        name
        for name in sorted(remaining)
        if not name.startswith(_UNUSED_PREFIXES)
        and not name.startswith(_COMPOSED_PREFIXES)
    ]
    if unused_only_leftover:
        raise SystemExit(f"unaccounted checkpoint tensors: {unused_only_leftover[:4]}")
    if exported_parameters != used:
        raise SystemExit(
            f"exported {exported_parameters} parameters, torch uses {used}"
        )
    return {
        "parameters": exported_parameters,
        "tensor_count": len(graph.initializer),
        "constant_tensors": len(constants),
        "skipped_parameters": sum(skipped.values()),
        "skipped_count": len(skipped),
        "composed_parameters": sum(composed.values()),
    }


def _verify_onnx_runtime(onnx_path: Path, wrapper: Any) -> float:
    """Check ONNX Runtime against torch, exercising the dynamic batch axis."""
    import numpy as np
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    worst = 0.0
    rng = np.random.default_rng(_PROBE_SEED + 7)
    for batch_size, side in ((2, 64), (1, 128)):
        volume = _probe_batch(rng, batch_size, side)
        rng_prompt = np.random.default_rng(_PROBE_SEED + 100 + batch_size)
        coords = rng_prompt.integers(0, side, size=(batch_size, 1, 3)).astype(
            np.float32
        )
        labels = np.ones((batch_size, 1), dtype=np.float32)
        with torch.no_grad():
            expected_tokens, expected_iou = wrapper(
                torch.as_tensor(volume),
                torch.as_tensor(coords),
                torch.as_tensor(labels),
            )
        got = session.run(
            None,
            {
                "input": volume,
                "point_coords": coords,
                "point_labels": labels,
            },
        )
        token_diff = float(np.abs(got[0] - expected_tokens.numpy()).max())
        iou_diff = float(np.abs(got[1] - expected_iou.numpy()).max())
        relative = float(
            np.abs(got[0] - expected_tokens.numpy()).max()
            / np.abs(expected_tokens.numpy()).max()
        )
        print(
            f"ONNX Runtime vs torch batch {batch_size}: token diff {token_diff:.3g}, "
            f"relative {relative:.3g}, iou diff {iou_diff:.3g}"
        )
        if got[0].shape != (batch_size, _TOKEN_COUNT, _TOKEN_EMBEDDING_DIM):
            raise SystemExit(f"token shape {got[0].shape}")
        if got[1].shape != (batch_size, _IOU_LOGIT_COUNT):
            raise SystemExit(f"iou shape {got[1].shape}")
        if not max(token_diff, iou_diff) <= _MAX_ORT_DIFF:
            raise SystemExit(f"cross-engine difference {max(token_diff, iou_diff)}")
        if not relative <= _MAX_ORT_REL_DIFF:
            raise SystemExit(f"cross-engine relative difference {relative}")
        worst = max(worst, token_diff, iou_diff)
    return worst


# --- The portable per-crop transform host (mirrors the kernel) ---


def _scaled_crop(crop: Any) -> Any:
    import numpy as np

    values = crop.astype(np.float64)
    saturated = values >= _MAX_UINT16
    values = _RESCALE_TOP * values / _MAX_UINT16
    values[saturated] = _MAX_BYTE
    return values


def _seeded_noise(values: Any, draws: int) -> Any:
    import numpy as np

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


def _window_start(center: int, side: int, dim: int) -> int:
    """The morphem kernel's clipped crop-window start along one axis."""
    return max(0, min(center - side // 2, dim - side))


def extract_crop(
    volume: Any, com: tuple[float, ...], side: int
) -> tuple[Any, tuple[int, ...]]:
    """A zero-padded (side,)*3 float64 cube around the rounded COM.

    Returns the crop (float64, rescaling happens later) and the clipped
    window start per axis: ``max(0, min(round(com) - side//2, dim - side))``,
    the three-dimensional mirror of the morphem kernel's 2-D window.
    """
    import numpy as np

    starts = tuple(
        _window_start(round(center), side, dim)
        for center, dim in zip(com, volume.shape, strict=True)
    )
    shape = volume.shape
    crop = np.zeros((side,) * len(shape), dtype=np.float64)
    valid = tuple(
        slice(starts[axis], min(starts[axis] + side, shape[axis]))
        for axis in range(len(shape))
    )
    crop[
        tuple(
            slice(0, valid[axis].stop - valid[axis].start) for axis in range(len(shape))
        )
    ] = volume[valid]
    return crop, starts


def _center_of_mass(labels: Any, object_id: int) -> tuple[float, float, float]:
    import numpy as np

    coords = np.argwhere(labels == object_id)
    if len(coords) == 0:
        raise SystemExit(f"object {object_id} is empty")
    return tuple(coords.mean(axis=0))


def _probe_batch(rng: Any, batch_size: int, side: int) -> Any:
    """Preprocessed float32 volumes from synthetic 0..255 crops."""
    import numpy as np

    volumes = []
    for _ in range(batch_size):
        values = rng.integers(0, 65536, size=(side,) * 3).astype(np.uint16)
        values[rng.integers(0, side, size=16), rng.integers(0, side, size=16)] = 65535
        flat = values.reshape(-1)
        # A few interior zero voxels stay zero (padding convention).
        flat[rng.integers(0, len(flat), size=64)] = 0
        volumes.append(preprocess_crop(values)[0])
    return np.stack(volumes).astype(np.float32)[:, None]


def preprocess_crop(crop: Any, saturated_draws: int | None = None) -> tuple[Any, int]:
    """Rescale, apply seeded saturation noise, normalize, then pad to the 128-cube.

    Returns the final float32 ``(128, 128, 128)`` volume (``Sam3D.preprocess``
    semantics: ``(x - 123.675) / 58.395``, zero padding) and the saturated
    pixel count. ``saturated_draws`` lets a caller pin the expected count.
    """
    import numpy as np

    values = np.asarray(crop, dtype=np.float64)
    if max(values.shape) > _IMAGE_SIZE:
        raise SystemExit(f"crop side {max(values.shape)} exceeds {_IMAGE_SIZE}")
    scaled = _scaled_crop(values)
    saturated = int((scaled == _MAX_BYTE).sum())
    noised = _seeded_noise(
        scaled, saturated_draws if saturated_draws is not None else saturated
    )
    normalized = (noised - _PIXEL_MEAN) / _PIXEL_STD
    padded = np.zeros((_IMAGE_SIZE,) * 3, dtype=np.float32)
    padded[: normalized.shape[0], : normalized.shape[1], : normalized.shape[2]] = (
        normalized.astype(np.float32)
    )
    return padded, saturated


def _le_bytes(values: Any, dtype: Any) -> bytes:
    import numpy as np

    return np.ascontiguousarray(values).astype(dtype).tobytes()


def _fixture_cases() -> list[tuple[str, Any, Any]]:
    """Six deterministic volumes with one or two labeled cube objects."""
    import numpy as np

    saturated = _MAX_UINT16
    rng = np.random.default_rng(_FIXTURE_RANDOM_SEED)
    specs = (
        ("low-uniform-no-saturation-24x24x20", (24, 24, 20), 1, False),
        ("all-saturated-20cube", (20, 20, 20), 1, True),
        ("two-objects-32cube", (32, 32, 32), 2, False),
        ("striped-saturation-32cube", (32, 32, 32), 1, False),
        ("gradient-diagonal-saturation-40cube", (40, 40, 40), 1, False),
        ("sparse-random-saturation-44cube", (44, 44, 44), 1, False),
    )
    cases: list[tuple[str, Any, Any]] = []
    for name, shape, object_count, fully_saturated in specs:
        if fully_saturated:
            volume = np.full(shape, 65535, dtype=np.uint16)
        elif name.startswith("low"):
            volume = np.full(shape, 21845, dtype=np.uint16)
        elif name.startswith("two-objects"):
            volume = (
                (
                    np.indices(shape)[0] * 97
                    + np.indices(shape)[1] * 13
                    + np.indices(shape)[2] * 7
                )
                % np.uint64(40001)
            ).astype(np.uint16)
        elif name.startswith("striped"):
            volume = (
                (
                    np.indices(shape)[0] * 97
                    + np.indices(shape)[1] * 13
                    + np.indices(shape)[2] * 7
                )
                % np.uint64(40001)
            ).astype(np.uint16)
            volume[:, ::6, :] = saturated
        elif name.startswith("gradient"):
            volume = (
                (
                    np.indices(shape)[0] * 151
                    + np.indices(shape)[1] * 29
                    + np.indices(shape)[2] * 11
                )
                % np.uint64(50001)
            ).astype(np.uint16)
            volume[np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2])] = (
                saturated
            )
        else:
            volume = rng.integers(0, 60000, size=shape).astype(np.uint16)
            anchors = (
                rng.integers(0, shape[0], size=16),
                rng.integers(0, shape[1], size=16),
                rng.integers(0, shape[2], size=16),
            )
            volume[anchors] = saturated
        labels = np.zeros(shape, dtype=np.uint32)
        for object_id in range(1, object_count + 1):
            # A solid 5-voxel cube, kept inside the volume.
            anchor = (
                int(rng.integers(0, shape[0] - 6)),
                int(rng.integers(0, shape[1] - 6)),
                int(rng.integers(0, shape[2] - 6)),
            )
            labels[
                anchor[0] : anchor[0] + 5,
                anchor[1] : anchor[1] + 5,
                anchor[2] : anchor[2] + 5,
            ] = object_id
        cases.append((name, volume, labels))
    if len(cases) != _CASE_COUNT:
        raise SystemExit("fixture case list changed")
    return cases


def build_fixtures(model: Any, wrapper: Any, session: Any) -> dict[str, Any]:
    """Generate the JSON oracle: volumes, crops, prompts, and token features."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    cases = []
    ort_diff = 0.0
    crop_size = 96
    for name, volume, labels in _fixture_cases():
        per_object = []
        for object_id in sorted({int(value) for value in np.unique(labels)} - {0}):
            com = _center_of_mass(labels, object_id)
            crop, starts = extract_crop(volume, com, crop_size)
            padded, saturated = preprocess_crop(crop)
            com_shape = volume.shape
            coords = np.asarray(
                [
                    float(round(com[axis]) - starts[axis])
                    for axis in range(len(com_shape))
                ],
                dtype=np.float32,
            ).reshape(1, 1, 3)
            with torch.no_grad():
                expected_tokens, expected_iou = wrapper(
                    torch.as_tensor(padded)[None, None],
                    torch.as_tensor(coords),
                    torch.ones((1, 1)),
                )
            got = session.run(
                None,
                {
                    "input": padded.reshape(
                        1, 1, _IMAGE_SIZE, _IMAGE_SIZE, _IMAGE_SIZE
                    ),
                    "point_coords": coords,
                    "point_labels": np.ones((1, 1), dtype=np.float32),
                },
            )
            case_diff = float(np.abs(got[0] - expected_tokens.numpy()).max())
            iou_diff = float(np.abs(got[1] - expected_iou.numpy()).max())
            ort_diff = max(ort_diff, case_diff, iou_diff)
            per_object.append(
                {
                    "object_id": object_id,
                    "com": [float(c) for c in com],
                    "crop_window_start": [int(s) for s in starts],
                    "point_coords": [float(c) for c in coords[0, 0]],
                    "crop_shape": [crop_size] * 3,
                    "crop_dtype": "uint16 little-endian",
                    "crop_base64": base64.b64encode(
                        _le_bytes(crop, np.dtype("<u2"))
                    ).decode("ascii"),
                    "crop_saturated_pixels": saturated,
                    "transformed_shape": [_IMAGE_SIZE] * 3,
                    "transformed_dtype": "float32 little-endian",
                    "transformed_sha256": hashlib.sha256(
                        _le_bytes(padded, np.dtype("<f4"))
                    ).hexdigest(),
                    "token_embeddings_shape": [_TOKEN_COUNT, _TOKEN_EMBEDDING_DIM],
                    "token_embeddings_dtype": "float32 little-endian",
                    "token_embeddings_base64": base64.b64encode(
                        _le_bytes(expected_tokens.numpy(), np.dtype("<f4"))
                    ).decode("ascii"),
                    "token_embeddings_sha256": hashlib.sha256(
                        _le_bytes(expected_tokens.numpy(), np.dtype("<f4"))
                    ).hexdigest(),
                    "iou_logits_shape": [_IOU_LOGIT_COUNT],
                    "iou_logits_dtype": "float32 little-endian",
                    "iou_logits_base64": base64.b64encode(
                        _le_bytes(expected_iou.numpy(), np.dtype("<f4"))
                    ).decode("ascii"),
                    "iou_logits_sha256": hashlib.sha256(
                        _le_bytes(expected_iou.numpy(), np.dtype("<f4"))
                    ).hexdigest(),
                    "onnx_max_abs_diff_vs_torch": case_diff,
                }
            )
        cases.append(
            {
                "name": name,
                "volume_shape": list(volume.shape),
                "volume_dtype": "uint16 little-endian",
                "volume_base64": base64.b64encode(
                    _le_bytes(volume, np.dtype("<u2"))
                ).decode("ascii"),
                "labels_shape": list(labels.shape),
                "labels_dtype": "uint32 little-endian",
                "labels_base64": base64.b64encode(
                    _le_bytes(labels, np.dtype("<u4"))
                ).decode("ascii"),
                "crop_size": crop_size,
                "objects": per_object,
            }
        )
    payload: dict[str, Any] = {
        "settings": {
            "model": f"{MODEL_ID} sam_med3d_turbo (uni-medical {UPSTREAM_REPO})",
            "revision": MODEL_REVISION,
            "graph": {
                "opset": _OPSET,
                "input": "[N,1,128,128,128] float32 with dynamic batch N",
                "point_coords": "[N,1,3] float32 (integer voxel coords; +0.5 in graph)",
                "point_labels": "[N,1] float32 (1.0 foreground)",
                "output": "token_embeddings [N,5,384], iou_logits [N,4]",
            },
            "token_embedding_dim": _TOKEN_EMBEDDING_DIM,
            "token_count": _TOKEN_COUNT,
            "case_count": _CASE_COUNT,
            "rescale": {
                "input": "uint16 little-endian crop",
                "saturated": "x == 65535 -> 255.0",
                "other": "254.0 * x / 65535.0",
            },
            "noise": {
                "algorithm": (
                    "MT19937, one fresh generator per crop seeded with "
                    f"{_NOISE_SEED}, one raw 32-bit output per saturated pixel "
                    "in raster order"
                ),
                "seed": _NOISE_SEED,
                "map": "U = (draw >> 8) * 2**-24; value = clip(200 + U * 55, 200, 255)",
            },
            "normalize": {
                "formula": "(x - 123.675) / 58.395 (Sam3D.preprocess, host-side)",
                "scope": "per crop, before zero-padding to the 128-cube",
            },
            "crop": {
                "window": "clipped cube around the rounded COM, zero-padded outside",
                "start": "max(0, min(round(com) - crop_size//2, dim - crop_size))",
                "max_side": _IMAGE_SIZE,
            },
            "prompt": {
                "coords": "crop-local integer coords as floats (graph adds 0.5)",
                "labels": [1.0],
            },
            "expected_source": (
                "torch float32 wrapper forward, verified against the loaded "
                f"upstream modules within {_MAX_WRAPPER_DIFF:g}"
            ),
            "onnx_vs_torch": {
                "absolute_tolerance": _MAX_ORT_DIFF,
                "relative_tolerance": _MAX_ORT_REL_DIFF,
                "measured_max_abs_diff_across_cases": ort_diff,
            },
            "torch": torch.__version__,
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
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="write a new, verified ONNX file")
    parser.add_argument(
        "--write-fixtures",
        action="store_true",
        help="with --out: also generate the JSON parity fixture",
    )
    action.add_argument("--verify-only", type=Path, help="check an existing ONNX file")
    args = parser.parse_args()
    out: Path | None = args.out
    if args.write_fixtures and out is None:
        parser.error("--write-fixtures requires --out")
    if out is not None and (out.exists() or out.is_symlink()):
        parser.error(f"will not replace existing path: {out}")

    _check_upstream_pins(args.model_dir)
    model = build_model(args.model_dir)
    wrapper = build_wrapper(model)
    state_dict = load_checkpoint_state_dict(args.model_dir / "sam_med3d_turbo.pth")
    wrapper_diff = _verify_wrapper_features(model, wrapper, args.model_dir)
    if out is None:
        cross_diff = _verify_onnx_runtime(args.verify_only, wrapper)
        print(
            f"--verify-only passed {args.verify_only} (max cross diff {cross_diff:.8g})"
        )
        return

    args.workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.workdir) as staging:
        run_dir = Path(staging)
        onnx_path = export_feature_graph(wrapper, run_dir)
        _inline_external_data(onnx_path)
        weights = _verify_exported_weights(onnx_path, state_dict)
        cross_diff = _verify_onnx_runtime(onnx_path, wrapper)
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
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
        f"{weights['tensor_count']} tensors, cross-engine max diff {cross_diff:.8g}, "
        f"wrapper worst diff {wrapper_diff:.8g}"
    )
    print(
        f"skipped unused mask paths: {weights['skipped_count']} tensors "
        f"({weights['skipped_parameters']} parameters); composed token table: "
        f"{weights['composed_parameters']} parameters"
    )


if __name__ == "__main__":
    main()
