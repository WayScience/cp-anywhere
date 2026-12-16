# MorphEm ViT-Small (ONNX)

## Source and licenses

- **Model:** MorphEm is a ViT-Small vision transformer (21,469,056 embedding
  parameters, 384-dim CLS embeddings, 12 transformer blocks with 6 heads, patch
  size 16, single-channel input) developed by Vidit Agrawal, John Peters, and
  Juan Caicedo and published on [CaicedoLab/MorphEm](https://huggingface.co/CaicedoLab/MorphEm)
  under the MIT License (the model card's `license: mit` metadata; the
  repository ships no separate license file). Its `vision_transformer.py` is
  copy-pasted from timm's ViT and licensed Apache-2.0 by Meta.
- The embedding graph consumes the checkpoint's `patch_embed`, `cls_token`,
  `pos_embed`, `blocks.*`, and `norm.*` tensors. The checkpoint also carries a
  DINOv2 classifier `head.*`, which is unused for embeddings and is reported
  (never exported) by the conversion script.

## Pinned upstream inputs

The revision is pinned to the commit SHA
`0e8d58787421f83f975634d72420d85c5dfc9c2c` (view at
[upstream](https://huggingface.co/CaicedoLab/MorphEm/tree/0e8d58787421f83f975634d72420d85c5dfc9c2c)),
not to the moving `main` branch.

| File                                             | SHA-256                                                            |
| ------------------------------------------------ | ------------------------------------------------------------------ |
| `config.json` (at the pinned revision)           | `3020662453c3108fde971c710175a4feccbfdd5fae9362b8271bb605baf0908d` |
| `vision_transformer.py` (at the pinned revision) | `b0f876e2962c539a6dfccd71805eeac4fcabdd48f32a0f3382775829feb44416` |
| `model.safetensors` (at the pinned revision)     | `1609131fe5720d3a11ccbb802ef1c0b2cdd1e21e9628f6d2660607d1c4a1431e` |

## Conversion and verification

cp-anywhere ships no MorphEm weights. The pinned ONNX graph is produced by
`scripts/morphem/convert.py` (opset 18, float32 input of shape `(N, 1, 224, 224)` with dynamic batch axis, float32 output of shape `(N, 384)`), which
requires a transformers 4.46.x environment. Callers supply or fetch the pinned
graph and must verify it against this hash before use:

graph sha256: b3aa5f4889a00eacf993bd85931383376edad1d091cd4515d1e0588fc3492881

The script verifies, before any file is published, that the export reproduces
`forward_features(...)["x_norm_clstoken"]` exactly in torch, that every exported
initializer is bit-identical to its checkpoint tensor, and that ONNX Runtime
reproduces the torch embeddings at multiple batch sizes. The JSON parity
fixtures under `crates/cp_anywhere/tests/morphem_fixtures/` record the exact
preprocessing contract (rescale, seeded MT19937 saturation noise, per-image
instance norm, bilinear upscale) so the Rust oracle can replay the graph
without torch. The preprocessing details and tolerances are documented in the
fixture's `settings` block and the script's docstring.
