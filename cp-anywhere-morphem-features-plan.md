# MorphEm feature family plan

Goal: an optional MorphEm embedder for cp-anywhere with three-runtime
parity, gated so nothing downloads a model unless the caller asks for it.

## What it measures

MorphEm (`CaicedoLab/MorphEm`, ViT-Small "Bag of Channels" DINO model,
revision `0e8d58787421f83f975634d72420d85c5dfc9c2c`) embeds ONE channel at
a time into a 384-dim CLS-token vector. For every object in a compartment
the kernel extracts one square nucleocentric/object crop per channel,
runs the model card's transform stack (uniform noise on saturated pixels,
per-image instance norm, bilinear antialias resize to 224x224), and feeds
each crop to the graph once. Result: `384 x n_channels` features per
object, named channel-last
(`MorphEm_Feature000_DNA` ... `MorphEm_Feature383_Actin`, see
morphem-featurization rule 9), aligned to `object_ids` like any other
object feature family, stored in the existing `MeasurementResult` tables.
Compact storage is already built in: to_parquet(mode="array") packs one
scope's columns into a fixed-size-list `features` column whose Parquet
schema metadata carries the ordered feature names, so a whole 5-channel
embedding reads back as one (n_objects, 1920) dense array.

## Cross-runtime parity (not a named exception)

One numeric kernel in Rust
(`crates/cp_anywhere/src/segmentation/morphem_model.rs`) behind the
opt-in `morphem-model` cargo feature:

- crop extraction, saturation handling, instance norm, resize, and seeded
  noise are plain Rust on the shared array conventions;
- inference is tract-onnx against one self-contained ONNX graph
  (opset 18, weights inlined), exactly like `stardist-model` et al.;
- Python reaches it through `cp_anywhere._native` (pyo3, feature-gated
  module in `crates/cp_anywhere_python`), the same `_require_...`
  raise-don't-fallback pattern AutoSegment uses;
- WASM reaches it through `cp_anywhere_wasm`'s `pretrained` feature
  (tract already runs the pretrained AutoSegment pipelines in the
  browser); the package ships no weights -- callers pass the pinned .onnx
  bytes, like every other pretrained pipeline there.

No torch, no onnxruntime in any runtime dependency. torch appears only
inside the one-off export/oracle script in its own scratch venv.

## Model acquisition (nothing downloads unless asked)

- `scripts/morphem/convert.py`: one-off exporter/oracle in a disposable
  venv (torch + transformers 4.46.3 + safetensors + onnx + onnxruntime).
  Downloads the pinned revision's config.json, vision_transformer.py and
  model.safetensors, verifies the hand-written wrapper against
  `forward_features` (max abs diff \<= 1e-5), exports one self-contained
  .onnx (external .onnx.data inlined), verifies with onnxruntime, and
  writes parity fixtures (crop inputs -> 384-dim embeddings) plus the
  SHA-256 pins recorded in `src/cp_anywhere/data/morphem/NOTICE.md`.
- Weights are NOT committed to the repo and NOT vendored in wheels
  (175 MB safetensors / ~86 MB ONNX).
- Python: `measure_morphem(images, objects, model=...)` requires an
  explicit model path (or bytes) and never downloads. A companion
  `fetch_morphem_model(destination=None)` helper downloads the pinned
  graph ONCE into a cache directory, verifies its SHA-256 against the
  NOTICE pin, and returns the path. measure_morphem with
  `model=None` looks in the default cache location and raises a precise
  instruction when it is absent rather than downloading.

## Transforms and the noise PRNG (parity contract)

Verbatim from the model card (validated in ReRx-pr18-comparison's
spike): `SaturationNoiseInjector` (pixels equal to 255 are zeroed then
filled with uniform [200, 255] noise), `PerImageNormalize`
(InstanceNorm2d(1, affine=False, track_running_stats=False, eps=1e-7)),
`v2.Resize((224, 224), antialias=True)` -- applied PER CROP, never to a
stacked batch (model card bug; morphem-featurization rule 3).

The card's noise uses torch's internal RNG, which no other runtime has.
cp-anywhere seeds its uniform noise with an explicit, caller-controlled
integer through a portable PRNG (mt19937.rs already in the core) and
documents the divergence from torch's exact noise stream. The oracle
in scripts/morphem/convert.py reproduces THE SAME portable PRNG in
torch, so native, WASM, and the oracle fixtures stay bit-exact with each
other and with the pinned graph. 8-bit semantics: 16-bit inputs are
rescaled so camera-saturated pixels map to exactly 255 and everything
else to [0, 254] (never whole-image percentile clipping; instance norm
absorbs the linear scale).

Crop geometry reuses the shared object-crop conventions (square crops,
size parameter default 96, zero padding at image borders, empty-slice
guarded), and crowding metadata follows morphem-featurization rule 6.

## Verification

- `cargo test --features morphem-model`: fixtures from the oracle
  (crop bytes -> embeddings), plus pure-Rust unit oracles for the
  transform stack.
- `tests/test_morphem.py`: pytest.importorskip-style opt-in like the
  other model families; runs in the dedicated CI job against the same
  fixtures through the native path, asserting MeasurementResult shape,
  fixed-size array round-trips, and gate raising without a model.
- WASM check script comparing wasm output to the same fixture.
- `--no-default-features` build stays green (feature is truly optional).

## CI

`poe test-morphem` (cargo tests --features morphem-model, maturin
develop --features morphem-model, native-symbol smoke check, opt-in
pytest files) and a dedicated `morphem_native_check` GitHub Actions job
(3.11, ubuntu) mirroring stardist/instanseg/cellpose/splinedist.
