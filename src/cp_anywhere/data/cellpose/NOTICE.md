# Cellpose `nuclei` CPnet (ONNX)

## Source and licenses

- **Model:** The bundled `nucleitorch_0.onnx` is converted from the
  classical Cellpose CPnet nuclei weights (`nucleitorch_0`) as hosted by
  the maintainers at <https://www.cellpose.org/models/nucleitorch_0>.
  The Cellpose source is BSD-3-Clause (HHMI copyright; `cellpose`
  v3.1.1.1); the HuggingFace-hosted Cellpose model repos also declare
  `license: bsd-3-clause`.
- **Code:** The Rust port mirrors the pinned Cellpose decode path —
  `models.CellposeModel.eval` (2D single-image path: `convert_image`,
  `normalize_img` percentile normalization, `core.run_net` tiling/
  taper-averaging, `dynamics.follow_flows` (interp), `get_masks_torch`,
  `remove_bad_flow_masks`/`metrics.flow_error` (`masks_to_flows_cpu`
  reconstruction), `utils.fill_holes_and_remove_small_masks`) at the
  v3.1.1.1 pin; the port follows the same BSD-3-Clause upstream license.
- **Training data caveat:** the Cellpose maintainers state that Cellpose
  models are trained on data licensed under CC-BY-NC (see the
  `cellpose` release notes and the upstream licensing discussion,
  MouseLand/cellpose#192). The maintainers redistribute the model
  weights themselves under BSD-3-Clause; users remain responsible for
  using the model in accordance with the upstream statement and any
  applicable dataset licenses. If commercial use of the model is a
  requirement for your pipeline, verify the current upstream position
  before relying on this integration.

## Conversion notes

The converter (`scripts/cellpose/convert.py`) handles two upstream
quirks, both recorded in `tests/cellpose_fixtures/details.json`:

1. `make_style` uses `avg_pool2d(kernel_size=x.shape[2:])`, a dynamic
   kernel that ONNX cannot trace. The bundled graph uses a global
   adaptive average pool instead — the closest same-operation
   formulation (worst style deviation ~1.5e-7, worst flow deviation
   ~2.9e-5 on random probes). The decode's label parity against the
   real pinned Cellpose oracle is the gate that matters, not head
   bit-parity.
1. The legacy `torch.onnx.export` flips every module back to training
   mode (all BatchNorm flags `True`); the converter exports with
   `TrainingMode.EVAL` and restores eval mode immediately.

`net.diam_mean` stored inside these weights is 30.0 (the generic
default); Cellpose inference uses the model-level `diam_mean = 17.0`
(the built-in 'nuclei' convention) for rescaling, which is what
cp-anywhere pins. The bundled graph keeps dynamic spatial axes: the real
pipeline always feeds the network `min(224, padded_size)` tiles.

| Artifact                             | SHA-256                                                            |
| ------------------------------------ | ------------------------------------------------------------------ |
| `nucleitorch_0` (upstream torch zip) | `89ca45e4a45048d5010d29621466b1274b91b3dcb9714dce9f9e90a9a8671303` |
| `nucleitorch_0.onnx` (bundled)       | see `tests/cellpose_fixtures/details.json` (`onnx_sha256`)         |

## Verification

`crates/cp_anywhere/tests/cellpose_fixtures/` holds the four oracle
probes (synthetic twin blobs, real BBBC007 DNA, a tiled 256×256 variant
exercising multi-tile runs and flow-QC removal, and a 34-pixel-diameter
variant exercising the size-model rescale path) whose masks come from
the real pinned Cellpose 3.1.1.1 eval.

Parity gates are per-probe because two runtime-noise sources exist,
documented like the repo's single adaptive-threshold fixture exception:

1. The `d34` probe resizes (diameter != diam_mean): cv2's INTER_LINEAR
   uses fixed-point quantized coefficients whose exact rounding is
   implementation-dispatched, so the native bilinear differs by
   ~3e-5 per flow value; one borderline dynamics pixel may flip
   (bounded at 8 pixels).
1. The tract-vs-torch head difference (~1e-4 per flow value) is
   amplified by the 200-400 Euler dynamics iterations, which can flip a
   mask whose oracle flow error sits near the 0.4 `flow_threshold`
   (the tiled probe's oracle label 4 sits at 0.3744). For probes whose
   recorded oracle stages show flow-QC removals, the parity gate
   requires: object count within ±1 and mismatched pixels under 5%
   (measured 4.5% on the tiled fixture); every other probe must match
   label-exactly.

`scripts/cellpose/convert.py --verify-only` re-runs the head parity.

## Models you bring

`cp_anywhere.models` (and the Rust and WebAssembly registry behind it) runs
other Cellpose CPnet networks from a manifest and an ONNX file. The bundled
`nucleitorch_0.onnx` above is the only model shipped. A model you register keeps
its own license and terms. cp-anywhere does not check or certify the license, the
training data or the accuracy of a model you bring, and a SHA-256 shows which
file you have, not that it is safe or correct. Record the source and terms in the
manifest (`provenance`).

`scripts/cellpose/export_model.py` converts a trusted checkpoint (the same
export as `convert.py`, with the same style-pooling adjustment recorded in the
manifest's `known_deviations`). The official `cyto3` weights were converted with
it to test the registry against a model this build does not contain; their
SHA-256 (`2dc3087a8abd7da46d1ab0ddd5824639933cc3ff63b382af3fa1939a392db93c`) is
pinned in the script. The converted file is not distributed with cp-anywhere.
The same training-data caveat as for `nuclei` applies to `cyto3`.
