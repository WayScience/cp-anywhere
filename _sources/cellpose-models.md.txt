# Cellpose models and your own models

cp-anywhere can run the Cellpose `nuclei` model that ships with it, and any
compatible Cellpose model you bring yourself. A model you bring is registered
from two files, a JSON manifest and an ONNX network. You do not need a new
cp-anywhere release, PyTorch or Cellpose to run it. The same code runs in
Python, Rust and the browser, and gives the same labels.

This is the first step of the plan in the Cellpose extension specification. It
adds the registry, your own models and a second input channel. It does not yet
add the `cyto3` model to the package, the other official models, the
transformer models, automatic selection in AutoSegment, or other model families.
See [what is not done yet](#what-is-not-done-yet).

You need a native build with the `cellpose-model` feature:

```bash
maturin develop --release --features cellpose-model
```

## Run the bundled model

```python
import numpy as np
import cp_anywhere as cp

registry = cp.models.ModelRegistry()
nuclei = registry.register_builtin_nuclei()
print(nuclei.identity)
# nuclei@sha256:a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0

image = np.load("fixtures/real/real_bbbc007/DNA.npy").astype(np.float32)
result = registry.segment(image, nuclei, diameter=17)
print(result.object_count, result.labels.shape, result.labels.dtype)
# 8 (128, 128) uint32
```

`result.effective` lists what the run used: the model and its digest, the
diameter, the thresholds, how the two channels were filled, and the image shape.
Save it with your results.

## Bring your own model

1. **Get weights you trust.** A Cellpose 2.x or 3.x two-channel network, such as
   one you fine-tuned. Only convert weights from a source you trust.

1. **Convert them once, offline.** The converter needs Cellpose 3.1.1.1 and
   PyTorch. cp-anywhere does not.

   ```bash
   uv venv --python 3.11 /tmp/cellpose-ref
   uv pip install --python /tmp/cellpose-ref/bin/python \
       'torch==2.8.0' 'cellpose==3.1.1.1' 'onnx==1.17.0' onnxruntime numpy
   /tmp/cellpose-ref/bin/python scripts/cellpose/export_model.py \
       --workdir /tmp/cellpose-work --out-dir my-model \
       --checkpoint models/CP_20220729_LC2nuclei --trusted \
       --id mylab/ao-nuclei --trained-with 2.2.3 --target nuclei \
       --secondary unused --diameter 60 --source "internal: AO live cells"
   ```

   This writes `my-model/model.onnx`, `my-model/model.json` and an export
   report with the head parity it measured. `--trained-with` is the Cellpose
   version that trained the checkpoint and must be 2.x or 3.x. The `diam_mean`
   comes from the loaded model, not from a guess. For an official model use
   `--official cyto3` instead of `--checkpoint`.

1. **Register it.** Give the path to `model.json`. The files it names are read
   from that folder and nowhere else.

   ```python
   info = registry.register("my-model/model.json")
   print(info.identity)  # mylab/ao-nuclei@sha256:...
   ```

1. **Check it on labels you trust.**

   ```python
   report = registry.check_reference(image, trusted_labels, info, diameter=60)
   print(report["exact"], report["mismatched_pixels"], report["foreground_iou"])
   ```

1. **Segment, and keep the identity.** Save `info.identity` and
   `result.effective` with your results. To replay a run later, register the
   same files again. cp-anywhere will not download or swap in another model.

A model with a nuclear anchor takes it as the second plane:

```python
result = registry.segment(cells, info, secondary=nuclei_plane, diameter=30)
```

## What registration checks

Registration checks, in this order, before anything runs:

- the manifest is strict JSON with every required setting. Unknown fields,
  missing settings and unsupported values are errors, never defaults;
- the model id is `namespace/name`, is not a built-in id such as `nuclei` or
  `cyto3`, and does not use a namespace that belongs to cp-anywhere;
- the artifact is the declared size and has the declared SHA-256;
- the graph uses only standard ONNX operators, keeps its weights inside the file,
  has a float32 `(batch, 2, height, width)` input with dynamic batch and spatial
  axes, and has the named flows output with three channels;
- the network runs on a small probe tile and returns finite flows.

That is structural and runtime validation. **It says nothing about how well the
model segments your images.** Use `check_reference` on labels you trust. A hash
shows which file you have. It does not show the file is safe or correct.

A model id and digest name one model. Two models may share a display name. One
id may hold two networks (for example after you retrain it); then you must give
the digest, and an id alone is refused as ambiguous. Registering the same model
twice returns the first entry. The same id and network with a different manifest
is a conflict.

## The manifest

`export_model.py` writes this file. Edit it only if you know what a field does.

```json
{
  "schema_version": 1,
  "id": "mylab/ao-nuclei",
  "display_name": "AO nuclei (live MCF-7)",
  "adapter": {"name": "cellpose-cpnet", "version": 1},
  "upstream": {"framework": "cellpose", "version": "2.2.3", "checkpoint": "CP_20220729_LC2nuclei"},
  "provenance": {"origin": "user_supplied", "source": "internal: AO live cells"},
  "target": "nuclei",
  "channels": {"count": 2, "secondary": "unused"},
  "network": {
    "artifact": "network",
    "input": {"layout": "NCHW", "dtype": "float32", "channels": 2},
    "outputs": {"flows": "flows", "style": "style",
                "flow_components": ["flow_y", "flow_x", "cell_probability"]}
  },
  "preprocessing": {"normalize": "percentile_1_99"},
  "tile": {"size": 224, "overlap": 0.1},
  "defaults": {"diam_mean": 30.0, "diameter": 60.0, "cellprob_threshold": 0.0,
               "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4, "niter": null},
  "artifacts": {"network": {"file": "model.onnx", "sha256": "…", "size": 26486794}}
}
```

| Field                | Meaning                                                                                                                                                                                                                            |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`                 | `namespace/name`. Lowercase letters, digits, `.`, `_` and `-`.                                                                                                                                                                     |
| `provenance.origin`  | `third_party` or `user_supplied`. `official` is only for models cp-anywhere ships. This says who made the weights. It is not a claim that the model works well.                                                                    |
| `target`             | What the model segments, such as `nuclei` or `cells`. A request for another target is refused.                                                                                                                                     |
| `channels.secondary` | `unused` (always zero, like `nuclei`), `optional` (a nuclear anchor, zero when left out) or `required`.                                                                                                                            |
| `defaults`           | `diam_mean`, `cellprob_threshold`, `flow_threshold` (`null` switches the flow check off), `min_size` and `max_size_fraction` must be present. `diameter` is the model's own default; leave it out and every request must give one. |
| `artifacts`          | The file name is for people. The bytes are matched by the key `network` and checked against `sha256` and `size`.                                                                                                                   |
| `conversion`         | Optional. How the file was made: `tool`, `tool_version`, `onnx_opset`, `source_sha256` (the checkpoint) and `environment` (tool versions). `onnx_opset` must match the graph or the model is refused. `export_model.py` writes it. |

## Settings and the effective record

Any setting you leave out comes from the manifest. `flow_threshold=None` turns
the flow check off. `diameter` is in pixels. Every run returns the settings it
used (`ModelSegmentation.effective`):

```python
result = registry.segment(image, nuclei, diameter=34, flow_threshold=None)
result.effective["rescale"]  # 0.5, which is diam_mean / diameter
result.effective["niter"]  # 400
result.effective["channels"]  # {'primary': 'image', 'secondary': 'zero_filled'}
```

## Errors

Every error starts with a stable code in brackets, in all three languages. In
Python it is `ModelError.code`.

| Code                       | Meaning                                                                 |
| -------------------------- | ----------------------------------------------------------------------- |
| `invalid_manifest`         | The manifest is not valid or is missing something.                      |
| `reserved_id`              | The id is a built-in id, or in a namespace that belongs to cp-anywhere. |
| `unknown_model`            | No registered model matches the id and digest.                          |
| `ambiguous_model`          | The id holds several networks. Give the digest.                         |
| `conflict`                 | The id and network are registered with a different manifest.            |
| `missing_artifact`         | A declared file was not supplied.                                       |
| `digest_mismatch`          | The file is not the declared size or SHA-256.                           |
| `unsupported_architecture` | A network or family this build does not run.                            |
| `unsupported_option`       | A setting this build does not support, or a wrong target.               |
| `invalid_channels`         | The second plane does not fit the model's channel rules.                |
| `invalid_parameter`        | A bad diameter, threshold, size or unknown setting.                     |
| `invalid_input`            | A bad image: empty, not finite, wrong size.                             |
| `resource_limit`           | A size or count limit was reached.                                      |
| `runtime`                  | The network or decode failed while running.                             |

A constant image is a valid, empty result with `object_count == 0`. It is not an
error. A bad input is never returned as an empty result.

## Limits

A registry holds up to 32 models. A manifest may be up to 1 MiB, a network up to
512 MiB with up to 20,000 graph nodes, and an image up to 16,777,216 pixels.
Change them with `ModelRegistry(max_models=…, max_pixels=…, max_artifact_bytes=…)`.
Cancellation is not available yet. The limits are the only bound on a run. A
registry runs one segmentation at a time: calls from several threads wait for
each other.

## Rust

```rust
use cp_anywhere::model_registry::{ModelRegistry, SegmentSettings};

let onnx = std::fs::read("src/cp_anywhere/data/cellpose/nucleitorch_0.onnx")?;
let mut registry = ModelRegistry::new();
let nuclei = registry.register_builtin_nuclei(&onnx)?;
let settings = SegmentSettings::from_json(r#"{"model": "nuclei", "diameter": 17}"#)?;
let result = registry.segment(&settings, &image, None, rows, cols)?;
println!("{} objects from {}", result.object_count, nuclei.identity);
```

Your own model: `registry.register(manifest_json, &[("network", network_bytes)])`.
Pass the second plane as `Some(&plane)` to `segment`. Build with
`--features cellpose-model`.

## In the browser

The browser gives your code the bytes of files the user picked. The page never
fetches a model and never uploads one. Run inference in a Web Worker so the page
stays responsive. The page below stages the picked files, registers them and
segments:

```js
// worker.js
import init, * as wasm from './cp_anywhere.js';
await init();
const registry = new wasm.ModelRegistry(0, 0, 0); // 0 keeps each default limit
onmessage = ({ data }) => {
  try {
    if (data.op === 'register') {
      registry.stageArtifact('network', new Uint8Array(data.network)); // bytes from a file input
      postMessage({ info: JSON.parse(registry.register(data.manifest)) });
    } else {
      const result = registry.segment(JSON.stringify(data.settings), data.image, data.secondary, data.rows, data.cols);
      postMessage({ labels: result.labels, objects: result.objectCount, effective: JSON.parse(result.effective) });
      result.free();
    }
  } catch (error) {
    postMessage({ error: String(error) }); // starts with [code]
  }
};
```

`registry.registerBuiltinNuclei(onnxBytes)` registers the bundled model from its
pinned bytes. Staged bytes are released after every `register`, whether or not it
succeeded.

## What was verified

Everything below ran against the real Cellpose 3.1.1.1 on CPU with PyTorch 2.8.0.

- **`nuclei`, through the registry.** On the four existing probes, a registered
  copy gives the same labels as the original `cellpose_segment` path, pixel for
  pixel. The two probes without a rescale or flow-check removal also match real
  Cellpose exactly. The other two stay within the bounds the Cellpose notice
  already documents.
- **A second input plane.** Two cases, with Actin as the second plane and with
  the planes swapped, match real Cellpose masks pixel for pixel. `nuclei` was
  trained with an empty second plane, so this checks that the plane reaches the
  network the way Cellpose feeds it. It does not show good segmentation.
- **A model the build never saw.** The official `cyto3` weights were converted
  with `export_model.py` (head difference from PyTorch at most 1.9e-5 for flows
  and 6e-8 for style). They are not in the package. Registered from files, they
  reproduce real Cellpose masks pixel for pixel on a two-channel case (10 cells)
  and a one-channel case (11 cells) of BBBC007, in Rust, in Python, in Node
  WebAssembly and in real Chrome. Run it yourself with
  `CELLPOSE_BYOM_DIR=<exported folder>`; see `tests/test_models.py`.
- **Refusals.** 29 refused manifests and 15 refused requests give the same code in
  Rust, Python and WebAssembly. They come from one file written by hand,
  `crates/cp_anywhere/tests/fixtures/models/registry_cases.json`.
- **Browser.** In Chrome the page registers files chosen with a file input, runs
  in a worker, keeps working with the network switched off, and requests nothing
  but its own files. The slowest gap in the page's timer while segmenting was
  96 ms.

These are checks on a handful of small fields. They show the code agrees with
Cellpose. They do not show that any model is good for your images.

## What is not done yet

From the specification, in its own order:

- the `cyto3` model in the package, whole-cell plans that match nuclei to cells
  and derive cytoplasm, and the other official CPnet models (phases 1 and 2);
- model and target choices in AutoSegment, saved plans that record a model
  identity, and `.cppipe` export for `RunCellpose` (phase 4);
- the instance-label adapter and other model families (phase 5);
- Cellpose 4 transformer models (phase 6).

Also not supported: Cellpose 4 networks, custom ONNX operators, external weight
files, static input shapes, normalization other than the 1st and 99th percentile
default, tile settings other than 224 with 0.1 overlap, automatic diameter
estimation, flow and probability maps as output, test-time augmentation, 3D, and
cancellation. These are refused with a code, not approximated.

The official models were trained on data that includes some licensed CC-BY-NC.
Read `src/cp_anywhere/data/cellpose/NOTICE.md` before using them in a setting
where that matters. cp-anywhere does not certify the accuracy or the license of
a model you bring.
