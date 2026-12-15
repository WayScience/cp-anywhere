# M4 WASM feasibility and browser integration spike

## Result

The Rust core compiles to `wasm32-unknown-unknown` with its default
features, including the `.cppipe` executor. The core does not depend on
Python or browser bindings.
`crates/cp_anywhere_wasm` is a thin `wasm-bindgen` binding (JSON in/out for
small metadata, typed arrays for the numeric payload). The build script
`scripts/wasm/build_package.py` uses wasm-pack and names the npm package
`cp-anywhere`. The Vite example
(`examples/browser-vite`) that runs the module inside a dedicated web
worker.

**Both measurement and segmentation run entirely client-side with
verified parity against the real CellProfiler 4.2.8 oracle.** A real,
reproducible headless-Chromium run (Playwright, not a mock DOM;
`examples/browser-vite/run-browser-check.mjs`) executes the worker
against:

- All **13** declared measurement golden fixtures (2D and 3D) via
  `measure()`, compared by `scripts/parity/compare_wasm.py` --
  **1,560 of 1,560 rows pass** (1,533 exact, 27 within the declared
  float64 tolerance; zero failures). 13 fixtures × 120 rows (119
  features + 1 relationship table) -- the identical row count the
  native build passes (`docs/native.md`), closing M5's "100% ... in
  native Rust, Python, and WASM" gate for the current declared
  manifest.
- All **100** segmentation golden fixtures (`fixtures/segmentation/`)
  via `identifyPrimaryObjects()`, compared by
  `scripts/parity/compare_wasm_segmentation.py` -- **100 of 100 pass**
  exactly on labels and object count (one fixture's scalar threshold
  uses the same documented, narrow, label-safe float32/float64
  tolerance exception as the native/Python build; see
  `tests/segmentation/test_reference_alignment.py`'s
  `_KNOWN_THRESHOLD_MAP_TOLERANCE_GAP`) -- see
  `docs/segmentation-coverage.md`.

The 27 measurement tolerance rows are the same `MeasureImageIntensity`
reduction-order families already seen in the native build
(`docs/native.md`), plus two `Neighbors_AngleBetweenNeighbors_Adjacent`
rows at 1e-14-scale absolute / 1e-16-scale relative error --
consistent with a transcendental-function (`acos`/`atan2`) last-bit
difference between wasm32's and native arm64's libm, not a computation
bug.

```sh
cargo fmt --manifest-path crates/cp_anywhere_wasm/Cargo.toml --check
cargo clippy --manifest-path crates/cp_anywhere_wasm/Cargo.toml --target wasm32-unknown-unknown --all-targets
python scripts/wasm/build_package.py

cd examples/browser-vite
npm install
uv run --frozen python ../../scripts/wasm/export_fixtures.py               # measurement fixtures (gitignored)
uv run --frozen python ../../scripts/wasm/export_segmentation_fixtures.py  # segmentation fixtures (gitignored)
npm run build
npx playwright install chromium   # once
npm run browser-check             # writes browser-results.json
cd ../..
uv run --frozen python scripts/parity/compare_wasm.py
uv run --frozen python scripts/parity/compare_wasm_segmentation.py
```

## Browser demo and npm package

The documentation also includes **Cell profiling in your browser**. It runs
illumination correction, segmentation, and measurements on the same crop as
the Python notebook. To build and serve that page locally from the repository
root:

```sh
python scripts/wasm/build_package.py
uv run --frozen --group docs sphinx-build -W docs/src docs/_build/html
uv run --frozen python scripts/wasm/stage_docs_demo.py docs/_build/html
python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

Open `http://127.0.0.1:8000/browser-demo.html`. The published docs build
includes these assets. It does not fetch the runtime from npm or a CDN.

`examples/browser-vite` is a real Vite project (not a static mockup): its
`src/worker.ts` imports the generated `cp-anywhere` package, fetches
each fixture's raw binary arrays (see below), calls `measure()` and
`identifyPrimaryObjects()`, and posts the results back; `src/main.ts`
drives the worker from the page and renders status in `#status`.
`npm run build` produces a genuine production bundle:

```text
dist/index.html                             0.46 kB
dist/assets/worker-*.js                     ~9.0 kB
dist/assets/cp_anywhere_wasm_bg-*.wasm    377.62 kB  (146.80 kB gzip-equivalent)
dist/assets/index-*.js                      ~2.5 kB
```

`npm run preview` (or `run-browser-check.mjs`'s own tiny static server)
serves this real build; nothing is dev-server-only or dynamically
recompiled per request.

## Segmentation: `identifyPrimaryObjects`

`identifyPrimaryObjects(pixels, rows, cols, mask, config_json)` shares
its exact settings surface with the Python binding
(`cp_anywhere::segmentation::build_config`/`ConfigParams` -- see
`spec/segmentation-modules.md`), so the same `config_json` field names
(`threshold_method`, `unclump_method`, `watershed_method`, ...) work
identically in both bindings, eliminating a second, driftable mapping.
Its result (`SegmentationResult`) is exposed as typed-array/scalar
getters (`labels`, `smallRemovedLabels`, `objectCount`, `threshold`,
`thresholdMap`, `guideThreshold`), not a JSON string: the label arrays
are the same size as the input image, unlike `measure()`'s much smaller
per-object feature output, so JSON-encoding them would be wasteful.
`identifyPrimaryObjectsJson(input)` is a JSON-string overload (pixels as
a plain array) kept for parity with `measureJson`, for debugging/small
inputs without constructing a typed array by hand.

`SegmentationResult` also exposes `preDeclumpForegroundFraction` -- the
same raw pre-declump thresholded-mask area fraction the Python binding
carries (see `docs/segmentation-coverage.md`'s "Threshold degeneracy
diagnostics"). For threshold-only parameter search,
`evaluateThresholds(pixels, rows, cols, mask, configs_json)` evaluates a
JSON array of threshold candidates in one call -- each candidate reports
exactly the threshold and fraction a full segmentation run with that
candidate's threshold settings would report, with no labeling, so no
JSON-encoding concern applies there.

### Raw camera counts

The default `threshold_range` is `(0, 1)`. Raw 16-bit counts are far
above 1, so the threshold gets clamped to 1 and every pixel counts as
foreground. This used to fail with no message. Now:

- `identifyPrimaryObjectsU16(pixels, rows, cols, mask, config_json)` and
  `identifyPrimaryObjectsU8(...)` take typed integer arrays and divide by
  65535 or 255 first. This is what CellProfiler's image loader does. Use
  them for raw camera data. They reject `intensity_scale` in the config,
  because that would scale a second time.
- `config_json` accepts `"intensity_scale": "percentile"` (with
  `intensity_percentile_low` and `intensity_percentile_high`, default 1
  and 99.8) for float counts. It also accepts `"dtype_max"` with
  `intensity_dtype_max`. The default is `"none"`.
- `SegmentationResult.warningsJson` is a JSON array of
  `{code, message, value}`. It is `"[]"` when nothing looks wrong. The
  codes are `pixels_outside_threshold_range`,
  `threshold_clamped_to_range`, `no_background_left` and
  `declump_without_size`. Warnings never change the labels.

### Object size

Put `"size_auto": true` in `config_json` to estimate the object diameter
from the plain-threshold mask. You can also set `typical_diameter_px`,
`typical_diameter_um` (a size in micrometers; it needs `pixel_size_um`) or
`pixel_size_um` (with `nucleus_min_um`, `nucleus_max_um` and
`typical_nucleus_um`). The declump settings are then derived from the
size with CellProfiler's formulas. `SegmentationResult.sizeJson` is a
JSON object with `source`, `typicalDiameterPx`, `estimatedDiameterPx`,
`smoothingFilterSize`, `maximaSuppressionSize` and `minDiameter`, or
`null` when no size was set. `estimateObjectDiameter(mask, rows, cols)`
returns the diameter of a mask, or `undefined` with fewer than three
usable objects. See `docs/segmentation-coverage.md`.

`examples/zarr-onnx-duckdb` demonstrates this chained into a full
Zarr -> segmentation -> measurement -> Parquet pipeline in a real
browser (see `docs/browser-integration.md`) -- this is the shape a
browser-based consumer needing **both** segmentation and feature
extraction from cp-anywhere would use, not a theoretical API surface.

## 3D marker Watershed

`markerWatershed(surface, markers, shape, mask, connectivity, compactness, watershedLine)` takes a flat `Float64Array` surface, `Uint32Array` marker IDs,
and a three-element `Uint32Array` shape in `(z, y, x)` order. Pass
`undefined` or a `Uint8Array` mask, connectivity `1`, `2`, or `3`, a
nonnegative compactness, and a boolean for watershed lines. It returns
flat `Uint32Array` labels on the same grid, suitable for `measure()`.
This is CellProfiler's non-advanced Markers mode; it does not generate
seeds automatically. For basic Distance mode, call
`distanceWatershed(surface, shape, footprint, downsample?, float32?)` with
the same surface and shape types. It finds its own seeds. The optional
`downsample` factor (default 1) applies along Y and X only. Set `float32` to
`true` to match block averaging and Otsu thresholding of a float32 source;
otherwise the direct API uses float64. The `.cppipe` runner uses CellProfiler's
normal image conversion. Use `run_cppipe` for advanced `Shape` or `Intensity`
declumping in either mode. The direct functions only run the initial flood.

## Object crops as table bytes

`exportObjectCrops(requestJson, pixels, labels)` returns one row per object:
its box, area, a crop of the image as JPEG, PNG or TIFF bytes, and its exact
mask. The bytes are the same ones Python and Rust write.

```js
const request = {
  image_id: "well-A01",
  rows: 512, cols: 512,
  format: "png",            // "jpeg" (with "jpeg_quality"), "png" or "tiff"
  channels: [{ name: "DNA", dtype: "uint16" }],   // uint8, uint16, float32, float64
  scopes: [{ name: "Nuclei", ids: [1, 2, 3] }],
};
// pixels: each channel's little-endian bytes, back to back.
// labels: each scope's rows * cols Uint32Array plane, back to back.
const table = wasm.exportObjectCrops(
  JSON.stringify(request), new Uint8Array(dna.buffer), nucleiLabels);
const summary = JSON.parse(table.summaryJson);   // image_column, channels, rows[]
for (let i = 0; i < table.rowCount; i++) {
  const row = summary.rows[i];
  // table.imageBlob(i) and table.maskBlob(i) are Uint8Arrays for BLOB columns.
}
table.free();
```

To store the rows in a DuckDB-Wasm table, insert them as an Arrow table with
`Binary` columns. A prepared statement cannot bind a `Uint8Array` to a BLOB:

```js
import * as arrow from "apache-arrow";
const rows = summary.rows;
const incoming = arrow.tableFromArrays({
  scope: rows.map((r) => r.scope),
  object_id: BigInt64Array.from(rows.map((r) => BigInt(r.object_id))),
  area_pixels: Int32Array.from(rows.map((r) => r.area_pixels)),
  image_png: arrow.vectorFromArray(rows.map((_, i) => table.imageBlob(i)), new arrow.Binary()),
  mask_rle: arrow.vectorFromArray(rows.map((_, i) => table.maskBlob(i)), new arrow.Binary()),
});
await conn.insertArrowTable(incoming, { name: "objects", create: true });
```

I ran this against DuckDB-Wasm 1.29 in Node: the six PNG and mask blobs from
the shared fixture read back byte for byte, in BLOB columns.

`summary.image_column` is `image_jpeg`, `image_png` or `image_tiff`. Each row
in `summary.rows` has `scope`, `object_id`, `row_min`, `row_max`, `col_min`,
`col_max` and `area_pixels`. JPEG needs 1 or 3 channels, and PNG needs integer
types. A bad request throws an error that says why. See
`docs/database-export.md` for what the bytes hold, and
`scripts/wasm/check_object_export.mjs` for a check against the shared fixture.

## Typed-array inputs, output conversion, memory

- **Input:** `measure(shape, image_names, images, object_names, objects, mask, image_id, families)` takes real typed arrays
  (`Uint32Array`/`Float64Array`/`Uint8Array`) across the wasm-bindgen
  boundary — the plan's "typed-array inputs" requirement. `wasm-bindgen`
  copies `&[T]` parameters into wasm linear memory once per call; this is
  the standard, documented cost of that FFI pattern (see
  `crates/cp_anywhere_wasm/src/lib.rs`), not something hidden.
- **Numeric fixture data is fetched as raw binary, not JSON.** The first
  export attempt used plain JSON and failed immediately: `nonfinite`'s
  pixel array contains literal NaN/Infinity, which are not valid JSON
  numbers (`JSON.parse` correctly rejects them). `scripts/wasm/export_fixtures.py`
  now writes small JSON metadata (shape, names, `image_id`) plus
  `.images.f64` / `.objects.u32` / `.mask.u8` raw binary blobs; the worker
  fetches each as an `ArrayBuffer` and constructs a typed-array view
  directly over the bytes, which preserves the exact IEEE754 bit pattern
  and is also the more realistic typed-array transfer path for a browser
  demo.
- **Output conversion:** `measure()` returns one JSON string matching
  `MeasurementResult.to_json()`'s shape exactly (same `{"nonfinite": "NaN"}`-style markers), so the same Python comparator
  (`scripts/parity/compare_cp_measure.py`'s `compare_feature`/
  `compare_relationships`) verifies both the native and the WASM result
  without a second, independently-trusted comparison implementation.
- **Memory:** `WebAssembly.Memory.buffer.byteLength` was 3,538,944 bytes
  (~3.46 MiB) after running all 13 fixtures sequentially in one worker
  instance — a post-hoc read, not a tracked peak (see Known limitations).

## Worker execution and browser compatibility

The module runs inside a dedicated `Worker({ type: "module" })`, loaded via
Vite's `new URL(...)` + `new Worker(...)` pattern, which Vite bundles
correctly (confirmed by the production build above). Testing used real
headless Chromium (Playwright, Chrome for Testing 159.0.8154.6); Firefox
and Safari were not tested in this spike (see Known limitations).
`crossOriginIsolated` / COOP-COEP were not required for this
single-threaded `wasm-bindgen` build.

## Native vs WASM comparison

Both the native build (`docs/native.md`) and this WASM build pass the same
golden fixtures exactly (modulo the same class of float64
reduction/transcendental-order tolerance). Measured per-call timing
(`benchmarks/reports/wasm-baseline.json`, 3 warmups / 10 runs, same four
representative workloads from `spec/benchmark-contract.yaml`):

| Fixture           | WASM median ms (worker round trip) |
| ----------------- | ---------------------------------: |
| touching_gradient |                               0.15 |
| real_cell_cc0     |                               2.85 |
| grid_medium       |                              11.80 |
| grid_large        |                             174.00 |

Each sample times one `measure()` call, which includes the in-WASM
`serde_json::to_string()` encoding of the full 119-column result — a
worker-round-trip cost, not an isolated kernel time. It is **not yet**
comparable to the native/`cp_measure` Python baseline
(`benchmarks/baseline/initial-cp-measure-timing.json`) on an
apples-to-apples kernel-only basis; that isolation, plus a real
cross-target regression gate, is M6's job. `spec/benchmark-contract.yaml`'s
`browser_worker_budget`, `browser_memory_budget`, and
`browser_package_size_budget` are updated from "provisional until M4" to
real first-measured numbers with a documented margin.

## Known limitations

- Only Chromium was tested (via Playwright). Firefox and Safari are
  untested; no WASM feature used here (no SIMD, no threads, no
  SharedArrayBuffer) is Chromium-specific, so cross-browser support is
  expected but not verified in this spike.
- Per-call timing includes JSON-encoding every result; kernel-only timing
  (e.g., via a numeric-only output mode) is left to M6.
- `wasm_linear_memory_bytes_after_run` is a single post-run read, not a
  tracked peak across the run.
- This spike did not test a `crossOriginIsolated`/threaded build; the
  current build is intentionally single-threaded, matching the plan's
  "test... browser compatibility" bar without requiring COOP/COEP
  deployment headers.
