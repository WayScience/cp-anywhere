# cp-anywhere

<img src="https://raw.githubusercontent.com/wayscience/cp-anywhere/main/docs/src/_static/cp-anywhere.png" alt="cp-anywhere logo" width="300">

CellProfiler-compatible cell profiling in Python and the browser, powered by Rust.
Correct illumination, segment images, measure cell features, and export analysis-ready tables.

cp-anywhere turns microscopy images into per-cell feature tables without requiring
the CellProfiler desktop application. Use image files or NumPy arrays in Python,
work with pandas tables, or run the shared measurement engine in a browser through
WebAssembly. See the [compatibility guide](https://github.com/wayscience/cp-anywhere/blob/main/spec/compatibility.md) for supported modules and settings.

## Usage

To run from this repository, install Rust and uv, then run `uv sync --frozen`.
Run the Python examples with `uv run python` or in the repository's virtual environment.

For a hands-on tour, read
[Cell Profiling Anywhere](https://wayscience.github.io/cp-anywhere/cell-profiling-anywhere.html)
or open the [source notebook](https://github.com/wayscience/cp-anywhere/blob/main/docs/src/cell-profiling-anywhere.ipynb).
The notebook follows a complete Python workflow: illumination correction,
segmentation, measurements, plots, and image/table exports.
Run `uv sync --frozen --group docs` first, then select the repository's `.venv`
Python interpreter in your notebook editor.

The simplest way to call cp-anywhere is `measure_files`, which accepts
TIFF/OME-TIFF, PNG, or saved NumPy array file paths directly (or
already-loaded arrays) and returns a tidy `pandas.DataFrame`:

```python
import cp_anywhere

frame = cp_anywhere.measure_files(
    images={"DNA": "dna.tif", "Actin": "actin.tif"},
    objects={"Cells": "cells.tif", "Nuclei": "nuclei.tif"},
)
```

A single image/object-set pair can skip the dict form entirely:

```python
frame = cp_anywhere.measure_files("dna.tif", "cells.tif")
```

The same file formats work from the command line:

```sh
uv run cp-anywhere \
  --image DNA=dna.tif --image Actin=actin.tif \
  --objects Cells=cells.tif --objects Nuclei=nuclei.tif \
  --output result.json
```

`--output` also accepts `.csv` or `.arrow` (Arrow IPC/Feather, covering
every feature value as one long-form table, with NaN/Infinity kept as
real floats instead of JSON's string markers). `measure_files`'s
DataFrame can be written the same way with `frame.to_feather("result.arrow")`.

For arrays already in memory, `cp_anywhere.measure(...)` is the lower-level
entry point that returns a `MeasurementResult` instead of a `DataFrame`;
it has matching `to_json`/`to_csv`/`to_arrow` methods
(see the [Python API reference](https://wayscience.github.io/cp-anywhere/python-api.html)).

### Optional feature families

Two optional Python packages add feature families. Neither is a
CellProfiler module, and both are Python-only (no Rust core or browser
port). Install them as extras:

```sh
pip install "cp-anywhere[zedprofiler]"  # 3D z-stack features
pip install "cp-anywhere[dogscope]"     # whole-image DoG quality features
```

`measure_volumetric` extracts ZedProfiler's 3D features for objects in a
z-stack and returns the same `MeasurementResult` type, so the columns
store in the same SQLite/DuckDB/Parquet tables as every other family:

```python
result = cp_anywhere.measure_volumetric(
    {"DNA": dna_stack},  # (z, y, x) arrays
    {"Cells": cell_labels_3d},
    spacing=(1.0, 0.4, 0.4),
    image_id="PLATE01_A01_f1",
)
result.to_sqlite("field.sqlite")
```

`measure_dog` runs DoGScope's difference-of-Gaussians blob detector over
each 2D channel and returns whole-image quality columns in the
`"Image"` scope, ready to merge into an existing result:

```python
dog = cp_anywhere.measure_dog({"DNA": dna_image})
result.features.setdefault("Image", {}).update(dog.features["Image"])
```

Without the extras installed, both functions raise an `ImportError` that
names the missing extra.

SAM-Med3D token embeddings are a fourth optional family, also not an
extra: the native kernel is behind the opt-in `sammed3d-model` Cargo
feature, and the pinned `sam_med3d_turbo` graph (`uni-medical/SAM-Med3D`,
Apache-2.0) comes to `measure_sammed3d` from your own path or
`cp_anywhere.fetch_sammed3d_model(url, sha256)` (SHA-256 verified,
never auto-downloaded). Per object it prompts the graph with one
foreground point at the object's centroid and returns the decoder's five
output-token embeddings plus its four IoU logits, named
`SAM3D_FeatureNNNN_<Channel>` and `SAM3D_IoULogit{i}_<Channel>`, stored
like any other family:

```python
result = cp_anywhere.measure_sammed3d(
    {"DNA": dna_stack},  # (z, y, x) arrays on the camera's 16-bit scale
    {"Nuclei": nuclei_labels_3d},
    crop_size=96,
    seed=7,
    image_id="PLATE01_A01_f1",
)
result.to_sqlite("field.sqlite")
```

Crops are upstream-faithful: a clipped, zero-padded cube around each
centroid (never resized, so `crop_size` is capped at the graph's 128
cube), the 8-bit rescale with seeded noise on saturated voxels, and
SAM-Med3D's own `(x - 123.675) / 58.395` normalization. Rebuild the
extension with `maturin develop --features sammed3d-model` in a
checkout; the pinned graph provenance lives in
`src/cp_anywhere/data/sammed3d/NOTICE.md`.

### Single-cell report

`build_single_cell_report` turns measurements, images and labels into a static
folder you open in a browser or publish on GitHub Pages: a plot of every
object with hover previews, channel mixing, outlines and the settings used.
The plot is a UMAP by default. Its projection runs in Rust code that Python,
Rust and WebAssembly share (`project_features`); the report builder itself is
Python only.
See the [single-cell report guide](https://wayscience.github.io/cp-anywhere/single-cell-report.html).

### Cellpose models and your own models

Register the bundled Cellpose `nuclei` model, or a compatible model you bring
as a JSON manifest and an ONNX file, then segment with it. The registry runs in
the same Rust code in Python, Rust and the browser, and needs no PyTorch or
Cellpose. It needs a build with the `cellpose-model` feature.
See the [Cellpose models guide](https://wayscience.github.io/cp-anywhere/cellpose-models.html).

```python
import cp_anywhere as cp

registry = cp.models.ModelRegistry()
info = registry.register(
    "my-model/model.json"
)  # made by scripts/cellpose/export_model.py
labels = registry.segment(image, info, diameter=60).labels
```

### Adaptive particle storage

Use `encode_apr` and `decode_apr` for optional adaptive storage of `uint16`
planes and z-stacks. Rust, Python, and WebAssembly read and write the same
CPA-APR bytes. See the [APR guide](https://wayscience.github.io/cp-anywhere/apr.html)
for examples, particle-based segmentation, and storage trade-offs.

### Warehouse export

Results export to a plain-Parquet warehouse (the specification is vendored
in-repo at `spec/warehouse-spec.md` with its upstream revision, so the rules we
abide by are versioned here and can evolve explicitly): namespace-qualified directories (`profiles.image_profiles`,
`profiles.cells_profiles`, optionally the joined
`profiles.joined_profiles`), MorphEm wide embeddings under
`embeddings.*`, and a spec-conforming `warehouse_manifest.json`
(`warehouse_spec_version`, per-table `role`/`format`/`join_keys`/
`columns`/row counts, published last so readers never see a manifest
for a partial warehouse):

```python
cp_anywhere.write_warehouse(
    "warehouse_root",
    result,
    embeddings=embeddings,  # optional MorphemEmbeddings
    joined=True,  # also write profiles.joined_profiles
    extra_tables=[
        cp_anywhere.WarehouseTable(
            name="quality_control.blur_flags",  # any namespace.* table
            data=[{"image_id": "...", "passed": True}],
            partition_by=("plate",),  # optional: plate=<value>/ directories
        )
    ],
    run_id="pilot-2026-12",  # optional provenance in the manifest
    git_commit="493e865",
)
cp_anywhere.validate_warehouse("warehouse_root")
```

A partitioned table keeps Hive-style directories such as
`experiment=HRCE-1/plate=25/part-0.parquet`, so DuckDB and PyArrow read it
without cp-anywhere. Before the manifest is written, every table is read back
and checked, and only then is `validation_status: "pass"` recorded.

`validate_warehouse` checks the manifest's required fields, the role
vocabulary, that every declared file matches the manifest's `columns`, and that
row counts agree; `read_warehouse_table(root, "profiles.cells_profiles")`
reads a table back, with any partition values as columns.

MorphEm embeddings are a third optional family, but they are not an
extra: the native kernel is behind the opt-in `morphem-model` Cargo
feature (never downloaded or shipped unless you ask), and the pinned
MorphEm graph comes to `measure_morphem` from your own path or the
verified `fetch_morphem_model` helper. One 384-dim vector per channel
per object, stored like every other family (`to_parquet` with
`mode="array"` reads the whole embedding back as one dense array). The
same kernel runs in the browser, so native, WASM, Python, and the
pinned oracle fixtures agree:

```python
result = cp_anywhere.measure_morphem(
    {"DNA": dna_16bit},  # camera-scale pixels; 65535 means saturated
    {"Nuclei": nuclei_labels},
    model="morphem-vit-s.onnx",
    image_id="PLATE01_A01_f1",
)
```

Without the feature, `measure_morphem` raises an `ImportError` naming
the rebuild command; without a graph, a `ValueError` naming the pinned
files.

For a wide shape, pass `wide=True`: the result carries one embedding
column per channel (a fixed-size 384-vector per object) and
`.to_parquet(dataset)` writes `Per_<scope>_<image_id>` files whose rows
join to the measurement tables on `image_id` + `object_id`;
`read_morphem_embeddings` reads them back. The default stays the
per-dimension columns above.

### Segmentation

`cp_anywhere.identify_primary_objects(...)` segments a 2D grayscale image
into labeled objects. You can pass those labels directly to `measure`.
See [segmentation coverage](https://github.com/wayscience/cp-anywhere/blob/main/spec/segmentation-modules.md) for supported settings.

```python
seg = cp_anywhere.identify_primary_objects(dna_image, threshold="otsu")
result = cp_anywhere.measure({"DNA": dna_image}, {"Nuclei": seg.labels})
```

The [segmentation tests](https://github.com/wayscience/cp-anywhere/tree/main/tests/segmentation) compare labels with CellProfiler 4.2.8 on synthetic and real microscopy fixtures.

#### Preview segmented objects

Use `preview_segmentation` to draw object outlines on the input image or show
the objects as filled colors. The preview does not change the image or labels.

```python
overlay = cp_anywhere.preview_segmentation(seg.labels, dna_image)
colored = cp_anywhere.preview_segmentation(seg.labels, mode="labels")

cp_anywhere.save_array(overlay, "segmentation-preview.png", bit_depth="No conversion")
```

To inspect the overlay in a notebook, use `plt.imshow(overlay)` with Matplotlib.

### Run a pipeline on multiple fields

Pass a supported CellProfiler pipeline and a mapping from image IDs to named
channels. The channel names must match the pipeline. Paths and NumPy arrays both work.

```python
image_sets = {
    "A01-site1": {"DNA": "a01_s1_dna.tif", "Stain": "a01_s1_actin.tif"},
    "A01-site2": {"DNA": "a01_s2_dna.tif", "Stain": "a01_s2_actin.tif"},
}
for field in cp_anywhere.run_batch("pipeline.cppipe", image_sets, workers=2):
    if field.measurements is not None:
        field.measurements.to_parquet(f"{field.image_id}.parquet")
```

Omit `workers` for serial execution. With more than one worker, `backend="thread"`
is the default. Use `backend="process"` in a Python script under an
`if __name__ == "__main__":` guard. Results arrive in input order and retain
their image IDs. For custom workflows, use `load_pipeline(...).run(...)` on a
single field or call the individual functions. See the
[batch experiment](https://github.com/wayscience/cp-anywhere/blob/main/docs/batch.md)
and the [pipeline import limits](https://github.com/wayscience/cp-anywhere/blob/main/spec/cppipe-compatibility.md).

The package is named `cp-anywhere` on PyPI, crates.io, and npm. The Rust
library uses `cp_anywhere` in imports. See the [cross-runtime pipeline guide](https://github.com/wayscience/cp-anywhere/blob/main/docs/cppipe.md).

## Project links

- [Documentation](https://wayscience.github.io/cp-anywhere/)
- [Browser and WebAssembly integration](https://github.com/wayscience/cp-anywhere/blob/main/docs/wasm.md)
- [Development and contributing](https://github.com/wayscience/cp-anywhere/blob/main/CONTRIBUTING.md)
- [Report a security vulnerability](https://github.com/wayscience/cp-anywhere/security/advisories/new)
- [Citation](https://github.com/wayscience/cp-anywhere/blob/main/CITATION.cff)
- [BSD 3-Clause license](https://github.com/wayscience/cp-anywhere/blob/main/LICENSE)
