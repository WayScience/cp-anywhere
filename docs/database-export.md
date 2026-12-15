# Database export

`MeasurementResult` can be written directly to a real Parquet file, a
DuckDB database, or a SQLite database (using `STRICT` tables), on top
of the existing `to_csv`/`to_arrow`/`to_json`:

```python
result.to_parquet("result.parquet")  # same long-form rows as to_arrow
result.to_duckdb("results.duckdb")  # wide Per_Image / Per_Cells / ...
result.to_sqlite("results.sqlite")  # same, as SQLite STRICT tables
```

`to_duckdb`/`to_sqlite` write **wide** tables named `Per_Image`/
`Per_<ObjectName>` -- matching real CellProfiler's own
`ExportToDatabase` naming convention -- and default to
`if_exists="append"`, so processing many images in a loop and calling
one of these once per image builds up a single combined dataset, the
way CellProfiler's own batch runs do. Pass `if_exists="replace"` to
start fresh instead.

`to_duckdb` needs the optional `duckdb` dependency
(`pip install cp-anywhere[duckdb]`); `to_parquet` and `to_sqlite` need
nothing beyond this project's own core dependencies.

For a dense, fixed-size feature array per object instead of long-form
rows (e.g. to load straight into a `(n_rows, n_features)` numpy
array), use `to_parquet(..., mode="array")`: `path` becomes a
directory, one `Per_Image.parquet`/`Per_<ObjectName>.parquet` file is
written per scope, and each file's `features` column is a single
fixed-size array per row. The exact ordered feature names for that
array are embedded in the file's own Parquet schema metadata (no
sidecar file to go out of sync) -- read them back with
`cp_anywhere.read_parquet_feature_names(path)`. The CLI exposes this
as `--output <directory> --parquet-mode array`.

`to_parquet(..., mode="wide")` writes the same per-scope files as
`mode="array"`, but as the traditional tabular shape instead -- one
real, named column per feature, no array/metadata lookup needed
(`--output <directory> --parquet-mode wide`).

For one combined, [CytoTable](https://github.com/cytomining/CytoTable)
-style table across every object scope -- one row per object, scopes
joined on `object_id`, feature columns prefixed by scope name -- use
`to_parquet(..., mode="joined")`. `path` is either a single `.parquet`
file or a directory, in which case it's written as a real,
`max_rows_per_file`-paginated Parquet dataset via
`pyarrow.dataset.write_dataset` that can accumulate across many images
with `if_exists="append"` (the default): `--output <file-or-directory> --parquet-mode joined --join outer|inner --max-rows-per-file N`.

## Image crops and masks as bytes

`to_objects_parquet` writes one row per object with its picture and its exact
mask stored as bytes. Use it when you want to look at single cells later, or
feed them to a model, straight from a table:

```python
result.to_objects_parquet(
    "objects.parquet",
    images={"DNA": dna},
    objects={"Nuclei": nuclei_labels},
    image_format="jpeg",  # or "png" or "tiff"
)
```

Each row has the object's box (`row_min`, `row_max`, `col_min`, `col_max`),
`area_pixels`, the `channels` used, the crop in `image_jpeg`, `image_png` or
`image_tiff`, and `mask_rle`. `to_objects_duckdb` writes the same rows into a
DuckDB file, where the crops are BLOB columns.

- **JPEG** takes 1 channel (gray) or 3 channels (RGB). Each channel is
  scaled to 8 bits by its own minimum and maximum inside the crop, so it is
  good for viewing but not for measuring. A flat crop is black. `jpeg_quality`
  is 1 to 100 and defaults to 85. RGB crops are not chroma-subsampled.
- **PNG** keeps `uint8` or `uint16` values exactly, with 1 to 4 channels.
- **TIFF** keeps `uint8`, `uint16`, `float32` or `float64` values exactly,
  with any number of channels.
- **`mask_rle`** is the object's exact mask over its box, packed 8 pixels per
  byte (first pixel in the lowest bit, rows in order) and zlib-compressed.
  `cp_anywhere.object_export.decode_mask_rle` turns it back into a boolean
  array.

The crop is the object's box, so pixels of a neighbour inside the box stay in
the picture. Use `mask_rle` to tell them apart.

Python, Rust and WebAssembly share one encoder, so the same input gives the
same bytes in all three. In Rust it is `cp_anywhere::object_export`, and in
the browser it is `exportObjectCrops` (see `docs/wasm.md`). `jpeg-encoder`,
`png` and `miniz_oxide` do the encoding; updating any of them can change the
bytes, and the shared fixture in `fixtures/object_export` will then need a
reviewed regeneration.

Not covered yet: the whole-frame label table (`to_labels_parquet`) is still
written by Python only.

The CLI dispatches on `--output`'s file extension the same way:

```sh
cp-anywhere --image DNA=dna.tif --objects Cells=labels.npy \
  --output results.sqlite --if-exists append
```

See `spec/database-export.md` for the exact schema (column names and
types), why SQLite specifically needs `STRICT` tables, and how it's
verified (`tests/test_database_export.py`).
