# Single-cell report

A single-cell report is a folder you can open in a browser. It shows every
object in your dataset as a point. You can hover over a point to see the cell,
pin it to inspect its images and measurements, draw a lasso around a group of
points to see all their crops, and color the plot by any metadata or feature. The folder needs no server, no packages and no network.
You can also publish it unchanged on GitHub Pages.

```{raw} html
<p><a href="reports/example/index.html">Open the example report</a> (built from synthetic data every time these docs are published).</p>
```

## Build one

You need one `MeasurementResult` per image, and the images and labels it came
from. Wrap each in a `ReportField`, then call `build_single_cell_report`.

```python
import cp_anywhere as cp
import numpy as np

rng = np.random.default_rng(0)
rows, cols = np.indices((96, 96))
fields = []
for well, treatment, level in [("A01", "control", 2000), ("B01", "treated", 6000)]:
    labels = np.zeros((96, 96), dtype=np.int32)
    dna = rng.normal(200, 20, (96, 96))
    for number, (row, col) in enumerate([(20, 20), (20, 70), (70, 20), (70, 70)], 1):
        disk = (rows - row) ** 2 + (cols - col) ** 2 <= 8**2
        labels[disk] = number
        dna[disk] += level + rng.normal(0, 300)
    images = {"DNA": np.clip(dna, 0, 65535).astype(np.uint16)}
    objects = {"Nuclei": labels}
    result = cp.measure(
        images,
        objects,
        image_id=well,
        families=["image_intensity", "object_intensity", "object_size_shape"],
    )
    fields.append(cp.ReportField(result, images, objects, {"treatment": treatment}))

options = cp.ReportOptions(
    title="My first report",
    crop_size=32,
    settings={"Segmentation": "Known label images"},
)
built = cp.build_single_cell_report(fields, "my-report", options)
print(built.path / "index.html")
```

Open `my-report/index.html`. The output folder must be new. Pass
`overwrite=True` in the options to replace an existing report.

### From files on disk

`ReportField` accepts file paths for `images` and `objects`. Files are read
only for the images that contribute displayed objects, so a large dataset does
not have to fit in memory. Any format that `cp_anywhere.load_array` reads works.

```python
fields = [
    cp.ReportField(
        result,
        {"DNA": "images/A01_DNA.tif"},
        {"Nuclei": "labels/A01.tif"},
        {"well": "A01"},
    )
]
```

If your files are listed in a table, start from
[`examples/single-cell-report/build_report.py`](https://github.com/WayScience/cp-anywhere/blob/main/examples/single-cell-report/build_report.py).
It reads a CSV with `image_id`, `labels`, `image:<channel>` and `meta:<name>`
columns, measures each row and builds the report:

```bash
python build_report.py samples.csv --output dist/report \
  --title "Screen 12" --setting "Segmentation=CellProfiler IdentifyPrimaryObjects"
```

## What the page shows

The page is built from your data and your options, not from a fixed layout.

| Part of the page           | Where it comes from                                                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Channel toggles and colors | The channels in `images` (or `ReportOptions.channels`).                                                             |
| "Color by" choices         | Metadata columns with 2 to 40 values, and the features that best track the plot's axes.                             |
| Inspector metadata         | The `metadata` of each `ReportField`.                                                                               |
| "What was measured"        | The feature names in your results, grouped by object set and family (`Intensity`, `AreaShape`...).                  |
| "How this page was made"   | `ReportOptions.settings`, then what the builder used: crop size, display ranges, projection, sampling and versions. |

Hover to preview and click or tap to pin. Zoom with the buttons or with
ctrl/⌘ and the scroll wheel; plain scrolling still scrolls the page. The left
and right arrow keys move between objects when the plot has focus. Clicking a
legend key hides or shows that group.

### Select cells with a lasso

Drag around some points to draw a loop. Every visible cell inside the loop is
selected, and its crop appears below the plot, 24 at a time. Use the page
buttons to see the rest. The crops follow the channel and outline choices
above the plot.

- The loop is kept when you zoom, so it stays on the same cells.
- Cells in a hidden legend group are left out. Show the group again and they
  come back.
- To move the plot, turn on **Move plot** (zoom in first), then drag. Turn it
  off to draw loops again.
- A short click still pins a cell. It does not draw a loop.
- Press Esc to cancel a loop you are drawing, then to clear the selection, then
  to unpin a cell. **Clear selection** does the same as the second press.

The selection is only for looking. It is not saved in the report folder.

## Choose what is shown

Each `ReportOptions` field changes the report.

- `scope` is the object set to show, for example `"Nuclei"` or `"Cells"`. One
  report shows one object set.
- `max_objects` and `seed` set a random sample when there are more objects.
  The page says how many objects were measured and how many it shows.
- `crop_size` is the width of the square, object-centered crops in pixels.
  The page counts objects that are larger than the crop. Pick a size that is
  a little larger than your biggest object.
- `display_percentiles` or `display_ranges` set the intensity range of each
  channel. All crops of a channel share one range, so a bright and a dim
  object look different, as they should. The range is listed on the page.
- `outlines` adds the exact mask of the focused object over its crop.
- `projection` is `"umap"` (the default) or `"pca"`. Both are computed by
  cp-anywhere's own code, so they need no extra packages. UMAP is tuned by
  `n_neighbors` (15), `min_dist` (0.1) and `n_epochs` (500, or 200 above
  10,000 objects), and `seed` makes a run repeatable. See
  [Projection](#projection) for what that UMAP is.
- `coordinates` replaces both with a layout you computed, as a dictionary
  from `(image_id, object_id)` to `(x, y)`. Use it for embeddings such as
  MorphEm features or a UMAP you already trust. Set `coordinates_label` to
  name it on the page.
- `color_features` lists the features to offer for coloring. By default the
  builder offers the `max_color_features` features that correlate most with the
  two plot axes.
- `settings` is for you. Put what was done to make the measurements, for
  example the segmentation method and its parameters, and the page shows it
  as written.

## Projection

Both methods start from the same table: features with no finite value or no
spread are left out, missing values are replaced by the column median, and each
remaining feature is z-scored. The page lists how many features were used.

PCA places each object by the two directions that hold the most variance. UMAP
keeps each object near its closest neighbors in the full feature space. Use it
to find groups. Do not read distances between groups, the size of a group or the
empty space between groups as measurements, and do not compare two UMAP plots
by position. The page says this, and lists the settings used.

The UMAP is cp-anywhere's own implementation of the published algorithm
([McInnes, Healy and Melville](https://arxiv.org/abs/1802.03426)), not the
`umap-learn` package. It is written once, in Rust, and Python, Rust and
WebAssembly run the same code. For the same table, settings and seed the tests
find the same coordinates to the last bit in all three. It differs from `umap-learn` where that
package is not repeatable across machines: neighbors are exact, not found by
random search, and the starting layout comes from PCA, not a spectral
embedding. So coordinates will not match `umap-learn`'s. Against `umap-learn`
0.6.0 and scikit-learn 1.9.1, on tables of 40 to 300 objects:

- The fuzzy neighbor graph of a 40-object table agrees edge by edge, to within
  0.0001.
- The fitted curve agrees to within 0.0002 (relative) for every `min_dist`
  tested.
- Neighborhoods are preserved as well. Trustworthiness (15 neighbors) of this
  UMAP against `umap-learn` against PCA was 0.9948, 0.9945 and 0.9873 for a
  swiss roll; 0.9899, 0.9906 and 0.8564 for ten groups in 30 dimensions; and
  0.9748, 0.9746 and 0.9330 for four blobs.

On one core of an Apple-silicon laptop, 2,000 objects with 100 features take
about 3.3 seconds natively and 3.6 seconds in WebAssembly (Node). PCA takes
about 0.01 seconds.

### From Rust and WebAssembly

The projection does not depend on the report. `cp.project_features` in Python,
`cp_anywhere::projection::project` in Rust and `projectFeatures` in
WebAssembly take a row-major table and return the coordinates, the features
that were used, and the features ranked by how well each tracks the axes.

```python
import cp_anywhere as cp
import numpy as np

table = np.random.default_rng(0).normal(size=(60, 8))
fit = cp.project_features(table, method="umap", n_neighbors=15, seed=0)
print(fit.coordinates.shape, fit.kept[:3], fit.ranked[:3])
```

```rust
use cp_anywhere::projection::{project, Method, UmapParams};

let params = UmapParams { n_neighbors: 15, min_dist: 0.1, n_epochs: None, seed: 0 };
let fit = project(&table, rows, columns, &Method::Umap(params))?;
// fit.coords is row-major (x, y); fit.kept and fit.ranked index the columns.
```

```js
// data: a Float64Array of rows x columns, row-major. NaN is allowed.
const fit = wasm.projectFeatures(data, columns, "umap", 15, 0.1, 0, 0);
// method, nNeighbors, minDist, nEpochs (0 for the default), seed
const xy = fit.coordinates;   // Float64Array of (x, y) pairs
const ranked = fit.ranked;    // Uint32Array of column indexes
fit.free();
```

`cp.rank_features(table, coordinates)` ranks the features against a layout you
computed yourself.

Distances in any of these plots are for exploring. They are not a statistical
test.

## What is written

| File                           | Contents                                                               |
| ------------------------------ | ---------------------------------------------------------------------- |
| `index.html`                   | The whole viewer, with its data embedded.                              |
| `assets/crops/<channel>/*.jpg` | One grayscale JPEG per object and channel.                             |
| `assets/outlines/*.png`        | A transparent outline of each object's mask.                           |
| `data/cells.parquet`           | The displayed objects: IDs, metadata, plot coordinates, every feature. |
| `data/image_assets.parquet`    | The path, size and SHA-256 of each image file.                         |
| `manifest.json`                | The settings used, projection, display ranges and file hashes.         |
| `.nojekyll`                    | Tells GitHub Pages to serve the files as they are.                     |

The same inputs and options always give the same bytes on one machine. The
build is staged and moved into place at the end, so a failed build leaves
nothing behind. Crops are display copies. Use the measurements, not the JPEGs,
for quantitative work.

The builder works on 2D planes. Reduce a 3D volume to a plane first, for
example with a maximum projection. The builder is Python only, and it shows
measurements that already exist. A Rust or WebAssembly version of the builder
does not exist yet.

## Publish on GitHub Pages

A report is a folder of static files, so any static host works. For GitHub
Pages, [`examples/single-cell-report/pages.yml`](https://github.com/WayScience/cp-anywhere/blob/main/examples/single-cell-report/pages.yml)
is a workflow you can copy. It builds the report, checks it in a real browser
with `check-single-cell-report.mjs`, and deploys it from `main`. Pull requests
build and check the report but never publish it.

1. Copy `pages.yml` to `.github/workflows/` and change the build step.
1. Set **Settings → Pages → Source** to **GitHub Actions**.
1. Push to `main`.

Publishing a report publishes its crop images. Get the usual approval to share
the data first. GitHub Pages sites are limited to 1 GB, so the builder refuses
to write more than 950 MB; lower `max_objects` or `crop_size` if you hit it.
See [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

## Relationship to the warehouse

`data/cells.parquet` is a table for looking at the displayed objects. For
long-term storage of results, use [`write_warehouse`](python-api.md), which
follows the Cytomining warehouse specification. You can build a warehouse and a
report from the same `MeasurementResult` objects.
