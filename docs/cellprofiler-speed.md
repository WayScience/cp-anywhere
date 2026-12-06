# Speed compared with CellProfiler

This page compares cp-anywhere with original CellProfiler 4.2.8 on the same
`.cppipe` files and the same real images. Every number below comes from
`benchmarks/reports/cellprofiler-speed.json`. A script writes the tables, and a
test fails if the page and the report disagree.

## What is timed

- **Work:** one image set, from raw pixels to labels and measurements. It runs
  every module in the pipeline: primary, secondary and tertiary objects, then
  one family of measurements.
- **cp-anywhere side:** `cp_anywhere.load_pipeline(...).run(images)`, the
  Python wheel with the Rust code, built in release mode.
- **CellProfiler side:** CellProfiler's own loader reads the same `.cppipe`.
  Its modules run in order on the same pixels, in one warm Python process,
  headless, with no Java and no GUI. This is the fair case for CellProfiler.
  A normal run adds start-up and image loading time that is not counted here.
- **Order:** CellProfiler runs first, then cp-anywhere. They never run at the
  same time.
- **Images:** the grayscale DNA and actin fields of
  [BBBC007](https://bbbc.broadinstitute.org/BBBC007) (CC0), downloaded once
  and checked against pinned SHA-256 hashes. No image data is stored in Git.

## Output is checked first

The script refuses to write a report if the object labels from the two engines
differ for any image set. It also compares every measurement column that
cp-anywhere writes with the CellProfiler column of the same name. CellProfiler
writes extra bookkeeping columns (counts, locations, parents) that cp-anywhere
does not claim. Those are counted in the report but not compared.

Each column is compared twice. "Equal as written" compares the two columns
exactly as each engine emits them. That is the strict parity measure. "Equal
after lining up IDs" first puts both columns in object-ID order.

The second number is higher because real fields have gaps in their object IDs,
for example cytoplasm objects that have no pixels left. CellProfiler's size and
shape columns then do not line up with each other, and cp-anywhere does not
copy that layout. Every present object has the same value in both engines, but
the two column layouts are different. See `docs/size-shape.md`. Where the two
numbers differ, the engines do not give identical files.

A column that still differs is only called explained when the script shows why.
The Zernike columns are explained by rerunning CellProfiler with one change.
The Slope column is explained by comparing both engines with the exact answer.
Both checks are in the report.

<!-- cellprofiler-speed:begin -->

## Results

Machine: macOS-26.7.3-arm64-arm-64bit, 12 logical CPUs. CellProfiler 4.2.8 (commit `2df090ff281c`, Python 3.9.25). cp-anywhere 0.1.0 (Python 3.11.13, release build). Each time is the median of 5 timed runs after 1 warmup run, per image set, then the median over image sets.

| Pipeline                            | Image size (px)   | Image sets | CellProfiler (s) | cp-anywhere (s) | Speedup (median) | Speedup (range) |
| ----------------------------------- | ----------------- | ---------: | ---------------: | --------------: | ---------------: | --------------: |
| Identify objects + object intensity | 400x400 / 450x450 |         10 |            0.181 |           0.047 |             3.7x |    3.6x to 4.1x |
|                                     | 800x800 / 900x900 |          2 |            0.729 |           0.226 |             3.2x |    3.2x to 3.2x |
| + size and shape (nuclei, cells)    | 400x400 / 450x450 |         10 |            0.593 |           0.103 |             5.8x |    5.1x to 6.9x |
|                                     | 800x800 / 900x900 |          2 |            2.393 |           0.482 |             5.0x |    4.9x to 5.1x |
| + texture                           | 400x400 / 450x450 |         10 |            0.247 |           0.051 |             4.9x |    4.6x to 5.3x |
|                                     | 800x800 / 900x900 |          2 |            0.904 |           0.246 |             3.7x |    3.6x to 3.7x |
| + granularity                       | 400x400 / 450x450 |         10 |            0.277 |           0.157 |             1.9x |    1.5x to 2.1x |
|                                     | 800x800 / 900x900 |          2 |            1.135 |           0.803 |             1.4x |    1.3x to 1.5x |
| + colocalization                    | 400x400 / 450x450 |         10 |            0.300 |           0.085 |             3.4x |    3.2x to 3.7x |
|                                     | 800x800 / 900x900 |          2 |            1.202 |           0.408 |             2.9x |    2.9x to 3.0x |
| + intensity distribution            | 400x400 / 450x450 |         10 |            0.322 |           0.059 |             5.4x |    5.1x to 5.8x |
|                                     | 800x800 / 900x900 |          2 |            1.354 |           0.283 |             4.8x |    4.7x to 4.8x |

cp-anywhere ran every image set in every pipeline.

cp-anywhere was faster in every row.

A mosaic joins four different fields from the same cohort into one larger image. It tests larger images with real texture. It is not a new microscope field.

## Output check

Before any time was kept, the object labels of every run were compared. 72 of 72 image sets gave identical labels for every object set from both engines.

Every measurement column that cp-anywhere writes was also compared with the CellProfiler column of the same name, with the project tolerance (`rtol` 1e-09, `atol` 1e-10). A column counts as equal only if every object in every image set is within it:

| Pipeline                            | Columns compared | Equal as written | Equal after lining up IDs | Extra columns in cp-anywhere |
| ----------------------------------- | ---------------: | ---------------: | ------------------------: | ---------------------------: |
| Identify objects + object intensity |              252 |              252 |                       252 |                            0 |
| + size and shape (nuclei, cells)    |             2508 |             1698 |                      2478 |                           42 |
| + texture                           |             1500 |             1500 |                      1500 |                            0 |
| + granularity                       |              468 |              468 |                       468 |                            0 |
| + colocalization                    |              504 |              492 |                       492 |                            0 |
| + intensity distribution            |              468 |              468 |                       468 |                            0 |

Columns that were not equal on these real fields:

| Pipeline                         | Column (object.feature)             | Columns | Most image sets | Largest absolute difference | Cause                        |
| -------------------------------- | ----------------------------------- | ------: | --------------: | --------------------------: | ---------------------------- |
| + size and shape (nuclei, cells) | `Nuclei.AreaShape_Zernike_*`        |      30 |               1 |                     0.00538 | CellProfiler's host `arccos` |
| + colocalization                 | `Image.Correlation_Slope_DNA_Stain` |       1 |              12 |                    0.000944 | CellProfiler's float32 solve |

**Slope.** CellProfiler solves the whole-image slope with a float32 least-squares routine. Against the exact float64 solution of the same pixels, CellProfiler is off by 2.2e-05 to 2.9e-03 (relative), and cp-anywhere is equal to it (largest relative gap 4.4e-12). That error comes from single-precision arithmetic, and cp-anywhere does not copy it.

**Zernike.** The circle around each object comes from `numpy.arccos`. On this machine NumPy uses the system math library, which differs from SLEEF's `arccos` for 16% of random inputs; cp-anywhere uses the SLEEF routine on every platform so Python, Rust and the browser agree. The image sets that differ (`A9-A9-p9`) were run through CellProfiler again with only `arccos` swapped for the SLEEF routine. Every Zernike column then equals cp-anywhere.

## Fresh process

One image set through `identify_and_intensity`, in a new process that imports the package, loads the `.cppipe`, and runs it once:

| Engine             | Median (s) |         Samples (s) |
| ------------------ | ---------: | ------------------: |
| CellProfiler 4.2.8 |      1.849 | 1.849, 1.799, 1.873 |
| cp-anywhere        |      0.132 | 0.263, 0.132, 0.130 |

## Data

BBBC007 v1 (CC0), archives checked by SHA-256: `images` `b7009e2fce0a`, `outlines` `6a5246f9a9d7`. Six non-grayscale fields are left out, as in the batch benchmark.

<!-- cellprofiler-speed:end -->

## Reproduce

```sh
bash reference/install.sh                          # pinned CellProfiler 4.2.8
env -u CONDA_PREFIX uv run --frozen maturin develop --release --uv
uv run --no-sync python -m benchmarks.compare_cellprofiler_speed --require-clean
uv run --no-sync python scripts/benchmarks/render_cellprofiler_speed.py
```

`--require-clean` refuses to run when tracked files differ from the commit, so
the commit recorded in the report is the code that was timed. The report also
records the CPU, the library versions, and the SHA-256 of every `.cppipe` and
data archive. Two runs on one machine give the same report apart from the
timing numbers; that is checked by comparing everything else.

`reference/install.sh` builds a separate Python 3.9 environment under
`~/.cache/cp-anywhere/reference`. The first command downloads BBBC007 to
`~/.cache/cp-anywhere/bbbc007`. Use `--quick` for a short smoke run, and
`--pipelines` to pick pipelines. The raw samples, machine, versions, archive
hashes, and per-field results are in the JSON report.

## Limits

- One machine and one run of the whole script. Read small gaps with care. The
  raw samples are in the report so you can see the spread.
- The comparison is per image set on one process. It does not measure a plate
  run with many CellProfiler workers. See `docs/batch.md` for cp-anywhere
  worker scaling.
- Images are 400 to 900 pixels on a side. Larger images, other modules, and
  other CPUs can give different ratios.
- The Python wheel is timed, not the browser build. The native Rust and WASM
  builds give the same results as the wheel, but their speeds are not in this
  table.
- The comparison covers the columns cp-anywhere writes. It does not cover
  CellProfiler's other columns, and it does not cover other pipelines or other
  data.
- Columns listed as not equal come from CellProfiler's own numerical
  behavior on this machine, and the cause is shown in the report. They are not
  bugs in either engine, but they mean the two engines do not give identical
  numbers there.
- Timing does not show that two engines agree beyond the check above. See
  `docs/parity.md` and `docs/cppipe-coverage.md` for
  the parity claims.
- The earlier segmentation timing in `docs/segmentation-performance.md` covers one
  module on two small crops.
