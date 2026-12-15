# Segmentation coverage dashboard

## Declared scope

`cp_anywhere.identify_primary_objects` targets CellProfiler 4.2.8's
`IdentifyPrimaryObjects` module (and the `Threshold` module it shares
with every other segmentation module) as its compatibility oracle.
Full declared scope, including every explicit gap, is in
`spec/segmentation-modules.md`; this page is the distilled status
dashboard.

## Volumetric marker Watershed

For a 3D grayscale surface and precomputed marker labels, use
`cp_anywhere.marker_watershed(surface, markers)`, Rust's
`segmentation::watershed::marker_watershed`, or WASM's `markerWatershed`.
The axes are `(z, y, x)`. All three take an optional explicit mask, support
face, edge, and corner connectivity, and expose compactness and watershed
lines. They return the same raster-order object IDs as CellProfiler 4.2.8.

The shared oracle runs CellProfiler's Watershed and then
MeasureObjectIntensity on 72 synthetic cases. The tests compare the labels
exactly and all 21 object intensity and location columns numerically in
Rust, Python, and WASM. The oracle generator is
`scripts/cppipe/generate_watershed_volume.py`.

The `.cppipe` executors also support revision 3 in basic Markers mode.
The imported pipeline is checked on three masked volumes for labels, object
counts and centers, and downstream intensity measurements. The 2D
`IdentifyPrimaryObjects` feature set below is separate.

### Advanced declumping in Markers and Distance modes

Imported pipelines can enable advanced settings and choose `Shape` or
`Intensity` as the declump method. Both methods take seeds from the distance
transform of the first flood's foreground. `Shape` uses that transform for
the second flood. `Intensity` uses a named grayscale reference volume on the
same grid. A multichannel reference is not supported. Both methods support
Gaussian smoothing,
seed spacing, the internal-distance threshold, border exclusion, the seed
limit, and Ball, Cube, or Octahedron dilation. In Markers mode, the second
flood uses nonzero surface voxels as its mask. In Distance mode, it applies
the first pass's Otsu threshold to the original volume to make the mask.
If the first pass downsamples X and Y, declumping still runs at the original
resolution.

For each method, Rust, Python, and WASM match CellProfiler 4.2.8 labels and
object counts on 18 Markers cases and 72 Distance cases. This includes
CellProfiler's unsigned label wrap, which can erase the first basin when
background is present.

### Volumetric Distance Watershed

Use `cp_anywhere.distance_watershed(volume, footprint=8, downsample=1)`,
Rust's `segmentation::distance_watershed::distance_watershed_with_options`,
WASM's `distanceWatershed`, or a `.cppipe` with basic Distance mode. No marker
image is needed. With `Downsample` above one, the reference averages YX blocks
with zero padding, segments the smaller volume, and resizes labels back to
the original grid with nearest-neighbor interpolation before relabeling.
The direct and imported runs match CellProfiler 4.2.8 labels exactly on 30
cases, including downsampling factors 2, 3, and 5 and float32 and float64
threshold regressions. Use an imported pipeline for advanced declumping.

## Cross-target verification status

Both native Rust/Python and the WASM (browser) build pass all 104
fixtures exactly (see `docs/wasm.md` for the WASM-specific run and its
one documented tolerance exception, identical to the one below).

| Tier                                                                                            | Status                         |
| ----------------------------------------------------------------------------------------------- | ------------------------------ |
| Global threshold: Manual, Otsu (two- and three-class), Li, Robust Background                    | Covered                        |
| Adaptive (local) threshold: block-grid + B-spline interpolation, Sauvola                        | Covered                        |
| `threshold_smoothing_scale`, `threshold_correction_factor`, `threshold_range`                   | Covered                        |
| `log_transform`                                                                                 | Covered                        |
| Border exclusion, size/diameter filtering, object-count limiting                                | Covered                        |
| Hole filling (`Never`/`After declumping only`/`After both`), including nested-object absorption | Covered                        |
| Declumping (`unclump_method`: None/Intensity/Shape)                                             | Covered                        |
| Watershed separation (`watershed_method`: None/Intensity/Shape/Propagate)                       | Covered                        |
| Manual smoothing-filter-size / maxima-suppression-size overrides                                | Covered                        |
| `unclump_method = "Laplacian of Gaussian"`                                                      | Not implemented (explicit gap) |
| `low_res_maxima` downsampled maxima detection                                                   | Covered                        |
| `threshold.global_operation = "Measurement"`                                                    | Not implemented (explicit gap) |
| 3D marker Watershed (direct and `.cppipe`)                                                      | Covered as described above     |

**Every "Covered" row above is independently verified against the real,
pinned CellProfiler 4.2.8 oracle** — not assumed correct by code
inspection. `tests/segmentation/test_reference_alignment.py` replays
`scripts/segmentation/generate_reference.py`'s real-CellProfiler output
against `cp_anywhere.identify_primary_objects` on 104 fixture cases
(`fixtures/segmentation/`), spanning synthetic edge cases and two
independent real microscopy datasets (BBBC007, real_cell_cc0). No
fixture has a silent fallback or relaxed tolerance beyond the one
documented, narrow, label-safe exception below.

One known tolerance exception: a single adversarial fixture (adaptive
scope, three-class Otsu, log-transformed, a deliberately tiny 4-pixel
window) can land `threshold_map` values up to ~0.012 off the oracle,
from a `float32`-vs-`float64` pixel-precision difference that a full
pipeline rewrite was tried and reverted for (see
`spec/segmentation-modules.md`'s "Adaptive (local) thresholding"
section). Object labels are unaffected in every case.

## Threshold degeneracy diagnostics

`SegmentationResult` also carries `pre_declump_foreground_fraction`
(exposed by the Python and WASM bindings, and as
`preDeclumpForegroundFraction` in JS): the raw pre-declump
thresholded-mask area fraction, over the mask (the whole image when no
mask is given). This is a diagnostic field only -- it never affects
labels. Exactly `1.0` means thresholding left no background at all: on
real BioImage Archive S-BIAD3027 and S-BIAD1735 tiles a single global
Otsu-family threshold classifies ~100% of the tile as foreground, and
every declump/watershed combination then fragments that one blob into
plausible-looking pieces that pass count and size-uniformity checks
while being structurally meaningless (note that watershed conserves
pixel count, so total foreground area stays ~100% whether or not the
split is meaningful -- area totals alone can never catch this).

Regression tests pin the synthetic perfectly-flat-image edge case and
the masked-denominator behavior in `tests/segmentation/test_threshold_degeneracy.py`
and the Rust suite; the same signal backs Stage-0's automatic
all-foreground fail in `cp_anywhere.quality` (see `docs/autosegment.md`)
and AutoSegment's Stage-2 hard constraints (watershed conserves pixel
count, so the final labels' own counts and area statistics cannot
distinguish a meaningful split from fragments of one blob -- the
root-cause fraction can), and every classical candidate's stats carry
per-object shape summary statistics (`nuclei_shape`, from
`cp_anywhere.object_shape_summary`) for any caller-side scoring.

The oracle fixture set now pins the degenerate pattern itself:
`synthetic_degenerate_flat_midgray_otsu` / `_declump` (a constant tile
thresholds to one object covering the entire image -- object_count 1
with or without declumping, exactly the plausible-looking result real
S-BIAD3027/S-BIAD1735 tiles produce -- while the fraction reports no
background at all) and `synthetic_degenerate_bright_dominant_tile_otsu`
(the near-degenerate real-texture variant, fraction > 0.99). Real
S-BIAD tiles are deliberately not shipped here (data provenance); the
synthetic cases pin the same behavior deterministically.

Threshold parameter search can reuse one pixel pass across candidates
with `cp_anywhere.evaluate_thresholds` (Python) /
`evaluateThresholds` (WASM): each candidate reports exactly the
threshold and pre-declump fraction a full segmentation run with that
candidate's threshold settings would report, verified per-fixture in
`tests/segmentation/test_reference_alignment.py`.

## Chaining into measurement

```python
seg = cp_anywhere.identify_primary_objects(dna_image, threshold="otsu")
result = cp_anywhere.measure({"DNA": dna_image}, {"Cells": seg.labels})
```

## Reproduce

```sh
env -u CONDA_PREFIX uv run maturin develop --release --uv
CP_ANYWHERE_REFERENCE_PYTHON=/path/to/reference/venv/bin/python \
  PYTHONPATH=/path/to/pinned/CellProfiler \
  uv run --frozen pytest tests/segmentation

# regenerate fixtures from the real oracle (after a reference-semantics change)
CP_ANYWHERE_REFERENCE_PYTHON=/path/to/reference/venv/bin/python \
  PYTHONPATH=/path/to/pinned/CellProfiler \
  /path/to/reference/venv/bin/python scripts/segmentation/generate_reference.py
```

## Out-of-range intensity warnings

CellProfiler expects pixels in `[0, 1]`. Its image loader divides
integer images by the dtype maximum. If raw counts reach the core
without that step, the default `threshold_range` of `(0, 1)` clamps the
threshold to 1 and every pixel becomes foreground.

`SegmentationResult.warnings` (`warningsJson` in WASM) now says so. Each
entry has a `code`, a plain-language `message`, and a `value`:

- `pixels_outside_threshold_range`: some pixels are outside the range.
  `value` is the fraction.
- `threshold_clamped_to_range`: the range changed the threshold. `value`
  is the threshold the image asked for.
- `no_background_left`: every pixel was foreground before declumping.
- `declump_without_size`: declumping ran with `min_diameter` of 0, so it
  split at every local peak.

Warnings never change labels. They are off the CellProfiler parity path.

To fix the input, use `intensity_scale`: `"none"` (default, CellProfiler
behavior), `"dtype_max"`, or `"percentile"`. The WASM functions
`identifyPrimaryObjectsU16` and `identifyPrimaryObjectsU8` divide by the
dtype maximum themselves. Tests: `tests/segmentation/test_intensity_scale.py`
and `crates/cp_anywhere/tests/intensity_diagnostics.rs`.

## Object size as an input

CellProfiler gets object size only from `min_diameter`. With the default
of 0, declumping smooths by 0 px and splits at every local intensity
peak. A textured nucleus then turns into many tiny objects. In
`tests/segmentation/test_object_size.py`, four textured 16 px nuclei
become 36 objects with no size and 4 objects with `auto` size.

Pass a `SizeConfig` (`size=` in Python, `size_auto`,
`typical_diameter_px` and `pixel_size_um` in the WASM and Rust config):

- `typical_diameter_px`: the diameter in pixels. This always wins.
- `auto=True`: estimate the diameter. cp-anywhere runs your threshold
  with no declumping, labels the mask, and takes the median equivalent
  diameter of the real objects. Tiny specks are ignored. With fewer than
  three usable objects there is nothing to estimate.
- `pixel_size_um`: keeps an estimate inside `nucleus_range_um` (default
  6 to 30 um). With no estimate it uses `typical_nucleus_um` (default 12)
  divided by the pixel size.

From the typical diameter `d`, with `s = 0.7 * d` (the smallest normal
object), cp-anywhere sets smoothing to `2.35 * s / 3.5`, maxima
suppression to `s / 1.5`, and the speck filter to `0.3 * d`. These are
CellProfiler's own formulas. An explicit `min_diameter` is never
overridden.

`SegmentationResult.size` (`sizeJson` in WASM) reports the evidence:
`source` (`explicit`, `estimated`, `estimated_clamped`, `pixel_size` or
`none`), the typical and estimated diameters, and the settings used.

`estimate_object_diameter(mask)` in Python, `estimateObjectDiameter` in
WASM, and `segmentation::estimate_object_diameter` in Rust share one
implementation.

One limit comes from CellProfiler's formulas, not from this code. A
nucleus under about 12 px across is narrower than its own derived
suppression window can protect, so two maxima can survive in one object.
Tests for this feature use nuclei of 16 px and more.

Checked behavior (`tests/segmentation/test_size_regressions.py`): the
same synthetic field read at 1x, 2x and 4x gives estimated sizes within
5% of each other in micrometers. A single-nucleus crop reports
`source="none"` and a `declump_without_size` warning. Touching nuclei
still split. These are synthetic fields.

### Size in micrometers, across pyramid levels

A size in micrometers is the same at every pyramid level. Pass
`SizeConfig(typical_diameter_um=..., pixel_size_um=...)` and cp-anywhere
converts it to pixels. Giving both `typical_diameter_um` and
`typical_diameter_px` is an error.

`estimate_object_size_um(image, pixel_size_um)` thresholds an image and
returns the typical diameter in micrometers. Run it once on the cheapest
level and use the answer on every level. On the S-BIAD1323 field below,
the 256 x 256 level gives 14.6 um, and using it on the full 2048 x 2048
level gives a count within 2% of estimating there.

### Pixel size from OME metadata

`cp_anywhere.ome` reads the pixel size and channel labels from OME-Zarr
(v0.4 and v0.5, including the Bio-Formats `bioformats2raw` layout) and
from OME-XML, from a path or a URL. It reads metadata only.

```python
from cp_anywhere import ome

meta = ome.read_ome_zarr_metadata(url_or_path)
meta.pixel_size_um(level)  # micrometers per pixel at that pyramid level
meta.nuclei_channel()  # "DAPI", or None if not exactly one stain matches
```

It raises `ValueError` instead of guessing when a unit is missing or
unknown, or when pixels are not square. The file gives the pixel size. It
does not give the nucleus size; that still comes from the image.

### Real-data check: S-BIAD1323

The tests use a 384 x 384 crop of a real DAPI field (CC BY 4.0, see
`reference/vendor/s_biad1323/README.md`). On the crop, StarDist finds 138
nuclei. cp-anywhere with a size finds 151. Without a size it finds 2,855.
Across the whole field (2048 x 2048, 0.344 um per pixel), with size:

| Pyramid level | Pixel size | StarDist | cp-anywhere with size | cp-anywhere, no size |
| ------------- | ---------- | -------- | --------------------- | -------------------- |
| 0             | 0.344 um   | 1,055    | 982                   | 73,403               |
| 1             | 0.688 um   | 994      | 1,006                 | 20,760               |
| 2             | 1.376 um   | 980      | 995                   | 7,710                |
| 3             | 2.752 um   | 15       | 1,021                 | 2,534                |

StarDist fails at level 3 because nuclei are about 5 pixels wide there,
too small for the model. At levels 0 to 2 the F1 score against StarDist
is 0.80 to 0.83, counting an object as matched at an overlap (IoU) of
0.5. StarDist is an independent method, not ground
truth. Nobody counted these nuclei by hand, so these numbers show
agreement, not accuracy. StarDist draws nuclei about 10% larger
(median 15.0 um against 13.4 um at level 1).
