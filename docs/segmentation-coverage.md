# Segmentation coverage dashboard

## Declared scope

`cp_anywhere.identify_primary_objects` targets CellProfiler 4.2.8's
`IdentifyPrimaryObjects` module (and the `Threshold` module it shares
with every other segmentation module) as its compatibility oracle.
Full declared scope, including every explicit gap, is in
`spec/segmentation-modules.md`; this page is the distilled status
dashboard.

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
| `low_res_maxima` downsampled maxima detection                                                   | Not implemented (explicit gap) |
| `threshold.global_operation = "Measurement"`                                                    | Not implemented (explicit gap) |
| 3D/volumetric segmentation, `IdentifySecondaryObjects`/`IdentifyTertiaryObjects`                | Out of scope for this release  |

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
