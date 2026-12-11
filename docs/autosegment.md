# AutoSegment: image quality, pipeline selection, and reporting

AutoSegment picks and runs a segmentation pipeline with minimal manual
tuning, after checking that each image meets a basic technical quality
bar. It follows a five-stage design: Stage 0 image
quality, Stage 1 pipeline selection, Stage 2 parameter search, Stage 3
apply, Stage 4 report and optional human review.

**Scope in this release:** Stage 0 (`cp_anywhere.quality`) is complete.
Stage 1-4 (`cp_anywhere.autosegment`) wrap this project's own existing,
oracle-verified classical segmentation (`identify_primary_objects` +
`identify_secondary_objects` + `identify_tertiary_objects`) into one
named pipeline and run real selection, search, apply, and reporting
logic over it. A second, learned nuclei candidate -- `"stardist"` --
is implemented against the real pretrained
StarDist `2D_versatile_fluo` model, but is **off by default**: it
needs the native extension rebuilt with cp-anywhere's `stardist-model`
Cargo feature (`maturin develop --features stardist-model`). Without
that build, requesting `"stardist"` raises `RuntimeError` naming the
rebuild command rather than silently falling back to the classical
threshold. External scientific validation against expert-reviewed masks
is out of scope for this module; it needs real annotated data this
release does not ship.

## Stage 0: the image-quality gate

```python
from cp_anywhere import quality

profile = quality.QcProfile.from_cppipe("published_qc_pipeline.cppipe")
result = quality.assess(images, profile)  # images: id -> {channel: array}
result.accepted  # image IDs eligible for AutoSegment's pipeline search
```

A `QcProfile` is calibration evidence, not an invented universal
standard. Build one from a real, pinned pipeline's own
`MeasureImageQuality`/`FlagImage` pair with `QcProfile.from_cppipe`, or
from explicit, caller-calibrated bounds with `QcProfile.from_criteria`.
This module ships no built-in numeric thresholds and no preset named
profile (e.g. no built-in `"cell-painting"` profile) -- supply your own.

Metrics reuse this project's own `MeasureImageQuality` kernel
(`ImageQuality_*`, already verified against CellProfiler 4.2.8) plus a
few new, non-CellProfiler `Intensity_*` robust statistics (median, MAD,
extreme quantiles, a simple background estimate, near-zero fraction),
plus `Threshold_ForegroundFraction_*`: each channel's raw pre-declump
thresholded-mask area fraction from one default `identify_primary_objects`
pass (global two-class Otsu, nothing else). Every image gets `pass`,
`review`, or `fail`:

- **fail**: a structural problem (missing/non-2D/wrong-dtype/non-finite
  channel), a channel whose default Otsu threshold classifies every pixel
  as foreground (`Threshold_ForegroundFraction == 1.0` -- no background
  left, so any declump/watershed split is fragments of one
  undifferentiated blob; seen on real S-BIAD3027 and S-BIAD1735 tiles),
  or a configured bound was outside range.
- **review**: the profile needed a channel or measurement the caller
  did not supply -- ambiguous, not confidently bad.
- **pass**: every configured criterion was satisfied.

The all-foreground fail is objective (no invented cutoff). The fraction
itself is in every report's `metrics`, so callers who want a stricter
gate (e.g. reject above 0.98) can add their own calibrated criterion or
inspect the value directly.

`review` images need a recorded override (`QualityGateResult.accept_overrides`)
to enter AutoSegment's selection; `fail` images never enter automatic
selection.

## Stage 1-4: `cp_anywhere.autosegment.auto`

```python
from cp_anywhere import autosegment

result = autosegment.auto(
    images,  # id -> {channel: array}, same shape as quality.assess
    channels={"nuclei": "DNA", "cells": "AGP"},
    quality_profile=profile,
    pipelines=["classical"],  # or ["stardist"] (see the M2 note below)
    trials=16,
    seed=42,
    review_mode="optional",  # default: never blocks Stage 3
)
result.save("segmentation-config.json")
masks = result.segment(images)  # Stage 3, works regardless of review_mode
result.report("review.md", images=images)  # pictures first; .txt works too
```

The Markdown report leads with a short recommendation, then overlay pictures
in a `review_overlays` folder beside the file. Pass the same `images` you gave
to `auto`. Each picture shows the raw crop, then the same crop under the
recommended settings, the baseline, an alternative, and the lowest-scoring
trial. Rows are the nuclei and cell channels. Fields cover each plate: typical
ones first, then the sparsest and most crowded, and any that failed a check.
Use `fields=[...]` to choose your own and `max_fields` to change the count.

Each field has checkboxes: Good enough, Routine QC, or Revisit segmentation,
plus the issues you saw per channel. Tick them in any Markdown editor, then
call `autosegment.summarize_field_review("review.md")` to count the decisions
and issues by plate.

The appendix keeps the decision log: how the ranking works, trial settings and
scores, failure reasons, a glossary, and citations. The score ranks settings.
It does not show that the masks are correct, and without reference masks it is
a plausibility score. Use the pictures to decide whether the remaining errors
are small enough for your single-cell QC. A text report has no pictures, and
pictures are written only for `.md` reports. Report generation needs no network
access.

Start with one configuration across plates and review the held-out plates
before production use. The search does not rank alternatives on held-out
plates or make consensus masks. Existing `.html` exports still work. The
report is part of the Python `AutoSegmentResult` API. It does not change the
Rust/WASM search or its output schema.

`result.status` is `"selected"`, `"awaiting_approval"` (selected, but
`review_mode="required"` withholds final approval), or
`"review_required"` (too few accepted images, no candidate pipeline
passed its hard constraints, or the tuned configuration did not hold up
on the held-out check). Stage 2's random search is seeded and
reproducible: the same `seed` and inputs always pick the same
parameters. Hard constraints reject a trial with no nuclei, a
degenerate nuclei threshold (every pixel foreground before declumping
-- see the Stage 0 gate above), an empty or near-total whole-cell mask,
or a nucleus with no matching cell. Every candidate's per-image stats
also carry `nuclei_shape` (per-object solidity/extent/eccentricity
summaries from `cp_anywhere.object_shape_summary`) and the classical
pipeline's `pre_declump_foreground_fraction`, as caller-inspectable
diagnostics with no built-in cutoffs.

The accepted images are split into a tuning set and a held-out set.
Search and screening run only on the tuning images; after tuning, the
winning configuration is re-run on the held-out images, which it never
saw during tuning. Pass `acquisition_groups` (a map from image ID to a
group name, such as its plate) and images from the same acquisition
always land on the same side of the split, so held-out evidence comes
from acquisitions the search never touched. Without groups the split
only alternates the sorted image IDs. Every screening, tuning, and
held-out run records one evaluation row (image, phase, pipeline,
runtime seconds, failures) on `result.evaluations`, with the two sides
listed on `result.tuning_ids` and `result.validation_ids`. Pass
`max_field_seconds` to bound how long one image may take in a
candidate run; images that run longer fail that run with a "runtime
limit" failure and leave the search, which ends the run as
`"review_required"` if no candidate evidence remains.

`result.review` records accept/override/reject decisions
(`result.review.accept(reviewer=...)`, `.override(selected=..., ...)`,
`.reject(...)`) without altering the original automatic recommendation;
`result.save_review("review.json")` persists that audit trail.

## Search methods and set object policies

The classical search tries propagation, intensity and gradient watershed,
and distance-based cell expansion. It also tries cell threshold log
transforms, Otsu, Robust Background, and Li nuclear thresholds, and
shape- or intensity-based declumping. A threshold is not used for distance
expansion. Search is seeded and bounded by `trials`.

Set `nuclei_exclude_border=True` or `cells_discard_edge=True` to discard
objects touching the image edge. Both default to `False`. The nucleus and
cell policies are independent: a nucleus can remain after its cell is
removed. `nuclei_size_range_px=(0.6, 1.5)` keeps nuclei from 0.6 to 1.5
times the typical nucleus diameter, resolved in pixels for each field.
These limits stay fixed as the search changes how declumping works. If
there is no size estimate, supply `typical_diameter_um` and `pixel_size_um`.

## Fit to reference labels

Pass `reference={image_id: {"nuclei": nuclei_labels, "cells": cell_labels}}`
with entries for every accepted image. Use 2D nonnegative integer label
arrays on the same grid as the images, with zero for background. This mode
is for classical candidates. It selects nuclei first by one-to-one object
F1 at an intersection-over-union of 0.5. It holds those nuclei fixed and
selects cells by foreground Dice. The first cell trials compare the methods
at the same configuration before random tuning. Use `acquisition_groups` to
hold out entire acquisitions. `result.reference_scores` and the HTML report
show separate tuning and held-out means. A run without held-out fields has no
held-out score. Agreement with an automated reference is not accuracy
against hand labels.

You can also call `instance_f1` and `foreground_dice` directly from
`cp_anywhere.segmentation_metrics`.

For a selected classical configuration, `result.capability_ladder(...)`
measures agreement on the same images as you add border filters, fixed size
limits, and then your threshold overrides. It runs those settings without
refitting. This helps tell which change closed a gap without making that
change the default for other datasets.

## Seed and export CellProfiler settings

Pass `seed_cppipe="reference.cppipe"` to start from one enabled, linked
IdentifyPrimaryObjects and IdentifySecondaryObjects pair. Use their input
image names as the nuclear and cell channels. Supply those images after
any preprocessing in the pipeline. The first trial uses the saved Identify
settings; later trials vary searchable settings, not the saved size, border,
fill-hole, or declumping-scale policies. Supply `reference` in the same
call to fit against archived labels instead of ranking by plausibility.

Call `result.write_cppipe("tuned.cppipe")` to write the selected settings
back into a copy of the seed. Other modules stay in place. The JSON that
`result.save(...)` writes includes the effective Identify configuration.
This is not a way to export a learned model or to synthesize a pipeline
from scratch.

## Channel roles and targets

For a QuPath-style workflow, `cp_anywhere.auto_segment` in
`segmentation_plan.py` lets you declare what each input is instead of
naming AutoSegment's slots. Pass channel roles (`nuclear`, `membrane`,
`cytoplasmic`, `organelle`, `tissue_stain`, `unknown`) with the image key
for each, and the compartments you want (`nuclei`, `cells`, `cytoplasm`).
The layer maps those declarations onto the unchanged AutoSegment call,
records the plan it chose (selected method, parameters, reasons,
provenance, warnings), and computes nucleus-to-cell relationships.

Call `plan.segment(images, pixel_size_um=...)` to apply the same plan to
new images, and `plan.save("plan.json")` to record the plan, provenance,
measurements, and relationship table. The algorithms, defaults, and every
AutoSegment option are untouched; puncta and tissue-region targets,
brightfield/H&E stains, and fully parameterized plans raise
`NotImplementedError` naming the gap instead of guessing.

## The whole-cell log transform is on by default

The classical pipelines now run the whole-cell step with the log transform
(`cells_log_transform=True`). Before, the default was `False`, which is
CellProfiler's own setting. On every dataset with human whole-cell outlines
that I scored, the log transform raised F1 by 0.09 to 0.21 (see the benchmark
below). TissueNet was a tie, with every method below 0.08.

The default is a choice about AutoSegment's own runs. It does not change an
imported pipeline: when you seed AutoSegment from a `.cppipe` file, the
file's own `log_transform` value is kept. To get the old default back, pass
`cells_log_transform=False` in the overrides:

```python
pipeline = autosegment.ClassicalPipeline(overrides={"cells_log_transform": False})
```

Python, Rust and WASM share this default, and the shared checks run it.

## Uneven nuclear staining

Pass `pipelines=["classical", "classical_staining"]` to compare the two
classical candidates. The default remains `"classical"`.

The staining-aware candidate uses a log transform to reduce the influence
of bright nuclei on the global threshold. It smooths the image before
applying that threshold, so narrow dark bands are less likely to split a
nucleus. The amount of smoothing follows the nucleus diameter. Shape-based
watershed still separates touching nuclei.

This candidate does not correct for uneven background across the field.
Use the overlays on held-out fields to look for missed dim nuclei and
neighbors that merged. For consistent smoothing across pyramid levels,
give `pixel_size_um` and a known `typical_diameter_um` when available.

## Object size

Without a size, the classical search tunes `nuclei_min_diameter` in
pixels (4 to 16) and prefers whichever candidate finds more objects.
On a high-resolution image that cuts each nucleus into many tiny pieces,
and the run still ends as `selected`. On a real 2048 x 2048 DAPI field
(S-BIAD1323, 0.344 um per pixel) it found about 5,400 objects with a
median diameter of 1.5 um. The nuclei are about 14 um.

`auto()` now reads the typical nucleus diameter from the tuning images
(`object_size="auto"`, the default) and uses it three ways:

- The classical search tunes a scale (0.7 to 1.6) around that size, not
  a pixel diameter, so it works at any resolution.
- The score counts only objects of a plausible size (0.6 to 2 times the
  typical diameter). Fragments and merged blobs lower it.
- A candidate whose median object is under half the typical size
  (fragments) or over twice it (merged) fails a hard constraint.

On that field the new search finds about 1,065 nuclei with a median of
14.7 um.

```python
result = autosegment.auto(
    images,
    channels={"nuclei": "DAPI", "cells": "DAPI"},
    quality_profile=profile,
    pixel_size_um=0.344,  # one number, or a mapping by image ID
)
result.size.typical_diameter_um  # the evidence: 14.5
masks = result.segment(new_images, pixel_size_um=0.688)
```

- `pixel_size_um` makes the size a length. Then `segment()` works on new
  images at a different resolution if you pass their pixel size. Without
  `pixel_size_um`, all images are assumed to share one scale. Read it
  from the file with `cp_anywhere.ome`.
- `typical_diameter_um` states the size instead of estimating it. It needs
  `pixel_size_um`.
- The estimate uses only the tuning images, so the held-out images stay
  unseen. It needs at least three objects. If it finds none,
  `result.size.source` is `"none"` and the old size-less search runs.
  `object_size="off"` always runs the old search.
- `result.size` is saved in `segmentation-config.json` and shown in the
  report.

The size check only helps when nuclei are the main objects in the image.
It assumes one typical size, so a field with two very different nucleus
sizes can fail the constraint for the smaller kind.

## The StarDist (M2) nuclei candidate

StarDist uses the pretrained `2D_versatile_fluo` model on one 2D
fluorescent nuclei channel. It scales the image by its 1st and 99.8th
percentiles, then runs ONNX inference in Rust on the CPU. Existing
propagation and subtraction kernels produce the cell and cytoplasm
masks. Both AutoSegment candidates exclude all nucleus pixels from
cytoplasm. This does not change `IdentifyTertiaryObjects` defaults.

From a source checkout, enable the native feature:

```sh
uv run --frozen maturin develop --features stardist-model
```

Use `pipelines=["stardist"]` to evaluate only StarDist, or pass
`pipelines=["classical", "stardist"]` to compare both. If the feature is
absent, requesting StarDist raises an error; it does not fall back.
The model is included in the Python package. Inference needs no network
access, TensorFlow, or separate Python StarDist installation.

The initial probability and suppression thresholds (about 0.479 and
0.3) come from the pretrained model. The saved configuration includes
the model name and SHA-256. See `src/cp_anywhere/data/stardist/NOTICE.md`
for the model source, license, and conversion details.

The Rust decoder uses rasterized overlap for non-maximum suppression.
It can differ from upstream StarDist at boundaries or near suppression
thresholds. Tests exercise the real model on synthetic fluorescence
fields. They do not establish accuracy on a new assay. This integration
supports native CPU builds only; the browser API does not expose StarDist.

StarDist numbers its objects by ranking their scores. Two objects with nearly
equal scores can swap numbers on a different CPU, because the model's float
results round differently. The objects keep the same shapes. On an x86 Linux
runner, two objects of one test image swapped numbers and nothing else
changed. The frozen test labels were made on Apple silicon: the tests compare
numbers exactly there, and compare the objects only on other CPUs.

Run the opt-in checks with `uv run --frozen poe test-stardist`.

## The InstanSeg nuclei candidate

InstanSeg uses the pretrained `single_channel_nuclei` model (upstream
instanseg/instanseg, `instanseg_models_v0.1.2` release pin, model id
26423248\) on one 2D nuclei channel. It scales the image by its 0.1st and
99.9th percentiles (the model's own bioimage-io `scale_range` pin, with
eps 1e-6), then runs the ONNX fcn network in Rust on the CPU and applies
a native port of upstream's deterministic postprocessing: peak
local-maxima seeding on the seed map, per-centroid feature windows with
the pixel classifier, fragment cleanup, and an
intersection-over-minimum-area overlap merge. Cells and cytoplasm grow
classically, exactly like the other pipelines.

From a source checkout, enable the native feature:

```sh
uv run --frozen maturin develop --features instanseg-model
```

Use `pipelines=["instanseg"]` to evaluate only InstanSeg, or pass
`["classical", "instanseg"]` (or all three) to compare. If the feature is
absent, requesting InstanSeg raises `RuntimeError` naming the rebuild
command; it does not fall back. The models are included in the Python
package. Inference needs no network access, no torch, and no separate
Python InstanSeg installation.

InstanSeg's parameter search space is intentionally empty: the released
model's own graph freezes all of its postprocessing parameters
(`min_size`, `mask_threshold`, `seed_threshold`, `peak_distance`,
`overlap_threshold`, `fg_threshold`, `window_size`, `cleanup_fragments`)
to the model's saved v0.1.2 values, and the port reproduces upstream's
own published test output label-for-label. The saved configuration
records the model name, the shipped ONNX SHA-256, the upstream
TorchScript SHA-256, and the release URL. See
`src/cp_anywhere/data/instanseg/NOTICE.md` for the full provenance,
licensing (Apache-2.0 code and weights; CC0/CC-BY training datasets),
and the released-graph divergences from the v0.1.2 wheel sources the
port documents. Declared gap: upstream's cells-and-nuclei model variant
is not implemented; InstanSeg here always produces nuclei only.

Run the opt-in checks with `uv run --frozen poe test-instanseg`.

## The SplineDist nuclei candidate

SplineDist ships the pretrained `bbbc038_10` fluorescence-nuclei model
(upstream uhlmanngroup/splinedist, trained on DSB2018/BBBC038; weights
pinned to Zenodo record 7193306) on one 2D nuclei channel. It scales
the image by its 1st and 99.8th percentiles (upstream's csbdeep
normalizer default that the training run used, with csbdeep's eps
1e-20), reflect-pads to the network's 16-voxel divisibility exactly
like `SplineDistPadAndCropResizer`, then runs the ONNX graph in Rust on
the CPU (grid-(2,2)-compressed probability and 20-channel spline
control-point heads) and applies a native port of upstream's decode:
control points through the `phi` B3 basis into closed polygons,
bbox-windowed intersection-over-min-area non-maximum suppression
against the model's own thresholds, and probability-ordered
rasterization where higher-probability objects overwrite. Cells and
cytoplasm grow classically, exactly like the other pipelines.

From a source checkout, enable the native feature:

```sh
uv run --frozen maturin develop --features splinedist-model
```

Use `pipelines=["splinedist"]` to evaluate only SplineDist, or include
it alongside the other candidates. If the feature is absent, requesting
SplineDist raises `RuntimeError` naming the rebuild command; it does
not fall back. The model and its `phi` basis are included in the Python
package. Inference needs no network access, no TensorFlow, and no
Python splinedist installation.

SplineDist's parameter search space is intentionally empty: the shipped
model's own `thresholds.json` freezes the decode (`prob` 0.4775366187095642,
`nms` 0.3), and the native port reproduces upstream's real
`predict_instances` output label-for-label with those exact thresholds
(123-instance oracle in `crates/cp_anywhere/tests/splinedist_fixtures/`).
The saved configuration records the model name, the shipped ONNX
SHA-256, the upstream weights SHA-256, and the Zenodo source URL. See
`src/cp_anywhere/data/splinedist/NOTICE.md` for the full provenance
and licensing (BSD-3-Clause code; CC-BY-4.0 weights; StarDist/BSD-3
built). Declared gap: only the DSB2018 fluorescence-nuclei model is
shipped; upstream's H&E `conic` model variants exist but are not
implemented. SplineDist here always produces nuclei only.

Run the opt-in checks with `uv run --frozen poe test-splinedist`.

## The Cellpose nuclei candidate

Cellpose ships the pretrained nuclei CPnet model (`nucleitorch_0`,
hosted by the upstream maintainers at cellpose.org, cellpose 3.1.1.1
BSD-3-Clause pin) on one 2D nuclei channel. The port converts the
weights to a bundled ONNX graph, then mirrors the upstream `eval` path
end to end in Rust on the CPU: grayscale consolidation plus per-channel
1st/99th-percentile normalization, 224-pixel tiling with 10% overlap and
taper-weighted flow averaging, `follow_flows` Euler integration from the
11³ seeded-pixel grid, histogram-peak `get_masks` assignment, the flow
quality check (`remove_bad_flow_masks` at the default 0.4 threshold),
and hole filling plus a 15-pixel minimum size. Cells and cytoplasm grow
classically, exactly like the other pipelines.

From a source checkout, enable the native feature:

```sh
uv run --frozen maturin develop --features cellpose-model
```

Use `pipelines=["cellpose"]` to evaluate only Cellpose, or include it
alongside the other candidates. If the feature is absent, requesting
Cellpose raises `RuntimeError` naming the rebuild command; it does not
fall back. The model is included in the Python package. Inference needs
no network access, no torch, and no Python cellpose installation.

Cellpose's parameter search space is intentionally empty: the upstream
decode defaults (`cellprob_threshold` 0, `flow_threshold` 0.4,
`min_size` 15, `max_size_fraction` 0.4) are frozen so the port matches
the pinned oracle probes label-for-label where upstream's own runtime
allows it. Two declared, bounded gaps come from runtime float
differences rather than the port: the size-model rescale path may flip
single borderline pixels (cv2's implementation-dispatched resize
rounding), and a mask whose oracle flow error sits close to the QC
threshold may flip (measured on the tiled fixture; object count within
±1, under 5% of pixels). The saved configuration records the model
name, the shipped ONNX SHA-256, the upstream weights SHA-256, and the
source URL. See `src/cp_anywhere/data/cellpose/NOTICE.md` for the full
provenance and licensing — including the important training-data caveat:
the weights are BSD-3-Clause as redistributed upstream, but the
maintainers state Cellpose models were trained on CC-BY-NC-licensed
data, so commercial use needs your own upstream-position check.
Declared gap: only the nuclei model is shipped; the cyto/`cyto2`
variants and the SAM-family models are not implemented. Cellpose here
always produces nuclei only.

Run the opt-in checks with `uv run --frozen poe test-cellpose`.

## Search explicit classical candidates in Python, Rust, or WASM

Use `cp_anywhere.autosegment.search_classical` in Python, `autosegment::search`
in Rust, or `searchClassical` in the npm package. These entry points use the
same search. They take settings you supply rather than generating candidates.

For example, compare two ways to grow cells from one nucleus mask:

```python
from cp_anywhere.autosegment import search_classical

side = 20
nuclei = [
    0.9 if (r - 10) ** 2 + (c - 10) ** 2 <= 9 else 0.05
    for r in range(side)
    for c in range(side)
]
cells = [
    0.9 if (r - 10) ** 2 + (c - 10) ** 2 <= 36 else 0.05
    for r in range(side)
    for c in range(side)
]
threshold = {"threshold_method": "manual", "threshold_value": 0.5}
request = {
    "fields": [
        {"id": "field-1", "rows": side, "cols": side, "nuclei": nuclei, "cells": cells}
    ],
    "primary_candidates": [threshold],
    "cell_candidates": [
        {"method": "distance_n", "distance_to_dilate": 1.0},
        {"method": "propagation", "threshold": threshold},
    ],
}
result = search_classical(request)
```

The WASM function takes the same request as a JSON string and returns a JSON
string. Images and labels are flat arrays in row order. `selected` gives the
zero-based candidate indices; if no pair passes, `selected` is `null` and
`evaluations` reports why. `outcomes` contains the selected nucleus, cell, and
cytoplasm labels and thresholds for each field.

Set `group` on fields from the same acquisition group to keep them together.
The search tunes on alternating groups in sorted order and runs the chosen
settings on the rest. Add `reference: {nuclei, cells}` label arrays to every
field to fit against annotations. It then chooses nuclei by one-to-one F1 at
IoU 0.5 and cells by foreground Dice, with separate tuning and held-out scores.
Use safe integer label IDs when creating the JSON from JavaScript numbers.

To run Stage 0 before splitting the fields, supply
`quality: {profile, minimum_accepted}`. The profile has `blur_scale` (0 disables
blur measurements) and `flag`: a `name`, an `all` switch, a `skip` switch, and
`criteria` listing full measurement names and their `minimum` or `maximum`
bounds. Use `nuclei` and `cells` as the channel names, for example
`ImageQuality_PercentMaximal_nuclei`. The result's `stage0` contains each field's
decision, metrics, and reasons. Only passing fields enter the split; if too
few pass, the result is `review_required` and no candidates run.

Each plane uses `f64` by default. Set `nuclei_encoding` or `cells_encoding`
to `f32`, `u8`, `u16`, or `u32` to declare its original pixel format. Pass
unsigned pixels as raw counts, not scaled values. Stage 0 measures the raw
counts, while segmentation divides them by the largest value of that format.

Rust `autosegment::sample_parameters` and WASM `sampleAutoSegmentParameters`
draw settings from caller-supplied ranges and choices. They use the same
integer seed sequence as Python's `auto()`. For WASM, pass an object of named
ranges or choices as JSON and the absolute seed as a `Uint32Array` with the
least significant word first. For example, use `new Uint32Array([42])`
for seed 42. The sampler returns chosen settings, not a segmentation.

`search_classical` does not generate candidates. For that, use the full
workflow in the next section.

## Run AutoSegment in Python, Rust, or npm

Use Python's `auto_classical`, Rust's `autosegment::auto_with_models`, or npm's
`autoClassical` to run Stage 0 through Stage 2 from one Rust implementation.
Supply `fields` and `quality` as above, without the explicit candidate lists.
The workflow estimates nucleus size from the tuning fields, or you can supply
`typical_diameter_um` with `pixel_size_um`, or turn sizing off with
`object_size: "off"`. The result includes the quality decisions, tuning and
held-out field IDs, selected parameters, masks, and per-compartment summaries.
It gives the same labels and evidence as `cp_anywhere.autosegment.auto` for
the same input. The tests compare the two on synthetic and real data, and a
real Chromium run compares npm with Python.

What it covers:

- **Pipelines.** `classical`, the opt-in `classical_staining`, and the
  pretrained `stardist`, `instanseg`, `cellpose` and `splinedist` nuclei
  models. A pretrained pipeline needs a package built with its model feature.
  Python passes its packaged files. In npm and Rust, pass the model bytes as
  extra arguments after the request: `stardist`, `instanseg_fcn`,
  `instanseg_classifier`, `cellpose`, `splinedist`, `splinedist_phi`. Each file
  is checked against its SHA-256 pin before it runs. The npm package ships no
  weights.
- **Reference labels.** `reference` on each field fits against annotations, as
  above. It works with the classical pipelines only.
- **Raw pixels.** Set `nuclei_encoding` or `cells_encoding` as described above.
- **Seed `.cppipe`.** Pass the pipeline text as `cppipe`. It fixes the border
  and size policy and needs `pipelines: ["classical"]`. Pass `channels: {nuclei, cells}` to check the Identify input image names, and to name the
  channels in quality criteria.
- **Review state.** `review_mode: "required"` returns `awaiting_approval`.

The default seed is `42`. Python accepts any integer. In npm, pass an exact
JavaScript integer or an object with `negative` and `words`. The `words` array
holds the absolute value in 32-bit words, least significant first.

Save the result's `configuration` to apply the same parameters to new fields.
Pass it with `fields` to `apply_classical` in Python or Rust, or
`applyClassical` in npm. For a new field with a physical diameter, supply its
`pixel_size_um`. Replay does not run the quality gate or tune parameters. A
seeded configuration carries its `.cppipe` text. Both npm entry points take and
return JSON strings.

Then:

- `export_cppipe(configuration)` in Python, or `exportCppipe` in npm, writes
  the selected settings into a copy of the seed `.cppipe` text.
- `capability_ladder(request)` or `capabilityLadder` scores a saved classical
  selection against reference labels after each cumulative change: the saved
  settings, border handling, a size filter, and threshold changes.
- `renderReport`, `reviewApply`, `newReview`, `segmentationConfigJson` and
  `segmentationConfigJsonFor` (also in `_native`) write `report.html`,
  `review.json` and `segmentation-config.json`. The caller supplies each
  timestamp. The text matches `AutoSegmentResult.report`, `save_review` and
  `save` byte for byte. In npm, pass JSON text rather than objects when a number
  such as `1.0` must stay a float, because `JSON.stringify` writes it as `1`.

`max_field_seconds` limits the time one field may take for one candidate. It
works in all three, and the failure text has the same form. The measured
times depend on the machine, so two runs can differ. The browser build reads
`performance.now()`. The `device` option of `auto()` accepts only `"cpu"`, so
the shared form has no such option.

To plan from channel roles and target compartments, as `segmentation_plan.auto_segment`
does, use `plan_classical` in Python (from `cp_anywhere.segmentation_plan`) or
`planClassical` in npm. Each image lists its channels in order, with `name`,
`pixels` and an optional `encoding`. Channels that are not mapped to a target
still go through the quality gate. The result is the plan document: plan,
provenance, selection, warnings, parent-child links, measurements and
diagnostics, plus the label planes under `objects`. Pass
`cp_anywhere_version` and `recorded` in npm, because a browser build has
neither. A seed outside the 64-bit range comes back as `negative` and 32-bit
`words`.

The npm package is about seven times larger with the pretrained pipelines
(about 4.5 MB packed, 15 MB unpacked) because it includes the ONNX runtime.

## Compare whole-cell methods on fixed nuclei

The search's blind score is weak for whole cells. With the nuclei fixed, its
count term stops changing, so it mostly rewards cell coverage near 50 percent
of the field. That says nothing about whether an outline follows the cell
stain. `compare_cell_methods` is an opt-in step that ranks whole-cell methods
on the same nuclei, so only the cell step changes.

```python
comparison = result.compare_cell_methods(
    images, reference=reference
)  # reference is optional
comparison.report("cells.md")
print(comparison.recommendation)
```

- Nuclei are segmented once per field. Each method runs on them with and
  without the log transform, so you can see what each one adds. Pass
  `settings=[{...}]` to add candidates with other `cells_*` values.
- To hold known nuclei fixed, such as manual masks or output from another
  tool, pass `nuclei={field: labels}`. They are used as given, so no border or
  size rule edits them. The Rust and WASM request takes the same labels as
  `fixed_nuclei`, one plane per field.
- The border rule is `ObjectPolicy`, set before the search. It is not
  searched. Cells cut off by the image border are left out of every check.
- The baseline is where the search started, not the winner. A candidate is
  never adopted on its own.
- Cells are split into isolated and touching, from the fixed nuclei (another
  nucleus within `crowded_spacing` nuclear diameters, default 3), so every
  candidate is judged on the same cells. A gain in one class with a loss in
  the other is marked `review`. A class with fewer than 20 cells is not
  judged.
- Without reference masks, the checks use the cell-stain image. Signal is
  every pixel above Otsu's threshold of the log image. The proposed score is
  the mean of three parts, each from 0 to 1: one minus spill (mask area with
  no stain), the share of the outer edge on a steep gradient, and the in-cell
  gradient relative to the image mean. Missed signal (stain just outside the
  mask) is reported but not scored.
- With reference masks, it adds foreground Dice, one-to-one F1, and counts of
  split and merged reference cells for each class. A candidate that scores
  better but adds splits or merges is marked `review`. It also reports how
  well the current score and the proposed score rank the candidates compared
  with reference F1.

The checks run in the shared Rust core. Python calls them through
`_native.cell_field_checks`, `cell_reference_matches` and
`assemble_cell_comparison`. WASM exposes `cellFieldChecks`,
`cellReferenceMatches`, `assembleCellComparison` and `compareCellCandidates`,
and Rust has the same functions in `cp_anywhere::autosegment::cell_compare`.
`compareCellCandidates` and `compare_cell_candidates` segment nuclei once, run
each candidate, and compare, so Rust and WASM callers need no Python. The
Markdown report is written by the Python wrapper.

### How well the proposed score works

`scripts/validation/cell_score_benchmark.py` scores 47 candidates (the method
grid plus 40 random settings) on each dataset and compares rankings with the
reference. `scripts/validation/build_cell_benchmark.py` builds BBBC007, BBBC020 and the
TissueNet subset from their public archives. The weights are fixed and equal.
They were not fitted to the reference masks. Dropping the missed-signal part
was chosen after looking at the first four datasets below. TissueNet was added
afterward, so it is a held-out check.

| Dataset                        | Reference                      | F1 rank: current | F1 rank: proposed | Pick gain: current | Pick gain: proposed | Best possible |
| ------------------------------ | ------------------------------ | ---------------: | ----------------: | -----------------: | ------------------: | ------------: |
| RxRx19a, 16 sites              | CellProfiler pipeline output   |             0.22 |              0.76 |              +0.13 |               +0.30 |         +0.34 |
| RxRx19a plate 25, 24 sites     | CellProfiler pipeline output   |             0.15 |              0.71 |              +0.09 |               +0.26 |         +0.31 |
| BBBC007, 10 fields             | hand-drawn outlines            |             0.61 |              0.47 |              +0.10 |               +0.03 |         +0.17 |
| BBBC020, 20 fields             | hand-drawn outlines            |             0.90 |              0.90 |              +0.10 |               +0.10 |         +0.13 |
| TissueNet, 8 fields (held out) | Cellpose masks, hand-corrected |             0.25 |              0.52 |              +0.01 |               +0.01 |         +0.02 |
| HeLaCytoNuc test, 268 fields   | manual masks                   |             0.80 |              0.81 |              -0.00 |               +0.02 |         +0.06 |

Rank is the Spearman correlation with reference F1. Pick gain is the mean F1
change over the baseline when a score picks among the baseline and six random
candidates.

TissueNet is a poor fit for whole-cell methods that grow out from nuclei. Many
reference cells have no nucleus in the plane, and the methods find about 40
percent as many nuclei as there are reference cells, so every candidate scores
below 0.08 F1. The F1 ranks there rest on small differences. Rank by
foreground Dice is clearer: 0.68 for the proposed score, and -0.62 for the
current score, which prefers the candidates that cover less of the reference.
The nuclear size is set to 12 px in the dataset manifest, because Otsu's size
estimate merges clumped nuclei.

The proposed score does much better on the dense RxRx19a data and no better on
the two sets with hand-drawn outlines. The RxRx19a references are pipeline
output, not hand-corrected masks, so that result shows agreement with that
pipeline. On BBBC007 the proposed score picks a worse candidate more often
than the current score (23 percent of draws against 11 percent). So the new
score stays opt-in, and the baseline-first verdicts decide what to review.
Before you promote it, check it on a hand-reviewed set of isolated, touching
and dim cells from plates the search did not see.

### HeLaCytoNuc: human masks, staged

HeLaCytoNuc (DOI 10.14278/rodare.3001, CC BY 4.0) has HeLa cells with DAPI
nuclei and phalloidin, 268 test fields of 520 by 696 pixels. Its test split is
the only one with manual masks. The published train and validation masks come
from CellProfiler, so they are not human labels and are not used here. The
test split is used only to score. Nothing in AutoSegment was fitted to it.
`scripts/validation/build_cell_benchmark.py helacytonuc` builds it from the
archives, and `scripts/validation/check_cell_masks.py` repeats the checks below.

What the files mean, checked on all 268 fields:

- **Channels.** Red is the cytoplasm stain, blue is the nuclei, and green is
  empty. Each stain is brighter under its own mask than under the other one.
- **Cytoplasm masks include the nucleus.** 99 percent of nuclear pixels sit
  inside a cell mask, so they are whole-cell masks. Cytoplasm without the
  nucleus is a separate step.
- **Alignment.** The masks fit the images. Manual masks are off by one pixel
  up or down in about 40 percent of the fields and the average shift is 0.15
  pixel, which is hand-drawing noise, not a shift. CellProfiler's masks fit in
  every field where it found cells.
- **Pairing.** Manual nucleus and cell labels are numbered separately, so they
  must be matched by overlap. 13 percent of manual cells (2,705 of
  20,408) have no annotated nucleus, 724 hold more than one, and 206 nuclei
  sit outside every cell. CellProfiler cells are secondary
  objects of its own nuclei, so each has exactly one nucleus with the same
  label. CellProfiler found 16,171 nuclei where the manual masks have 18,954,
  and it found none in two fields.
- **A data defect.** Masks are 8-bit, so labels wrap in fields with more than
  255 objects. Fields 2495, 2497 and 2608 had one label on several far-apart
  objects. The builder splits them by connectivity. An object whose label
  wrapped to a multiple of 256 is missing and cannot be recovered.

The stages are scored apart, as F1 at IoU 0.5 with a 95 percent interval over
fields (`scripts/validation/cell_stage_benchmark.py`):

| Stage                                                             |         AutoSegment |                        CellProfiler |
| ----------------------------------------------------------------- | ------------------: | ----------------------------------: |
| Nuclei against manual nuclei                                      | 0.858 (0.842-0.872) |                 0.911 (0.889-0.930) |
| Cells from the manual nuclei, baseline                            |               0.691 |                                     |
| Cells from the manual nuclei, best candidate (`propagation, log`) | 0.783 (0.770-0.796) | 0.812 (0.788-0.834), its own nuclei |
| End to end, baseline                                              |               0.640 |                                     |
| End to end, best candidate (`propagation, log`)                   | 0.732 (0.715-0.748) |                               0.812 |

- The log transform adds about 0.09 F1 to every method, more than the choice
  of method does. In these tables, "baseline" is `propagation` without it,
  which was the default when they were made. It is now `propagation, log`.
- With the manual nuclei, no candidate reaches CellProfiler's own result. A cap
  also applies: no method that grows cells from nuclei can find the 13
  percent of cells that have none. Scored only on cells that have a nucleus,
  the best candidate gets 0.837.
- Given CellProfiler's nuclei, `propagation, log` matches CellProfiler's cells
  with F1 0.872 and Dice 0.974. The foreground nearly matches. The borders
  between touching cells are what differ.

Choosing a candidate without a reference, against 47 candidates:

| Reference and nuclei                    | F1 rank: current | F1 rank: proposed | Pick gain: current | Pick gain: proposed | Harm: current | Harm: proposed | Best possible |
| --------------------------------------- | ---------------: | ----------------: | -----------------: | ------------------: | ------------: | -------------: | ------------: |
| Manual cells, AutoSegment nuclei        |             0.80 |              0.81 |             -0.003 |              +0.023 |          0.51 |           0.27 |        +0.056 |
| Manual cells, manual nuclei             |             0.78 |              0.86 |             -0.011 |              +0.023 |          0.49 |           0.25 |        +0.053 |
| CellProfiler cells, AutoSegment nuclei  |             0.79 |              0.80 |             +0.011 |              +0.042 |          0.51 |           0.27 |        +0.081 |
| CellProfiler cells, CellProfiler nuclei |             0.80 |              0.76 |             +0.010 |              +0.033 |          0.49 |           0.32 |        +0.084 |

Harm is the share of draws, from the baseline and six random candidates, where
the pick loses more than 0.02 F1.

- The proposed score picks better than the current one in all four settings.
  The current score picks no better than the baseline on the manual masks and
  loses more than 0.02 F1 in half the draws. The proposed score still loses in
  a quarter to a third of them.
- Ranking agreement with F1 is about the same for both scores. By foreground
  Dice the current score ranks better (0.92 against 0.82).
- On the seven grid candidates, the proposed score's rank agreement with F1 is
  0.89 against 0.49 for the current score.
- Every candidate the step marks `worse` was worse on the reference, with a
  mean F1 loss of 0.35. It never marks one `better`. The best candidate,
  `propagation, log`, comes out as `review`, because it raises the count of
  merged reference cells in the isolated class from 1,274 to 3,028 while its
  F1 rises. In a sample of fields, 57 percent of the merged reference cells
  had no annotated nucleus, against 15 percent of all cells. So the merge
  check partly counts cells that nucleus-seeded methods cannot separate. The
  step still keeps the baseline and sends you to the overlays, as designed.

CellProfiler's masks are one tool's output on these images. Agreement with
them shows how close AutoSegment is to that pipeline, not that either is right.

## What this module intentionally does not do yet

- No acquisition-group (plate/well/batch) calibration inside Stage 0 --
  callers calibrate their own profile.
- The Stage 4 report has the plan's section structure (image-quality
  gate, decision summary, parameter search, human review,
  reproducibility) but not yet the full literature technique catalog,
  response-surface plots, or a failure-crop gallery.
- No external validation against expert-reviewed ground-truth masks.

See the Stage 1-2 notes above for what is and is not implemented.
