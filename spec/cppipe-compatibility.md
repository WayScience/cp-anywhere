# CellProfiler `.cppipe` pipeline import

## What this is

`cp_anywhere.load_pipeline(path)` parses a real CellProfiler `.cppipe`
text file and translates the settings of every module this project
implements (`IdentifyPrimaryObjects`, `IdentifySecondaryObjects`,
`IdentifyTertiaryObjects`,
`MeasureImageIntensity`, `MeasureObjectIntensity`, `MeasureObjectSizeShape`,
`MeasureGranularity`, `MeasureObjectIntensityDistribution`,
`MeasureTexture`, `MeasureColocalization`,
`MeasureObjectNeighbors`, `ExportToDatabase`,
`CorrectIlluminationCalculate`, `CorrectIlluminationApply`, `ImageMath`,
`OverlayOutlines`, `MeasureImageQuality`, `FlagImage`, and `SaveImages`)
into this project's own configuration.
Supported configuration can be reused without manual re-entry.
The limits below apply to each module.
Import success does not imply full CellProfiler execution or automatic output.

**This is an executor for a subset of CellProfiler.**
File-matching/organization modules (`Images`, `Metadata`,
`NamesAndTypes`, `Groups`, and anything else not explicitly listed
above) are recognized and skipped -- reported in
`Pipeline.skipped_modules`, never silently dropped -- not executed.
For 3D binary surface area, the importer reads voxel spacing from
`NamesAndTypes` revision 8 without running that module.
The caller supplies already-loaded image arrays by the same names the
pipeline's own modules reference (`cp_anywhere.io`/`cp_anywhere.cli`
already handle loading files by name; replicating CellProfiler's own
file-matching/grouping rules is out of scope).

`inspect_pipeline(path)` reports each module separately. It distinguishes
disabled modules, caller-managed I/O, unsupported modules, unsupported
configuration, and missing object dependencies. Declare caller-supplied
object names and diagnostic names when inspecting a pipeline that uses them.
The check does not validate image inputs or pixel data.
Within image preparation, `ImageMath` (revision 5, single-image `None` operation,
exponent 1) and both illumination modules run in file order. `ImageMath` uses
float32 input and supports the input factor, output factor, addend, clipping,
and NaN replacement. Other operations, measurement operands, and masks are
outside this subset. The executor does not interleave image preparation with
segmentation or measurement.

## The `.cppipe` text format (verified, not guessed)

The classic `.cppipe` text format -- `CellProfiler Pipeline: ...`
header, then one block per module (`ModuleName:[attr:'val'|...]`
followed by indented, strictly *positional* `Label:Value` setting
lines) -- was confirmed by generating real pipeline files with the
pinned CellProfiler 4.2.8 oracle
(`cellprofiler_core.pipeline.io._v5.dump`, the real serializer) and
reading their literal text (`scripts/cppipe/generate_fixtures.py`),
not reverse-engineered from reading the loader's source alone. Every
setting's label is decorative and discarded -- only its position in
the module's declared `settings()` order matters, exactly matching
real CellProfiler's own loader.

`.json`-extension pipeline files (a separate, newer serialization in
`cellprofiler_core.pipeline.io._v6`) are **not** supported; `.cppipe`
is the format CellProfiler's own GUI and essentially every shared
pipeline in the wild uses.

## Why no CellProfiler dependency, and why only the current revision

This importer has **no CellProfiler dependency** at all (it ships as
part of `cp_anywhere` itself). Replicating arbitrary older pipeline
files would require re-implementing every supported module's own
`upgrade_settings` version-migration chain -- years of legacy-format
branches per module -- which this project deliberately does not do.

Instead, `load_pipeline` accepts only the **current**
`variable_revision_number` for each supported module (the exact value
the pinned CellProfiler 4.2.8 oracle itself writes: `15` for
`IdentifyPrimaryObjects`, plus its embedded `Threshold` sub-module's
own `threshold_setting_version` of `12`; `10` for
`IdentifySecondaryObjects` (sharing the same `threshold_setting_version`
tail); `4` for `MeasureObjectIntensity` and `MeasureImageIntensity`;
`3` for `MeasureObjectNeighbors`) and raises `cp_anywhere.CppipeError`,
naming the unsupported revision, for anything older -- never a silent,
partial, or guessed translation. Re-opening and re-saving the pipeline
in a current CellProfiler upgrades it to the supported revision.

## `IdentifyPrimaryObjects`: settings mapping

Every setting `IdentifyPrimaryObjects.settings()` declares (34 total
at revision 15: `ImageSegmentation`'s `x_name`/`y_name`, 14 of the
module's own settings, `threshold_setting_version`, then
`Threshold.settings()[2:]`'s 17 settings) maps directly to
`cp_anywhere.identify_primary_objects`'s own parameter, using the same
display-string vocabulary CellProfiler's own module constants declare
(`UN_*`/`WA_*`/`FH_*`/`LIMIT_*` in `identifyprimaryobjects.py`;
`TS_*`/`TM_*`/`O_*`/`RB_*` in `threshold.py`) -- see
`spec/segmentation-modules.md` for `cp_anywhere`'s own side of this
mapping. `threshold_scope` selects whether `global_operation` or
`local_operation` is the active threshold method (matching
CellProfiler's own `Threshold.threshold_operation` property exactly);
`limit_choice="Erase"` maps to `maximum_object_count=<value>`,
`"Continue"` to `maximum_object_count=None`.

### `IdentifyPrimaryObjects` explicit gaps

- **`Use advanced settings? = No`** ("basic mode"). This is not a
  cosmetic GUI toggle: real CellProfiler's own `run()` branches on
  `self.basic` (`not use_advanced`) to *override* several saved
  settings at run time regardless of their literal saved values
  (always auto-threshold-correct, always fill holes at both stages,
  always declump with Intensity/Intensity, never erase on an object
  count limit, and more -- confirmed directly in
  `cellprofiler/modules/identifyprimaryobjects.py`'s `run()`/
  `separate_neighboring_objects()`). Replicating this would mean a
  second, parallel execution path, not a settings translation; an
  explicit error is raised instead. Re-save with "Use advanced
  settings?" set to Yes.
- **`unclump_method = "Laplacian of Gaussian"`.** `cp_anywhere`'s
  `unclump_method` has no `"log"` value at all (see
  `spec/segmentation-modules.md`'s own declared gap for this).
- **`threshold operation = "Measurement"`** (a per-image threshold
  read from an upstream measurement column). Not implemented by
  `cp_anywhere`'s segmentation core at all.

## `IdentifySecondaryObjects`: settings mapping and explicit gaps

Every setting `IdentifySecondaryObjects.settings()` declares (28 total
at revision 10: `ImageSegmentation`'s `x_name`/`y_name`, 8 of the
module's own settings, `threshold_setting_version`, then the *same*
17-setting `Threshold.settings()[2:]` tail `IdentifyPrimaryObjects`
also carries) maps to `cp_anywhere.identify_secondary_objects`'s own
parameters (`spec/segmentation-modules.md` has `cp_anywhere`'s own
side). `x_name` becomes `primary_object` (the object set this step
grows around, resolved against a translated `IdentifyPrimaryObjects`
step's output in the same pipeline -- `CppipeError` naming the object
set if it isn't one); `y_name` becomes `output_object`; `image_name`
becomes `input_image`.

`Propagation`, `Watershed - Image`, and `Watershed - Gradient` all use the
same threshold configuration as `IdentifyPrimaryObjects`. Only
`Propagation` uses `regularization_factor`. `Watershed - Image` floods
inverted intensity and `Watershed - Gradient` floods the Sobel gradient
magnitude (`numpy.abs(scipy.ndimage.sobel(img))` with scipy's defaults --
axis `-1`, symmetric edge clamp, float64 pixel data) within the threshold
foreground and seed mask, both reusing the crate's
skimage-exact-FIFO watershed with the module's full 3x3 connectivity.
`Distance - N` uses `distance_to_dilate` and does not threshold the image.
`fill_holes` applies to all four methods.

`wants_discard_edge = Yes` maps to `discard_edge=True`. After mapping grown
objects to retained primary IDs, the step removes every secondary object that
touches the border. It renumbers survivors in ascending order of overlapping
primary IDs, even when `wants_discard_primary = No`. The primary labels do not
change. For the direct Python API, a supplied mask uses its four-connected
border instead of the image perimeter.

Secondary seeds come from the primary result's `unedited_labels`, not
`small_removed_labels`. Edge-touching seeds remain even if primary
filtering excluded them; other seed pixels survive only where kept
primary labels are nonzero. Grown labels are mapped to final primary
IDs by overlap, so filtering and renumbering do not erase valid cells.
Hole filling changes background only and preserves nested foreground
objects. Secondary results retain `small_removed_labels` before this
mapping and border discard for downstream neighbor geometry. CellProfiler
4.2.8 uses the same plane for secondary `unedited_labels`.

`fixtures/cppipe/secondary_regressions/` covers interior exclusions,
border competition, oversized primaries, renumbering, nested objects,
and all neighbor measurement columns against real reference runs.
`fixtures/cppipe/secondary_border_discard/` covers border removal and ID
renumbering with Propagation and Watershed - Image, including mask borders.
`fixtures/cppipe/secondary/identify_secondary_objects_watershed_gradient.*`
replays the real Watershed - Gradient oracle run (Rust, wrapper, and
`Pipeline.run()` levels).

### `IdentifySecondaryObjects` explicit gaps

- **`method = "Distance - B"`.** Not implemented by `cp_anywhere`'s
  segmentation core at all; `CppipeError` names the unsupported method.
- **`wants_discard_primary = Yes`** with **`wants_discard_edge = Yes`**.
  Import rejects this combination because creating the additional, filtered
  primary object set is not supported. When border discard is off, the
  associated-primary setting is inactive.

## `IdentifyTertiaryObjects`: settings mapping and limits

Revision 3 stores four settings: larger objects, smaller objects,
output name, and `shrink_primary`. The importer maps these to
`TertiaryObjectsStep` without changing their order or values.
`Pipeline.run()` resolves the object names, subtracts the smaller
objects, and makes the output available to measurement modules.

Both `shrink_primary = Yes` and `No` are supported. `Yes` retains the
smaller objects' one-pixel, eight-connected outline. `No` removes every
smaller-object pixel. Output labels preserve the larger objects' IDs,
even when subtraction leaves gaps in the numbering.

The second item returned by `Pipeline.run()` contains secondary and
tertiary results. No fourth return item is added. Inputs must already
share a nonempty 2D grid. CellProfiler crop/resize metadata and automatic
parent, child-count, and location measurements are not implemented here.

The two real CellProfiler fixtures in `fixtures/cppipe/tertiary/` cover
both shrink settings. Tests compare every label and downstream mean
intensity with the reference output.

## `MeasureObjectSizeShape`: settings mapping and limits

Revision 3 has three settings: the object list, `calculate_zernikes`,
and `calculate_advanced`. All 25 standard 2D columns, all 30 Zernike
columns, and all 53 advanced columns are implemented in the shared
Rust core, native Python, and WASM. Each imported module's flags apply
only to its own requested object sets; columns are merged with other
measurements without sharing flags across compartments.

3D shape measurement is an explicit gap. For sparse label IDs the
reference packs different shape columns inconsistently, so the integrated
API does not copy it: each object's values go in the row of its own ID and
IDs with no pixels are NaN. It never shifts a row or renumbers the output
objects. See `docs/size-shape.md` for the API,
nonfinite-value rules, and native/browser reproduction commands.

## `MeasureGranularity`: settings mapping and limits

Revision 4 has seven settings: the image list, "measure within
objects?", the object list, both subsampling factors, the structuring
element radius, and the spectrum length. 2D granularity spectra
(image-level and per-object) are implemented in the shared Rust core,
native Python, and WASM as a standalone `measure_granularity` call --
not a `measure()` family, since its per-scale result shape and
per-image settings do not fit that unified contract. Every listed
image is measured independently; results merge into the same
`MeasurementResult` under real CellProfiler's own
`Granularity_<scale>_<image name>` feature names.

A 1-row or 1-column image is an explicit gap: real CellProfiler's own
module divides by `(dimension - 1)` while rescaling its working image
and raises `ZeroDivisionError` there, confirmed live against the
pinned reference -- there is no oracle value to match. See
`docs/granularity.md` for the API, the resampling/erosion/
reconstruction algorithm, the real-CellProfiler `Image(..., convert=True)` precision contract intensity measurements must match,
and native/browser reproduction commands.

## `Measure*` modules: settings mapping and explicit gaps

Per `spec/compatibility.md`'s own declared scope:

- **`MeasureObjectIntensity`**: `images_list`/`objects_list` (CellProfiler's
  `", "`-joined `ListSubscriber` serialization, confirmed against a real
  saved pipeline) map directly; no settings outside this scope exist.
- **`MeasureImageIntensity`**: `images_list` maps directly.
  `wants_objects = Yes` ("Measure the intensity only from areas
  enclosed by objects?") is an explicit gap (object-restricted
  `MeasureImageIntensity` is out of `cp_anywhere`'s declared scope);
  `wants_percentiles`/`percentiles` are accepted but have no effect --
  `cp_anywhere.measure`'s `image_intensity` family always computes its
  fixed, declared percentile columns (`spec/features.yaml`) regardless
  of this module's own percentile setting.
- **`MeasureObjectNeighbors`**: any self-paired object set supports
  `distance_method = "Adjacent"`. With `wants_excluded_objects = Yes`,
  translated primary and secondary results supply `small_removed_labels`;
  tertiary results use their final labels, as CellProfiler does. These
  diagnostic layers are module-specific: the primary layer already had
  border filtering, while the secondary layer retains pre-filter grown
  labels. Diagnostic IDs are matched to final IDs by pixel overlap.
  Counts, touching percentages, distances, and angles use diagnostic
  geometry. Closest-object numbers and relationship rows use retained
  IDs. An object set supplied only as a raw array has no diagnostic layer;
  requesting excluded-object geometry for it raises `CppipeError`.
  Cross-object-set neighbors are not supported. The other two methods,
  `"Expand until adjacent"` and `"Within a specified distance"`, are 2D only.

### Real-world coverage note

In a survey of 10 published WayScience pipelines, 7 requested secondary
border discard, 4 used `OverlayOutlines`, 2 ran `MeasureImageQuality`, and
1 ran `FlagImage`. The settings used in these blocks now translate.
Nine files import as written. `Phenotypic_severity_and_variance` still
requests an unsupported single-table database export. One of the nine
imported files skips `RunCellpose`, so import does not imply that its
required labels will be produced. These totals describe import checks,
not end-to-end runs on the ten studies' images.

## `MeasureObjectNeighbors`: "Expand until adjacent"

`distance_method = "Expand until adjacent"` (CellProfiler's own
`D_EXPAND`) is translated into `MeasurementStep.wants_expand = True`
and threaded through `measure(..., neighbors_expand=[...])`. Real
CellProfiler's own algorithm: every background pixel of the object's
geometry (`neighbors_full_objects` when supplied, else its own kept
labels) is first assigned the label of its nearest foreground pixel
(a Euclidean nearest-label fill -- real CellProfiler's own
`scipy.ndimage.distance_transform_edt(labels == 0, return_indices=True)` then `labels[i, j]`, oracle-verified against
real scipy; see `scripts/reference/generate_neighbors_expand.py` and
`fixtures/neighbors_expand/*.json`), and then the exact same
touching/relationship-edge detection used for `"Adjacent"` runs on
that fully covered label image. Object centers and the closest-
object/distance/angle columns are unaffected -- they always use the
original, unexpanded geometry, matching real CellProfiler's own
`run()` (it only reassigns a local variable, never
`objects.small_removed_segmented` itself). Feature columns get an
`_Expanded` suffix instead of `_Adjacent`
(`Neighbors_PercentTouching_Expanded`, etc. -- CellProfiler's own
`S_EXPANDED` scale string). 2D only: a 2D+3D mixed pipeline's 3D scope
would need volumetric nearest-label fill, an explicit, out-of-scope
gap (raises a clear error naming the scope).

## `MeasureObjectNeighbors`: "Within a specified distance"

The parser saves the positive integer `Neighbor distance` in
`MeasurementStep.neighbors_distance`. Each module runs with its own distance
and excluded-object setting, in file order. The seven columns use the distance
as their suffix (for example, `Neighbors_NumberOfNeighbors_5`). Neighbor counts
use the specified disk radius; percent touching uses a radius half a pixel
larger. Closest-object measurements are not restricted by that radius.
Python's direct API accepts `neighbors_distances={"Cells": 5}`. In WASM,
`measureJson` accepts the same map; `measureWithOptions` accepts it as a JSON
string in its final optional argument.

## `MeasureObjectIntensityDistribution`, `MeasureTexture`, `MeasureColocalization`: settings mapping and limits

All three are 2D-only ports of real CellProfiler 4.2.8 modules (their
3D volumetric modes are explicit gaps, consistent with every other
module in this project), each implemented as a standalone
`cp_anywhere.measure_*` call -- not a `measure()` family -- with its
own real-reference fixtures and its settings translated by
`load_pipeline`:

- **`MeasureObjectIntensityDistribution`** (revision 6): multiple object
  and bin groups are supported in saved order. In the parsed step, `objects`
  lists the object sets; `bin_count`, `wants_scaled`, and `maximum_radius`
  still describe the first bin group. `additional_bin_groups` lists any
  remaining groups. As in CellProfiler 4.2.8, all groups use the first
  group's distance normalization, while the last unscaled group writes
  the shared `Overflow` columns. Duplicate bin counts, heatmap groups,
  and center choices other than `"These objects"` are rejected.
  The radial oracle fixtures replay the saved JUMP measurement settings and
  mixed scaled/unscaled groups on synthetic 2D planes with sparse labels.
  Run `python -m scripts.parity.compare_cppipe --radial-groups` after building
  the Python extension and WASM package to check all three runtimes.
- **`MeasureTexture`** (revision 7): the "Hidden" scale count
  validates the number of trailing "Texture scale to measure"
  settings; any number of scales is supported. Image-wide texture
  genuinely never applies the image mask in real CellProfiler
  (`run_image` has no mask parameter) -- this port replicates that
  quirk exactly, documented rather than "fixed".
- **`MeasureColocalization`** (revision 5): the full `do_all`/five
  individual `do_*` flag surface, all three `fast_costes` modes
  (`Faster` bisection, `Fast`, and `Accurate` linear search), and the
  real `Correlation_{Feature}_{img1}_{img2}` column names including
  the asymmetric Correlation/Slope pair orientation from
  `get_image_pairs()`. The port shares one `costes_scale_max` across
  every pair in a call (real CP resolves per-pair via `get_scale`);
  pass the largest bit-depth scale when your images differ. 3D is an
  explicit gap. Float32 images follow NumPy's float32 rules for the
  whole-image sums, products, comparisons and the Costes line, checked
  against CellProfiler on real BBBC007 crops
  (`fixtures/colocalization_float32/`). The one exception is the
  whole-image `Slope`: CellProfiler solves it with a float32 LAPACK
  routine (relative error up to about 3e-3 on real fields), while this port
  returns the exact float64 solution.

One shared behavior all measurement modules depend on: `Pipeline.run()`
hands every measurement the same pixel data real CellProfiler's
`ImageSet` holds -- `Image(..., convert=True)` semantics (integer
pixels rescaled to `[0, 1]` float32, floats downcast to float32),
replicated by `_cp_converted_pixels`. Segmentation keeps the raw
arrays because `identify_primary_objects` applies that same integer
rescale itself while thresholding (its own oracle-verified numerics).

## `ExportToDatabase`: settings mapping and limits

`ExportToDatabase` (revision 28) is translated into an
`ExportToDatabaseStep`, not merged into `measure()`'s own combined
call -- it is a terminal write action, not a measurement, and real
CellProfiler itself only runs it once at the end of a pipeline (often
after every image in an experiment), not per image the way
`Pipeline.run()` operates. Call its own `step.write(result, path)`
once you have accumulated whatever `MeasurementResult`(s) you want
exported. Only a deliberately narrow slice of this very large, mostly
MySQL/CellProfiler-Analyst-oriented module is supported -- see
`spec/database-export.md`'s own section and `ExportToDatabaseStep`'s
docstring for the full list of explicit, rejected-at-translation-time
gaps (MySQL, the default combined-object-table modes, table prefixes,
the CPA properties file, the relationship table, per-image
aggregates). `load_pipeline` validates the real module's four
"Hidden:" group counts (image/group-field/filter-field/
workspace-measurement groups) to confirm the settings list's total
length, but never reads their content -- none of that is implemented.

## Illumination correction: configuration and limits

`CorrectIlluminationCalculate` revision 2 maps its 23 positional fields to
`IlluminationCalculateStep`.
The importer supports `Each` mode and five smoothing methods:
`No smoothing`, `Median Filter`, `Gaussian Filter`, `Fit Polynomial`, and
`Smooth to Average`.
It rejects Convex Hull, Splines, and both `All` modes.
The standalone `calculate_illumination_across` API supplies shared-function
calculation without CellProfiler's cycle scheduling.
Retained averaged/dilated image configuration has no effect.

`CorrectIlluminationApply` revision 5 maps repeated four-field image groups
and two trailing clipping flags to `IlluminationApplyStep`.
Each group identifies the source, output, correction image, and divide/subtract method.

`Pipeline.run()` calculates correction images before application, segmentation,
and measurements.
It groups calculation and application modules rather than preserving arbitrary
interleaving from the source pipeline.
A later calculation that depends on an earlier application is therefore not supported.
The runner also does not return intermediate correction images.
`spec/illumination.md` gives the standalone API and numerical evidence.

## `OverlayOutlines`: render derived images

Revision 4 draws ordered object outlines on a 2D grayscale or RGB image,
or on a blank image sized to the first object set. It supports color and
grayscale output, inner/outer/thick lines, both brightness choices, and
multiple outline groups. Colors accept `#RRGGBB` and basic named colors.
The result is a float32 image. Dense label planes can be supplied by name;
volumes, other channel counts, and overlapping labels within one object set
are outside this subset.

The executor renders after segmentation and measurement. An overlay can use
an earlier overlay as its background. Background and object producers must
precede the overlay in the file. Overlay outputs cannot feed other executable
modules. Python callers can retrieve them from `Pipeline.run_detailed(...).derived_images`;
an explicit `SaveImagesStep.write` can then save a supplied overlay array.

## `MeasureImageAreaOccupied` and `MeasureImageSkeleton`

`MeasureImageAreaOccupied` revision 5 reads the mode and two name lists.
Supported modes are `Binary Image`, `Objects`, and `Both` on 2D arrays and
3D ZYX volumes.
Binary images must have zero and one as their prepared pixel values.
Object sets use retained labels and may have sparse IDs. The outputs are
`AreaOccupied_AreaOccupied_<name>`, `AreaOccupied_Perimeter_<name>`, and
`AreaOccupied_TotalArea_<name>` under `Image`. The object mode rounds each
label's perimeter before summing. This is distinct from merging all
objects into one binary image. The 3D features are `VolumeOccupied`,
`SurfaceArea`, and `TotalVolume` with the same prefix and suffix. Volume
columns count voxels. For binary images, surface area uses the pipeline's
relative spacing or defaults to unit spacing. Object surfaces use unit
spacing and are rounded for each label before summing. Object parent-image
spacing and masks are outside scope.

`MeasureImageSkeleton` revision 1 takes a named, prepared 2D or 3D skeleton
image. It measures the foreground as supplied; it does not thin an image
or execute `MorphologicalSkeleton`. It reports `Skeleton_Branches_<name>`
and `Skeleton_Endpoints_<name>` under `Image`. The branch count is a count
of branch pixels, not of separate branches. The port preserves the
pinned reference's running-sum and truncation behavior for these counts.

Both modules run via `.cppipe` in Python, native Rust, and WASM. They are
not part of the original `measure()` family selector.

## Overlap and object skeleton measurements

`MeasureImageOverlap` revision 5 compares two same-grid binary images or
volumes. It reports F-factor, precision, recall, true and false positive
and negative rates, Rand index, and adjusted Rand index under `Image`,
with names ending in the test image name. CellProfiler lays a 3D volume
out as a tall 2D array before labeling regions for the Rand scores; this
is not a 3D connected-component measurement. With `Calculate EMD: Yes`
and `Penalize missing` set, the module also reports
`Overlap_EarthMoversDistance_<test image>`. The EMD cost is the integer
floor of the Euclidean distance, capped at `Maximum distance`; it is
checked exactly against the CellProfiler oracle on generated sweep cases.
Both point-decimation choices run. K Means clusters the combined masked
foreground above the cap. At or below the cap it uses the original points.
Settings below 100 use the CellProfiler default of 250. K Means matches the
checked fixtures from CellProfiler 4.2.8 with scikit-learn 1.3.2 and
single-threaded arm64 OpenBLAS. Other BLAS builds or thread counts can
break numerical ties differently and change the reported distance.
Image masks intersect both inputs the way CellProfiler's own
image masks do: supply boolean masks per image name to `run` /
`run_detailed`; shapes must match, and different-size inputs without a
mask reproduce CellProfiler's crop-mask error messages.

`MeasureObjectOverlap` revision 2 reports the same named scores for two
same-grid 2D label arrays. Each pixel has at most one label in each array.
The object module uses CellProfiler's dominant matches and can return
`NaN` for undefined scores. Column names end in the truth and test object
set names, in that order. It also reports
`Overlap_EarthMoversDistance_<truth>_<test>` under the same settings,
with the same point-decimation behavior as the image module. Crop metadata
from the Crop/Align modules is not carried through the pipeline runner;
matching CellProfiler's error messages is tested.

`MeasureObjectSkeleton` revision 3 accepts a 2D binary skeleton image and
a same-grid seed label array. Both dimensions must be at least two.
It can fill holes up to the chosen positive pixel area before thinning.
It reports the number of trunks, non-trunk branches, and branch ends, plus
skeleton length outside the dilated seeds. Values are per seed label,
with rows for gaps up to the maximum label ID.

`Branchpoint image?: Yes` additionally renders a named 2D RGB branchpoint
image with the pinned module's exact color conventions: plain background
is black, seeds' vicinity is 0.1-weighted gray, farther endpoints are
blue, farther branch and trunk pixels are red or green, and endpoints
entirely inside a one-pixel-wide dilated seed region are white. The
values are checked exactly against the oracle in
`tests/cppipe/test_optional_measurement_outputs.py`. `Export graph?: Yes`
additionally builds the pinned
module's vertex and edge tables from a caller-supplied 2D intensity
image (which must be on the skeleton grid but also need not be a
MorphologicalSkeleton output). Each `PipelineRunResult.skeleton_graphs`
entry holds the two CSV texts; write them with `SkeletonGraph.write()`
to explicit, distinct paths, or use `derived_images` for the rendered
image (the runner never writes files).

All three run through imported `.cppipe` pipelines. They do not change
the default `measure()` family selector.

## `MeasureImageQuality` and `FlagImage`

`MeasureImageQuality` revision 6 supports 2D and 3D grayscale images, including
binary images and caller-supplied masks. It reports the blur
metrics (FocusScore, LocalFocusScore, PowerLogLogSlope, Correlation per
spatial scale), the saturation metrics (PercentMaximal, PercentMinimal), the
intensity metrics (TotalArea, TotalIntensity, MeanIntensity, MedianIntensity,
StdIntensity, MADIntensity, MaxIntensity, MinIntensity), the seven global
threshold methods with their Otsu variants and the MoG object fraction, and
the optional acquisition scale. Volumes report `TotalVolume` instead of
`TotalArea` and omit `PowerLogLogSlope`, like CellProfiler. `All loaded images` uses the caller's original
named image planes. Use `Select...` for a subset or to exclude caller-supplied
label arrays. Supply the original acquisition scale as metadata, not as a
pixel multiplier. Missing acquisition scale yields `NaN`.

The threshold column names follow CellProfiler: `ImageQuality_ThresholdOtsu_2W_<image>`,
`..._3BS` (three classes, middle class to the background, minimizing the sum
of entropies), `..._ThresholdMoG_<image>_<fraction percent>`, and
`ImageQuality_Threshold<Method>_<image>` for the methods without variants.
Two groups that would write the same column name are rejected, like
CellProfiler's own validation. `Use all thresholding methods?: Yes` expands
to CellProfiler's fifteen variants per image.

CellProfiler's `MeasureImageQuality` only applies global automatic thresholds.
Adaptive and per-object scopes, `Manual`, and `Measurement` are not part of
this module's supported configuration. To reproduce its post-run mean,
median, and standard deviation for each threshold, pass all per-image values
to the experiment summary API. See [Batch analysis](../docs/batch.md) for the
Rust, Python, and WASM entry points. Single-field runs do not emit `Experiment`
columns.

`FlagImage` revision 5 supports all four sources: whole-image lower and
upper bounds; the average of one object measurement across all objects;
per-object bounds over all objects ("Measurements for all objects in each
image"); and CellProfiler Analyst rules files (parsing, `allow_fuzzy` name
matching, scoring, and the selected class). The Classifier source is
rejected. Both any-fail and all-fail grouping and optional field skipping
are supported, and "Ignore flag skips on last cycle?" drops a skip request
on the last image set of a group.

A flag that runs before segmentation sees image columns only. A flag that
follows a measurement module, or that reads per-object measurements, runs
once the measurement table exists; the runner rejects modules that would
measure or prepare images after such a flag (only more `FlagImage`,
`SaveImages`, and `ExportToDatabase` steps may follow it). A skip keeps the
image measurements and flags computed so far, but stops later steps. Rules
text is passed at run time, keyed by file name: Python reads the rules file
named by the pipeline from `rules_directory` (or, by default, the folder
that holds the pipeline), and the browser passes the text instead, because
it has no filesystem. CellProfiler Analyst classifier files stay
unsupported.

The CellProfiler oracle checks the new power spectrum slope at `2e-6` absolute
and relative tolerances for FFT rounding differences. Flag decisions are exact
on the tested cases. Existing cross-runtime tolerances are unchanged.

## `SaveImages`: explicit writes, not automatic pipeline output

Revision 16 has 18 positional fields and maps to `SaveImagesStep`.
The importer accepts `Image`, `Single name` or `From image filename`, and TIFF/PNG/JPEG/NPY output.
It rejects mask/cropping output, movie stacks, HDF5, and other naming methods.

The plan records `image_name` (the array to save) and `file_image_name` (the original image that supplies the name).
For a step that names `DNA` as its source, `step.resolve_filename({"DNA": "field.ome.tif"})` uses the value of CellProfiler's `FileName_DNA` measurement.
It removes only the last extension, adds the configured literal suffix if enabled, and appends the output extension.
It rejects missing source names and paths supplied instead of basenames.
`step.write_to_directory(image, directory, source_filenames={"DNA": "field.ome.tif"})` applies those settings and returns the written path.

`step.write(image, path)` writes a caller-supplied array to an explicit destination.
Its overwrite check respects the imported `overwrite` flag.
`effective_bit_depth` honors the imported depth for TIFF and forces 8-bit
conversion for PNG/JPEG.
TIFF honors lossless compression. NPY bypasses conversion.
The direct `save_array` API instead uses the caller's explicit bit depth.

`Pipeline.run_detailed()` exposes corrected arrays but does not execute save steps.
Rust and WASM expose the plan and leave file writes to the host.
The plan keeps `pathname` for inspection; the caller supplies the destination directory.
The importer rejects metadata substitution in names, first- or last-cycle output, filename measurements, and source subfolder creation.
`spec/illumination.md` records the full current scope and reproduction commands.

## A combined-measurement superset, not a subset

`cp_anywhere.measure()` has no per-module feature-subset switch: one
call computes every declared feature for every named image against
every named object. `Pipeline.run()` unions every translated
intensity and neighbor module's requested image/object names into a single
`measure()` call. Size/shape modules run separately with their own flags
and object selection, then merge their named columns into that result. If a real pipeline deliberately measures only some
image/object combinations (e.g. `MeasureObjectIntensity` with just
`DNA` against `Cells`, deliberately *not* `Actin` against `Cells`),
`cp_anywhere`'s output is a **superset**: every value the source
pipeline explicitly requested is present and correct, but extra
columns for combinations it didn't request may also appear. This is
not claimed as an exact column-set match, only a correctness guarantee
for everything that *was* requested.

## Reproduce

```sh
PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/venv/bin/python \
  scripts/cppipe/generate_fixtures.py   # writes fixtures/cppipe/
PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/venv/bin/python \
  scripts/cppipe/generate_secondary_fixture.py   # writes fixtures/cppipe/secondary/

PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/venv/bin/python \
  scripts/cppipe/generate_tertiary_fixtures.py
PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/venv/bin/python \
  scripts/cppipe/generate_overlay_outlines.py

uv run --frozen pytest tests/cppipe
```
