# CellProfiler pipeline (`.cppipe`) import

`cp_anywhere.load_pipeline(path)` reads a real CellProfiler `.cppipe`
file and translates the settings of every module this project
implements (`IdentifyPrimaryObjects`, `IdentifySecondaryObjects`,
`IdentifyTertiaryObjects`,
`MeasureImageIntensity`, `MeasureObjectIntensity`, `MeasureObjectSizeShape`,
`MeasureGranularity`, `MeasureObjectIntensityDistribution`,
`MeasureTexture`, `MeasureColocalization`,
`MeasureObjectNeighbors`) into `cp_anywhere`'s own configuration -- an
existing pipeline's settings for those modules carry over 1-for-1,
with no manual re-entry.

```python
import cp_anywhere

pipeline = cp_anywhere.load_pipeline("my_pipeline.cppipe")
segmentations, derived_objects, measurement = pipeline.run(
    {"DNA": dna_image, "Actin": actin_image}
)
```

The second result contains both secondary and tertiary object sets.
For example, `derived_objects["Cytoplasm"].labels` contains the tertiary
labels. The return value remains a three-item tuple.

This is a **settings importer, not a full pipeline execution engine**:
file-matching/organization modules (`Images`, `Metadata`,
`NamesAndTypes`, `Groups`, ...) are recognized and skipped --
`pipeline.skipped_modules` lists them -- not executed; you supply
already-loaded image arrays by name, same as `cp_anywhere.measure`.
The importer reads the 3D spacing settings from `NamesAndTypes` revision 8
for surface area of binary volumes, without running its file-matching rules.

Every out-of-scope setting (an older pipeline revision, "basic mode",
a non-`"Adjacent"` `MeasureObjectNeighbors` distance method, an
unimplemented `IdentifySecondaryObjects` method, and a handful more)
raises `cp_anywhere.CppipeError` naming the exact setting, rather than
silently mis-translating it -- see `spec/cppipe-compatibility.md` for
the full settings-mapping table, every explicit gap, and how it is
verified (real, oracle-generated `.cppipe` fixtures in
`fixtures/cppipe/`, checked in `tests/cppipe/test_cppipe_import.py`
against the pinned CellProfiler 4.2.8 oracle's own segmentation output
on the same test image). The CLI also accepts a pipeline directly:

```sh
cp-anywhere --pipeline my_pipeline.cppipe --image DNA=dna.tif --output result.json
```

`Watershed` (revision 3) accepts a 3D grayscale surface, an unsigned integer
marker image, and an optional mask image in Markers mode. Distance mode
takes a 3D grayscale surface and generates its own seeds. Both modes support
advanced `Shape` and `Intensity` declumping with volumetric seed dilation.
`Intensity` needs a named grayscale reference volume with the surface shape.
Python's `run_detailed().watershed` returns named ZYX label arrays. Rust and
WASM return flat named label buffers in `watershed` and their shapes in
`object_shapes`. The labels can feed downstream measurement steps. The
Distance mode `Downsample` setting averages along Y and X, never Z.

## Additional measurement families

- Area occupied (`MeasureImageAreaOccupied`, revision 5) reports foreground area, perimeter, and total area for 2D inputs, or `VolumeOccupied`, `SurfaceArea`, and `TotalVolume` for 3D inputs. It accepts binary images, labeled object sets, or both. Look for `AreaOccupied_<feature>_<name>` under `measurement.features["Image"]`. For 3D binary images, `SurfaceArea` uses the pipeline's relative voxel spacing when available; the volume columns still count voxels. Object perimeters and surfaces are rounded separately before summing. Object surfaces use unit spacing; object parent-image spacing and masks are not yet supported.

- Image skeleton (`MeasureImageSkeleton`, revision 1) reports branch pixels and endpoints for a supplied 2D or 3D skeleton. Look for `Skeleton_Branches_<name>` and `Skeleton_Endpoints_<name>` under `measurement.features["Image"]`. This module measures an existing skeleton; it does not create one.

- Image overlap (`MeasureImageOverlap`, revision 5) compares a binary segmentation with a reference on the same 2D or 3D grid. It reports F1 (`Ffactor`), precision, recall, error rates, and Rand scores. For example, `Overlap_Precision_Test` gives the fraction of foreground test pixels that agree with the reference.

- Object overlap (`MeasureObjectOverlap`, revision 2) compares two sets of labels on the same 2D grid. It accounts for which objects overlap, not just whether a pixel is foreground. Image-level columns include `Overlap_Recall_Truth_Test` and `Overlap_AdjustedRandIndex_Truth_Test`.

- Object skeleton (`MeasureObjectSkeleton`, revision 3) gives each seed object four measurements: trunk count, non-trunk branch count, endpoint count, and length outside the dilated seeds. Supply a 2D binary skeleton and same-grid seed labels. For example, `measurement.features["Cells"]["ObjectSkeleton_NumberTrunks_Skel"]` reports trunks for each cell. The module can fill small holes.

Optional outputs, verified against CellProfiler 4.2.8:

- With `Calculate EMD: Yes`, both overlap modules report `Overlap_EarthMoversDistance_...`. The score measures the cost of moving foreground pixels to match the reference. Both K Means and Skeleton can reduce the number of points used for this calculation. K Means clusters the combined foreground when it exceeds `Maximum # of points`. If you enter a value below 100, the module uses 250, as CellProfiler does. If you set `Penalize missing: Yes`, each unmatched pixel adds `Maximum distance` to the score.
- With `Branchpoint image?: Yes`, MeasureObjectSkeleton renders a named 2D RGB branchpoint image with the pinned color conventions: plain background is black, the seeds' vicinity is 0.1-weighted gray, farther endpoints are blue, farther branch and trunk pixels are red or green, and endpoints entirely inside a one-pixel-wide dilated seed are white. Retrieve it from `run_detailed(...).derived_images`.
- With `Export graph?: Yes`, MeasureObjectSkeleton also builds the pinned module's vertex and edge tables from a caller-supplied 2D intensity image on the skeleton grid. Each `run_detailed(...).skeleton_graphs` entry is a `SkeletonGraph` carrying the two CSV texts; write them to explicit, distinct paths with `graph.write("vertices.csv", "edges.csv")`. The runner itself never writes files.

These families run through imported pipelines and are checked against CellProfiler 4.2.8 reference values. They do not change what `measure()` returns by default.

## Image quality and flagging in a pipeline

An imported `MeasureImageQuality` step reports focus, saturation, intensity,
acquisition scale, and global thresholds for 2D and 3D grayscale images.
It accepts binary images and respects image masks. Like CellProfiler, it
reports `TotalVolume` instead of `TotalArea` in 3D and omits `PowerLogLogSlope`
for volumes.

The module supports all seven global threshold methods, including the two-
and three-class Otsu variants and the MoG object fraction. The module does not
offer adaptive or per-object thresholds, Manual, or Measurement. The
experiment summary API computes the mean, median, and standard deviation of
each threshold across image sets.

An imported `FlagImage` step can flag on a whole-image measurement, on the
average of an object measurement, on per-object bounds, or on CellProfiler
Analyst rules files, including `allow_fuzzy` name matching and the selected
rules class. The Classifier source is rejected. `Ignore flag skips on last cycle?` drops a skip request on the final image set of a `run_batch` run.

A flag placed after measurement modules runs once those measurements exist, and
the runner rejects measurement or image-preparation modules after such a flag.
Python reads the rules file named in the pipeline from `rules_directory` (by
default, the folder holding the pipeline) and stores the text in
`pipeline.rules_text`; the browser passes the same text as run options, because
it has no filesystem.
