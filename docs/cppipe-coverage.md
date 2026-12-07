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

## Additional measurement families

- Area occupied (`MeasureImageAreaOccupied`, revision 5) reports foreground area, perimeter, and total area for 2D binary images, labeled object sets, or both. Look for `AreaOccupied_AreaOccupied_<name>`, `AreaOccupied_Perimeter_<name>`, and `AreaOccupied_TotalArea_<name>` under `measurement.features["Image"]`. Object perimeters are rounded separately before summing. 3D and parent-image masks are not supported.

- Image skeleton (`MeasureImageSkeleton`, revision 1) reports branch pixels and endpoints for a supplied 2D or 3D skeleton. Look for `Skeleton_Branches_<name>` and `Skeleton_Endpoints_<name>` under `measurement.features["Image"]`. This module measures an existing skeleton; it does not create one.

- Image overlap (`MeasureImageOverlap`, revision 5) compares a binary segmentation with a reference on the same 2D or 3D grid. It reports F1 (`Ffactor`), precision, recall, error rates, and Rand scores. For example, `Overlap_Precision_Test` gives the fraction of foreground test pixels that agree with the reference.

- Object overlap (`MeasureObjectOverlap`, revision 2) compares two sets of labels on the same 2D grid. It accounts for which objects overlap, not just whether a pixel is foreground. Image-level columns include `Overlap_Recall_Truth_Test` and `Overlap_AdjustedRandIndex_Truth_Test`.

- Object skeleton (`MeasureObjectSkeleton`, revision 3) gives each seed object four measurements: trunk count, non-trunk branch count, endpoint count, and length outside the dilated seeds. Supply a 2D binary skeleton and same-grid seed labels. For example, `measurement.features["Cells"]["ObjectSkeleton_NumberTrunks_Skel"]` reports trunks for each cell. The module can fill small holes.

Optional outputs, verified against CellProfiler 4.2.8:

- With `Calculate EMD: Yes`, both overlap modules also report `Overlap_EarthMoversDistance_...`, an integer-ground-truth transport cost in the units of `Maximum distance`. With `Penalize missing: Yes`, unmatched foreground is penalized at that distance. Both the K Means and Skeleton point-selection methods run; values below the pinned module's "Maximum # of points" floor (100) silently revert to 250, exactly like CellProfiler's own settings. K Means with more foreground than the cap needs scikit-learn's KMeans and raises; Skeleton decimation scales to any count.
- With `Branchpoint image?: Yes`, MeasureObjectSkeleton renders a named 2D RGB branchpoint image with the pinned color conventions: plain background is black, the seeds' vicinity is 0.1-weighted gray, farther endpoints are blue, farther branch and trunk pixels are red or green, and endpoints entirely inside a one-pixel-wide dilated seed are white. Retrieve it from `run_detailed(...).derived_images`.
- With `Export graph?: Yes`, MeasureObjectSkeleton also builds the pinned module's vertex and edge tables from a caller-supplied 2D intensity image on the skeleton grid. Each `run_detailed(...).skeleton_graphs` entry is a `SkeletonGraph` carrying the two CSV texts; write them to explicit, distinct paths with `graph.write("vertices.csv", "edges.csv")`. The runner itself never writes files.

These families run through imported pipelines and are checked against CellProfiler 4.2.8 reference values. They do not change what `measure()` returns by default.

## Image quality and flagging in a pipeline

An imported `MeasureImageQuality` step can also report intensity metrics
(TotalArea, TotalIntensity, Mean, Median, Std, MAD, Max, Min) and global
thresholds (Otsu with its two- and three-class variants, MoG, Background,
RobustBackground, RidlerCalvard, Kapur, MCT), beside the blur, saturation,
and scaling metrics. Column names follow CellProfiler, including the Otsu
variant suffixes (`2W`, `3BS`, and so on) and the MoG object fraction. The
adaptive and per-object threshold scopes, and the Manual and Measurement
methods, are rejected. The post-run per-image-set threshold summaries are a
named gap: a single-field run has no image-set history.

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
