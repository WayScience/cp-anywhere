# Python API

```{eval-rst}
cp_anywhere.api
-------------------
.. automodule:: src.cp_anywhere.api
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
cp_anywhere.io
-------------------
The simplest entry point for files on disk: :func:`cp_anywhere.io.measure_files`
accepts TIFF/OME-TIFF, PNG, or saved NumPy array paths (or already-loaded
arrays) directly and returns a tidy ``pandas.DataFrame``, instead of
requiring images to be pre-converted to NumPy arrays first.

.. automodule:: src.cp_anywhere.io
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
cp_anywhere.segment
-------------------
Object segmentation includes :func:`cp_anywhere.identify_primary_objects`,
:func:`cp_anywhere.identify_secondary_objects`, and
:func:`cp_anywhere.identify_tertiary_objects`. The native implementations
use the corresponding CellProfiler modules as
the compatibility oracle -- see
`segmentation coverage <project-docs.html#segmentation-coverage-dashboard>`_
for the declared scope and verification status. Threshold-only
parameter search can use :func:`cp_anywhere.evaluate_thresholds` (batch
threshold evaluation with no labeling), and
:func:`cp_anywhere.object_shape_summary` reduces the oracle-verified
``AreaShape_*`` columns to per-object summary statistics for any label
array.

.. automodule:: src.cp_anywhere.segment
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
Radial intensity
----------------
:func:`cp_anywhere.measure_intensity_distribution_channels` measures several
channels on the same label image. It computes the radial bins once and
returns the same CellProfiler columns as separate calls for each channel.

.. automodule:: src.cp_anywhere.intensity_distribution
   :members: IntensityDistributionResult, measure_intensity_distribution, measure_intensity_distribution_channels
```

```{eval-rst}
cp_anywhere.projection
----------------------
.. automodule:: src.cp_anywhere.projection
   :members: FeatureProjection, project_features, rank_features
```

```{eval-rst}
cp_anywhere.models
------------------
.. automodule:: src.cp_anywhere.models
   :members: ModelRegistry, ModelInfo, ModelSegmentation, ModelError
```

```{eval-rst}
cp_anywhere.single_cell_report
------------------------------
.. automodule:: src.cp_anywhere.single_cell_report
   :members: ReportField, ReportOptions, ReportBuild, build_single_cell_report
```

```{eval-rst}
OME metadata
------------
:mod:`cp_anywhere.ome` reads the pixel size and channel labels from OME-Zarr
and OME-XML metadata, without reading any pixels. Pass the pixel size to
:class:`cp_anywhere.SizeConfig` so one object size in micrometers works at
every pyramid level.

.. automodule:: src.cp_anywhere.ome
   :members:
```

```{eval-rst}
Segmentation preview
--------------------
Use :func:`cp_anywhere.preview_segmentation` to inspect object boundaries over
a grayscale image or view labels as filled colors. This is a 2D display helper,
not an implementation of the CellProfiler desktop window or a pipeline module.

.. automodule:: src.cp_anywhere.preview
   :members:
```

```{eval-rst}
cp_anywhere.cppipe
-------------------
Importing real CellProfiler ``.cppipe`` pipeline files
(:func:`cp_anywhere.load_pipeline`) -- see
`CellProfiler pipeline import <project-docs.html#cellprofiler-pipeline-cppipe-import>`_
for the declared scope and every explicit gap.

.. automodule:: src.cp_anywhere.cppipe
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
Batch processing
----------------
Apply one translated pipeline to complete, independent image sets. Batch
processing does not replace single-field or individual module calls.

.. automodule:: src.cp_anywhere.batch
   :members:
```

```{eval-rst}
Optional feature families
--------------------------
Two feature families come from separate, optional Python packages:
ZedProfiler for 3D (z-stack) per-object features, and DoGScope for
whole-image quality columns. Both are installed as extras
(``pip install "cp-anywhere[zedprofiler]"`` and
``pip install "cp-anywhere[dogscope]"``) and raise an ``ImportError``
naming the extra when called without the package. They are not
CellProfiler modules and carry no CellProfiler-parity claim, and they
are Python-only by design -- the feature source is itself a separate
Python package, so there is no Rust core or WASM port (a named
exception to this project's cross-compatibility rule).
```

```{eval-rst}
cp_anywhere.volumetric
----------------------
:func:`cp_anywhere.measure_volumetric` runs ZedProfiler's 3D feature
extractors -- intensity, volume size and shape, neighbors, texture,
granularity, and two-channel colocalization -- over one field's
channels and compartments, and returns a :class:`MeasurementResult` so
the columns land in the same SQLite/DuckDB/Parquet tables as every
other family.

.. automodule:: src.cp_anywhere.volumetric
   :members:
```

```{eval-rst}
cp_anywhere.dog
---------------
:func:`cp_anywhere.measure_dog` runs DoGScope's SIFT
difference-of-Gaussians blob search over each 2D channel and returns
whole-image quality columns (``DoG_<Measure>_<ImageName>``) in a
:class:`MeasurementResult` under the ``"Image"`` scope.

.. automodule:: src.cp_anywhere.dog
   :members:
```

```{eval-rst}
cp_anywhere.morphem
-------------------
Optional MorphEm embeddings: :func:`cp_anywhere.measure_morphem` embeds
every object of every compartment through the pinned MorphEm ViT-Small
graph (one 384-dim vector per channel per object) into a
:class:`MeasurementResult`. Nothing ships or downloads the model: the
native kernel is behind the opt-in ``morphem-model`` Cargo feature and
the pinned graph comes from your own path or
:func:`cp_anywhere.fetch_morphem_model`.
The same native kernel backs WASM, so native, browser, oracle fixtures,
and Python agree within the fixtures' cross-engine gate. Install the
feature with ``maturin develop --features morphem-model`` in a checkout. The default
output carries one ``MorphEm_FeatureNNN_<Channel>`` column per embedding
dimension; ``wide=True`` instead returns :class:`MorphemEmbeddings`, one
fixed-size 384-vector column per channel with its own
:func:`cp_anywhere.read_morphem_embeddings` Parquet round trip.

:func:`cp_anywhere.measure_sammed3d` is the 3D analogue over the pinned
SAM-Med3D ``sam_med3d_turbo`` graph (uni-medical, Apache-2.0), also
behind the opt-in ``sammed3d-model`` Cargo feature and never downloaded
unless you ask (``fetch_sammed3d_model`` verifies the SHA-256 before
saving). Per labeled object it prompts the graph with a foreground point
at the object centroid and returns the five output-token embeddings
(``SAM3D_FeatureNNNN_<Channel>``) plus the four IoU logits
(``SAM3D_IoULogit{i}_<Channel>``, see the
:ref:`optional families section above for the family rules <optional
feature families>`).

.. automodule:: src.cp_anywhere.warehouse

.. automodule:: src.cp_anywhere.morphem
   :members:
```

```{eval-rst}
Image quality gate
------------------
Stage 0 of AutoSegment: every image is compared against a ``QcProfile``
built from a real, pinned CellProfiler pipeline's
``MeasureImageQuality``/``FlagImage`` pair, or from explicit
caller-calibrated criteria. Decisions carry reason codes and override
provenance; nothing here is an invented universal image-quality
standard. See
`AutoSegment <project-docs.html#autosegment-image-quality-pipeline-selection-and-reporting>`_
for the full stage descriptions.

.. automodule:: src.cp_anywhere.quality
   :members:
```

```{eval-rst}
AutoSegment
-----------
One call runs the quality gate, splits accepted fields into tuning and
held-out sets (never sharing an acquisition when ``acquisition_groups``
is given), picks a candidate pipeline, tunes its parameters with a
seeded search, re-checks the winner on held-out fields, applies the
selected configuration to new images, and writes offline reports and
``"classical"`` is always available; ``"stardist"``, ``"instanseg"``,
``"cellpose"``, and ``"splinedist"`` need the opt-in ``stardist-model``,
``instanseg-model``, ``cellpose-model``, and ``splinedist-model``
native builds respectively and raise rather than
falling back silently.

.. automodule:: src.cp_anywhere.autosegment
   :members:
```
