# Size and shape measurements

`MeasureObjectSizeShape` is available in Rust, Python, and WASM for 2D labels
and 3D labels with unit voxel spacing. The reference is CellProfiler 4.2.8
with scikit-image 0.21.0 and centrosome 1.2.3.

```python
from cp_anywhere import measure

result = measure(
    {"DNA": dna_image},
    {"Cells": cell_labels},
    families=["object_size_shape"],
    size_shape_calculate_zernikes=True,
    size_shape_calculate_advanced=False,
)
```

The family measures each supplied object set, without using image intensity
or the image mask. Images are still required by the shared `measure` API.
The original three default families are unchanged: request
`object_size_shape` explicitly to add shape columns.

## Columns and settings

All columns have the `AreaShape_` prefix. For 2D labels, the module supplies:

- 25 standard columns: area, perimeter, axes, eccentricity, orientation,
  center coordinates, bounding boxes, form factor, extent, solidity,
  compactness, Euler number, radii, convex area, Feret diameters, and
  equivalent diameter.
- 30 Zernike columns, orders 0 through 9. Enabled by default, matching
  CellProfiler's `calculate_zernikes` setting.
- 53 advanced columns: spatial, central and normalized moments, Hu moments,
  the inertia tensor and its eigenvalues. Disabled by default, matching
  CellProfiler's `calculate_advanced` setting.

For 2D labels, the two flags select 25, 55, 78, or 108 columns. Undefined values
remain NaN or infinity, rather than becoming zero. The normal result
serialization and export methods retain their existing nonfinite-value
rules. An empty object set still has the selected schema with empty arrays.

For 3D labels in ZYX order, the module supplies 17 standard columns: volume,
surface area, major and minor axis lengths, XYZ centers, bounding-box volume
and XYZ bounds, extent, Euler number, and equivalent diameter. Bounds include
the minimum and exclude the maximum. Volume counts voxels. Surface area uses
the reference's level-zero marching cubes and does not close surfaces at the
image boundary. Euler number uses 26-connected foreground.

The Zernike flag has no effect in 3D. The advanced flag adds
`AreaShape_Solidity`: the object voxel count divided by the voxel count in
its convex hull. For single voxels, lines, and other objects with coplanar
voxel centers, CellProfiler returns positive infinity. The port preserves
that value and leaves unused label IDs as NaN.

The `.cppipe` importer accepts revision 3. Its three settings are the
object list, Zernike flag, and advanced flag. Each imported module keeps
its own settings and object selection, even when a pipeline measures
Nuclei, Cells, and Cytoplasm with different flags.

## Limits

- 3D size and shape use voxel coordinates. CellProfiler 4.2.8 does not
  apply `NamesAndTypes` spacing to this module. Nonempty volumes
  with singleton axes or a label that fills its entire surface crop raise
  errors rather than returning a substitute surface area.
- The 3D minor axis can differ for rank-deficient objects. For the two-voxel
  diagonal in the oracle, the reference returns about `1.08e-7`; this port
  returns zero. The tests record this difference separately.
- Object IDs may have gaps. The real reference then packs its columns
  inconsistently: Zernike columns have a slot for every ID up to the largest,
  and every other column holds one value per present object. The low-level
  Rust routines preserve that behavior for numerical comparison. The public
  measurement API does not: it measures the objects as if they were numbered
  1 to n in ID order, which changes no per-object value, then writes each
  value in the row of its own ID. IDs with no pixels are NaN in every column.
  No row is shifted, and no input object is renumbered in the output. On real
  BBBC007 cytoplasm objects with gaps, every present object matches the
  reference (see `docs/cellprofiler-speed.md`).
- Zernike values depend on the minimum enclosing circle of each object, which
  uses `arccos`. NumPy on macOS arm64 calls the system math library for it, and
  that rounds differently from the SLEEF routine cp-anywhere uses on every
  platform. A rare object (1 of 150 in one of 12 real fields) gets another
  circle in CellProfiler on that host. cp-anywhere gives the same result in
  Python, Rust, and the browser.
- Numerical checks target the pinned reference environment. Advanced
  moment reductions reproduce its NumPy/OpenBLAS ARMv8 order; this is not
  a claim of bitwise agreement with every BLAS implementation.

## Verification

Real reference fixtures cover rectangles, rings, diagonal shapes, nested
objects, multiple objects, border objects, single pixels, and empty images.
Tests compare every selected column under all four flag combinations.
Separate real pipelines run primary, secondary, and tertiary segmentation
before size/shape measurement, with different flags for each compartment.

The browser check runs both `measureJson` and `measureWithOptions` in real
Playwright Chromium, not a simulated WASM runtime. The original
eight-argument `measure` export remains available for existing callers;
`measureWithOptions` adds diagnostic neighbor layers and shape flags.
3D fixtures cover empty labels, border objects, cavities, a tunnel, sparse
IDs, disconnected voxels, noisy volumes, and reference error cases.

To regenerate and check the reference data:

```sh
PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/python \
  scripts/reference/generate_size_shape.py
PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/python \
  scripts/cppipe/generate_size_shape_pipeline.py
PYTHONPATH=/path/to/pinned/CellProfiler /path/to/reference/python \
  scripts/reference/generate_size_shape_volume.py
uv run --frozen pytest tests/test_size_shape.py tests/test_size_shape_volume.py \
  tests/cppipe/test_size_shape_pipeline.py
python scripts/wasm/build_package.py
uv run --frozen python scripts/parity/compare_wasm_size_shape.py
```

The browser check requires the browser example's existing Node dependencies
and Playwright Chromium installation. Building a package does not publish it.
