# Adaptive particle image storage

CPA-APR stores a `uint16` image as particles. A particle holds one value for a square or cube of nearby samples. The encoder splits regions that vary too much to share a value. It keeps the original image shape and axis order.

Use `tolerance=0` for an exact round trip. A positive tolerance is the maximum allowed error per sample in raw intensity units. The encoder does not rescale values. It uses the integer midpoint of each region's minimum and maximum. The format supports one `(Y, X)` plane or `(Z, Y, X)` stack per payload, up to 134,217,728 samples. Available memory can impose a smaller limit, especially in a browser.

This is an APR-inspired codec based on the idea in [Cheeseman et al.](https://doi.org/10.1038/s41467-018-07390-9). It uses an absolute error bound, not LibAPR's local error rule. CPA-APR files are not compatible with LibAPR or PyAPR `.apr` files. The codec does not store channel names, physical spacing, or other acquisition metadata. Keep this metadata alongside the encoded image.

## Store and segment a stack

```python
from pathlib import Path

import cp_anywhere as cp
import numpy as np

volume = np.zeros((8, 16, 16), dtype=np.uint16)
volume[1:4, 2:7, 2:7] = 1200
volume[4:7, 10:14, 10:14] = 2200

encoded = cp.encode_apr(volume, tolerance=0)
Path("field.cpa-apr").write_bytes(encoded)
restored = cp.load_array("field.cpa-apr")
labels = cp.segment_apr(encoded, threshold=1000)
assert np.array_equal(restored, volume)
```

`segment_apr` applies an inclusive threshold to the stored values. It groups foreground particles that share a face, including particles of different sizes. It does not group particles that touch only at a corner or an edge. It returns a dense `uint32` label image, but does not reconstruct a dense intensity image. Like other threshold-based connected component methods, it does not split touching objects. Lossy encoding can change labels near the threshold. Use lossless encoding when you need exactly the same threshold result as on the original image.

PyAPR also has an experimental [graph-cut segmenter](https://github.com/AdaptiveParticles/pyapr/blob/191b674d1617a7fd31e9a5bf5189a50fa7bc6315/pyapr/segmentation/graphcut.py). It uses local intensity statistics and differences across neighboring particles to assign foreground and background. CPA-APR does not implement this method. It is worth comparing against the threshold baseline on annotated 3D images before choosing a port. Neither method by itself separates touching foreground instances.

For other segmentation and measurement methods, pass the decoded array to the existing API. The default CellProfiler-compatible processing and storage paths do not change.

## Store single-object crops in a table

Choose `image_format="apr"` in the same object export used for JPEG crops. This writes one row per object with its IDs, bounding box, exact mask, and CPA-APR bytes in `image_apr`. No separate crop files are created.

```python
from cp_anywhere.object_export import read_objects_parquet

images = {"DNA": volume[2]}
objects = {"Nuclei": labels[2]}
crop_result = cp.measure(images, objects, families=("object_intensity",))
crop_result.to_objects_parquet(
    "object_crops.parquet", images=images, objects=objects, image_format="apr"
)
first_row = read_objects_parquet("object_crops.parquet").to_pylist()[0]
first_crop = cp.decode_apr(first_row["image_apr"])
```

Use `to_objects_duckdb()` with the same options for a `SegmentationObjects` table. Use one encoding per dataset or database table. JPEG remains the default. APR crop export takes one 2D `uint16` channel per call. For multiple channels, export each channel separately and join by `image_id`, `scope`, and `object_id`; the `channels` column records the source channel. The default `apr_tolerance=0` preserves crop pixels exactly. A positive tolerance affects the image crop, never the stored object mask.

Rust uses `object_export::ImageFormat::Apr { tolerance }`. WebAssembly uses `exportObjectCrops()` with `format: "apr"` and optional `apr_tolerance` in its JSON request. Both use the same codec as Python.

## Use the same bytes in Rust and WebAssembly

| Operation | Python                             | Rust (`cp_anywhere::apr`)                  | WebAssembly                            |
| --------- | ---------------------------------- | ------------------------------------------ | -------------------------------------- |
| Encode    | `encode_apr(image, tolerance=0)`   | `encode(shape, samples, tolerance)`        | `encodeApr(shape, samples, tolerance)` |
| Inspect   | `inspect_apr(data)`                | `AprImage::from_bytes(data)` and accessors | `JSON.parse(inspectApr(data))`         |
| Decode    | `decode_apr(data)`                 | `image.reconstruct()`                      | `decodeApr(data)`                      |
| Label     | `segment_apr(data, threshold=...)` | `image.segment(threshold)`                 | `segmentApr(data, threshold)`          |

Pass a `Uint32Array` for the WebAssembly shape and a `Uint16Array` for the samples in C order (X varies fastest). The encoded payload is a `Uint8Array`. WebAssembly returns flat `Uint16Array` or `Uint32Array` values. Use the shape from `inspectApr` to interpret those arrays. Rust also returns flat sample and label buffers. The shared fixture checks exact bytes and labels in all three runtimes.

## Store CPA-APR in a warehouse

Keep the same `dataset_id` and `image_id` used by other formats and by your profile tables. Write image metadata to `images.image_assets` and bytes to `images.source_images` according to the repository's warehouse specification. The APR payload has no chunk index. For multiple channels taken in the same field, retain the channel name in each row.

```python
info = cp.inspect_apr(encoded)
ids = {"dataset_id": "demo", "image_id": "field_01", "channel": "DNA"}
result = cp.measure(
    {"DNA": restored},
    {"Nuclei": labels},
    image_id="field_01",
    families=("image_intensity", "object_intensity"),
)
cp.write_warehouse(
    "warehouse",
    result,
    extra_tables=[
        cp.WarehouseTable(
            name="images.image_assets",
            role="image_assets",
            data=[
                {
                    **ids,
                    "shape": list(info.shape),
                    "dtype": "uint16",
                    "encoding": "cpa-apr-v1",
                    "tolerance": info.tolerance,
                }
            ],
        ),
        cp.WarehouseTable(
            name="images.source_images",
            role="source_images",
            data=[{**ids, "image_bytes": encoded}],
        ),
    ],
)
cp.validate_warehouse("warehouse")
```

## Storage trade-offs on one real stack

A local pilot used channel 1 of the [scikit-image `cells3d` sample](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.cells3d), a 60 × 256 × 256 `uint16` stack. The raw channel was 7,864,320 bytes. Deflate at level 6 on the same dense bytes took 5,034,415 bytes. The threshold was the original stack's 99th percentile (22,382). The foreground IoU measures overlap with the original threshold mask, not accuracy against annotations.

| Tolerance | CPA-APR bytes (% of raw) | Foreground IoU | Change in whole-stack mean | Max change in region mean |
| --------- | -----------------------: | -------------: | -------------------------: | ------------------------: |
| 0         |       8,426,668 (107.2%) |          1.000 |                          0 |                         0 |
| 256       |       8,425,674 (107.1%) |          1.000 |                    −0.0005 |                         0 |
| 1,024     |        6,382,402 (81.2%) |          1.000 |                      +1.33 |                      4.02 |
| 4,096     |           590,238 (7.5%) |          0.842 |                    +268.19 |                    979.66 |

Region means use the same 34 regions of at least 100 voxels from the original threshold labels. In all four cases, particle labels exactly matched a dense face-connected label pass on the decoded image. Median times across five runs were 6–15 ms to encode, 3–27 ms to decode, and 14–37 ms to segment. Dense SciPy segmentation took 12 ms. This pilot did not show a segmentation speedup or measure peak memory. Large uniform regions benefit most from adaptive storage. Keep compressed TIFF or Zarr as the default where an exact and compact archive matters.

An exploratory run of PyAPR 1.0.7 on the same stack produced a 2.33 MB LibAPR archive. Its maximum reconstruction error was 10,662 raw intensity units. The graph cut marked 38.8% of the stack as foreground with default settings and 0.88% with an intensity floor of 22,382. Those masks had IoU 0.024 and 0.858, respectively, against the original threshold mask. This shows sensitivity to the foreground configuration, not which method is more accurate. The upstream run used an x86-64 wheel under Rosetta, so its timings are not directly comparable.

## CPA-APR v1 byte layout

The 23-byte header starts with `43 50 41 41 50 52 01 00` in hexadecimal. Next come `Z`, `Y`, and `X` as little-endian `uint32`, the rank as a byte (`2` or `3`), and the tolerance as little-endian `uint16`. A plane uses `Z=1` and rank `2`.

The stream begins with a cube whose side is the smallest power of two that covers the largest dimension. Regions outside the original dimensions are ignored. At side 1, a region stores only its little-endian `uint16` value. A larger region stores tag `0` and a `uint16` value, or tag `1` followed by its in-bounds children, in increasing `(Z, Y, X)` octant order. Each level halves the side length. Readers must reject unknown versions, invalid tags, truncated payloads, and trailing bytes. The format has no checksum or outer compression.
