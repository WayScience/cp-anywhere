"""Pre-declump foreground fraction: the raw thresholded-mask quality signal.

Two real-world patterns (BioImage Archive S-BIAD3027 tiles and S-BIAD1735's
bia1735-dsb-nuclei reference image) show a single global Otsu-family
threshold classifying ~100% of a tile as foreground; every declump/
watershed combination then "successfully" fragments that one
undifferentiated blob into plausible-looking pieces that pass count and
size checks. These tests pin the cheap diagnostic
``SegmentationResult.pre_declump_foreground_fraction`` that makes that
pattern visible from one call, both on a synthetic blob image and on the
trivial "perfectly flat image" edge case where ``object_count`` alone
hides the degeneracy.
"""

from __future__ import annotations

import numpy as np

from cp_anywhere import segment


def _two_blob_field(shape: tuple[int, int] = (32, 32)) -> np.ndarray:
    pixels = np.zeros(shape, dtype=np.float64)
    pixels[4:12, 4:12] = 0.8
    pixels[20:28, 20:28] = 0.6
    return pixels


_MAX_EXPECTED_FRACTION = 0.5  # two 64-pixel blobs in a 1024-pixel field


def test_fraction_equals_the_raw_thresholded_mask_area_fraction() -> None:
    image = _two_blob_field()
    result = segment.identify_primary_objects(image)

    expected = float(np.mean(image >= result.threshold))
    assert result.pre_declump_foreground_fraction == expected
    assert result.pre_declump_foreground_fraction < _MAX_EXPECTED_FRACTION


def test_fraction_is_exactly_one_for_a_perfectly_flat_image() -> None:
    flat = np.full((16, 16), 0.5, dtype=np.float64)
    result = segment.identify_primary_objects(flat, exclude_size=True, max_diameter=5.0)

    # The size filter erases everything, so object_count hides the
    # degeneracy -- the threshold found no background separation at all.
    assert result.object_count == 0
    assert result.pre_declump_foreground_fraction == 1.0


def test_fraction_denominator_is_the_mask_area() -> None:
    image = np.zeros((16, 16), dtype=np.float64)
    rows, cols = np.indices(image.shape)
    image[(rows + cols) % 2 == 0] = 0.9
    image[(rows + cols) % 2 != 0] = 0.1
    # Row-major index i % 8 < 4 == column-periodic stripes.
    mask = np.tile(np.array([*[True] * 4, *[False] * 4]), (16, 2))

    result = segment.identify_primary_objects(image, mask=mask)

    denominator = mask.sum()
    expected = float(((image >= result.threshold) & mask).sum()) / float(denominator)
    assert result.pre_declump_foreground_fraction == expected
    assert denominator < image.size
