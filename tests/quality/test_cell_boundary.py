"""The whole-cell boundary checks: behavior, and agreement with the NumPy spec."""

from __future__ import annotations

import numpy as np
import pytest

from cp_anywhere import _cell_boundary as cb
from scripts.parity import cell_boundary_reference as ref

_SIZE = 64
_REACH = 10
_RADIUS = 8
_SMALL = 0.05
_MARGIN = 0.1
_SECOND = 2
_SEED = 7
_SHAPE = (_SIZE, _SIZE)
_RTOL = 1e-9
_ATOL = 1e-12


def _disc(center: tuple[int, int], radius: int) -> np.ndarray:
    rows, cols = np.indices(_SHAPE)
    return (rows - center[0]) ** 2 + (cols - center[1]) ** 2 <= radius**2


def _two_cells(radius: int) -> np.ndarray:
    labels = np.zeros(_SHAPE, dtype=np.int64)
    labels[_disc((32, 16), radius)] = 1
    labels[_disc((32, 48), radius)] = 2
    return labels


def _actin() -> np.ndarray:
    image = np.full(_SHAPE, 0.05)
    image[_disc((32, 16), _RADIUS)] = 1.0
    image[_disc((32, 48), _RADIUS)] = 1.0
    return image


def _checks(labels: np.ndarray, image: np.ndarray) -> dict:
    return cb.field_checks(labels, labels, image, reach_px=_REACH)


def test_a_mask_that_stops_short_misses_signal_and_one_that_overreaches_spills() -> (
    None
):
    image = _actin()
    good = _checks(_two_cells(_RADIUS), image)
    short = _checks(_two_cells(_RADIUS // 2), image)
    wide = _checks(_two_cells(_RADIUS + 6), image)
    assert max(good["missed"]) < _SMALL
    assert max(good["spill"]) < _SMALL
    assert min(short["missed"]) > max(good["missed"]) + _MARGIN
    assert min(wide["spill"]) > max(good["spill"]) + _MARGIN


def test_dim_cell_bodies_count_as_signal_beside_bright_fibers() -> None:
    image = np.full(_SHAPE, 0.001)
    body = _disc((32, 32), _RADIUS)
    image[body] = 0.05
    image[32, 26:39] = 1.0  # a bright fiber across the body
    labels = np.zeros(_SHAPE, dtype=np.int64)
    labels[body] = 1
    checks = _checks(labels, image)
    assert checks["spill"][0] < _SMALL
    assert checks["missed"][0] < _SMALL


def test_cells_cut_off_by_the_border_are_left_out() -> None:
    labels = np.zeros(_SHAPE, dtype=np.int64)
    labels[0:8, 0:8] = 1
    labels[30:40, 30:40] = 2
    checks = _checks(labels, np.full(_SHAPE, 0.5) + 0.01 * labels)
    assert checks["ids"] == [_SECOND]


def test_a_nucleus_is_crowded_when_another_sits_within_the_spacing() -> None:
    nuclei = np.zeros(_SHAPE, dtype=np.int64)
    nuclei[_disc((10, 10), 3)] = 1
    nuclei[_disc((10, 24), 3)] = 2
    nuclei[_disc((50, 50), 3)] = 3
    image = np.full(_SHAPE, 0.05)
    close = cb.field_checks(nuclei, nuclei, image, reach_px=_REACH, spacing=3.0)
    assert close["ids"] == [1, 2, 3]
    assert close["crowded"] == [True, True, False]
    tight = cb.field_checks(nuclei, nuclei, image, reach_px=_REACH, spacing=1.0)
    assert not any(tight["crowded"])


def _squares() -> np.ndarray:
    labels = np.zeros(_SHAPE, dtype=np.int64)
    labels[5:15, 5:15] = 1
    labels[5:15, 15:25] = 2
    labels[40:50, 40:50] = 3
    return labels


def test_a_perfect_mask_matches_every_reference_cell() -> None:
    found = cb.reference_matches(_squares(), _squares())
    assert found["ids"] == [1, 2, 3]
    assert all(found["matched"])
    assert not any(found["split"])
    assert not any(found["merged"])
    assert found["touching"] == [True, True, False]


def test_one_reference_cell_cut_in_two_is_a_split() -> None:
    predicted = _squares()
    predicted[5:15, 10:15] = 4
    found = cb.reference_matches(predicted, _squares())
    assert found["split"] == [True, False, False]
    assert found["matched"] == [False, True, True]


def test_two_reference_cells_under_one_mask_are_a_merge() -> None:
    predicted = _squares()
    predicted[predicted == _SECOND] = 1
    found = cb.reference_matches(predicted, _squares())
    assert found["merged"] == [True, True, False]


def test_labels_and_images_are_validated() -> None:
    labels = _squares()
    with pytest.raises(ValueError, match="integer"):
        cb.reference_matches(labels.astype(float), labels)
    with pytest.raises(ValueError, match="negative"):
        cb.reference_matches(-labels, labels)
    with pytest.raises(ValueError, match="finite"):
        cb.field_checks(labels, labels, np.full(_SHAPE, np.nan), reach_px=_REACH)


def _blobs(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random nuclei, cells grown from them, and a noisy stain image."""
    rng = np.random.default_rng(seed)
    nuclei = np.zeros(_SHAPE, dtype=np.int64)
    centers = rng.integers(8, _SIZE - 8, size=(9, 2))
    for number, (y, x) in enumerate(centers, start=1):
        nuclei[_disc((int(y), int(x)), 3) & (nuclei == 0)] = number
    cells = ref.grow(nuclei, 6)
    image = rng.uniform(0.02, 0.2, _SHAPE) + 0.8 * (cells > 0) * rng.uniform(
        0.2, 1, _SHAPE
    )
    return nuclei, cells, image


def _same(actual: list, expected: np.ndarray) -> None:
    got = np.array(
        [np.nan if value is None else value for value in actual], dtype=float
    )
    np.testing.assert_allclose(got, expected, rtol=_RTOL, atol=_ATOL, equal_nan=True)


@pytest.mark.parametrize("seed", range(6))
def test_native_checks_match_the_numpy_specification(seed: int) -> None:
    nuclei, cells, image = _blobs(seed + _SEED)
    got = cb.field_checks(cells, nuclei, image, reach_px=5, spacing=3.0)
    want = ref.field_checks(cells, nuclei, image, 5, 3.0)
    assert got["ids"] == want["ids"].tolist()
    assert got["crowded"] == want["crowded"].tolist()
    for key in ("missed", "spill", "inner", "edge_hi"):
        _same(got[key], want[key])


@pytest.mark.parametrize("seed", range(6))
def test_native_reference_matches_match_the_numpy_specification(seed: int) -> None:
    _, truth, _ = _blobs(seed + _SEED)
    rng = np.random.default_rng(seed)
    predicted = ref.grow(truth, 0) * 0
    for label in np.unique(truth[truth > 0]):
        shifted = np.roll(truth == label, int(rng.integers(-2, 3)), axis=1)
        predicted[shifted & (predicted == 0)] = label
    predicted[predicted == _SECOND + 1] = _SECOND  # merge a pair
    got = cb.reference_matches(predicted, truth)
    want = ref.reference_matches(predicted, truth)
    for key in ("ids", "touching", "matched", "split", "merged"):
        assert got[key] == want[key].tolist(), key
