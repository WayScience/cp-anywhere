"""Project per-object measurements to two dimensions with PCA or UMAP.

Both methods run in the shared Rust core, so Python, Rust and WebAssembly give
the same coordinates for the same table, settings and seed.

The UMAP is cp-anywhere's own implementation of the published algorithm
(McInnes, Healy and Melville, https://arxiv.org/abs/1802.03426), not the
``umap-learn`` package. It uses exact nearest neighbours and a PCA start where
``umap-learn`` uses approximate neighbours and a spectral start, so its
coordinates differ from ``umap-learn``'s. Its neighbour graph and curve fit
agree with ``umap-learn``'s, and it preserves neighbourhoods about as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from . import _native

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

METHODS = ("umap", "pca")
_SEED_LIMIT = 2**32
_TABLE_DIMENSIONS = 2


@dataclass(frozen=True)
class FeatureProjection:
    """Two-dimensional coordinates and how they were made.

    ``coordinates`` has one ``(x, y)`` row per input row. ``kept`` lists the
    input columns that were used: columns with no finite value, or with no
    spread, are left out, and missing values are replaced by the column
    median. ``ranked`` lists the kept columns, best first, by how strongly each
    tracks either axis. ``explained_variance`` is set for PCA, and ``curve``,
    ``epochs`` and ``neighbors`` for UMAP.
    """

    coordinates: NDArray[np.float64]
    kept: tuple[int, ...]
    ranked: tuple[int, ...]
    method: str
    explained_variance: tuple[float, float] | None
    curve: tuple[float, float] | None
    epochs: int | None
    neighbors: int | None


def _table(matrix: ArrayLike) -> NDArray[np.float64]:
    table = np.asarray(matrix)
    if table.ndim != _TABLE_DIMENSIONS or table.dtype.kind not in "uifb":
        raise ValueError("matrix must be a 2D numeric table with one row per object")
    return np.ascontiguousarray(table, dtype=np.float64)


def _whole(value: int, name: str, low: int, high: int) -> int:
    integer = index(value)
    if not low <= integer <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return integer


def project_features(
    matrix: ArrayLike,
    *,
    method: str = "umap",
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_epochs: int | None = None,
    seed: int = 0,
) -> FeatureProjection:
    """Place the rows of ``matrix`` on a plane.

    ``method`` is ``"umap"`` (the default) or ``"pca"``. For UMAP,
    ``n_neighbors`` counts the point itself and is limited to the number of
    rows minus one, ``min_dist`` (0 to 1) sets how tightly points may pack,
    ``n_epochs`` defaults to 500 and ``seed`` makes the run repeatable.
    Raises ``ValueError`` for fewer than 3 rows or fewer than 2 features that
    vary.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    table = _table(matrix)
    coords, kept, ranked, explained, curve, epochs, neighbors = (
        _native.project_features(
            table,
            method,
            _whole(n_neighbors, "n_neighbors", 0, 10**6),
            float(min_dist),
            0 if n_epochs is None else _whole(n_epochs, "n_epochs", 1, 10**6),
            _whole(seed, "seed", 0, _SEED_LIMIT - 1),
        )
    )
    return FeatureProjection(
        coordinates=coords.reshape(table.shape[0], 2),
        kept=tuple(kept),
        ranked=tuple(ranked),
        method=method,
        explained_variance=explained,
        curve=curve,
        epochs=epochs,
        neighbors=neighbors,
    )


def rank_features(matrix: ArrayLike, coordinates: ArrayLike) -> tuple[int, ...]:
    """Rank the columns of ``matrix`` by how well each tracks two axes.

    ``coordinates`` is an ``(rows, 2)`` array, for example from your own
    embedding. Columns that cannot help (see :class:`FeatureProjection`) are
    left out. The first is the column with the highest absolute correlation
    with either axis.
    """
    table = _table(matrix)
    axes = np.ascontiguousarray(coordinates, dtype=np.float64)
    if axes.shape != (table.shape[0], 2) or not np.isfinite(axes).all():
        raise ValueError("coordinates must be finite (x, y) pairs, one per row")
    return tuple(_native.rank_features_by_axes(table, axes.ravel()))
