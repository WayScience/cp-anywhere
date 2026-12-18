"""Record umap-learn's behaviour as the oracle for the Rust projection kernel.

Run once with umap-learn installed (it is not a project dependency):

    python crates/cp_anywhere/tests/fixtures/projection/generate_oracle.py

Writes ``umap_oracle.json`` next to this file. It holds:

* ``curve``: umap-learn's fitted ``(a, b)`` for several ``min_dist`` values,
* ``graph``: the fuzzy simplicial set (``UMAP.graph_``) of a small table,
* ``quality``: three tables PCA cannot unroll, with the trustworthiness of the
  umap-learn embedding and of PCA, both scored by scikit-learn,
* ``pca``: explained variance and component magnitudes of a standardized table.

The Rust kernel is checked against these numbers; it is never asked to match
umap-learn's coordinates, which depend on its random state and on spectral
initialization.
"""

import json
from pathlib import Path

import numpy as np
import sklearn
import umap
from sklearn.manifold import trustworthiness
from umap.umap_ import find_ab_params

HERE = Path(__file__).resolve().parent
NEIGHBORS = 15
MIN_DIST = 0.1
TRUST_K = 15


def rounded(array: np.ndarray, places: int) -> list:
    return np.round(array, places).tolist()


def swiss_roll(rng: np.random.Generator, n: int) -> np.ndarray:
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    height = 15 * rng.random(n)
    roll = np.column_stack([t * np.cos(t), height, t * np.sin(t)])
    mix = rng.normal(size=(3, 8))
    return roll @ mix + 0.05 * rng.normal(size=(n, 8))


def many_groups(rng: np.random.Generator, n: int) -> np.ndarray:
    """Ten groups in 30 dimensions: no plane holds them apart."""
    centers = 1.6 * rng.normal(size=(10, 30))
    which = rng.integers(0, 10, n)
    return centers[which] + rng.normal(size=(n, 30))


def blobs(rng: np.random.Generator, n: int) -> np.ndarray:
    centers = 2.5 * rng.normal(size=(4, 10))
    which = rng.integers(0, 4, n)
    return centers[which] + rng.normal(size=(n, 10))


def standardize(data: np.ndarray) -> np.ndarray:
    return (data - data.mean(axis=0)) / data.std(axis=0)


def pca_embedding(z: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, :2] * s[:2]


def main() -> None:
    rng = np.random.default_rng(2026)
    oracle: dict = {
        "umap_learn": umap.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "n_neighbors": NEIGHBORS,
        "min_dist": MIN_DIST,
        "trust_k": TRUST_K,
    }
    oracle["curve"] = [
        {"min_dist": m, "a": float(a), "b": float(b)}
        for m in (0.0, 0.1, 0.25, 0.5, 1.0)
        for a, b in [find_ab_params(1.0, m)]
    ]

    # The graph is compared on values a float32 pipeline holds exactly.
    graph_data = rng.integers(-40, 40, (40, 6)) / 8.0
    graph = (
        umap.UMAP(n_neighbors=NEIGHBORS, min_dist=MIN_DIST, random_state=0)
        .fit(graph_data)
        .graph_.tocoo()
    )
    order = np.lexsort((graph.col, graph.row))
    oracle["graph"] = {
        "rows": 40,
        "cols": 6,
        "data": graph_data.ravel().tolist(),
        "n_neighbors": NEIGHBORS,
        "entries": [
            [int(graph.row[i]), int(graph.col[i]), float(graph.data[i])] for i in order
        ],
    }

    quality = []
    for name, make in (
        ("swiss_roll", swiss_roll),
        ("many_groups", many_groups),
        ("blobs", blobs),
    ):
        z = standardize(make(rng, 300))
        z = np.round(z, 4)
        embedding = umap.UMAP(
            n_neighbors=NEIGHBORS, min_dist=MIN_DIST, random_state=0
        ).fit_transform(z)
        quality.append(
            {
                "name": name,
                "rows": z.shape[0],
                "cols": z.shape[1],
                "data": z.ravel().tolist(),
                "umap_learn_trustworthiness": float(
                    trustworthiness(z, embedding, n_neighbors=TRUST_K)
                ),
                "pca_trustworthiness": float(
                    trustworthiness(z, pca_embedding(z), n_neighbors=TRUST_K)
                ),
                "umap_learn_embedding": rounded(embedding.ravel(), 5),
            }
        )
    oracle["quality"] = quality

    # Round first, so the fixture's numbers and its expected values agree.
    raw = np.round(swiss_roll(rng, 120), 6)
    u, s, _ = np.linalg.svd(standardize(raw), full_matrices=False)
    oracle["pca"] = {
        "rows": 120,
        "cols": 8,
        "data": raw.ravel().tolist(),
        "explained": [float(v) for v in (s**2 / (s**2).sum())[:2]],
        "coordinate_magnitudes": rounded(np.abs(u[:, :2] * s[:2]).ravel(), 8),
    }

    path = HERE / "umap_oracle.json"
    path.write_text(json.dumps(oracle, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    for item in quality:
        print(
            f"{item['name']:11s} umap-learn trust "
            f"{item['umap_learn_trustworthiness']:.4f}  pca trust "
            f"{item['pca_trustworthiness']:.4f}"
        )


if __name__ == "__main__":
    main()
