"""Write the cross-runtime projection fixture from the shared Rust kernel.

Run after building the native extension:

    python crates/cp_anywhere/tests/fixtures/projection/generate_cases.py

The expected coordinates come from the kernel itself (through the Python
binding), so they pin bit-for-bit agreement between Python, native Rust and
WebAssembly. They say nothing about whether the kernel is right: that is what
``umap_oracle.json`` (umap-learn, scikit-learn and NumPy) is for.
"""

import json
from pathlib import Path

import numpy as np

import cp_anywhere as cp

HERE = Path(__file__).resolve().parent
ORACLE = json.loads((HERE / "umap_oracle.json").read_text(encoding="utf-8"))


def table(case: dict) -> np.ndarray:
    return np.array(case["data"], dtype=np.float64).reshape(case["rows"], case["cols"])


def messy() -> np.ndarray:
    """Missing values, a flat column and an empty column, as real data has."""
    rng = np.random.default_rng(11)
    data = rng.normal(size=(40, 7)) * np.array([1, 5, 0.1, 30, 2, 1, 7])
    data[:, 2] = 4.0
    data[:, 5] = np.nan
    data[rng.integers(0, 40, 6), 0] = np.nan
    data[rng.integers(0, 40, 4), 3] = np.nan
    return np.round(data, 6)


CASES = [
    ("umap_blobs", next(c for c in ORACLE["quality"] if c["name"] == "blobs"), {}),
    ("pca_swiss_roll", ORACLE["pca"], {"method": "pca"}),
    (
        "umap_missing_values",
        {"rows": 40, "cols": 7, "data": messy().ravel().tolist()},
        {"n_neighbors": 10, "min_dist": 0.3, "n_epochs": 120, "seed": 7},
    ),
]


def listed(array: np.ndarray) -> list:
    return [None if np.isnan(v) else float(v) for v in array.ravel()]


def main() -> None:
    cases = []
    for name, source, request in CASES:
        data = table(source)
        fit = cp.project_features(data, **request)
        cases.append(
            {
                "name": name,
                "rows": source["rows"],
                "cols": source["cols"],
                "data": listed(data),
                "request": request,
                "coordinates": fit.coordinates.ravel().tolist(),
                "kept": list(fit.kept),
                "ranked": list(fit.ranked),
                "explained": None
                if fit.explained_variance is None
                else list(fit.explained_variance),
                "curve": None if fit.curve is None else list(fit.curve),
                "epochs": fit.epochs,
                "neighbors": fit.neighbors,
            }
        )
    path = HERE / "projection_cases.json"
    path.write_text(json.dumps(cases, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes, {len(cases)} cases)")


if __name__ == "__main__":
    main()
