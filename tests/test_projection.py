"""The shared feature projection through its Python binding."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import cp_anywhere as cp

FIXTURES = (
    Path(__file__).resolve().parents[1] / "crates/cp_anywhere/tests/fixtures/projection"
)
ORACLE = json.loads((FIXTURES / "umap_oracle.json").read_text(encoding="utf-8"))
CASES = json.loads((FIXTURES / "projection_cases.json").read_text(encoding="utf-8"))

# Named constants (ruff PLR2004).
DEFAULT_NEIGHBORS = 15
DEFAULT_EPOCHS = 500
TRUST_MARGIN = 0.02
BEAT_PCA_BY = 0.08
ROWS = 60
KEPT_FEATURES = 3
SIGNAL_COLUMN = 2


def _table(case: dict) -> np.ndarray:
    values = [np.nan if v is None else v for v in case["data"]]
    return np.array(values, dtype=np.float64).reshape(case["rows"], case["cols"])


def _trustworthiness(data: np.ndarray, embedding: np.ndarray, k: int) -> float:
    """Venna and Kaski, as scikit-learn computes it (checked against its value)."""
    n = len(data)
    squared = ((data[:, None, :] - data[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(squared, np.inf)
    ranks = np.empty_like(squared, dtype=np.int64)
    order = np.argsort(squared, axis=1, kind="stable")
    for i in range(n):
        ranks[i, order[i]] = np.arange(1, n + 1)
    low = ((embedding[:, None, :] - embedding[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(low, np.inf)
    nearest = np.argsort(low, axis=1, kind="stable")[:, :k]
    penalty = np.maximum(np.take_along_axis(ranks, nearest, axis=1) - k, 0).sum()
    return float(1.0 - penalty * 2.0 / (n * k * (2 * n - 3 * k - 1)))


def test_the_trustworthiness_helper_reproduces_scikit_learn() -> None:
    k = ORACLE["trust_k"]
    for case in ORACLE["quality"]:
        embedding = np.array(case["umap_learn_embedding"]).reshape(-1, 2)
        got = _trustworthiness(_table(case), embedding, k)
        assert got == pytest.approx(case["umap_learn_trustworthiness"], abs=1e-4)


@pytest.mark.parametrize("name", ["swiss_roll", "many_groups", "blobs"])
def test_umap_keeps_neighbourhoods_as_well_as_umap_learn(name: str) -> None:
    case = next(c for c in ORACLE["quality"] if c["name"] == name)
    data = _table(case)
    fit = cp.project_features(data)  # the default is UMAP
    assert fit.method == "umap"
    mine = _trustworthiness(data, fit.coordinates, ORACLE["trust_k"])
    assert mine > case["umap_learn_trustworthiness"] - TRUST_MARGIN
    if name == "many_groups":
        assert mine > case["pca_trustworthiness"] + BEAT_PCA_BY


def test_pca_matches_numpy_svd() -> None:
    case = ORACLE["pca"]
    fit = cp.project_features(_table(case), method="pca")
    assert fit.explained_variance == pytest.approx(case["explained"], abs=1e-9)
    magnitudes = np.array(case["coordinate_magnitudes"]).reshape(-1, 2)
    np.testing.assert_allclose(np.abs(fit.coordinates), magnitudes, atol=1e-6)
    assert fit.curve is None
    assert fit.epochs is None


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_the_shared_fixture_gives_the_same_bits_as_rust_and_webassembly(
    case: dict,
) -> None:
    fit = cp.project_features(_table(case), **case["request"])
    expected = np.array(case["coordinates"], dtype=np.float64).reshape(-1, 2)
    assert fit.coordinates.tobytes() == expected.tobytes()
    assert list(fit.kept) == case["kept"]
    assert list(fit.ranked) == case["ranked"]
    assert (fit.epochs, fit.neighbors) == (case["epochs"], case["neighbors"])
    for got, want in (
        (fit.curve, case["curve"]),
        (fit.explained_variance, case["explained"]),
    ):
        assert (got is None) == (want is None)
        if got is not None:
            assert list(got) == want


def test_non_finite_values_flat_columns_and_dtypes_are_handled() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(ROWS, 6))
    data[:, 1] = 5.0  # no spread
    data[:, 2] = np.nan  # nothing finite
    data[3, 0] = np.nan
    data[7, 4] = np.inf
    fit = cp.project_features(data, n_epochs=50)
    assert fit.kept == (0, 3, 4, 5)
    assert sorted(fit.ranked) == [0, 3, 4, 5]
    assert np.isfinite(fit.coordinates).all()
    # The input is not modified, and other layouts and dtypes give the same answer.
    assert np.isnan(data[3, 0])
    fortran = np.asfortranarray(data)
    same = cp.project_features(fortran, n_epochs=50)
    assert same.coordinates.tobytes() == fit.coordinates.tobytes()
    ints = cp.project_features(
        np.arange(ROWS * 3).reshape(ROWS, 3) ** 2 % 17, n_epochs=20
    )
    assert ints.coordinates.shape == (ROWS, 2)


def test_a_seed_makes_a_run_repeatable_and_a_new_seed_changes_it() -> None:
    data = np.random.default_rng(1).normal(size=(ROWS, 5))
    run = lambda seed: cp.project_features(data, seed=seed, n_epochs=60).coordinates  # noqa: E731
    assert run(3).tobytes() == run(3).tobytes()
    assert run(3).tobytes() != run(4).tobytes()


def test_neighbours_are_limited_to_the_table_and_defaults_are_reported() -> None:
    data = np.random.default_rng(2).normal(size=(5, 4))
    small = cp.project_features(data, n_epochs=10)
    assert small.neighbors == len(data) - 1
    big = cp.project_features(np.random.default_rng(3).normal(size=(ROWS, 4)))
    assert (big.neighbors, big.epochs) == (DEFAULT_NEIGHBORS, DEFAULT_EPOCHS)


def test_ranking_orders_features_by_their_link_to_the_axes() -> None:
    rng = np.random.default_rng(4)
    signal = rng.normal(size=ROWS)
    data = np.column_stack(
        [
            rng.normal(size=ROWS),
            np.full(ROWS, 3.0),
            signal,
            signal + rng.normal(size=ROWS),
        ]
    )
    axes = np.column_stack([signal, rng.normal(size=ROWS)])
    ranked = cp.rank_features(data, axes)
    assert ranked[0] == SIGNAL_COLUMN
    assert set(ranked) == {0, 2, 3}
    assert len(ranked) == KEPT_FEATURES


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: cp.project_features(np.zeros((2, 4))), "at least 3 objects"),
        (lambda: cp.project_features(np.ones((10, 4))), "at least two features"),
        (lambda: cp.project_features(np.arange(30.0)), "2D numeric"),
        (lambda: cp.project_features(np.array([["a", "b"]] * 5)), "2D numeric"),
        (
            lambda: cp.project_features(np.zeros((5, 3)), method="tsne"),
            "method must be",
        ),
        (
            lambda: cp.project_features(
                np.random.default_rng(0).normal(size=(9, 4)), n_neighbors=1
            ),
            "n_neighbors",
        ),
        (
            lambda: cp.project_features(
                np.random.default_rng(0).normal(size=(9, 4)), min_dist=1.5
            ),
            "min_dist",
        ),
        (
            lambda: cp.project_features(
                np.random.default_rng(0).normal(size=(9, 4)), n_epochs=0
            ),
            "n_epochs",
        ),
        (
            lambda: cp.project_features(
                np.random.default_rng(0).normal(size=(9, 4)), seed=-1
            ),
            "seed",
        ),
        (
            lambda: cp.project_features(
                np.random.default_rng(0).normal(size=(9, 4)), seed=2**32
            ),
            "seed",
        ),
        (lambda: cp.rank_features(np.zeros((6, 3)), np.zeros((5, 2))), "one per row"),
        (lambda: cp.rank_features(np.zeros((6, 3)), np.full((6, 2), np.nan)), "finite"),
    ],
)
def test_bad_input_is_refused_with_a_clear_error(
    call: Callable[[], object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        call()
