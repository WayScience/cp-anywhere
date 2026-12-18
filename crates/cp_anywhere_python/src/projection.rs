//! NumPy bindings for the shared feature projection.

use cp_anywhere::projection::{project, rank_features, Method, UmapParams};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Projected<'py> = (
    Bound<'py, PyArray1<f64>>,
    Vec<usize>,
    Vec<usize>,
    Option<(f64, f64)>,
    Option<(f64, f64)>,
    Option<usize>,
    Option<usize>,
);

/// Project a `(rows, cols)` float64 table to two dimensions. `n_epochs` of 0
/// picks the default. Returns the row-major coordinates, the kept columns,
/// the columns ranked against the axes, the explained variance (PCA), the
/// fitted `(a, b)` curve, the epochs and the neighbour count (UMAP).
#[pyfunction]
pub(crate) fn project_features<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
    method: &str,
    n_neighbors: usize,
    min_dist: f64,
    n_epochs: usize,
    seed: u32,
) -> PyResult<Projected<'py>> {
    let shape = matrix.shape();
    let (rows, cols) = (shape[0], shape[1]);
    let data = matrix.as_slice()?;
    let method = match method {
        "pca" => Method::Pca,
        "umap" => Method::Umap(UmapParams {
            n_neighbors,
            min_dist,
            n_epochs: (n_epochs > 0).then_some(n_epochs),
            seed,
        }),
        other => {
            return Err(PyValueError::new_err(format!(
                "method must be 'umap' or 'pca', got {other:?}"
            )))
        }
    };
    let projection = py
        .detach(|| project(data, rows, cols, &method))
        .map_err(PyValueError::new_err::<String>)?;
    Ok((
        PyArray1::from_vec(py, projection.coords),
        projection.kept,
        projection.ranked,
        projection.explained.map(|e| (e[0], e[1])),
        projection.curve,
        projection.epochs,
        projection.neighbors,
    ))
}

/// Rank the columns of a table by how well each tracks two coordinate axes.
#[pyfunction]
pub(crate) fn rank_features_by_axes<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
    coords: PyReadonlyArray1<'py, f64>,
) -> PyResult<Vec<usize>> {
    let shape = matrix.shape();
    let (rows, cols) = (shape[0], shape[1]);
    let data = matrix.as_slice()?;
    let coords = coords.as_slice()?;
    py.detach(|| rank_features(data, rows, cols, coords))
        .map_err(PyValueError::new_err::<String>)
}
