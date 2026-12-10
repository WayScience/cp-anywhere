//! NumPy binding for the whole-cell boundary checks and comparison.

use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn plane<'a, T: numpy::Element>(
    array: &'a PyReadonlyArray2<'_, T>,
    name: &str,
) -> PyResult<(&'a [T], usize, usize)> {
    let slice = array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
    let shape = array.shape();
    Ok((slice, shape[0], shape[1]))
}

/// Per-cell checks for one field, as JSON. See `cp_anywhere.cell_boundary`.
#[pyfunction]
pub fn cell_field_checks(
    py: Python<'_>,
    cells: PyReadonlyArray2<'_, u32>,
    nuclei: PyReadonlyArray2<'_, u32>,
    image: PyReadonlyArray2<'_, f64>,
    reach_px: usize,
    spacing: f64,
) -> PyResult<String> {
    let (cells, rows, cols) = plane(&cells, "cells")?;
    let (nuclei, ..) = plane(&nuclei, "nuclei")?;
    let (image, ..) = plane(&image, "image")?;
    py.detach(|| {
        cp_anywhere::autosegment::cell_compare::field_checks_json(
            cells, nuclei, image, rows, cols, reach_px, spacing,
        )
    })
    .map_err(PyValueError::new_err)
}

/// Reference-cell matches for one field, as JSON.
#[pyfunction]
pub fn cell_reference_matches(
    py: Python<'_>,
    predicted: PyReadonlyArray2<'_, u32>,
    reference: PyReadonlyArray2<'_, u32>,
) -> PyResult<String> {
    let (predicted, rows, cols) = plane(&predicted, "predicted")?;
    let (reference, ..) = plane(&reference, "reference")?;
    py.detach(|| {
        cp_anywhere::autosegment::cell_compare::reference_matches_json(
            predicted, reference, rows, cols,
        )
    })
    .map_err(PyValueError::new_err)
}

/// Pool per-field checks, judge each candidate, and recommend. JSON in and out.
#[pyfunction]
pub fn assemble_cell_comparison(py: Python<'_>, request_json: String) -> PyResult<String> {
    py.detach(move || cp_anywhere::autosegment::cell_compare::assemble_json(&request_json))
        .map_err(PyValueError::new_err)
}

/// Segment, check and compare whole-cell candidates in Rust. JSON in and out.
#[pyfunction]
pub fn compare_cell_candidates(py: Python<'_>, request_json: String) -> PyResult<String> {
    py.detach(move || cp_anywhere::autosegment::cell_compare::compare_json(&request_json))
        .map_err(PyValueError::new_err)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(cell_field_checks, module)?)?;
    module.add_function(wrap_pyfunction!(cell_reference_matches, module)?)?;
    module.add_function(wrap_pyfunction!(assemble_cell_comparison, module)?)?;
    module.add_function(wrap_pyfunction!(compare_cell_candidates, module)?)?;
    Ok(())
}
