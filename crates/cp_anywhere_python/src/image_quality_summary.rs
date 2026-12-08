use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn summarize_image_quality_thresholds(
    columns: BTreeMap<String, Vec<f64>>,
) -> PyResult<BTreeMap<String, f64>> {
    cp_anywhere::image_quality_summary::summarize_thresholds(&columns)
        .map_err(PyValueError::new_err)
}
