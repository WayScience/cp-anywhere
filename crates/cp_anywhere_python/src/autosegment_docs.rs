//! Python bindings for AutoSegment's review, report, and segmentation-config
//! documents. Each function is one call into `cp_anywhere::autosegment::documents`,
//! so Python runs the same code as Rust and WebAssembly.

use cp_anywhere::autosegment::documents;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The self-contained HTML report for report evidence and a `review.json` text.
#[pyfunction]
fn render_report(evidence_json: &str, review_json: &str) -> PyResult<String> {
    documents::render_report_json(evidence_json, review_json).map_err(PyValueError::new_err)
}

/// Apply one decision (`{"action", "timestamp", ...}`) to a `review.json` text.
#[pyfunction]
fn review_apply(review_json: &str, op_json: &str) -> PyResult<String> {
    documents::review_apply_json(review_json, op_json).map_err(PyValueError::new_err)
}

/// The `review.json` text for a fresh review record.
#[pyfunction]
fn new_review(mode: &str, status: &str) -> PyResult<String> {
    let mode = documents::parse_review_mode(mode).map_err(PyValueError::new_err)?;
    Ok(documents::new_review_json(mode, status))
}

/// The `segmentation-config.json` text for the caller-supplied fields.
#[pyfunction]
fn segmentation_config_json(payload_json: &str) -> PyResult<String> {
    documents::config_json_json(payload_json).map_err(PyValueError::new_err)
}

/// Like `segmentation_config_json`, with `cppipe_settings` taken from the saved
/// configuration (`null` when nothing was selected).
#[pyfunction]
fn segmentation_config_json_for(payload_json: &str, configuration_json: &str) -> PyResult<String> {
    documents::config_json_for_configuration_json(payload_json, configuration_json)
        .map_err(PyValueError::new_err)
}

/// The seed `.cppipe` text with the selected settings written in.
#[pyfunction]
fn export_cppipe(configuration_json: &str) -> PyResult<String> {
    cp_anywhere::autosegment::export_cppipe_json(configuration_json).map_err(PyValueError::new_err)
}

/// Score a saved classical selection against labels, one policy change at a time.
#[pyfunction]
fn capability_ladder(py: Python<'_>, request_json: String) -> PyResult<String> {
    py.detach(move || cp_anywhere::autosegment::ladder::capability_ladder_json(&request_json))
        .map_err(PyValueError::new_err)
}

/// Add the document functions to the `_native` module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(render_report, module)?)?;
    module.add_function(wrap_pyfunction!(review_apply, module)?)?;
    module.add_function(wrap_pyfunction!(new_review, module)?)?;
    module.add_function(wrap_pyfunction!(segmentation_config_json, module)?)?;
    module.add_function(wrap_pyfunction!(segmentation_config_json_for, module)?)?;
    module.add_function(wrap_pyfunction!(export_cppipe, module)?)?;
    module.add_function(wrap_pyfunction!(capability_ladder, module)?)?;
    Ok(())
}
