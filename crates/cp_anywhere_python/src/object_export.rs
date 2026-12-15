//! Binding for per-object image crops and exact masks, as table bytes.

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Summary JSON, then each row's image bytes and mask bytes.
type Exported<'py> = (String, Vec<Bound<'py, PyBytes>>, Vec<Bound<'py, PyBytes>>);

/// Encode crops and masks for the requested objects. See
/// `cp_anywhere.object_export`. Returns the summary JSON, then each row's image
/// bytes and mask bytes.
#[pyfunction]
pub fn export_object_crops<'py>(
    py: Python<'py>,
    request_json: String,
    pixels: &[u8],
    labels: PyReadonlyArray1<'py, u32>,
) -> PyResult<Exported<'py>> {
    let labels = labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?;
    let table = py
        .detach(|| cp_anywhere::object_export::export_json(&request_json, pixels, labels))
        .map_err(PyValueError::new_err)?;
    let images = table
        .rows
        .iter()
        .map(|row| PyBytes::new(py, &row.image))
        .collect();
    let masks = table
        .rows
        .iter()
        .map(|row| PyBytes::new(py, &row.mask_rle))
        .collect();
    Ok((table.summary_json(), images, masks))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(export_object_crops, module)?)?;
    Ok(())
}
