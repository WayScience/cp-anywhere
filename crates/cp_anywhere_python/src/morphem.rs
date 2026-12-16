//! Python binding for the MorphEm ViT-Small per-object embedder. Only
//! compiled when `cp-anywhere`'s `morphem-model` feature is on; see
//! `crates/cp_anywhere/src/segmentation/morphem_model.rs` for why the
//! model is loaded from bytes, never a path.

use cp_anywhere::segmentation::morphem_model::{
    measure_morphem as kernel_measure_morphem, MorphemImage, MorphemObjects,
};
use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyfunction]
#[pyo3(signature = (images, objects, model_bytes, crop_size, seed, image_id))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure_morphem<'py>(
    py: Python<'py>,
    images: &Bound<'py, PyDict>,
    objects: &Bound<'py, PyDict>,
    model_bytes: Vec<u8>,
    crop_size: usize,
    seed: u64,
    image_id: String,
) -> PyResult<Bound<'py, PyDict>> {
    let channel_names: Vec<String> = images
        .keys()
        .iter()
        .map(|key| key.extract::<String>())
        .collect::<PyResult<_>>()?;
    let image_arrays: Vec<PyReadonlyArray2<'py, f32>> = images
        .values()
        .iter()
        .map(|value| {
            value
                .extract::<PyReadonlyArray2<f32>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;
    let scope_names: Vec<String> = objects
        .keys()
        .iter()
        .map(|key| key.extract::<String>())
        .collect::<PyResult<_>>()?;
    let object_arrays: Vec<PyReadonlyArray2<'py, u32>> = objects
        .values()
        .iter()
        .map(|value| {
            value
                .extract::<PyReadonlyArray2<u32>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;

    let mut kernel_images = Vec::with_capacity(channel_names.len());
    for (name, array) in channel_names.iter().zip(&image_arrays) {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "channel image {name:?} must be C-contiguous"
            )));
        }
        let (rows, cols) = (array.shape()[0], array.shape()[1]);
        kernel_images.push(MorphemImage {
            name,
            pixels: array.as_slice()?,
            rows,
            cols,
        });
    }
    let mut kernel_objects = Vec::with_capacity(scope_names.len());
    for (scope, array) in scope_names.iter().zip(&object_arrays) {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "compartment labels {scope:?} must be C-contiguous"
            )));
        }
        let (rows, cols) = (array.shape()[0], array.shape()[1]);
        kernel_objects.push(MorphemObjects {
            scope,
            labels: array.as_slice()?,
            rows,
            cols,
        });
    }

    let result = py
        .detach(move || {
            kernel_measure_morphem(
                &kernel_images,
                &kernel_objects,
                &model_bytes,
                crop_size,
                seed,
            )
        })
        .map_err(PyValueError::new_err)?;

    let root = PyDict::new(py);
    let features = PyDict::new(py);
    for (scope, columns) in &result.features {
        let group = PyDict::new(py);
        for (name, column) in columns {
            group.set_item(name, PyArray1::from_vec(py, column.clone()))?;
        }
        features.set_item(scope, group)?;
    }
    let ids = PyDict::new(py);
    for (scope, ids_for_scope) in &result.object_ids {
        ids.set_item(scope, PyArray1::from_vec(py, ids_for_scope.clone()))?;
    }
    let names = PyList::new(py, &result.feature_names)?;
    root.set_item("features", features)?;
    root.set_item("object_ids", ids)?;
    root.set_item("feature_names", names)?;
    root.set_item("image_id", image_id)?;
    Ok(root)
}
