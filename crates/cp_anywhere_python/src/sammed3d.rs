//! Python binding for the SAM-Med3D per-object token embedder. Only
//! compiled when `cp-anywhere`'s `sammed3d-model` feature is on; see
//! `crates/cp_anywhere/src/segmentation/sammed3d_model.rs` for why the
//! model is loaded from bytes, never a path.

use cp_anywhere::segmentation::sammed3d_model::{
    measure_sammed3d as kernel_measure_sammed3d, Sam3DObjects, Sam3DVolume,
};
use numpy::{PyArray1, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyfunction]
#[pyo3(signature = (volumes, objects, model_bytes, crop_size, seed, image_id))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure_sammed3d<'py>(
    py: Python<'py>,
    volumes: &Bound<'py, PyDict>,
    objects: &Bound<'py, PyDict>,
    model_bytes: Vec<u8>,
    crop_size: usize,
    seed: u64,
    image_id: String,
) -> PyResult<Bound<'py, PyDict>> {
    let channel_names: Vec<String> = volumes
        .keys()
        .iter()
        .map(|key| key.extract::<String>())
        .collect::<PyResult<_>>()?;
    let volume_arrays: Vec<PyReadonlyArray3<'py, f32>> = volumes
        .values()
        .iter()
        .map(|value| {
            value
                .extract::<PyReadonlyArray3<f32>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;
    let scope_names: Vec<String> = objects
        .keys()
        .iter()
        .map(|key| key.extract::<String>())
        .collect::<PyResult<_>>()?;
    let label_arrays: Vec<PyReadonlyArray3<'py, u32>> = objects
        .values()
        .iter()
        .map(|value| {
            value
                .extract::<PyReadonlyArray3<u32>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;

    let mut kernel_volumes = Vec::with_capacity(channel_names.len());
    for (name, array) in channel_names.iter().zip(&volume_arrays) {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "channel volume {name:?} must be C-contiguous"
            )));
        }
        let (planes, rows, cols) = (array.shape()[0], array.shape()[1], array.shape()[2]);
        kernel_volumes.push(Sam3DVolume {
            name,
            voxels: array.as_slice()?,
            planes,
            rows,
            cols,
        });
    }
    let mut kernel_objects = Vec::with_capacity(scope_names.len());
    for (scope, array) in scope_names.iter().zip(&label_arrays) {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "compartment labels {scope:?} must be C-contiguous"
            )));
        }
        let (planes, rows, cols) = (array.shape()[0], array.shape()[1], array.shape()[2]);
        kernel_objects.push(Sam3DObjects {
            scope,
            labels: array.as_slice()?,
            planes,
            rows,
            cols,
        });
    }

    let result = py
        .detach(move || {
            kernel_measure_sammed3d(
                &kernel_volumes,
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
