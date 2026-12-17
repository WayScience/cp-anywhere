//! NumPy bindings for the shared APR codec.

use cp_anywhere::apr::{encode, AprImage};
use numpy::{PyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyfunction]
pub(crate) fn encode_apr<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u16>,
    tolerance: u16,
) -> PyResult<Bound<'py, PyBytes>> {
    let shape = image
        .shape()
        .iter()
        .map(|&size| {
            u32::try_from(size).map_err(|_| PyValueError::new_err("APR dimension exceeds uint32"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let samples = image.as_slice()?;
    let bytes = py
        .detach(|| encode(&shape, samples, tolerance))
        .map_err(PyValueError::new_err::<String>)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
pub(crate) fn inspect_apr(py: Python<'_>, data: &[u8]) -> PyResult<(Vec<u32>, u16, usize)> {
    py.detach(|| {
        let image = AprImage::from_bytes(data)?;
        Ok((
            image.shape().to_vec(),
            image.tolerance(),
            image.particle_count(),
        ))
    })
    .map_err(PyValueError::new_err::<String>)
}

#[pyfunction]
pub(crate) fn decode_apr<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(Vec<u32>, Bound<'py, PyArray1<u16>>)> {
    let (shape, pixels) = py
        .detach(|| {
            let image = AprImage::from_bytes(data)?;
            Ok((image.shape().to_vec(), image.reconstruct()?))
        })
        .map_err(PyValueError::new_err::<String>)?;
    Ok((shape, PyArray1::from_vec(py, pixels)))
}

#[pyfunction]
pub(crate) fn segment_apr<'py>(
    py: Python<'py>,
    data: &[u8],
    threshold: u16,
) -> PyResult<(Vec<u32>, Bound<'py, PyArray1<u32>>)> {
    let (shape, labels) = py
        .detach(|| {
            let image = AprImage::from_bytes(data)?;
            Ok((image.shape().to_vec(), image.segment(threshold)?))
        })
        .map_err(PyValueError::new_err::<String>)?;
    Ok((shape, PyArray1::from_vec(py, labels)))
}
