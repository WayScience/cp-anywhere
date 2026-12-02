//! Python binding for the Cellpose nuclei decode port. Only compiled when
//! `cp-anywhere`'s `cellpose-model` feature is on; see
//! `crates/cp_anywhere/src/segmentation/cellpose.rs` for the upstream
//! reference (MouseLand/cellpose v3.1.1.1), the ONNX-from-bytes loading
//! rationale, and the port's declared gaps.

use cp_anywhere::segmentation::cellpose::{segment, CellposeConfig, CellposeOnnxModel};
use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (
    image, rows, cols, onnx_bytes,
    diameter=17.0, diam_mean=17.0, cellprob_threshold=0.0,
    flow_threshold=0.4, min_size=15, max_size_fraction=0.4, niter=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cellpose_segment<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    rows: usize,
    cols: usize,
    onnx_bytes: Vec<u8>,
    diameter: f32,
    diam_mean: f32,
    cellprob_threshold: f32,
    flow_threshold: Option<f64>,
    min_size: usize,
    max_size_fraction: f32,
    niter: Option<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    if image.shape() != [rows, cols] || !image.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "image must match rows and cols and be C-contiguous",
        ));
    }
    let image_slice = image.as_slice()?;
    let config = CellposeConfig {
        diameter,
        diam_mean,
        cellprob_threshold,
        // Upstream treats `flow_threshold=None`/0 as "QC step off"; keep
        // any positive value, drop None and non-positive ones.
        flow_threshold: flow_threshold
            .filter(|&value| value.is_finite() && value > 0.0)
            .map(|value| value as f32),
        min_size,
        max_size_fraction,
        niter,
    };
    let model = CellposeOnnxModel::from_bytes(onnx_bytes);
    let result =
        segment(&model, image_slice, rows, cols, &config).map_err(PyValueError::new_err)?;

    let root = PyDict::new(py);
    let labels = PyArray1::from_vec(py, result.labels);
    root.set_item("labels", labels)?;
    root.set_item("object_count", result.object_count)?;
    root.set_item("rows", result.rows)?;
    root.set_item("cols", result.cols)?;
    Ok(root)
}
