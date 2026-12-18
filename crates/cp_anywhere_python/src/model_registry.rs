//! Python binding for the model registry. Only compiled when `cp-anywhere`'s
//! `cellpose-model` feature is on; see `cp_anywhere::model_registry` for what
//! a model is, what registration checks, and what it does not claim.
//!
//! Everything is passed as JSON text or NumPy arrays so Python, Rust and
//! WebAssembly validate the same way. Errors are `ValueError`s whose text
//! starts with `[code]`; `cp_anywhere.models` turns that into `ModelError`.

use std::sync::Mutex;

use cp_anywhere::model_registry::{
    ModelError, ModelLimits, ModelRegistry as Registry, SegmentSettings,
};
use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn model_error(error: ModelError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn plane<'a>(
    name: &str,
    array: &'a PyReadonlyArray2<'_, f32>,
) -> PyResult<(&'a [f32], usize, usize)> {
    let [rows, cols] = array.shape() else {
        return Err(PyValueError::new_err(format!(
            "[invalid_input] {name} must be 2-D"
        )));
    };
    let values = array.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "[invalid_input] {name} must be C-contiguous float32"
        ))
    })?;
    Ok((values, *rows, *cols))
}

#[pyclass(name = "ModelRegistry", module = "cp_anywhere._native")]
pub(crate) struct PyModelRegistry {
    inner: Mutex<Registry>,
}

impl PyModelRegistry {
    fn registry(&self) -> PyResult<std::sync::MutexGuard<'_, Registry>> {
        self.inner
            .lock()
            .map_err(|_| PyValueError::new_err("[runtime] the model registry is unavailable"))
    }
}

#[pymethods]
impl PyModelRegistry {
    #[new]
    #[pyo3(signature = (max_models=None, max_pixels=None, max_artifact_bytes=None))]
    fn new(
        max_models: Option<usize>,
        max_pixels: Option<usize>,
        max_artifact_bytes: Option<usize>,
    ) -> Self {
        let defaults = ModelLimits::default();
        let limits = ModelLimits {
            max_models: max_models.unwrap_or(defaults.max_models),
            max_pixels: max_pixels.unwrap_or(defaults.max_pixels),
            max_artifact_bytes: max_artifact_bytes.unwrap_or(defaults.max_artifact_bytes),
            ..defaults
        };
        Self {
            inner: Mutex::new(Registry::with_limits(limits)),
        }
    }

    /// Register a model. `artifacts` maps the manifest's artifact keys to
    /// bytes. Returns the model's info as JSON.
    fn register(
        &self,
        py: Python<'_>,
        manifest_json: &str,
        artifacts: &Bound<'_, PyDict>,
    ) -> PyResult<String> {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
        for (key, value) in artifacts.iter() {
            let key: String = key.extract().map_err(|_| {
                PyValueError::new_err("[invalid_manifest] artifact keys must be text")
            })?;
            let bytes = value.cast::<PyBytes>().map_err(|_| {
                PyValueError::new_err(format!("[invalid_input] artifact `{key}` must be bytes"))
            })?;
            owned.push((key, bytes.as_bytes().to_vec()));
        }
        let manifest = manifest_json.to_owned();
        py.detach(|| {
            let views: Vec<(&str, &[u8])> = owned
                .iter()
                .map(|(key, bytes)| (key.as_str(), bytes.as_slice()))
                .collect();
            self.registry()?
                .register(&manifest, &views)
                .map(|info| info.to_json())
                .map_err(model_error)
        })
    }

    /// Register the bundled `nuclei` model from its pinned ONNX bytes.
    fn register_builtin_nuclei(&self, py: Python<'_>, onnx: &[u8]) -> PyResult<String> {
        let onnx = onnx.to_vec();
        py.detach(|| {
            self.registry()?
                .register_builtin_nuclei(&onnx)
                .map(|info| info.to_json())
                .map_err(model_error)
        })
    }

    /// Every registered model, as a JSON list.
    fn models_json(&self) -> PyResult<String> {
        Ok(self.registry()?.list_json())
    }

    /// One model's info as JSON; `digest` is needed when an id has several networks.
    #[pyo3(signature = (model_id, digest=None))]
    fn get_json(&self, model_id: &str, digest: Option<&str>) -> PyResult<String> {
        self.registry()?
            .get(model_id, digest)
            .map(|info| info.to_json())
            .map_err(model_error)
    }

    /// Segment one image. Returns labels (flat `uint32`), the object count,
    /// the shape, and the settings the run used as JSON.
    #[pyo3(signature = (settings_json, primary, secondary=None))]
    fn segment<'py>(
        &self,
        py: Python<'py>,
        settings_json: &str,
        primary: PyReadonlyArray2<'py, f32>,
        secondary: Option<PyReadonlyArray2<'py, f32>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let settings = SegmentSettings::from_json(settings_json).map_err(model_error)?;
        let (first, rows, cols) = plane("image", &primary)?;
        let second = match &secondary {
            Some(array) => {
                let (values, second_rows, second_cols) = plane("second plane", array)?;
                if (second_rows, second_cols) != (rows, cols) {
                    return Err(PyValueError::new_err(
                        "[invalid_input] the second plane must match the image shape",
                    ));
                }
                Some(values)
            }
            None => None,
        };
        let result = py
            .detach(|| {
                self.registry()
                    .map_err(|_| ModelError {
                        kind: cp_anywhere::model_registry::ErrorKind::Runtime,
                        message: "the model registry is unavailable".into(),
                    })
                    .and_then(|registry| registry.segment(&settings, first, second, rows, cols))
            })
            .map_err(model_error)?;
        let root = PyDict::new(py);
        root.set_item("labels", PyArray1::from_vec(py, result.labels))?;
        root.set_item("object_count", result.object_count)?;
        root.set_item("rows", result.rows)?;
        root.set_item("cols", result.cols)?;
        root.set_item("effective", result.effective.to_json())?;
        Ok(root)
    }

    /// Segment, then compare with labels you trust. Returns the report as JSON.
    #[pyo3(signature = (settings_json, primary, expected, secondary=None))]
    fn check_reference(
        &self,
        py: Python<'_>,
        settings_json: &str,
        primary: PyReadonlyArray2<'_, f32>,
        expected: PyReadonlyArray2<'_, u32>,
        secondary: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<String> {
        let settings = SegmentSettings::from_json(settings_json).map_err(model_error)?;
        let (first, rows, cols) = plane("image", &primary)?;
        if expected.shape() != [rows, cols] {
            return Err(PyValueError::new_err(
                "[invalid_input] expected labels must match the image shape",
            ));
        }
        let wanted = expected.as_slice().map_err(|_| {
            PyValueError::new_err("[invalid_input] expected labels must be C-contiguous uint32")
        })?;
        let second = match &secondary {
            Some(array) => Some(plane("second plane", array)?.0),
            None => None,
        };
        py.detach(|| {
            self.registry()?
                .check_reference(&settings, first, second, rows, cols, wanted)
                .map(|report| report.to_json())
                .map_err(model_error)
        })
    }
}
