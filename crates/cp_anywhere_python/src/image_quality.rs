use std::collections::BTreeMap;

use cp_anywhere::autosegment::{assess_quality as assess, QualityChannel, QualityProfile};
use cp_anywhere::image_quality::{measure, Options};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Channel<'py> = (String, PyReadonlyArrayDyn<'py, f64>, bool, f64);
type Report = (
    &'static str,
    BTreeMap<String, f64>,
    BTreeMap<String, bool>,
    Vec<(&'static str, String)>,
);

#[pyfunction]
pub(crate) fn assess_quality(channels: Vec<Channel<'_>>, profile: &str) -> PyResult<Report> {
    let profile: QualityProfile =
        serde_json::from_str(profile).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let channels = channels
        .iter()
        .map(|(name, array, float32, divisor)| {
            let [rows, cols] = array.shape() else {
                return Err(PyValueError::new_err("image must be a nonempty 2D array"));
            };
            let pixels = array
                .as_slice()
                .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
            Ok(QualityChannel {
                name,
                shape: [*rows, *cols],
                pixels,
                float32: *float32,
                threshold_divisor: *divisor,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let report = assess(&channels, &profile).map_err(PyValueError::new_err)?;
    Ok((
        report.status.as_str(),
        report.metrics,
        report.criteria_failed,
        report
            .reasons
            .into_iter()
            .map(|reason| (reason.kind, reason.detail))
            .collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (pixels, name, blur_scales, saturation, include_scaling, scaling, float32))]
pub(crate) fn measure_image_quality(
    pixels: PyReadonlyArrayDyn<'_, f64>,
    name: &str,
    blur_scales: Vec<usize>,
    saturation: bool,
    include_scaling: bool,
    scaling: Option<f64>,
    float32: bool,
) -> PyResult<BTreeMap<String, f64>> {
    let values = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
    measure(
        pixels.shape(),
        values,
        None,
        name,
        Options {
            blur_scales: &blur_scales,
            saturation,
            include_scaling,
            scaling,
            float32,
        },
    )
    .map_err(PyValueError::new_err)
}
