use std::collections::BTreeMap;

use cp_anywhere::autosegment::{assess_quality as assess, QualityChannel, QualityProfile};
use cp_anywhere::image_quality::{
    all_threshold_specs, measure, Options, ThresholdMethod, ThresholdSpec,
};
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
pub(crate) fn assess_quality(
    py: Python<'_>,
    channels: Vec<Channel<'_>>,
    profile: &str,
) -> PyResult<Report> {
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
    // The assessment is the slow part and touches no Python objects, so give
    // the interpreter back while it runs.
    let report = py
        .detach(|| assess(&channels, &profile))
        .map_err(PyValueError::new_err)?;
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

/// `(method, object_fraction, two_class, weighted_variance, middle_to_foreground)`.
type ThresholdGroup = (String, f64, bool, bool, bool);

#[pyfunction]
#[pyo3(signature = (pixels, name, blur_scales, saturation, include_scaling, scaling, float32, intensity=false, thresholds=None, all_thresholds=false, mask=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure_image_quality(
    pixels: PyReadonlyArrayDyn<'_, f64>,
    name: &str,
    blur_scales: Vec<usize>,
    saturation: bool,
    include_scaling: bool,
    scaling: Option<f64>,
    float32: bool,
    intensity: bool,
    thresholds: Option<Vec<ThresholdGroup>>,
    all_thresholds: bool,
    mask: Option<PyReadonlyArrayDyn<'_, bool>>,
) -> PyResult<BTreeMap<String, f64>> {
    let specs = if all_thresholds {
        all_threshold_specs()
    } else {
        thresholds
            .unwrap_or_default()
            .into_iter()
            .map(
                |(method, object_fraction, two_class, weighted_variance, middle_to_foreground)| {
                    Ok(ThresholdSpec {
                        method: ThresholdMethod::parse(&method).ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "MeasureImageQuality does not support thresholding method {method:?}"
                            ))
                        })?,
                        object_fraction,
                        two_class,
                        weighted_variance,
                        middle_to_foreground,
                    })
                },
            )
            .collect::<PyResult<Vec<_>>>()?
    };
    let values = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
    let include = mask
        .as_ref()
        .map(|mask| {
            if mask.shape() != pixels.shape() {
                return Err(PyValueError::new_err("mask shape must match image shape"));
            }
            mask.as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;
    measure(
        pixels.shape(),
        values,
        include,
        name,
        Options {
            blur_scales: &blur_scales,
            saturation,
            include_scaling,
            scaling,
            float32,
            intensity,
            thresholds: &specs,
        },
    )
    .map_err(PyValueError::new_err)
}
