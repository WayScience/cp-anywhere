//! Thin NumPy binding for the platform-independent measurement core.

use numpy::{PyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

mod apr;
mod autosegment_docs;
mod cell_compare;
#[cfg(feature = "cellpose-model")]
mod cellpose;
mod image_quality;
mod image_quality_summary;
#[cfg(feature = "instanseg-model")]
mod instanseg;
#[cfg(feature = "cellpose-model")]
mod model_registry;
#[cfg(feature = "morphem-model")]
mod morphem;
mod object_export;
mod outline_overlay;
mod projection;
#[cfg(feature = "sammed3d-model")]
mod sammed3d;
#[cfg(feature = "splinedist-model")]
mod splinedist;
#[cfg(feature = "stardist-model")]
mod stardist;

/// Label metrics, wrapped for NumPy arrays: the arrays are validated in
/// Python and passed as contiguous `uint32`; see `cp_anywhere.metrics`.
#[pyfunction]
#[pyo3(signature = (predicted, reference, iou_threshold=0.5))]
fn instance_f1<'py>(
    predicted: PyReadonlyArrayDyn<'py, u64>,
    reference: PyReadonlyArrayDyn<'py, u64>,
    iou_threshold: f64,
) -> PyResult<f64> {
    let predicted = predicted
        .as_slice()
        .map_err(|_| PyValueError::new_err("predicted must be C-contiguous"))?;
    let reference = reference
        .as_slice()
        .map_err(|_| PyValueError::new_err("reference must be C-contiguous"))?;
    Ok(cp_anywhere::metrics::instance_f1(
        predicted,
        reference,
        iou_threshold,
    ))
}

#[pyfunction]
fn foreground_dice<'py>(
    predicted: PyReadonlyArrayDyn<'py, u64>,
    reference: PyReadonlyArrayDyn<'py, u64>,
) -> PyResult<f64> {
    let predicted = predicted
        .as_slice()
        .map_err(|_| PyValueError::new_err("predicted must be C-contiguous"))?;
    let reference = reference
        .as_slice()
        .map_err(|_| PyValueError::new_err("reference must be C-contiguous"))?;
    Ok(cp_anywhere::metrics::foreground_dice(predicted, reference))
}

/// Model bytes for the pretrained AutoSegment pipelines. Python passes the
/// packaged files; each one is checked against its pin in Rust.
#[derive(Default)]
struct ModelBytes {
    stardist: Option<Vec<u8>>,
    instanseg_fcn: Option<Vec<u8>>,
    instanseg_classifier: Option<Vec<u8>>,
    cellpose: Option<Vec<u8>>,
    splinedist: Option<Vec<u8>>,
    splinedist_phi: Option<Vec<u8>>,
}

impl ModelBytes {
    fn view(&self) -> cp_anywhere::autosegment::PretrainedModels<'_> {
        cp_anywhere::autosegment::PretrainedModels {
            stardist: self.stardist.as_deref(),
            instanseg_fcn: self.instanseg_fcn.as_deref(),
            instanseg_classifier: self.instanseg_classifier.as_deref(),
            cellpose: self.cellpose.as_deref(),
            splinedist: self.splinedist.as_deref(),
            splinedist_phi: self.splinedist_phi.as_deref(),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (request_json, stardist=None, instanseg_fcn=None, instanseg_classifier=None, cellpose=None, splinedist=None, splinedist_phi=None))]
#[allow(clippy::too_many_arguments)]
fn apply_classical(
    py: Python<'_>,
    request_json: String,
    stardist: Option<Vec<u8>>,
    instanseg_fcn: Option<Vec<u8>>,
    instanseg_classifier: Option<Vec<u8>>,
    cellpose: Option<Vec<u8>>,
    splinedist: Option<Vec<u8>>,
    splinedist_phi: Option<Vec<u8>>,
) -> PyResult<String> {
    let models = ModelBytes {
        stardist,
        instanseg_fcn,
        instanseg_classifier,
        cellpose,
        splinedist,
        splinedist_phi,
    };
    py.detach(move || {
        cp_anywhere::autosegment::apply_json_with_models(&request_json, &models.view())
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (request_json, stardist=None, instanseg_fcn=None, instanseg_classifier=None, cellpose=None, splinedist=None, splinedist_phi=None))]
#[allow(clippy::too_many_arguments)]
fn auto_classical(
    py: Python<'_>,
    request_json: String,
    stardist: Option<Vec<u8>>,
    instanseg_fcn: Option<Vec<u8>>,
    instanseg_classifier: Option<Vec<u8>>,
    cellpose: Option<Vec<u8>>,
    splinedist: Option<Vec<u8>>,
    splinedist_phi: Option<Vec<u8>>,
) -> PyResult<String> {
    let models = ModelBytes {
        stardist,
        instanseg_fcn,
        instanseg_classifier,
        cellpose,
        splinedist,
        splinedist_phi,
    };
    py.detach(move || {
        cp_anywhere::autosegment::auto_json_with_models(&request_json, &models.view())
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (request_json, stardist=None, instanseg_fcn=None, instanseg_classifier=None, cellpose=None, splinedist=None, splinedist_phi=None))]
#[allow(clippy::too_many_arguments)]
fn plan_classical(
    py: Python<'_>,
    request_json: String,
    stardist: Option<Vec<u8>>,
    instanseg_fcn: Option<Vec<u8>>,
    instanseg_classifier: Option<Vec<u8>>,
    cellpose: Option<Vec<u8>>,
    splinedist: Option<Vec<u8>>,
    splinedist_phi: Option<Vec<u8>>,
) -> PyResult<String> {
    let models = ModelBytes {
        stardist,
        instanseg_fcn,
        instanseg_classifier,
        cellpose,
        splinedist,
        splinedist_phi,
    };
    py.detach(move || cp_anywhere::autosegment::plan::plan_json(&request_json, &models.view()))
        .map_err(|message| {
            match message.strip_prefix(cp_anywhere::autosegment::plan::NOT_IMPLEMENTED) {
                Some(rest) => pyo3::exceptions::PyNotImplementedError::new_err(rest.to_owned()),
                None => PyValueError::new_err(message),
            }
        })
}

#[pyfunction]
fn search_classical(py: Python<'_>, request_json: String) -> PyResult<String> {
    py.detach(move || cp_anywhere::autosegment::search_json(&request_json))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn sample_parameters(space_json: &str, seed_words: Vec<u32>) -> PyResult<String> {
    cp_anywhere::autosegment::sample_parameters_json(space_json, &seed_words)
        .map_err(PyValueError::new_err)
}

/// Run the native evaluation kernel on one sampled candidate.
#[pyfunction]
#[pyo3(signature = (pixels, rows, cols, config_json, typical_diameter_px=None))]
fn evaluate_candidate<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    rows: usize,
    cols: usize,
    config_json: &str,
    typical_diameter_px: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let pixels = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let params: cp_anywhere::segmentation::ConfigParams = serde_json::from_str(config_json)
        .map_err(|error| PyValueError::new_err(format!("invalid config_json: {error}")))?;
    let outcome = cp_anywhere::autosegment::evaluate_candidate(
        pixels,
        rows,
        cols,
        &params,
        typical_diameter_px,
    )
    .map_err(PyValueError::new_err)?;
    let result = PyDict::new(py);
    result.set_item("score", outcome.score)?;
    let labels = PyArray1::from_vec(py, outcome.labels);
    result.set_item("labels", labels)?;
    result.set_item("object_count", outcome.object_count)?;
    result.set_item("median_diameter_px", outcome.median_diameter_px)?;
    result.set_item("failures", outcome.failures)?;
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (shape, images, objects, mask, image_id, families, neighbors_scopes=None, neighbors_expand=None, neighbors_full_objects=None, size_shape_calculate_zernikes=true, size_shape_calculate_advanced=false, neighbors_distances=None, float32_images=None))]
fn measure<'py>(
    py: Python<'py>,
    shape: Vec<usize>,
    images: &Bound<'py, PyDict>,
    objects: &Bound<'py, PyDict>,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    image_id: String,
    families: Vec<String>,
    neighbors_scopes: Option<Vec<String>>,
    neighbors_expand: Option<Vec<String>>,
    neighbors_full_objects: Option<&Bound<'py, PyDict>>,
    size_shape_calculate_zernikes: bool,
    size_shape_calculate_advanced: bool,
    neighbors_distances: Option<std::collections::BTreeMap<String, u32>>,
    float32_images: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut image_arrays = Vec::new();
    for (name, array) in images.iter() {
        image_arrays.push((
            name.extract::<String>()?,
            array.extract::<PyReadonlyArrayDyn<f64>>()?,
        ));
    }
    let mut object_arrays = Vec::new();
    for (name, array) in objects.iter() {
        object_arrays.push((
            name.extract::<String>()?,
            array.extract::<PyReadonlyArrayDyn<u32>>()?,
        ));
    }
    let mut full_object_arrays = Vec::new();
    if let Some(full_objects) = neighbors_full_objects {
        for (name, array) in full_objects.iter() {
            full_object_arrays.push((
                name.extract::<String>()?,
                array.extract::<PyReadonlyArrayDyn<u32>>()?,
            ));
        }
    }
    let image_views: Vec<(&str, &[f64])> = image_arrays
        .iter()
        .map(|(name, array)| {
            Ok((
                name.as_str(),
                array
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?,
            ))
        })
        .collect::<PyResult<_>>()?;
    let object_views: Vec<(&str, &[u32])> = object_arrays
        .iter()
        .map(|(name, array)| {
            Ok((
                name.as_str(),
                array
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?,
            ))
        })
        .collect::<PyResult<_>>()?;
    let full_object_views: Vec<(&str, &[u32])> = full_object_arrays
        .iter()
        .map(|(name, array)| {
            Ok((
                name.as_str(),
                array
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?,
            ))
        })
        .collect::<PyResult<_>>()?;
    let mask_view = mask
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;
    let selected = cp_anywhere::Families {
        image_intensity: families.iter().any(|x| x == "image_intensity"),
        object_intensity: families.iter().any(|x| x == "object_intensity"),
        neighbors: families.iter().any(|x| x == "neighbors"),
    };
    let neighbors_scopes = neighbors_scopes.unwrap_or_default();
    let neighbors_scope_refs: Vec<&str> = neighbors_scopes.iter().map(String::as_str).collect();
    let neighbors_expand = neighbors_expand.unwrap_or_default();
    let neighbors_expand_refs: Vec<&str> = neighbors_expand.iter().map(String::as_str).collect();
    let input = cp_anywhere::Input {
        shape: &shape,
        images: &image_views,
        objects: &object_views,
        mask: mask_view,
        families: selected,
        neighbors_scopes: &neighbors_scope_refs,
        neighbors_expand: &neighbors_expand_refs,
        size_shape: families
            .iter()
            .any(|family| family == "object_size_shape")
            .then_some(cp_anywhere::SizeShapeOptions {
                calculate_zernikes: size_shape_calculate_zernikes,
                calculate_advanced: size_shape_calculate_advanced,
            }),
        neighbors_full_objects: &full_object_views,
    };
    let neighbors_distances = neighbors_distances.unwrap_or_default();
    let distances: Vec<_> = neighbors_distances
        .iter()
        .map(|(name, &r)| (name.as_str(), r))
        .collect();
    let float32_images = float32_images.unwrap_or_default();
    let float32_names: Vec<_> = float32_images.iter().map(String::as_str).collect();
    let result = py
        .detach(|| cp_anywhere::measure_with_image_precision(&input, &distances, &float32_names))
        .map_err(PyValueError::new_err)?;
    let root = PyDict::new(py);
    let features = PyDict::new(py);
    let ids = PyDict::new(py);
    let edges = PyList::empty(py);
    for (scope, columns) in result.features {
        let group = PyDict::new(py);
        for (name, column) in columns {
            match column {
                cp_anywhere::Column::Float(v) => group.set_item(name, PyArray1::from_vec(py, v))?,
                cp_anywhere::Column::Int(v) => group.set_item(name, PyArray1::from_vec(py, v))?,
            }
        }
        features.set_item(scope, group)?;
    }
    for (scope, values) in result.object_ids {
        ids.set_item(scope, PyArray1::from_vec(py, values))?;
    }
    for (scope, a, b) in result.relationships {
        let row = PyDict::new(py);
        row.set_item("object_name", &scope)?;
        row.set_item("first_image_id", &image_id)?;
        row.set_item("first_object_id", a)?;
        row.set_item("second_image_id", &image_id)?;
        row.set_item("second_object_id", b)?;
        edges.append(row)?;
    }
    root.set_item("features", features)?;
    root.set_item("object_ids", ids)?;
    root.set_item("relationships", edges)?;
    root.set_item("image_id", image_id)?;
    Ok(root)
}

#[pyfunction]
#[pyo3(signature = (pixels, rows, cols, mask=None, configs=vec![]))]
fn evaluate_thresholds<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    rows: usize,
    cols: usize,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    configs: Vec<Bound<'py, PyDict>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    use cp_anywhere::segmentation::{
        build_config, evaluate_thresholds as core_evaluate, ConfigParams,
    };

    let pixels_slice = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let mask_slice = mask
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;
    let params: Vec<ConfigParams> = configs
        .iter()
        .map(config_params_from_dict)
        .collect::<PyResult<_>>()?;
    let candidates: Vec<cp_anywhere::segmentation::IdentifyPrimaryObjectsConfig> = params
        .iter()
        .map(build_config)
        .collect::<Result<_, _>>()
        .map_err(PyValueError::new_err)?;
    let evaluations = core_evaluate(pixels_slice, None, mask_slice, rows, cols, &candidates)
        .map_err(PyValueError::new_err)?;
    evaluations
        .into_iter()
        .map(|evaluation| {
            let root = PyDict::new(py);
            root.set_item("index", evaluation.index)?;
            root.set_item("threshold", evaluation.threshold)?;
            root.set_item(
                "pre_declump_foreground_fraction",
                evaluation.pre_declump_foreground_fraction,
            )?;
            Ok(root)
        })
        .collect()
}

/// One threshold candidate for `evaluate_thresholds`: a dict whose keys
/// mirror `ConfigParams`' threshold-relevant field names (the same
/// strings `build_config` maps; declump/watershed settings are ignored
/// by the threshold stage). Missing keys use `ConfigParams`' own
/// defaults, exactly like the WASM binding's `config_json` objects.
fn config_params_from_dict(
    dict: &Bound<'_, PyDict>,
) -> PyResult<cp_anywhere::segmentation::ConfigParams> {
    use cp_anywhere::segmentation::ConfigParams;

    let mut params = ConfigParams::default();
    let mut set = |name: &str, value: &Bound<'_, PyAny>| -> PyResult<()> {
        match name {
            "threshold_method" => {
                params.threshold_method = value
                    .extract::<String>()
                    .map_err(|_| PyValueError::new_err("threshold_method must be a string"))?;
            }
            "threshold_value" => {
                params.threshold_value = value.extract::<Option<f64>>().map_err(|_| {
                    PyValueError::new_err("threshold_value must be a float or None")
                })?;
            }
            "threshold_correction_factor" => {
                params.threshold_correction_factor = value.extract::<f64>().map_err(|_| {
                    PyValueError::new_err("threshold_correction_factor must be a float")
                })?;
            }
            "threshold_range" => {
                let (min, max): (f64, f64) = value
                    .extract()
                    .map_err(|_| PyValueError::new_err("threshold_range must be (min, max)"))?;
                params.threshold_range = (min, max);
            }
            "threshold_smoothing_scale" => {
                params.threshold_smoothing_scale = value.extract::<f64>().map_err(|_| {
                    PyValueError::new_err("threshold_smoothing_scale must be a float")
                })?;
            }
            "assign_middle_to_foreground" => {
                params.assign_middle_to_foreground =
                    value.extract::<Option<bool>>().map_err(|_| {
                        PyValueError::new_err("assign_middle_to_foreground must be a bool or None")
                    })?;
            }
            "robust_background_lower_outlier_fraction" => {
                params.robust_background_lower_outlier_fraction =
                    value.extract::<f64>().map_err(|_| {
                        PyValueError::new_err(
                            "robust_background_lower_outlier_fraction must be a float",
                        )
                    })?;
            }
            "robust_background_upper_outlier_fraction" => {
                params.robust_background_upper_outlier_fraction =
                    value.extract::<f64>().map_err(|_| {
                        PyValueError::new_err(
                            "robust_background_upper_outlier_fraction must be a float",
                        )
                    })?;
            }
            "robust_background_averaging_method" => {
                params.robust_background_averaging_method =
                    value.extract::<Option<String>>().map_err(|_| {
                        PyValueError::new_err(
                            "robust_background_averaging_method must be a string or None",
                        )
                    })?;
            }
            "robust_background_variance_method" => {
                params.robust_background_variance_method =
                    value.extract::<Option<String>>().map_err(|_| {
                        PyValueError::new_err(
                            "robust_background_variance_method must be a string or None",
                        )
                    })?;
            }
            "robust_background_number_of_deviations" => {
                params.robust_background_number_of_deviations =
                    value.extract::<f64>().map_err(|_| {
                        PyValueError::new_err(
                            "robust_background_number_of_deviations must be a float",
                        )
                    })?;
            }
            "log_transform" => {
                params.log_transform = value
                    .extract::<bool>()
                    .map_err(|_| PyValueError::new_err("log_transform must be a bool"))?;
            }
            "threshold_scope" => {
                params.threshold_scope = value.extract::<Option<String>>().map_err(|_| {
                    PyValueError::new_err("threshold_scope must be a string or None")
                })?;
            }
            "adaptive_window_size" => {
                params.adaptive_window_size = value
                    .extract::<usize>()
                    .map_err(|_| PyValueError::new_err("adaptive_window_size must be an int"))?;
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported threshold-candidate key: {other} (declump/watershed and \
                     other non-threshold settings do not affect the threshold stage)"
                )));
            }
        }
        Ok(())
    };
    for (name, value) in dict.iter() {
        let name = name
            .extract::<String>()
            .map_err(|_| PyValueError::new_err("candidate keys must be strings"))?;
        set(&name, &value)?;
    }
    Ok(params)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    pixels, rows, cols, threshold_method,
    threshold_value=None, integer_pixels=None, mask=None,
    threshold_correction_factor=1.0,
    threshold_range_min=0.0, threshold_range_max=1.0,
    exclude_size=false, min_diameter=0.0, max_diameter=f64::INFINITY,
    exclude_border_objects=false, maximum_object_count=None,
    fill_holes=None,
    threshold_smoothing_scale=0.0,
    assign_middle_to_foreground=None,
    robust_background_lower_outlier_fraction=0.05,
    robust_background_upper_outlier_fraction=0.05,
    robust_background_averaging_method=None,
    robust_background_variance_method=None,
    robust_background_number_of_deviations=2.0,
    log_transform=false,
    threshold_scope=None, adaptive_window_size=50,
    unclump_method=None, watershed_method=None,
    smoothing_filter_size=None, maxima_suppression_size=None,
    low_resolution_maxima=false,
    intensity_scale=None, intensity_dtype_max=None,
    intensity_percentile_low=1.0, intensity_percentile_high=99.8,
    size_auto=false, typical_diameter_px=None, typical_diameter_um=None, pixel_size_um=None,
    nucleus_min_um=6.0, nucleus_max_um=30.0, typical_nucleus_um=12.0,
))]
fn identify_primary_objects<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    rows: usize,
    cols: usize,
    threshold_method: String,
    threshold_value: Option<f64>,
    integer_pixels: Option<PyReadonlyArrayDyn<'py, i64>>,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    threshold_correction_factor: f64,
    threshold_range_min: f64,
    threshold_range_max: f64,
    exclude_size: bool,
    min_diameter: f64,
    max_diameter: f64,
    exclude_border_objects: bool,
    maximum_object_count: Option<u32>,
    fill_holes: Option<String>,
    threshold_smoothing_scale: f64,
    assign_middle_to_foreground: Option<bool>,
    robust_background_lower_outlier_fraction: f64,
    robust_background_upper_outlier_fraction: f64,
    robust_background_averaging_method: Option<String>,
    robust_background_variance_method: Option<String>,
    robust_background_number_of_deviations: f64,
    log_transform: bool,
    threshold_scope: Option<String>,
    adaptive_window_size: usize,
    unclump_method: Option<String>,
    watershed_method: Option<String>,
    smoothing_filter_size: Option<f64>,
    maxima_suppression_size: Option<f64>,
    low_resolution_maxima: bool,
    intensity_scale: Option<String>,
    intensity_dtype_max: Option<f64>,
    intensity_percentile_low: f64,
    intensity_percentile_high: f64,
    size_auto: bool,
    typical_diameter_px: Option<f64>,
    typical_diameter_um: Option<f64>,
    pixel_size_um: Option<f64>,
    nucleus_min_um: f64,
    nucleus_max_um: f64,
    typical_nucleus_um: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use cp_anywhere::segmentation::{
        build_config, identify_primary_objects as segment, ConfigParams,
    };

    let pixels_slice = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let integer_pixels_vec: Option<Vec<i64>> = integer_pixels
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map(|s| s.to_vec())
                .map_err(|_| PyValueError::new_err("integer_pixels must be C-contiguous"))
        })
        .transpose()?;
    let mask_slice = mask
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;

    let config = build_config(&ConfigParams {
        threshold_method,
        threshold_value,
        threshold_correction_factor,
        threshold_range: (threshold_range_min, threshold_range_max),
        exclude_size,
        min_diameter,
        max_diameter,
        exclude_border_objects,
        maximum_object_count,
        fill_holes,
        threshold_smoothing_scale,
        assign_middle_to_foreground,
        robust_background_lower_outlier_fraction,
        robust_background_upper_outlier_fraction,
        robust_background_averaging_method,
        robust_background_variance_method,
        robust_background_number_of_deviations,
        log_transform,
        threshold_scope,
        adaptive_window_size,
        unclump_method,
        watershed_method,
        smoothing_filter_size,
        maxima_suppression_size,
        low_resolution_maxima,
        intensity_scale,
        intensity_dtype_max,
        intensity_percentile_low,
        intensity_percentile_high,
        size_auto,
        typical_diameter_px,
        typical_diameter_um,
        pixel_size_um,
        nucleus_min_um,
        nucleus_max_um,
        typical_nucleus_um,
    })
    .map_err(PyValueError::new_err)?;

    let result = py
        .detach(|| {
            segment(
                pixels_slice,
                integer_pixels_vec.as_deref(),
                mask_slice,
                rows,
                cols,
                &config,
            )
        })
        .map_err(PyValueError::new_err)?;

    let root = PyDict::new(py);
    root.set_item("labels", PyArray1::from_vec(py, result.labels))?;
    root.set_item(
        "small_removed_labels",
        PyArray1::from_vec(py, result.small_removed_labels),
    )?;
    root.set_item(
        "unedited_labels",
        PyArray1::from_vec(py, result.unedited_labels),
    )?;
    root.set_item("object_count", result.object_count)?;
    root.set_item("threshold", result.threshold)?;
    match result.threshold_map {
        Some(values) => root.set_item("threshold_map", PyArray1::from_vec(py, values))?,
        None => root.set_item("threshold_map", py.None())?,
    }
    root.set_item("guide_threshold", result.guide_threshold)?;
    root.set_item(
        "pre_declump_foreground_fraction",
        result.pre_declump_foreground_fraction,
    )?;
    let warnings = PyList::empty(py);
    for warning in &result.warnings {
        let entry = PyDict::new(py);
        entry.set_item("code", warning.code)?;
        entry.set_item("message", &warning.message)?;
        entry.set_item("value", warning.value)?;
        warnings.append(entry)?;
    }
    root.set_item("warnings", warnings)?;
    match &result.size {
        Some(size) => {
            let entry = PyDict::new(py);
            entry.set_item("source", size.source.as_str())?;
            entry.set_item("typical_diameter_px", size.typical_diameter_px)?;
            entry.set_item("estimated_diameter_px", size.estimated_diameter_px)?;
            entry.set_item("smoothing_filter_size", size.smoothing_filter_size)?;
            entry.set_item("maxima_suppression_size", size.maxima_suppression_size)?;
            entry.set_item("min_diameter", size.min_diameter)?;
            root.set_item("size", entry)?;
        }
        None => root.set_item("size", py.None())?,
    }
    Ok(root)
}

/// Typical object diameter in pixels from a boolean foreground mask, or
/// `None` with fewer than three usable components.
#[pyfunction]
fn estimate_object_diameter(
    py: Python<'_>,
    mask: PyReadonlyArrayDyn<'_, bool>,
    rows: usize,
    cols: usize,
) -> PyResult<Option<f64>> {
    let slice = mask
        .as_slice()
        .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))?;
    if slice.len() != rows * cols {
        return Err(PyValueError::new_err(
            "mask length does not match rows * cols",
        ));
    }
    Ok(py.detach(|| cp_anywhere::segmentation::estimate_object_diameter(slice, rows, cols)))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    image, rows, cols, primary_labels_in, primary_kept_labels, method,
    threshold_method, threshold_value=None,
    integer_pixels=None, mask=None,
    threshold_correction_factor=1.0,
    threshold_range_min=0.0, threshold_range_max=1.0,
    threshold_smoothing_scale=0.0,
    log_transform=false,
    threshold_scope=None, adaptive_window_size=50,
    assign_middle_to_foreground=None,
    robust_background_lower_outlier_fraction=0.05,
    robust_background_upper_outlier_fraction=0.05,
    robust_background_averaging_method=None,
    robust_background_variance_method=None,
    robust_background_number_of_deviations=2.0,
    regularization_factor=0.05,
    distance_to_dilate=10.0,
    fill_holes=false,
    discard_edge=false,
))]
fn identify_secondary_objects<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f64>,
    rows: usize,
    cols: usize,
    primary_labels_in: PyReadonlyArrayDyn<'py, u32>,
    primary_kept_labels: PyReadonlyArrayDyn<'py, u32>,
    method: String,
    threshold_method: String,
    threshold_value: Option<f64>,
    integer_pixels: Option<PyReadonlyArrayDyn<'py, i64>>,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    threshold_correction_factor: f64,
    threshold_range_min: f64,
    threshold_range_max: f64,
    threshold_smoothing_scale: f64,
    log_transform: bool,
    threshold_scope: Option<String>,
    adaptive_window_size: usize,
    assign_middle_to_foreground: Option<bool>,
    robust_background_lower_outlier_fraction: f64,
    robust_background_upper_outlier_fraction: f64,
    robust_background_averaging_method: Option<String>,
    robust_background_variance_method: Option<String>,
    robust_background_number_of_deviations: f64,
    regularization_factor: f64,
    distance_to_dilate: f64,
    fill_holes: bool,
    discard_edge: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use cp_anywhere::segmentation::secondary::{
        identify_secondary_objects as segment_secondary, SecondaryMethod, SecondaryObjectsConfig,
    };
    use cp_anywhere::segmentation::{build_config, ConfigParams};

    let image_slice = image
        .as_slice()
        .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
    let primary_labels_in_slice = primary_labels_in
        .as_slice()
        .map_err(|_| PyValueError::new_err("primary_labels_in must be C-contiguous"))?;
    let primary_kept_labels_slice = primary_kept_labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("primary_kept_labels must be C-contiguous"))?;
    let integer_pixels_vec: Option<Vec<i64>> = integer_pixels
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map(|s| s.to_vec())
                .map_err(|_| PyValueError::new_err("integer_pixels must be C-contiguous"))
        })
        .transpose()?;
    let mask_slice = mask
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;

    let secondary_method = match method.as_str() {
        "propagation" => SecondaryMethod::Propagation,
        "distance_n" => SecondaryMethod::DistanceN,
        "watershed_image" => SecondaryMethod::WatershedImage,
        "watershed_gradient" => SecondaryMethod::WatershedGradient,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported IdentifySecondaryObjects method: {other:?}; \
                 use 'propagation', 'distance_n', 'watershed_image', or 'watershed_gradient'"
            )))
        }
    };

    let threshold_config = build_config(&ConfigParams {
        threshold_method,
        threshold_value,
        threshold_correction_factor,
        threshold_range: (threshold_range_min, threshold_range_max),
        threshold_smoothing_scale,
        log_transform,
        threshold_scope,
        adaptive_window_size,
        assign_middle_to_foreground,
        robust_background_lower_outlier_fraction,
        robust_background_upper_outlier_fraction,
        robust_background_averaging_method,
        robust_background_variance_method,
        robust_background_number_of_deviations,
        ..ConfigParams::default()
    })
    .map_err(PyValueError::new_err)?;

    let config = SecondaryObjectsConfig {
        method: secondary_method,
        regularization_factor,
        distance_to_dilate,
        fill_holes,
        discard_edge,
        threshold_method: threshold_config.threshold_method,
        threshold_correction_factor: threshold_config.threshold_correction_factor,
        threshold_range: threshold_config.threshold_range,
        threshold_smoothing_scale: threshold_config.threshold_smoothing_scale,
        log_transform: threshold_config.log_transform,
        threshold_scope: threshold_config.threshold_scope,
    };

    let result = py
        .detach(|| {
            segment_secondary(
                image_slice,
                integer_pixels_vec.as_deref(),
                mask_slice,
                primary_labels_in_slice,
                primary_kept_labels_slice,
                rows,
                cols,
                &config,
            )
        })
        .map_err(PyValueError::new_err)?;

    let root = PyDict::new(py);
    root.set_item("labels", PyArray1::from_vec(py, result.labels))?;
    root.set_item(
        "small_removed_labels",
        PyArray1::from_vec(py, result.small_removed_labels),
    )?;
    match result.threshold {
        Some(value) => root.set_item("threshold", value)?,
        None => root.set_item("threshold", py.None())?,
    }
    Ok(root)
}

#[pyfunction]
#[pyo3(signature = (primary_labels, secondary_labels, rows, cols, shrink_primary=true))]
fn identify_tertiary_objects<'py>(
    py: Python<'py>,
    primary_labels: PyReadonlyArrayDyn<'py, u32>,
    secondary_labels: PyReadonlyArrayDyn<'py, u32>,
    rows: usize,
    cols: usize,
    shrink_primary: bool,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let primary = primary_labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("primary_labels must be C-contiguous"))?;
    let secondary = secondary_labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("secondary_labels must be C-contiguous"))?;
    let labels = py
        .detach(|| {
            cp_anywhere::segmentation::tertiary::identify_tertiary_objects(
                primary,
                secondary,
                cols,
                rows,
                shrink_primary,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, labels))
}

#[pyfunction]
#[pyo3(signature = (
    pixels, rows, cols, objects, mask=None,
    subsample_size=0.25, image_sample_size=0.25,
    element_size=10, granular_spectrum_length=16, *, float32=false,
))]
#[allow(clippy::too_many_arguments)]
fn measure_granularity<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    rows: usize,
    cols: usize,
    objects: &Bound<'py, PyDict>,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    subsample_size: f64,
    image_sample_size: f64,
    element_size: usize,
    granular_spectrum_length: usize,
    float32: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let pixels_slice = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let mask_slice = mask
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;
    let mut object_names: Vec<String> = Vec::with_capacity(objects.len());
    let mut object_arrays: Vec<PyReadonlyArrayDyn<'py, u32>> = Vec::with_capacity(objects.len());
    for (key, value) in objects.iter() {
        object_names.push(key.extract()?);
        object_arrays.push(value.extract()?);
    }
    let mut object_slices: Vec<&[u32]> = Vec::with_capacity(object_arrays.len());
    for array in &object_arrays {
        object_slices.push(
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("object labels must be C-contiguous"))?,
        );
    }
    let object_pairs: Vec<(&str, &[u32])> = object_names
        .iter()
        .map(String::as_str)
        .zip(object_slices.iter().copied())
        .collect();
    let config = cp_anywhere::granularity::Config {
        subsample_size,
        image_sample_size,
        element_size,
        granular_spectrum_length,
    };
    let result = py
        .detach(|| {
            let measure = if float32 {
                cp_anywhere::granularity::measure_float32
            } else {
                cp_anywhere::granularity::measure
            };
            measure(pixels_slice, &object_pairs, mask_slice, rows, cols, &config)
        })
        .map_err(PyValueError::new_err)?;

    let root = PyDict::new(py);
    root.set_item("image", PyArray1::from_vec(py, result.image))?;
    let objects_out = PyDict::new(py);
    for (name, scales) in result.objects {
        let rows_py = PyList::empty(py);
        for scale in scales {
            rows_py.append(PyArray1::from_vec(py, scale))?;
        }
        objects_out.set_item(name, rows_py)?;
    }
    root.set_item("objects", objects_out)?;
    Ok(root)
}

#[pyfunction]
#[pyo3(signature = (
    pixels, rows, cols, mask=None,
    intensity_choice="Regular", block_size=60,
    dilate_objects=false, object_dilation_radius=1,
    smoothing_method="Gaussian Filter",
    automatic_object_width="Automatic", object_width=10.0,
    size_of_smoothing_filter=10.0,
    rescale_option="Yes",
))]
#[allow(clippy::too_many_arguments)]
fn calculate_illumination_each<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    rows: usize,
    cols: usize,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    intensity_choice: &str,
    block_size: usize,
    dilate_objects: bool,
    object_dilation_radius: usize,
    smoothing_method: &str,
    automatic_object_width: &str,
    object_width: f64,
    size_of_smoothing_filter: f64,
    rescale_option: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    use cp_anywhere::illumination::{
        Config, FilterSizeMethod, IntensityChoice, RescaleOption, SmoothingMethod,
    };
    let pixels_slice = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let mask_slice = mask
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
        })
        .transpose()?;
    let intensity_choice = match intensity_choice {
        "Regular" => IntensityChoice::Regular,
        "Background" => IntensityChoice::Background,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown intensity_choice {other:?}; expected 'Regular' or 'Background'"
            )));
        }
    };
    let smoothing_method = match smoothing_method {
        "No smoothing" => SmoothingMethod::None,
        "Median Filter" => SmoothingMethod::MedianFilter,
        "Gaussian Filter" => SmoothingMethod::GaussianFilter,
        "Fit Polynomial" => SmoothingMethod::FitPolynomial,
        "Smooth to Average" => SmoothingMethod::ToAverage,
        "Convex Hull" => SmoothingMethod::ConvexHull,
        "Splines" => SmoothingMethod::Splines,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown smoothing_method {other:?}"
            )));
        }
    };
    let automatic_object_width = match automatic_object_width {
        "Automatic" => FilterSizeMethod::Automatic,
        "Object size" => FilterSizeMethod::ObjectSize,
        "Manually" => FilterSizeMethod::Manually,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown automatic_object_width {other:?}"
            )));
        }
    };
    let rescale_option = match rescale_option {
        "Yes" => RescaleOption::Yes,
        "No" => RescaleOption::No,
        "Median" => RescaleOption::Median,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown rescale_option {other:?}"
            )));
        }
    };
    let config = Config {
        intensity_choice,
        block_size,
        dilate_objects,
        object_dilation_radius,
        smoothing_method,
        automatic_object_width,
        object_width,
        size_of_smoothing_filter,
        rescale_option,
    };
    let result = py
        .detach(|| {
            cp_anywhere::illumination::calculate_each(pixels_slice, mask_slice, rows, cols, &config)
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, result))
}

#[pyfunction]
#[pyo3(signature = (
    images, rows, cols,
    intensity_choice="Regular", block_size=60,
    dilate_objects=false, object_dilation_radius=1,
    smoothing_method="Gaussian Filter",
    automatic_object_width="Automatic", object_width=10.0,
    size_of_smoothing_filter=10.0,
    rescale_option="Yes",
))]
#[allow(clippy::too_many_arguments)]
fn calculate_illumination_across<'py>(
    py: Python<'py>,
    images: Vec<(
        PyReadonlyArrayDyn<'py, f64>,
        Option<PyReadonlyArrayDyn<'py, bool>>,
    )>,
    rows: usize,
    cols: usize,
    intensity_choice: &str,
    block_size: usize,
    dilate_objects: bool,
    object_dilation_radius: usize,
    smoothing_method: &str,
    automatic_object_width: &str,
    object_width: f64,
    size_of_smoothing_filter: f64,
    rescale_option: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    use cp_anywhere::illumination::{
        Config, FilterSizeMethod, IntensityChoice, RescaleOption, SmoothingMethod,
    };
    let mut pixel_slices: Vec<&[f64]> = Vec::with_capacity(images.len());
    let mut mask_slices: Vec<Option<&[bool]>> = Vec::with_capacity(images.len());
    for (pixels, mask) in &images {
        pixel_slices.push(
            pixels
                .as_slice()
                .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?,
        );
        mask_slices.push(
            mask.as_ref()
                .map(|array| {
                    array
                        .as_slice()
                        .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))
                })
                .transpose()?,
        );
    }
    let image_pairs: Vec<(&[f64], Option<&[bool]>)> = pixel_slices
        .iter()
        .copied()
        .zip(mask_slices.iter().copied())
        .collect();
    let intensity_choice = match intensity_choice {
        "Regular" => IntensityChoice::Regular,
        "Background" => IntensityChoice::Background,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown intensity_choice {other:?}; expected 'Regular' or 'Background'"
            )));
        }
    };
    let smoothing_method = match smoothing_method {
        "No smoothing" => SmoothingMethod::None,
        "Median Filter" => SmoothingMethod::MedianFilter,
        "Gaussian Filter" => SmoothingMethod::GaussianFilter,
        "Fit Polynomial" => SmoothingMethod::FitPolynomial,
        "Smooth to Average" => SmoothingMethod::ToAverage,
        "Convex Hull" => SmoothingMethod::ConvexHull,
        "Splines" => SmoothingMethod::Splines,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown smoothing_method {other:?}"
            )));
        }
    };
    let automatic_object_width = match automatic_object_width {
        "Automatic" => FilterSizeMethod::Automatic,
        "Object size" => FilterSizeMethod::ObjectSize,
        "Manually" => FilterSizeMethod::Manually,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown automatic_object_width {other:?}"
            )));
        }
    };
    let rescale_option = match rescale_option {
        "Yes" => RescaleOption::Yes,
        "No" => RescaleOption::No,
        "Median" => RescaleOption::Median,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown rescale_option {other:?}"
            )));
        }
    };
    let config = Config {
        intensity_choice,
        block_size,
        dilate_objects,
        object_dilation_radius,
        smoothing_method,
        automatic_object_width,
        object_width,
        size_of_smoothing_filter,
        rescale_option,
    };
    let result = py
        .detach(|| cp_anywhere::illumination::calculate_across(&image_pairs, rows, cols, &config))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, result))
}

#[pyfunction]
fn measure_image_skeleton(pixels: PyReadonlyArrayDyn<'_, f64>) -> PyResult<(i64, i64)> {
    use numpy::PyUntypedArrayMethods;

    let values = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
    cp_anywhere::image_geometry::skeleton(pixels.shape(), values).map_err(PyValueError::new_err)
}

#[pyfunction]
fn measure_binary_area(pixels: PyReadonlyArrayDyn<'_, f64>) -> PyResult<(f64, f64, f64)> {
    use numpy::PyUntypedArrayMethods;

    let values = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
    cp_anywhere::image_geometry::binary_area(pixels.shape(), values).map_err(PyValueError::new_err)
}

#[pyfunction]
fn measure_object_area(labels: PyReadonlyArrayDyn<'_, u32>) -> PyResult<(f64, f64, f64)> {
    use numpy::PyUntypedArrayMethods;

    let values = labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?;
    cp_anywhere::image_geometry::object_area(labels.shape(), values).map_err(PyValueError::new_err)
}

#[pyfunction]
fn measure_image_overlap<'py>(
    truth: PyReadonlyArrayDyn<'py, f64>,
    test: PyReadonlyArrayDyn<'py, f64>,
    test_name: &str,
    emd: Option<(String, usize, u32, bool)>,
    truth_mask: Option<PyReadonlyArrayDyn<'py, f64>>,
    test_mask: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<std::collections::BTreeMap<String, f64>> {
    use numpy::PyUntypedArrayMethods;

    let err = |_| PyValueError::new_err("inputs must be C-contiguous");
    let (a, b) = (
        truth.as_slice().map_err(err)?,
        test.as_slice().map_err(err)?,
    );
    let truth_mask = mask_values(truth_mask)?;
    let test_mask = mask_values(test_mask)?;
    let scores = cp_anywhere::overlap::images(
        truth.shape(),
        test.shape(),
        a,
        b,
        truth_mask.as_deref(),
        test_mask.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    let suffix = test_name;
    let mut columns: std::collections::BTreeMap<_, _> =
        cp_anywhere::overlap::columns(scores, suffix).collect();
    if let Some((method, max_points, max_distance, penalize_missing)) = emd {
        let opts = cp_anywhere::overlap::EmdOptions::from_parts(
            if method == "skeleton" {
                cp_anywhere::overlap::Decimation::Skeleton
            } else {
                cp_anywhere::overlap::Decimation::KMeans
            },
            max_points,
            max_distance,
            penalize_missing,
        )
        .map_err(PyValueError::new_err)?;
        let value = cp_anywhere::overlap::image_emd(
            truth.shape(),
            test.shape(),
            a,
            b,
            truth_mask.as_deref(),
            test_mask.as_deref(),
            opts,
        )
        .map_err(PyValueError::new_err)?;
        columns.insert(format!("Overlap_EarthMoversDistance_{suffix}"), value);
    }
    Ok(columns)
}

fn mask_values<'py>(mask: Option<PyReadonlyArrayDyn<'py, f64>>) -> PyResult<Option<Vec<bool>>> {
    mask.map(|mask| {
        let values = mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("masks must be C-contiguous"))?;
        if values.iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err(PyValueError::new_err("mask pixels must be zero or one"));
        }
        Ok::<_, PyErr>(values.iter().map(|&v| v != 0.0).collect())
    })
    .transpose()
}

#[pyfunction]
fn measure_object_overlap(
    truth: PyReadonlyArrayDyn<'_, u32>,
    test: PyReadonlyArrayDyn<'_, u32>,
    truth_name: &str,
    test_name: &str,
    emd: Option<(String, usize, u32, bool)>,
) -> PyResult<std::collections::BTreeMap<String, f64>> {
    use numpy::PyUntypedArrayMethods;

    if truth.shape() != test.shape() {
        return Err(PyValueError::new_err("requires inputs on the same grid"));
    }
    let err = |_| PyValueError::new_err("inputs must be C-contiguous");
    let (a, b) = (
        truth.as_slice().map_err(err)?,
        test.as_slice().map_err(err)?,
    );
    let scores =
        cp_anywhere::overlap::objects(truth.shape(), a, b).map_err(PyValueError::new_err)?;
    let suffix = &format!("{truth_name}_{test_name}");
    let mut columns: std::collections::BTreeMap<_, _> =
        cp_anywhere::overlap::columns(scores, suffix).collect();
    if let Some((method, max_points, max_distance, penalize_missing)) = emd {
        let opts = cp_anywhere::overlap::EmdOptions::from_parts(
            if method == "skeleton" {
                cp_anywhere::overlap::Decimation::Skeleton
            } else {
                cp_anywhere::overlap::Decimation::KMeans
            },
            max_points,
            max_distance,
            penalize_missing,
        )
        .map_err(PyValueError::new_err)?;
        let value = cp_anywhere::overlap::object_emd(truth.shape(), a, b, opts)
            .map_err(PyValueError::new_err)?;
        columns.insert(format!("Overlap_EarthMoversDistance_{suffix}"), value);
    }
    Ok(columns)
}

#[pyfunction]
fn measure_object_skeleton<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    labels: PyReadonlyArrayDyn<'py, u32>,
    name: &str,
    options: (Option<usize>, bool),
    intensity: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    use cp_anywhere::object_skeleton::{measure_outputs, OutputOptions};
    use numpy::PyUntypedArrayMethods;
    if pixels.shape() != labels.shape() {
        return Err(PyValueError::new_err("requires inputs on the same grid"));
    }
    let err = |_| PyValueError::new_err("inputs must be C-contiguous");
    if intensity
        .as_ref()
        .is_some_and(|a| a.shape() != pixels.shape())
    {
        return Err(PyValueError::new_err(
            "graph intensity must use the skeleton grid",
        ));
    }
    let intensity = intensity
        .as_ref()
        .map(|a| a.as_slice().map_err(err))
        .transpose()?;
    let output = measure_outputs(
        pixels.shape(),
        labels.as_slice().map_err(err)?,
        pixels.as_slice().map_err(err)?,
        OutputOptions {
            max_hole: options.0,
            branchpoints: options.1,
            intensity,
        },
    )
    .map_err(PyValueError::new_err)?;
    let result = PyDict::new(py);
    let columns = PyDict::new(py);
    for (key, values) in cp_anywhere::object_skeleton::columns(output.values, name) {
        columns.set_item(key, PyArray1::from_vec(py, values))?;
    }
    result.set_item("columns", columns)?;
    result.set_item(
        "branchpoints",
        output.branchpoints.map(|v| PyArray1::from_vec(py, v)),
    )?;
    result.set_item("graph", output.graph.map(|g| (g.vertices_csv, g.edges_csv)))?;
    Ok(result)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(apr::encode_apr, module)?)?;
    module.add_function(wrap_pyfunction!(apr::inspect_apr, module)?)?;
    module.add_function(wrap_pyfunction!(apr::decode_apr, module)?)?;
    module.add_function(wrap_pyfunction!(apr::segment_apr, module)?)?;
    module.add_function(wrap_pyfunction!(projection::project_features, module)?)?;
    module.add_function(wrap_pyfunction!(projection::rank_features_by_axes, module)?)?;
    module.add_function(wrap_pyfunction!(measure_object_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(measure_image_overlap, module)?)?;
    module.add_function(wrap_pyfunction!(measure_object_overlap, module)?)?;
    module.add_function(wrap_pyfunction!(measure_binary_area, module)?)?;
    module.add_function(wrap_pyfunction!(measure_object_area, module)?)?;
    module.add_function(wrap_pyfunction!(measure_image_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(
        image_quality::measure_image_quality,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(measure, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_thresholds, module)?)?;
    module.add_function(wrap_pyfunction!(instance_f1, module)?)?;
    module.add_function(wrap_pyfunction!(foreground_dice, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_candidate, module)?)?;
    module.add_function(wrap_pyfunction!(search_classical, module)?)?;
    module.add_function(wrap_pyfunction!(auto_classical, module)?)?;
    module.add_function(wrap_pyfunction!(plan_classical, module)?)?;
    module.add_function(wrap_pyfunction!(apply_classical, module)?)?;
    autosegment_docs::register(module)?;
    cell_compare::register(module)?;
    object_export::register(module)?;
    module.add_function(wrap_pyfunction!(sample_parameters, module)?)?;
    module.add_function(wrap_pyfunction!(image_quality::assess_quality, module)?)?;
    module.add_function(wrap_pyfunction!(
        image_quality_summary::summarize_image_quality_thresholds,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(identify_primary_objects, module)?)?;
    module.add_function(wrap_pyfunction!(estimate_object_diameter, module)?)?;
    module.add_function(wrap_pyfunction!(identify_secondary_objects, module)?)?;
    module.add_function(wrap_pyfunction!(identify_tertiary_objects, module)?)?;
    module.add_function(wrap_pyfunction!(measure_granularity, module)?)?;
    module.add_function(wrap_pyfunction!(measure_intensity_distribution, module)?)?;
    module.add_function(wrap_pyfunction!(
        measure_intensity_distribution_channels,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(measure_texture, module)?)?;
    module.add_function(wrap_pyfunction!(measure_colocalization, module)?)?;
    module.add_function(wrap_pyfunction!(calculate_illumination_each, module)?)?;
    module.add_function(wrap_pyfunction!(calculate_illumination_across, module)?)?;
    module.add_function(wrap_pyfunction!(
        outline_overlay::render_outline_overlay,
        module
    )?)?;
    #[cfg(feature = "instanseg-model")]
    module.add_function(wrap_pyfunction!(instanseg::instanseg_segment, module)?)?;
    #[cfg(feature = "morphem-model")]
    module.add_function(wrap_pyfunction!(morphem::measure_morphem, module)?)?;
    #[cfg(feature = "sammed3d-model")]
    module.add_function(wrap_pyfunction!(sammed3d::measure_sammed3d, module)?)?;
    #[cfg(feature = "cellpose-model")]
    module.add_function(wrap_pyfunction!(cellpose::cellpose_segment, module)?)?;
    #[cfg(feature = "cellpose-model")]
    module.add_class::<model_registry::PyModelRegistry>()?;
    #[cfg(feature = "splinedist-model")]
    module.add_function(wrap_pyfunction!(splinedist::splinedist_segment, module)?)?;
    #[cfg(feature = "stardist-model")]
    module.add_function(wrap_pyfunction!(stardist::stardist_segment, module)?)?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (
    pixels, labels, rows, cols, image_name,
    bin_count=4, wants_scaled=true, maximum_radius=100.0,
    zernikes="none", zernike_degree=9, *, emit_overflow=None, float32=false,
))]
#[allow(clippy::too_many_arguments)]
fn measure_intensity_distribution<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    labels: PyReadonlyArrayDyn<'py, u32>,
    rows: usize,
    cols: usize,
    image_name: String,
    bin_count: usize,
    wants_scaled: bool,
    maximum_radius: f64,
    zernikes: &str,
    zernike_degree: u32,
    emit_overflow: Option<bool>,
    float32: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use cp_anywhere::intensity_distribution::{Config, PixelPrecision};

    let pixels_slice = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let labels_slice = labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?;
    let zernike_option = radial_zernikes(zernikes, zernike_degree)?;
    let config = Config {
        image_name,
        bin_count,
        wants_scaled,
        maximum_radius,
        zernikes: zernike_option,
    };
    let result = py
        .detach(|| {
            cp_anywhere::intensity_distribution::measure_with_precision(
                pixels_slice,
                labels_slice,
                rows,
                cols,
                &config,
                emit_overflow.unwrap_or(!wants_scaled),
                if float32 {
                    PixelPrecision::Float32
                } else {
                    PixelPrecision::Float64
                },
            )
        })
        .map_err(PyValueError::new_err)?;

    let root = PyDict::new(py);
    for (name, values) in result.columns {
        root.set_item(name, PyArray1::from_vec(py, values))?;
    }
    Ok(root)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn measure_intensity_distribution_channels<'py>(
    py: Python<'py>,
    channels: Vec<(String, PyReadonlyArrayDyn<'py, f64>, bool)>,
    labels: PyReadonlyArrayDyn<'py, u32>,
    rows: usize,
    cols: usize,
    bin_count: usize,
    wants_scaled: bool,
    maximum_radius: f64,
    zernikes: &str,
    zernike_degree: u32,
    emit_overflow: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use cp_anywhere::intensity_distribution::{Config, PixelPrecision, RadialGeometry};
    let labels = labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?;
    let inputs = channels
        .iter()
        .map(|(name, pixels, float32)| {
            let pixels = pixels
                .as_slice()
                .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
            let precision = if *float32 {
                PixelPrecision::Float32
            } else {
                PixelPrecision::Float64
            };
            Ok((name, pixels, precision))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let config = Config {
        image_name: String::new(),
        bin_count,
        wants_scaled,
        maximum_radius,
        zernikes: radial_zernikes(zernikes, zernike_degree)?,
    };
    let results = py
        .detach(|| {
            let geometry = RadialGeometry::prepare(labels, rows, cols, &config)?;
            inputs
                .iter()
                .map(|(name, pixels, precision)| {
                    geometry.measure(pixels, name, emit_overflow, *precision)
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .map_err(PyValueError::new_err)?;
    let root = PyDict::new(py);
    for ((name, _, _), result) in inputs.into_iter().zip(results) {
        let columns = PyDict::new(py);
        for (column, values) in result.columns {
            columns.set_item(column, PyArray1::from_vec(py, values))?;
        }
        root.set_item(name, columns)?;
    }
    Ok(root)
}

fn radial_zernikes(
    zernikes: &str,
    degree: u32,
) -> PyResult<cp_anywhere::intensity_distribution::ZernikeOption> {
    use cp_anywhere::intensity_distribution::ZernikeOption;
    match zernikes {
        "none" => Ok(ZernikeOption::None),
        "magnitudes" => Ok(ZernikeOption::Magnitudes { degree }),
        "magnitudes_and_phase" => Ok(ZernikeOption::MagnitudesAndPhase { degree }),
        other => Err(PyValueError::new_err(format!(
            "unsupported zernikes option: {other:?}; use 'none', 'magnitudes', or 'magnitudes_and_phase'"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (
    pixels, labels, rows, cols, image_name,
    gray_levels, scales, wants_image_measurements, wants_object_measurements, float32=false,
))]
#[allow(clippy::too_many_arguments)]
fn measure_texture<'py>(
    py: Python<'py>,
    pixels: PyReadonlyArrayDyn<'py, f64>,
    labels: PyReadonlyArrayDyn<'py, u32>,
    rows: usize,
    cols: usize,
    image_name: String,
    gray_levels: u32,
    scales: Vec<u32>,
    wants_image_measurements: bool,
    wants_object_measurements: bool,
    float32: bool,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    use cp_anywhere::texture::{self, Config};

    let pixels_slice = pixels
        .as_slice()
        .map_err(|_| PyValueError::new_err("pixels must be C-contiguous"))?;
    let labels_slice = labels
        .as_slice()
        .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))?;
    let config = Config {
        gray_levels,
        scales,
        wants_image_measurements,
        wants_object_measurements,
    };
    let result = py
        .detach(|| {
            let measure = if float32 {
                texture::measure_float32
            } else {
                texture::measure
            };
            measure(pixels_slice, rows, cols, labels_slice, &image_name, &config)
        })
        .map_err(PyValueError::new_err)?;

    let image_dict = PyDict::new(py);
    for (name, value) in result.image {
        image_dict.set_item(name, value)?;
    }
    let object_dict = PyDict::new(py);
    for (name, values) in result.objects {
        object_dict.set_item(name, PyArray1::from_vec(py, values))?;
    }
    Ok((image_dict, object_dict))
}

#[pyfunction]
#[pyo3(signature = (
    images, rows, cols, masks=None, labels=None,
    threshold_percent=15.0, fast_costes="faster", costes_scale_max=255.0,
    do_corr_and_slope=true, do_manders=true, do_rwc=true, do_overlap=true,
    do_costes=true, wants_image_measurements=true, wants_object_measurements=true,
    *, float32=false,
))]
#[allow(clippy::too_many_arguments)]
fn measure_colocalization<'py>(
    py: Python<'py>,
    images: &Bound<'py, PyDict>,
    rows: usize,
    cols: usize,
    masks: Option<&Bound<'py, PyDict>>,
    labels: Option<PyReadonlyArrayDyn<'py, u32>>,
    threshold_percent: f64,
    fast_costes: &str,
    costes_scale_max: f64,
    do_corr_and_slope: bool,
    do_manders: bool,
    do_rwc: bool,
    do_overlap: bool,
    do_costes: bool,
    wants_image_measurements: bool,
    wants_object_measurements: bool,
    float32: bool,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    use cp_anywhere::colocalization::{Config, FastCostesMode};

    let mut image_names: Vec<String> = Vec::with_capacity(images.len());
    let mut image_arrays: Vec<PyReadonlyArrayDyn<'py, f64>> = Vec::with_capacity(images.len());
    for (key, value) in images.iter() {
        image_names.push(key.extract()?);
        image_arrays.push(value.extract()?);
    }
    let mut image_slices: Vec<&[f64]> = Vec::with_capacity(image_arrays.len());
    for array in &image_arrays {
        image_slices.push(
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("image arrays must be C-contiguous"))?,
        );
    }
    let image_pairs: Vec<(&str, &[f64])> = image_names
        .iter()
        .map(String::as_str)
        .zip(image_slices.iter().copied())
        .collect();

    let mut mask_names: Vec<String> = Vec::new();
    let mut mask_arrays: Vec<PyReadonlyArrayDyn<'py, bool>> = Vec::new();
    if let Some(mask_dict) = masks {
        for (key, value) in mask_dict.iter() {
            mask_names.push(key.extract()?);
            mask_arrays.push(value.extract()?);
        }
    }
    let mut mask_slices: Vec<&[bool]> = Vec::with_capacity(mask_arrays.len());
    for array in &mask_arrays {
        mask_slices.push(
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("mask arrays must be C-contiguous"))?,
        );
    }
    let mask_pairs: Vec<(&str, &[bool])> = mask_names
        .iter()
        .map(String::as_str)
        .zip(mask_slices.iter().copied())
        .collect();
    let mask_option = if mask_pairs.is_empty() {
        None
    } else {
        Some(mask_pairs.as_slice())
    };

    let labels_array = labels
        .as_ref()
        .map(|array| {
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err("labels must be C-contiguous"))
        })
        .transpose()?;

    let fast_costes_mode = match fast_costes {
        "faster" => FastCostesMode::Faster,
        "fast" => FastCostesMode::Fast,
        "accurate" => FastCostesMode::Accurate,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported fast_costes option: {other:?}; use 'faster', 'fast', or 'accurate'"
            )))
        }
    };
    let config = Config {
        threshold_percent,
        fast_costes: fast_costes_mode,
        costes_scale_max,
        do_corr_and_slope,
        do_manders,
        do_rwc,
        do_overlap,
        do_costes,
        wants_image_measurements,
        wants_object_measurements,
    };
    let result = py
        .detach(|| {
            let measure = if float32 {
                cp_anywhere::colocalization::measure_prepared_float32
            } else {
                cp_anywhere::colocalization::measure
            };
            measure(&image_pairs, rows, cols, mask_option, labels_array, &config)
        })
        .map_err(PyValueError::new_err)?;

    let image_dict = PyDict::new(py);
    for (name, value) in result.image {
        image_dict.set_item(name, value)?;
    }
    let object_dict = PyDict::new(py);
    for (name, values) in result.objects {
        object_dict.set_item(name, PyArray1::from_vec(py, values))?;
    }
    Ok((image_dict, object_dict))
}
