use std::collections::{BTreeMap, BTreeSet};

use crate::illumination::{
    self, Config, FilterSizeMethod, IntensityChoice, RescaleOption, SmoothingMethod,
};
use crate::segmentation::secondary::{
    identify_secondary_objects, SecondaryMethod, SecondaryObjectsConfig,
};
use crate::segmentation::tertiary::identify_tertiary_objects;
use crate::segmentation::{
    build_config, identify_primary_objects, ConfigParams, IdentifyPrimaryObjectsConfig,
};
use serde::Deserialize;
use serde_json::Value;

use super::{measure, Dtype, PipelineInputs, Plane, RunResult, State, TertiaryObjectsResult};

fn steps<'a>(plan: &'a Value, key: &str) -> impl Iterator<Item = &'a Value> {
    plan[key].as_array().into_iter().flatten()
}

fn text<'a>(step: &'a Value, key: &str) -> Result<&'a str, String> {
    step[key]
        .as_str()
        .ok_or_else(|| format!("invalid pipeline setting {key}"))
}

fn boolean(step: &Value, key: &str) -> Result<bool, String> {
    step[key]
        .as_bool()
        .ok_or_else(|| format!("invalid pipeline setting {key}"))
}

fn number(step: &Value, key: &str) -> Result<f64, String> {
    step[key]
        .as_f64()
        .ok_or_else(|| format!("invalid pipeline setting {key}"))
}

fn size(step: &Value, key: &str) -> Result<usize, String> {
    step[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("invalid pipeline setting {key}"))
}

fn require_image<'a>(state: &'a State, module: &str, name: &str) -> Result<&'a Plane, String> {
    state
        .image(name)
        .ok_or_else(|| format!("{module} needs image {name:?}, not provided to run()"))
}

pub(super) fn missing_objects(module: &str, name: &str) -> String {
    format!("{module} needs object set {name:?}. Supply its labels in objects or enable a supported producer.")
}

pub(super) fn missing_diagnostics(name: &str) -> String {
    format!("MeasureObjectNeighbors on {name:?} needs small-removed labels from a supported producer or object_diagnostics")
}

fn grid(shape: &[usize]) -> Result<(usize, usize), String> {
    match shape {
        &[rows, cols] => Ok((rows, cols)),
        _ => Err("expected a nonempty 2D array".into()),
    }
}

fn insert_image(state: &mut State, name: &str, shape: Vec<usize>, values: Vec<f64>) {
    let plane = Plane {
        shape,
        values,
        dtype: Dtype::Float64,
    };
    state.derived.insert(name.into());
    if let Some((_, current)) = state.images.iter_mut().find(|(key, _)| key == name) {
        *current = plane;
    } else {
        state.images.push((name.into(), plane));
    }
}

fn illumination_config(step: &Value) -> Result<Config, String> {
    Ok(Config {
        intensity_choice: match text(step, "intensity_choice")? {
            "Regular" => IntensityChoice::Regular,
            "Background" => IntensityChoice::Background,
            other => {
                return Err(format!(
                    "unsupported illumination intensity choice {other:?}"
                ))
            }
        },
        block_size: size(step, "block_size")?,
        dilate_objects: boolean(step, "dilate_objects")?,
        object_dilation_radius: size(step, "object_dilation_radius")?,
        smoothing_method: match text(step, "smoothing_method")? {
            "No smoothing" => SmoothingMethod::None,
            "Median Filter" => SmoothingMethod::MedianFilter,
            "Gaussian Filter" => SmoothingMethod::GaussianFilter,
            "Fit Polynomial" => SmoothingMethod::FitPolynomial,
            "Smooth to Average" => SmoothingMethod::ToAverage,
            other => {
                return Err(format!(
                    "unsupported illumination smoothing method {other:?}"
                ))
            }
        },
        automatic_object_width: match text(step, "automatic_object_width")? {
            "Automatic" => FilterSizeMethod::Automatic,
            "Object size" => FilterSizeMethod::ObjectSize,
            "Manually" => FilterSizeMethod::Manually,
            other => {
                return Err(format!(
                    "unsupported illumination filter size method {other:?}"
                ))
            }
        },
        object_width: number(step, "object_width")?,
        size_of_smoothing_filter: number(step, "size_of_smoothing_filter")?,
        rescale_option: match text(step, "rescale_option")? {
            "Yes" => RescaleOption::Yes,
            "No" => RescaleOption::No,
            "Median" => RescaleOption::Median,
            other => return Err(format!("unsupported illumination rescale option {other:?}")),
        },
    })
}

fn run_calculate(step: &Value, state: &mut State) -> Result<(), String> {
    let input = require_image(
        state,
        "CorrectIlluminationCalculate",
        text(step, "input_image")?,
    )?;
    let (rows, cols) = grid(&input.shape)?;
    let values = illumination::calculate_each(
        &input.converted(),
        None,
        rows,
        cols,
        &illumination_config(step)?,
    )?;
    insert_image(
        state,
        text(step, "output_image")?,
        input.shape.clone(),
        values,
    );
    Ok(())
}

fn run_apply(step: &Value, state: &mut State) -> Result<(), String> {
    let low = boolean(step, "truncate_low")?;
    let high = boolean(step, "truncate_high")?;
    for entry in steps(step, "images") {
        let input = require_image(
            state,
            "CorrectIlluminationApply",
            text(entry, "input_image")?,
        )?;
        let function = require_image(
            state,
            "CorrectIlluminationApply",
            text(entry, "illumination_function_image")?,
        )?;
        if input.shape != function.shape {
            return Err("image and illumination_function must have equal dimensions".into());
        }
        let subtract = match text(entry, "divide_or_subtract")? {
            "Subtract" => true,
            "Divide" => false,
            other => return Err(format!("unsupported illumination application {other:?}")),
        };
        let values = input
            .converted()
            .into_iter()
            .zip(function.converted())
            .map(|(p, f)| {
                let mut value = if subtract { p - f } else { p / f };
                if (subtract || low) && value < 0.0 {
                    value = 0.0;
                }
                if high && value > 1.0 {
                    value = 1.0;
                }
                value as f32 as f64
            })
            .collect();
        insert_image(
            state,
            text(entry, "output_image")?,
            input.shape.clone(),
            values,
        );
    }
    Ok(())
}

fn run_image_math(step: &Value, state: &mut State) -> Result<(), String> {
    let input = require_image(state, "ImageMath", text(step, "input_image")?)?;
    grid(&input.shape)?;
    let input_factor = number(step, "input_factor")?;
    let output_factor = number(step, "output_factor")?;
    let addend = number(step, "addend")?;
    let low = boolean(step, "truncate_low")?;
    let high = boolean(step, "truncate_high")?;
    let replace_nan = boolean(step, "replace_nan")?;
    let values = input
        .converted()
        .into_iter()
        .map(|pixel| {
            let mut pixel = pixel as f32;
            if input_factor != 1.0 {
                pixel *= input_factor as f32;
            }
            if output_factor != 1.0 {
                pixel *= output_factor as f32;
            }
            if addend != 0.0 {
                pixel += addend as f32;
            }
            if (low && pixel < 0.0) || (replace_nan && pixel.is_nan()) {
                pixel = 0.0;
            }
            if high && pixel > 1.0 {
                pixel = 1.0;
            }
            f64::from(pixel)
        })
        .collect();
    insert_image(
        state,
        text(step, "output_image")?,
        input.shape.clone(),
        values,
    );
    Ok(())
}

#[derive(Deserialize)]
struct QualityStep {
    all_loaded: bool,
    groups: Vec<QualityGroup>,
}

#[derive(Deserialize)]
struct QualityGroup {
    images: Vec<String>,
    blur_scales: Vec<usize>,
    saturation: bool,
    include_scaling: bool,
    #[serde(default)]
    intensity: bool,
    #[serde(default)]
    thresholds: Vec<QualityThreshold>,
    #[serde(default)]
    all_thresholds: bool,
}

#[derive(Deserialize)]
struct QualityThreshold {
    method: String,
    object_fraction: f64,
    two_class: bool,
    weighted_variance: bool,
    middle_to_foreground: bool,
}

impl QualityGroup {
    /// The threshold groups to calculate: all methods, or the listed groups.
    fn threshold_specs(&self) -> Result<Vec<crate::image_quality::ThresholdSpec>, String> {
        use crate::image_quality::{all_threshold_specs, ThresholdMethod, ThresholdSpec};
        if self.all_thresholds {
            return Ok(all_threshold_specs());
        }
        self.thresholds
            .iter()
            .map(|t| {
                Ok(ThresholdSpec {
                    method: ThresholdMethod::parse(&t.method).ok_or_else(|| {
                        format!(
                            "MeasureImageQuality does not support thresholding method {:?}",
                            t.method
                        )
                    })?,
                    object_fraction: t.object_fraction,
                    two_class: t.two_class,
                    weighted_variance: t.weighted_variance,
                    middle_to_foreground: t.middle_to_foreground,
                })
            })
            .collect()
    }
}

type ImageColumns = BTreeMap<String, crate::Column>;

fn run_quality(
    step: &Value,
    state: &State,
    loaded: &BTreeSet<String>,
    scaling: &BTreeMap<String, f64>,
    columns: &mut ImageColumns,
) -> Result<(), String> {
    use crate::image_quality::{measure, Options};
    let step = QualityStep::deserialize(step).map_err(|e| format!("MeasureImageQuality: {e}"))?;
    for group in step.groups {
        let thresholds = group.threshold_specs()?;
        let names: Vec<_> = if step.all_loaded {
            loaded.iter().collect()
        } else {
            group.images.iter().collect()
        };
        for name in names {
            let plane = require_image(state, "MeasureImageQuality", name)?;
            // CellProfiler turns binary inputs into float64 grayscale views
            // before measuring them, irrespective of the number of pixels.
            let values = measure(
                &plane.shape,
                &plane.converted(),
                state.masks.get(name).map(Vec::as_slice),
                name,
                Options {
                    blur_scales: &group.blur_scales,
                    saturation: group.saturation,
                    include_scaling: group.include_scaling,
                    scaling: scaling
                        .get(name)
                        .copied()
                        .filter(|_| !state.derived.contains(name)),
                    float32: !matches!(plane.dtype, Dtype::Bool),
                    intensity: group.intensity,
                    thresholds: &thresholds,
                },
            )?;
            columns.extend(
                values
                    .into_iter()
                    .map(|(name, value)| (name, crate::Column::Float(vec![value]))),
            );
        }
    }
    Ok(())
}

fn run_preprocessing(
    plan: &Value,
    state: &mut State,
    loaded: &BTreeSet<String>,
    scaling: &BTreeMap<String, f64>,
    columns: &mut ImageColumns,
) -> Result<bool, String> {
    let mut calculate = steps(plan, "illumination_calculate_steps");
    let mut apply = steps(plan, "illumination_apply_steps");
    let mut math = steps(plan, "image_math_steps");
    let mut quality = steps(plan, "image_quality_steps");
    let mut flags = steps(plan, "flag_image_steps");
    for module in steps(plan, "image_step_order") {
        let missing = || format!("missing preprocessing step {module}");
        match module.as_str() {
            Some("CorrectIlluminationCalculate") => {
                run_calculate(calculate.next().ok_or_else(missing)?, state)?
            }
            Some("CorrectIlluminationApply") => {
                run_apply(apply.next().ok_or_else(missing)?, state)?
            }
            Some("ImageMath") => run_image_math(math.next().ok_or_else(missing)?, state)?,
            Some("MeasureImageQuality") => {
                run_quality(
                    quality.next().ok_or_else(missing)?,
                    state,
                    loaded,
                    scaling,
                    columns,
                )?;
            }
            Some("FlagImage") => {
                use super::flag_image::{evaluate_with, FlagTable, Step};
                use crate::Column;
                let step = Step::deserialize(flags.next().ok_or_else(missing)?)
                    .map_err(|e| format!("FlagImage: {e}"))?;
                let mut table = FlagTable::default();
                for (name, column) in columns.iter() {
                    let value = match column {
                        Column::Float(values) => values.first().copied(),
                        Column::Int(values) => values.first().map(|&value| value as f64),
                    };
                    if let Some(value) = value {
                        table.set_image(name, value);
                    }
                }
                let (values, skip) =
                    evaluate_with(&step, &table, &state.rules, state.last_image_set)?;
                columns.extend(
                    values
                        .into_iter()
                        .map(|(name, value)| (name, Column::Int(vec![value]))),
                );
                if skip {
                    return Ok(true);
                }
            }
            _ => return Err(format!("unknown preprocessing module {module}")),
        }
    }
    Ok(false)
}

fn segmentation_pixels(plane: &Plane) -> Result<std::borrow::Cow<'_, [f64]>, String> {
    use std::borrow::Cow;
    let divisor = match plane.dtype {
        Dtype::Uint8 => u8::MAX as f64,
        Dtype::Uint16 => u16::MAX as f64,
        Dtype::Uint32 => u32::MAX as f64,
        Dtype::Bool | Dtype::Float16 | Dtype::Float32 | Dtype::Float64 => {
            return Ok(Cow::Borrowed(&plane.values))
        }
        other => {
            return Err(format!(
                "rescale=True does not support dtype {other:?} for segmentation"
            ))
        }
    };
    // Python's segmentation wrappers divide raw integer pixels in f64, not
    // in the f32 conversion used for measurement and illumination.
    Ok(Cow::Owned(
        plane.values.iter().map(|p| p / divisor).collect(),
    ))
}

fn segmentation_config(
    step: &Value,
    plane: &Plane,
) -> Result<IdentifyPrimaryObjectsConfig, String> {
    let mut raw = step["config"].clone();
    let obj = raw
        .as_object_mut()
        .ok_or("missing segmentation configuration")?;
    // The secondary module's boolean hole filling setting is not the
    // primary module's three-way fill_holes enum.
    if obj.get("fill_holes").is_some_and(Value::is_boolean) {
        obj.remove("fill_holes");
    }
    if let Some(threshold) = obj.remove("threshold") {
        if threshold.is_number() {
            obj.insert("threshold_method".into(), "manual".into());
            obj.insert("threshold_value".into(), threshold);
        } else {
            obj.insert("threshold_method".into(), threshold);
        }
    }
    let mut config: ConfigParams = serde_json::from_value(raw).map_err(|e| e.to_string())?;
    if step["config"]["threshold_range"].is_null() && plane.dtype.integer_range().is_none() {
        config.threshold_range = (f64::NEG_INFINITY, f64::INFINITY);
    }
    build_config(&config)
}

const PRODUCERS: [(&str, &str); 4] = [
    ("watershed_steps", "Watershed"),
    ("segmentation_steps", "IdentifyPrimaryObjects"),
    ("secondary_steps", "IdentifySecondaryObjects"),
    ("tertiary_steps", "IdentifyTertiaryObjects"),
];

fn check_object_dependencies(plan: &Value, state: &State) -> Result<(), String> {
    let mut available: BTreeSet<&str> = state.raw_labels.keys().map(String::as_str).collect();
    let mut full: BTreeSet<&str> = state
        .object_diagnostics
        .keys()
        .map(String::as_str)
        .collect();
    for (key, module) in PRODUCERS {
        for step in steps(plan, key) {
            let name = text(step, "output_object")?;
            if available.contains(name) {
                return Err(format!(
                    "Supplied object set {name:?} is produced by {module}"
                ));
            }
        }
    }
    for step in steps(plan, "watershed_steps") {
        let name = text(step, "output_object")?;
        if !available.insert(name)
            || PRODUCERS.iter().any(|&(field, _)| {
                field != "watershed_steps"
                    && steps(plan, field).any(|s| s["output_object"].as_str() == Some(name))
            })
        {
            return Err(format!(
                "Object set {name:?} is already produced by the pipeline"
            ));
        }
    }
    for step in steps(plan, "segmentation_steps") {
        let name = text(step, "output_object")?;
        available.insert(name);
        full.insert(name);
    }
    // Secondary steps use only primary results or explicit retained labels as seeds.
    for step in steps(plan, "secondary_steps") {
        let seed = text(step, "primary_object")?;
        if !available.contains(seed) {
            return Err(missing_objects("IdentifySecondaryObjects", seed));
        }
    }
    for step in steps(plan, "secondary_steps") {
        let name = text(step, "output_object")?;
        available.insert(name);
        full.insert(name);
    }
    for step in steps(plan, "tertiary_steps") {
        for key in ["primary_object", "secondary_object"] {
            let name = text(step, key)?;
            if !available.contains(name) && state.image(name).is_none() {
                return Err(missing_objects("IdentifyTertiaryObjects", name));
            }
            // The executor keeps a copy if a legacy image was used as labels.
            available.insert(name);
        }
        let name = text(step, "output_object")?;
        available.insert(name);
        full.insert(name);
    }
    for step in steps(plan, "measurement_steps") {
        let module = text(step, "module_name")?;
        for entry in steps(step, "objects") {
            let name = entry.as_str().ok_or("invalid object name")?;
            if !available.contains(name) && state.image(name).is_none() {
                return Err(missing_objects(module, name));
            }
            if step["wants_excluded_objects"].as_bool() == Some(true) && !full.contains(name) {
                return Err(missing_diagnostics(name));
            }
        }
    }
    for (key, module) in [
        ("granularity_steps", "MeasureGranularity"),
        (
            "intensity_distribution_steps",
            "MeasureObjectIntensityDistribution",
        ),
        ("texture_steps", "MeasureTexture"),
        ("colocalization_steps", "MeasureColocalization"),
    ] {
        for step in steps(plan, key) {
            for entry in steps(step, "objects") {
                let name = entry.as_str().ok_or("invalid object name")?;
                if !available.contains(name) {
                    return Err(missing_objects(module, name));
                }
            }
        }
    }
    for step in steps(plan, "overlay_outlines_steps") {
        for outline in steps(step, "outlines") {
            let name = text(outline, "objects_name")?;
            if !available.contains(name) && state.image(name).is_none() {
                return Err(missing_objects("OverlayOutlines", name));
            }
        }
    }
    Ok(())
}

fn run_watershed(plan: &Value, state: &mut State) -> Result<(), String> {
    use crate::segmentation::advanced_watershed::{
        refine_distance, Declump, DeclumpPass, Reference,
    };
    use crate::segmentation::distance_watershed::distance_watershed_with_options;

    let module = "Watershed";
    for step in steps(plan, "watershed_steps") {
        let image = require_image(state, module, text(step, "input_image")?)?;
        let shape: [usize; 3] = image
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| "Watershed requires a 3D ZYX surface")?;
        let declump = &step["declump"];
        let settings: Option<Declump> =
            serde_json::from_value(declump.clone()).map_err(|e| format!("Watershed: {e}"))?;
        let reference = if let Some(name) = declump["reference_image"].as_str() {
            let reference = require_image(state, module, name)?;
            if reference.shape != image.shape {
                return Err("Watershed reference image must have the surface shape".into());
            }
            Some((
                reference.converted(),
                !matches!(reference.dtype, Dtype::Bool),
            ))
        } else {
            None
        };
        let connectivity = size(step, "connectivity")?;
        let pass = settings.as_ref().map(|settings| DeclumpPass {
            settings,
            connectivity,
            reference: reference.as_ref().map(|(pixels, float32)| Reference {
                pixels,
                float32: *float32,
            }),
        });
        let labels = if step["distance_footprint"].is_null() {
            run_marker_watershed(step, state, image, &shape, pass)?
        } else {
            let pixels = image.converted();
            let footprint = size(step, "distance_footprint")?;
            let downsample = size(step, "downsample")?;
            let float32 = !matches!(image.dtype, Dtype::Bool);
            match pass {
                None => distance_watershed_with_options(
                    &pixels, &shape, footprint, downsample, float32,
                )?,
                Some(pass) => {
                    refine_distance(&pixels, &shape, footprint, downsample, float32, pass)
                        .map_err(|e| format!("Watershed: {e}"))?
                }
            }
        };
        let name = text(step, "output_object")?.to_owned();
        state.shapes.insert(name.clone(), shape.to_vec());
        state.raw_labels.insert(name, labels);
    }
    Ok(())
}

fn run_marker_watershed(
    step: &Value,
    state: &State,
    image: &Plane,
    shape: &[usize; 3],
    pass: Option<crate::segmentation::advanced_watershed::DeclumpPass<'_>>,
) -> Result<Vec<u32>, String> {
    use crate::segmentation::advanced_watershed::refine_markers;
    use crate::segmentation::watershed::{marker_watershed, MarkerWatershedOptions};

    let module = "Watershed";
    let markers = require_image(state, module, text(step, "markers_image")?)?;
    if markers.shape != image.shape
        || !matches!(markers.dtype, Dtype::Uint8 | Dtype::Uint16 | Dtype::Uint32)
    {
        return Err("Watershed requires an integer marker image with the surface shape".into());
    }
    let seeds = markers.labels().map_err(|e| format!("Watershed: {e}"))?;
    let mask = if let Some(name) = step["mask_image"].as_str() {
        let mask = require_image(state, module, name)?;
        if mask.shape != image.shape {
            return Err("Watershed mask must have the surface shape".into());
        }
        Some(mask.values.iter().map(|&v| v != 0.0).collect::<Vec<_>>())
    } else {
        None
    };
    let options = MarkerWatershedOptions {
        connectivity: size(step, "connectivity")?,
        compactness: number(step, "compactness")?,
        watershed_line: boolean(step, "watershed_line")?,
    };
    let pixels = image.converted();
    let first = marker_watershed(&pixels, &seeds, mask.as_deref(), shape, options)
        .map_err(|e| format!("Watershed: {e}"))?;
    match pass {
        None => Ok(first),
        Some(pass) => {
            refine_markers(&pixels, &first, shape, pass).map_err(|e| format!("Watershed: {e}"))
        }
    }
}

fn run_segmentation(plan: &Value, state: &mut State) -> Result<(), String> {
    for step in steps(plan, "segmentation_steps") {
        let image = require_image(state, "IdentifyPrimaryObjects", text(step, "input_image")?)?;
        let (rows, cols) = grid(&image.shape)?;
        let result = identify_primary_objects(
            &segmentation_pixels(image)?,
            None,
            None,
            rows,
            cols,
            &segmentation_config(step, image)?,
        )?;
        let name = text(step, "output_object")?.to_owned();
        let shape = image.shape.clone();
        state.primary_shapes.insert(name.clone(), shape.clone());
        state.shapes.insert(name.clone(), shape);
        state.primary.insert(name, result);
    }
    for step in steps(plan, "secondary_steps") {
        let image = require_image(
            state,
            "IdentifySecondaryObjects",
            text(step, "input_image")?,
        )?;
        let seed = text(step, "primary_object")?;
        let (seed_shape, kept, unedited) = if let Some(primary) = state.primary.get(seed) {
            (
                &state.primary_shapes[seed],
                &primary.labels,
                &primary.unedited_labels,
            )
        } else if let Some(kept) = state.raw_labels.get(seed) {
            // A small-removed diagnostic is not an unedited seed plane.
            (&state.shapes[seed], kept, kept)
        } else {
            return Err(missing_objects("IdentifySecondaryObjects", seed));
        };
        if *seed_shape != image.shape {
            return Err("primary labels must have the image shape".into());
        }
        let (rows, cols) = grid(&image.shape)?;
        let threshold = segmentation_config(step, image)?;
        let raw = &step["config"];
        let (method, regularization_factor, distance_to_dilate) = match text(raw, "method")? {
            "propagation" => (
                SecondaryMethod::Propagation,
                number(raw, "regularization_factor")?,
                10.0,
            ),
            "distance_n" => (
                SecondaryMethod::DistanceN,
                0.05,
                number(raw, "distance_to_dilate")?,
            ),
            "watershed_image" => (SecondaryMethod::WatershedImage, 0.05, 10.0),
            "watershed_gradient" => (SecondaryMethod::WatershedGradient, 0.05, 10.0),
            other => return Err(format!("unsupported secondary method {other:?}")),
        };
        let result = identify_secondary_objects(
            &segmentation_pixels(image)?,
            None,
            None,
            unedited,
            kept,
            rows,
            cols,
            &SecondaryObjectsConfig {
                method,
                regularization_factor,
                distance_to_dilate,
                fill_holes: boolean(raw, "fill_holes")?,
                discard_edge: raw.get("discard_edge").is_some() && boolean(raw, "discard_edge")?,
                threshold_method: threshold.threshold_method,
                threshold_correction_factor: threshold.threshold_correction_factor,
                threshold_range: threshold.threshold_range,
                threshold_smoothing_scale: threshold.threshold_smoothing_scale,
                log_transform: threshold.log_transform,
                threshold_scope: threshold.threshold_scope,
            },
        )?;
        let name = text(step, "output_object")?.to_owned();
        state.shapes.insert(name.clone(), image.shape.clone());
        state.secondary.insert(name, result);
    }
    for step in steps(plan, "tertiary_steps") {
        let primary = text(step, "primary_object")?;
        let secondary = text(step, "secondary_object")?;
        for name in [primary, secondary] {
            if state.objects(name).is_none() {
                let image = state
                    .image(name)
                    .ok_or_else(|| format!("IdentifyTertiaryObjects needs object set {name:?}"))?;
                state.raw_labels.insert(name.into(), image.labels()?);
                // Keep the raw input shape alongside its label copy.
                let shape = state
                    .image(name)
                    .ok_or("missing label input")?
                    .shape
                    .clone();
                state.shapes.insert(name.into(), shape);
            }
        }
        let (shape, smaller) = state.objects(primary).ok_or("missing smaller object set")?;
        let (larger_shape, larger) = state
            .objects(secondary)
            .ok_or("missing larger object set")?;
        if shape != larger_shape {
            return Err("primary and secondary label arrays must have matching shapes".into());
        }
        let (rows, cols) = grid(shape)?;
        let labels = identify_tertiary_objects(
            smaller,
            larger,
            cols,
            rows,
            boolean(step, "shrink_primary")?,
        )?;
        let name = text(step, "output_object")?.to_owned();
        state.shapes.insert(name.clone(), shape.to_vec());
        state
            .tertiary
            .insert(name, TertiaryObjectsResult { labels });
    }
    Ok(())
}

fn input_labels(name: &str, plane: &Plane) -> Result<Vec<u32>, String> {
    if name.is_empty() {
        return Err("object names must not be empty".into());
    }
    plane
        .validate()
        .map_err(|e| format!("object set {name:?}: {e}"))?;
    let labels = plane
        .labels()
        .map_err(|e| format!("object set {name:?}: {e}"))?;
    if labels.iter().any(|&id| id > crate::MAX_LABEL) {
        return Err(format!(
            "object set {name:?}: labels must not exceed {}",
            crate::MAX_LABEL
        ));
    }
    Ok(labels)
}

fn watershed_measurements(
    plan: &Value,
    state: &State,
    table: &mut Option<crate::ResultTable>,
) -> Result<(), String> {
    for step in steps(plan, "watershed_steps") {
        let name = text(step, "output_object")?;
        let (shape, labels) = state
            .objects(name)
            .ok_or_else(|| missing_objects("Watershed", name))?;
        let count = labels.iter().copied().max().unwrap_or(0);
        let mut sums = vec![([0.0; 3], 0usize); count as usize];
        for (i, &label) in labels.iter().enumerate() {
            if label == 0 {
                continue;
            }
            let (coordinates, size) = &mut sums[label as usize - 1];
            for (sum, coord) in coordinates.iter_mut().zip(crate::coords(i, shape)) {
                *sum += coord as f64;
            }
            *size += 1;
        }
        let table = table.get_or_insert_with(empty_table);
        table.features.entry("Image".into()).or_default().insert(
            format!("Count_{name}"),
            crate::Column::Float(vec![f64::from(count)]),
        );
        let columns = table.features.entry(name.to_owned()).or_default();
        for (axis, name) in ["Z", "Y", "X"].into_iter().enumerate() {
            columns.insert(
                format!("Location_Center_{name}"),
                crate::Column::Float(
                    sums.iter()
                        .map(|(sum, size)| sum[axis] / *size as f64)
                        .collect(),
                ),
            );
        }
        let ids: Vec<i64> = (1..=i64::from(count)).collect();
        columns.insert(
            "Number_Object_Number".into(),
            crate::Column::Int(ids.clone()),
        );
        table.object_ids.insert(name.to_owned(), ids);
    }
    Ok(())
}

fn empty_table() -> crate::ResultTable {
    crate::ResultTable {
        features: BTreeMap::new(),
        object_ids: BTreeMap::new(),
        relationships: Vec::new(),
    }
}

/// Evaluate late FlagImage steps in file order against the measurement table.
/// A skip stops later steps, as it stops later modules in CellProfiler.
fn run_late_flags(
    plan: &Value,
    state: &State,
    measurements: &mut Option<crate::ResultTable>,
) -> Result<bool, String> {
    use super::flag_image::{evaluate_with, FlagTable, Step};
    use crate::Column;
    for raw in steps(plan, "flag_image_steps") {
        let step = Step::deserialize(raw).map_err(|e| format!("FlagImage: {e}"))?;
        if !step.late {
            continue;
        }
        let table = measurements.get_or_insert_with(empty_table);
        let mut view = FlagTable::default();
        for (scope, columns) in &table.features {
            for (name, column) in columns {
                let values: Vec<f64> = match column {
                    Column::Float(values) => values.clone(),
                    Column::Int(values) => values.iter().map(|&v| v as f64).collect(),
                };
                if scope == "Image" {
                    if let Some(&value) = values.first() {
                        view.set_image(name, value);
                    }
                } else {
                    view.set_objects(scope, name, values);
                }
            }
        }
        let (values, skip) = evaluate_with(&step, &view, &state.rules, state.last_image_set)?;
        table.features.entry("Image".into()).or_default().extend(
            values
                .into_iter()
                .map(|(name, value)| (name, Column::Int(vec![value]))),
        );
        if skip {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn run(
    plan: &Value,
    inputs: PipelineInputs,
    object_order_error: Option<&str>,
) -> Result<RunResult, String> {
    let PipelineInputs {
        images,
        objects,
        object_diagnostics,
        scaling,
        masks,
        rules,
        last_image_set,
    } = inputs;
    let mut names = BTreeSet::new();
    for (name, plane) in &images {
        if !names.insert(name.clone()) {
            return Err(format!("duplicate image name {name:?}"));
        }
        plane
            .validate()
            .map_err(|error| format!("image {name:?}: {error}"))?;
    }
    let mut state = State {
        images,
        primary: Default::default(),
        secondary: Default::default(),
        tertiary: Default::default(),
        raw_labels: Default::default(),
        object_diagnostics: Default::default(),
        shapes: Default::default(),
        primary_shapes: Default::default(),
        derived: Default::default(),
        branchpoint_images: Default::default(),
        skeleton_graphs: Default::default(),
        masks: Default::default(),
        rules,
        last_image_set,
    };
    if scaling
        .iter()
        .any(|(name, value)| !names.contains(name) || !value.is_finite() || *value <= 0.0)
    {
        return Err("image scaling must name a supplied image and be finite and positive".into());
    }
    for (name, plane) in objects {
        if state.raw_labels.contains_key(&name) {
            return Err(format!("duplicate objects name {name:?}"));
        }
        let labels = input_labels(&name, &plane)?;
        state.raw_labels.insert(name.clone(), labels);
        state.shapes.insert(name, plane.shape);
    }
    for (name, plane) in object_diagnostics {
        if state.object_diagnostics.contains_key(&name) {
            return Err(format!("duplicate object_diagnostics name {name:?}"));
        }
        let kept_shape = state
            .shapes
            .get(&name)
            .ok_or_else(|| format!("object_diagnostics for {name:?} requires matching objects"))?;
        if *kept_shape != plane.shape {
            return Err(format!(
                "object_diagnostics and objects for {name:?} must have the same shape"
            ));
        }
        let labels = input_labels(&name, &plane)?;
        state.object_diagnostics.insert(name, labels);
    }
    let mut masks_by_name = BTreeMap::new();
    for (name, plane) in masks {
        if masks_by_name.contains_key(&name) {
            return Err(format!("duplicate mask name {name:?}"));
        }
        if !matches!(plane.dtype, Dtype::Bool) {
            return Err(format!("input mask {name:?} must be a boolean plane"));
        }
        plane
            .validate()
            .map_err(|error| format!("input mask {name:?}: {error}"))?;
        let expected = state
            .images
            .iter()
            .find(|(key, _)| key == &name)
            .map(|(_, plane)| plane.shape.clone())
            .ok_or_else(|| format!("input mask {name:?}: no image with that name"))?;
        if expected != plane.shape {
            return Err(format!(
                "input mask {name:?}: {:?} does not match the image {:?}",
                plane.shape, expected
            ));
        }
        masks_by_name.insert(name, plane.values.iter().map(|&v| v != 0.0).collect());
    }
    state.masks = masks_by_name;
    let mut columns = ImageColumns::new();
    let skipped_before_analysis =
        run_preprocessing(plan, &mut state, &names, &scaling, &mut columns)?;
    let mut measurements = None;
    if !skipped_before_analysis {
        if let Some(error) = object_order_error {
            return Err(error.into());
        }
        check_object_dependencies(plan, &state)?;
        run_watershed(plan, &mut state)?;
        run_segmentation(plan, &mut state)?;
        measurements = measure::measure(plan, &mut state)?;
        watershed_measurements(plan, &state, &mut measurements)?;
        super::overlay::run(plan, &mut state)?;
    }
    if !columns.is_empty() {
        let table = measurements.get_or_insert_with(empty_table);
        table
            .features
            .entry("Image".into())
            .or_default()
            .extend(columns);
    }
    // FlagImage steps placed after the measurement modules read that table.
    let skipped = skipped_before_analysis || run_late_flags(plan, &state, &mut measurements)?;
    let watershed = steps(plan, "watershed_steps")
        .filter(|_| !skipped_before_analysis)
        .filter_map(|step| {
            let name = step["output_object"].as_str()?;
            state
                .raw_labels
                .remove(name)
                .map(|labels| (name.to_owned(), labels))
        })
        .collect();
    Ok(RunResult {
        skipped,
        watershed,
        primary: state.primary,
        secondary: state.secondary,
        tertiary: state.tertiary,
        object_shapes: state.shapes,
        skeleton_graphs: state.skeleton_graphs,
        derived_images: state
            .images
            .into_iter()
            .filter(|(name, _)| state.derived.contains(name))
            .chain(state.branchpoint_images)
            .collect(),
        measurements,
    })
}
