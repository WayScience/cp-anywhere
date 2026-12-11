//! Python-compatible classical candidates and their fixed object policies.

use std::collections::BTreeMap;

use num_bigint::BigInt;

use super::cppipe_seed::{seeded_settings, CppipeSeed, Setting, Settings};
use super::pretrained::{
    PretrainedName, STARDIST_DEFAULT_NMS_THRESH, STARDIST_DEFAULT_PROB_THRESH,
};
use super::{sample_parameters, CellCandidate, Choice, ParameterRange, ParameterValue};
use crate::segmentation::{build_config, ConfigParams, IdentifyPrimaryObjectsConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum PipelineName {
    Classical,
    ClassicalStaining,
    #[cfg_attr(feature = "pipeline", serde(rename = "stardist"))]
    StarDist,
    #[cfg_attr(feature = "pipeline", serde(rename = "instanseg"))]
    InstanSeg,
    #[cfg_attr(feature = "pipeline", serde(rename = "cellpose"))]
    Cellpose,
    #[cfg_attr(feature = "pipeline", serde(rename = "splinedist"))]
    SplineDist,
}

impl PipelineName {
    /// The pretrained nuclei model behind this pipeline, if any.
    pub fn pretrained(self) -> Option<PretrainedName> {
        match self {
            Self::Classical | Self::ClassicalStaining => None,
            Self::StarDist => Some(PretrainedName::StarDist),
            Self::InstanSeg => Some(PretrainedName::InstanSeg),
            Self::Cellpose => Some(PretrainedName::Cellpose),
            Self::SplineDist => Some(PretrainedName::SplineDist),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct ObjectPolicy {
    pub nuclei_exclude_border: bool,
    pub cells_discard_edge: bool,
    /// Multiples of the typical diameter. These do not change during tuning.
    pub nuclei_size_range_px: Option<(f64, f64)>,
}

pub type Parameters = BTreeMap<String, ParameterValue>;

fn text(value: &str) -> ParameterValue {
    ParameterValue::Categorical(Choice::Text(value.into()))
}

/// Defaults for any pipeline. Only the classical pipelines and StarDist have
/// tunable settings; the other models freeze every upstream value.
pub(super) fn defaults_for(name: PipelineName) -> Parameters {
    match name {
        PipelineName::Classical | PipelineName::ClassicalStaining => defaults(),
        PipelineName::StarDist => {
            use ParameterValue::Numeric as N;
            [
                ("prob_thresh", N(STARDIST_DEFAULT_PROB_THRESH)),
                ("nms_thresh", N(STARDIST_DEFAULT_NMS_THRESH)),
                ("cells_threshold_correction_factor", N(1.0)),
                ("cells_regularization_factor", N(0.05)),
                ("cells_distance_to_dilate", N(10.0)),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect()
        }
        _ => Parameters::new(),
    }
}

/// Defaults followed by the caller's settings, with names and types checked.
pub(super) fn normalize_parameters(
    name: PipelineName,
    overrides: &Parameters,
) -> Result<Parameters, String> {
    if !matches!(
        name,
        PipelineName::Classical | PipelineName::ClassicalStaining
    ) {
        let mut parameters = defaults_for(name);
        for (key, value) in overrides {
            match (parameters.get_mut(key), value) {
                (Some(slot), ParameterValue::Numeric(number)) if number.is_finite() => {
                    *slot = ParameterValue::Numeric(*number);
                }
                (None, _) => return Err(format!("unknown {name:?} parameter: {key}")),
                _ => return Err(format!("invalid value for {name:?} parameter: {key}")),
            }
        }
        return Ok(parameters);
    }
    merge_parameters(overrides)
}

pub(super) fn defaults() -> Parameters {
    use ParameterValue::Numeric as N;
    [
        ("nuclei_threshold", text("otsu")),
        ("nuclei_unclump_method", text("shape")),
        ("nuclei_watershed_method", text("shape")),
        ("cells_method", text("propagation")),
        (
            "cells_log_transform",
            ParameterValue::Categorical(Choice::Flag(true)),
        ),
        ("nuclei_threshold_correction_factor", N(1.0)),
        ("nuclei_threshold_range_min", N(0.0)),
        ("nuclei_min_diameter", N(10.0)),
        ("nuclei_diameter_scale", N(1.0)),
        ("cells_threshold_correction_factor", N(1.0)),
        ("cells_regularization_factor", N(0.05)),
        ("cells_distance_to_dilate", N(10.0)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect()
}

pub(super) const CELL_METHODS: [&str; 4] = [
    "propagation",
    "watershed_gradient",
    "watershed_image",
    "distance_n",
];

pub(super) fn search_space(name: PipelineName, sized: bool) -> BTreeMap<String, ParameterRange> {
    use ParameterRange::{Choices, Uniform};
    match name {
        PipelineName::StarDist => {
            return [
                ("prob_thresh", Uniform(0.3, 0.7)),
                ("nms_thresh", Uniform(0.1, 0.5)),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        }
        PipelineName::InstanSeg | PipelineName::Cellpose | PipelineName::SplineDist => {
            return BTreeMap::new();
        }
        PipelineName::Classical | PipelineName::ClassicalStaining => {}
    }
    let choices = |values: &[&str]| {
        Choices(
            values
                .iter()
                .map(|value| Choice::Text((*value).into()))
                .collect(),
        )
    };
    let mut space: BTreeMap<_, _> = [
        ("cells_method", choices(&CELL_METHODS)),
        (
            "cells_log_transform",
            Choices(vec![Choice::Flag(false), Choice::Flag(true)]),
        ),
        (
            "nuclei_threshold",
            choices(&["otsu", "robust_background", "li"]),
        ),
        ("nuclei_unclump_method", choices(&["shape", "intensity"])),
        ("nuclei_watershed_method", choices(&["shape", "intensity"])),
        ("nuclei_threshold_correction_factor", Uniform(0.7, 1.6)),
        ("cells_threshold_correction_factor", Uniform(0.7, 1.6)),
        ("cells_regularization_factor", Uniform(0.01, 0.2)),
        ("cells_distance_to_dilate", Uniform(5.0, 20.0)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect();
    if name == PipelineName::Classical {
        space.insert("nuclei_threshold_range_min".into(), Uniform(0.0, 0.05));
    }
    if sized {
        space.insert("nuclei_diameter_scale".into(), Uniform(0.7, 1.6));
    } else {
        space.insert("nuclei_min_diameter".into(), Uniform(4.0, 16.0));
    }
    space
}

pub(super) fn draw(
    space: &BTreeMap<String, ParameterRange>,
    seed: &BigInt,
    index: usize,
) -> Result<Parameters, String> {
    let offset = seed + index;
    sample_parameters(space, &offset.to_u32_digits().1)
}

pub(super) fn cell_method(method: &str) -> Parameters {
    BTreeMap::from([("cells_method".into(), text(method))])
}

pub(super) fn merge_parameters(overrides: &Parameters) -> Result<Parameters, String> {
    let mut parameters = defaults();
    for (key, value) in overrides {
        match (parameters.get_mut(key), value) {
            (Some(slot @ ParameterValue::Numeric(_)), ParameterValue::Numeric(number))
                if number.is_finite() =>
            {
                *slot = value.clone()
            }
            (
                Some(slot @ ParameterValue::Categorical(Choice::Text(_))),
                ParameterValue::Categorical(Choice::Text(_)),
            )
            | (
                Some(slot @ ParameterValue::Categorical(Choice::Flag(_))),
                ParameterValue::Categorical(Choice::Flag(_)),
            ) => *slot = value.clone(),
            (None, _) => return Err(format!("unknown classical parameter: {key}")),
            _ => return Err(format!("invalid value for classical parameter: {key}")),
        }
    }
    if number(&parameters, "nuclei_threshold_range_min") > 1.0 {
        return Err("nuclei_threshold_range_min cannot exceed 1.0".into());
    }
    for key in ["nuclei_diameter_scale", "nuclei_min_diameter"] {
        if number(&parameters, key) <= 0.0 {
            return Err(format!("{key} must be positive"));
        }
    }
    Ok(parameters)
}

fn number(parameters: &Parameters, key: &str) -> f64 {
    match &parameters[key] {
        ParameterValue::Numeric(value) => *value,
        _ => unreachable!("internal classical parameter type: {key}"),
    }
}

fn string(parameters: &Parameters, key: &str) -> String {
    match &parameters[key] {
        ParameterValue::Categorical(Choice::Text(value)) => value.clone(),
        _ => unreachable!("internal classical parameter type: {key}"),
    }
}

pub(super) fn primary_config(
    name: PipelineName,
    parameters: &Parameters,
    typical: Option<f64>,
    policy: ObjectPolicy,
) -> Result<IdentifyPrimaryObjectsConfig, String> {
    let diameter = typical.map(|typical| typical * number(parameters, "nuclei_diameter_scale"));
    let staining = name == PipelineName::ClassicalStaining;
    let mut params = ConfigParams {
        threshold_method: string(parameters, "nuclei_threshold"),
        log_transform: staining,
        threshold_smoothing_scale: if staining {
            0.1 * diameter.unwrap_or_else(|| number(parameters, "nuclei_min_diameter"))
        } else {
            0.0
        },
        threshold_correction_factor: number(parameters, "nuclei_threshold_correction_factor"),
        threshold_range: (number(parameters, "nuclei_threshold_range_min"), 1.0),
        exclude_border_objects: policy.nuclei_exclude_border,
        unclump_method: Some(string(parameters, "nuclei_unclump_method")),
        watershed_method: Some(string(parameters, "nuclei_watershed_method")),
        typical_diameter_px: diameter,
        min_diameter: if diameter.is_some() {
            0.0
        } else {
            number(parameters, "nuclei_min_diameter")
        },
        ..ConfigParams::default()
    };
    if let Some((low, high)) = policy.nuclei_size_range_px {
        let typical = typical.ok_or("nuclei_size_range_px requires a typical nucleus diameter")?;
        let tuned = diameter.ok_or("nuclei_size_range_px requires a typical nucleus diameter")?;
        let declump_diameter = 0.7 * tuned;
        params.min_diameter = low * typical;
        params.max_diameter = high * typical;
        params.exclude_size = true;
        params.smoothing_filter_size = Some(2.35 * declump_diameter / 3.5);
        params.maxima_suppression_size = Some(declump_diameter / 1.5);
    }
    build_config(&params)
}

/// Pretrained pipelines grow cells with plain propagation: no log transform,
/// no hole filling, and the object policy does not apply (as in Python).
pub(super) fn pretrained_cells_config(parameters: &Parameters) -> CellCandidate {
    let value = |key: &str, default: f64| match parameters.get(key) {
        Some(ParameterValue::Numeric(value)) => *value,
        _ => default,
    };
    CellCandidate {
        method: "propagation".into(),
        regularization_factor: value("cells_regularization_factor", 0.05),
        distance_to_dilate: value("cells_distance_to_dilate", 10.0),
        fill_holes: false,
        discard_edge: false,
        threshold: ConfigParams {
            threshold_range: (f64::NEG_INFINITY, f64::INFINITY),
            threshold_correction_factor: value("cells_threshold_correction_factor", 1.0),
            ..ConfigParams::default()
        },
    }
}

pub(super) fn cell_candidate(
    name: PipelineName,
    parameters: &Parameters,
    policy: ObjectPolicy,
) -> CellCandidate {
    if name.pretrained().is_some() {
        pretrained_cells_config(parameters)
    } else {
        cells_config(parameters, policy)
    }
}

pub(super) fn cells_config(parameters: &Parameters, policy: ObjectPolicy) -> CellCandidate {
    CellCandidate {
        method: string(parameters, "cells_method"),
        regularization_factor: number(parameters, "cells_regularization_factor"),
        distance_to_dilate: number(parameters, "cells_distance_to_dilate"),
        fill_holes: false,
        discard_edge: policy.cells_discard_edge,
        threshold: ConfigParams {
            threshold_range: (f64::NEG_INFINITY, f64::INFINITY),
            threshold_correction_factor: number(parameters, "cells_threshold_correction_factor"),
            log_transform: parameters["cells_log_transform"]
                == ParameterValue::Categorical(Choice::Flag(true)),
            ..ConfigParams::default()
        },
    }
}

// --- Pipelines seeded from a CellProfiler `.cppipe` ----------------------

fn setting_number(setting: &Setting, key: &str) -> Result<f64, String> {
    match setting {
        Setting::Int(value) => Ok(*value as f64),
        Setting::Float(value) => Ok(*value),
        other => Err(format!("{key} must be a number, got {other:?}")),
    }
}

fn setting_text(setting: &Setting, key: &str) -> Result<String, String> {
    match setting {
        Setting::Text(value) => Ok(value.clone()),
        other => Err(format!("{key} must be text, got {other:?}")),
    }
}

fn setting_flag(setting: &Setting, key: &str) -> Result<bool, String> {
    match setting {
        Setting::Bool(value) => Ok(*value),
        other => Err(format!("{key} must be true or false, got {other:?}")),
    }
}

fn optional_number(setting: &Setting, key: &str) -> Result<Option<f64>, String> {
    match setting {
        Setting::None => Ok(None),
        other => setting_number(other, key).map(Some),
    }
}

/// Fill the threshold settings both Identify modules share. Returns false for
/// keys that belong to a module's own settings.
fn threshold_setting(
    params: &mut ConfigParams,
    key: &str,
    value: &Setting,
) -> Result<bool, String> {
    match key {
        "threshold" => match value {
            Setting::Text(method) => params.threshold_method = method.clone(),
            other => {
                params.threshold_method = "manual".into();
                params.threshold_value = Some(setting_number(other, key)?);
            }
        },
        "threshold_correction_factor" => {
            params.threshold_correction_factor = setting_number(value, key)?
        }
        "threshold_smoothing_scale" => {
            params.threshold_smoothing_scale = setting_number(value, key)?
        }
        "threshold_range" => match value {
            Setting::Tuple(range) if range.len() == 2 => {
                params.threshold_range = (
                    setting_number(&range[0], key)?,
                    setting_number(&range[1], key)?,
                );
            }
            other => {
                return Err(format!(
                    "{key} must be a (minimum, maximum) pair, got {other:?}"
                ))
            }
        },
        "log_transform" => params.log_transform = setting_flag(value, key)?,
        "assign_middle_to_foreground" => {
            params.assign_middle_to_foreground = Some(setting_flag(value, key)?);
        }
        "adaptive_window_size" => {
            params.adaptive_window_size = setting_number(value, key)? as usize
        }
        "robust_background_lower_outlier_fraction" => {
            params.robust_background_lower_outlier_fraction = setting_number(value, key)?;
        }
        "robust_background_upper_outlier_fraction" => {
            params.robust_background_upper_outlier_fraction = setting_number(value, key)?;
        }
        "robust_background_number_of_deviations" => {
            params.robust_background_number_of_deviations = setting_number(value, key)?;
        }
        "robust_background_averaging_method" => {
            params.robust_background_averaging_method = Some(setting_text(value, key)?);
        }
        "robust_background_variance_method" => {
            params.robust_background_variance_method = Some(setting_text(value, key)?);
        }
        "threshold_scope" => params.threshold_scope = Some(setting_text(value, key)?),
        _ => return Ok(false),
    }
    Ok(true)
}

/// Nuclei settings for a seeded pipeline, exactly as Python passes them to
/// `identify_primary_objects`.
pub(super) fn seeded_primary_config(
    settings: &Settings,
) -> Result<IdentifyPrimaryObjectsConfig, String> {
    let mut params = ConfigParams::default();
    for (key, value) in settings {
        if threshold_setting(&mut params, key, value)? {
            continue;
        }
        match key.as_str() {
            "min_diameter" => params.min_diameter = setting_number(value, key)?,
            "max_diameter" => params.max_diameter = setting_number(value, key)?,
            "exclude_size" => params.exclude_size = setting_flag(value, key)?,
            "exclude_border_objects" => params.exclude_border_objects = setting_flag(value, key)?,
            "unclump_method" => params.unclump_method = Some(setting_text(value, key)?),
            "watershed_method" => params.watershed_method = Some(setting_text(value, key)?),
            "fill_holes" => params.fill_holes = Some(setting_text(value, key)?),
            "low_resolution_maxima" => params.low_resolution_maxima = setting_flag(value, key)?,
            "smoothing_filter_size" => params.smoothing_filter_size = optional_number(value, key)?,
            "maxima_suppression_size" => {
                params.maxima_suppression_size = optional_number(value, key)?;
            }
            "maximum_object_count" => {
                params.maximum_object_count = optional_number(value, key)?.map(|n| n as u32);
            }
            other => return Err(format!("unsupported seeded nuclei setting: {other}")),
        }
    }
    build_config(&params)
}

/// Cell settings for a seeded pipeline, as Python passes them to
/// `identify_secondary_objects`.
pub(super) fn seeded_cells_candidate(settings: &Settings) -> Result<CellCandidate, String> {
    let mut candidate = CellCandidate {
        fill_holes: false,
        ..CellCandidate::default()
    };
    candidate.threshold.threshold_range = (f64::NEG_INFINITY, f64::INFINITY);
    for (key, value) in settings {
        if threshold_setting(&mut candidate.threshold, key, value)? {
            continue;
        }
        match key.as_str() {
            "method" => candidate.method = setting_text(value, key)?,
            "fill_holes" => candidate.fill_holes = setting_flag(value, key)?,
            "discard_edge" => candidate.discard_edge = setting_flag(value, key)?,
            "regularization_factor" => {
                candidate.regularization_factor = setting_number(value, key)?
            }
            "distance_to_dilate" => candidate.distance_to_dilate = setting_number(value, key)?,
            other => return Err(format!("unsupported seeded cell setting: {other}")),
        }
    }
    Ok(candidate)
}

/// Python's `_search_space` for a seeded pipeline: only settings the saved
/// pipeline can use stay searchable.
pub(super) fn seeded_space(
    mut space: BTreeMap<String, ParameterRange>,
    seed: &CppipeSeed,
) -> BTreeMap<String, ParameterRange> {
    space.remove("nuclei_min_diameter");
    if matches!(seed.primary.get("threshold_scope"), Some(Setting::Text(scope)) if scope == "adaptive")
    {
        space.remove("nuclei_threshold");
    }
    if !seed.secondary.contains_key("threshold") {
        for key in [
            "cells_method",
            "cells_log_transform",
            "cells_threshold_correction_factor",
            "cells_regularization_factor",
        ] {
            space.remove(key);
        }
    }
    if let Some(Setting::Tuple(range)) = seed.primary.get("threshold_range") {
        if let Some(high) = range
            .get(1)
            .and_then(|high| setting_number(high, "threshold_range").ok())
        {
            space.insert(
                "nuclei_threshold_range_min".into(),
                ParameterRange::Uniform(0.0, high.min(0.05)),
            );
        }
    }
    space
}

/// The pipelines a seed can run. Overrides stay as given: a seeded pipeline
/// has no default parameter set of its own.
pub(super) fn seeded_nuclei(
    seed: &CppipeSeed,
    parameters: &Parameters,
) -> Result<IdentifyPrimaryObjectsConfig, String> {
    seeded_primary_config(&seeded_settings(seed, parameters)?.0)
}

pub(super) fn seeded_cells(
    seed: &CppipeSeed,
    parameters: &Parameters,
) -> Result<CellCandidate, String> {
    seeded_cells_candidate(&seeded_settings(seed, parameters)?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cell_log_transform_is_on_by_default_and_can_be_turned_off() {
        for name in [PipelineName::Classical, PipelineName::ClassicalStaining] {
            let flag = |parameters: &Parameters| {
                matches!(
                    parameters.get("cells_log_transform"),
                    Some(ParameterValue::Categorical(Choice::Flag(true)))
                )
            };
            assert!(flag(&defaults_for(name)));
            assert!(flag(
                &normalize_parameters(name, &Parameters::new()).unwrap()
            ));
            let off = BTreeMap::from([(
                "cells_log_transform".to_owned(),
                ParameterValue::Categorical(Choice::Flag(false)),
            )]);
            assert!(!flag(&normalize_parameters(name, &off).unwrap()));
        }
    }
}
