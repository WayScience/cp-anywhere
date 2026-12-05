//! Compare a selected classical configuration with fixed policy changes.
//!
//! This is the shared form of Python's `AutoSegmentResult.capability_ladder`.
//! It reruns the saved settings without refitting, one cumulative change at a
//! time, and scores each stage against reference labels.

use std::collections::BTreeMap;

use super::classical::PipelineName;
use super::pretrained::PretrainedModels;
use super::replay::{apply_fields, ClassicalConfiguration};
use super::search::{as_u64, validate_field_inputs};
use super::{Field, ObjectPolicy, Parameters, PixelSizes, ReferenceScores};
use crate::metrics::{foreground_dice, instance_f1};

/// Settings a threshold stage may change.
const THRESHOLD_KEYS: [&str; 5] = [
    "nuclei_threshold",
    "nuclei_threshold_correction_factor",
    "nuclei_threshold_range_min",
    "cells_log_transform",
    "cells_threshold_correction_factor",
];

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct CapabilityLadderRequest {
    /// Fields with reference labels, none left out.
    pub fields: Vec<Field>,
    pub configuration: ClassicalConfiguration,
    /// Multiples of the typical diameter, as in `ObjectPolicy`.
    pub nuclei_size_range_px: (f64, f64),
    pub threshold_overrides: Parameters,
    #[cfg_attr(feature = "pipeline", serde(default = "yes"))]
    pub nuclei_exclude_border: bool,
    #[cfg_attr(feature = "pipeline", serde(default = "yes"))]
    pub cells_discard_edge: bool,
    pub pixel_size_um: Option<PixelSizes>,
}

#[cfg(feature = "pipeline")]
const fn yes() -> bool {
    true
}

fn score(
    fields: &[Field],
    configuration: &ClassicalConfiguration,
    pixel_sizes: &Option<PixelSizes>,
    models: &PretrainedModels<'_>,
) -> Result<ReferenceScores, String> {
    let outcomes = apply_fields(fields, configuration, pixel_sizes, models)?;
    let (mut nuclei, mut cells) = (0.0, 0.0);
    for field in fields {
        let outcome = &outcomes[&field.id];
        let reference = field.reference.as_ref().ok_or("reference labels missing")?;
        nuclei += instance_f1(&as_u64(&outcome.nuclei), &reference.nuclei, 0.5);
        cells += foreground_dice(&as_u64(&outcome.cells), &reference.cells);
    }
    let count = fields.len() as f64;
    Ok(ReferenceScores {
        nuclei_f1: nuclei / count,
        cells_dice: cells / count,
    })
}

/// Score the saved selection, then add border handling, a size filter, and
/// threshold changes in turn. Stages are `autoseg`, `border`, `size` and
/// `threshold`.
pub fn capability_ladder(
    request: &CapabilityLadderRequest,
    models: &PretrainedModels<'_>,
) -> Result<BTreeMap<&'static str, ReferenceScores>, String> {
    let saved = &request.configuration;
    if !matches!(
        saved.pipeline_name,
        PipelineName::Classical | PipelineName::ClassicalStaining
    ) || saved.cppipe.is_some()
    {
        return Err("capability_ladder needs an unseeded classical selection".into());
    }
    if request.fields.is_empty() {
        return Err("capability_ladder needs images and selected settings".into());
    }
    validate_field_inputs(&request.fields.iter().collect::<Vec<_>>())?;
    if request.fields.iter().any(|field| field.reference.is_none()) {
        return Err("every field needs reference labels".into());
    }
    if request
        .threshold_overrides
        .keys()
        .any(|key| !THRESHOLD_KEYS.contains(&key.as_str()))
    {
        return Err("threshold_overrides must contain only threshold settings".into());
    }
    let border = ObjectPolicy {
        nuclei_exclude_border: request.nuclei_exclude_border,
        cells_discard_edge: request.cells_discard_edge,
        ..saved.object_policy
    };
    let size = ObjectPolicy {
        nuclei_size_range_px: Some(request.nuclei_size_range_px),
        ..border
    };
    let with_policy = |policy: ObjectPolicy| ClassicalConfiguration {
        object_policy: policy,
        ..saved.clone()
    };
    let mut threshold = with_policy(size);
    for (key, value) in &request.threshold_overrides {
        threshold.parameters.insert(key.clone(), value.clone());
    }
    let stages: [(&'static str, ClassicalConfiguration); 4] = [
        ("autoseg", saved.clone()),
        ("border", with_policy(border)),
        ("size", with_policy(size)),
        ("threshold", threshold),
    ];
    stages
        .into_iter()
        .map(|(name, configuration)| {
            Ok((
                name,
                score(
                    &request.fields,
                    &configuration,
                    &request.pixel_size_um,
                    models,
                )?,
            ))
        })
        .collect()
}

#[cfg(feature = "pipeline")]
pub fn capability_ladder_json(request: &str) -> Result<String, String> {
    let request: CapabilityLadderRequest =
        serde_json::from_str(request).map_err(|error| error.to_string())?;
    let scores = capability_ladder(&request, &PretrainedModels::new())?;
    serde_json::to_string(&scores).map_err(|error| error.to_string())
}
