//! Reapply a selected classical configuration without a new search.

use std::collections::{BTreeMap, BTreeSet};

use super::classical::{
    cell_candidate, normalize_parameters, primary_config, seeded_cells, seeded_nuclei,
};
use super::cppipe_seed::{self, CppipeSeed};
use super::pretrained::PretrainedModels;
use super::search::{
    field_cells_config, run_cells, run_nuclei, run_pretrained, validate_field_inputs,
};
use super::{Field, ObjectPolicy, Outcome, Parameters, PipelineName, PixelSizes};
use crate::segmentation::tertiary::identify_tertiary_objects;

/// A portable configuration produced by `auto_classical`.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct ClassicalConfiguration {
    pub pipeline_name: PipelineName,
    pub parameters: Parameters,
    pub object_policy: ObjectPolicy,
    pub typical_diameter_um: Option<f64>,
    pub pooled_diameter_px: Option<f64>,
    pub pixel_size_um: BTreeMap<String, f64>,
    /// Text of the seed `.cppipe`. Its Identify settings stay fixed and the
    /// saved parameters replace only the settings the search changed.
    #[cfg_attr(
        feature = "pipeline",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub cppipe: Option<String>,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct ApplyClassicalRequest {
    pub fields: Vec<Field>,
    pub configuration: ClassicalConfiguration,
    /// Pixel size for new fields, or an override for fields used for tuning.
    pub pixel_size_um: Option<PixelSizes>,
}

pub(super) fn apply(
    field: &Field,
    name: PipelineName,
    parameters: &Parameters,
    policy: ObjectPolicy,
    typical: Option<f64>,
    models: &PretrainedModels<'_>,
    seed: Option<&CppipeSeed>,
) -> Result<Outcome, String> {
    let pretrained = name.pretrained().is_some();
    let nuclei = if pretrained {
        run_pretrained(field, name, models, parameters, None)?
    } else if let Some(seed) = seed {
        run_nuclei(field, &seeded_nuclei(seed, parameters)?)?
    } else {
        run_nuclei(field, &primary_config(name, parameters, typical, policy)?)?
    };
    let candidate = match seed {
        Some(seed) => seeded_cells(seed, parameters)?,
        None => cell_candidate(name, parameters, policy),
    };
    let config = field_cells_config(field, &candidate)?;
    let (cells, cell_threshold) = run_cells(field, &nuclei, &config)?;
    let shrink = seed.is_some_and(|seed| seed.shrink_primary);
    let cytoplasm =
        identify_tertiary_objects(&nuclei.labels, &cells, field.cols, field.rows, shrink)?;
    Ok(Outcome::new(
        field,
        nuclei.labels,
        cells,
        cytoplasm,
        (!pretrained).then_some(nuclei.threshold),
        cell_threshold,
        (!pretrained).then_some(nuclei.pre_declump_foreground_fraction),
    ))
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn diameter(
    saved: &ClassicalConfiguration,
    pixel_sizes: &Option<PixelSizes>,
    id: &str,
) -> Result<Option<f64>, String> {
    let diameter = if let Some(um) = saved.typical_diameter_um {
        let pixel = match pixel_sizes {
            Some(PixelSizes::Uniform(pixel)) => Some(*pixel),
            Some(PixelSizes::ByField(pixels)) => pixels.get(id).copied(),
            None => None,
        }
        .or_else(|| saved.pixel_size_um.get(id).copied());
        let pixel = pixel
            .filter(|&value| positive(value))
            .ok_or_else(|| format!("pass a finite positive pixel_size_um for field {id:?}"))?;
        Some(um / pixel)
    } else {
        saved.pooled_diameter_px
    };
    if diameter.is_some_and(|value| !positive(value)) {
        return Err("diameter must be finite and positive".into());
    }
    Ok(diameter)
}

/// Apply a saved configuration to other fields, without tuning or gating.
pub fn apply_classical(
    request: &ApplyClassicalRequest,
) -> Result<BTreeMap<String, Outcome>, String> {
    apply_with_models(request, &PretrainedModels::new())
}

/// Apply a saved configuration. Pretrained pipelines need `models`.
pub fn apply_with_models(
    request: &ApplyClassicalRequest,
    models: &PretrainedModels<'_>,
) -> Result<BTreeMap<String, Outcome>, String> {
    apply_fields(
        &request.fields,
        &request.configuration,
        &request.pixel_size_um,
        models,
    )
}

pub(super) fn apply_fields(
    fields: &[Field],
    configuration: &ClassicalConfiguration,
    pixel_sizes: &Option<PixelSizes>,
    models: &PretrainedModels<'_>,
) -> Result<BTreeMap<String, Outcome>, String> {
    let policy = configuration.object_policy;
    if policy
        .nuclei_size_range_px
        .is_some_and(|(low, high)| !positive(low) || !positive(high) || low > high)
    {
        return Err("nuclei_size_range_px must contain positive, ordered diameter scales".into());
    }
    if configuration.typical_diameter_um.is_some() && configuration.pooled_diameter_px.is_some() {
        return Err("configuration must use either physical or pixel diameter, not both".into());
    }
    let seed = configuration
        .cppipe
        .as_deref()
        .map(cppipe_seed::load)
        .transpose()?;
    if seed.as_ref().is_some_and(|seed| {
        policy.nuclei_size_range_px.is_some()
            || policy.nuclei_exclude_border != seed.policy().nuclei_exclude_border
            || policy.cells_discard_edge != seed.policy().cells_discard_edge
    }) {
        return Err("the saved policy must match the seed .cppipe".into());
    }
    let parameters = if seed.is_some() {
        configuration.parameters.clone()
    } else {
        normalize_parameters(configuration.pipeline_name, &configuration.parameters)?
    };
    let mut ids = BTreeSet::new();
    fields
        .iter()
        .map(|field| {
            if field.id.is_empty() || !ids.insert(&field.id) {
                return Err(format!("empty or duplicate field ID: {:?}", field.id));
            }
            validate_field_inputs(&[field])?;
            if field.typical_diameter_px.is_some() {
                return Err(
                    "apply_classical uses the diameter from the saved configuration".into(),
                );
            }
            let outcome = apply(
                field,
                configuration.pipeline_name,
                &parameters,
                policy,
                diameter(configuration, pixel_sizes, &field.id)?,
                models,
                seed.as_ref(),
            )?;
            Ok((field.id.clone(), outcome))
        })
        .collect()
}

#[cfg(feature = "pipeline")]
pub fn apply_classical_json(request: &str) -> Result<String, String> {
    apply_json_with_models(request, &PretrainedModels::new())
}

#[cfg(feature = "pipeline")]
pub fn apply_json_with_models(
    request: &str,
    models: &PretrainedModels<'_>,
) -> Result<String, String> {
    let request = serde_json::from_str(request).map_err(|err| err.to_string())?;
    serde_json::to_string(&apply_with_models(&request, models)?).map_err(|err| err.to_string())
}

/// Write the selected settings into a copy of the seed `.cppipe`. Only seeded
/// runs can do this, as in Python's `write_cppipe`.
#[cfg(feature = "pipeline")]
pub fn export_cppipe_json(configuration_json: &str) -> Result<String, String> {
    let configuration: ClassicalConfiguration = serde_json::from_str(configuration_json)
        .map_err(|error| format!("invalid configuration: {error}"))?;
    let text = configuration
        .cppipe
        .as_deref()
        .ok_or("write_cppipe requires a selected result from seed_cppipe")?;
    let seed = cppipe_seed::load(text)?;
    cppipe_seed::write(&seed, &configuration.parameters, seed.policy())
}
