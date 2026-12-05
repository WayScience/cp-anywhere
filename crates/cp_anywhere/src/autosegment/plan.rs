//! Channel roles, target compartments, and a recorded plan over AutoSegment.
//!
//! This is the shared form of Python's `cp_anywhere.segmentation_plan.auto_segment`.
//! It maps declared channel roles onto the nuclei and cells slots, runs the
//! shared automatic workflow, applies the selection to every supplied field,
//! and records the plan, relationships, measurements, and warnings. The caller
//! supplies the package version and the record time, because a browser build
//! has neither.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::pretrained::PretrainedModels;
use super::quality::{name_repr, QualityStatus};
use super::replay::apply_fields;
use super::workflow::ChannelNames;
use super::{
    auto_with_models, AutoClassicalRequest, AutoSeed, ExtraChannel, Field, Outcome, PipelineName,
    PixelEncoding, PixelSizes, Reference, SearchQuality,
};

/// Marks errors Python raises as `NotImplementedError`.
pub const NOT_IMPLEMENTED: &str = "NotImplementedError: ";

const PLAN_VERSION: u32 = 1;
const ROLES: [&str; 6] = [
    "nuclear",
    "membrane",
    "cytoplasmic",
    "organelle",
    "tissue_stain",
    "unknown",
];
const CELL_ROLES: [&str; 3] = ["membrane", "cytoplasmic", "organelle"];
const TARGETS: [&str; 3] = ["nuclei", "cells", "cytoplasm"];
const MODALITIES: [&str; 1] = ["fluorescence"];
const SUPPORTED_PIPELINES: [&str; 6] = [
    "classical",
    "classical_staining",
    "stardist",
    "instanseg",
    "cellpose",
    "splinedist",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    pub images: Vec<PlanImage>,
    pub channels: Vec<Map<String, Value>>,
    #[serde(default = "default_targets")]
    pub targets: Vec<String>,
    #[serde(default = "default_modality")]
    pub modality: String,
    #[serde(default = "default_strategy")]
    pub strategy: Value,
    pub constraints: Option<Map<String, Value>>,
    pub quality: SearchQuality,
    pub pixel_size_um: Option<PixelSizes>,
    pub typical_diameter_um: Option<f64>,
    #[serde(default)]
    pub nuclei_exclude_border: bool,
    #[serde(default)]
    pub cells_discard_edge: bool,
    pub nuclei_size_range_px: Option<(f64, f64)>,
    pub seed: Option<AutoSeed>,
    pub trials: Option<usize>,
    /// `cp_anywhere.__version__`, or `"unknown"`.
    pub cp_anywhere_version: String,
    /// UTC time as `YYYY-MM-DDTHH:MM:SSZ`.
    pub recorded: String,
}

/// One image: every channel it has, in order, plus optional reference labels.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanImage {
    pub id: String,
    pub rows: usize,
    pub cols: usize,
    pub channels: Vec<PlanChannel>,
    pub reference: Option<Reference>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanChannel {
    pub name: String,
    pub pixels: Vec<f64>,
    #[serde(default)]
    pub encoding: PixelEncoding,
}

fn default_targets() -> Vec<String> {
    TARGETS.iter().map(ToString::to_string).collect()
}

fn default_modality() -> String {
    "fluorescence".into()
}

fn default_strategy() -> Value {
    json!("auto")
}

fn not_implemented(message: String) -> String {
    format!("{NOT_IMPLEMENTED}{message}")
}

fn repr_list(items: &[&str]) -> String {
    let body: Vec<String> = items.iter().map(|item| name_repr(item)).collect();
    format!("[{}]", body.join(", "))
}

fn repr_tuple(items: &[&str]) -> String {
    let body: Vec<String> = items.iter().map(|item| name_repr(item)).collect();
    if body.len() == 1 {
        format!("({},)", body[0])
    } else {
        format!("({})", body.join(", "))
    }
}

fn repr_value(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => name_repr(text),
        Value::Array(items) => {
            let body: Vec<String> = items.iter().map(repr_value).collect();
            format!("[{}]", body.join(", "))
        }
        Value::Object(map) => {
            let body: Vec<String> = map
                .iter()
                .map(|(key, item)| format!("{}: {}", name_repr(key), repr_value(item)))
                .collect();
            format!("{{{}}}", body.join(", "))
        }
    }
}

/// Python truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn text(spec: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match spec.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(other) => Err(format!(
            "channel '{key}' must be text (got {})",
            repr_value(other)
        )),
    }
}

fn roles_for(targets: &[String]) -> Vec<(String, Vec<&'static str>)> {
    let mut wanted: Vec<(String, Vec<&'static str>)> = Vec::new();
    for target in targets {
        let roles: Vec<&'static str> = if target == "nuclei" {
            vec!["nuclear"]
        } else {
            CELL_ROLES.to_vec()
        };
        if !wanted.iter().any(|(_, seen)| *seen == roles) {
            wanted.push((target.clone(), roles));
        }
    }
    wanted
}

/// The image each requested target reads, nuclei first.
fn map_channels(
    channels: &[Map<String, Value>],
    targets: &[String],
) -> Result<Vec<(String, String)>, String> {
    let mut declared = Vec::new();
    for spec in channels {
        let role = text(spec, "role")?.unwrap_or_else(|| "unknown".into());
        if !ROLES.contains(&role.as_str()) {
            return Err(format!(
                "unknown channel role {}; expected one of {}",
                name_repr(&role),
                repr_tuple(&ROLES)
            ));
        }
        let image = match text(spec, "image")? {
            Some(image) => Some(image),
            None => text(spec, "marker")?,
        };
        let Some(image) = image else {
            return Err(format!(
                "each channel needs an 'image' key naming the key in every image's channel \
                 mapping (got {})",
                repr_value(&Value::Object(spec.clone()))
            ));
        };
        declared.push((role, image));
    }
    let mut wanted = roles_for(targets);
    wanted.sort_by_key(|(name, _)| usize::from(name != "nuclei"));
    let mut names: Vec<(String, String)> = Vec::new();
    for (target, roles) in wanted {
        let found = roles.iter().find_map(|role| {
            declared.iter().find_map(|(declared_role, image)| {
                (declared_role == role && !names.iter().any(|(_, used)| used == image))
                    .then(|| image.clone())
            })
        });
        let Some(image) = found else {
            return Err(format!(
                "the {} target needs a {} channel role; declare one with {{'image': ..., \
                 'role': ...}}",
                name_repr(&target),
                roles.join(" or ")
            ));
        };
        names.push((target, image));
    }
    Ok(names)
}

fn pipelines_for(
    strategy: &Value,
    constraints: &Option<Map<String, Value>>,
) -> Result<(Option<Vec<PipelineName>>, Value), String> {
    let mut pipelines = None;
    if let Some(constraints) = constraints {
        let unknown: Vec<&str> = constraints
            .keys()
            .map(String::as_str)
            .filter(|key| *key != "prefer_classical")
            .collect();
        if !unknown.is_empty() {
            return Err(format!("unknown constraint(s) {}", repr_list(&unknown)));
        }
        if constraints.get("prefer_classical").is_some_and(truthy) {
            pipelines = Some(vec![
                PipelineName::Classical,
                PipelineName::ClassicalStaining,
            ]);
        }
    }
    match strategy {
        Value::String(name) if name == "auto" => Ok((pipelines, json!("auto"))),
        Value::Object(map) if map.keys().all(|key| key == "pipeline") => {
            let Some(name) = map.get("pipeline") else {
                return Err("strategy needs a 'pipeline' name".into());
            };
            let name = match name {
                Value::String(name) => name.clone(),
                other => repr_value(other),
            };
            let parsed: PipelineName = serde_json::from_value(json!(name)).map_err(|_| {
                not_implemented(format!(
                    "pipeline(s) {} are not implemented in this release. Only {} are available.",
                    repr_list(&[name.as_str()]),
                    repr_tuple(&SUPPORTED_PIPELINES)
                ))
            })?;
            Ok((Some(vec![parsed]), strategy.clone()))
        }
        _ => Err(not_implemented(
            "strategy must be 'auto' or {'pipeline': name}; an explicitly parameterized plan \
             is the planning proposal's phase 1-2 work."
                .into(),
        )),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

fn measurements(labels: &[u32]) -> Value {
    let areas: Vec<f64> = super::label_areas(labels)
        .into_values()
        .map(|area| area as f64)
        .collect();
    let count = areas.len();
    let (area, diameter) = if count == 0 {
        (0.0, 0.0)
    } else {
        let area = median(areas);
        (area, 2.0 * (area / std::f64::consts::PI).sqrt())
    };
    json!({"object_count": count, "median_area_px": area, "median_diameter_px": diameter})
}

/// Each nucleus with the cell it overlaps most. The lowest cell ID wins ties.
fn relationships(nuclei: &[u32], cells: &[u32]) -> Vec<(u32, u32)> {
    let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for (&nucleus, &cell) in nuclei.iter().zip(cells) {
        if nucleus > 0 && cell > 0 {
            *counts.entry((nucleus, cell)).or_default() += 1;
        }
    }
    let mut best: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    for ((nucleus, cell), count) in counts {
        match best.get(&nucleus) {
            Some((_, seen)) if count <= *seen => {}
            _ => {
                best.insert(nucleus, (cell, count));
            }
        }
    }
    best.into_iter()
        .map(|(nucleus, (cell, _))| (nucleus, cell))
        .collect()
}

fn labels<'a>(outcome: &'a Outcome, target: &str) -> &'a [u32] {
    match target {
        "nuclei" => &outcome.nuclei,
        "cells" => &outcome.cells,
        _ => &outcome.cytoplasm,
    }
}

/// Run the plan. The result is the plan document plus `objects` (per image,
/// per target label planes).
pub fn plan(request: PlanRequest, models: &PretrainedModels<'_>) -> Result<Value, String> {
    let unsupported: Vec<&str> = request
        .targets
        .iter()
        .map(String::as_str)
        .filter(|target| !TARGETS.contains(target))
        .collect();
    if !unsupported.is_empty() {
        return Err(not_implemented(format!(
            "target(s) {} are not implemented in this release; only {} are. Puncta and \
             tissue-region strategies are the planning proposal's phase 2-3 work.",
            repr_list(&unsupported),
            repr_tuple(&TARGETS)
        )));
    }
    if !MODALITIES.contains(&request.modality.as_str()) {
        return Err(not_implemented(format!(
            "modality={} is not implemented in this release; only {} are. Brightfield/H&E \
             color deconvolution is the planning proposal's tissue phase.",
            name_repr(&request.modality),
            repr_tuple(&MODALITIES)
        )));
    }
    let mapped = map_channels(&request.channels, &request.targets)?;
    for (target, image) in &mapped {
        for planned in &request.images {
            if !planned
                .channels
                .iter()
                .any(|channel| &channel.name == image)
            {
                return Err(format!(
                    "image {} has no channel {} for the {target} target",
                    name_repr(&planned.id),
                    name_repr(image)
                ));
            }
        }
    }
    let (pipelines, strategy) = pipelines_for(&request.strategy, &request.constraints)?;
    let slot = |role: &str| {
        mapped
            .iter()
            .find(|(target, _)| target == role)
            .map(|(_, image)| image.clone())
            .ok_or_else(|| format!("channels must map {} to a channel name", name_repr(role)))
    };
    let (nuclei_name, cells_name) = (slot("nuclei")?, slot("cells")?);

    let mut fields = Vec::new();
    for planned in &request.images {
        let mut field = Field {
            id: planned.id.clone(),
            rows: planned.rows,
            cols: planned.cols,
            reference: planned.reference.as_ref().map(|reference| Reference {
                nuclei: reference.nuclei.clone(),
                cells: reference.cells.clone(),
            }),
            channel_order: planned
                .channels
                .iter()
                .map(|channel| channel.name.clone())
                .collect(),
            ..Field::default()
        };
        for channel in &planned.channels {
            if channel.name == nuclei_name {
                field.nuclei.clone_from(&channel.pixels);
                field.nuclei_encoding = channel.encoding;
            } else if channel.name == cells_name {
                field.cells.clone_from(&channel.pixels);
                field.cells_encoding = channel.encoding;
            } else {
                field.extra_channels.push(ExtraChannel {
                    name: channel.name.clone(),
                    rows: planned.rows,
                    cols: planned.cols,
                    pixels: channel.pixels.clone(),
                    encoding: channel.encoding,
                });
            }
        }
        fields.push(field);
    }
    let channel_roles: BTreeMap<String, Option<String>> = request
        .channels
        .iter()
        .map(|spec| {
            let role = text(spec, "role")?.unwrap_or_else(|| "unknown".into());
            let image = text(spec, "image")?.filter(|image| !image.is_empty());
            let image = match image {
                Some(image) => Some(image),
                None => text(spec, "marker")?,
            };
            Ok((role, image))
        })
        .collect::<Result<_, String>>()?;
    let order: Vec<String> = request
        .images
        .iter()
        .map(|image| image.id.clone())
        .collect();
    let PlanRequest {
        quality,
        pixel_size_um,
        typical_diameter_um,
        nuclei_exclude_border,
        cells_discard_edge,
        nuclei_size_range_px,
        seed,
        trials,
        targets,
        modality,
        constraints,
        cp_anywhere_version,
        recorded,
        ..
    } = request;
    let mut auto = AutoClassicalRequest::new(fields, quality);
    if let Some(pipelines) = pipelines {
        auto.pipelines = pipelines;
    }
    if let Some(seed) = seed {
        auto.seed = seed;
    }
    if let Some(trials) = trials {
        auto.trials = trials;
    }
    auto.pixel_size_um = pixel_size_um;
    auto.typical_diameter_um = typical_diameter_um;
    auto.nuclei_exclude_border = nuclei_exclude_border;
    auto.cells_discard_edge = cells_discard_edge;
    auto.nuclei_size_range_px = nuclei_size_range_px;
    auto.channels = Some(ChannelNames {
        nuclei: nuclei_name.clone(),
        cells: cells_name.clone(),
    });
    let result = auto_with_models(&auto, models)?;

    let mut objects = Map::new();
    let mut measured = Map::new();
    let mut links = Vec::new();
    if let Some(configuration) = &result.configuration {
        let outcomes = apply_fields(&auto.fields, configuration, &auto.pixel_size_um, models)?;
        for id in &order {
            let outcome = &outcomes[id];
            let mut per_target = Map::new();
            let mut per_measure = Map::new();
            for target in &targets {
                per_target.insert(target.clone(), json!(labels(outcome, target)));
                per_measure.insert(target.clone(), measurements(labels(outcome, target)));
            }
            objects.insert(id.clone(), Value::Object(per_target));
            measured.insert(id.clone(), Value::Object(per_measure));
            links.extend(
                relationships(&outcome.nuclei, &outcome.cells)
                    .into_iter()
                    .map(
                        |(nucleus, cell)| json!({"image_id": id, "nuclei": nucleus, "cells": cell}),
                    ),
            );
        }
    }
    let channels_by_slot: Map<String, Value> = mapped
        .iter()
        .map(|(target, image)| (target.clone(), json!(image)))
        .collect();
    let selected_parameters =
        serde_json::to_value(&result.selected_parameters).map_err(|error| error.to_string())?;
    let selected_name =
        serde_json::to_value(result.selected_pipeline_name).map_err(|error| error.to_string())?;
    let constraints_value = constraints
        .as_ref()
        .map_or_else(|| json!({}), |map| Value::Object(map.clone()));
    let mut reasons = json!({
        "mapping": "channel roles were mapped onto AutoSegment's nuclei/cells slots",
        "selection": "AutoSegment's own seeded parameter search chose the configuration",
    });
    if constraints
        .as_ref()
        .is_some_and(|map| map.contains_key("prefer_classical"))
    {
        reasons["constraints"] = json!("classical candidates only, per prefer_classical");
    }
    let plan = json!({
        "plan_version": PLAN_VERSION,
        "modality": modality,
        "strategy": strategy,
        "constraints": constraints_value,
        "channels": channels_by_slot,
        "channel_roles": channel_roles,
        "targets": targets,
        "selected": [selected_name, selected_parameters],
        "reasons": reasons,
    });

    let mut warnings = Vec::new();
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    let mut review = Vec::new();
    for id in &order {
        let Some(report) = result.stage0.get(id) else {
            continue;
        };
        match report.status {
            QualityStatus::Pass => accepted.push(id.clone()),
            QualityStatus::Fail => rejected.push(id.clone()),
            QualityStatus::Review => review.push(id.clone()),
        }
        if report.status != QualityStatus::Pass {
            let criteria: Vec<String> = report
                .criteria_failed
                .iter()
                .map(|(name, failed)| {
                    format!(
                        "{}: {}",
                        name_repr(name),
                        if *failed { "True" } else { "False" }
                    )
                })
                .collect();
            warnings.push(format!(
                "image {} passed the quality gate with status {} (criteria: {{{}}})",
                name_repr(id),
                report.status.as_str(),
                criteria.join(", ")
            ));
        }
    }
    for row in &result.evaluations {
        for failure in &row.failures {
            warnings.push(format!(
                "{} on {}: {failure}",
                serde_json::to_value(row.pipeline_name)
                    .ok()
                    .and_then(|name| name.as_str().map(str::to_owned))
                    .unwrap_or_default(),
                name_repr(&row.image_id)
            ));
        }
    }
    // A seed outside i64 is written as sign and 32-bit words, least significant first.
    let seed_value = {
        let seed = auto.seed.integer();
        i64::try_from(&seed).map_or_else(
            |_| json!({"negative": seed.sign() == num_bigint::Sign::Minus, "words": seed.magnitude().to_u32_digits()}),
            |small| json!(small),
        )
    };
    let reference_scores =
        serde_json::to_value(&result.reference_scores).map_err(|error| error.to_string())?;
    let size = serde_json::to_value(&result.size).map_err(|error| error.to_string())?;
    Ok(json!({
        "plan_version": PLAN_VERSION,
        "plan": plan,
        "provenance": {
            "cp_anywhere_version": cp_anywhere_version,
            "recorded": recorded,
            "seed": seed_value,
        },
        "selected": [selected_name, serde_json::to_value(&result.selected_parameters)
            .map_err(|error| error.to_string())?],
        "status": result.status,
        "channels": channels_by_slot,
        "targets": targets,
        "modality": modality,
        "constraints": constraints_value,
        "warnings": warnings,
        "relationships": links,
        "measurements": measured,
        "diagnostics": {
            "stage0": {"accepted": accepted, "rejected": rejected, "review": review},
            "evaluations": result.evaluations.len(),
            "size": size,
        },
        "tuning_ids": result.tuning_ids,
        "validation_ids": result.held_out_ids,
        "reference_scores": reference_scores,
        "objects": objects,
    }))
}

pub fn plan_json(request: &str, models: &PretrainedModels<'_>) -> Result<String, String> {
    let request: PlanRequest = serde_json::from_str(request).map_err(|error| error.to_string())?;
    serde_json::to_string(&plan(request, models)?).map_err(|error| error.to_string())
}
