//! Search over explicit classical settings; independent of the calling runtime.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::{
    assess_quality, median_diameter_px, size_aware_score, size_hard_constraints, QualityChannel,
    QualityProfile, QualityReport, QualityStatus,
};
use crate::metrics::{foreground_dice, instance_f1};
use crate::segmentation::secondary::{
    identify_secondary_objects, SecondaryMethod, SecondaryObjectsConfig,
};
use crate::segmentation::tertiary::identify_tertiary_objects;
use crate::segmentation::{
    build_config, identify_primary_objects, ConfigParams, IdentifyPrimaryObjectsConfig,
    SegmentationResult,
};

/// A paired, row-major 2D field. Reference labels, if present, use zero for background.
#[derive(Debug, Default)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Field {
    pub id: String,
    pub group: Option<String>,
    pub rows: usize,
    pub cols: usize,
    pub nuclei: Vec<f64>,
    pub cells: Vec<f64>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub nuclei_encoding: PixelEncoding,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub cells_encoding: PixelEncoding,
    pub typical_diameter_px: Option<f64>,
    pub reference: Option<Reference>,
    /// Further channels of the same field. Only the quality gate reads them.
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub extra_channels: Vec<ExtraChannel>,
    /// Names of every channel in the order the quality gate sees them. Leave
    /// empty to use the nuclei channel, the cells channel, then the extras.
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub channel_order: Vec<String>,
}

/// A channel that is not segmented but is still checked by the quality gate.
#[derive(Debug, Default)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct ExtraChannel {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub pixels: Vec<f64>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub encoding: PixelEncoding,
}

/// Original pixel format. Unsigned planes use raw counts. Supply float32
/// values after widening them to f64 without changing their value.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(rename_all = "lowercase")
)]
pub enum PixelEncoding {
    #[default]
    F64,
    F32,
    U8,
    U16,
    U32,
}

impl PixelEncoding {
    pub(super) fn is_unsigned(self) -> bool {
        self.divisor() > 1.0
    }

    fn divisor(self) -> f64 {
        match self {
            Self::F32 | Self::F64 => 1.0,
            Self::U8 => f64::from(u8::MAX),
            Self::U16 => f64::from(u16::MAX),
            Self::U32 => f64::from(u32::MAX),
        }
    }

    fn valid(self, pixels: &[f64]) -> bool {
        match self {
            Self::F64 => true,
            Self::F32 => pixels
                .iter()
                .all(|&p| !p.is_finite() || f64::from(p as f32) == p),
            _ => pixels
                .iter()
                .all(|&p| p >= 0.0 && p <= self.divisor() && p.fract() == 0.0),
        }
    }

    pub(super) fn normalized(self, pixels: &[f64]) -> Cow<'_, [f64]> {
        if self.is_unsigned() {
            let divisor = self.divisor();
            Cow::Owned(pixels.iter().map(|p| p / divisor).collect())
        } else {
            Cow::Borrowed(pixels)
        }
    }
}

impl Field {
    fn check_encodings(&self) -> Result<(), String> {
        if !self.nuclei_encoding.valid(&self.nuclei)
            || !self.cells_encoding.valid(&self.cells)
            || self
                .extra_channels
                .iter()
                .any(|extra| !extra.encoding.valid(&extra.pixels))
        {
            return Err(format!(
                "{}: pixels do not match the declared encoding",
                self.id
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Reference {
    pub nuclei: Vec<u64>,
    pub cells: Vec<u64>,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct CellCandidate {
    pub method: String,
    pub regularization_factor: f64,
    pub distance_to_dilate: f64,
    pub fill_holes: bool,
    pub discard_edge: bool,
    pub threshold: ConfigParams,
}

impl Default for CellCandidate {
    fn default() -> Self {
        Self {
            method: "propagation".into(),
            regularization_factor: 0.05,
            distance_to_dilate: 10.0,
            fill_holes: true,
            discard_edge: false,
            threshold: ConfigParams::default(),
        }
    }
}

impl CellCandidate {
    pub(super) fn config(&self) -> Result<SecondaryObjectsConfig, String> {
        let method = match self.method.as_str() {
            "propagation" => SecondaryMethod::Propagation,
            "watershed_gradient" => SecondaryMethod::WatershedGradient,
            "watershed_image" => SecondaryMethod::WatershedImage,
            "distance_n" => SecondaryMethod::DistanceN,
            other => return Err(format!("unsupported cell method: {other}")),
        };
        if !self.regularization_factor.is_finite() || self.regularization_factor < 0.0 {
            return Err("regularization_factor must be finite and nonnegative".into());
        }
        if !self.distance_to_dilate.is_finite() || self.distance_to_dilate < 0.0 {
            return Err("distance_to_dilate must be finite and nonnegative".into());
        }
        // Distance - N ignores all threshold settings, including dormant invalid values.
        let threshold = if method == SecondaryMethod::DistanceN {
            build_config(&ConfigParams::default())?
        } else {
            build_config(&self.threshold)?
        };
        Ok(SecondaryObjectsConfig {
            method,
            regularization_factor: self.regularization_factor,
            distance_to_dilate: self.distance_to_dilate,
            fill_holes: self.fill_holes,
            discard_edge: self.discard_edge,
            threshold_method: threshold.threshold_method,
            threshold_correction_factor: threshold.threshold_correction_factor,
            threshold_range: threshold.threshold_range,
            threshold_smoothing_scale: threshold.threshold_smoothing_scale,
            threshold_scope: threshold.threshold_scope,
            log_transform: threshold.log_transform,
        })
    }
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct SearchRequest {
    pub fields: Vec<Field>,
    pub primary_candidates: Vec<ConfigParams>,
    pub cell_candidates: Vec<CellCandidate>,
    pub quality: Option<SearchQuality>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub shrink_primary: bool,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct SearchQuality {
    pub profile: QualityProfile,
    pub minimum_accepted: usize,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct Selection {
    pub primary: usize,
    pub cells: usize,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct Evaluation {
    pub primary: usize,
    pub cells: Option<usize>,
    pub score: f64,
    pub failures: Vec<&'static str>,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct Outcome {
    pub nuclei: Vec<u32>,
    pub cells: Vec<u32>,
    pub cytoplasm: Vec<u32>,
    pub nucleus_threshold: Option<f64>,
    pub cell_threshold: Option<f64>,
    pub stats: BTreeMap<&'static str, CompartmentStats>,
}

/// Quick mask summaries for review, not full morphology measurements.
#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct CompartmentStats {
    pub object_count: usize,
    pub median_area: f64,
    pub coverage_fraction: f64,
    pub border_touching_count: usize,
    #[cfg_attr(feature = "pipeline", serde(skip_serializing_if = "Option::is_none"))]
    pub pre_declump_foreground_fraction: Option<f64>,
}

impl CompartmentStats {
    fn measure(labels: &[u32], cols: usize, pre_declump_foreground_fraction: Option<f64>) -> Self {
        let mut areas: Vec<u64> = super::label_areas(labels).into_values().collect();
        let count = areas.len();
        areas.sort_unstable();
        let median_area = match count {
            0 => 0.0,
            n if n % 2 == 0 => (areas[n / 2 - 1] + areas[n / 2]) as f64 / 2.0,
            n => areas[n / 2] as f64,
        };
        // All planes reaching this helper have the field's validated shape.
        let border = labels[..cols]
            .iter()
            .chain(&labels[labels.len() - cols..])
            .chain(
                labels
                    .chunks_exact(cols)
                    .flat_map(|row| [&row[0], &row[cols - 1]]),
            );
        let border_touching_count = border.filter(|&&id| id != 0).collect::<HashSet<_>>().len();
        Self {
            object_count: count,
            median_area,
            coverage_fraction: areas.iter().sum::<u64>() as f64 / labels.len() as f64,
            border_touching_count,
            pre_declump_foreground_fraction,
        }
    }
}

impl Outcome {
    pub(super) fn new(
        field: &Field,
        nuclei: Vec<u32>,
        cells: Vec<u32>,
        cytoplasm: Vec<u32>,
        nucleus_threshold: Option<f64>,
        cell_threshold: Option<f64>,
        pre_declump_foreground_fraction: Option<f64>,
    ) -> Self {
        let stats = [
            ("nuclei", &nuclei, pre_declump_foreground_fraction),
            ("cells", &cells, None),
            ("cytoplasm", &cytoplasm, None),
        ]
        .map(|(name, labels, fraction)| {
            (
                name,
                CompartmentStats::measure(labels, field.cols, fraction),
            )
        })
        .into();
        Self {
            nuclei,
            cells,
            cytoplasm,
            nucleus_threshold,
            cell_threshold,
            stats,
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct ReferenceScores {
    pub nuclei_f1: f64,
    pub cells_dice: f64,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct ReferenceEvidence {
    pub tuning: ReferenceScores,
    pub held_out: Option<ReferenceScores>,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct SearchResult {
    pub status: &'static str,
    pub selected: Option<Selection>,
    pub tuning_ids: Vec<String>,
    pub held_out_ids: Vec<String>,
    pub evaluations: Vec<Evaluation>,
    pub outcomes: BTreeMap<String, Outcome>,
    pub reference_scores: Option<ReferenceEvidence>,
    #[cfg_attr(feature = "pipeline", serde(skip_serializing_if = "Option::is_none"))]
    pub stage0: Option<BTreeMap<String, QualityReport>>,
}

pub(super) struct Accepted<'a> {
    pub(super) fields: Vec<&'a Field>,
    pub(super) reports: Option<BTreeMap<String, QualityReport>>,
}

pub(super) fn gate_fields<'a>(
    input: &'a [Field],
    quality: Option<&SearchQuality>,
    names: (&str, &str),
) -> Result<Accepted<'a>, String> {
    if input.is_empty() && quality.is_none() {
        return Err("at least one field is required".into());
    }
    let mut ids = BTreeSet::new();
    let mut fields = Vec::new();
    let mut reports = quality.map(|_| BTreeMap::new());
    for field in input {
        if field.id.is_empty() || !ids.insert(field.id.as_str()) {
            return Err(format!("empty or duplicate field ID: {:?}", field.id));
        }
        if let (Some(quality), Some(reports)) = (quality, &mut reports) {
            field.check_encodings()?;
            let channel = |name, shape, pixels, encoding: PixelEncoding| QualityChannel {
                name,
                shape,
                pixels,
                float32: encoding == PixelEncoding::F32,
                threshold_divisor: encoding.divisor(),
            };
            let shape = [field.rows, field.cols];
            let mut channels = vec![
                channel(names.0, shape, &field.nuclei[..], field.nuclei_encoding),
                channel(names.1, shape, &field.cells[..], field.cells_encoding),
            ];
            channels.extend(field.extra_channels.iter().map(|extra| {
                channel(
                    &extra.name,
                    [extra.rows, extra.cols],
                    &extra.pixels[..],
                    extra.encoding,
                )
            }));
            if !field.channel_order.is_empty() {
                let position = |name: &str| {
                    field
                        .channel_order
                        .iter()
                        .position(|other| other == name)
                        .unwrap_or(usize::MAX)
                };
                channels.sort_by_key(|channel| position(channel.name));
            }
            let report = assess_quality(&channels, &quality.profile)?;
            let passes = report.status == QualityStatus::Pass;
            reports.insert(field.id.clone(), report);
            if !passes {
                continue;
            }
        }
        fields.push(field);
    }
    Ok(Accepted { fields, reports })
}

pub(super) fn validate_field_inputs(fields: &[&Field]) -> Result<(), String> {
    let reference_fit = fields.first().is_some_and(|f| f.reference.is_some());
    for &field in fields {
        field.check_encodings()?;
        let Some(length) = field.rows.checked_mul(field.cols).filter(|n| *n > 0) else {
            return Err(format!(
                "{}: rows and cols must describe a nonempty field",
                field.id
            ));
        };
        if [&field.nuclei, &field.cells]
            .iter()
            .any(|pixels| pixels.len() != length || pixels.iter().any(|value| !value.is_finite()))
        {
            return Err(format!(
                "{}: both channels must have rows * cols finite values",
                field.id
            ));
        }
        if field
            .typical_diameter_px
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
        {
            return Err(format!(
                "{}: typical_diameter_px must be finite and positive",
                field.id
            ));
        }
        if field.reference.is_some() != reference_fit {
            return Err("reference labels must be present on all fields or none".into());
        }
        if field
            .reference
            .as_ref()
            .is_some_and(|r| r.nuclei.len() != length || r.cells.len() != length)
        {
            return Err(format!(
                "{}: reference labels must match rows * cols",
                field.id
            ));
        }
    }
    Ok(())
}

pub(super) fn split_fields(mut fields: Vec<&Field>) -> (Vec<&Field>, Vec<&Field>) {
    let group = |field: &Field| field.group.as_deref().unwrap_or(&field.id).to_owned();
    fields.sort_unstable_by(|a, b| a.id.cmp(&b.id));
    let groups = fields
        .iter()
        .map(|field| group(field))
        .collect::<BTreeSet<_>>();
    let tuning_groups: BTreeSet<_> = groups.into_iter().step_by(2).collect();
    fields
        .into_iter()
        .partition(|field| tuning_groups.contains(&group(field)))
}

pub(super) fn run_nuclei(
    field: &Field,
    config: &IdentifyPrimaryObjectsConfig,
) -> Result<SegmentationResult, String> {
    let pixels = field.nuclei_encoding.normalized(&field.nuclei);
    identify_primary_objects(&pixels, None, None, field.rows, field.cols, config)
}

/// The cells configuration for one field: unsigned planes are scaled to
/// `[0, 1]` before use, so the threshold range must match.
pub(super) fn field_cells_config(
    field: &Field,
    candidate: &CellCandidate,
) -> Result<SecondaryObjectsConfig, String> {
    let mut config = candidate.config()?;
    // Raw counts are scaled to [0, 1]; only the default range needs to follow.
    if field.cells_encoding.is_unsigned()
        && config.threshold_range == (f64::NEG_INFINITY, f64::INFINITY)
    {
        config.threshold_range = (0.0, 1.0);
    }
    Ok(config)
}

/// Run a pretrained nuclei model as a primary-object result. `known` is a
/// label array from an earlier identical run, which skips the model.
pub(super) fn run_pretrained(
    field: &Field,
    name: super::PipelineName,
    models: &super::pretrained::PretrainedModels<'_>,
    parameters: &super::Parameters,
    known: Option<Vec<u32>>,
) -> Result<SegmentationResult, String> {
    let model = name
        .pretrained()
        .ok_or("pipeline has no pretrained model")?;
    let labels = match known {
        Some(labels) => labels,
        None => {
            let numbers = parameters
                .iter()
                .filter_map(|(key, value)| match value {
                    super::ParameterValue::Numeric(number) => Some((key.clone(), *number)),
                    super::ParameterValue::Categorical(_) => None,
                })
                .collect();
            super::pretrained::run_nuclei(
                model,
                models,
                &field.nuclei,
                field.rows,
                field.cols,
                &numbers,
            )?
        }
    };
    let object_count = super::label_areas(&labels).len() as u32;
    Ok(SegmentationResult {
        small_removed_labels: labels.clone(),
        unedited_labels: labels.clone(),
        labels,
        object_count,
        threshold: 0.0,
        threshold_map: None,
        guide_threshold: None,
        pre_declump_foreground_fraction: 0.0,
        warnings: Vec::new(),
        size: None,
    })
}

pub(super) fn run_cells(
    field: &Field,
    nuclei: &SegmentationResult,
    config: &SecondaryObjectsConfig,
) -> Result<(Vec<u32>, Option<f64>), String> {
    let pixels = field.cells_encoding.normalized(&field.cells);
    let result = identify_secondary_objects(
        &pixels,
        None,
        None,
        &nuclei.unedited_labels,
        &nuclei.labels,
        field.rows,
        field.cols,
        config,
    )?;
    Ok((result.labels, result.threshold))
}

fn nucleus_score(nuclei: &SegmentationResult, typical: Option<f64>) -> f64 {
    typical.map_or(f64::from(nuclei.object_count), |diameter| {
        size_aware_score(&nuclei.labels, diameter)
    })
}

pub(super) fn heuristic_failures(
    nuclei: &[u32],
    foreground_fraction: f64,
    cells: &[u32],
    coverage: f64,
    typical: Option<f64>,
    discard_edge: bool,
    failures: &mut Vec<&'static str>,
) {
    if !nuclei.iter().any(|&label| label != 0) {
        failures.push("no nuclei detected");
    } else if let (Some(typical), Some(median)) = (typical, median_diameter_px(nuclei)) {
        failures.extend(size_hard_constraints(median, typical));
    }
    if foreground_fraction >= 1.0 {
        failures.push("nuclei threshold left no background");
    }
    if coverage == 0.0 {
        failures.push("whole-cell mask is empty");
    } else if coverage > 0.98 {
        failures.push("whole-cell mask covers nearly the entire image");
    }
    if !discard_edge {
        let cell_ids = cells.iter().copied().collect::<BTreeSet<_>>();
        if nuclei.iter().any(|id| *id != 0 && !cell_ids.contains(id)) {
            failures.push("a nucleus has no matching cell (broken parent-child link)");
        }
    }
}

pub(super) fn as_u64(labels: &[u32]) -> Vec<u64> {
    labels.iter().copied().map(u64::from).collect()
}

fn primary_results(
    fields: &[&Field],
    config: &IdentifyPrimaryObjectsConfig,
) -> Result<Vec<SegmentationResult>, String> {
    fields
        .iter()
        .map(|field| run_nuclei(field, config))
        .collect()
}

fn score_nuclei(fields: &[&Field], nuclei: &[SegmentationResult]) -> Option<f64> {
    if fields.is_empty() {
        return None;
    }
    let mut score = 0.0;
    for (field, labels) in fields.iter().zip(nuclei) {
        score += instance_f1(
            &as_u64(&labels.labels),
            &field.reference.as_ref()?.nuclei,
            0.5,
        );
    }
    Some(score / fields.len() as f64)
}

fn cell_trial(
    fields: &[&Field],
    nuclei: &[SegmentationResult],
    config: &SecondaryObjectsConfig,
) -> Result<(f64, Vec<&'static str>), String> {
    let mut score = 0.0;
    let mut coverage = 0.0;
    let mut failures = Vec::new();
    for (field, labels) in fields.iter().zip(nuclei) {
        let (cells, _) = run_cells(field, labels, config)?;
        if let Some(reference) = &field.reference {
            score += foreground_dice(&as_u64(&cells), &reference.cells);
        } else {
            let fraction = cells.iter().filter(|&&id| id != 0).count() as f64 / cells.len() as f64;
            coverage += fraction;
            score += nucleus_score(labels, field.typical_diameter_px);
            heuristic_failures(
                &labels.labels,
                labels.pre_declump_foreground_fraction,
                &cells,
                fraction,
                field.typical_diameter_px,
                config.discard_edge,
                &mut failures,
            );
        }
    }
    let n = fields.len() as f64;
    let balance = if fields[0].reference.is_some() {
        1.0
    } else {
        1.0 - (0.5 - coverage / n).abs()
    };
    Ok((score / n * balance, failures))
}

fn evaluate_cells(
    tuning: &[&Field],
    primary: usize,
    nuclei: &[SegmentationResult],
    candidates: &[SecondaryObjectsConfig],
    evaluations: &mut Vec<Evaluation>,
    best: &mut Option<(f64, Selection)>,
) -> Result<(), String> {
    for (cells, config) in candidates.iter().enumerate() {
        let (score, failures) = cell_trial(tuning, nuclei, config)?;
        if failures.is_empty() && best.as_ref().is_none_or(|(previous, _)| score > *previous) {
            *best = Some((score, Selection { primary, cells }));
        }
        evaluations.push(Evaluation {
            primary,
            cells: Some(cells),
            score,
            failures,
        });
    }
    Ok(())
}

/// Select the best explicit classical settings. The heuristic compares every
/// pair; reference fitting chooses nuclei by instance F1 before tuning cells
/// by foreground Dice. Held-out groups do not take part in either choice.
/// Equal scores keep the first candidate in request order.
pub fn search(request: &SearchRequest) -> Result<SearchResult, String> {
    let Accepted {
        fields,
        reports: stage0,
    } = gate_fields(
        &request.fields,
        request.quality.as_ref(),
        ("nuclei", "cells"),
    )?;
    let enough_fields = !fields.is_empty()
        && request
            .quality
            .as_ref()
            .is_none_or(|quality| fields.len() >= quality.minimum_accepted);
    if enough_fields {
        validate_field_inputs(&fields)?;
    }
    let (tuning, held_out) = split_fields(fields);
    let mut result = SearchResult {
        status: "no_valid_candidate",
        selected: None,
        tuning_ids: tuning.iter().map(|f| f.id.clone()).collect(),
        held_out_ids: held_out.iter().map(|f| f.id.clone()).collect(),
        evaluations: Vec::new(),
        outcomes: BTreeMap::new(),
        reference_scores: None,
        stage0,
    };
    if !enough_fields {
        result.status = "review_required";
        return Ok(result);
    }
    if request.primary_candidates.is_empty() || request.cell_candidates.is_empty() {
        return Err("provide at least one primary and one cell candidate".into());
    }
    let primary = request
        .primary_candidates
        .iter()
        .map(build_config)
        .collect::<Result<Vec<_>, _>>()?;
    let cells = request
        .cell_candidates
        .iter()
        .map(CellCandidate::config)
        .collect::<Result<Vec<_>, _>>()?;
    let reference_fit = tuning[0].reference.is_some();
    let mut best = None;
    let mut best_primary = None;
    for (index, config) in primary.iter().enumerate() {
        let nuclei = primary_results(&tuning, config)?;
        if let Some(score) = score_nuclei(&tuning, &nuclei) {
            result.evaluations.push(Evaluation {
                primary: index,
                cells: None,
                score,
                failures: Vec::new(),
            });
            if best_primary
                .as_ref()
                .is_none_or(|(previous, _, _)| score > *previous)
            {
                best_primary = Some((score, index, nuclei));
            }
        } else {
            evaluate_cells(
                &tuning,
                index,
                &nuclei,
                &cells,
                &mut result.evaluations,
                &mut best,
            )?;
        }
    }
    if let Some((_, index, nuclei)) = &best_primary {
        evaluate_cells(
            &tuning,
            *index,
            nuclei,
            &cells,
            &mut result.evaluations,
            &mut best,
        )?;
    }
    let Some((_, selected)) = best else {
        return Ok(result);
    };
    result.status = "selected";
    result.selected = Some(selected);
    for (fields, is_held_out) in [(&tuning, false), (&held_out, true)] {
        if fields.is_empty() {
            continue;
        }
        let rerun;
        let nuclei = if let Some((_, _, nuclei)) = best_primary.as_ref().filter(|_| !is_held_out) {
            nuclei
        } else {
            rerun = primary_results(fields, &primary[selected.primary])?;
            &rerun
        };
        let mut dice = 0.0;
        for (field, segmented) in fields.iter().zip(nuclei) {
            let (cells, cell_threshold) = run_cells(field, segmented, &cells[selected.cells])?;
            if let Some(reference) = &field.reference {
                dice += foreground_dice(&as_u64(&cells), &reference.cells);
            }
            let cytoplasm = identify_tertiary_objects(
                &segmented.labels,
                &cells,
                field.cols,
                field.rows,
                request.shrink_primary,
            )?;
            result.outcomes.insert(
                field.id.clone(),
                Outcome::new(
                    field,
                    segmented.labels.clone(),
                    cells,
                    cytoplasm,
                    Some(segmented.threshold),
                    cell_threshold,
                    Some(segmented.pre_declump_foreground_fraction),
                ),
            );
        }
        if reference_fit {
            let scores = ReferenceScores {
                nuclei_f1: score_nuclei(fields, nuclei).ok_or("missing reference labels")?,
                cells_dice: dice / fields.len() as f64,
            };
            if is_held_out {
                result
                    .reference_scores
                    .as_mut()
                    .ok_or("missing tuning scores")?
                    .held_out = Some(scores);
            } else {
                result.reference_scores = Some(ReferenceEvidence {
                    tuning: scores,
                    held_out: None,
                });
            }
        }
    }
    Ok(result)
}
