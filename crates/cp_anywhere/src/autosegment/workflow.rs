//! Automatic classical pipeline selection, tuning, and application.

use std::collections::{BTreeMap, HashMap};

use num_bigint::{BigInt, Sign};

use super::classical::{
    cell_candidate, cell_method, defaults_for, draw, primary_config, search_space, seeded_cells,
    seeded_nuclei, seeded_space,
};
use super::cppipe_seed::{self, CppipeSeed, Setting};
use super::pretrained::PretrainedModels;
use super::replay::{apply, ClassicalConfiguration};
use super::search::{
    as_u64, field_cells_config, gate_fields, heuristic_failures, run_cells, run_nuclei,
    run_pretrained, split_fields, validate_field_inputs,
};
use super::{
    median_diameter_px, size_aware_score, Field, ObjectPolicy, Outcome, Parameters, PipelineName,
    QualityReport, ReferenceScores, SearchQuality,
};
use crate::clock::{format_g3, now};
use crate::metrics::{foreground_dice, instance_f1};

use crate::segmentation::{
    estimate_object_diameter, IdentifyPrimaryObjectsConfig, SegmentationResult,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum ObjectSize {
    #[default]
    Auto,
    Off,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum ReviewMode {
    #[default]
    Optional,
    Required,
    Disabled,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Deserialize), serde(untagged))]
pub enum PixelSizes {
    Uniform(f64),
    ByField(BTreeMap<String, f64>),
}

fn default_pipelines() -> Vec<PipelineName> {
    vec![PipelineName::Classical]
}
const fn default_trials() -> usize {
    16
}
/// Python-compatible integer seed. Use words for values outside the exact
/// JSON number range of the caller. Words are the magnitude, least significant first.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize, serde::Serialize),
    serde(untagged, deny_unknown_fields)
)]
pub enum AutoSeed {
    Integer(i64),
    Words { negative: bool, words: Vec<u32> },
}

impl Default for AutoSeed {
    fn default() -> Self {
        Self::Integer(42)
    }
}

impl AutoSeed {
    pub(super) fn integer(&self) -> BigInt {
        match self {
            Self::Integer(value) => BigInt::from(*value),
            Self::Words { negative, words } => BigInt::new(
                if *negative { Sign::Minus } else { Sign::Plus },
                words.clone(),
            ),
        }
    }
}

/// Paired floating-point input planes in row order, with a calibrated quality profile.
#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct AutoClassicalRequest {
    pub fields: Vec<Field>,
    pub quality: SearchQuality,
    #[cfg_attr(feature = "pipeline", serde(default = "default_pipelines"))]
    pub pipelines: Vec<PipelineName>,
    #[cfg_attr(feature = "pipeline", serde(default = "default_trials"))]
    pub trials: usize,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub seed: AutoSeed,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub object_size: ObjectSize,
    pub pixel_size_um: Option<PixelSizes>,
    pub typical_diameter_um: Option<f64>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub nuclei_exclude_border: bool,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub cells_discard_edge: bool,
    pub nuclei_size_range_px: Option<(f64, f64)>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub review_mode: ReviewMode,
    /// Text of a CellProfiler pipeline whose linked Identify modules seed the
    /// search. It fixes the border and size policy and needs `classical`.
    pub cppipe: Option<String>,
    /// Names the Identify modules read, checked against the seed pipeline.
    pub channels: Option<ChannelNames>,
    /// Longest time one field may take for one candidate. A field that runs
    /// longer fails that candidate. Timing varies by machine.
    pub max_field_seconds: Option<f64>,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct ChannelNames {
    pub nuclei: String,
    pub cells: String,
}

impl AutoClassicalRequest {
    pub fn new(fields: Vec<Field>, quality: SearchQuality) -> Self {
        Self {
            fields,
            quality,
            pipelines: default_pipelines(),
            trials: default_trials(),
            seed: AutoSeed::default(),
            object_size: ObjectSize::Auto,
            pixel_size_um: None,
            typical_diameter_um: None,
            nuclei_exclude_border: false,
            cells_discard_edge: false,
            nuclei_size_range_px: None,
            review_mode: ReviewMode::Optional,
            cppipe: None,
            channels: None,
            max_field_seconds: None,
        }
    }

    /// The seed pipeline, if any, after the checks Python makes on it.
    fn seeded(&self) -> Result<Option<CppipeSeed>, String> {
        let Some(text) = &self.cppipe else {
            return Ok(None);
        };
        if self.pipelines != [PipelineName::Classical] {
            return Err("seed_cppipe requires the classical pipeline".into());
        }
        if self.nuclei_exclude_border
            || self.cells_discard_edge
            || self.nuclei_size_range_px.is_some()
            || self.typical_diameter_um.is_some()
        {
            return Err("seed_cppipe fixes border and size; do not supply another policy".into());
        }
        let seed = cppipe_seed::load(text)?;
        if let Some(names) = &self.channels {
            if (&names.nuclei, &names.cells) != (&seed.nuclei_image, &seed.cells_image) {
                return Err("channels must match the seed cppipe Identify input names".into());
            }
        }
        Ok(Some(seed))
    }

    fn policy(&self) -> Result<ObjectPolicy, String> {
        let pretrained = self
            .pipelines
            .iter()
            .any(|name| name.pretrained().is_some());
        let reference = self.fields.iter().any(|field| field.reference.is_some());
        if pretrained
            && (reference
                || self.nuclei_exclude_border
                || self.cells_discard_edge
                || self.nuclei_size_range_px.is_some())
        {
            return Err(
                "reference fitting and fixed border/size policies require classical pipelines"
                    .into(),
            );
        }
        if let Some(seed) = self.seeded()? {
            return Ok(seed.policy());
        }
        if let Some((low, high)) = self.nuclei_size_range_px {
            if !(positive(low) && positive(high) && low <= high) {
                return Err(
                    "nuclei_size_range_px must contain positive, ordered diameter scales".into(),
                );
            }
            if self.object_size == ObjectSize::Off {
                return Err("nuclei_size_range_px needs object_size='auto'".into());
            }
        }
        if let Some(value) = self.typical_diameter_um {
            if self.object_size == ObjectSize::Off
                || self.pixel_size_um.is_none()
                || !positive(value)
            {
                return Err("typical_diameter_um must be finite and positive and needs pixel_size_um and object_size='auto'".into());
            }
        }
        Ok(ObjectPolicy {
            nuclei_exclude_border: self.nuclei_exclude_border,
            cells_discard_edge: self.cells_discard_edge,
            nuclei_size_range_px: self.nuclei_size_range_px,
        })
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct AutoSizeEvidence {
    pub source: &'static str,
    pub typical_diameter_um: Option<f64>,
    pub pooled_diameter_px: Option<f64>,
    pub typical_diameter_px: BTreeMap<String, f64>,
    pub estimated_diameter_px: BTreeMap<String, f64>,
    pub pixel_size_um: BTreeMap<String, f64>,
}

impl AutoSizeEvidence {
    fn off() -> Self {
        Self {
            source: "off",
            typical_diameter_um: None,
            pooled_diameter_px: None,
            typical_diameter_px: BTreeMap::new(),
            estimated_diameter_px: BTreeMap::new(),
            pixel_size_um: BTreeMap::new(),
        }
    }

    fn diameter(&self, field: &Field) -> Option<f64> {
        self.typical_diameter_px.get(&field.id).copied()
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct AutoEvaluation {
    pub image_id: String,
    pub pipeline_name: PipelineName,
    pub phase: &'static str,
    pub runtime_seconds: f64,
    pub failures: Vec<String>,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct ClassicalTrial {
    pub pipeline_name: PipelineName,
    pub parameters: Parameters,
    pub score: f64,
    pub reference_scores: Option<ReferenceScores>,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct AutoClassicalResult {
    pub status: &'static str,
    pub selected_pipeline_name: Option<PipelineName>,
    pub selected_parameters: Option<Parameters>,
    pub configuration: Option<ClassicalConfiguration>,
    pub tuning_ids: Vec<String>,
    pub held_out_ids: Vec<String>,
    pub stage0: BTreeMap<String, QualityReport>,
    pub size: AutoSizeEvidence,
    pub candidates: Vec<ClassicalTrial>,
    pub evaluations: Vec<AutoEvaluation>,
    pub outcomes: BTreeMap<String, Outcome>,
    pub reference_scores: BTreeMap<&'static str, ReferenceScores>,
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

fn resolve_size(
    request: &AutoClassicalRequest,
    tuning: &[&Field],
    held_out: &[&Field],
) -> Result<AutoSizeEvidence, String> {
    let mut size = AutoSizeEvidence::off();
    if request.cppipe.is_some() {
        // The seed pipeline fixes size handling, so no diameter is estimated.
        size.source = "cppipe";
        return Ok(size);
    }
    let all = || tuning.iter().chain(held_out).copied();
    if let Some(pixel_sizes) = &request.pixel_size_um {
        for field in all() {
            let pixel_size = match pixel_sizes {
                PixelSizes::Uniform(value) => *value,
                PixelSizes::ByField(sizes) => *sizes
                    .get(&field.id)
                    .ok_or_else(|| format!("missing pixel_size_um for {:?}", field.id))?,
            };
            if !positive(pixel_size) {
                return Err("pixel_size_um values must be finite and positive".into());
            }
            size.pixel_size_um.insert(field.id.clone(), pixel_size);
        }
    }
    if request.object_size == ObjectSize::Off {
        return Ok(AutoSizeEvidence::off());
    }
    if let Some(typical) = request.typical_diameter_um {
        size.source = "explicit_um";
        size.typical_diameter_um = Some(typical);
    } else {
        let plain = IdentifyPrimaryObjectsConfig {
            threshold_range: (f64::NEG_INFINITY, f64::INFINITY),
            ..IdentifyPrimaryObjectsConfig::default()
        };
        for field in tuning {
            let config = if field.nuclei_encoding.is_unsigned() {
                IdentifyPrimaryObjectsConfig {
                    threshold_range: (0.0, 1.0),
                    ..plain
                }
            } else {
                plain
            };
            let labels = run_nuclei(field, &config)?.labels;
            let mask = labels.iter().map(|&id| id != 0).collect::<Vec<_>>();
            if let Some(diameter) = estimate_object_diameter(&mask, field.rows, field.cols) {
                size.estimated_diameter_px
                    .insert(field.id.clone(), diameter);
            }
        }
        if size.estimated_diameter_px.is_empty() {
            size.source = "none";
            return Ok(size);
        }
        size.source = "estimated";
        if size.pixel_size_um.is_empty() {
            size.pooled_diameter_px = Some(median(
                size.estimated_diameter_px.values().copied().collect(),
            ));
        } else {
            size.typical_diameter_um = Some(median(
                size.estimated_diameter_px
                    .iter()
                    .map(|(id, diameter)| diameter * size.pixel_size_um[id])
                    .collect(),
            ));
        }
    }
    for field in all() {
        let value = size
            .pooled_diameter_px
            .or_else(|| {
                size.typical_diameter_um
                    .map(|um| um / size.pixel_size_um[&field.id])
            })
            .ok_or("no diameter resolved")?;
        if !positive(value) {
            return Err("resolved diameter must be finite and positive".into());
        }
        size.typical_diameter_px.insert(field.id.clone(), value);
    }
    Ok(size)
}

struct Fit<'a> {
    models: &'a PretrainedModels<'a>,
    seed: Option<&'a CppipeSeed>,
    /// Pretrained labels by field and nuclei settings. A frozen model gives
    /// the same labels on each trial, so run it once and keep every row.
    labels: HashMap<(String, String), Vec<u32>>,
    name: PipelineName,
    tuning: &'a [&'a Field],
    size: &'a AutoSizeEvidence,
    policy: ObjectPolicy,
    reference: bool,
    max_seconds: Option<f64>,
    rows: &'a mut Vec<AutoEvaluation>,
}

impl Fit<'_> {
    fn nuclei(
        &mut self,
        field: &Field,
        parameters: &Parameters,
    ) -> Result<SegmentationResult, String> {
        if self.name.pretrained().is_some() {
            let signature = parameters
                .iter()
                .filter(|(key, _)| !key.starts_with("cells_"))
                .map(|(key, value)| format!("{key}={value:?}"))
                .collect::<Vec<_>>()
                .join(";");
            let key = (field.id.clone(), signature);
            let cached = self.labels.get(&key).cloned();
            let result = run_pretrained(field, self.name, self.models, parameters, cached)?;
            self.labels.insert(key, result.labels.clone());
            return Ok(result);
        }
        let config = match self.seed {
            Some(seed) => seeded_nuclei(seed, parameters)?,
            None => primary_config(
                self.name,
                parameters,
                self.size.diameter(field),
                self.policy,
            )?,
        };
        run_nuclei(field, &config)
    }

    /// The unchanged settings. A seed pipeline has no defaults of its own.
    fn defaults(&self) -> Parameters {
        if self.seed.is_some() {
            Parameters::new()
        } else {
            defaults_for(self.name)
        }
    }

    fn space(&self) -> BTreeMap<String, super::ParameterRange> {
        let space = search_space(self.name, !self.size.typical_diameter_px.is_empty());
        match self.seed {
            Some(seed) => seeded_space(space, seed),
            None => space,
        }
    }

    fn cells_candidate(&self, parameters: &Parameters) -> Result<super::CellCandidate, String> {
        match self.seed {
            Some(seed) => seeded_cells(seed, parameters),
            None => Ok(cell_candidate(self.name, parameters, self.policy)),
        }
    }

    fn check(
        &self,
        field: &Field,
        nuclei: &SegmentationResult,
        cells: &[u32],
        coverage: f64,
    ) -> Vec<String> {
        if self.reference {
            return Vec::new();
        }
        let typical = self.size.diameter(field);
        let mut reasons = Vec::new();
        heuristic_failures(
            &nuclei.labels,
            nuclei.pre_declump_foreground_fraction,
            cells,
            coverage,
            typical,
            self.policy.cells_discard_edge,
            &mut reasons,
        );
        reasons.into_iter().map(|reason| match reason {
            "nuclei look like fragments" | "nuclei look merged" => {
                let median = median_diameter_px(&nuclei.labels).unwrap_or_default();
                let typical = typical.unwrap_or_default();
                let percent = median / typical * 100.0;
                format!("{reason}: median object diameter {median:.1} px is {percent:.0}% of the estimated nucleus size ({typical:.1} px)")
            }
            "nuclei threshold left no background" => "nuclei threshold left no background (every pixel is foreground before declumping; the resulting split is meaningless fragments of one blob)".into(),
            other => other.into(),
        }).collect()
    }

    fn record(
        &mut self,
        field: &Field,
        phase: &'static str,
        runtime_seconds: f64,
        failures: Vec<String>,
    ) {
        self.rows.push(AutoEvaluation {
            image_id: field.id.clone(),
            pipeline_name: self.name,
            phase,
            runtime_seconds,
            failures,
        });
    }

    fn over_limit(&self, seconds: f64) -> bool {
        self.max_seconds.is_some_and(|limit| seconds > limit)
    }

    fn evaluate(
        &mut self,
        fields: &[&Field],
        parameters: &Parameters,
        primaries: Option<&[SegmentationResult]>,
        phase: &'static str,
    ) -> Result<Mean, String> {
        let candidate = self.cells_candidate(parameters)?;
        let mut mean = Mean::default();
        for (index, field) in fields.iter().enumerate() {
            let started = now();
            let config = field_cells_config(field, &candidate)?;
            let fresh;
            let nuclei = if let Some(primaries) = primaries {
                &primaries[index]
            } else {
                fresh = self.nuclei(field, parameters)?;
                &fresh
            };
            let (cells, _) = run_cells(field, nuclei, &config)?;
            let elapsed = now() - started;
            let coverage = cells.iter().filter(|&&id| id != 0).count() as f64 / cells.len() as f64;
            let mut problems = self.check(field, nuclei, &cells, coverage);
            if let Some(limit) = self.max_seconds.filter(|limit| elapsed > *limit) {
                problems.push(format!(
                    "runtime limit exceeded: {}s ran against the {}s maximum",
                    format_g3(elapsed),
                    format_g3(limit)
                ));
            }
            mean.failed |= !problems.is_empty();
            if problems.is_empty() {
                mean.count += 1;
                if let Some(reference) = &field.reference {
                    mean.nuclei += instance_f1(&as_u64(&nuclei.labels), &reference.nuclei, 0.5);
                    mean.cells += foreground_dice(&as_u64(&cells), &reference.cells);
                } else {
                    mean.nuclei += self
                        .size
                        .diameter(field)
                        .map_or(f64::from(nuclei.object_count), |d| {
                            size_aware_score(&nuclei.labels, d)
                        });
                    mean.cells += coverage;
                }
            }
            self.record(field, phase, elapsed, problems);
        }
        Ok(mean)
    }

    fn tune(&mut self, trials: usize, seed: &BigInt) -> Result<Option<ClassicalTrial>, String> {
        let mut space = self.space();
        let mut best = None;
        if !self.reference {
            self.evaluate(self.tuning, &self.defaults(), None, "screen")?;
            for index in 0..trials {
                let mut parameters = self.defaults();
                let unsampled =
                    index == 0 && (self.seed.is_some() || self.name != PipelineName::Classical);
                if !unsampled {
                    parameters.extend(draw(&space, seed, index)?);
                }
                let mean = self.evaluate(self.tuning, &parameters, None, "tuning")?;
                if mean.count > 0 {
                    choose(
                        &mut best,
                        ClassicalTrial {
                            pipeline_name: self.name,
                            parameters,
                            score: mean.heuristic(),
                            reference_scores: None,
                        },
                    );
                }
            }
            return Ok(best);
        }
        if self.name.pretrained().is_some() {
            return Err("reference fitting supports only the classical pipelines".into());
        }
        let mut nuclei_space = BTreeMap::new();
        space.retain(|key, value| {
            if key.starts_with("nuclei_") {
                nuclei_space.insert(key.clone(), value.clone());
                false
            } else {
                true
            }
        });
        let mut best_nuclei = None;
        for index in 0..trials {
            let mut parameters = self.defaults();
            if index != 0 {
                parameters.extend(draw(&nuclei_space, seed, index)?);
            }
            let mut primaries = Vec::new();
            let mut sum = 0.0;
            let mut slow = false;
            for field in self.tuning {
                let started = now();
                let labels = self.nuclei(field, &parameters)?;
                let elapsed = now() - started;
                if self.over_limit(elapsed) {
                    slow = true;
                    self.record(
                        field,
                        "nuclei_tuning",
                        elapsed,
                        vec!["runtime limit exceeded during nuclei tuning".into()],
                    );
                    continue;
                }
                let reference = field.reference.as_ref().ok_or("reference labels missing")?;
                sum += instance_f1(&as_u64(&labels.labels), &reference.nuclei, 0.5);
                primaries.push(labels);
                self.record(field, "nuclei_tuning", elapsed, Vec::new());
            }
            if slow || primaries.is_empty() {
                continue;
            }
            if best_nuclei.as_ref().is_none_or(|(old, _, _)| sum > *old) {
                best_nuclei = Some((sum, parameters, primaries));
            }
        }
        let Some((_, nuclear, primaries)) = best_nuclei else {
            return Ok(None);
        };
        // Compare the other cell methods at the seed's own settings first.
        let base_method = match self.seed.and_then(|seed| seed.secondary.get("method")) {
            Some(Setting::Text(method)) => method.as_str(),
            _ => "propagation",
        };
        let other_methods: Vec<String> = match space.get("cells_method") {
            Some(super::ParameterRange::Choices(choices)) => choices
                .iter()
                .filter_map(|choice| match choice {
                    super::Choice::Text(method) if method != base_method => Some(method.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        for index in 0..trials {
            let mut parameters = nuclear.clone();
            if index != 0 {
                parameters.extend(if let Some(method) = other_methods.get(index - 1) {
                    cell_method(method)
                } else {
                    draw(&space, seed, index)?
                });
            }
            let mean = self.evaluate(self.tuning, &parameters, Some(&primaries), "cells_tuning")?;
            if mean.count > 0 && !mean.failed {
                let scores = mean.reference();
                choose(
                    &mut best,
                    ClassicalTrial {
                        pipeline_name: self.name,
                        parameters,
                        score: scores.cells_dice,
                        reference_scores: Some(scores),
                    },
                );
            }
        }
        Ok(best)
    }
}

#[derive(Default)]
struct Mean {
    nuclei: f64,
    cells: f64,
    count: usize,
    /// Some field failed this candidate.
    failed: bool,
}

impl Mean {
    fn heuristic(&self) -> f64 {
        let n = self.count as f64;
        self.nuclei / n * (1.0 - (0.5 - self.cells / n).abs())
    }

    fn reference(&self) -> ReferenceScores {
        let n = self.count as f64;
        ReferenceScores {
            nuclei_f1: self.nuclei / n,
            cells_dice: self.cells / n,
        }
    }
}

fn rank(trial: &ClassicalTrial) -> (f64, f64) {
    (
        trial
            .reference_scores
            .as_ref()
            .map_or(0.0, |scores| scores.nuclei_f1),
        trial.score,
    )
}

fn choose(best: &mut Option<ClassicalTrial>, candidate: ClassicalTrial) {
    if best
        .as_ref()
        .is_none_or(|previous| rank(&candidate) > rank(previous))
    {
        *best = Some(candidate);
    }
}

/// Run Stage 0, estimate the diameter on tuning fields alone, then screen,
/// tune, and apply the best classical pipeline. Selection does not use
/// held-out fields. The first candidate wins ties.
pub fn auto_classical(request: &AutoClassicalRequest) -> Result<AutoClassicalResult, String> {
    auto_with_models(request, &PretrainedModels::new())
}

/// Run the portable AutoSegment workflow. Pretrained candidates need the
/// caller's model bytes in `models`; each byte string is checked against its pin.
pub fn auto_with_models(
    request: &AutoClassicalRequest,
    models: &PretrainedModels<'_>,
) -> Result<AutoClassicalResult, String> {
    let policy = request.policy()?;
    let seed_pipeline = request.seeded()?;
    let names = request
        .channels
        .as_ref()
        .map_or(("nuclei", "cells"), |names| {
            (names.nuclei.as_str(), names.cells.as_str())
        });
    let accepted = gate_fields(&request.fields, Some(&request.quality), names)?;
    let (tuning, held_out) = split_fields(accepted.fields);
    let mut result = AutoClassicalResult {
        status: "review_required",
        selected_pipeline_name: None,
        selected_parameters: None,
        configuration: None,
        tuning_ids: tuning.iter().map(|f| f.id.clone()).collect(),
        held_out_ids: held_out.iter().map(|f| f.id.clone()).collect(),
        stage0: accepted.reports.unwrap_or_default(),
        size: AutoSizeEvidence::off(),
        candidates: Vec::new(),
        evaluations: Vec::new(),
        outcomes: BTreeMap::new(),
        reference_scores: BTreeMap::new(),
    };
    if tuning.is_empty() || tuning.len() + held_out.len() < request.quality.minimum_accepted {
        return Ok(result);
    }
    let fields: Vec<_> = tuning.iter().chain(&held_out).copied().collect();
    validate_field_inputs(&fields)?;
    if fields.iter().any(|f| f.typical_diameter_px.is_some()) {
        return Err("auto_classical estimates a diameter; use typical_diameter_um with pixel_size_um to set one explicitly".into());
    }
    result.size = resolve_size(request, &tuning, &held_out)?;
    if policy.nuclei_size_range_px.is_some() && result.size.typical_diameter_px.is_empty() {
        return Err(
            "nuclei_size_range_px requires an estimated or supplied typical diameter".into(),
        );
    }
    let reference = tuning[0].reference.is_some();
    let seed = request.seed.integer();
    for &name in &request.pipelines {
        let mut fit = Fit {
            models,
            seed: seed_pipeline.as_ref(),
            labels: HashMap::new(),
            name,
            tuning: &tuning,
            size: &result.size,
            policy,
            reference,
            max_seconds: request.max_field_seconds,
            rows: &mut result.evaluations,
        };
        if let Some(trial) = fit.tune(request.trials, &seed)? {
            if let Some(previous) = result
                .candidates
                .iter_mut()
                .find(|t| t.pipeline_name == name)
            {
                *previous = trial;
            } else {
                result.candidates.push(trial);
            }
        }
    }
    let Some(best) = result
        .candidates
        .iter()
        .reduce(|a, b| if rank(b) > rank(a) { b } else { a })
    else {
        return Ok(result);
    };
    let mut fit = Fit {
        models,
        seed: seed_pipeline.as_ref(),
        labels: HashMap::new(),
        name: best.pipeline_name,
        tuning: &tuning,
        size: &result.size,
        policy,
        reference,
        max_seconds: request.max_field_seconds,
        rows: &mut result.evaluations,
    };
    if let Some(scores) = &best.reference_scores {
        result.reference_scores.insert("tuning", *scores);
    }
    if !held_out.is_empty() {
        let validation = fit.evaluate(&held_out, &best.parameters, None, "held_out")?;
        if validation.count == 0 {
            return Ok(result);
        }
        if reference {
            result
                .reference_scores
                .insert("held_out", validation.reference());
        }
    }
    result.status = if request.review_mode == ReviewMode::Required {
        "awaiting_approval"
    } else {
        "selected"
    };
    result.selected_pipeline_name = Some(best.pipeline_name);
    result.selected_parameters = Some(best.parameters.clone());
    result.configuration = Some(ClassicalConfiguration {
        pipeline_name: best.pipeline_name,
        parameters: best.parameters.clone(),
        object_policy: policy,
        typical_diameter_um: result.size.typical_diameter_um,
        pooled_diameter_px: result.size.pooled_diameter_px,
        pixel_size_um: result.size.pixel_size_um.clone(),
        cppipe: request.cppipe.clone(),
    });
    for field in fields {
        result.outcomes.insert(
            field.id.clone(),
            apply(
                field,
                best.pipeline_name,
                &best.parameters,
                policy,
                result.size.diameter(field),
                models,
                seed_pipeline.as_ref(),
            )?,
        );
    }
    Ok(result)
}

#[cfg(feature = "pipeline")]
pub fn auto_classical_json(request: &str) -> Result<String, String> {
    auto_json_with_models(request, &PretrainedModels::new())
}

#[cfg(feature = "pipeline")]
pub fn auto_json_with_models(
    request: &str,
    models: &PretrainedModels<'_>,
) -> Result<String, String> {
    let request = serde_json::from_str(request).map_err(|err| err.to_string())?;
    serde_json::to_string(&auto_with_models(&request, models)?).map_err(|err| err.to_string())
}
