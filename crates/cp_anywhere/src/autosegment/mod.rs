//! Shared AutoSegment quality gate, candidate sampling, and classical search.
//!
//! [`sample_parameters`] preserves Python `auto()`'s integer seed stream.
//! The lower-level nuclei-only [`select_best`] helper uses its own
//! [`SplitMix64`] stream and is not equivalent to `auto()`.

use std::collections::HashMap;

#[cfg(feature = "pipeline")]
pub mod cell_compare;
mod classical;
#[cfg(feature = "pipeline")]
pub mod config_json;
pub mod cppipe_seed;
#[cfg(feature = "pipeline")]
pub mod documents;
pub mod ladder;
#[cfg(feature = "pipeline")]
pub mod plan;
pub mod pretrained;
mod quality;
mod replay;
#[cfg(feature = "pipeline")]
pub mod review;
mod sampling;
mod search;
mod workflow;
pub use classical::{ObjectPolicy, Parameters, PipelineName};
pub use pretrained::{PretrainedModels, PretrainedName};
pub use quality::{
    assess_quality, QualityChannel, QualityCriterion, QualityFlag, QualityProfile, QualityReason,
    QualityReport, QualityStatus,
};
pub use replay::{
    apply_classical, apply_with_models, ApplyClassicalRequest, ClassicalConfiguration,
};
#[cfg(feature = "pipeline")]
pub use replay::{apply_classical_json, apply_json_with_models, export_cppipe_json};
#[cfg(feature = "pipeline")]
pub use sampling::sample_parameters_json;
pub use sampling::{sample_parameters, Choice, ParameterRange, ParameterValue};
pub use search::{
    search, CellCandidate, CompartmentStats, Evaluation, ExtraChannel, Field, Outcome,
    PixelEncoding, Reference, ReferenceEvidence, ReferenceScores, SearchQuality, SearchRequest,
    SearchResult, Selection,
};
pub use workflow::{
    auto_classical, auto_with_models, AutoClassicalRequest, AutoClassicalResult, AutoEvaluation,
    AutoSeed, AutoSizeEvidence, ClassicalTrial, ObjectSize, PixelSizes, ReviewMode,
};
#[cfg(feature = "pipeline")]
pub use workflow::{auto_classical_json, auto_json_with_models};

/// Run the same classical candidate search used by the Python and WASM bindings.
#[cfg(feature = "pipeline")]
pub fn search_json(request: &str) -> Result<String, String> {
    let request = serde_json::from_str(request).map_err(|err| err.to_string())?;
    serde_json::to_string(&search(&request)?).map_err(|err| err.to_string())
}

/// Size-aware ratios mirroring `autosegment._FRAGMENT_RATIO` and friends.
pub const FRAGMENT_RATIO: f64 = 0.5;
pub const MERGED_RATIO: f64 = 2.0;
pub const PLAUSIBLE_LOW_RATIO: f64 = 0.6;
pub const PLAUSIBLE_HIGH_RATIO: f64 = 2.0;

/// One sampled classical candidate: numeric and categorical settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub numeric: Vec<f64>,
    pub categorical: Vec<Categorical>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Categorical {
    Text(u16),
    Flag(bool),
}

/// The classical search space, mixed numeric/categorical, as it lives in
/// Python: `(low, high)` numeric ranges and `(...)` categorical choices,
/// in sorted key order. The sampler yields per-key values from one
/// deterministic stream given the base seed.
#[derive(Debug, Default, PartialEq)]
pub struct Space {
    keys: Vec<(String, SpaceValue)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpaceValue {
    Range(f64, f64),
    Choices(Vec<Categorical>),
}

impl Space {
    /// Build a space from (key, value) pairs; keys are sorted so Python
    /// and Rust always sample in one defined order.
    pub fn new(mut keys: Vec<(String, SpaceValue)>) -> Self {
        keys.sort_by(|a, b| a.0.cmp(&b.0));
        Self { keys }
    }

    pub fn get(&self, name: &str) -> Option<&SpaceValue> {
        self.keys
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    }
}

/// Splitmix64, the documented selector stream: one `f64` per call,
/// uniform on [0, 1) via 53 bits. Identical on every platform.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn sample(&mut self, space: &Space) -> Sample {
        let mut numeric = Vec::new();
        let mut categorical = Vec::new();
        for (_, value) in &space.keys {
            match value {
                SpaceValue::Range(low, high) => {
                    let unit = self.next_f64();
                    numeric.push(low + (high - low) * unit);
                }
                SpaceValue::Choices(choices) => {
                    let index = (self.next_f64() * choices.len() as f64) as usize;
                    categorical.push(choices[index.min(choices.len() - 1)]);
                }
            }
        }
        Sample {
            numeric,
            categorical,
        }
    }
}

/// Count plausible objects, discounted by the fraction that are plausible.
pub fn size_aware_score(labels: &[u32], typical_diameter_px: f64) -> f64 {
    let areas = label_areas(labels);
    if areas.is_empty() {
        return 0.0;
    }
    let band =
        PLAUSIBLE_LOW_RATIO * typical_diameter_px..=PLAUSIBLE_HIGH_RATIO * typical_diameter_px;
    let plausible = areas
        .values()
        .filter(|&&area| band.contains(&equivalent_diameter(area as f64)))
        .count() as f64;
    plausible * plausible / areas.len() as f64
}

/// Hard-constraint check on the median-object/typical-size ratio: the
/// port of the fragments and merged rules (returns failure reasons).
pub fn size_hard_constraints(
    median_diameter_px: f64,
    typical_diameter_px: f64,
) -> Vec<&'static str> {
    let ratio = median_diameter_px / typical_diameter_px;
    let mut failures = Vec::new();
    if ratio < FRAGMENT_RATIO {
        failures.push("nuclei look like fragments");
    } else if ratio > MERGED_RATIO {
        failures.push("nuclei look merged");
    }
    failures
}

fn label_areas(labels: &[u32]) -> HashMap<u32, u64> {
    let mut areas: HashMap<u32, u64> = HashMap::new();
    for &label in labels {
        if label != 0 {
            *areas.entry(label).or_insert(0) += 1;
        }
    }
    areas
}

fn equivalent_diameter(area: f64) -> f64 {
    2.0 * (area / std::f64::consts::PI).sqrt()
}

/// Median equivalent diameter in pixels over the distinct nonzero labels
/// (all labels count, border-touching included), or `None` when empty.
pub fn median_diameter_px(labels: &[u32]) -> Option<f64> {
    // Duplicate areas are separate objects: keep multiplicities.
    let mut list: Vec<u64> = label_areas(labels).into_values().collect();
    list.sort_unstable();
    let middle = list.len() / 2;
    let median = if list.is_empty() {
        return None;
    } else if list.len() % 2 == 0 {
        (list[middle - 1] + list[middle]) as f64 / 2.0
    } else {
        list[middle] as f64
    };
    Some(equivalent_diameter(median))
}

/// Serialize a `Sample` as JSON: `{"numeric": [...], "categorical":
/// [{"text": n} or {"flag": bool}]}`. Interpret categorical codes using
/// the space that produced the sample.
#[cfg(feature = "pipeline")]
pub fn sample_to_json(sample: &Sample) -> String {
    let categorical: Vec<_> = sample
        .categorical
        .iter()
        .map(|choice| match choice {
            Categorical::Text(index) => serde_json::json!({ "text": index }),
            Categorical::Flag(flag) => serde_json::json!({ "flag": flag }),
        })
        .collect();
    serde_json::json!({"numeric": sample.numeric, "categorical": categorical}).to_string()
}

/// The full classical nuclei search space: the same keys, orders, and
/// ranges Python's `CLASSICAL_PARAMETER_SPACE` and sized variant cover,
/// expressed over `ConfigParams` field names. Categorical method values
/// are textual (threshold methods, unclump/watershed choices), numeric
/// settings are (low, high) ranges.
pub fn classical_space(diameter_known: bool) -> Space {
    let mut keys = vec![
        (
            "cells_log_transform".to_string(),
            SpaceValue::Choices(vec![Categorical::Flag(false), Categorical::Flag(true)]),
        ),
        (
            "nuclei_unclump_method".to_string(),
            SpaceValue::Choices(vec![Categorical::Text(1), Categorical::Text(2)]),
        ),
        (
            "nuclei_watershed_method".to_string(),
            SpaceValue::Choices(vec![Categorical::Text(1), Categorical::Text(2)]),
        ),
        (
            "nuclei_threshold_correction_factor".to_string(),
            SpaceValue::Range(0.7, 1.6),
        ),
        (
            "nuclei_threshold_range_min".to_string(),
            SpaceValue::Range(0.0, 0.05),
        ),
        (
            "nuclei_threshold".to_string(),
            SpaceValue::Choices(vec![
                Categorical::Text(0),
                Categorical::Text(1),
                Categorical::Text(2),
            ]),
        ),
    ];
    if diameter_known {
        keys.push((
            "nuclei_diameter_scale".to_string(),
            SpaceValue::Range(0.7, 1.6),
        ));
    } else {
        keys.push((
            "nuclei_min_diameter".to_string(),
            SpaceValue::Range(4.0, 16.0),
        ));
    }
    Space::new(keys)
}

/// Apply one sampled (key, value) pair onto `ConfigParams` by name.
/// Categorical method indices resolve through the space's own choices in
/// `classical_space` order: 0/1/2 = otsu/robust_background/li, and
/// 1/2 = intensity/shape (index 0 would be the "none" default).
pub fn apply_sample(
    params: &mut crate::segmentation::ConfigParams,
    space: &Space,
    sample: &Sample,
    typical_diameter_px: Option<f64>,
) -> Result<(), String> {
    let mut numeric_position = 0usize;
    let mut categorical_position = 0usize;
    for (key, value) in space.keys.iter() {
        match value {
            SpaceValue::Choices(_) => {
                let categorical = sample
                    .categorical
                    .get(categorical_position)
                    .ok_or_else(|| format!("sample is missing the categorical value for {key}"))?;
                categorical_position += 1;
                match (key.as_str(), categorical) {
                    ("nuclei_threshold", Categorical::Text(0)) => {
                        params.threshold_method = "otsu".to_string();
                    }
                    ("nuclei_threshold", Categorical::Text(1)) => {
                        params.threshold_method = "robust_background".to_string();
                    }
                    ("nuclei_threshold", Categorical::Text(2)) => {
                        params.threshold_method = "li".to_string();
                    }
                    ("nuclei_unclump_method", Categorical::Text(1)) => {
                        params.unclump_method = Some("intensity".to_string());
                    }
                    ("nuclei_unclump_method", Categorical::Text(2)) => {
                        params.unclump_method = Some("shape".to_string());
                    }
                    ("nuclei_watershed_method", Categorical::Text(1)) => {
                        params.watershed_method = Some("intensity".to_string());
                    }
                    ("nuclei_watershed_method", Categorical::Text(2)) => {
                        params.watershed_method = Some("shape".to_string());
                    }
                    ("cells_log_transform", Categorical::Flag(_)) => {}
                    (other, _) => {
                        // Keep the sampled value ordering intact before failing.
                        let _ = numeric_position;
                        return Err(format!("unmapped categorical key {other}"));
                    }
                }
            }
            SpaceValue::Range(_, _) => {
                let numeric = sample
                    .numeric
                    .get(numeric_position)
                    .copied()
                    .ok_or_else(|| format!("sample is missing the numeric value for {key}"))?;
                numeric_position += 1;
                match key.as_str() {
                    "nuclei_min_diameter" => params.min_diameter = numeric,
                    "nuclei_threshold_correction_factor" => {
                        params.threshold_correction_factor = numeric;
                    }
                    "nuclei_threshold_range_min" => params.threshold_range = (numeric, 1.0),
                    "nuclei_diameter_scale" => {
                        params.size_auto = true;
                        params.typical_diameter_px =
                            Some(typical_diameter_px.unwrap_or_default() * numeric);
                    }
                    "smoothing_filter_size" => params.smoothing_filter_size = Some(numeric),
                    other => {
                        return Err(format!("unmapped numeric key {other}"));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Score and hard-constraint outcome of one sampled candidate.
#[derive(Clone, Debug)]
pub struct CandidateOutcome {
    pub score: f64,
    pub labels: Vec<u32>,
    pub object_count: usize,
    pub median_diameter_px: Option<f64>,
    pub failures: Vec<&'static str>,
}

/// One candidate = the default `ConfigParams` with the given sampling
/// overrides; runs the native primary-object engine and scores the result
/// against the typical nucleus diameter.
pub fn evaluate_candidate(
    pixels: &[f64],
    rows: usize,
    cols: usize,
    params: &crate::segmentation::ConfigParams,
    typical_diameter_px: Option<f64>,
) -> Result<CandidateOutcome, String> {
    let config = crate::segmentation::build_config(params)?;
    let result =
        crate::segmentation::identify_primary_objects(pixels, None, None, rows, cols, &config)?;
    let median = median_diameter_px(&result.labels);
    let count = result.object_count as usize;
    let mut failures: Vec<&'static str> = Vec::new();
    if count == 0 {
        failures.push("no nuclei detected");
    }
    if result.pre_declump_foreground_fraction >= 1.0 {
        failures.push("nuclei threshold left no background");
    }
    if let (Some(median), Some(typical)) = (median, typical_diameter_px) {
        failures.extend(size_hard_constraints(median, typical));
    }
    let score = typical_diameter_px.map_or(count as f64, |typical| {
        size_aware_score(&result.labels, typical)
    });
    Ok(CandidateOutcome {
        score,
        labels: result.labels,
        object_count: count,
        median_diameter_px: median,
        failures,
    })
}

/// Sample `trials` candidates from `space` and return the first one whose
/// outcome passes every hard constraint, or `None` when all fail.
pub fn select_best(
    pixels: &[f64],
    rows: usize,
    cols: usize,
    space: &Space,
    seed: u64,
    trials: usize,
    typical_diameter_px: Option<f64>,
) -> Result<Option<(Sample, CandidateOutcome)>, String> {
    let mut rng = SplitMix64::new(seed);
    for _ in 0..trials {
        let sample = rng.sample(space);
        let mut params = crate::segmentation::ConfigParams::default();
        apply_sample(&mut params, space, &sample, typical_diameter_px)?;
        let outcome = evaluate_candidate(pixels, rows, cols, &params, typical_diameter_px)?;
        if outcome.failures.is_empty() {
            return Ok(Some((sample, outcome)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    #[test]
    fn median_diameter_uses_the_median_label_area() {
        // Labels: 1 -> 7 px, 2 -> 28 px (4x7), 3 -> 28 px.
        let labels = [1u32; 7]
            .iter()
            .chain(&[2u32; 28])
            .chain(&[3u32; 28])
            .copied()
            .collect::<Vec<_>>();
        let median = median_diameter_px(&labels).unwrap();
        let expected = 2.0 * (28.0f64 / std::f64::consts::PI).sqrt();
        assert!((median - expected).abs() < 1e-12);
        assert!(median_diameter_px(&[0, 0]).is_none());
    }

    #[test]
    fn evaluate_candidate_scores_one_bright_disc() {
        let rows = 24usize;
        let cols = 24usize;
        let mut pixels = vec![0.1f64; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let radius = (((row as f64 - 10.0).powi(2)) + ((col as f64 - 10.0).powi(2))).sqrt();
                if radius < 6.0 {
                    pixels[row * cols + col] = 0.9;
                }
            }
        }
        let params = crate::segmentation::ConfigParams::default();
        let outcome = evaluate_candidate(&pixels, rows, cols, &params, Some(12.0)).unwrap();
        assert!(outcome.object_count >= 1, "{outcome:?}");
        assert!(outcome.failures.is_empty(), "{outcome:?}");
        assert!(outcome.score > 0.0, "{outcome:?}");
    }

    #[test]
    fn select_best_returns_a_passing_candidate_or_none() {
        let space = Space::new(vec![(
            "smoothing_filter_size".to_string(),
            SpaceValue::Range(0.0, 4.0),
        )]);
        let rows = 24usize;
        let cols = 24usize;
        let mut pixels = vec![0.1f64; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let radius = (((row as f64 - 10.0).powi(2)) + ((col as f64 - 10.0).powi(2))).sqrt();
                if radius < 6.0 {
                    pixels[row * cols + col] = 0.9;
                }
            }
        }
        let (_, outcome) = select_best(&pixels, rows, cols, &space, 3, 3, Some(12.0))
            .unwrap()
            .unwrap();
        assert!(outcome.object_count >= 1);
        // An impossible constraint (typical 60 px in a 24 px image) fails all.
        let none = select_best(&pixels, rows, cols, &space, 3, 2, Some(60.0)).unwrap();
        assert!(none.is_none());
    }

    #[test]
    fn mapping_applies_the_sampled_classical_keys() {
        let space = classical_space(false);
        let sample = SplitMix64::new(2).sample(&space);
        let mut params = crate::segmentation::ConfigParams::default();
        apply_sample(&mut params, &space, &sample, Some(12.0)).unwrap();
        assert!(4.0 <= params.min_diameter && params.min_diameter <= 16.0);
        assert!(
            params.threshold_method == "otsu"
                || params.threshold_method == "robust_background"
                || params.threshold_method == "li"
        );
        assert!(params.unclump_method.is_some());
        assert!(params.watershed_method.is_some());
    }

    #[test]
    fn orphanage_select_best_rejects_when_all_fail() {
        let space = classical_space(false);
        let pixels = vec![0.05f64; 24 * 24]; // one flat background
        let selection = select_best(&pixels, 24, 24, &space, 5, 4, Some(14.0)).unwrap();
        assert!(selection.is_none(), "flat field must fail every candidate");
    }

    #[cfg(feature = "pipeline")]
    #[test]
    fn sample_json_carries_both_kinds_of_choices() {
        let space = Space::new(vec![
            (
                "cells_method".to_string(),
                SpaceValue::Choices(vec![Categorical::Text(0), Categorical::Flag(true)]),
            ),
            (
                "nuclei_min_diameter".to_string(),
                SpaceValue::Range(4.0, 16.0),
            ),
        ]);
        let sample = SplitMix64::new(0).sample(&space);
        let json = sample_to_json(&sample);
        let decoded: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded["numeric"], serde_json::json!(sample.numeric));
        assert_eq!(decoded["categorical"], serde_json::json!([{"flag": true}]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space_fixture() -> Space {
        Space::new(vec![
            (
                "cells_method".to_string(),
                SpaceValue::Choices(vec![
                    Categorical::Text(0),
                    Categorical::Text(1),
                    Categorical::Text(2),
                    Categorical::Text(3),
                ]),
            ),
            (
                "nuclei_min_diameter".to_string(),
                SpaceValue::Range(4.0, 16.0),
            ),
        ])
    }

    #[test]
    fn splitmix64_is_a_pinned_regression_sequence() {
        // Values computed from the reference constants (seed 0, first three
        // 53-bit doubles); they pin the stream against future drift.
        let mut rng = SplitMix64::new(0);
        let expected = [0.883_311, 0.431_528, 0.026_434];
        for value in expected {
            assert!((rng.next_f64() - value).abs() < 1e-6, "seed 0 sequence");
        }
    }

    #[test]
    fn sampling_is_deterministic_and_covers_all_choices() {
        let space = space_fixture();
        let mut seen_text = std::collections::BTreeSet::new();
        let mut firsts = Vec::new();
        for seed in 0..24u64 {
            let sample = SplitMix64::new(seed).sample(&space);
            firsts.push(sample.clone());
            assert_eq!(sample.numeric.len(), 1);
            seen_text.insert(sample.categorical[0]);
        }
        assert_eq!(seen_text.len(), 4, "every categorical choice should occur");
        assert!(firsts.windows(2).any(|pair| pair[0] != pair[1]));
    }

    #[test]
    fn numeric_sampling_stays_inside_the_range() {
        let space = Space::new(vec![(
            "nuclei_min_diameter".to_string(),
            SpaceValue::Range(4.0, 16.0),
        )]);
        for seed in 0..200u64 {
            let sample = SplitMix64::new(seed).sample(&space);
            assert!(
                4.0 <= sample.numeric[0] && sample.numeric[0] < 16.0,
                "seed {seed} -> {:?}",
                sample.numeric
            );
        }
    }

    #[test]
    fn score_prefers_plausible_sized_objects() {
        let clean = [[1; 20], [2; 20]].concat();
        let mut fragments = clean.clone();
        fragments.extend([3, 4]);
        assert_eq!(size_aware_score(&clean, 5.0), 2.0);
        assert_eq!(size_aware_score(&fragments, 5.0), 1.0);
        assert_eq!(size_aware_score(&[0], 5.0), 0.0);
    }

    #[test]
    fn hard_constraints_fail_fragments_and_merges() {
        assert!(size_hard_constraints(36.0, 30.0).is_empty());
        assert_eq!(
            size_hard_constraints(12.0, 30.0),
            ["nuclei look like fragments"]
        );
        assert_eq!(size_hard_constraints(70.0, 30.0), ["nuclei look merged"]);
    }
}
