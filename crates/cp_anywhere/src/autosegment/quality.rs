//! The Stage 0 image-quality gate, before object segmentation.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::image_quality::{measure, Options};
use crate::segmentation::{evaluate_thresholds, IdentifyPrimaryObjectsConfig};

/// A channel's original values, widened to f64 without normalizing first.
#[derive(Debug)]
pub struct QualityChannel<'a> {
    pub name: &'a str,
    pub shape: [usize; 2],
    pub pixels: &'a [f64],
    pub float32: bool,
    /// Used only for the segmentation threshold. Use 1 for floating-point input.
    pub threshold_divisor: f64,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct QualityProfile {
    pub blur_scale: usize,
    pub flag: QualityFlag,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct QualityFlag {
    pub name: String,
    pub all: bool,
    pub skip: bool,
    pub criteria: Vec<QualityCriterion>,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct QualityCriterion {
    pub measurement: String,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    /// The pipeline runner's `FlagImage` criterion carries more fields
    /// (its source, object, and rules settings). The quality gate only
    /// thresholds image columns, so the extras are accepted and ignored;
    /// criteria with a non-image source are skipped by the caller.
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub source: Option<String>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub object_name: Option<String>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub rules_directory: Option<String>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub rules_file: Option<String>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub rules_classes: Vec<u32>,
    #[cfg_attr(feature = "pipeline", serde(default))]
    pub allow_fuzzy: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Serialize),
    serde(rename_all = "lowercase")
)]
pub enum QualityStatus {
    Pass,
    Review,
    Fail,
}

impl QualityStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Review => "review",
            Self::Fail => "fail",
        }
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct QualityReason {
    pub kind: &'static str,
    pub detail: String,
}

#[derive(Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize))]
pub struct QualityReport {
    pub status: QualityStatus,
    pub metrics: BTreeMap<String, f64>,
    pub criteria_failed: BTreeMap<String, bool>,
    pub reasons: Vec<QualityReason>,
}

pub(super) fn name_repr(name: &str) -> String {
    if name
        .chars()
        .any(|c| matches!(c, '\'' | '\\') || c.is_control())
    {
        format!("{name:?}")
    } else {
        format!("'{name}'")
    }
}

fn structural(detail: String) -> QualityReason {
    QualityReason {
        kind: "structural",
        detail,
    }
}

fn structural_reasons(channels: &[QualityChannel<'_>]) -> Vec<QualityReason> {
    if channels.is_empty() {
        return vec![structural("no channels supplied".into())];
    }
    let mut shape: Option<[usize; 2]> = None;
    let mut reasons = Vec::new();
    for channel in channels {
        let name = name_repr(channel.name);
        let [rows, cols] = channel.shape;
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(channel.pixels.len()) {
            reasons.push(structural(format!(
                "channel {name} must be a nonempty 2D array"
            )));
        } else if channel.pixels.iter().any(|value| !value.is_finite()) {
            reasons.push(structural(format!("channel {name} has non-finite pixels")));
        } else if let Some([r, c]) = shape {
            if channel.shape != [r, c] {
                reasons.push(structural(format!(
                    "channel {name} shape ({rows}, {cols}) does not match ({r}, {c})"
                )));
            }
        } else {
            shape = Some(channel.shape);
        }
    }
    reasons
}

fn median(sorted: &[f64]) -> f64 {
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

/// [`median`] of unsorted finite values, without sorting them all.
fn median_by_selection(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len() % 2 == 0;
    let (lower, &mut upper, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        let below = lower
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(upper);
        (below + upper) / 2.0
    } else {
        upper
    }
}

fn quantile(sorted: &[f64], quantile: f64) -> f64 {
    let index = (sorted.len() - 1) as f64 * quantile;
    let lo = sorted[index.floor() as usize];
    let hi = sorted[index.ceil() as usize];
    let fraction = index.fract();
    let delta = hi - lo;
    if fraction < 0.5 {
        lo + delta * fraction
    } else {
        hi - delta * (1.0 - fraction)
    }
}

fn intensity_metrics(channel: &QualityChannel<'_>, metrics: &mut BTreeMap<String, f64>) {
    let mut sorted = channel.pixels.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let center = median(&sorted);
    let low = quantile(&sorted, 0.01);
    let high = quantile(&sorted, 0.99);
    for value in &mut sorted {
        *value = (*value - center).abs();
    }
    // Only the middle of the deviations is read, so select it instead of
    // sorting them all again.
    let mad = median_by_selection(&mut sorted);
    let span = if high > low { high - low } else { 1.0 };
    let near_zero = channel
        .pixels
        .iter()
        .filter(|&&p| p - low <= 0.01 * span)
        .count() as f64
        / channel.pixels.len() as f64;
    for (key, value) in [
        ("Median", center),
        ("MAD", mad),
        ("P01", low),
        ("P99", high),
        ("Background", low),
        ("FractionNearZero", near_zero),
    ] {
        metrics.insert(format!("Intensity_{key}_{}", channel.name), value);
    }
}

fn foreground_fraction(channel: &QualityChannel<'_>) -> Result<f64, String> {
    let divisor = channel.threshold_divisor;
    if !divisor.is_finite() || divisor <= 0.0 {
        return Err("threshold_divisor must be finite and positive".into());
    }
    let pixels = if divisor == 1.0 {
        Cow::Borrowed(channel.pixels)
    } else {
        Cow::Owned(
            channel
                .pixels
                .iter()
                .map(|&value| value / divisor)
                .collect(),
        )
    };
    let [rows, cols] = channel.shape;
    let config = IdentifyPrimaryObjectsConfig {
        threshold_range: if divisor == 1.0 {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (0.0, 1.0)
        },
        ..IdentifyPrimaryObjectsConfig::default()
    };
    let evaluations = evaluate_thresholds(&pixels, None, None, rows, cols, &[config])?;
    Ok(evaluations[0].pre_declump_foreground_fraction)
}

fn evaluate_flag(
    flag: &QualityFlag,
    metrics: &BTreeMap<String, f64>,
) -> Result<bool, QualityReason> {
    let mut failed = flag.all;
    for criterion in &flag.criteria {
        let value = metrics
            .get(&criterion.measurement)
            .ok_or_else(|| QualityReason {
                kind: "uncalibrated",
                detail: format!(
                    "FlagImage needs a prior image measurement {}",
                    name_repr(&criterion.measurement)
                ),
            })?;
        let outside = criterion.minimum.is_some_and(|min| *value < min)
            || criterion.maximum.is_some_and(|max| *value > max);
        failed = if flag.all {
            failed && outside
        } else {
            failed || outside
        };
    }
    Ok(failed)
}

/// Measure an aligned set of channels and apply a caller-calibrated profile.
/// Structural input failures take precedence. Missing calibrated measurements
/// yield review, even if a measurable channel would otherwise fail the gate.
pub fn assess_quality(
    channels: &[QualityChannel<'_>],
    profile: &QualityProfile,
) -> Result<QualityReport, String> {
    let mut report = QualityReport {
        status: QualityStatus::Fail,
        metrics: BTreeMap::new(),
        criteria_failed: BTreeMap::new(),
        reasons: structural_reasons(channels),
    };
    if !report.reasons.is_empty() {
        return Ok(report);
    }
    for channel in channels {
        let scales = [profile.blur_scale];
        report.metrics.extend(measure(
            &channel.shape,
            channel.pixels,
            None,
            channel.name,
            Options {
                blur_scales: if profile.blur_scale == 0 {
                    &[]
                } else {
                    &scales
                },
                saturation: true,
                float32: channel.float32,
                ..Options::default()
            },
        )?);
        intensity_metrics(channel, &mut report.metrics);
        let fraction = foreground_fraction(channel)?;
        report.metrics.insert(
            format!("Threshold_ForegroundFraction_{}", channel.name),
            fraction,
        );
        if fraction >= 1.0 {
            let name = name_repr(channel.name);
            report.reasons.push(structural(format!("channel {name}'s default Otsu threshold classifies every pixel as foreground (Threshold_ForegroundFraction == 1.0), leaving no background for classical segmentation to separate")));
        }
    }
    match evaluate_flag(&profile.flag, &report.metrics) {
        Ok(failed) => {
            let name = &profile.flag.name;
            report.criteria_failed.insert(name.clone(), failed);
            if failed {
                report.reasons.push(QualityReason {
                    kind: "calibrated",
                    detail: format!("{name} failed its configured bound"),
                });
            }
            if report.reasons.is_empty() {
                report.status = QualityStatus::Pass;
            }
        }
        Err(reason) => {
            report.status = QualityStatus::Review;
            report.reasons = vec![reason];
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `intensity_metrics` as the first version wrote it: two full sorts.
    fn sorted_intensity_metrics(pixels: &[f64]) -> [f64; 3] {
        let mut sorted = pixels.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let center = median(&sorted);
        for value in &mut sorted {
            *value = (*value - center).abs();
        }
        sorted.sort_unstable_by(f64::total_cmp);
        [center, median(&sorted), quantile(&sorted, 0.5)]
    }

    #[test]
    fn the_mad_by_selection_is_the_mad_by_sorting() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as f64
        };
        for n in [1, 2, 3, 4, 7, 8, 100, 101, 999, 1000] {
            for levels in [2.0, 9.0, 65536.0] {
                let pixels: Vec<f64> = (0..n).map(|_| next() % levels / levels).collect();
                let channel = QualityChannel {
                    name: "X",
                    shape: [1, n],
                    pixels: &pixels,
                    float32: false,
                    threshold_divisor: 1.0,
                };
                let mut metrics = BTreeMap::new();
                intensity_metrics(&channel, &mut metrics);
                let [center, mad, _] = sorted_intensity_metrics(&pixels);
                assert_eq!(
                    metrics["Intensity_Median_X"].to_bits(),
                    center.to_bits(),
                    "median, {n} values, {levels} levels"
                );
                assert_eq!(
                    metrics["Intensity_MAD_X"].to_bits(),
                    mad.to_bits(),
                    "MAD, {n} values, {levels} levels"
                );
            }
        }
    }
}
