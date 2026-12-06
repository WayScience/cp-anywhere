//! Intensity scaling and structured diagnostics for `identify_primary_objects`.
//!
//! CellProfiler's `Threshold` module hard-bounds `threshold_range` to
//! `[0, 1]` and assumes images were already rescaled (its image loader
//! divides integer pixels by the dtype maximum). Raw microscope counts fed
//! straight into the core therefore clamp the threshold to the range
//! maximum, call every pixel foreground, and then declumping shreds the one
//! blob -- with no error anywhere. This module makes that visible
//! ([`SegmentationWarning`]) and gives callers an explicit, opt-in way to
//! fix it ([`IntensityScale`]). Defaults never change CellProfiler-compatible
//! behavior: scaling is off, and warnings never affect labels.

use std::borrow::Cow;

use super::declump::{MaximaSuppression, Smoothing, UnclumpMethod, WatershedMethod};
use super::{IdentifyPrimaryObjectsConfig, ThresholdMethod, ThresholdScope};

/// How `identify_primary_objects` rescales pixels before thresholding.
/// Opt-in; [`IntensityScale::None`] is the CellProfiler-compatible default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum IntensityScale {
    /// Use pixels exactly as given.
    #[default]
    None,
    /// Divide every pixel by this value -- the dtype maximum
    /// (`255`, `65535`, ...) reproduces CellProfiler's image loader. Not
    /// clipped, exactly like the loader.
    Divisor(f64),
    /// Map the `low`-th to the `high`-th percentile of the masked, finite
    /// pixels linearly onto `[0, 1]` and clip. A flat field (`high <= low`)
    /// maps pixels above `low` to 1 and the rest to 0.
    Percentile { low: f64, high: f64 },
}

/// A non-fatal observation about the input or the result. Warnings are
/// diagnostic only: they never change labels, thresholds, or counts.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentationWarning {
    /// Stable machine-readable identifier (see the `CODE_*` constants).
    pub code: &'static str,
    /// Plain-language explanation including what to do about it.
    pub message: String,
    /// The number the warning is about; its meaning depends on `code`.
    pub value: f64,
}

pub const CODE_OUTSIDE_RANGE: &str = "pixels_outside_threshold_range";
pub const CODE_CLAMPED: &str = "threshold_clamped_to_range";
pub const CODE_NO_BACKGROUND: &str = "no_background_left";
pub const CODE_DECLUMP_NO_SIZE: &str = "declump_without_size";

/// Rescale `pixels` per `scale`, borrowing them untouched for
/// [`IntensityScale::None`].
pub(super) fn scaled_pixels<'a>(
    pixels: &'a [f64],
    mask: Option<&[bool]>,
    scale: IntensityScale,
) -> Result<Cow<'a, [f64]>, String> {
    match scale {
        IntensityScale::None => Ok(Cow::Borrowed(pixels)),
        IntensityScale::Divisor(divisor) => {
            if !(divisor.is_finite() && divisor > 0.0) {
                return Err("intensity divisor must be finite and positive".to_string());
            }
            Ok(Cow::Owned(pixels.iter().map(|&v| v / divisor).collect()))
        }
        IntensityScale::Percentile { low, high } => {
            if !(0.0..=100.0).contains(&low) || !(0.0..=100.0).contains(&high) || low > high {
                return Err(
                    "intensity percentiles must satisfy 0 <= low <= high <= 100".to_string()
                );
            }
            let finite: Vec<f64> = pixels
                .iter()
                .enumerate()
                .filter(|&(i, v)| v.is_finite() && mask.is_none_or(|m| m[i]))
                .map(|(_, &v)| v)
                .collect();
            if finite.is_empty() {
                return Ok(Cow::Borrowed(pixels));
            }
            let (low_value, high_value) = (percentile(&finite, low), percentile(&finite, high));
            let span = high_value - low_value;
            Ok(Cow::Owned(
                pixels
                    .iter()
                    .map(|&v| {
                        if span > 0.0 {
                            ((v - low_value) / span).clamp(0.0, 1.0)
                        } else if v > low_value {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            ))
        }
    }
}

/// `numpy.percentile`-style linear interpolation in O(n).
pub(crate) fn percentile(values: &[f64], percent: f64) -> f64 {
    let mut work = values.to_vec();
    let position = percent / 100.0 * (work.len() - 1) as f64;
    let (low, high) = (position.floor() as usize, position.ceil() as usize);
    let (_, &mut at_low, upper) = work.select_nth_unstable_by(low, f64::total_cmp);
    if high == low {
        return at_low;
    }
    let at_high = upper.iter().copied().fold(f64::INFINITY, f64::min);
    at_low + (at_high - at_low) * (position - low as f64)
}

/// Everything `collect` needs from one finished run.
pub(super) struct Observed<'a> {
    pub pixels: &'a [f64],
    pub masked_indices: &'a [usize],
    /// `raw threshold * correction factor` before range clamping (global,
    /// non-manual thresholds only).
    pub unclamped_threshold: Option<f64>,
    pub threshold: f64,
    pub pre_declump_foreground_fraction: f64,
}

pub(super) fn collect(
    config: &IdentifyPrimaryObjectsConfig,
    observed: &Observed,
) -> Vec<SegmentationWarning> {
    let mut warnings = Vec::new();
    let (range_low, range_high) = config.threshold_range;
    let manual = matches!(config.threshold_method, ThresholdMethod::Manual(_));

    if !manual && !observed.masked_indices.is_empty() {
        let mut outside = 0_usize;
        let (mut seen_low, mut seen_high) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in observed.masked_indices {
            let value = observed.pixels[i];
            if !value.is_finite() {
                continue;
            }
            seen_low = seen_low.min(value);
            seen_high = seen_high.max(value);
            if value < range_low || value > range_high {
                outside += 1;
            }
        }
        if outside > 0 {
            let fraction = outside as f64 / observed.masked_indices.len() as f64;
            warnings.push(SegmentationWarning {
                code: CODE_OUTSIDE_RANGE,
                message: format!(
                    "{:.1}% of pixels (observed {seen_low:.4} to {seen_high:.4}) fall outside \
                     threshold_range ({range_low}, {range_high}); this usually means the image \
                     is in raw counts. Rescale it to [0, 1], or set intensity_scale to \
                     'dtype_max' or 'percentile'.",
                    fraction * 100.0
                ),
                value: fraction,
            });
        }
    }

    if let Some(unclamped) = observed.unclamped_threshold {
        if unclamped != observed.threshold {
            warnings.push(SegmentationWarning {
                code: CODE_CLAMPED,
                message: format!(
                    "the corrected threshold {unclamped:.4} was clamped to {:.4} by \
                     threshold_range ({range_low}, {range_high}); the applied threshold is not \
                     what the image's own statistics asked for.",
                    observed.threshold
                ),
                value: unclamped,
            });
        }
    }

    if !observed.masked_indices.is_empty() && observed.pre_declump_foreground_fraction >= 1.0 {
        warnings.push(SegmentationWarning {
            code: CODE_NO_BACKGROUND,
            message: "thresholding left no background: every pixel is foreground before \
                      declumping, so any later split is fragments of one blob, not objects."
                .to_string(),
            value: observed.pre_declump_foreground_fraction,
        });
    }

    let declumps = config.declump.unclump != UnclumpMethod::None
        || config.declump.watershed != WatershedMethod::None;
    let sizeless = config.min_diameter <= 0.0
        && (config.declump.smoothing == Smoothing::Automatic
            || config.declump.suppression == MaximaSuppression::Automatic);
    if declumps && sizeless {
        warnings.push(SegmentationWarning {
            code: CODE_DECLUMP_NO_SIZE,
            message: "declumping with min_diameter 0 smooths by 0 px and splits at every local \
                      intensity peak, producing many tiny objects. Give the expected object \
                      size (min_diameter, or the size option)."
                .to_string(),
            value: config.min_diameter,
        });
    }
    warnings
}

/// `ThresholdScope` and adaptive thresholds have no single unclamped
/// value, so only global thresholds report one.
pub(super) fn unclamped_global(
    config: &IdentifyPrimaryObjectsConfig,
    raw_corrected: f64,
) -> Option<f64> {
    (config.threshold_scope == ThresholdScope::Global
        && !matches!(config.threshold_method, ThresholdMethod::Manual(_)))
    .then_some(raw_corrected)
}
