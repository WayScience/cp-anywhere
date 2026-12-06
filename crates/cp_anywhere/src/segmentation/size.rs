//! Object size as an explicit, shared input.
//!
//! CellProfiler's declumping reads the object size from the user's
//! `min_diameter` setting: automatic smoothing is `2.35 * d / 3.5` and
//! automatic maxima suppression is `d / 1.5`. With `min_diameter = 0` it
//! smooths by 0 px and splits at every local intensity peak, which turns
//! each textured nucleus into a pile of tiny objects.
//!
//! [`SizeConfig`] makes the size a first-class input: give the diameter in
//! pixels, give the pixel size in micrometers, or ask for `auto` to read
//! it off the image. One implementation serves Rust, Python and WASM.
//! Nothing here runs unless `IdentifyPrimaryObjectsConfig::size` is set.

use super::declump::{MaximaSuppression, Smoothing, UnclumpMethod, WatershedMethod};
use super::{identify_unsized, label_connected_components, IdentifyPrimaryObjectsConfig};

/// The smallest pixel diameter trusted when no pixel size is known.
const MIN_TYPICAL_DIAMETER_PX: f64 = 4.0;
/// Declumping assumes the *smallest normal* nucleus, not the typical one:
/// CellProfiler's "minimum diameter" input is meant to be a lower bound.
const DECLUMP_DIAMETER_FRACTION: f64 = 0.7;
/// Objects narrower than this fraction of the typical diameter are specks.
const SPECK_DIAMETER_FRACTION: f64 = 0.3;
/// A component is a real object only if it is at least this fraction of
/// the area where half of all foreground pixels have been accounted for.
const REAL_OBJECT_AREA_FRACTION: f64 = 0.1;
const MIN_USABLE_COMPONENTS: usize = 3;

/// Where an object size comes from. Opt-in; the default is "no size
/// handling", CellProfiler's own behavior.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizeConfig {
    /// Typical object diameter in pixels. Wins over estimating.
    pub typical_diameter_px: Option<f64>,
    /// Typical object diameter in micrometers. Needs `pixel_size_um`; the
    /// pixel diameter is `typical_diameter_um / pixel_size_um`. Size in
    /// micrometers is the same at every pyramid level, so estimate it once
    /// on a cheap level and pass it to all of them. Giving both this and
    /// `typical_diameter_px` is an error.
    pub typical_diameter_um: Option<f64>,
    /// Micrometers per pixel. Keeps an estimated diameter inside
    /// `nucleus_range_um`, and gives a typical diameter when nothing else
    /// does.
    pub pixel_size_um: Option<f64>,
    /// Plausible `(min, max)` nucleus diameter in micrometers.
    pub nucleus_range_um: (f64, f64),
    /// Typical nucleus diameter in micrometers; used when there is a pixel
    /// size but no estimate.
    pub typical_nucleus_um: f64,
    /// Estimate the diameter from the plain-threshold mask.
    pub auto: bool,
}

impl Default for SizeConfig {
    fn default() -> Self {
        Self {
            typical_diameter_px: None,
            typical_diameter_um: None,
            pixel_size_um: None,
            nucleus_range_um: (6.0, 30.0),
            typical_nucleus_um: 12.0,
            auto: false,
        }
    }
}

/// How the typical diameter was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizeSource {
    /// Given as `typical_diameter_px`.
    Explicit,
    /// Given as `typical_diameter_um` and converted with `pixel_size_um`.
    ExplicitUm,
    /// Measured from the image.
    Estimated,
    /// Measured, then moved inside the nucleus range for the pixel size.
    EstimatedClamped,
    /// Computed from the pixel size alone (`typical_nucleus_um`).
    PixelSize,
    /// No usable size: the configuration was left as it was.
    None,
}

impl SizeSource {
    /// Stable identifier used by the bindings.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::ExplicitUm => "explicit_um",
            Self::Estimated => "estimated",
            Self::EstimatedClamped => "estimated_clamped",
            Self::PixelSize => "pixel_size",
            Self::None => "none",
        }
    }
}

/// The evidence behind a sized run: what was estimated, what was chosen,
/// and the declump settings that were actually used.
#[derive(Clone, Debug, PartialEq)]
pub struct SizeResolution {
    pub source: SizeSource,
    /// The diameter declumping was derived from.
    pub typical_diameter_px: Option<f64>,
    /// What the image itself said (only when `auto` ran and found enough
    /// objects).
    pub estimated_diameter_px: Option<f64>,
    /// Effective smoothing sigma after sizing.
    pub smoothing_filter_size: f64,
    /// Effective maxima suppression size after sizing.
    pub maxima_suppression_size: f64,
    /// Effective speck filter diameter after sizing.
    pub min_diameter: f64,
}

/// Typical object diameter from labels: the median equivalent diameter of
/// the real components, ignoring specks. A few touching objects make some
/// components too large but cannot move the median much. `None` with
/// fewer than three usable components, since an empty or one-object field
/// says nothing about typical size.
pub fn estimate_object_diameter_from_labels(labels: &[u32]) -> Option<f64> {
    let max_label = labels.iter().copied().max().unwrap_or(0) as usize;
    let mut counts = vec![0_usize; max_label + 1];
    for &label in labels {
        counts[label as usize] += 1;
    }
    let mut areas: Vec<usize> = counts.into_iter().skip(1).filter(|&n| n > 0).collect();
    areas.sort_unstable();
    if areas.len() < MIN_USABLE_COMPONENTS {
        return None;
    }
    let total: usize = areas.iter().sum();
    let mut seen = 0_usize;
    let mut weighted_median = *areas.last()?;
    for &area in &areas {
        seen += area;
        if seen as f64 >= total as f64 / 2.0 {
            weighted_median = area;
            break;
        }
    }
    let floor = weighted_median as f64 * REAL_OBJECT_AREA_FRACTION;
    let real: Vec<usize> = areas.into_iter().filter(|&a| a as f64 >= floor).collect();
    if real.len() < MIN_USABLE_COMPONENTS {
        return None;
    }
    let median = real[(real.len() - 1) / 2];
    Some(2.0 * (median as f64 / std::f64::consts::PI).sqrt())
}

/// Typical object diameter in pixels from a foreground mask (8-connected
/// components, like CellProfiler's own labeling). See
/// [`estimate_object_diameter_from_labels`].
pub fn estimate_object_diameter(mask: &[bool], rows: usize, cols: usize) -> Option<f64> {
    let (labels, _) = label_connected_components(mask, rows, cols);
    estimate_object_diameter_from_labels(&labels)
}

fn valid_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn validate(size: &SizeConfig) -> Result<(), String> {
    if let Some(diameter) = size.typical_diameter_px {
        if !valid_positive(diameter) {
            return Err("typical_diameter_px must be finite and positive".to_string());
        }
    }
    if let Some(pixel_size) = size.pixel_size_um {
        if !valid_positive(pixel_size) {
            return Err("pixel_size_um must be finite and positive".to_string());
        }
    }
    if let Some(diameter) = size.typical_diameter_um {
        if !valid_positive(diameter) {
            return Err("typical_diameter_um must be finite and positive".to_string());
        }
        if size.pixel_size_um.is_none() {
            return Err("typical_diameter_um needs pixel_size_um".to_string());
        }
        if size.typical_diameter_px.is_some() {
            return Err("give typical_diameter_px or typical_diameter_um, not both".to_string());
        }
    }
    let (low, high) = size.nucleus_range_um;
    if !(valid_positive(low) && valid_positive(high) && low <= high) {
        return Err("nucleus_range_um must be positive with min <= max".to_string());
    }
    if !valid_positive(size.typical_nucleus_um) {
        return Err("typical_nucleus_um must be finite and positive".to_string());
    }
    Ok(())
}

/// The config used to read the size off the image: thresholding exactly
/// as the caller configured, but with no declumping and no filtering.
fn plain_threshold(config: &IdentifyPrimaryObjectsConfig) -> IdentifyPrimaryObjectsConfig {
    let mut plain = *config;
    plain.size = None;
    plain.declump.unclump = UnclumpMethod::None;
    plain.declump.watershed = WatershedMethod::None;
    plain.exclude_size = false;
    plain.min_diameter = 0.0;
    plain.exclude_border_objects = false;
    plain.maximum_object_count = None;
    plain
}

fn effective_smoothing(config: &IdentifyPrimaryObjectsConfig) -> f64 {
    match config.declump.smoothing {
        Smoothing::Manual(value) => value,
        Smoothing::Automatic => 2.35 * config.min_diameter / 3.5,
    }
}

fn effective_suppression(config: &IdentifyPrimaryObjectsConfig) -> f64 {
    match config.declump.suppression {
        MaximaSuppression::Manual(value) => value,
        MaximaSuppression::Automatic => config.min_diameter / 1.5,
    }
}

/// Choose the typical diameter. With a pixel size an estimate is kept
/// inside the plausible nucleus range, so a noisy tile cannot ask for
/// 1 px or 500 px nuclei. Without one, only the estimate is available.
fn choose(estimated: Option<f64>, size: &SizeConfig) -> (Option<f64>, SizeSource) {
    match (estimated, size.pixel_size_um) {
        (Some(estimate), Some(pixel_size)) => {
            let lower = size.nucleus_range_um.0 / pixel_size;
            let upper = size.nucleus_range_um.1 / pixel_size;
            let clamped = estimate.clamp(lower, upper);
            let source = if clamped == estimate {
                SizeSource::Estimated
            } else {
                SizeSource::EstimatedClamped
            };
            (Some(clamped), source)
        }
        (None, Some(pixel_size)) => (
            Some(size.typical_nucleus_um / pixel_size),
            SizeSource::PixelSize,
        ),
        (Some(estimate), None) => (
            Some(estimate.max(MIN_TYPICAL_DIAMETER_PX)),
            SizeSource::Estimated,
        ),
        (None, None) => (None, SizeSource::None),
    }
}

/// Resolve `config.size` for one image and return the config to run
/// (declump settings derived from the size) plus the evidence.
pub(super) fn resolve(
    pixels: &[f64],
    integer_pixels: Option<&[i64]>,
    mask: Option<&[bool]>,
    rows: usize,
    cols: usize,
    config: &IdentifyPrimaryObjectsConfig,
    size: &SizeConfig,
) -> Result<(IdentifyPrimaryObjectsConfig, SizeResolution), String> {
    validate(size)?;
    let mut estimated = None;
    let (typical, source) = if let Some(explicit) = size.typical_diameter_px {
        (Some(explicit), SizeSource::Explicit)
    } else if let (Some(um), Some(pixel_size)) = (size.typical_diameter_um, size.pixel_size_um) {
        (Some(um / pixel_size), SizeSource::ExplicitUm)
    } else {
        if size.auto {
            let baseline = identify_unsized(
                pixels,
                integer_pixels,
                mask,
                rows,
                cols,
                &plain_threshold(config),
            )?;
            estimated = estimate_object_diameter_from_labels(&baseline.labels);
        }
        choose(estimated, size)
    };

    let mut sized = *config;
    sized.size = None;
    // An explicit min_diameter is the caller's own size: never override it.
    if let (Some(typical), true) = (typical, config.min_diameter <= 0.0) {
        let smallest = DECLUMP_DIAMETER_FRACTION * typical;
        if config.declump.smoothing == Smoothing::Automatic {
            sized.declump.smoothing = Smoothing::Manual(2.35 * smallest / 3.5);
        }
        if config.declump.suppression == MaximaSuppression::Automatic {
            sized.declump.suppression = MaximaSuppression::Manual(smallest / 1.5);
        }
        sized.min_diameter = SPECK_DIAMETER_FRACTION * typical;
        sized.exclude_size = true;
    }
    let resolution = SizeResolution {
        source,
        typical_diameter_px: typical,
        estimated_diameter_px: estimated,
        smoothing_filter_size: effective_smoothing(&sized),
        maxima_suppression_size: effective_suppression(&sized),
        min_diameter: sized.min_diameter,
    };
    Ok((sized, resolution))
}
