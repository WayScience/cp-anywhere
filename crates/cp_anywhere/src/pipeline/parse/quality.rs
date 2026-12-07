//! Translate `MeasureImageQuality` settings into the plan's `image_quality_steps`.
//!
//! The settings after each group's Yes/No switches follow the saved-pipeline
//! order of CellProfiler 4.2.8 revision 6: the image names, the scaling
//! switch, the blur switch and its scales, then saturation, intensity,
//! thresholds, `Use all thresholding methods?`, and one five-setting block per
//! threshold group.

use super::{json, RawModule, Value};

pub(super) fn image_quality(raw: &RawModule<'_>) -> Result<Value, String> {
    let [choice, count, rest @ ..] = raw.settings.as_slice() else {
        return Err(raw.error("missing image group count"));
    };
    let all_loaded = match *choice {
        "All loaded images" => true,
        "Select..." => false,
        _ => return Err(raw.error(format_args!("unsupported image choice {choice:?}"))),
    };
    let count = group_count(raw, "image group count", count)?;
    let (sizes, mut settings) = rest
        .split_at_checked(count.saturating_mul(2))
        .ok_or_else(|| raw.error("incomplete image group counts"))?;
    if all_loaded && count != 1 {
        return Err(raw.error("All loaded images requires one image group"));
    }
    let mut groups = Vec::new();
    for pair in sizes.chunks_exact(2) {
        let scales = group_count(raw, "scale count", pair[0])?;
        let thresholds = group_count(raw, "threshold count", pair[1])?;
        let size = 7usize
            .saturating_add(scales)
            .saturating_add(thresholds.saturating_mul(5));
        let (group, tail) = settings
            .split_at_checked(size)
            .ok_or_else(|| raw.error("incomplete image quality group"))?;
        settings = tail;
        let images: Vec<_> = if all_loaded {
            Vec::new()
        } else {
            group[0]
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect()
        };
        if !all_loaded && images.is_empty() {
            return Err(raw.error("Select... requires named images"));
        }
        let include_scaling = raw.yes_no("include image scaling", group[1])?;
        let blur = raw.yes_no("calculate blur", group[2])?;
        let blur_scales = if blur {
            group[3..3 + scales]
                .iter()
                .map(|scale| group_count(raw, "blur scale", scale))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let saturation = raw.yes_no("calculate saturation", group[3 + scales])?;
        let intensity = raw.yes_no("calculate intensity", group[4 + scales])?;
        let calculate_thresholds = raw.yes_no("calculate thresholds", group[5 + scales])?;
        let all_thresholds = raw.yes_no("use all thresholding methods", group[6 + scales])?;
        let mut specs = Vec::new();
        if calculate_thresholds {
            for group_values in group[7 + scales..].chunks_exact(5) {
                let [method, fraction, classes, variance, middle] = group_values else {
                    return Err(raw.error("incomplete threshold group"));
                };
                specs.push(threshold_spec(
                    raw, method, fraction, classes, variance, middle,
                )?);
            }
        }
        groups.push(json!({"images": images, "include_scaling": include_scaling,
            "blur_scales": blur_scales, "saturation": saturation,
            "intensity": intensity, "all_thresholds": all_thresholds,
            "thresholds": specs}));
    }
    if !settings.is_empty() {
        return Err(raw.error("unexpected settings after the image quality groups"));
    }
    Ok(json!({"all_loaded": all_loaded, "groups": groups}))
}

fn threshold_spec(
    raw: &RawModule<'_>,
    method: &str,
    fraction: &str,
    classes: &str,
    variance: &str,
    middle: &str,
) -> Result<Value, String> {
    if !matches!(
        method,
        "Otsu" | "MoG" | "Background" | "RobustBackground" | "RidlerCalvard" | "Kapur" | "MCT"
    ) {
        return Err(raw.error(format_args!(
            "does not support thresholding method {method:?}"
        )));
    }
    let object_fraction: f64 = fraction
        .trim()
        .parse()
        .ok()
        .filter(|value| *value > 0.0 && *value < 1.0)
        .ok_or_else(|| {
            raw.error(format_args!(
                "requires an object fraction between 0 and 1, exclusive, got {fraction:?}"
            ))
        })?;
    let two_class = match classes {
        "Two classes" => true,
        "Three classes" => false,
        other => {
            return Err(raw.error(format_args!(
                "requires 'Two classes' or 'Three classes' thresholding, got {other:?}"
            )))
        }
    };
    let weighted_variance = match variance {
        "Weighted variance" => true,
        "Entropy" => false,
        other => {
            return Err(raw.error(format_args!(
                "requires weighted variance or entropy minimization, got {other:?}"
            )))
        }
    };
    let middle_to_foreground = match middle {
        "Foreground" => true,
        "Background" => false,
        other => {
            return Err(raw.error(format_args!(
                "requires assigning the middle intensity class to the foreground or background, got {other:?}"
            )))
        }
    };
    Ok(json!({"method": method, "object_fraction": object_fraction,
        "two_class": two_class, "weighted_variance": weighted_variance,
        "middle_to_foreground": middle_to_foreground}))
}

fn group_count(raw: &RawModule<'_>, field: &str, value: &str) -> Result<usize, String> {
    let count = raw.count(field, value)?;
    usize::try_from(count)
        .ok()
        .filter(|n| (1..=u32::MAX as usize).contains(n))
        .ok_or_else(|| raw.error(format_args!("{field} must be a positive 32-bit integer")))
}
