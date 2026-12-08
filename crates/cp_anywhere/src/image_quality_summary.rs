//! Experiment measurements from CellProfiler 4.2.8 `MeasureImageQuality::post_run`.

use std::collections::BTreeMap;

use crate::image_quality_threshold::{numpy_sum_f64, ThresholdMethod};

const PREFIX: &str = "ImageQuality_Threshold";

/// Calculate the `Experiment` Mean, Median and Std columns for per-image thresholds.
///
/// Each input key is a full per-image `ImageQuality_Threshold...` column name,
/// as returned by [`crate::image_quality::measure`]. The series contains one
/// threshold per contributing image set, in experiment order. Omit missing
/// measurements or use NaN. All nonfinite values are ignored. An empty series
/// (including an all-nonfinite series) produces three NaNs. Std uses the
/// population denominator, so a singleton has zero standard deviation.
/// An empty map produces no columns. Non-threshold column names are errors.
pub fn summarize_thresholds(
    columns: &BTreeMap<String, Vec<f64>>,
) -> Result<BTreeMap<String, f64>, String> {
    let mut experiment = BTreeMap::new();
    for (column, series) in columns {
        let suffix = column
            .strip_prefix(PREFIX)
            .filter(|name| is_threshold_suffix(name))
            .ok_or_else(|| {
                format!("not a per-image MeasureImageQuality threshold column: {column:?}")
            })?;
        let mut values: Vec<_> = series.iter().copied().filter(|v| v.is_finite()).collect();
        let (mean, median, std) = if values.is_empty() {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            let n = values.len();
            // NumPy adds a positive zero accumulator to its pairwise float sum.
            let mean = (0.0 + numpy_sum_f64(&values)) / n as f64;
            let squared: Vec<_> = values.iter().map(|value| (value - mean).powi(2)).collect();
            let std = (numpy_sum_f64(&squared) / n as f64).sqrt();
            values.sort_unstable_by(f64::total_cmp);
            let middle = n / 2;
            let median = if n % 2 == 0 {
                (0.0 + values[middle - 1] + values[middle]) / 2.0
            } else {
                0.0 + values[middle]
            };
            (mean, median, std)
        };
        for (statistic, value) in [("Mean", mean), ("Median", median), ("Std", std)] {
            experiment.insert(format!("{PREFIX}{statistic}{suffix}"), value);
        }
    }
    Ok(experiment)
}

fn is_threshold_suffix(suffix: &str) -> bool {
    let Some((algorithm, image_and_scale)) = suffix.split_once('_') else {
        return false;
    };
    match ThresholdMethod::parse(algorithm) {
        Some(ThresholdMethod::Otsu) => {
            image_and_scale
                .rsplit_once('_')
                .is_some_and(|(image, scale)| {
                    !image.is_empty()
                        && matches!(scale, "2W" | "2S" | "3FW" | "3FS" | "3BW" | "3BS")
                })
        }
        Some(ThresholdMethod::MoG) => {
            image_and_scale
                .rsplit_once('_')
                .is_some_and(|(image, scale)| {
                    !image.is_empty()
                        && scale
                            .parse::<u8>()
                            .is_ok_and(|n| n <= 100 && n.to_string() == scale)
                })
        }
        Some(_) => !image_and_scale.is_empty(),
        None => false,
    }
}
