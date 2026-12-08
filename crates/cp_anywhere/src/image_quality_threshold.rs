//! Global thresholds as `MeasureImageQuality` calls them in CellProfiler 4.2.8.
//!
//! Reference: `centrosome.threshold.get_threshold(method, "Global", pixels,
//! mask=...)` from centrosome 1.2.3, called with `float32` pixels. These are
//! the raw centrosome algorithms, not the scikit-image based thresholds that
//! `IdentifyPrimaryObjects` uses. NumPy 1.23 dtype rules are followed step by
//! step: for example `float32_scalar / 2` is a `float64`, and comparing a
//! `float32` array with a `float64` scalar rounds the scalar to `float32`.
use std::f64::consts::PI;
use std::hint::black_box;

use crate::mt19937::Mt19937;

/// A centrosome threshold method that `MeasureImageQuality` offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdMethod {
    Otsu,
    MoG,
    Background,
    RobustBackground,
    RidlerCalvard,
    Kapur,
    Mct,
}

impl ThresholdMethod {
    /// Parse a CellProfiler `Select a thresholding method` value.
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "Otsu" => Self::Otsu,
            "MoG" => Self::MoG,
            "Background" => Self::Background,
            "RobustBackground" => Self::RobustBackground,
            "RidlerCalvard" => Self::RidlerCalvard,
            "Kapur" => Self::Kapur,
            "MCT" => Self::Mct,
            _ => return None,
        })
    }

    /// The name used inside measurement names.
    pub fn algorithm(self) -> &'static str {
        match self {
            Self::Otsu => "Otsu",
            Self::MoG => "MoG",
            Self::Background => "Background",
            Self::RobustBackground => "RobustBackground",
            Self::RidlerCalvard => "RidlerCalvard",
            Self::Kapur => "Kapur",
            Self::Mct => "MCT",
        }
    }
}

/// One `Select a thresholding method` group of the module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThresholdSpec {
    pub method: ThresholdMethod,
    /// Used by MoG only.
    pub object_fraction: f64,
    /// Otsu only: `Two classes` when true, `Three classes` when false.
    pub two_class: bool,
    /// Otsu only: `Weighted variance` when true, `Entropy` when false.
    pub weighted_variance: bool,
    /// Otsu three-class only: `Foreground` when true, `Background` when false.
    pub middle_to_foreground: bool,
}

impl ThresholdSpec {
    /// The `ImageQuality_Threshold...` measurement name for one image.
    pub fn feature_name(&self, image: &str) -> String {
        let algorithm = self.method.algorithm();
        let scale = match self.method {
            ThresholdMethod::Otsu => {
                let mut scale = String::from(if self.two_class {
                    "2"
                } else if self.middle_to_foreground {
                    "3F"
                } else {
                    "3B"
                });
                scale.push(if self.weighted_variance { 'W' } else { 'S' });
                Some(scale)
            }
            // Python: str(int(object_fraction * 100)), truncating toward zero.
            ThresholdMethod::MoG => Some(((self.object_fraction * 100.0) as i64).to_string()),
            _ => None,
        };
        match scale {
            Some(scale) => format!("ImageQuality_Threshold{algorithm}_{image}_{scale}"),
            None => format!("ImageQuality_Threshold{algorithm}_{image}"),
        }
    }
}

/// The groups that `Use all thresholding methods?` expands to, in CellProfiler's
/// order (`build_threshold_parameter_list`).
pub fn all_threshold_specs() -> Vec<ThresholdSpec> {
    let spec = |method, object_fraction, two_class, weighted_variance, middle_to_foreground| {
        ThresholdSpec {
            method,
            object_fraction,
            two_class,
            weighted_variance,
            middle_to_foreground,
        }
    };
    let mut specs = Vec::with_capacity(15);
    for weighted in [true, false] {
        for foreground in [true, false] {
            specs.push(spec(
                ThresholdMethod::Otsu,
                0.0,
                false,
                weighted,
                foreground,
            ));
        }
    }
    for weighted in [true, false] {
        specs.push(spec(ThresholdMethod::Otsu, 0.0, true, weighted, true));
    }
    for fraction in [0.05, 0.25, 0.75, 0.95] {
        specs.push(spec(ThresholdMethod::MoG, fraction, true, true, true));
    }
    for method in [
        ThresholdMethod::Background,
        ThresholdMethod::RobustBackground,
        ThresholdMethod::RidlerCalvard,
        ThresholdMethod::Kapur,
        ThresholdMethod::Mct,
    ] {
        specs.push(spec(method, 0.0, true, true, true));
    }
    specs
}

/// `get_threshold(..., TM_GLOBAL, ...)[1]` for `float32` pixels and an optional mask.
pub(crate) fn global_threshold(
    spec: &ThresholdSpec,
    pixels: &[f32],
    mask: Option<&[bool]>,
) -> Result<f64, String> {
    if mask.is_some_and(|m| !m.iter().any(|&keep| keep)) {
        return Ok(1.0);
    }
    let cropped: Vec<f32> = match mask {
        Some(mask) => pixels
            .iter()
            .zip(mask)
            .filter_map(|(&p, &keep)| keep.then_some(p))
            .collect(),
        None => pixels.to_vec(),
    };
    match spec.method {
        ThresholdMethod::Otsu => Ok(otsu_method(&cropped, spec)),
        ThresholdMethod::MoG => mog(cropped, spec.object_fraction),
        ThresholdMethod::Background => Ok(background(&cropped)),
        ThresholdMethod::RobustBackground => Ok(robust_background(cropped)),
        ThresholdMethod::RidlerCalvard => Ok(ridler_calvard(cropped)),
        ThresholdMethod::Kapur => kapur(&cropped),
        ThresholdMethod::Mct => mct(&cropped),
    }
}

// ---------------------------------------------------------------------------
// NumPy helpers

fn min32(values: &[f32]) -> f32 {
    values.iter().fold(f32::INFINITY, |a, &b| {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else {
            a.min(b)
        }
    })
}

fn max32(values: &[f32]) -> f32 {
    values.iter().fold(f32::NEG_INFINITY, |a, &b| {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else {
            a.max(b)
        }
    })
}

fn min64(values: &[f64]) -> f64 {
    values.iter().fold(f64::INFINITY, |a, &b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.min(b)
        }
    })
}

fn max64(values: &[f64]) -> f64 {
    values.iter().fold(f64::NEG_INFINITY, |a, &b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    })
}

/// `ndarray.sort()`: NaNs go last.
fn sort32(values: &mut [f32]) {
    values.sort_unstable_by(|a, b| {
        a.partial_cmp(b)
            .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
    });
}

fn sort64(values: &mut [f64]) {
    values.sort_unstable_by(|a, b| {
        a.partial_cmp(b)
            .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
    });
}

/// `np.argmin`: the first NaN wins, otherwise the first smallest value.
fn argmin64(values: &[f64]) -> Option<usize> {
    if let Some(i) = values.iter().position(|v| v.is_nan()) {
        return Some(i);
    }
    let best = values.iter().copied().fold(f64::INFINITY, f64::min);
    values.iter().position(|&v| v == best)
}

fn argmax64(values: &[f64]) -> Option<usize> {
    if let Some(i) = values.iter().position(|v| v.is_nan()) {
        return Some(i);
    }
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    values.iter().position(|&v| v == best)
}

/// NumPy 1.23's contiguous float64 reduction: pairwise blocks of 8192.
pub(crate) fn numpy_sum_f64(values: &[f64]) -> f64 {
    if values.len() > 8192 {
        return values
            .chunks(8192)
            .fold(0.0_f64, |sum, chunk| sum + pairwise_f64(chunk));
    }
    pairwise_f64(values)
}

fn pairwise_f64(values: &[f64]) -> f64 {
    match values.len() {
        0..=7 => values.iter().fold(-0.0_f64, |sum, &v| sum + v),
        8..=128 => {
            let mut lanes = [0.0_f64; 8];
            lanes.copy_from_slice(&values[..8]);
            let full = values.len() / 8 * 8;
            for chunk in values[8..full].chunks_exact(8) {
                for (lane, &value) in lanes.iter_mut().zip(chunk) {
                    *lane += value;
                }
            }
            let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
            values[full..].iter().fold(sum, |sum, &v| sum + v)
        }
        n => {
            let midpoint = n / 2 / 8 * 8;
            pairwise_f64(&values[..midpoint]) + pairwise_f64(&values[midpoint..])
        }
    }
}

/// `np.mean(float32_array)`: float32 pairwise sum, then `float32(sum / n)`.
fn mean_f32(values: &[f32]) -> f32 {
    (f64::from(crate::numpy_sum_f32(values)) / values.len() as f64) as f32
}

/// `np.std(float32_array)`, computed the way NumPy's `_var` does.
fn std_f32(values: &[f32]) -> f32 {
    let n = values.len();
    let mean = crate::numpy_sum_f32(values) / n as f32;
    let squares: Vec<f32> = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .collect();
    ((f64::from(crate::numpy_sum_f32(&squares)) / n as f64) as f32).sqrt()
}

fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let div = (count - 1) as f64;
    let step = (stop - start) / div;
    let mut y: Vec<f64> = (0..count).map(|i| i as f64).collect();
    if step == 0.0 {
        y.iter_mut().for_each(|v| *v = *v / div * (stop - start));
    } else {
        y.iter_mut().for_each(|v| *v *= step);
    }
    y.iter_mut().for_each(|v| *v += start);
    y[count - 1] = stop;
    y
}

/// `np.histogram(values, bin_edges)` for explicit, increasing edges.
fn histogram_counts(values: &[f64], edges: &[f64]) -> Vec<usize> {
    let mut sorted = values.to_vec();
    sort64(&mut sorted);
    let last = edges.len() - 1;
    let cumulative: Vec<usize> = edges
        .iter()
        .enumerate()
        .map(|(i, &edge)| {
            if i == last {
                sorted.partition_point(|&v| v <= edge)
            } else {
                sorted.partition_point(|&v| v < edge)
            }
        })
        .collect();
    cumulative.windows(2).map(|w| w[1] - w[0]).collect()
}

fn round_half_even(value: f64) -> i64 {
    value.round_ties_even() as i64
}

// ---------------------------------------------------------------------------
// centrosome.otsu

/// Which data elements an Otsu-style search picked.
enum Pick {
    /// Return `data[i]`.
    One(usize),
    /// Return the midpoint of `data[a]` and `data[b]`.
    Pair(usize, usize),
}

/// `running_variance` given the data and its cumulative sum in data dtype.
fn running_variance(x: &[f64], cumulative: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mean: Vec<f64> = cumulative
        .iter()
        .enumerate()
        .map(|(i, &c)| c / (i + 1) as f64)
        .collect();
    let mut variance = vec![0.0; n];
    let mut sum = 0.0;
    for i in 1..n {
        sum += (x[i] - mean[i - 1]) * (x[i] - mean[i]);
        variance[i] = sum / i as f64;
    }
    variance
}

fn cumsum64(values: &[f64]) -> Vec<f64> {
    let mut sum = 0.0;
    values
        .iter()
        .map(|&v| {
            sum += v;
            sum
        })
        .collect()
}

/// Forward and reversed running variances, the latter in forward order.
fn variances(
    data: &[f64],
    cumulative: &[f64],
    reversed_cumulative: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let var = running_variance(data, cumulative);
    let reversed: Vec<f64> = data.iter().rev().copied().collect();
    let mut rvar = running_variance(&reversed, reversed_cumulative);
    rvar.reverse();
    (var, rvar)
}

/// `centrosome.otsu.otsu` on sorted, NaN-free data.
fn otsu_pick(data: &[f64], cumulative: &[f64], reversed_cumulative: &[f64]) -> Pick {
    let n = data.len();
    if n == 1 {
        return Pick::One(0);
    }
    let step = n / n.min(256);
    let (var, rvar) = variances(data, cumulative, reversed_cumulative);
    let high: Vec<usize> = (1..n).step_by(step).collect();
    let scores: Vec<f64> = (0..n - 1)
        .step_by(step)
        .zip(&high)
        .map(|(low, &high)| var[low] * low as f64 + rvar[high] * (n - high) as f64)
        .collect();
    pick_midpoint(&scores, &high)
}

/// Shared tail of `otsu` and `entropy`: first minimum, with its neighbours.
fn pick_midpoint(scores: &[f64], thresholds: &[usize]) -> Pick {
    let count = thresholds.len();
    if scores.iter().any(|s| s.is_nan()) || scores.is_empty() {
        return Pick::One(thresholds[0]);
    }
    let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let index = scores.iter().position(|&s| s == best).unwrap_or(0);
    let low = index.saturating_sub(1);
    let high = if index == count - 1 {
        count - 1
    } else {
        index + 1
    };
    Pick::Pair(thresholds[low], thresholds[high])
}

fn entropy_constant() -> f64 {
    (2.0 * PI * 1.0_f64.exp()).sqrt()
}

/// `centrosome.otsu.entropy` on sorted, NaN-free data.
fn entropy_pick(data: &[f64], cumulative: &[f64], reversed_cumulative: &[f64]) -> Pick {
    let n = data.len();
    if n == 1 {
        return Pick::One(0);
    }
    let step = n / n.min(256);
    let (var, rvar) = variances(data, cumulative, reversed_cumulative);
    let c = entropy_constant();
    let offset = 1.0 / 512.0;
    let high: Vec<usize> = (1..n).step_by(step).collect();
    let scores: Vec<f64> = (0..n - 1)
        .step_by(step)
        .zip(&high)
        .map(|(low, &high)| {
            let w = low as f64;
            let mut score_low = w * (((var[low] + offset) * w) * c).ln();
            if score_low.is_nan() {
                score_low = 0.0;
            }
            let w = (n - high) as f64;
            let mut score_high = w * (((rvar[high] + offset) * w) * c).ln();
            if score_high.is_nan() {
                score_high = 0.0;
            }
            score_low + score_high
        })
        .collect();
    pick_midpoint(&scores, &high)
}

fn pick_value(pick: Pick, data: &[f64]) -> f64 {
    match pick {
        Pick::One(i) => data[i],
        Pick::Pair(a, b) => (data[a] + data[b]) / 2.0,
    }
}

/// The two-class threshold of already log-transformed data.
fn two_class_value(mut data: Vec<f64>, weighted_variance: bool) -> f64 {
    data.retain(|v| !v.is_nan());
    if data.is_empty() {
        return 0.0;
    }
    sort64(&mut data);
    let cumulative = cumsum64(&data);
    let reversed: Vec<f64> = data.iter().rev().copied().collect();
    let reversed_cumulative = cumsum64(&reversed);
    let pick = if weighted_variance {
        otsu_pick(&data, &cumulative, &reversed_cumulative)
    } else {
        entropy_pick(&data, &cumulative, &reversed_cumulative)
    };
    pick_value(pick, &data)
}

/// First row-major minimum of a score matrix.
fn best_pair(scores: &[f64], columns: usize) -> (usize, usize) {
    let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let index = scores.iter().position(|&s| s == best).unwrap_or(0);
    (index / columns, index % columns)
}

/// `otsu3` or `entropy3` of sorted, NaN-free data. Returns both thresholds.
fn three_class_values(mut data: Vec<f64>, weighted_variance: bool) -> (f64, f64) {
    data.retain(|v| !v.is_nan());
    if data.is_empty() {
        return (0.0, 0.0);
    }
    sort64(&mut data);
    let n = data.len();
    let bins = n.min(128);
    let bin_len = n / bins;
    let cumulative = cumsum64(&data);
    let reversed: Vec<f64> = data.iter().rev().copied().collect();
    let reversed_cumulative = cumsum64(&reversed);
    let (mut var, mut rvar) = variances(&data, &cumulative, &reversed_cumulative);
    let offset = 1.0 / 512.0;
    let c = entropy_constant();
    let positions: Vec<usize> = (0..n).step_by(bin_len).collect();
    let count = positions.len();
    let squares: Vec<f64> = data.iter().map(|v| v * v).collect();
    let cumulative2 = cumsum64(&squares);
    let mut scores = vec![f64::INFINITY; count * count];
    if weighted_variance {
        let low: Vec<f64> = positions.iter().map(|&i| var[i] * i as f64).collect();
        let high: Vec<f64> = positions
            .iter()
            .map(|&i| rvar[i] * (n - i) as f64)
            .collect();
        for (a, &i) in positions.iter().enumerate() {
            for (b, &j) in positions.iter().enumerate().filter(|(b, _)| *b > a) {
                let diff = (j - i) as f64;
                let mean = (cumulative[j] - cumulative[i]) / diff;
                let mean2 = (cumulative2[j] - cumulative2[i]) / diff;
                let middle = diff * (mean2 - mean * mean);
                // CellProfiler indexes the decimated scores with i * bins // n.
                scores[a * count + b] = low[i * bins / n] + middle + high[j * bins / n];
            }
        }
    } else {
        var.iter_mut().for_each(|v| *v += offset);
        // The reverse running variance is taken from the reversed data and
        // decimated before it is flipped back.
        let mut reversed_var = running_variance(&reversed, &reversed_cumulative);
        reversed_var.iter_mut().for_each(|v| *v += offset);
        rvar.clear();
        let entropy_score = |variance: f64, w: f64| {
            let score = w * ((variance * w) * c).ln();
            if score.is_nan() {
                f64::INFINITY
            } else {
                score
            }
        };
        let low: Vec<f64> = positions
            .iter()
            .map(|&i| entropy_score(var[i], i as f64 / n as f64))
            .collect();
        let mut high: Vec<f64> = positions
            .iter()
            .map(|&i| entropy_score(reversed_var[i], i as f64 / n as f64))
            .collect();
        high.reverse();
        for (a, &i) in positions.iter().enumerate() {
            for (b, &j) in positions.iter().enumerate().filter(|(b, _)| *b > a) {
                let diff = (j - i) as f64;
                let w = diff / n as f64;
                let mean = (cumulative[j] - cumulative[i]) / diff;
                let mean2 = (cumulative2[j] - cumulative2[i]) / diff;
                let middle = entropy_score(mean2 - mean * mean + offset, w);
                scores[a * count + b] = low[a] + middle + high[b];
            }
        }
    }
    let (a, b) = best_pair(&scores, count);
    (data[positions[a]], data[positions[b]])
}

// ---------------------------------------------------------------------------
// Otsu through centrosome.threshold.get_otsu_threshold

// Round the log to float32, as in NumPy's image transform. The target's
// float32 log can differ by one ULP (notably on wasm32), moving a threshold
// even when the selected pixel is identical.
fn log_f32(value: f32) -> f32 {
    libm::log(f64::from(value)) as f32
}

fn stretch(values: &[f32]) -> Vec<f64> {
    let image: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    let (min, max) = (min64(&image), max64(&image));
    if min == max {
        return if min < 0.0 {
            vec![0.0; image.len()]
        } else if min > 1.0 {
            vec![1.0; image.len()]
        } else {
            image
        };
    }
    image.iter().map(|&v| (v - min) / (max - min)).collect()
}

fn otsu_method(cropped: &[f32], spec: &ThresholdSpec) -> f64 {
    let image: Vec<f32> = cropped.iter().copied().filter(|&v| v >= 0.0).collect();
    if image.is_empty() {
        return 1.0;
    }
    let (low, high) = (min32(&image), max32(&image));
    let noise_min = f64::from(low) + f64::from(high - low) / 256.0 + f64::from(f32::EPSILON);
    let noise_min = noise_min as f32;
    let logged: Vec<f32> = image
        .iter()
        .map(|&v| log_f32(if v < noise_min { noise_min } else { v }))
        .collect();
    let (log_min, log_max) = (min32(&logged), max32(&logged));
    let data = stretch(&logged);
    let threshold = if spec.two_class {
        two_class_value(data, spec.weighted_variance)
    } else {
        let (first, second) = three_class_values(data, spec.weighted_variance);
        if spec.middle_to_foreground {
            first
        } else {
            second
        }
    };
    (threshold * f64::from(log_max - log_min) + f64::from(log_min)).exp()
}

// ---------------------------------------------------------------------------
// Background, robust background

fn background(cropped: &[f32]) -> f64 {
    if cropped.is_empty() {
        return 0.0;
    }
    let (min, max) = (min32(cropped), max32(cropped));
    if min == max {
        return f64::from(cropped[0]);
    }
    let range = f64::from(max - min);
    let robust_min = 0.02 * range + f64::from(min);
    let robust_max = 0.98 * range + f64::from(min);
    // A float64 scalar is rounded to float32 when it meets a float32 array.
    let (floor, ceiling) = (robust_min as f32, robust_max as f32);
    let kept: Vec<f64> = cropped
        .iter()
        .filter(|&&v| v > floor && v < ceiling)
        .map(|&v| f64::from(v))
        .collect();
    if kept.is_empty() {
        return robust_min;
    }
    let edges = linspace(robust_min, robust_max, 257);
    let histogram = histogram_counts(&kept, &edges);
    let index = histogram
        .iter()
        .enumerate()
        .fold(
            (0, 0),
            |best, (i, &c)| if c > best.1 { (i, c) } else { best },
        )
        .0;
    let cutoff = (index as f64 / 255.0 + 0.02) / 1.04;
    f64::from(min) + cutoff * 2.0 * range
}

fn robust_background(mut cropped: Vec<f32>) -> f64 {
    let n = cropped.len();
    if n < 3 {
        return 0.0;
    }
    sort32(&mut cropped);
    if cropped[0] == cropped[n - 1] {
        return f64::from(cropped[0]);
    }
    let low_chop = round_half_even(n as f64 * 0.05) as usize;
    let high_chop = n - round_half_even(n as f64 * 0.05) as usize;
    let kept = if low_chop == 0 {
        &cropped[..]
    } else {
        &cropped[low_chop..high_chop]
    };
    f64::from(mean_f32(kept)) + f64::from(std_f32(kept)) * 2.0
}

// ---------------------------------------------------------------------------
// Ridler-Calvard

fn ridler_calvard(mut cropped: Vec<f32>) -> f64 {
    if cropped.len() < 3 {
        return 0.0;
    }
    let (min, max) = (min32(&cropped), max32(&cropped));
    if min == max {
        return f64::from(cropped[0]);
    }
    let floor = (f64::from(max) / 256.0) as f32;
    cropped.iter_mut().for_each(|v| {
        if *v < floor {
            *v = floor;
        }
    });
    let logged: Vec<f32> = cropped.iter().copied().map(log_f32).collect();
    let (min_val, max_val) = (min32(&logged), max32(&logged));
    let image: Vec<f32> = logged
        .iter()
        .map(|&v| (v - min_val) / (max_val - min_val))
        .collect();
    // `otsu` on a float32 array: float32 data, float64 running variances.
    let mut data: Vec<f32> = image.iter().copied().filter(|v| !v.is_nan()).collect();
    sort32(&mut data);
    let as_f64: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
    let cumulative32 = |values: &mut dyn Iterator<Item = f32>| -> Vec<f64> {
        let mut sum = 0.0_f32;
        values
            .map(|v| {
                sum += v;
                f64::from(sum)
            })
            .collect()
    };
    let cumulative = cumulative32(&mut data.iter().copied());
    let reversed_cumulative = cumulative32(&mut data.iter().rev().copied());
    // (value, is_float32): a float32 midpoint is divided by 2 as float64.
    let mut threshold = if data.is_empty() {
        (0.0_f64, false)
    } else {
        match otsu_pick(&as_f64, &cumulative, &reversed_cumulative) {
            Pick::One(i) => (f64::from(data[i]), true),
            Pick::Pair(a, b) => (f64::from(data[a] + data[b]) / 2.0, false),
        }
    };
    let mut previous = 0.0_f64;
    let mut first = true;
    loop {
        let moving = if first {
            (previous - threshold.0).abs() > 0.00001
        } else {
            f64::from((previous as f32 - threshold.0 as f32).abs()) > 0.00001
        };
        if !moving {
            break;
        }
        first = false;
        previous = threshold.0;
        let pivot = previous as f32;
        let below: Vec<f32> = image.iter().copied().filter(|&v| v < pivot).collect();
        let above: Vec<f32> = image.iter().copied().filter(|&v| v >= pivot).collect();
        let (mean1, mean2) = (mean_f32(&below), mean_f32(&above));
        let mean = ((f64::from(-0.0_f32 + mean1 + mean2)) / 2.0) as f32;
        threshold = (f64::from(mean), true);
    }
    let spread = max_val - min_val;
    let exponent = if threshold.1 {
        f64::from(min_val + spread * threshold.0 as f32)
    } else {
        f64::from(min_val) + f64::from(spread) * threshold.0
    };
    exponent.exp()
}

// ---------------------------------------------------------------------------
// Kapur

/// `smooth_with_noise(image, 8)` followed by `np.log2`.
fn kapur(cropped: &[f32]) -> Result<f64, String> {
    let n = cropped.len();
    if n < 3 {
        return Ok(0.0);
    }
    let (min, max) = (min32(cropped), max32(cropped));
    if min == max {
        return Ok(f64::from(cropped[0]));
    }
    if cropped.iter().any(|v| v.is_nan()) {
        return Err("Kapur thresholding fails in CellProfiler when pixels are NaN".into());
    }
    let mut rng = Mt19937::seed(0);
    let delta = 2.0_f32.powi(-8);
    let log_image: Vec<f64> = cropped
        .iter()
        .map(|&v| {
            let r = rng.next_gauss();
            let clipped = v.clamp(delta, 1.0);
            // Keep NumPy's float32 rounding before mixing with float64 noise.
            let shifted = f64::from(libm::log2(f64::from(clipped + delta)) as f32);
            let plain = f64::from(libm::log2(f64::from(clipped)) as f32);
            let mut result = (shifted * r + (1.0 - r) * plain).exp2();
            result = result.clamp(0.0, 1.0);
            result.log2()
        })
        .collect();
    let (min_log, max_log) = (min64(&log_image), max64(&log_image));
    let edges = linspace(min_log, max_log, 257);
    let counts = histogram_counts(&log_image, &edges);
    let mut values = Vec::new();
    let mut kept = Vec::new();
    for (i, &count) in counts.iter().enumerate() {
        if count != 0 {
            kept.push(count as f64);
            values.push(min_log + (max_log - min_log) * i as f64 / 255.0);
        }
    }
    let product = values.iter().fold(1.0_f64, |p, &v| p * v);
    if product == 1.0 {
        let first = values
            .first()
            .ok_or("Kapur histogram is empty, as in CellProfiler")?;
        return Ok(black_box(2.0_f64).powf(*first));
    }
    let total = kept.iter().sum::<f64>();
    let p: Vec<f64> = kept.iter().map(|&c| c / total).collect();
    let low_sum = cumsum64(&p);
    let weighted: Vec<f64> = p.iter().map(|&v| v * v.log2()).collect();
    let low_e = cumsum64(&weighted);
    let (last_sum, last_e) = (low_sum[low_sum.len() - 1], low_e[low_e.len() - 1]);
    let sums: Vec<f64> = (0..p.len() - 1)
        .map(|i| {
            let low = low_e[i] / low_sum[i] - low_sum[i].log2();
            let high_sum = last_sum - low_sum[i];
            let high = (last_e - low_e[i]) / high_sum - high_sum.log2();
            let sum = low + high;
            if sum.is_finite() {
                sum
            } else {
                f64::INFINITY
            }
        })
        .collect();
    let entry = argmin64(&sums).ok_or("Kapur histogram is empty, as in CellProfiler")?;
    Ok(black_box(2.0_f64).powf((values[entry] + values[entry + 1]) / 2.0))
}

// ---------------------------------------------------------------------------
// Maximum correlation threshold

fn mct(cropped: &[f32]) -> Result<f64, String> {
    let nm = cropped.len();
    if nm == 0 {
        return Ok(0.0);
    }
    let (min, max) = (min32(cropped), max32(cropped));
    if min == max {
        return Ok(f64::from(min));
    }
    let range = max - min;
    let bins: Vec<i64> = cropped
        .iter()
        .map(|&v| ((v - min) * 255.0 / range) as i64)
        .collect();
    if bins.iter().any(|&b| !(0..=1 << 20).contains(&b)) {
        return Err("MCT thresholding fails in CellProfiler for non-finite pixels".into());
    }
    let size = bins.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut histogram = vec![0_i64; size];
    for &b in &bins {
        histogram[b as usize] += 1;
    }
    let mean = bins.iter().sum::<i64>() as f64 / nm as f64;
    let diff: Vec<f64> = (0..size).map(|j| j as f64 - mean).collect();
    let ndiff: Vec<f64> = histogram
        .iter()
        .zip(&diff)
        .map(|(&h, &d)| h as f64 * d)
        .collect();
    let ndiff2: Vec<f64> = histogram
        .iter()
        .zip(&diff)
        .map(|(&h, &d)| h as f64 * (d * d))
        .collect();
    let sndiff2 = numpy_sum_f64(&ndiff2);
    let cumulative = cumsum64(&ndiff);
    let total = cumulative[size - 1];
    let nm_f = nm as f64;
    let mut above = nm as i64;
    let mut mct = Vec::with_capacity(size);
    for i in 0..size {
        let numerator = if i == 0 {
            total
        } else {
            total - cumulative[i - 1]
        };
        let denominator = (sndiff2 * (nm as i64 - above) as f64 * above as f64 / nm_f).sqrt();
        mct.push(if denominator == 0.0 {
            0.0
        } else {
            numerator / denominator
        });
        above -= histogram[i];
    }
    let best = argmax64(&mct).unwrap_or(0) as i64 - 1;
    Ok(f64::from(min) + best as f64 * f64::from(range) / 255.0)
}

// ---------------------------------------------------------------------------
// Mixture of Gaussians

const MOG_MAX_PIXELS: usize = 512 * 512;

fn norm_pdf_f32(x: f32, location: f64, scale: f64) -> f64 {
    // scipy computes (x - loc) / scale in float32 for float32 data.
    let z = f64::from((x - location as f32) / scale as f32);
    if z.is_nan() {
        return f64::NAN;
    }
    if z.is_infinite() {
        return 0.0;
    }
    ((-(z * z)) / 2.0).exp() / (2.0 * PI).sqrt() / scale
}

fn norm_pdf_f64(x: f64, location: f64, scale: f64) -> f64 {
    let z = (x - location) / scale;
    if z.is_nan() {
        return f64::NAN;
    }
    if z.is_infinite() {
        return 0.0;
    }
    ((-(z * z)) / 2.0).exp() / (2.0 * PI).sqrt() / scale
}

struct Mixture {
    mean: [f64; 3],
    std: [f64; 3],
    prob: [f64; 3],
}

impl Mixture {
    fn fit(&mut self, data: &[f32]) {
        let m = data.len();
        let mut delta = 1.0_f64;
        while delta > 0.001 {
            let old_mean = self.mean;
            let mut weight: Vec<Vec<f64>> = (0..3)
                .map(|k| {
                    data.iter()
                        .map(|&x| self.prob[k] * norm_pdf_f32(x, self.mean[k], self.std[k]))
                        .collect()
                })
                .collect();
            let normalizer: Vec<f64> = (0..m)
                .map(|i| ((weight[0][i] + weight[1][i]) + weight[2][i]) + 0.000_000_000_001)
                .collect();
            for (k, w_inner) in weight.iter_mut().enumerate() {
                w_inner
                    .iter_mut()
                    .zip(&normalizer)
                    .for_each(|(w, n)| *w /= n);
                self.prob[k] = numpy_sum_f64(w_inner) / m as f64;
                let weighted: Vec<f64> = w_inner
                    .iter()
                    .zip(data)
                    .map(|(&w, &x)| w * f64::from(x))
                    .collect();
                self.mean[k] = numpy_sum_f64(&weighted) / (self.prob[k] * m as f64);
                // `data - class_mean[k]` stays float32.
                let centre = self.mean[k] as f32;
                let spread: Vec<f64> = w_inner
                    .iter()
                    .zip(data)
                    .map(|(&w, &x)| {
                        let d = x - centre;
                        w * f64::from(d * d)
                    })
                    .collect();
                self.std[k] =
                    (numpy_sum_f64(&spread) / (m as f64 * self.prob[k])).sqrt() + 0.000_001;
            }
            delta = ((-0.0 + (old_mean[0] - self.mean[0]).abs())
                + (old_mean[1] - self.mean[1]).abs())
                + (old_mean[2] - self.mean[2]).abs();
        }
    }
}

fn mog(mut cropped: Vec<f32>, object_fraction: f64) -> Result<f64, String> {
    let background_fraction = 1.0 - object_fraction;
    let smaller = object_fraction.min(background_fraction);
    if smaller <= 0.0 || smaller.is_nan() {
        return Err("MoG object fraction must be between 0 and 1, exclusive".into());
    }
    let mut count = cropped.len();
    if (count as f64) < 3.0 / smaller {
        return Ok(1.0);
    }
    if min32(&cropped) == max32(&cropped) {
        return Ok(f64::from(cropped[0]));
    }
    if count > MOG_MAX_PIXELS {
        let mut permutation: Vec<usize> = (0..count).collect();
        Mt19937::seed(0).shuffle(&mut permutation);
        cropped = permutation[..MOG_MAX_PIXELS]
            .iter()
            .map(|&i| cropped[i])
            .collect();
        count = MOG_MAX_PIXELS;
    }
    sort32(&mut cropped);
    let one_percent = count.div_ceil(100);
    let end = count.saturating_sub(one_percent);
    let cropped: Vec<f32> = if one_percent < end {
        cropped[one_percent..end].to_vec()
    } else {
        Vec::new()
    };
    let m = cropped.len();
    let pick = |fraction: f64| -> Result<f32, String> {
        cropped
            .get(round_half_even(fraction) as usize)
            .copied()
            .ok_or_else(|| "MoG pixel index is out of range, as in CellProfiler".to_owned())
    };
    let background_pixel = pick(m as f64 * background_fraction / 2.0)?;
    let object_pixel = pick(m as f64 * (1.0 - object_fraction / 2.0))?;
    let mut mixture = Mixture {
        mean: [
            f64::from(background_pixel),
            f64::from(background_pixel + object_pixel) / 2.0,
            f64::from(object_pixel),
        ],
        std: [0.15; 3],
        prob: [
            0.75 * background_fraction,
            1.0 / 4.0,
            0.75 * object_fraction,
        ],
    };
    // Coarse fit on a seeded permutation, then the fine fit on all pixels.
    let key: Vec<u32> = cropped
        .iter()
        .take(100)
        .flat_map(|v| v.to_le_bytes())
        .map(u32::from)
        .collect();
    let mut shuffled = cropped.clone();
    Mt19937::seed_array(&key).shuffle(&mut shuffled);
    mixture.fit(&shuffled[..m / 10]);
    mixture.fit(&cropped);

    let divisions = 10_000;
    let step = (mixture.mean[2] - mixture.mean[0]) / divisions as f64;
    let level: Vec<f64> = (0..divisions)
        .map(|i| i as f64 * step + mixture.mean[0])
        .collect();
    let gaussian: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            level
                .iter()
                .map(|&x| mixture.prob[k] * norm_pdf_f64(x, mixture.mean[k], mixture.std[k]))
                .collect()
        })
        .collect();
    let intermediate_is_object = (mixture.prob[1] + mixture.prob[2] - object_fraction).abs()
        < (mixture.prob[2] - object_fraction).abs();
    let gap: Vec<f64> = (0..divisions)
        .map(|i| {
            let (background, object) = if intermediate_is_object {
                (gaussian[0][i], gaussian[1][i] + gaussian[2][i])
            } else {
                (gaussian[0][i] + gaussian[1][i], gaussian[2][i])
            };
            (background - object).abs()
        })
        .collect();
    let index = argmin64(&gap).unwrap_or(0);
    Ok(level[index])
}
