//! CellProfiler 4.2.8 overlap scores for dense, non-overlapping label planes.

use std::collections::BTreeMap;

mod decimate;
mod emd;
mod kmeans;

pub use emd::{Decimation, Options as EmdOptions};

fn python_shape(shape: &[usize]) -> String {
    let text = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("({text})")
}

/// CellProfiler's `crop_image_similarly`: same-size inputs pass through,
/// and the smaller-side and no-crop-mask errors carry upstream's wording
/// (the Crop module itself is out of scope, so no crop mask ever exists).
pub fn crop_check(test: &[usize], image: &[usize]) -> Result<(), String> {
    if test == image {
        return Ok(());
    }
    if test.iter().zip(image).any(|(&t, &i)| t > i) {
        return Err(format!(
            "Image to be cropped is smaller: {} vs {}",
            python_shape(image),
            python_shape(test)
        ));
    }
    Err(
        "Images are of different size and no crop mask available. Use the Crop \
         and Align modules to match images of different sizes."
            .into(),
    )
}

/// Masked sides and labeled components shared by the metrics and the EMD.
pub(super) struct ImageOverlap {
    pub(super) rows: usize,
    pub(super) width: usize,
    pub(super) mask: Vec<bool>,
    pub(super) truth_labels: Vec<u32>,
    pub(super) test_labels: Vec<u32>,
}

pub(super) fn prepare_images(
    shape: &[usize],
    test_shape: &[usize],
    truth: &[f64],
    test: &[f64],
    truth_mask: Option<&[bool]>,
    test_mask: Option<&[bool]>,
) -> Result<ImageOverlap, String> {
    let width = grid(shape, truth.len(), true)?;
    crop_check(test_shape, shape)?;
    let mask =
        combined(truth_mask, test_mask, truth.len())?.unwrap_or_else(|| vec![true; truth.len()]);
    let masked_truth = masked_pixels(truth, &mask);
    let masked_test = masked_pixels(test, &mask);
    Ok(ImageOverlap {
        rows: truth.len() / width,
        width,
        mask,
        truth_labels: components(&masked_truth, width)
            .into_iter()
            .map(|x| x as u32)
            .collect(),
        test_labels: components(&masked_test, width)
            .into_iter()
            .map(|x| x as u32)
            .collect(),
    })
}

fn masked_pixels(pixels: &[f64], mask: &[bool]) -> Vec<f64> {
    pixels
        .iter()
        .zip(mask)
        .map(|(&p, &on)| if on { p } else { 0.0 })
        .collect()
}

fn combined(
    truth_mask: Option<&[bool]>,
    test_mask: Option<&[bool]>,
    length: usize,
) -> Result<Option<Vec<bool>>, String> {
    let combined = match (truth_mask, test_mask) {
        (None, None) => None,
        (truth, test) => {
            let mut mask = vec![true; length];
            if let Some(truth) = truth {
                if truth.len() != length {
                    return Err("mask pixels must match the image pixels".into());
                }
                for (m, &on) in mask.iter_mut().zip(truth) {
                    *m &= on;
                }
            }
            if let Some(test) = test {
                if test.len() != length {
                    return Err("mask pixels must match the image pixels".into());
                }
                for (m, &on) in mask.iter_mut().zip(test) {
                    *m &= on;
                }
            }
            Some(mask)
        }
    };
    Ok(combined)
}

pub fn image_emd(
    shape: &[usize],
    test_shape: &[usize],
    truth: &[f64],
    test: &[f64],
    truth_mask: Option<&[bool]>,
    test_mask: Option<&[bool]>,
    opts: EmdOptions,
) -> Result<f64, String> {
    let _ = grid(shape, truth.len(), true)?;
    if truth.len() != test.len() || truth.iter().chain(test).any(|&p| p != 0.0 && p != 1.0) {
        return Err("requires binary inputs on the same grid".into());
    }
    let overlap = prepare_images(shape, test_shape, truth, test, truth_mask, test_mask)?;
    emd::image_points(&overlap, &opts)
}

pub fn object_emd(
    shape: &[usize],
    truth: &[u32],
    test: &[u32],
    opts: EmdOptions,
) -> Result<f64, String> {
    let _ = grid(shape, truth.len(), false)?;
    if truth.len() != test.len() {
        return Err("requires label inputs on the same grid".into());
    }
    emd::object_points(shape, truth, test, &opts)
}

fn grid(shape: &[usize], len: usize, allow_volume: bool) -> Result<usize, String> {
    if (shape.len() == 2 || (allow_volume && shape.len() == 3))
        && !shape.contains(&0)
        && shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(len)
    {
        Ok(shape[shape.len() - 1])
    } else {
        Err("unsupported or empty input shape".into())
    }
}

fn components(pixels: &[f64], width: usize) -> Vec<usize> {
    let rows = pixels.len() / width;
    let mut labels = vec![0; pixels.len()];
    let mut pending = Vec::new();
    let mut id = 0;
    for (index, &pixel) in pixels.iter().enumerate() {
        if pixel == 0.0 || labels[index] != 0 {
            continue;
        }
        id += 1;
        labels[index] = id;
        pending.push(index);
        while let Some(p) = pending.pop() {
            let (row, col) = (p / width, p % width);
            for y in row.saturating_sub(1)..=(row + 1).min(rows - 1) {
                for x in col.saturating_sub(1)..=(col + 1).min(width - 1) {
                    let q = y * width + x;
                    if pixels[q] != 0.0 && labels[q] == 0 {
                        labels[q] = id;
                        pending.push(q);
                    }
                }
            }
        }
    }
    labels
}

#[derive(Default)]
struct Counts {
    truth: BTreeMap<usize, usize>,
    test: BTreeMap<usize, usize>,
    pairs: BTreeMap<(usize, usize), usize>,
}

impl Counts {
    fn new(truth: impl Iterator<Item = usize>, test: impl Iterator<Item = usize>) -> Self {
        let mut c = Self::default();
        for (a, b) in truth.zip(test) {
            *c.truth.entry(a).or_default() += 1;
            *c.test.entry(b).or_default() += 1;
            *c.pairs.entry((b, a)).or_default() += 1;
        }
        c
    }

    fn rand(&self, size: usize, omega: bool) -> (f64, f64) {
        fn choose2(n: usize) -> f64 {
            let n = n as f64;
            n * (n - 1.0) / 2.0
        }
        let total = choose2(size);
        let a: f64 = self.pairs.values().map(|&v| choose2(v)).sum();
        let truth: f64 = self.truth.values().map(|&v| choose2(v)).sum();
        let test: f64 = self.test.values().map(|&v| choose2(v)).sum();
        let rand = (total - (truth - a) - (test - a)) / total;
        let adjusted = if omega {
            // Object overlap uses the chance-adjusted Omega index. With one
            // label per pixel (including background), this is pair agreement.
            let chance = ((total - truth) * (total - test) + truth * test) / (total * total);
            (rand - chance) / (1.0 - chance)
        } else {
            let chance = truth * test;
            (a * total - chance) / ((truth + test) * total / 2.0 - chance)
        };
        (rand, adjusted)
    }
}

fn scores(
    precision: f64,
    recall: f64,
    rates: [f64; 4],
    rand: (f64, f64),
    binary: bool,
) -> [f64; 9] {
    let f1 = if binary && precision + recall == 0.0 {
        0.0
    } else {
        2.0 * (precision * recall) / (precision + recall)
    };
    [
        f1, precision, recall, rates[0], rates[1], rates[2], rates[3], rand.0, rand.1,
    ]
}

const NAMES: [&str; 9] = [
    "Ffactor",
    "Precision",
    "Recall",
    "TruePosRate",
    "FalsePosRate",
    "TrueNegRate",
    "FalseNegRate",
    "RandIndex",
    "AdjustedRandIndex",
];

/// Format output names using the suffix selected by the pipeline module.
pub fn columns(values: [f64; 9], suffix: &str) -> impl Iterator<Item = (String, f64)> + '_ {
    NAMES
        .into_iter()
        .zip(values)
        .map(move |(name, value)| (format!("Overlap_{name}_{suffix}"), value))
}

/// Compare same-grid binary planes or volumes. CellProfiler flattens
/// volumes to a stack of rows before labeling regions.
pub fn images(
    shape: &[usize],
    test_shape: &[usize],
    truth: &[f64],
    test: &[f64],
    truth_mask: Option<&[bool]>,
    test_mask: Option<&[bool]>,
) -> Result<[f64; 9], String> {
    let overlap = prepare_images(shape, test_shape, truth, test, truth_mask, test_mask)?;
    let mut confusion = [0; 4];
    for (p, (&a, &b)) in truth.iter().zip(test).enumerate() {
        if !overlap.mask[p] {
            continue;
        }
        confusion[2 * (a as usize) + b as usize] += 1;
    }
    let [tn, fp, fn_, tp] = confusion.map(|n| n as f64);
    let rate = |n, d| if d == 0.0 { 1.0 } else { n / d };
    let precision = rate(tp, tp + fp);
    let recall = rate(tp, tp + fn_);
    let rates = [
        recall,
        if fp + tn == 0.0 { 0.0 } else { fp / (fp + tn) },
        rate(tn, fp + tn),
        if tp + fn_ == 0.0 {
            0.0
        } else {
            fn_ / (tp + fn_)
        },
    ];
    let size = overlap.mask.iter().filter(|&&on| on).count();
    // Rand pairs come from the masked pixels only; an empty mask reports
    // NaN, matching the pinned module's empty test_labels branch.
    let rand = if size == 0 {
        (f64::NAN, f64::NAN)
    } else {
        let counts = Counts::new(
            overlap
                .truth_labels
                .iter()
                .zip(&overlap.mask)
                .filter(|&(_, &on)| on)
                .map(|(&x, _)| x as usize),
            overlap
                .test_labels
                .iter()
                .zip(&overlap.mask)
                .filter(|&(_, &on)| on)
                .map(|(&x, _)| x as usize),
        );
        counts.rand(size, false)
    };
    Ok(scores(precision, recall, rates, rand, true))
}

/// Compare two same-grid, non-overlapping 2D label arrays without EMD.
pub fn objects(shape: &[usize], truth: &[u32], test: &[u32]) -> Result<[f64; 9], String> {
    grid(shape, truth.len(), false)?;
    if truth.len() != test.len() {
        return Err("requires label inputs on the same grid".into());
    }
    let c = Counts::new(
        truth.iter().map(|&x| x as usize),
        test.iter().map(|&x| x as usize),
    );
    let mut dominant = BTreeMap::new();
    let mut strongest = BTreeMap::new();
    for (&(test, truth), &count) in &c.pairs {
        if truth != 0 && test != 0 {
            best(&mut dominant, test, truth, count);
            best(&mut strongest, truth, test, count);
        }
    }
    let mut claims = BTreeMap::new();
    for &(id, _) in dominant.values() {
        *claims.entry(id).or_insert(0) += 1;
    }
    let (mut tp, mut fp, mut fn_) = (0, 0, 0);
    for (&id, &count) in c.test.iter().filter(|&(&id, _)| id != 0) {
        if let Some(&(matched, original)) = dominant.get(&id) {
            let keep = |label| {
                claims.get(&label).copied().unwrap_or(0) < 2
                    || dominant[&id].0 != label
                    || strongest[&label].0 == id
            };
            if keep(matched) {
                tp += original;
            }
            fn_ += c.truth[&matched] - original;
            fp += c
                .pairs
                .range((id, 1)..=(id, usize::MAX))
                .filter_map(|(&(_, label), &n)| (label != matched && keep(label)).then_some(n))
                .sum::<usize>();
        } else {
            // CellProfiler adds unmatched test pixels to its FN count.
            fn_ += count;
        }
    }
    let total = truth.len();
    let tn = total.saturating_sub(tp + fp + fn_) as f64;
    let (tp, fp, fn_) = (tp as f64, fp as f64, fn_ as f64);
    let truth_area = (total - c.truth.get(&0).copied().unwrap_or(0)) as f64;
    let rates = [
        tp / (fn_ + tp),
        fp / (fp + tn),
        tn / (fp + tn),
        fn_ / (fn_ + tp),
    ];
    Ok(scores(
        tp / (tp + fp),
        tp / truth_area,
        rates,
        c.rand(total, true),
        false,
    ))
}

fn best(map: &mut BTreeMap<usize, (usize, usize)>, key: usize, candidate: usize, count: usize) {
    let value = map.entry(key).or_insert((candidate, count));
    if count > value.1 {
        *value = (candidate, count);
    }
}
