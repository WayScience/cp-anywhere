//! Declumping after the initial CellProfiler 4.2.8 Watershed flood.

use super::distance_watershed::{distance_first_pass, distance_transform};
use super::watershed::{flood, relabel, relabel_connected, MarkerWatershedOptions};
use crate::{coords, numpy_argsort};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Footprint {
    Ball,
    Cube,
    Octahedron,
}

#[derive(Deserialize)]
pub struct Declump {
    pub sigma: f64,
    pub min_distance: usize,
    pub threshold_rel: f64,
    pub exclude_border: usize,
    pub max_seeds: Option<usize>,
    pub footprint: Footprint,
    pub footprint_size: usize,
}

/// Grayscale reference pixels after CellProfiler's image conversion.
#[derive(Clone, Copy)]
pub struct Reference<'a> {
    pub pixels: &'a [f64],
    pub float32: bool,
}

pub struct DeclumpPass<'a> {
    pub settings: &'a Declump,
    pub connectivity: usize,
    pub reference: Option<Reference<'a>>,
}

/// Refine initial labels with peaks from their foreground distance transform.
/// The second flood uses the nonzero input pixels, not the first flood's mask.
pub fn refine_markers(
    pixels: &[f64],
    first: &[u32],
    shape: &[usize; 3],
    pass: DeclumpPass<'_>,
) -> Result<Vec<u32>, String> {
    let mask: Vec<_> = pixels.iter().map(|&p| p != 0.0).collect();
    refine(&mask, first, shape, pass)
}

/// Run Distance Watershed, then refine it at the original ZYX resolution.
pub fn refine_distance(
    pixels: &[f64],
    shape: &[usize; 3],
    footprint: usize,
    downsample: usize,
    float32: bool,
    pass: DeclumpPass<'_>,
) -> Result<Vec<u32>, String> {
    let (first, threshold) = distance_first_pass(pixels, shape, footprint, downsample, float32)?;
    let first = relabel(&first, shape);
    // Upsampled labels set peak locations. The original pixels thresholded
    // at the coarse Otsu cutoff limit the follow-up flood.
    let mask: Vec<_> = pixels
        .iter()
        .map(|&pixel| {
            let value = if float32 {
                f64::from(pixel as f32)
            } else {
                pixel
            };
            value > threshold
        })
        .collect();
    refine(&mask, &first, shape, pass)
}

fn refine(
    mask: &[bool],
    first: &[u32],
    shape: &[usize; 3],
    pass: DeclumpPass<'_>,
) -> Result<Vec<u32>, String> {
    let config = pass.settings;
    if shape.iter().try_fold(1usize, |n, &s| n.checked_mul(s)) != Some(mask.len())
        || mask.is_empty()
        || mask.len() != first.len()
        || !config.sigma.is_finite()
        || !(0.0..=i32::MAX as f64 / 4.0).contains(&config.sigma)
        || !config.threshold_rel.is_finite()
        || config.threshold_rel < 0.0
        || config.footprint_size == 0
        || config.footprint_size > i32::MAX as usize
    {
        return Err("invalid advanced Watershed grid or settings".into());
    }
    if let Some(reference) = pass.reference {
        if reference.pixels.len() != mask.len() {
            return Err("reference image must have the surface shape".into());
        }
        if reference.pixels.iter().any(|value| !value.is_finite()) {
            return Err("reference image must have finite pixels".into());
        }
    }
    let foreground: Vec<_> = first.iter().map(|&id| id != 0).collect();
    let distance = if foreground.iter().all(|&v| v) {
        // SciPy's EDT uses a virtual background voxel at (-1, 0, 0)
        // when the entire volume is foreground.
        (0..first.len())
            .map(|i| {
                let [z, y, x] = coords(i, shape);
                ((z as f64 + 1.0).powi(2) + (y as f64).powi(2) + (x as f64).powi(2)).sqrt()
            })
            .collect()
    } else {
        distance_transform(&foreground, shape)
    };
    let max = distance.iter().copied().fold(0.0, f64::max);
    let peaks = select_peaks(&distance, shape, max, config);
    let seeds = dilate_seeds(&peaks, shape, first.len(), config);
    let mut markers = relabel_connected(&seeds, shape, 1);
    let width = if first.iter().copied().max().unwrap_or(0) < u32::from(u16::MAX) {
        u32::from(u16::MAX)
    } else {
        u32::MAX
    };
    for marker in &mut markers {
        *marker &= width;
    }
    let (mut surface, float32) = match pass.reference {
        Some(reference) => (intensity_surface(reference), reference.float32),
        None => (distance.iter().map(|&d| max - d).collect(), false),
    };
    smooth(&mut surface, shape, config.sigma, float32);
    let mut labels = flood(
        &surface,
        &markers,
        Some(mask),
        shape,
        MarkerWatershedOptions {
            connectivity: pass.connectivity,
            ..MarkerWatershedOptions::default()
        },
    )?;
    // CellProfiler assigns negative seed IDs into unsigned storage and
    // shifts the flooded unsigned array in place. Preserve the resulting
    // wrap, even when it turns a nonzero basin into background.
    let encode = |id: u32| id.wrapping_neg() & width;
    let shift = labels
        .iter()
        .map(|&id| encode(id))
        .min()
        .unwrap_or(0)
        .wrapping_add(1);
    for id in &mut labels {
        if *id != 0 {
            *id = encode(*id).wrapping_add(shift) & width;
        }
    }
    Ok(relabel(&labels, shape))
}

fn intensity_surface(reference: Reference<'_>) -> Vec<f64> {
    let min = reference
        .pixels
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    reference
        .pixels
        .iter()
        .map(|&value| {
            if reference.float32 {
                let shifted = value as f32 - min as f32;
                f64::from(1.0_f32 - shifted)
            } else {
                1.0 - (value - min)
            }
        })
        .collect()
}

fn select_peaks(values: &[f64], shape: &[usize; 3], max: f64, config: &Declump) -> Vec<usize> {
    let radius = config.min_distance;
    let maxima = if radius == 0 {
        values.to_vec()
    } else {
        axis_passes(values.to_vec(), shape, |line, i| {
            let low = i.saturating_sub(radius);
            let high = i.saturating_add(radius).min(line.len - 1);
            (low..=high)
                .map(|j| line.get(j))
                .fold(f64::NEG_INFINITY, f64::max)
        })
    };
    if radius != 0 && values.len() > 1 && values == maxima {
        return Vec::new();
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let threshold = min.max(max * config.threshold_rel);
    let candidates: Vec<_> = values
        .iter()
        .zip(maxima)
        .enumerate()
        .filter_map(|(i, (&v, local_max))| {
            (v > threshold
                && v == local_max
                && coords(i, shape).iter().zip(shape).all(|(&p, &n)| {
                    p >= config.exclude_border && n - 1 - p >= config.exclude_border
                }))
            .then_some(i)
        })
        .collect();
    let keys: Vec<_> = candidates.iter().map(|&i| -values[i]).collect();
    let mut peaks = Vec::new();
    let mut blocked = vec![false; values.len()];
    for j in numpy_argsort(&keys) {
        let i = candidates[j];
        if config.max_seeds == Some(peaks.len()) {
            break;
        }
        if !blocked[i] {
            peaks.push(i);
            if radius > 1 {
                let rr = isize::try_from(radius - 1).unwrap_or(isize::MAX);
                for_box(i, shape, -rr, rr, |q, _| blocked[q] = true);
            }
        }
    }
    peaks
}

fn dilate_seeds(peaks: &[usize], shape: &[usize; 3], length: usize, config: &Declump) -> Vec<u32> {
    let size = config.footprint_size as isize;
    let (lo, hi) = match config.footprint {
        Footprint::Cube => (-(size / 2), (size - 1) / 2),
        _ => (-size, size),
    };
    let mut seeds = vec![0; length];
    for &peak in peaks {
        for_box(peak, shape, lo, hi, |i, d| {
            let inside = match config.footprint {
                Footprint::Cube => true,
                Footprint::Ball => {
                    d.iter().map(|&d| (d as f64).powi(2)).sum::<f64>() <= (size as f64).powi(2)
                }
                Footprint::Octahedron => {
                    d.iter().map(|d| d.unsigned_abs()).sum::<usize>() <= size as usize
                }
            };
            if inside {
                seeds[i] = 1;
            }
        });
    }
    seeds
}

fn for_box(
    i: usize,
    shape: &[usize; 3],
    lo: isize,
    hi: isize,
    mut visit: impl FnMut(usize, [isize; 3]),
) {
    let origin = coords(i, shape).map(|x| x as isize);
    let [z, y, x] =
        std::array::from_fn(|a| lo.max(-origin[a])..=hi.min(shape[a] as isize - 1 - origin[a]));
    for dz in z {
        for dy in y.clone() {
            for dx in x.clone() {
                let [zz, yy, xx] = std::array::from_fn(|a| (origin[a] + [dz, dy, dx][a]) as usize);
                visit((zz * shape[1] + yy) * shape[2] + xx, [dz, dy, dx]);
            }
        }
    }
}

struct Line<'a> {
    pixels: &'a [f64],
    start: usize,
    stride: usize,
    len: usize,
}

impl Line<'_> {
    fn get(&self, i: usize) -> f64 {
        self.pixels[self.start + i * self.stride]
    }
}

fn axis_passes(
    mut values: Vec<f64>,
    shape: &[usize; 3],
    apply: impl Fn(&Line<'_>, usize) -> f64,
) -> Vec<f64> {
    let mut output = vec![0.0; values.len()];
    for (&len, stride) in shape.iter().zip([shape[1] * shape[2], shape[2], 1]) {
        for (index, dest) in output.iter_mut().enumerate() {
            let i = (index / stride) % len;
            let line = Line {
                pixels: &values,
                start: index - i * stride,
                stride,
                len,
            };
            *dest = apply(&line, i);
        }
        std::mem::swap(&mut values, &mut output);
    }
    values
}

fn smooth(values: &mut Vec<f64>, shape: &[usize; 3], sigma: f64, float32: bool) {
    if sigma <= 1e-15 {
        return;
    }
    let kernel = super::gaussian_kernel_1d(sigma);
    let radius = kernel.len() / 2;
    *values = axis_passes(std::mem::take(values), shape, |line, i| {
        let mut total = line.get(i) * kernel[radius];
        // scipy.ndimage.correlate1d pairs symmetric samples, furthest first.
        for (j, &weight) in kernel[..radius].iter().enumerate() {
            let d = radius - j;
            total += (line.get(i.saturating_sub(d)) + line.get((i + d).min(line.len - 1))) * weight;
        }
        // SciPy correlates in double precision, then stores each axis pass
        // in the dtype of the input surface.
        if float32 {
            f64::from(total as f32)
        } else {
            total
        }
    });
}
