//! Basic CellProfiler 4.2.8 Distance Watershed on ZYX volumes.
//! Regional maxima, seed grouping and flooding follow mahotas 1.4.18 (MIT/BSD;
//! see `LICENSE-mahotas`). This flood is not the scikit-image Markers flood.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::declump::edt_1d;
use super::watershed::relabel;
use super::OTSU_FLOAT_BINS;
use crate::{coords, shifted};

const FACES: [[isize; 3]; 6] = [
    [-1, 0, 0],
    [0, -1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [0, 1, 0],
    [1, 0, 0],
];

/// Threshold, compute the Euclidean distance to background, derive peaks, and
/// flood a finite grayscale volume. The footprint is the width of the cube
/// used for regional maxima. Output IDs are assigned in raster order.
pub fn distance_watershed(
    surface: &[f64],
    shape: &[usize; 3],
    footprint: usize,
) -> Result<Vec<u32>, String> {
    distance_watershed_with_options(surface, shape, footprint, 1, false)
}

/// Basic Distance Watershed with CellProfiler's XY-only downsampling setting.
/// Zero-padded local means feed the coarse segmentation; its labels are
/// resized back to the original ZYX grid before connected-component labeling.
/// Pass `float32` for pixels that were stored as float32 in CellProfiler.
pub fn distance_watershed_with_options(
    surface: &[f64],
    shape: &[usize; 3],
    footprint: usize,
    downsample: usize,
    float32: bool,
) -> Result<Vec<u32>, String> {
    let (labels, _) = distance_first_pass(surface, shape, footprint, downsample, float32)?;
    Ok(relabel(&labels, shape))
}

pub(super) fn distance_first_pass(
    surface: &[f64],
    shape: &[usize; 3],
    footprint: usize,
    downsample: usize,
    float32: bool,
) -> Result<(Vec<u32>, f64), String> {
    let length = shape
        .iter()
        .try_fold(1usize, |n, &axis| n.checked_mul(axis));
    if length != Some(surface.len()) || surface.is_empty() || surface.len() > i32::MAX as usize {
        return Err(
            "Distance Watershed requires a nonempty ZYX grid matching the data length".into(),
        );
    }
    if footprint == 0 || footprint > i32::MAX as usize {
        return Err("Distance Watershed requires a positive footprint fitting int32".into());
    }
    if !(1..=i32::MAX as usize).contains(&downsample) {
        return Err(
            "Distance Watershed requires a positive downsample factor fitting int32".into(),
        );
    }
    if surface.iter().any(|p| !p.is_finite()) {
        return Err("Distance Watershed requires finite pixels".into());
    }
    let precision = |v: f64| if float32 { f64::from(v as f32) } else { v };
    if downsample == 1 {
        Ok(coarse_labels(surface, shape, footprint, precision))
    } else {
        let (pixels, coarse_shape) = downscale_xy(surface, *shape, downsample, precision);
        let (mut labels, threshold) = coarse_labels(&pixels, &coarse_shape, footprint, precision);
        // The reference casts its nearest-neighbor output to uint16.
        for id in &mut labels {
            *id = u32::from(*id as u16);
        }
        Ok((resize_labels_xy(&labels, coarse_shape, *shape), threshold))
    }
}

fn coarse_labels(
    surface: &[f64],
    shape: &[usize; 3],
    footprint: usize,
    precision: impl Fn(f64) -> f64,
) -> (Vec<u32>, f64) {
    let threshold = otsu(surface, &precision);
    let foreground: Vec<_> = surface
        .iter()
        .map(|&pixel| precision(pixel) > threshold)
        .collect();
    if !foreground.iter().any(|&value| value) {
        return (vec![0; surface.len()], threshold);
    }
    // Every voxel is a seed at width one, and the 16-cube grouping joins
    // all of them. Only the final connected components of foreground remain.
    if footprint == 1 {
        return (foreground.into_iter().map(u32::from).collect(), threshold);
    }
    let distances = distance_transform(&foreground, shape);
    let max = distances.iter().copied().fold(0.0, f64::max);
    let distances: Vec<u8> = distances
        .into_iter()
        .map(|d| (d * (255.0 / max)) as u8)
        .collect();
    let peaks = regional_maxima(&distances, shape, footprint);
    let markers = group_peaks(&peaks, shape);
    let mut labels = flood(&distances, markers, shape);
    for (label, inside) in labels.iter_mut().zip(foreground) {
        if !inside {
            *label = 0;
        }
    }
    (labels, threshold)
}

// skimage.threshold_otsu counts into the actual NumPy histogram edges, then
// stores counts and cumulative weights as float32 even for float64 pixels.
fn otsu(pixels: &[f64], p: impl Fn(f64) -> f64) -> f64 {
    let (low, high) = pixels
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(p(v)), b.max(p(v)))
        });
    if low == high {
        return low;
    }
    let width = (high - low) / OTSU_FLOAT_BINS as f64;
    let edges: [f64; OTSU_FLOAT_BINS + 1] = std::array::from_fn(|i| {
        if i == OTSU_FLOAT_BINS {
            high
        } else {
            p(low + i as f64 * width)
        }
    });
    let centers: [f64; OTSU_FLOAT_BINS] =
        std::array::from_fn(|i| p(p(edges[i] + edges[i + 1]) / 2.0));
    let mut counts = [0_u32; OTSU_FLOAT_BINS];
    for &pixel in pixels {
        let i = edges.partition_point(|&edge| edge <= p(pixel)) - 1;
        counts[i.min(OTSU_FLOAT_BINS - 1)] += 1;
    }
    let mut left = [(0.0_f32, 0.0_f64); OTSU_FLOAT_BINS];
    let mut right = [(0.0_f32, 0.0_f64); OTSU_FLOAT_BINS];
    for (table, reverse) in [(&mut left, false), (&mut right, true)] {
        let (mut weight, mut total) = (0.0_f32, 0.0);
        for idx in 0..OTSU_FLOAT_BINS {
            let i = if reverse {
                OTSU_FLOAT_BINS - 1 - idx
            } else {
                idx
            };
            let count = counts[i] as f32;
            weight += count;
            total = p(total + p(f64::from(count) * centers[i]));
            table[i] = (weight, p(total / f64::from(weight)));
        }
    }
    let mut best = (f64::NEG_INFINITY, low);
    for i in 0..OTSU_FLOAT_BINS - 1 {
        let (lw, lm) = left[i];
        let (rw, rm) = right[i + 1];
        let delta = p(lm - rm);
        let var = p(f64::from(lw * rw) * p(delta * delta));
        if var > best.0 {
            best = (var, centers[i]);
        }
    }
    best.1
}

fn downscale_xy(
    surface: &[f64],
    shape: [usize; 3],
    factor: usize,
    p: impl Fn(f64) -> f64,
) -> (Vec<f64>, [usize; 3]) {
    let [depth, rows, cols] = shape;
    let coarse_rows = rows.div_ceil(factor);
    let coarse_cols = cols.div_ceil(factor);
    let mut output = Vec::with_capacity(depth * coarse_rows * coarse_cols);
    // Include implicit zero padding in the divisor. Iterate only over real
    // samples so even a factor larger than the field never allocates padding.
    let area = (factor as f64).powi(2);
    for plane in surface.chunks_exact(rows * cols) {
        for y in (0..rows).step_by(factor) {
            for x in (0..cols).step_by(factor) {
                let width = factor.min(cols - x);
                let height = factor.min(rows - y);
                let pixel = |dy: usize, dx: usize| {
                    if dy < height && dx < width {
                        p(plane[(y + dy) * cols + x + dx])
                    } else {
                        0.0
                    }
                };
                // The NumPy iterator groups contiguous reductions. With one
                // block across X it can also flatten the rows into that group.
                let f = factor as u64;
                let sum = if coarse_cols == 1 {
                    pairwise_sum(
                        f * f,
                        f,
                        height as u64,
                        width as u64,
                        &|i| pixel((i / f) as usize, (i % f) as usize),
                        &p,
                    )
                } else {
                    (0..height).fold(0.0, |sum, row| {
                        p(sum
                            + pairwise_sum(f, f, 1, width as u64, &|i| pixel(row, i as usize), &p))
                    })
                };
                output.push(p(sum / area));
            }
        }
    }
    (output, [depth, coarse_rows, coarse_cols])
}

fn pairwise_sum(
    len: u64,
    stride: u64,
    height: u64,
    width: u64,
    value: &impl Fn(u64) -> f64,
    p: &impl Fn(f64) -> f64,
) -> f64 {
    fn sum(
        start: u64,
        len: u64,
        next_value: &impl Fn(u64, u64) -> bool,
        value: &impl Fn(u64) -> f64,
        p: &impl Fn(f64) -> f64,
    ) -> f64 {
        if !next_value(start, start + len) {
            return 0.0;
        }
        match len {
            0..=7 => (start..start + len).fold(-0.0, |s, i| p(s + value(i))),
            8..=128 => {
                let mut lanes = std::array::from_fn::<_, 8, _>(|i| value(start + i as u64));
                let full = len / 8 * 8;
                for offset in (8..full).step_by(8) {
                    for (lane, s) in lanes.iter_mut().enumerate() {
                        *s = p(*s + value(start + offset + lane as u64));
                    }
                }
                let [a, b, c, d, e, f, g, h] = lanes;
                let total = p(p(p(a + b) + p(c + d)) + p(p(e + f) + p(g + h)));
                (full..len).fold(total, |s, i| p(s + value(start + i)))
            }
            _ => {
                let pivot = len / 2 / 8 * 8;
                p(sum(start, pivot, next_value, value, p)
                    + sum(start + pivot, len - pivot, next_value, value, p))
            }
        }
    }
    // Stop before recursing through virtual padding. Pass the range end
    // so very large factors do not visit each padded sample.
    fn has_value(start: u64, end: u64, stride: u64, height: u64, width: u64) -> bool {
        start / stride < height && (start % stride < width || end > (start / stride + 1) * stride)
    }
    sum(
        0,
        len,
        &|start, end| has_value(start, end, stride, height, width),
        value,
        p,
    )
}

fn resize_labels_xy(labels: &[u32], coarse: [usize; 3], shape: [usize; 3]) -> Vec<u32> {
    fn nearest(coarse: usize, original: usize) -> Vec<usize> {
        // scipy.ndimage.zoom with grid_mode=True (the order-0 resize path).
        let scale = coarse as f64 / original as f64;
        (0..original)
            .map(|i| {
                let center = (i as f64 + 0.5) * scale - 0.5;
                ((center + 0.5).floor() as usize).min(coarse - 1)
            })
            .collect()
    }
    let ys = nearest(coarse[1], shape[1]);
    let xs = nearest(coarse[2], shape[2]);
    let mut output = Vec::with_capacity(shape.iter().product());
    for plane in labels.chunks_exact(coarse[1] * coarse[2]) {
        for &y in &ys {
            for &x in &xs {
                // CellProfiler casts the resized labels to uint16.
                output.push(u32::from(plane[y * coarse[2] + x] as u16));
            }
        }
    }
    output
}

pub(super) fn distance_transform(foreground: &[bool], shape: &[usize; 3]) -> Vec<f64> {
    let sentinel = shape.iter().map(|&axis| (axis as f64).powi(2)).sum::<f64>() + 1.0;
    let mut values: Vec<_> = foreground
        .iter()
        .map(|&value| if value { sentinel } else { 0.0 })
        .collect();
    let strides = [shape[1] * shape[2], shape[2], 1];
    for (&length, stride) in shape.iter().zip(strides) {
        let mut line = vec![0.0; length];
        for block in (0..values.len()).step_by(length * stride) {
            for offset in 0..stride {
                let start = block + offset;
                for (i, value) in line.iter_mut().enumerate() {
                    *value = values[start + i * stride];
                }
                for (i, value) in edt_1d(&line).into_iter().enumerate() {
                    values[start + i * stride] = value;
                }
            }
        }
    }
    values.into_iter().map(f64::sqrt).collect()
}

fn box_neighbors(
    i: usize,
    shape: &[usize; 3],
    before: usize,
    after: usize,
) -> impl Iterator<Item = usize> {
    let [z, y, x] = coords(i, shape);
    let bounds = |coordinate: usize, limit: usize| {
        coordinate.saturating_sub(before)..=coordinate.saturating_add(after).min(limit - 1)
    };
    let [zs, ys, xs] = [
        bounds(z, shape[0]),
        bounds(y, shape[1]),
        bounds(x, shape[2]),
    ];
    let [_, rows, cols] = *shape;
    zs.flat_map(move |a| {
        let xs = xs.clone();
        ys.clone()
            .flat_map(move |b| xs.clone().map(move |c| (a * rows + b) * cols + c))
    })
}

fn regional_maxima(values: &[u8], shape: &[usize; 3], footprint: usize) -> Vec<bool> {
    // Even footprints are asymmetric: width 4 samples offsets -2..=1.
    let (before, after) = (footprint / 2, (footprint - 1) / 2);
    let mut peaks: Vec<bool> = values
        .iter()
        .enumerate()
        .map(|(i, &value)| box_neighbors(i, shape, before, after).all(|j| values[j] <= value))
        .collect();
    // Eliminate local maxima connected to a non-maximum at the same level.
    // Scan in raster order and clear in place, as mahotas does.
    let mut pending = Vec::new();
    for (i, &value) in values.iter().enumerate() {
        if peaks[i]
            && box_neighbors(i, shape, before, after).any(|j| !peaks[j] && values[j] >= value)
        {
            peaks[i] = false;
            pending.push(i);
            while let Some(p) = pending.pop() {
                for j in box_neighbors(p, shape, before, after) {
                    if peaks[j] {
                        peaks[j] = false;
                        pending.push(j);
                    }
                }
            }
        }
    }
    peaks
}

fn group_peaks(peaks: &[bool], shape: &[usize; 3]) -> Vec<u32> {
    // mahotas.label joins pairs using a full 16³ footprint, offset -8..=7.
    // A pair is joined if either directed offset is present. Union all pairs
    // before numbering components by their first voxel.
    let mut parents: Vec<_> = (0..peaks.len()).collect();
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    for (i, &peak) in peaks.iter().enumerate() {
        if !peak {
            continue;
        }
        for j in box_neighbors(i, shape, 8, 7) {
            if !peaks[j] || i == j {
                continue;
            }
            let a = root(&mut parents, i);
            let b = root(&mut parents, j);
            parents[a] = b;
        }
    }
    let mut markers = vec![0; peaks.len()];
    let mut ids = vec![0; peaks.len()];
    let mut next = 0;
    for (i, &peak) in peaks.iter().enumerate() {
        if !peak {
            continue;
        }
        let r = root(&mut parents, i);
        if ids[r] == 0 {
            next += 1;
            ids[r] = next;
        }
        markers[i] = ids[r];
    }
    markers
}

fn flood(distances: &[u8], mut labels: Vec<u32>, shape: &[usize; 3]) -> Vec<u32> {
    // Higher distance means lower inverted height. Equal heights use FIFO;
    // mahotas assigns a voxel at enqueue time and floods through background.
    let mut pending = BinaryHeap::new();
    let mut age = 0usize;
    let mut enqueue = |i, queue: &mut BinaryHeap<_>| {
        queue.push((distances[i], Reverse(age), i));
        age += 1;
    };
    for (i, &label) in labels.iter().enumerate() {
        if label != 0 {
            enqueue(i, &mut pending);
        }
    }
    while let Some((_, _, i)) = pending.pop() {
        for j in FACES.iter().filter_map(|&d| shifted(i, shape, d)) {
            if labels[j] == 0 {
                labels[j] = labels[i];
                enqueue(j, &mut pending);
            }
        }
    }
    labels
}
