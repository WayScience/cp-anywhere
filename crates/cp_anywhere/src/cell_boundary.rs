//! Boundary checks on whole-cell masks, shared by Rust, Python and WASM.
//!
//! These are experimental mask checks. `scripts/parity/cell_boundary_reference.py`
//! is the specification: each function repeats its float64 steps in the same
//! order. Logs, exponentials and hypotenuses use `libm`, so native and WASM
//! builds agree bit for bit.
//!
//! The checks look at one field at a time with the nuclei held fixed:
//!
//! * `missed`: signal within `reach_px` outside the cell, over all nearby signal.
//! * `spill`: share of the cell that is not signal.
//! * `inner`: mean log-intensity gradient inside the cell, over the image mean.
//! * `edge_hi`: share of the cell's outer edge that sits on a steep gradient.
//!
//! Signal is every pixel above the Otsu cut of the log image. Cells that touch
//! the image border are left out, because the field cuts them off.

use std::collections::{BTreeMap, BTreeSet};

const HISTOGRAM_BINS: usize = 256;
const LOG_FLOOR: f64 = 1e-4;
const MATCH_IOU: f64 = 0.5;
const MAJORITY: f64 = 0.5;
const MIN_PIECE: f64 = 0.1;
const MIN_CROWDED_NUCLEI: usize = 3;
const FOUR: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Per-cell checks for one field. Every vector is indexed like `ids`.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldChecks {
    pub ids: Vec<u32>,
    /// Another nucleus lies within the spacing, so the cell likely touches one.
    pub crowded: Vec<bool>,
    pub missed: Vec<f64>,
    pub spill: Vec<f64>,
    /// NaN when the cell has no interior pixels.
    pub inner: Vec<f64>,
    /// NaN when the cell has no outer edge.
    pub edge_hi: Vec<f64>,
}

/// How each reference cell fared. Every vector is indexed like `ids`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceMatches {
    pub ids: Vec<u32>,
    pub touching: Vec<bool>,
    pub matched: Vec<bool>,
    pub split: Vec<bool>,
    pub merged: Vec<bool>,
}

fn check_shape(len: usize, rows: usize, cols: usize, name: &str) -> Result<(), String> {
    if rows == 0 || cols == 0 || len != rows * cols {
        return Err(format!("{name} must have rows * cols pixels"));
    }
    Ok(())
}

fn at(rows: usize, cols: usize, y: usize, x: usize, dy: isize, dx: isize) -> Option<usize> {
    let ny = y.checked_add_signed(dy)?;
    let nx = x.checked_add_signed(dx)?;
    (ny < rows && nx < cols).then_some(ny * cols + nx)
}

fn border_ids(labels: &[u32], rows: usize, cols: usize) -> BTreeSet<u32> {
    let mut found = BTreeSet::new();
    for x in 0..cols {
        found.insert(labels[x]);
        found.insert(labels[(rows - 1) * cols + x]);
    }
    for y in 0..rows {
        found.insert(labels[y * cols]);
        found.insert(labels[y * cols + cols - 1]);
    }
    found.remove(&0);
    found
}

fn touching_ids(labels: &[u32], rows: usize, cols: usize) -> BTreeSet<u32> {
    let mut found = BTreeSet::new();
    for y in 0..rows {
        for x in 0..cols {
            let label = labels[y * cols + x];
            if label == 0 {
                continue;
            }
            for (dy, dx) in FOUR {
                if let Some(index) = at(rows, cols, y, x, dy, dx) {
                    let other = labels[index];
                    if other != 0 && other != label {
                        found.insert(label);
                    }
                }
            }
        }
    }
    found
}

/// Cell IDs that do not touch the image border, and whether each touches
/// another cell, in ascending ID order.
pub fn cell_classes(
    labels: &[u32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u32>, Vec<bool>), String> {
    check_shape(labels.len(), rows, cols, "labels")?;
    let border = border_ids(labels, rows, cols);
    let touching = touching_ids(labels, rows, cols);
    let present: BTreeSet<u32> = labels.iter().copied().filter(|&l| l != 0).collect();
    let ids: Vec<u32> = present.difference(&border).copied().collect();
    let flags = ids.iter().map(|id| touching.contains(id)).collect();
    Ok((ids, flags))
}

/// Otsu cut of `ln(max(image, 1e-4))`, as an intensity. Infinite if the image is
/// flat or empty. Bins are `floor((v - lo) * 256 / (hi - lo))`, capped at 255.
pub fn otsu_cut(image: &[f64]) -> f64 {
    let values: Vec<f64> = image
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| libm::log(v.max(LOG_FLOOR)))
        .collect();
    let (Some(lo), Some(hi)) = (
        values.iter().copied().reduce(f64::min),
        values.iter().copied().reduce(f64::max),
    ) else {
        return f64::INFINITY;
    };
    if lo == hi {
        return f64::INFINITY;
    }
    let mut hist = [0.0_f64; HISTOGRAM_BINS];
    for &v in &values {
        let bin = (((v - lo) * HISTOGRAM_BINS as f64) / (hi - lo)).floor();
        hist[(bin as usize).min(HISTOGRAM_BINS - 1)] += 1.0;
    }
    let total = values.len() as f64;
    let width = hi - lo;
    let mut omega = [0.0_f64; HISTOGRAM_BINS];
    let mut mean = [0.0_f64; HISTOGRAM_BINS];
    let (mut w_sum, mut m_sum) = (0.0, 0.0);
    for k in 0..HISTOGRAM_BINS {
        let weight = hist[k] / total;
        let center = lo + ((k as f64 + 0.5) * width) / HISTOGRAM_BINS as f64;
        w_sum += weight;
        m_sum += weight * center;
        omega[k] = w_sum;
        mean[k] = m_sum;
    }
    let (mut best, mut best_bin) = (-1.0_f64, 0_usize);
    for k in 0..HISTOGRAM_BINS - 1 {
        let w0 = omega[k];
        if w0 <= 0.0 || w0 >= 1.0 {
            continue;
        }
        let d = mean[HISTOGRAM_BINS - 1] * w0 - mean[k];
        let between = d * d / (w0 * (1.0 - w0));
        if between > best {
            best = between;
            best_bin = k;
        }
    }
    libm::exp(lo + (((best_bin + 1) as f64) * width) / HISTOGRAM_BINS as f64)
}

/// Each empty pixel takes the largest label among its four neighbors, for
/// `steps` rounds. Stops early once nothing changes.
fn grow(labels: &[u32], rows: usize, cols: usize, steps: usize) -> Vec<u32> {
    let mut grown = labels.to_vec();
    let mut next = grown.clone();
    for _ in 0..steps {
        let mut changed = false;
        for y in 0..rows {
            for x in 0..cols {
                let index = y * cols + x;
                if grown[index] != 0 {
                    continue;
                }
                let best = FOUR
                    .iter()
                    .filter_map(|&(dy, dx)| at(rows, cols, y, x, dy, dx))
                    .map(|i| grown[i])
                    .max()
                    .unwrap_or(0);
                next[index] = best;
                changed |= best != 0;
            }
        }
        if !changed {
            break;
        }
        std::mem::swap(&mut grown, &mut next);
        next.clone_from(&grown);
    }
    grown
}

fn clamp(value: isize, limit: usize) -> usize {
    value.clamp(0, limit as isize - 1) as usize
}

/// Magnitude of the central-difference gradient of the 3x3-smoothed log image.
/// Out-of-image neighbors repeat the nearest edge pixel.
fn log_gradient(image: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let logged: Vec<f64> = image.iter().map(|&v| libm::log(v.max(LOG_FLOOR))).collect();
    let mut smooth = vec![0.0_f64; logged.len()];
    for y in 0..rows {
        for x in 0..cols {
            let mut sum = 0.0;
            for dy in -1..=1_isize {
                for dx in -1..=1_isize {
                    let (yy, xx) = (clamp(y as isize + dy, rows), clamp(x as isize + dx, cols));
                    sum += logged[yy * cols + xx];
                }
            }
            smooth[y * cols + x] = sum / 9.0;
        }
    }
    let mut gradient = vec![0.0_f64; logged.len()];
    for y in 0..rows {
        for x in 0..cols {
            let up = smooth[clamp(y as isize - 1, rows) * cols + x];
            let down = smooth[clamp(y as isize + 1, rows) * cols + x];
            let left = smooth[y * cols + clamp(x as isize - 1, cols)];
            let right = smooth[y * cols + clamp(x as isize + 1, cols)];
            gradient[y * cols + x] = libm::hypot((left - right) / 2.0, (up - down) / 2.0);
        }
    }
    gradient
}

fn median(values: &[f64]) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let n = ordered.len();
    (ordered[(n - 1) / 2] + ordered[n / 2]) / 2.0
}

/// Nucleus IDs and whether another nucleus center lies within `spacing`
/// median nuclear diameters. With fewer than three nuclei none is crowded.
pub fn crowded_ids(
    nuclei: &[u32],
    rows: usize,
    cols: usize,
    spacing: f64,
) -> Result<(Vec<u32>, Vec<bool>), String> {
    check_shape(nuclei.len(), rows, cols, "nuclei")?;
    let mut stats: BTreeMap<u32, (f64, f64, f64)> = BTreeMap::new();
    for (index, &label) in nuclei.iter().enumerate() {
        if label != 0 {
            let entry = stats.entry(label).or_insert((0.0, 0.0, 0.0));
            entry.0 += 1.0;
            entry.1 += (index / cols) as f64;
            entry.2 += (index % cols) as f64;
        }
    }
    let ids: Vec<u32> = stats.keys().copied().collect();
    if ids.len() < MIN_CROWDED_NUCLEI {
        return Ok((ids.clone(), vec![false; ids.len()]));
    }
    let centers: Vec<(f64, f64)> = stats.values().map(|&(n, y, x)| (y / n, x / n)).collect();
    let diameters: Vec<f64> = stats
        .values()
        .map(|&(n, _, _)| 2.0 * (n / std::f64::consts::PI).sqrt())
        .collect();
    let limit = spacing * median(&diameters);
    let crowded = (0..ids.len())
        .map(|i| {
            (0..ids.len())
                .filter(|&j| j != i)
                .map(|j| libm::hypot(centers[i].0 - centers[j].0, centers[i].1 - centers[j].1))
                .fold(f64::INFINITY, f64::min)
                <= limit
        })
        .collect();
    Ok((ids, crowded))
}

/// Per-cell checks for one field. `cells` and `nuclei` are label planes and
/// `image` is the cell-stain image, all row-major and finite.
pub fn field_checks(
    cells: &[u32],
    nuclei: &[u32],
    image: &[f64],
    rows: usize,
    cols: usize,
    reach_px: usize,
    spacing: f64,
) -> Result<FieldChecks, String> {
    check_shape(cells.len(), rows, cols, "cells")?;
    check_shape(nuclei.len(), rows, cols, "nuclei")?;
    check_shape(image.len(), rows, cols, "image")?;
    if image.iter().any(|v| !v.is_finite()) {
        return Err("image must be finite".into());
    }
    let size = cells.iter().copied().max().unwrap_or(0) as usize + 1;
    let cut = otsu_cut(image);
    let mut area = vec![0.0_f64; size];
    let mut inside = vec![0.0_f64; size];
    for (&label, &pixel) in cells.iter().zip(image) {
        area[label as usize] += 1.0;
        if pixel > cut {
            inside[label as usize] += 1.0;
        }
    }
    let grown = grow(cells, rows, cols, reach_px);
    let mut near = vec![0.0_f64; size];
    for ((&label, &ring), &pixel) in cells.iter().zip(&grown).zip(image) {
        if label == 0 && pixel > cut {
            near[ring as usize] += 1.0;
        }
    }
    let gradient = log_gradient(image, rows, cols);
    let mean_gradient = gradient.iter().sum::<f64>() / gradient.len() as f64;
    let steep = median(&gradient);
    let mut interior = vec![0.0_f64; size];
    let mut interior_sum = vec![0.0_f64; size];
    let mut edge = vec![0.0_f64; size];
    let mut edge_steep = vec![0.0_f64; size];
    for y in 0..rows {
        for x in 0..cols {
            let index = y * cols + x;
            let label = cells[index];
            if label == 0 {
                continue;
            }
            let (mut on_background, mut on_other) = (false, false);
            for (dy, dx) in FOUR {
                if let Some(other) = at(rows, cols, y, x, dy, dx).map(|i| cells[i]) {
                    on_background |= other == 0;
                    on_other |= other != 0 && other != label;
                }
            }
            let l = label as usize;
            if on_background {
                edge[l] += 1.0;
                edge_steep[l] += f64::from(u8::from(gradient[index] > steep));
            } else if !on_other {
                interior[l] += 1.0;
                interior_sum[l] += gradient[index];
            }
        }
    }
    let (ids, _) = cell_classes(cells, rows, cols)?;
    let (seeds, crowded) = crowded_ids(nuclei, rows, cols, spacing)?;
    let crowded_seeds: BTreeSet<u32> = seeds
        .iter()
        .zip(&crowded)
        .filter_map(|(&id, &flag)| flag.then_some(id))
        .collect();
    let at_id = |id: u32| id as usize;
    Ok(FieldChecks {
        crowded: ids.iter().map(|id| crowded_seeds.contains(id)).collect(),
        missed: ids
            .iter()
            .map(|&id| {
                let (n, i) = (near[at_id(id)], inside[at_id(id)]);
                if n + i > 0.0 {
                    n / (n + i)
                } else {
                    0.0
                }
            })
            .collect(),
        spill: ids
            .iter()
            .map(|&id| {
                let a = area[at_id(id)];
                if a > 0.0 {
                    1.0 - inside[at_id(id)] / a
                } else {
                    0.0
                }
            })
            .collect(),
        inner: ids
            .iter()
            .map(|&id| {
                let n = interior[at_id(id)];
                if n > 0.0 {
                    interior_sum[at_id(id)] / n / mean_gradient
                } else {
                    f64::NAN
                }
            })
            .collect(),
        edge_hi: ids
            .iter()
            .map(|&id| {
                let n = edge[at_id(id)];
                if n > 0.0 {
                    edge_steep[at_id(id)] / n
                } else {
                    f64::NAN
                }
            })
            .collect(),
        ids,
    })
}

/// Match each reference cell that does not touch the border to predicted cells.
///
/// Matched: a predicted cell has intersection over union above 0.5. Split: two
/// or more predicted cells each lie mostly inside it and cover at least a tenth
/// of it. Merged: a predicted cell covers most of it and most of another.
pub fn reference_matches(
    predicted: &[u32],
    reference: &[u32],
    rows: usize,
    cols: usize,
) -> Result<ReferenceMatches, String> {
    check_shape(predicted.len(), rows, cols, "predicted")?;
    check_shape(reference.len(), rows, cols, "reference")?;
    let (ids, touching) = cell_classes(reference, rows, cols)?;
    let mut area_p: BTreeMap<u32, f64> = BTreeMap::new();
    let mut area_r: BTreeMap<u32, f64> = BTreeMap::new();
    let mut shared: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for (&p, &r) in predicted.iter().zip(reference) {
        if p != 0 {
            *area_p.entry(p).or_insert(0.0) += 1.0;
        }
        if r != 0 {
            *area_r.entry(r).or_insert(0.0) += 1.0;
        }
        if p != 0 && r != 0 {
            *shared.entry((p, r)).or_insert(0.0) += 1.0;
        }
    }
    let mut matched = BTreeSet::new();
    let mut pieces: BTreeMap<u32, usize> = BTreeMap::new();
    let mut covered: BTreeMap<u32, usize> = BTreeMap::new();
    for (&(p, r), &both) in &shared {
        let (ap, ar) = (area_p[&p], area_r[&r]);
        if both / (ap + ar - both) > MATCH_IOU {
            matched.insert(r);
        }
        if both / ap > MAJORITY && both / ar >= MIN_PIECE {
            *pieces.entry(r).or_insert(0) += 1;
        }
        if both / ar > MAJORITY {
            *covered.entry(p).or_insert(0) += 1;
        }
    }
    let merged: BTreeSet<u32> = shared
        .iter()
        .filter(|&(&(p, r), &both)| both / area_r[&r] > MAJORITY && covered[&p] >= 2)
        .map(|(&(_, r), _)| r)
        .collect();
    Ok(ReferenceMatches {
        matched: ids.iter().map(|id| matched.contains(id)).collect(),
        split: ids
            .iter()
            .map(|id| pieces.get(id).copied().unwrap_or(0) >= 2)
            .collect(),
        merged: ids.iter().map(|id| merged.contains(id)).collect(),
        ids,
        touching,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(
        labels: &mut [u32],
        cols: usize,
        rows: std::ops::Range<usize>,
        xs: std::ops::Range<usize>,
        id: u32,
    ) {
        for y in rows {
            for x in xs.clone() {
                labels[y * cols + x] = id;
            }
        }
    }

    #[test]
    fn cells_touching_the_border_are_left_out_and_neighbors_are_found() {
        let cols = 64;
        let mut labels = vec![0; cols * cols];
        square(&mut labels, cols, 5..15, 5..15, 1);
        square(&mut labels, cols, 5..15, 15..25, 2);
        square(&mut labels, cols, 40..50, 40..50, 3);
        square(&mut labels, cols, 0..6, 50..60, 4);
        let (ids, touching) = cell_classes(&labels, cols, cols).unwrap();
        assert_eq!(ids, [1, 2, 3]);
        assert_eq!(touching, [true, true, false]);
    }

    #[test]
    fn a_flat_image_has_no_signal() {
        assert!(otsu_cut(&[0.5; 16]).is_infinite());
        assert!(otsu_cut(&[]).is_infinite());
    }

    #[test]
    fn split_and_merged_reference_cells_are_found() {
        let cols = 64;
        let mut reference = vec![0; cols * cols];
        square(&mut reference, cols, 5..15, 5..15, 1);
        square(&mut reference, cols, 5..15, 15..25, 2);
        square(&mut reference, cols, 40..50, 40..50, 3);
        let mut split = reference.clone();
        square(&mut split, cols, 5..15, 10..15, 4);
        let found = reference_matches(&split, &reference, cols, cols).unwrap();
        assert_eq!(found.split, [true, false, false]);
        assert_eq!(found.matched, [false, true, true]);
        let merged: Vec<u32> = reference
            .iter()
            .map(|&l| if l == 2 { 1 } else { l })
            .collect();
        let found = reference_matches(&merged, &reference, cols, cols).unwrap();
        assert_eq!(found.merged, [true, true, false]);
        assert_eq!(found.touching, [true, true, false]);
    }

    #[test]
    fn shape_and_finite_checks_are_errors() {
        assert!(field_checks(&[0; 4], &[0; 4], &[0.0; 3], 2, 2, 1, 3.0).is_err());
        assert!(field_checks(&[0; 4], &[0; 4], &[f64::NAN; 4], 2, 2, 1, 3.0).is_err());
    }
}
