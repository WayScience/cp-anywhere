//! CellProfiler's Skeleton-decimated representative points for EMD.

use super::super::segmentation::declump::distance_transform_edt;
use crate::object_skeleton::{connected, Grid, OFFSETS};
use crate::segmentation::declump::neighbor;
use crate::segmentation::secondary::propagate_weighted;

/// Color a labels matrix so no two 8-adjacent labels share a color,
/// exactly like `centrosome.cpmorphology.color_labels`.
pub(super) fn color_labels(shape: &[usize], labels: &[u32]) -> Vec<u32> {
    let [height, width] = shape else {
        unreachable!()
    };
    let grid = Grid {
        height: *height,
        width: *width,
    };
    let is_adjacent = |p: usize| -> bool {
        let label = labels[p];
        grid.neighbors(p, &OFFSETS).any(|q| labels[q] != label)
    };
    // find_neighbors: (label, neighbor) pairs over the padded grid.
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for p in 0..labels.len() {
        if labels[p] == 0 || !is_adjacent(p) {
            continue;
        }
        for offset in OFFSETS {
            if let Some(q) = neighbor(p, *width, *height, offset.0, offset.1) {
                pairs.push((labels[p], labels[q]));
            }
        }
    }
    pairs.sort_unstable(); // lexsort((v_neighbor, v_label)) then dedupe
    pairs.dedup();
    pairs.retain(|&(label, neighbor)| label != neighbor && neighbor != 0);
    if pairs.is_empty() {
        return labels.iter().map(|&l| u32::from(l != 0)).collect();
    }
    let max_label = labels.iter().copied().max().unwrap_or(0) as usize;
    let mut count: Vec<_> = vec![0usize; max_label + 1];
    for &(label, _) in &pairs {
        count[label as usize] += 1;
    }
    // Labels without neighbors are colored 1 immediately.
    let mut colors: Vec<u32> = vec![0; max_label + 1];
    for (label, &c) in count.iter().enumerate().skip(1) {
        if c == 0 {
            colors[label] = 1;
        }
    }
    // Remaining labels, most-connected first with ties by label number.
    let mut order: Vec<usize> = (1..=max_label).filter(|&l| count[l] > 0).collect();
    order.sort_unstable_by_key(|&l| std::cmp::Reverse(count[l]));
    for &label in &order {
        let neighbor_colors: Vec<u32> = {
            let mut set: Vec<u32> = pairs
                .iter()
                .filter(|&&(l, _)| l as usize == label)
                .map(|&(_, n)| colors[n as usize])
                .filter(|&c| c != 0)
                .collect();
            set.sort_unstable();
            set.dedup();
            set
        };
        colors[label] = (1..)
            .find(|candidate| !neighbor_colors.contains(candidate))
            .unwrap();
    }
    labels.iter().map(|&l| colors[l as usize]).collect()
}

/// Estimate the Poisson-equation ordering array used to shape skeletons,
/// exactly like `centrosome.filter.poisson_equation`.
pub(super) fn poisson(shape: &[usize], image: &[bool]) -> Vec<f64> {
    let [height, width] = shape else {
        unreachable!()
    };
    let (height, width) = (*height, *width);
    let pe_rows = height + 2;
    let pe_cols = width + 2;
    let mut pe = vec![0.0f64; pe_rows * pe_cols];
    if height > 64 && width > 64 {
        let sub_height = height.div_ceil(2);
        let sub_width = width.div_ceil(2);
        let sub: Vec<bool> = (0..sub_height)
            .flat_map(|r| (0..sub_width).map(move |c| image[(r * 2) * width + c * 2]))
            .collect();
        let sub_pe = poisson(&[sub_height, sub_width], &sub);
        // scipy.ndimage.map_coordinates(sub_pe, coords, order=1,
        // mode="constant"): a bilinear sample is zero as a whole once
        // either coordinate passes the last index of the sub array.
        let sample = |row: f64, col: f64| -> f64 {
            if row < 0.0
                || col < 0.0
                || row > (sub_height - 1) as f64
                || col > (sub_width - 1) as f64
            {
                return 0.0;
            }
            let (r0, c0) = (row.floor() as usize, col.floor() as usize);
            let (fr, fc) = (row - r0 as f64, col - c0 as f64);
            let at = |r: usize, c: usize| {
                if r >= sub_height || c >= sub_width {
                    0.0
                } else {
                    sub_pe[r * sub_width + c]
                }
            };
            at(r0, c0) * (1.0 - fr) * (1.0 - fc)
                + at(r0 + 1, c0) * fr * (1.0 - fc)
                + at(r0, c0 + 1) * (1.0 - fr) * fc
                + at(r0 + 1, c0 + 1) * fr * fc
        };
        for r in 1..=2 * sub_height {
            for c in 1..=2 * sub_width {
                if r < pe_rows && c < pe_cols {
                    pe[r * pe_cols + c] = sample((r - 1) as f64 / 2.0, (c - 1) as f64 / 2.0);
                }
            }
        }
        for r in 0..height {
            for c in 0..width {
                if !image[r * width + c] {
                    pe[r * pe_cols + c] = 0.0;
                }
            }
        }
    } else {
        for r in 0..height {
            for c in 0..width {
                pe[(r + 1) * pe_cols + c + 1] = f64::from(image[r * width + c]);
            }
        }
    }
    let coords: Vec<usize> = (1..=height)
        .flat_map(|r| (1..=width).map(move |c| r * pe_cols + c))
        .filter(|&p| image[(p / pe_cols - 1) * width + p % pe_cols - 1])
        .collect();
    if coords.is_empty() {
        return poisson_tail(&pe, pe_cols);
    }
    if coords.len() == 1 {
        pe[coords[0]] = 1.0;
        return poisson_tail(&pe, pe_cols);
    }
    for _ in 0..100 {
        let mut next = pe.clone();
        let mut difference: Vec<f64> = Vec::with_capacity(coords.len());
        for &p in &coords {
            let value = (pe[p + pe_cols] + pe[p - pe_cols] + pe[p + 1] + pe[p - 1]) / 4.0 + 1.0;
            difference.push(((pe[p] - value) / value).abs());
            next[p] = value;
        }
        pe = next;
        difference.sort_unstable_by(|a, b| a.total_cmp(b));
        let index = 0.9 * (difference.len() as f64 - 1.0);
        let low = index.floor() as usize;
        let fraction = index - low as f64;
        let high = (low + 1).min(difference.len() - 1);
        let percentile = difference[low] * (1.0 - fraction) + difference[high] * fraction;
        if percentile <= 0.01 {
            break;
        }
    }
    poisson_tail(&pe, pe_cols)
}

fn poisson_tail(pe: &[f64], pe_cols: usize) -> Vec<f64> {
    let rows = pe.len() / pe_cols;
    (1..rows - 1)
        .flat_map(|r| (1..pe_cols - 1).map(move |c| pe[r * pe_cols + c]))
        .collect()
}

/// The representative skeleton points of one labels plane.
pub(super) fn skeleton_points(
    shape: &[usize],
    labels: &[u32],
    max_points: usize,
) -> Result<Vec<(usize, usize)>, String> {
    let [height, width] = shape else {
        unreachable!()
    };
    let grid = Grid {
        height: *height,
        width: *width,
    };
    let colors = color_labels(shape, labels);
    let max_color = colors.iter().copied().max().unwrap_or(0);
    let mut skel = vec![false; labels.len()];
    for color in 1..=max_color {
        let mut mask: Vec<bool> = colors.iter().map(|&c| c == color).collect();
        let distances = distance_transform_edt(&mask, *width, *height);
        let smooth = poisson(shape, &mask);
        let ordering: Vec<f64> = distances.iter().zip(&smooth).map(|(d, s)| d * s).collect();
        crate::object_skeleton::skeletonize(grid, &mut mask, Some(&ordering));
        for (p, on) in mask.iter().enumerate() {
            skel[p] |= on;
        }
    }
    let points: Vec<usize> = (0..skel.len()).filter(|&p| skel[p]).collect();
    if points.len() <= max_points {
        return Ok(points.iter().map(|&p| (p / width, p % width)).collect());
    }
    // Decimate by propagating from branchpoints and endpoints.
    let mut marker_labels = vec![0u32; labels.len()];
    let mut numbered = 0u32;
    for &p in &points {
        let pattern = grid.pattern(p, |q| skel[q]);
        if branchpoint(pattern) || endpoint(pattern) {
            numbered += 1;
            marker_labels[p] = numbered;
        }
    }
    let (assigned, distances) =
        propagate_weighted(None, &marker_labels, &skel, *width, *height, 1.0);
    let mut order: Vec<usize> = points.clone();
    order.sort_unstable_by(|&a, &b| {
        assigned[a]
            .cmp(&assigned[b])
            .then(distances[a].total_cmp(&distances[b]))
            .then(a.cmp(&b))
    });
    let step = (points.len() - 1) as f64 / (max_points - 1) as f64;
    let selected: Vec<usize> = if max_points == 1 {
        vec![order[0]]
    } else {
        (0..max_points)
            .map(|k| order[(step * k as f64) as usize])
            .collect()
    };
    Ok(selected.iter().map(|&p| (p / width, p % width)).collect())
}

/// CellProfiler's weighted points: each labels-mask pixel joins the
/// nearest representative point, and weights count those pixels.
pub(super) fn weights(
    shape: &[usize],
    points: &[(usize, usize)],
    labels_mask: &[bool],
) -> Vec<i64> {
    let [height, width] = shape else {
        unreachable!()
    };
    let mut numbering = vec![0u32; labels_mask.len()];
    for (number, &(r, c)) in points.iter().enumerate() {
        numbering[r * width + c] = number as u32 + 1;
    }
    let nearest = crate::nearest_label_fill(&numbering, &[*height, *width]);
    let mut weights = vec![0i64; points.len().max(1)];
    for (p, &on) in labels_mask.iter().enumerate() {
        if on {
            let number = nearest[p];
            if number > 0 {
                weights[number as usize - 1] += 1;
            }
        }
    }
    weights
}

/// `centrosome.cpmorphology.branchpoints`: a center pixel whose
/// 4-connected neighbor components exceed two once the center is cleared.
/// `pattern` already carries the neighbors only; callers check the center.
fn branchpoint(pattern: u16) -> bool {
    connected(pattern, false) > 2
}

/// `centrosome.cpmorphology.endpoints`: a center pixel with at most one
/// neighbor. `pattern` already carries the neighbors only; callers check
/// the center.
fn endpoint(pattern: u16) -> bool {
    pattern.count_ones() <= 1
}
