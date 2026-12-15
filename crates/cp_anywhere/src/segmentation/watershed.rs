//! CellProfiler 4.2.8 marker-controlled Watershed over a grayscale volume.
//!
//! Flood order follows scikit-image 0.21.0 (`_watershed_cy.pyx`); see
//! `LICENSE-scikit-image`. CellProfiler then relabels connected components
//! of equal value in raster order using full connectivity.

use super::declump::MinHeap;
use crate::{coords, numpy_argsort, shifted};

/// Settings of the non-advanced, marker-controlled Watershed mode.
#[derive(Clone, Copy, Debug)]
pub struct MarkerWatershedOptions {
    pub connectivity: usize,
    pub compactness: f64,
    pub watershed_line: bool,
}

impl Default for MarkerWatershedOptions {
    fn default() -> Self {
        Self {
            connectivity: 1,
            compactness: 0.0,
            watershed_line: false,
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    value: f64,
    age: usize,
    voxel: usize,
    source: usize,
}

fn footprint(connectivity: usize) -> impl Iterator<Item = [isize; 3]> {
    (-1_isize..=1)
        .flat_map(|z| (-1_isize..=1).flat_map(move |y| (-1_isize..=1).map(move |x| [z, y, x])))
        .filter(move |d| d.iter().map(|i| i.unsigned_abs()).sum::<usize>() <= connectivity)
}

fn neighbors(connectivity: usize) -> Vec<[isize; 3]> {
    let offsets: Vec<_> = footprint(connectivity).collect();
    // Include the zero offset in the sort, then drop it. NumPy's default
    // quicksort is not stable, so removing the center first changes ties.
    let distances: Vec<_> = offsets
        .iter()
        .map(|d| d.iter().map(|&i| (i * i) as f64).sum::<f64>().sqrt())
        .collect();
    numpy_argsort(&distances)
        .into_iter()
        .skip(1)
        .map(|i| offsets[i])
        .collect()
}

fn distance(a: usize, b: usize, shape: &[usize]) -> f64 {
    coords(a, shape)
        .into_iter()
        .zip(coords(b, shape))
        .map(|(x, y)| (x.abs_diff(y) as f64).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Flood a finite, row-major `ZYX` surface from the supplied marker IDs.
///
/// Zero markers supply no seed. Masked voxels are not flooded. The returned
/// labels are consecutive in raster order, including disconnected regions of
/// the same marker ID, as in CellProfiler's final labeling step.
pub fn marker_watershed(
    surface: &[f64],
    markers: &[u32],
    mask: Option<&[bool]>,
    shape: &[usize; 3],
    options: MarkerWatershedOptions,
) -> Result<Vec<u32>, String> {
    flood(surface, markers, mask, shape, options).map(|labels| relabel(&labels, shape))
}

pub(super) fn flood(
    surface: &[f64],
    markers: &[u32],
    mask: Option<&[bool]>,
    shape: &[usize; 3],
    options: MarkerWatershedOptions,
) -> Result<Vec<u32>, String> {
    let voxels = shape
        .iter()
        .try_fold(1usize, |n, &s| n.checked_mul(s))
        .filter(|&n| n != 0 && n <= i32::MAX as usize)
        .ok_or("Watershed requires a nonempty ZYX volume no larger than i32::MAX voxels")?;
    if surface.len() != voxels || markers.len() != voxels || mask.is_some_and(|m| m.len() != voxels)
    {
        return Err("surface, markers and mask must match the ZYX shape".into());
    }
    if !(1..=3).contains(&options.connectivity) {
        return Err("3D watershed connectivity must be 1, 2 or 3".into());
    }
    if !options.compactness.is_finite() || options.compactness < 0.0 {
        return Err("compactness must be finite and nonnegative".into());
    }
    if surface.iter().any(|v| !v.is_finite()) || markers.iter().any(|&m| m > i32::MAX as u32) {
        return Err("watershed requires finite surface values and marker IDs fitting int32".into());
    }

    let mut inside = mask.map_or_else(|| vec![true; voxels], <[bool]>::to_vec);
    let mut labels = markers.to_vec();
    let offsets = neighbors(options.connectivity);
    let mut queue = MinHeap::new(|a: &Entry, b: &Entry| {
        a.value < b.value || (a.value == b.value && a.age < b.age)
    });
    for (voxel, label) in labels.iter_mut().enumerate() {
        if !inside[voxel] {
            *label = 0;
        } else if *label != 0 {
            queue.push(Entry {
                value: surface[voxel],
                age: 0,
                voxel,
                source: voxel,
            });
        }
    }
    let delayed = options.watershed_line || options.compactness > 0.0;
    let mut age = 1;
    while let Some(entry) = queue.pop() {
        let Entry { voxel, source, .. } = entry;
        let adjacent = || offsets.iter().filter_map(|&d| shifted(voxel, shape, d));
        if delayed {
            if labels[voxel] != 0 && voxel != source {
                continue;
            }
            if options.watershed_line {
                let mut found = 0;
                let conflict = adjacent().filter(|&q| inside[q]).any(|q| {
                    let label = labels[q];
                    if label == 0 {
                        return false;
                    }
                    if found != 0 && found != label {
                        return true;
                    }
                    found = label;
                    false
                });
                if !inside[voxel] || conflict {
                    inside[voxel] = false;
                    continue;
                }
            }
            labels[voxel] = labels[source];
        }
        for q in adjacent() {
            if !inside[q] || labels[q] != 0 {
                continue;
            }
            if !delayed {
                labels[q] = labels[voxel];
            }
            let value = if options.compactness > 0.0 {
                surface[q] + options.compactness * distance(q, source, shape)
            } else {
                surface[q]
            };
            age += 1;
            queue.push(Entry {
                value,
                age,
                voxel: q,
                source,
            });
        }
    }
    Ok(labels)
}

pub(super) fn relabel(labels: &[u32], shape: &[usize; 3]) -> Vec<u32> {
    relabel_connected(labels, shape, 3)
}

pub(super) fn relabel_connected(
    labels: &[u32],
    shape: &[usize; 3],
    connectivity: usize,
) -> Vec<u32> {
    let mut out = vec![0; labels.len()];
    let mut id = 0;
    let mut pending = Vec::new();
    let offsets: Vec<_> = footprint(connectivity).filter(|&d| d != [0; 3]).collect();
    for (voxel, &label) in labels.iter().enumerate() {
        if label == 0 || out[voxel] != 0 {
            continue;
        }
        id += 1;
        out[voxel] = id;
        pending.push(voxel);
        while let Some(p) = pending.pop() {
            for q in offsets.iter().filter_map(|&d| shifted(p, shape, d)) {
                if labels[q] == label && out[q] == 0 {
                    out[q] = id;
                    pending.push(q);
                }
            }
        }
    }
    out
}
