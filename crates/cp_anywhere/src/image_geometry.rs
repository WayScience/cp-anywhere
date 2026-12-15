//! Whole-image geometry measurements compatible with CellProfiler 4.2.8.

use std::collections::BTreeMap;

use crate::size_shape::{classic_surface_area, perimeter};

fn image_size(shape: &[usize], len: usize) -> Result<(usize, usize), String> {
    match shape {
        &[rows, cols] if rows > 0 && cols > 0 && rows.checked_mul(cols) == Some(len) => {
            Ok((rows, cols))
        }
        _ => Err("expected a nonempty 2D array matching the data length".into()),
    }
}

/// Count occupied pixels and measure perimeter (2D) or surface area (3D).
/// Three-dimensional measurements use unit voxel spacing.
pub fn binary_area(shape: &[usize], pixels: &[f64]) -> Result<(f64, f64, f64), String> {
    binary_area_with_spacing(shape, pixels, [1.0; 3])
}

/// Measure binary area with spacing in ZYX order; only 3D surface area uses it.
pub fn binary_area_with_spacing(
    shape: &[usize],
    pixels: &[f64],
    spacing: [f64; 3],
) -> Result<(f64, f64, f64), String> {
    if let [z, y, x] = *shape {
        if spacing
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.0)
        {
            return Err("voxel spacing must be finite and positive".into());
        }
        let shape = volume_shape([z, y, x], pixels.len())?;
        let mut count = 0;
        for &value in pixels {
            match value {
                0.0 => (),
                1.0 => count += 1,
                _ => return Err("requires a binary image containing only zero and one".into()),
            }
        }
        let area = volume_surface(shape, count, pixels.len(), [0; 3], shape, spacing, |i| {
            pixels[i] != 0.0
        })?;
        return Ok((count as f64, area, pixels.len() as f64));
    }
    let (rows, cols) = image_size(shape, pixels.len())?;
    if pixels.iter().any(|&value| value != 0.0 && value != 1.0) {
        return Err("requires a binary image containing only zero and one".into());
    }
    let mask: Vec<_> = pixels.iter().map(|&value| value != 0.0).collect();
    let count = mask.iter().filter(|&&on| on).count();
    Ok((
        count as f64,
        perimeter(&mask, rows, cols),
        pixels.len() as f64,
    ))
}

/// Count occupied pixels and sum rounded perimeters (2D) or surfaces (3D).
pub fn object_area(shape: &[usize], labels: &[u32]) -> Result<(f64, f64, f64), String> {
    if let [z, y, x] = *shape {
        return object_volume(volume_shape([z, y, x], labels.len())?, labels);
    }
    let (_, cols) = image_size(shape, labels.len())?;
    let mut indices: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut count = 0;
    for (index, &id) in labels.iter().enumerate() {
        if id != 0 {
            indices.entry(id).or_default().push(index);
            count += 1;
        }
    }
    let mut length = 0.0;
    for pixels in indices.values() {
        let (&first, &last) = pixels.first().zip(pixels.last()).expect("nonempty label");
        let (min_x, max_x) = pixels
            .iter()
            .map(|i| i % cols)
            .fold((cols, 0), |(lo, hi), x| (lo.min(x), hi.max(x)));
        let (height, width) = (last / cols - first / cols + 1, max_x - min_x + 1);
        let mut mask = vec![false; height * width];
        for &i in pixels {
            mask[(i / cols - first / cols) * width + i % cols - min_x] = true;
        }
        length += perimeter(&mask, height, width).round_ties_even();
    }
    Ok((count as f64, length, labels.len() as f64))
}

fn volume_shape(shape: [usize; 3], len: usize) -> Result<[usize; 3], String> {
    if shape.contains(&0) || shape.into_iter().try_fold(1, usize::checked_mul) != Some(len) {
        return Err("expected a nonempty 3D grid matching the data length".into());
    }
    Ok(shape)
}

fn volume_surface(
    shape: [usize; 3],
    count: usize,
    len: usize,
    low: [usize; 3],
    high: [usize; 3],
    spacing: [f64; 3],
    foreground: impl Fn(usize) -> bool,
) -> Result<f64, String> {
    if count == 0 {
        return Ok(0.0);
    }
    if shape.contains(&1) || count == len {
        return Err(
            "surface area requires foreground and background and at least two voxels per axis"
                .into(),
        );
    }
    Ok(classic_surface_area(shape, low, high, spacing, foreground))
}

fn object_volume(shape: [usize; 3], labels: &[u32]) -> Result<(f64, f64, f64), String> {
    let mut bounds = BTreeMap::new();
    let mut count = 0;
    for (i, &id) in labels.iter().enumerate().filter(|(_, id)| **id != 0) {
        let xyz = crate::coords(i, &shape);
        let (count_for_id, low, high) = bounds.entry(id).or_insert((0, xyz, xyz));
        *count_for_id += 1;
        count += 1;
        for (axis, &coord) in xyz.iter().enumerate() {
            low[axis] = low[axis].min(coord);
            high[axis] = high[axis].max(coord);
        }
    }
    let mut surface = 0.0;
    for (id, (count_for_id, low, high)) in bounds {
        // Include the cubes immediately before the bounding box. Do not pad
        // the image itself: the reference does not add faces at the edges.
        surface += volume_surface(
            shape,
            count_for_id,
            labels.len(),
            low.map(|v| v.saturating_sub(1)),
            high.map(|v| v + 1),
            [1.0; 3],
            |i| labels[i] == id,
        )?
        .round_ties_even();
    }
    Ok((count as f64, surface, labels.len() as f64))
}

/// Count branch pixels and endpoints on a prepared 2D or 3D skeleton.
/// CellProfiler treats each nonzero value as foreground.
pub fn skeleton(shape: &[usize], pixels: &[f64]) -> Result<(i64, i64), String> {
    if !(2..=3).contains(&shape.len()) || shape.contains(&0) {
        return Err("expected a nonempty 2D or 3D array".into());
    }
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if len != Some(pixels.len()) {
        return Err("pixel buffer length does not match the shape".into());
    }
    let mut filtered: Vec<_> = pixels.iter().map(|&p| f64::from(p != 0.0)).collect();
    let mut stride = pixels.len();
    for &axis in shape {
        stride /= axis;
        // SciPy uniform_filter applies running sums on each axis in order.
        // Preserve division and accumulation order: CellProfiler truncates
        // the result, so rounding just below an integer changes a count.
        for block in filtered.chunks_exact_mut(axis * stride) {
            for offset in 0..stride {
                let line = block[offset..].iter_mut().step_by(stride);
                let mut line = line.peekable();
                let mut sum = **line.peek().expect("axis is nonempty");
                let mut left = 0.0;
                let mut center = 0.0;
                while let Some(value) = line.next() {
                    let current = *value;
                    sum += line.peek().map_or(0.0, |next| **next) - left;
                    *value = sum / 3.0;
                    left = center;
                    center = current;
                }
            }
        }
    }
    let factor = if shape.len() == 2 { 9.0 } else { 27.0 };
    let mut branches = 0;
    let mut endpoints = 0;
    for (&pixel, count) in pixels.iter().zip(filtered) {
        if pixel != 0.0 {
            let neighbors = (count * factor - 1.0) as u16;
            branches += i64::from(neighbors > 2);
            endpoints += i64::from(neighbors == 1);
        }
    }
    Ok((branches, endpoints))
}
