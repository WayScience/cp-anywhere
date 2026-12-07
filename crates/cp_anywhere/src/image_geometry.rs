//! Whole-image geometry measurements compatible with CellProfiler 4.2.8.

use std::collections::BTreeMap;

use crate::size_shape::perimeter;

fn image_size(shape: &[usize], len: usize) -> Result<(usize, usize), String> {
    match shape {
        &[rows, cols] if rows > 0 && cols > 0 && rows.checked_mul(cols) == Some(len) => {
            Ok((rows, cols))
        }
        _ => Err("expected a nonempty 2D array matching the data length".into()),
    }
}

/// Count occupied pixels and estimate the perimeter of a 2D binary image.
pub fn binary_area(shape: &[usize], pixels: &[f64]) -> Result<(f64, f64, f64), String> {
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

/// Count occupied pixels and sum the rounded perimeters of labeled 2D regions.
pub fn object_area(shape: &[usize], labels: &[u32]) -> Result<(f64, f64, f64), String> {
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
