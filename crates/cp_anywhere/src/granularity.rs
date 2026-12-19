//! CellProfiler 4.2.8 `MeasureGranularity` (2D case), oracle-verified against a
//! pinned reference CellProfiler/scipy/skimage install.
//!
//! This is a from-scratch Rust port -- no `ndarray`, `scipy`, or `skimage`
//! dependency -- of `measuregranularity.py`'s `run_on_image_setting` (2D
//! branch only). Every numerical primitive below (bilinear/cubic
//! `map_coordinates`, the cubic B-spline prefilter, grayscale
//! erosion/dilation, and morphological reconstruction by dilation) was
//! independently verified against the real, pinned CellProfiler 4.2.8
//! reference venv (numpy 1.23.5, scipy 1.9.3, scikit-image 0.21.0) with small
//! adversarial probes before being ported here; see the findings below each
//! helper. All 12 real-oracle fixtures in `fixtures/granularity/` pass
//! exactly (see the `oracle_*` tests at the bottom of this file).
//!
//! Known, confirmed-real-CellProfiler limitation (not a port bug): CP's own
//! `run_on_image_setting` divides by `orig_shape[dim] - 1` when rescaling
//! `rec` back to full resolution and crashes with `ZeroDivisionError` for any
//! 1-row or 1-column image. [`measure`] returns a clear [`Err`] for that case
//! instead of panicking or silently producing 0/NaN.

use std::{
    borrow::Cow,
    collections::{BTreeMap, VecDeque},
};

/// Settings mirroring `MeasureGranularity`'s module settings.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// "Subsampling factor for granularity measurements" (`(0, 1]` downsamples).
    pub subsample_size: f64,
    /// "Subsampling factor for background reduction" (`(0, 1]` downsamples).
    pub image_sample_size: f64,
    /// "Radius of structuring element", in pixels of the (possibly
    /// subsampled) working image.
    pub element_size: usize,
    /// "Range of the granular spectrum": number of erosion/reconstruction
    /// scales to report.
    pub granular_spectrum_length: usize,
}

/// Per-image and per-object-set granularity spectra.
#[derive(Debug)]
pub struct GranularityResult {
    /// `image[scale_index]` is the image-level `GS<scale_index + 1>` value.
    pub image: Vec<f64>,
    /// `objects[name][scale_index]` is one value per object (1-based object
    /// IDs in ascending order) at that scale; an object with zero pixels
    /// under the mask reports `NaN` forever (matching real CellProfiler,
    /// since its baseline mean is `NaN` and `NaN` never recovers through the
    /// per-scale subtraction). An object set with zero objects reports an
    /// empty vector at every scale.
    pub objects: BTreeMap<String, Vec<Vec<f64>>>,
}

/// `f64::EPSILON`, spelled out to mirror `numpy.finfo(float).eps` call sites
/// in the original Python 1:1.
const NP_EPS: f64 = f64::EPSILON;

#[derive(Clone, Copy)]
enum Precision {
    Float64,
    Float32,
}

impl Precision {
    fn store(self, value: f64) -> f64 {
        match self {
            Self::Float64 => value,
            Self::Float32 => f64::from(value as f32),
        }
    }

    fn subtract(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Float64 => left - right,
            Self::Float32 => f64::from(left as f32 - right as f32),
        }
    }

    fn mean(self, data: &[f64], mask: &[bool]) -> f64 {
        match self {
            Self::Float64 => masked_mean(data, mask),
            Self::Float32 => masked_mean_float32(data, mask),
        }
    }

    fn projected_coordinate(self, index: usize, source_last: f64, dest_last: f64) -> f64 {
        match self {
            Self::Float64 => index as f64 * source_last / dest_last,
            // CellProfiler computes the scalar ratio before scaling its grid.
            Self::Float32 => index as f64 * (source_last / dest_last),
        }
    }
}

// NumPy 1.23.5's float pairwise reduction (core/src/umath/loops_utils.h.src;
// see licenses/numpy.txt). Changing the addition order moves a float32 mean
// by ulps, which don't cancel when the next scale's mean is subtracted.
fn numpy_pairwise_sum_f32(values: &[f32]) -> f32 {
    let len = values.len();
    if len < 8 {
        return values.iter().fold(-0.0, |sum, &value| sum + value);
    }
    if len > 128 {
        let mid = (len / 2) / 8 * 8;
        return numpy_pairwise_sum_f32(&values[..mid]) + numpy_pairwise_sum_f32(&values[mid..]);
    }
    let mut blocks = values.chunks_exact(8);
    let mut sums: [f32; 8] = blocks.next().unwrap().try_into().unwrap();
    for block in blocks.by_ref() {
        for (sum, &value) in sums.iter_mut().zip(block) {
            *sum += value;
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    blocks
        .remainder()
        .iter()
        .fold(sum, |sum, &value| sum + value)
}

fn masked_mean_float32(data: &[f64], mask: &[bool]) -> f64 {
    // NumPy uses its 8192-element ufunc buffer on the packed pixels[mask],
    // adding each buffer's pairwise sum to a float32 accumulator.
    const BUFFER_SIZE: usize = 8192;
    let mut buffer = Vec::with_capacity(BUFFER_SIZE);
    let mut sum = 0.0_f32;
    let mut count = 0;
    for (&value, &valid) in data.iter().zip(mask) {
        if valid {
            count += 1;
            buffer.push(value as f32);
            if buffer.len() == BUFFER_SIZE {
                sum += numpy_pairwise_sum_f32(&buffer);
                buffer.clear();
            }
        }
    }
    sum += numpy_pairwise_sum_f32(&buffer);
    // _methods._mean divides the float32 scalar sum by an integer in float64
    // and casts back to float32; 0/0 preserves the empty-mask NaN.
    f64::from((f64::from(sum) / count as f64) as f32)
}

fn ceil_usize(x: f64) -> usize {
    x.ceil() as usize
}

/// scipy.ndimage's `mode='mirror'` ("whole-sample symmetric", no duplicated
/// edge sample) index reflection, confirmed against
/// `scipy/ndimage/src/ni_interpolation.c`'s `map_coordinate` (`NI_EXTEND_MIRROR`
/// branch): index `-1` reflects to `1`, not `0`; period is `2 * (len - 1)`.
fn mirror_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let len = len as isize;
    let period = 2 * (len - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len {
        m = period - m;
    }
    m as usize
}

/// Cubic B-spline interpolation weights for fractional offset `t` in
/// `[0, 1)`, at knot positions `floor(x) - 1 .. floor(x) + 2`. Transcribed
/// from `get_spline_interpolation_weights`'s `order == 3` case in
/// `scipy/ndimage/src/ni_splines.c` (scipy 1.9.3).
fn cubic_weights(t: f64) -> [f64; 4] {
    let y = t;
    let z = 1.0 - t;
    let w1 = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
    let w2 = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
    let w0 = z * z * z / 6.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

/// `scipy.ndimage.map_coordinates(data, (r, c), order=1, mode='constant',
/// cval=0.0)` for a single output point, on a 2D array.
///
/// Probe finding (see `probe3.py`/`ni_interpolation.c`'s `NI_GeometricTransform`):
/// mode='constant' is a HARD per-axis domain check on the coordinate itself,
/// not a per-sample blend -- if `r` or `c` is `< 0` or `> len - 1` for its
/// axis, the ENTIRE output is `cval`, even if every actually-touched stencil
/// sample would otherwise be in-bounds.
fn sample_bilinear(
    data: &[f64],
    rows: usize,
    cols: usize,
    r: f64,
    c: f64,
    precision: Precision,
) -> f64 {
    if r < 0.0 || r > (rows - 1) as f64 || c < 0.0 || c > (cols - 1) as f64 {
        return 0.0;
    }
    let r0f = r.floor();
    let rf = r - r0f;
    let r0 = r0f as isize;
    let c0f = c.floor();
    let cf = c - c0f;
    let c0 = c0f as isize;
    let wr = [1.0 - rf, rf];
    let wc = [1.0 - cf, cf];
    let mut total = 0.0;
    for (i, &w_r) in wr.iter().enumerate() {
        let ri = mirror_index(r0 + i as isize, rows);
        for (j, &w_c) in wc.iter().enumerate() {
            let cj = mirror_index(c0 + j as isize, cols);
            let pixel = data[ri * cols + cj];
            total += match precision {
                Precision::Float64 => w_r * w_c * pixel,
                // SciPy applies the row then the column weight to the pixel.
                Precision::Float32 => pixel * w_r * w_c,
            };
        }
    }
    precision.store(total)
}

/// One axis of a bilinear sample: whether the coordinate is inside the array,
/// the two source indices (mirror-extended) and their weights. They depend on
/// the row or the column alone, so a whole resample builds them once per row
/// and once per column instead of once per pixel. Same formulas as
/// [`sample_bilinear`], so the results are bit for bit the same.
struct Axis {
    inside: bool,
    index: [usize; 2],
    weight: [f64; 2],
}

impl Axis {
    fn new(coordinate: f64, len: usize) -> Self {
        if coordinate < 0.0 || coordinate > (len - 1) as f64 {
            return Self {
                inside: false,
                index: [0, 0],
                weight: [0.0, 0.0],
            };
        }
        let floor = coordinate.floor();
        let fraction = coordinate - floor;
        let base = floor as isize;
        Self {
            inside: true,
            index: [mirror_index(base, len), mirror_index(base + 1, len)],
            weight: [1.0 - fraction, fraction],
        }
    }
}

/// [`sample_bilinear`] from prepared axes. An out-of-range row or column makes
/// the whole sample `0.0`, as in SciPy.
fn sample_axes(data: &[f64], cols: usize, row: &Axis, col: &Axis, precision: Precision) -> f64 {
    if !row.inside || !col.inside {
        return 0.0;
    }
    let mut total = 0.0;
    for (&ri, &w_r) in row.index.iter().zip(&row.weight) {
        for (&cj, &w_c) in col.index.iter().zip(&col.weight) {
            let pixel = data[ri * cols + cj];
            total += match precision {
                Precision::Float64 => w_r * w_c * pixel,
                // SciPy applies the row then the column weight to the pixel.
                Precision::Float32 => pixel * w_r * w_c,
            };
        }
    }
    precision.store(total)
}

/// `scipy.ndimage.map_coordinates(coeffs, (r, c), order=3, mode='constant',
/// cval=0.0, prefilter=False)` for a single output point, on already-prefiltered
/// cubic B-spline coefficients.
///
/// Probe finding: the per-axis out-of-domain check is identical to order=1
/// (hard cval cutoff at `< 0` or `> len - 1`), but stencil samples that spill
/// past the array edge while the coordinate itself stays in-domain are
/// extended with MIRROR indexing, not `cval` -- confirmed via
/// `_get_spline_boundary_mode` in `ni_interpolation.c`, which maps
/// `NI_EXTEND_CONSTANT` to `NI_EXTEND_MIRROR` for exactly this purpose.
pub(crate) fn sample_cubic(data: &[f64], rows: usize, cols: usize, r: f64, c: f64) -> f64 {
    if r < 0.0 || r > (rows - 1) as f64 || c < 0.0 || c > (cols - 1) as f64 {
        return 0.0;
    }
    let rff = r.floor();
    let rt = r - rff;
    let r0 = rff as isize - 1;
    let cff = c.floor();
    let ct = c - cff;
    let c0 = cff as isize - 1;
    let wr = cubic_weights(rt);
    let wc = cubic_weights(ct);
    let mut total = 0.0;
    for (i, &w_r) in wr.iter().enumerate() {
        let ri = mirror_index(r0 + i as isize, rows);
        for (j, &w_c) in wc.iter().enumerate() {
            let cj = mirror_index(c0 + j as isize, cols);
            total += w_r * w_c * data[ri * cols + cj];
        }
    }
    total
}

/// In-place cubic B-spline prefilter along one axis (one row or column),
/// mirror ("whole-sample symmetric") boundary conditions.
///
/// Transcribed from `apply_filter`/`_init_causal_mirror`/
/// `_init_anticausal_mirror`/`_apply_filter_gain` in
/// `scipy/ndimage/src/ni_splines.c` (scipy 1.9.3), single-pole cubic case
/// (`z = sqrt(3) - 2`).
///
/// Probe finding (`probe5.py`): `scipy.ndimage.spline_filter(..., mode=
/// 'constant')` produces BIT-IDENTICAL coefficients to `mode='mirror'` --
/// confirmed directly against `_get_spline_boundary_mode` in
/// `ni_interpolation.c`, which routes `NI_EXTEND_CONSTANT` to
/// `NI_EXTEND_MIRROR` for prefiltering ("Modes without an analytic prefilter
/// ... use mirror extension"). So the mask resample's nominal
/// `mode='constant'` prefilter step always behaves like mirror, regardless
/// of the requested mode; only the final per-point evaluation's `cval`
/// cutoff (see [`sample_cubic`]) is actually "constant".
fn cubic_bspline_prefilter_1d(data: &mut [f64]) {
    let n = data.len();
    if n < 2 {
        return;
    }
    let z = 3.0_f64.sqrt() - 2.0;
    let gain = (1.0 - z) * (1.0 - 1.0 / z);
    for v in data.iter_mut() {
        *v *= gain;
    }
    let z_n_1 = z.powi((n - 1) as i32);
    let mut c0 = data[0] + z_n_1 * data[n - 1];
    let mut z_i = z;
    for i in 1..(n - 1) {
        c0 += z_i * (data[i] + z_n_1 * data[n - 1 - i]);
        z_i *= z;
    }
    c0 /= 1.0 - z_n_1 * z_n_1;
    data[0] = c0;
    for i in 1..n {
        data[i] += z * data[i - 1];
    }
    data[n - 1] = (z * data[n - 2] + data[n - 1]) * z / (z * z - 1.0);
    for i in (0..(n - 1)).rev() {
        data[i] = z * (data[i + 1] - data[i]);
    }
}

/// Separable 2D cubic B-spline prefilter (rows, then columns).
pub(crate) fn cubic_bspline_prefilter_2d(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = data.to_vec();
    for row in out.chunks_exact_mut(cols) {
        cubic_bspline_prefilter_1d(row);
    }
    let mut col_buf = vec![0.0; rows];
    for c in 0..cols {
        for r in 0..rows {
            col_buf[r] = out[r * cols + c];
        }
        cubic_bspline_prefilter_1d(&mut col_buf);
        for r in 0..rows {
            out[r * cols + c] = col_buf[r];
        }
    }
    out
}

/// Resample `data` (bilinear, order=1) onto an `out_rows x out_cols` grid
/// where output `(r, c)` samples source coordinate `(r / scale, c / scale)`
/// -- `numpy.mgrid[0:out_rows, 0:out_cols] / scale` in the original.
fn resample_bilinear(
    data: &[f64],
    rows: usize,
    cols: usize,
    out_rows: usize,
    out_cols: usize,
    scale: f64,
    precision: Precision,
) -> Vec<f64> {
    let mut out = vec![0.0; out_rows * out_cols];
    for r in 0..out_rows {
        let ii = r as f64 / scale;
        for c in 0..out_cols {
            let jj = c as f64 / scale;
            out[r * out_cols + c] = sample_bilinear(data, rows, cols, ii, jj, precision);
        }
    }
    out
}

/// Resample a boolean mask (cubic prefilter on the 0.0/1.0 cast, threshold
/// `> 0.9`), matching `map_coordinates(mask.astype(float), ...) > 0.9` with
/// its default `order=3, prefilter=True`.
fn resample_mask(
    mask: &[bool],
    rows: usize,
    cols: usize,
    out_rows: usize,
    out_cols: usize,
    scale: f64,
) -> Vec<bool> {
    let mask_f: Vec<f64> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let coeffs = cubic_bspline_prefilter_2d(&mask_f, rows, cols);
    let mut out = vec![false; out_rows * out_cols];
    for r in 0..out_rows {
        let ii = r as f64 / scale;
        for c in 0..out_cols {
            let jj = c as f64 / scale;
            out[r * out_cols + c] = sample_cubic(&coeffs, rows, cols, ii, jj) > 0.9;
        }
    }
    out
}

/// `skimage.morphology.disk(radius, dtype=bool)`'s true offsets relative to
/// its own center: `(2 * radius + 1)^2` square, true where
/// `dr^2 + dc^2 <= radius^2` (confirmed against a live `disk()` call).
fn disk_offsets(radius: usize) -> Vec<(isize, isize)> {
    let r = radius as isize;
    let mut offsets = Vec::new();
    for dr in -r..=r {
        for dc in -r..=r {
            if dr * dr + dc * dc <= r * r {
                offsets.push((dr, dc));
            }
        }
    }
    offsets
}

/// Grayscale erosion with `disk(radius)` (min filter), ignoring out-of-bounds
/// neighbors entirely (equivalent to padding with `+inf`).
///
/// Probe finding (`probe7_morph_match.py`): `skimage.morphology.erosion`
/// with an explicit `footprint` does NOT use scipy's usual `grey_erosion`
/// default border mode (`'reflect'`, i.e. duplicate-edge) -- it simply
/// excludes any neighbor offset that falls outside the array from the
/// min/max, confirmed by exhaustive comparison against a naive
/// bounds-checked reference over many random small arrays/radii.
fn grey_erosion(img: &[f64], rows: usize, cols: usize, radius: usize) -> Vec<f64> {
    disk_filter(img, rows, cols, radius, true)
}

/// Grayscale dilation with `disk(radius)` (max filter), ignoring out-of-bounds
/// neighbors entirely (equivalent to padding with `-inf`). See
/// [`grey_erosion`] for the border-handling probe finding (dilation is the
/// same filter with `max` instead of `min`).
fn grey_dilation(img: &[f64], rows: usize, cols: usize, radius: usize) -> Vec<f64> {
    disk_filter(img, rows, cols, radius, false)
}

/// Min or max filter over `disk(radius)`.
///
/// A disk is a stack of horizontal runs: the row `dr` away reaches `w(dr)`
/// pixels to each side. So the result is, per pixel, the min (or max) over the
/// `2 * radius + 1` rows of one horizontal window each. Each distinct window
/// width is filtered once over the whole image (van Herk / Gil-Werman, three
/// operations per pixel whatever the width), then rows are combined. A radius
/// of 10 takes about 40 operations per pixel instead of the 317 a
/// neighbour-by-neighbour scan needs. Only min, max and copies are involved, so
/// the pixels are the same as the scan's.
///
/// `NaN` pixels follow `f64::min` and `f64::max`, which skip them; padding with
/// infinity would change that for a window that is all `NaN`, so images with a
/// `NaN` take the scan.
fn disk_filter(img: &[f64], rows: usize, cols: usize, radius: usize, take_min: bool) -> Vec<f64> {
    let (combine, identity): (fn(f64, f64) -> f64, f64) = if take_min {
        (f64::min, f64::INFINITY)
    } else {
        (f64::max, f64::NEG_INFINITY)
    };
    if img.iter().any(|value| value.is_nan()) {
        let offsets = disk_offsets(radius);
        return extremum_filter_by_offsets(img, rows, cols, &offsets, combine);
    }
    // Half-width of the run at each row offset 0..=radius (symmetric).
    let reach: Vec<usize> = (0..=radius)
        .map(|dr| {
            let mut width = radius;
            while dr * dr + width * width > radius * radius {
                width -= 1;
            }
            width
        })
        .collect();
    let mut filtered: BTreeMap<usize, Cow<[f64]>> = BTreeMap::new();
    for &width in &reach {
        filtered.entry(width).or_insert_with(|| {
            if width == 0 {
                Cow::Borrowed(img)
            } else {
                Cow::Owned(window_filter(img, rows, cols, width, combine, identity))
            }
        });
    }
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        let dest = &mut out[r * cols..(r + 1) * cols];
        dest.copy_from_slice(&filtered[&reach[0]][r * cols..(r + 1) * cols]);
        for dr in 1..=radius {
            let source = &filtered[&reach[dr]];
            for source_row in [r.checked_sub(dr), (r + dr < rows).then_some(r + dr)]
                .into_iter()
                .flatten()
            {
                for (d, &v) in dest.iter_mut().zip(&source[source_row * cols..]) {
                    *d = combine(*d, v);
                }
            }
        }
    }
    out
}

/// Min or max over the window `[c - width, c + width]` of each row, clipped to
/// the row (van Herk / Gil-Werman, with `identity` padding on both sides).
fn window_filter(
    img: &[f64],
    rows: usize,
    cols: usize,
    width: usize,
    combine: fn(f64, f64) -> f64,
    identity: f64,
) -> Vec<f64> {
    let len = 2 * width + 1;
    let padded_len = (cols + 2 * width).div_ceil(len) * len;
    let mut padded = vec![identity; padded_len];
    let mut prefix = vec![identity; padded_len];
    let mut suffix = vec![identity; padded_len];
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        padded[width..width + cols].copy_from_slice(&img[r * cols..(r + 1) * cols]);
        for block in (0..padded_len).step_by(len) {
            prefix[block] = padded[block];
            for k in 1..len {
                prefix[block + k] = combine(prefix[block + k - 1], padded[block + k]);
            }
            suffix[block + len - 1] = padded[block + len - 1];
            for k in (0..len - 1).rev() {
                suffix[block + k] = combine(suffix[block + k + 1], padded[block + k]);
            }
        }
        for c in 0..cols {
            out[r * cols + c] = combine(suffix[c], prefix[c + len - 1]);
        }
    }
    out
}

/// Min or max over `offsets`, one neighbour at a time, skipping neighbours
/// outside the image. The definition [`disk_filter`] has to agree with; it is
/// also its path for images with a `NaN`.
fn extremum_filter_by_offsets(
    img: &[f64],
    rows: usize,
    cols: usize,
    offsets: &[(isize, isize)],
    combine: fn(f64, f64) -> f64,
) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let mut best: Option<f64> = None;
            for &(dr, dc) in offsets {
                let rr = r as isize + dr;
                let cc = c as isize + dc;
                if rr >= 0 && rr < rows as isize && cc >= 0 && cc < cols as isize {
                    let v = img[rr as usize * cols + cc as usize];
                    best = Some(match best {
                        Some(b) => combine(b, v),
                        None => v,
                    });
                }
            }
            // `offsets` always includes `(0, 0)` (disk(r) with r >= 0
            // contains its own center), so every pixel has at least one
            // in-bounds neighbor (itself).
            out[r * cols + c] = best.expect("disk offsets always include the center");
        }
    }
    out
}

/// Morphological reconstruction by dilation with the 4-connected footprint
/// `disk(1)`: `skimage.morphology.reconstruction(seed, mask_image,
/// method='dilation', footprint=...)`.
///
/// Reconstruction by dilation is *defined* as the unique maximal fixed point of
/// "dilate, cap by the mask, repeat" (see [`reconstruct_by_iteration`]), so any
/// correct algorithm returns the same pixels. This one is Vincent's hybrid
/// algorithm (1993): a raster pass, an anti-raster pass that also queues the
/// pixels that still have to spread, then a first-in first-out queue until
/// nothing is left. It touches each pixel a few times instead of once per
/// pixel of the longest path, which is why it replaces the loop: the loop
/// needed one full-image pass for every pixel a bright region had to grow.
/// It only copies existing values (no arithmetic), so the result is bit for
/// bit what the loop gave.
///
/// The seed is not assumed to sit below the mask: one dilate-and-cap step runs
/// first, exactly as the definition does, and that leaves it below the mask.
/// `NaN` pixels follow `f64::min` and `f64::max`, which skip them; the
/// queue algorithm does not model that, so images with a `NaN` take the loop.
fn reconstruct_by_dilation(seed: &[f64], mask_image: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    if seed.iter().chain(mask_image).any(|value| value.is_nan()) {
        return reconstruct_by_iteration(seed, mask_image, rows, cols, &disk_offsets(1));
    }
    let mut cur = dilate_and_cap_once(seed, mask_image, rows, cols);

    // Raster order: each pixel takes the larger of itself and the neighbours
    // already visited (left and above), capped by the mask.
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let mut value = cur[i];
            if c > 0 {
                value = value.max(cur[i - 1]);
            }
            if r > 0 {
                value = value.max(cur[i - cols]);
            }
            cur[i] = value.min(mask_image[i]);
        }
    }

    // Anti-raster order: the same with the right and below neighbours. Those two
    // were visited before this pixel, so they have not seen its final value. If
    // one is still lower and still below its own mask, this pixel has to pass
    // its value on, so it joins the queue. (The left and upper neighbours are
    // visited next and take the value in this same pass.)
    let mut queue = VecDeque::new();
    for r in (0..rows).rev() {
        for c in (0..cols).rev() {
            let i = r * cols + c;
            let mut value = cur[i];
            if c + 1 < cols {
                value = value.max(cur[i + 1]);
            }
            if r + 1 < rows {
                value = value.max(cur[i + cols]);
            }
            let value = value.min(mask_image[i]);
            cur[i] = value;
            let is_lower = |q: usize| cur[q] < value && cur[q] < mask_image[q];
            if (c + 1 < cols && is_lower(i + 1)) || (r + 1 < rows && is_lower(i + cols)) {
                queue.push_back(i);
            }
        }
    }

    // Spread what is left, first in first out.
    while let Some(i) = queue.pop_front() {
        let value = cur[i];
        let (r, c) = (i / cols, i % cols);
        let neighbours = [
            (c > 0).then(|| i - 1),
            (c + 1 < cols).then(|| i + 1),
            (r > 0).then(|| i - cols),
            (r + 1 < rows).then(|| i + cols),
        ];
        for q in neighbours.into_iter().flatten() {
            if cur[q] < value && cur[q] < mask_image[q] {
                cur[q] = value.min(mask_image[q]);
                queue.push_back(q);
            }
        }
    }
    cur
}

/// One step of the definition: grey dilation with `disk(1)`, capped by the mask.
fn dilate_and_cap_once(seed: &[f64], mask_image: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let mut value = seed[i];
            if c > 0 {
                value = value.max(seed[i - 1]);
            }
            if c + 1 < cols {
                value = value.max(seed[i + 1]);
            }
            if r > 0 {
                value = value.max(seed[i - cols]);
            }
            if r + 1 < rows {
                value = value.max(seed[i + cols]);
            }
            out.push(value.min(mask_image[i]));
        }
    }
    out
}

/// The definition of reconstruction by dilation, run literally: dilate, cap by
/// the mask, repeat until a fixed point. Probe finding (`probe8_reconstruction.py`):
/// skimage's own hybrid algorithm and this loop gave bit-identical results over
/// many random cases. It is the slow path, used only for images with `NaN`.
fn reconstruct_by_iteration(
    seed: &[f64],
    mask_image: &[f64],
    rows: usize,
    cols: usize,
    offsets: &[(isize, isize)],
) -> Vec<f64> {
    let mut cur = seed.to_vec();
    // Each pixel can only move towards its mask cap and is bounded by it;
    // a fixed point is reached well within a few times the pixel count for
    // any real image. This bound only guards against a logic bug turning
    // into an infinite loop, not a legitimate slow convergence.
    let max_iter = rows
        .saturating_mul(cols)
        .saturating_mul(4)
        .saturating_add(1_000);
    for _ in 0..max_iter {
        let dilated = extremum_filter_by_offsets(&cur, rows, cols, offsets, f64::max);
        let mut changed = false;
        let mut next = vec![0.0; rows * cols];
        for i in 0..rows * cols {
            let v = dilated[i].min(mask_image[i]);
            if v != cur[i] {
                changed = true;
            }
            next[i] = v;
        }
        if !changed {
            return next;
        }
        cur = next;
    }
    cur
}

/// Python's two-argument builtin `max(a, b)`: `b` wins only if `b > a`, so a
/// `NaN` first argument "wins" (stays `NaN`) while a `NaN` second argument
/// "loses" (first argument, non-`NaN`, is kept). This is NOT the same as
/// `numpy.maximum`, which always propagates `NaN` -- see [`np_maximum`]. The
/// real module calls plain `max(startmean, numpy.finfo(float).eps)` for the
/// image-level clamp.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `numpy.maximum(a, b)`: propagates `NaN` regardless of argument order,
/// unlike [`py_max`]. The real module calls `numpy.maximum(current_mean,
/// numpy.finfo(float).eps)` for each object's baseline clamp -- so an object
/// with zero pixels under the mask (`current_mean` is `NaN`) gets a `NaN`
/// `start_mean` and reports `NaN` at every scale forever, since the
/// per-scale division by `start_mean` can never turn a `NaN` back into a
/// real number.
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Mean of `data[i]` over indices where `keep[i]` is true; `NaN` (via `0.0 /
/// 0.0`) if no indices are kept, matching `numpy.mean` on an empty slice.
fn masked_mean(data: &[f64], keep: &[bool]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (i, &k) in keep.iter().enumerate() {
        if k {
            sum += data[i];
            count += 1;
        }
    }
    sum / count as f64
}

/// Per-object mean of `data` over `masked_labels == k` for `k` in
/// `1..=nobjects`; `NaN` for any label with zero matching pixels.
fn per_object_means(data: &[f64], masked_labels: &[u32], nobjects: usize) -> Vec<f64> {
    let mut sums = vec![0.0; nobjects];
    let mut counts = vec![0usize; nobjects];
    for (i, &lab) in masked_labels.iter().enumerate() {
        if lab > 0 {
            let k = lab as usize - 1;
            sums[k] += data[i];
            counts[k] += 1;
        }
    }
    sums.iter()
        .zip(&counts)
        .map(|(&s, &c)| s / c as f64)
        .collect()
}

/// The pixels that lie inside at least one object of at least one set, and for
/// each set which of them belong to which object. The per-scale object means
/// only ever read those pixels, so the reconstruction is sampled there and
/// nowhere else. Pixels are kept in raster order, so every object's sum adds
/// its pixels in the same order [`per_object_means`] does.
struct Foreground {
    /// Raster index of every pixel inside some object.
    pixels: Vec<usize>,
    sets: Vec<SetPixels>,
}

struct SetPixels {
    /// For each pixel of this set, its position in [`Foreground::pixels`].
    slots: Vec<usize>,
    /// The same pixels' zero-based object numbers.
    objects: Vec<usize>,
    /// Pixels per object; zero for an object with no pixel under the mask.
    counts: Vec<usize>,
}

impl Foreground {
    /// `label_sets` pairs each set's (already masked) labels with its object
    /// count, which comes from the unmasked labels: an object the mask removes
    /// entirely still has a slot, and reports `NaN`.
    fn new(label_sets: &[(&[u32], usize)]) -> Self {
        let size = label_sets.first().map_or(0, |(labels, _)| labels.len());
        let pixels: Vec<usize> = (0..size)
            .filter(|&i| label_sets.iter().any(|(labels, _)| labels[i] > 0))
            .collect();
        let sets = label_sets
            .iter()
            .map(|&(labels, nobjects)| {
                let mut set = SetPixels {
                    slots: Vec::new(),
                    objects: Vec::new(),
                    counts: vec![0; nobjects],
                };
                for (slot, &i) in pixels.iter().enumerate() {
                    if labels[i] > 0 {
                        let object = labels[i] as usize - 1;
                        set.slots.push(slot);
                        set.objects.push(object);
                        set.counts[object] += 1;
                    }
                }
                set
            })
            .collect();
        Self { pixels, sets }
    }
}

impl SetPixels {
    /// Per-object mean of `at_foreground` (one value per [`Foreground::pixels`]
    /// entry); `NaN` for an object with no pixels, as in [`per_object_means`].
    fn means(&self, at_foreground: &[f64]) -> Vec<f64> {
        let mut sums = vec![0.0; self.counts.len()];
        for (&slot, &object) in self.slots.iter().zip(&self.objects) {
            sums[object] += at_foreground[slot];
        }
        sums.iter()
            .zip(&self.counts)
            .map(|(&sum, &count)| sum / count as f64)
            .collect()
    }
}

struct ObjectState {
    /// Position of this set in [`Foreground::sets`].
    set: usize,
    nobjects: usize,
    current_mean: Vec<f64>,
    start_mean: Vec<f64>,
}

/// Measure 2D `MeasureGranularity` image- and object-level spectra for
/// float64 pixels (e.g. atomic measurements or CP `Image(convert=False)`).
///
/// `pixels`/`mask` are row-major, length `rows * cols`. Each `objects` entry's
/// labels array is also row-major, length `rows * cols`, `0` meaning
/// background. `mask: None` means every pixel is valid.
///
/// Returns `Err` if `rows == 1` or `cols == 1` -- matching a genuine,
/// confirmed-live real-CellProfiler limitation: `run_on_image_setting`
/// divides by `orig_shape[dim] - 1` when projecting the reconstructed image
/// back to full resolution and raises `ZeroDivisionError` for a 1-row or
/// 1-column image. See `scripts/reference/generate_granularity.py` for the
/// equivalent real-oracle-side note.
pub fn measure(
    pixels: &[f64],
    objects: &[(&str, &[u32])],
    mask: Option<&[bool]>,
    rows: usize,
    cols: usize,
    config: &Config,
) -> Result<GranularityResult, String> {
    measure_with_precision(
        pixels,
        objects,
        mask,
        rows,
        cols,
        config,
        Precision::Float64,
    )
}

/// Measure a prepared CellProfiler float32 plane, using the same arguments
/// as [`measure`]. Input values are rounded to float32, not intensity-rescaled.
/// Image intermediates and image means preserve that precision while object
/// means (SciPy's labeled reductions) use float64 accumulation.
pub fn measure_float32(
    pixels: &[f64],
    objects: &[(&str, &[u32])],
    mask: Option<&[bool]>,
    rows: usize,
    cols: usize,
    config: &Config,
) -> Result<GranularityResult, String> {
    measure_with_precision(
        pixels,
        objects,
        mask,
        rows,
        cols,
        config,
        Precision::Float32,
    )
}

fn measure_with_precision(
    pixels: &[f64],
    objects: &[(&str, &[u32])],
    mask: Option<&[bool]>,
    rows: usize,
    cols: usize,
    config: &Config,
    precision: Precision,
) -> Result<GranularityResult, String> {
    if rows == 1 || cols == 1 {
        return Err(
            "MeasureGranularity on a 1-row or 1-column image divides by (dim - 1) in real \
             CellProfiler and raises ZeroDivisionError there; this is a real limitation, not \
             something this port papers over"
                .into(),
        );
    }
    let size = rows
        .checked_mul(cols)
        .ok_or("rows * cols overflowed usize")?;
    if pixels.len() != size {
        return Err(format!(
            "pixels length {} does not match rows*cols {size}",
            pixels.len()
        ));
    }
    if let Some(m) = mask {
        if m.len() != size {
            return Err(format!(
                "mask length {} does not match rows*cols {size}",
                m.len()
            ));
        }
    }
    for (name, labels) in objects {
        if labels.len() != size {
            return Err(format!(
                "object {name:?} labels length {} does not match rows*cols {size}",
                labels.len()
            ));
        }
    }
    if config.subsample_size <= 0.0 || config.image_sample_size <= 0.0 {
        return Err("subsample_size and image_sample_size must be positive".into());
    }

    let pixels = match precision {
        Precision::Float64 => Cow::Borrowed(pixels),
        Precision::Float32 => Cow::Owned(pixels.iter().map(|&p| precision.store(p)).collect()),
    };
    let orig_mask: Vec<bool> = match mask {
        Some(m) => m.to_vec(),
        None => vec![true; size],
    };
    let orig_rows_f = rows as f64;
    let orig_cols_f = cols as f64;

    // Downsample the image and mask ("granularity measurements" subsample).
    let subsample_size = config.subsample_size;
    let (new_shape_float, grid_rows, grid_cols, ds_pixels, ds_mask) = if subsample_size < 1.0 {
        let new_shape_float = [orig_rows_f * subsample_size, orig_cols_f * subsample_size];
        let grid_rows = ceil_usize(new_shape_float[0]);
        let grid_cols = ceil_usize(new_shape_float[1]);
        let ds_pixels = resample_bilinear(
            &pixels,
            rows,
            cols,
            grid_rows,
            grid_cols,
            subsample_size,
            precision,
        );
        let ds_mask = resample_mask(&orig_mask, rows, cols, grid_rows, grid_cols, subsample_size);
        (new_shape_float, grid_rows, grid_cols, ds_pixels, ds_mask)
    } else {
        (
            [orig_rows_f, orig_cols_f],
            rows,
            cols,
            pixels.to_vec(),
            orig_mask.clone(),
        )
    };
    if grid_rows == 0 || grid_cols == 0 {
        return Err("subsample_size produced an empty downsampled grid".into());
    }

    // Remove background pixels using a greyscale tophat filter
    // ("background reduction" subsample).
    let image_sample_size = config.image_sample_size;
    let (back_shape_float, back_rows, back_cols, back_pixels0, back_mask0) =
        if image_sample_size < 1.0 {
            let back_shape_float = [
                new_shape_float[0] * image_sample_size,
                new_shape_float[1] * image_sample_size,
            ];
            let back_rows = ceil_usize(back_shape_float[0]);
            let back_cols = ceil_usize(back_shape_float[1]);
            let back_pixels0 = resample_bilinear(
                &ds_pixels,
                grid_rows,
                grid_cols,
                back_rows,
                back_cols,
                image_sample_size,
                precision,
            );
            let back_mask0 = resample_mask(
                &ds_mask,
                grid_rows,
                grid_cols,
                back_rows,
                back_cols,
                image_sample_size,
            );
            (
                back_shape_float,
                back_rows,
                back_cols,
                back_pixels0,
                back_mask0,
            )
        } else {
            (
                new_shape_float,
                grid_rows,
                grid_cols,
                ds_pixels.clone(),
                ds_mask.clone(),
            )
        };
    if back_rows == 0 || back_cols == 0 {
        return Err("image_sample_size produced an empty background grid".into());
    }

    let masked: Vec<f64> = (0..back_rows * back_cols)
        .map(|i| if back_mask0[i] { back_pixels0[i] } else { 0.0 })
        .collect();
    let eroded = grey_erosion(&masked, back_rows, back_cols, config.element_size);
    let masked2: Vec<f64> = (0..back_rows * back_cols)
        .map(|i| if back_mask0[i] { eroded[i] } else { 0.0 })
        .collect();
    let dilated = grey_dilation(&masked2, back_rows, back_cols, config.element_size);

    let back_pixels_final: Vec<f64> = if image_sample_size < 1.0 {
        let mut out = vec![0.0; grid_rows * grid_cols];
        for r in 0..grid_rows {
            let ii = precision.projected_coordinate(
                r,
                back_shape_float[0] - 1.0,
                new_shape_float[0] - 1.0,
            );
            for c in 0..grid_cols {
                let jj = precision.projected_coordinate(
                    c,
                    back_shape_float[1] - 1.0,
                    new_shape_float[1] - 1.0,
                );
                out[r * grid_cols + c] =
                    sample_bilinear(&dilated, back_rows, back_cols, ii, jj, precision);
            }
        }
        out
    } else {
        dilated
    };

    let ds_pixels_bgsub: Vec<f64> = ds_pixels
        .iter()
        .zip(&back_pixels_final)
        .map(|(&p, &b)| {
            let v = precision.subtract(p, b);
            if v < 0.0 {
                0.0
            } else {
                v
            }
        })
        .collect();

    // Per-object-set full-resolution baseline means, independent of the
    // downsampling above.
    let mut obj_state: BTreeMap<String, ObjectState> = BTreeMap::new();
    let mut masked_sets: Vec<Vec<u32>> = Vec::new();
    let mut set_sizes: Vec<usize> = Vec::new();
    for &(name, labels) in objects {
        let nobjects = labels.iter().copied().max().unwrap_or(0) as usize;
        let masked_labels: Vec<u32> = (0..size)
            .map(|i| if orig_mask[i] { labels[i] } else { 0 })
            .collect();
        let current_mean = per_object_means(&pixels, &masked_labels, nobjects);
        let start_mean: Vec<f64> = current_mean
            .iter()
            .map(|&m| np_maximum(m, NP_EPS))
            .collect();
        obj_state.insert(
            name.to_owned(),
            ObjectState {
                set: masked_sets.len(),
                nobjects,
                current_mean,
                start_mean,
            },
        );
        masked_sets.push(masked_labels);
        set_sizes.push(nobjects);
    }
    let masked_refs: Vec<(&[u32], usize)> = masked_sets
        .iter()
        .zip(&set_sizes)
        .map(|(labels, &nobjects)| (labels.as_slice(), nobjects))
        .collect();
    let foreground = Foreground::new(&masked_refs);
    // Where each full-resolution row and column falls on the working grid.
    let row_axes: Vec<Axis> = (0..rows)
        .map(|r| {
            let ii = precision.projected_coordinate(r, new_shape_float[0] - 1.0, orig_rows_f - 1.0);
            Axis::new(ii, grid_rows)
        })
        .collect();
    let col_axes: Vec<Axis> = (0..cols)
        .map(|c| {
            let jj = precision.projected_coordinate(c, new_shape_float[1] - 1.0, orig_cols_f - 1.0);
            Axis::new(jj, grid_cols)
        })
        .collect();

    let ng = config.granular_spectrum_length;
    let startmean = precision.mean(&ds_pixels_bgsub, &ds_mask);
    let mut ero: Vec<f64> = (0..grid_rows * grid_cols)
        .map(|i| if ds_mask[i] { ds_pixels_bgsub[i] } else { 0.0 })
        .collect();
    let mut currentmean = startmean;
    // Plain Python `max`, not `numpy.maximum` -- see [`py_max`]'s doc comment.
    let startmean_clamped = py_max(startmean, NP_EPS);

    let mut image_out = Vec::with_capacity(ng);
    let mut objects_out: BTreeMap<String, Vec<Vec<f64>>> = objects
        .iter()
        .map(|&(name, _)| (name.to_owned(), Vec::with_capacity(ng)))
        .collect();

    for _scale in 1..=ng {
        let prevmean = currentmean;
        let ero_masked: Vec<f64> = (0..grid_rows * grid_cols)
            .map(|i| if ds_mask[i] { ero[i] } else { 0.0 })
            .collect();
        ero = grey_erosion(&ero_masked, grid_rows, grid_cols, 1);
        let rec = reconstruct_by_dilation(&ero, &ds_pixels_bgsub, grid_rows, grid_cols);
        currentmean = precision.mean(&rec, &ds_mask);
        let gs = precision.subtract(prevmean, currentmean) * 100.0 / startmean_clamped;
        image_out.push(gs);

        // Rescale `rec` (at the downsampled grid resolution) back up to the
        // ORIGINAL full resolution, but only where an object has a pixel: the
        // object means below read nothing else.
        let at_foreground: Vec<f64> = foreground
            .pixels
            .iter()
            .map(|&i| {
                sample_axes(
                    &rec,
                    grid_cols,
                    &row_axes[i / cols],
                    &col_axes[i % cols],
                    precision,
                )
            })
            .collect();

        for &(name, _labels) in objects {
            let state = obj_state
                .get_mut(name)
                .expect("inserted above for every name");
            let gss = if state.nobjects > 0 {
                let new_mean = foreground.sets[state.set].means(&at_foreground);
                let gss: Vec<f64> = state
                    .current_mean
                    .iter()
                    .zip(&new_mean)
                    .zip(&state.start_mean)
                    .map(|((&cur, &new), &start)| (cur - new) * 100.0 / start)
                    .collect();
                state.current_mean = new_mean;
                gss
            } else {
                Vec::new()
            };
            objects_out
                .get_mut(name)
                .expect("inserted above for every name")
                .push(gss);
        }
    }

    Ok(GranularityResult {
        image: image_out,
        objects: objects_out,
    })
}

#[cfg(test)]
#[allow(clippy::useless_vec)]
mod tests {
    use super::*;

    fn assert_values(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: length mismatch (actual {}, expected {})",
            actual.len(),
            expected.len()
        );
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            let tol = 1e-9 + 1e-6 * e.abs();
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual {a:?} vs expected {e:?} (tolerance {tol:?})"
            );
        }
    }

    // Generated by scripts/reference/generate_granularity.py; real-oracle
    // fixtures from fixtures/granularity/. One #[test] per fixture file.
    include!("../../../fixtures/granularity/oracle_tests.rs");

    /// The definition of morphological reconstruction by dilation that the
    /// first version of this port used: dilate, cap by the mask, repeat until
    /// nothing changes. Slow, and kept here only as the reference the fast
    /// version has to match exactly.
    fn reference_reconstruction(
        seed: &[f64],
        mask_image: &[f64],
        rows: usize,
        cols: usize,
    ) -> Vec<f64> {
        let offsets = disk_offsets(1);
        let mut cur = seed.to_vec();
        loop {
            let dilated = extremum_filter_by_offsets(&cur, rows, cols, &offsets, f64::max);
            let next: Vec<f64> = dilated
                .iter()
                .zip(mask_image)
                .map(|(&d, &m)| d.min(m))
                .collect();
            if next
                .iter()
                .zip(&cur)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return next;
            }
            cur = next;
        }
    }

    /// Small deterministic generator (xorshift64*), so a failing case can be
    /// replayed from its seed.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        /// A value from a few levels, so ties and flat plateaus are common.
        fn level(&mut self, levels: u64) -> f64 {
            (self.next() >> 33) as f64 % levels as f64 / levels as f64
        }
    }

    fn same_values(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a.is_nan() && e.is_nan()) || a == e,
                "{label}[{i}]: got {a:?}, expected {e:?}"
            );
        }
    }

    #[test]
    fn reconstruction_matches_the_dilate_and_cap_definition() {
        for (rows, cols) in [(2, 2), (2, 9), (9, 2), (3, 5), (17, 9), (24, 31), (40, 40)] {
            for seed_value in 1..=12u64 {
                let mut rng = Lcg(seed_value * 7919 + (rows * 131 + cols) as u64);
                let levels = 2 + seed_value % 5;
                let mask: Vec<f64> = (0..rows * cols).map(|_| rng.level(levels)).collect();
                // Seeds below the mask, as the granularity loop produces...
                let low: Vec<f64> = mask
                    .iter()
                    .map(|&m| if rng.next() % 4 == 0 { m } else { 0.0 })
                    .collect();
                // ...and arbitrary seeds, some above the mask.
                let any: Vec<f64> = (0..rows * cols).map(|_| rng.level(levels + 3)).collect();
                for (name, seed) in [("below the mask", low), ("anywhere", any)] {
                    let expected = reference_reconstruction(&seed, &mask, rows, cols);
                    let actual = reconstruct_by_dilation(&seed, &mask, rows, cols);
                    same_values(
                        &actual,
                        &expected,
                        &format!("{rows}x{cols} seed {seed_value}, seed {name}"),
                    );
                }
            }
        }
    }

    #[test]
    fn reconstruction_follows_a_long_corridor_in_one_pass() {
        // A serpentine corridor about 20,000 pixels long. Dilating until
        // nothing changes needs one full-image pass per pixel of corridor.
        let (rows, cols) = (201, 201);
        let mut mask = vec![0.0; rows * cols];
        for r in 0..rows {
            if r % 2 == 0 {
                for c in 0..cols {
                    mask[r * cols + c] = 0.75;
                }
            } else {
                // A single gap in each wall, alternating ends.
                let gap = if (r / 2) % 2 == 0 { cols - 1 } else { 0 };
                mask[r * cols + gap] = 0.75;
            }
        }
        let mut seed = vec![0.0; rows * cols];
        seed[0] = 0.75;
        let result = reconstruct_by_dilation(&seed, &mask, rows, cols);
        same_values(&result, &mask, "the whole corridor fills, the walls stay");
    }

    #[test]
    fn reconstruction_keeps_the_old_answer_when_a_pixel_is_nan() {
        let (rows, cols) = (9, 11);
        let mut rng = Lcg(99);
        let mut mask: Vec<f64> = (0..rows * cols).map(|_| rng.level(4)).collect();
        let seed: Vec<f64> = mask
            .iter()
            .map(|&m| if rng.next() % 3 == 0 { m } else { 0.0 })
            .collect();
        mask[4 * cols + 5] = f64::NAN;
        let expected = reference_reconstruction(&seed, &mask, rows, cols);
        let actual = reconstruct_by_dilation(&seed, &mask, rows, cols);
        same_values(&actual, &expected, "NaN in the mask");
    }

    #[test]
    fn disk_filters_match_the_neighbour_by_neighbour_definition() {
        // Radii from 0 to the opening's 10, on images that are smaller than,
        // equal to and larger than the disk, with plenty of ties.
        let shapes = [
            (1, 1),
            (1, 6),
            (7, 1),
            (2, 3),
            (5, 4),
            (9, 21),
            (23, 17),
            (40, 41),
        ];
        for radius in [0, 1, 2, 3, 5, 10] {
            let offsets = disk_offsets(radius);
            for (rows, cols) in shapes {
                let mut rng = Lcg((radius * 977 + rows * 31 + cols) as u64 + 1);
                let levels = 3 + (rows * cols % 40) as u64;
                let img: Vec<f64> = (0..rows * cols).map(|_| rng.level(levels)).collect();
                same_values(
                    &grey_erosion(&img, rows, cols, radius),
                    &extremum_filter_by_offsets(&img, rows, cols, &offsets, f64::min),
                    &format!("erosion radius {radius} on {rows}x{cols}"),
                );
                same_values(
                    &grey_dilation(&img, rows, cols, radius),
                    &extremum_filter_by_offsets(&img, rows, cols, &offsets, f64::max),
                    &format!("dilation radius {radius} on {rows}x{cols}"),
                );
            }
        }
    }

    #[test]
    fn disk_filters_keep_the_old_answer_when_a_pixel_is_nan() {
        let (rows, cols) = (12, 14);
        let mut rng = Lcg(321);
        let mut img: Vec<f64> = (0..rows * cols).map(|_| rng.level(11)).collect();
        img[5 * cols + 6] = f64::NAN;
        for radius in [1, 4] {
            let offsets = disk_offsets(radius);
            same_values(
                &grey_erosion(&img, rows, cols, radius),
                &extremum_filter_by_offsets(&img, rows, cols, &offsets, f64::min),
                &format!("erosion radius {radius} with a NaN"),
            );
        }
    }

    #[test]
    fn sampling_from_per_axis_tables_matches_the_point_sampler() {
        // Rows and columns have their own stencil and weights, so a whole
        // resample can build them once per row and once per column.
        for precision in [Precision::Float64, Precision::Float32] {
            for (rows, cols) in [(2, 2), (3, 7), (9, 4), (16, 16)] {
                let mut rng = Lcg((rows * 31 + cols) as u64);
                let data: Vec<f64> = (0..rows * cols).map(|_| rng.level(97)).collect();
                // In-range, on the edges, just outside, and far outside.
                let coordinate = |rng: &mut Lcg, len: usize| match rng.next() % 6 {
                    0 => 0.0,
                    1 => (len - 1) as f64,
                    2 => -0.25,
                    3 => len as f64,
                    _ => rng.level(1000) * (len - 1) as f64,
                };
                for _ in 0..200 {
                    let (r, c) = (coordinate(&mut rng, rows), coordinate(&mut rng, cols));
                    let expected = sample_bilinear(&data, rows, cols, r, c, precision);
                    let actual = sample_axes(
                        &data,
                        cols,
                        &Axis::new(r, rows),
                        &Axis::new(c, cols),
                        precision,
                    );
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{rows}x{cols} at ({r}, {c})"
                    );
                }
            }
        }
    }

    #[test]
    fn object_means_over_foreground_pixels_match_the_full_image_means() {
        let (rows, cols) = (23, 19);
        let mut rng = Lcg(5);
        let values: Vec<f64> = (0..rows * cols).map(|_| rng.level(1013)).collect();
        // Two object sets over the same grid; the second has an empty object
        // (label 3 never appears) and the first leaves much of the image alone.
        let first: Vec<u32> = (0..rows * cols)
            .map(|i| {
                if rng.next() % 3 == 0 {
                    (i % 4 + 1) as u32
                } else {
                    0
                }
            })
            .collect();
        let second: Vec<u32> = (0..rows * cols)
            .map(|i| match i % 5 {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => 0,
            })
            .collect();
        let sets = [first.as_slice(), second.as_slice()];
        let sized: Vec<(&[u32], usize)> = sets
            .iter()
            .map(|labels| (*labels, labels.iter().copied().max().unwrap() as usize))
            .collect();
        let foreground = Foreground::new(&sized);
        let at_foreground: Vec<f64> = foreground.pixels.iter().map(|&i| values[i]).collect();
        for (labels, set) in sets.iter().zip(&foreground.sets) {
            let nobjects = labels.iter().copied().max().unwrap() as usize;
            let expected = per_object_means(&values, labels, nobjects);
            let actual = set.means(&at_foreground);
            assert_eq!(actual.len(), nobjects);
            for (a, e) in actual.iter().zip(&expected) {
                assert!(
                    (a.is_nan() && e.is_nan()) || a.to_bits() == e.to_bits(),
                    "per-object mean: got {a:?}, expected {e:?}"
                );
            }
        }
        // A pixel in no object of any set is not visited at all.
        let covered = (0..rows * cols)
            .filter(|&i| first[i] > 0 || second[i] > 0)
            .count();
        assert_eq!(foreground.pixels.len(), covered);
    }

    #[test]
    fn rejects_single_row_image() {
        let pixels = [1.0, 2.0, 3.0];
        let labels: [u32; 3] = [1, 1, 1];
        let err = measure(
            &pixels,
            &[("Cells", &labels[..])],
            None,
            1,
            3,
            &Config {
                subsample_size: 1.0,
                image_sample_size: 1.0,
                element_size: 1,
                granular_spectrum_length: 2,
            },
        )
        .unwrap_err();
        assert!(err.contains("1-row"));
    }

    #[test]
    fn rejects_mismatched_pixel_length() {
        let pixels = [1.0, 2.0, 3.0, 4.0];
        let labels: [u32; 4] = [1, 1, 1, 1];
        let err = measure(
            &pixels[..3],
            &[("Cells", &labels[..])],
            None,
            2,
            2,
            &Config {
                subsample_size: 1.0,
                image_sample_size: 1.0,
                element_size: 1,
                granular_spectrum_length: 2,
            },
        )
        .unwrap_err();
        assert!(err.contains("pixels length"));
    }
}
