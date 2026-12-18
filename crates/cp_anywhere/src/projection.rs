//! Feature projection for single-cell reports, shared by Rust, Python and
//! WebAssembly.
//!
//! One call turns a table of per-object measurements into 2D coordinates:
//! [`standardize`] drops features that cannot help and z-scores the rest,
//! [`project`] places the objects with PCA or UMAP, and the result lists the
//! features that best track the plot's axes.
//!
//! The UMAP here follows the algorithm of McInnes, Healy and Melville
//! (arXiv:1802.03426) and the structure of `umap-learn`: exact nearest
//! neighbours, per-point smoothed kernels, a symmetric fuzzy union, the same
//! `a`, `b` curve fit and the same attractive and repulsive gradients. The
//! pieces that have no portable deterministic form differ on purpose:
//! neighbours are exact (no random NN-descent), the start is PCA, scaled to
//! 10 units, not a spectral embedding, and the sampler is MT19937. The graph
//! is checked against `umap-learn` in the tests. The coordinates are not
//! expected to equal `umap-learn`'s, only to preserve neighbourhoods as well.
//!
//! Every transcendental function comes from the `libm` crate and every sum
//! runs in a fixed order, so native and WebAssembly builds give the same
//! bits for the same input and seed.

use std::collections::BTreeMap;

use crate::mt19937::Mt19937;

/// The projection always has two output axes.
pub const OUTPUT_DIMENSIONS: usize = 2;
/// The `umap-learn` default; only `min_dist` is user-facing.
const SPREAD: f64 = 1.0;
const NEGATIVE_SAMPLE_RATE: usize = 5;
const LEARNING_RATE: f64 = 1.0;
const GRADIENT_CLIP: f64 = 4.0;
const SMOOTH_K_TOLERANCE: f64 = 1e-5;
const MIN_K_DIST_SCALE: f64 = 1e-3;
const SMOOTH_ITERATIONS: usize = 64;
const SMALL_DATA_EPOCHS: usize = 500;
const LARGE_DATA_EPOCHS: usize = 200;
const LARGE_DATA_ROWS: usize = 10_000;
const MAX_EPOCHS: usize = 20_000;
const MAX_NEIGHBORS: usize = 1_000;
/// The start is PCA scaled so its largest coordinate is this many units.
const INIT_MAX_COORD: f64 = 10.0;
const INIT_NOISE: f64 = 1e-4;
const PCA_BLOCK: usize = 10;
const PCA_MAX_ITERATIONS: usize = 500;
const PCA_TOLERANCE: f64 = 1e-13;
/// A row needs this many objects before a neighbourhood means anything.
pub const MIN_ROWS: usize = 3;

/// UMAP settings. `n_neighbors` counts the point itself, as in `umap-learn`.
#[derive(Clone, Debug, PartialEq)]
pub struct UmapParams {
    pub n_neighbors: usize,
    pub min_dist: f64,
    /// `None` picks 500 epochs, or 200 above 10,000 objects.
    pub n_epochs: Option<usize>,
    pub seed: u32,
}

impl Default for UmapParams {
    fn default() -> Self {
        Self {
            n_neighbors: 15,
            min_dist: 0.1,
            n_epochs: None,
            seed: 0,
        }
    }
}

/// How to place the objects.
#[derive(Clone, Debug, PartialEq)]
pub enum Method {
    Pca,
    Umap(UmapParams),
}

/// The features kept, z-scored. `z` is row-major with `kept.len()` columns.
#[derive(Clone, Debug, PartialEq)]
pub struct Standardized {
    pub z: Vec<f64>,
    pub kept: Vec<usize>,
}

/// A projection and what was used to make it.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    /// Row-major `(rows, 2)`.
    pub coords: Vec<f64>,
    /// Input columns that were used.
    pub kept: Vec<usize>,
    /// Input columns, best match to the plot axes first. Only `kept` columns.
    pub ranked: Vec<usize>,
    /// Share of the variance on each axis (PCA only).
    pub explained: Option<[f64; 2]>,
    /// The fitted `(a, b)` of the UMAP low-dimensional kernel.
    pub curve: Option<(f64, f64)>,
    pub epochs: Option<usize>,
    /// Neighbours used after limiting to the data size (UMAP only).
    pub neighbors: Option<usize>,
}

fn check_table(data: &[f64], rows: usize, cols: usize) -> Result<(), String> {
    if rows < MIN_ROWS {
        return Err(format!("need at least {MIN_ROWS} objects, got {rows}"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "the table is too large".to_owned())?;
    if data.len() != expected {
        return Err(format!(
            "expected {rows} x {cols} = {expected} values, got {}",
            data.len()
        ));
    }
    Ok(())
}

/// Drop features with no finite value or no spread, fill missing values with
/// the column median, then z-score each column (population standard deviation).
pub fn standardize(data: &[f64], rows: usize, cols: usize) -> Result<Standardized, String> {
    check_table(data, rows, cols)?;
    let mut kept = Vec::new();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for column in 0..cols {
        let mut finite: Vec<f64> = (0..rows)
            .map(|row| data[row * cols + column])
            .filter(|value| value.is_finite())
            .collect();
        if finite.is_empty() {
            continue;
        }
        finite.sort_by(f64::total_cmp);
        if finite[finite.len() - 1] <= finite[0] {
            continue;
        }
        let middle = finite.len() / 2;
        let median = if finite.len() % 2 == 1 {
            finite[middle]
        } else {
            (finite[middle - 1] + finite[middle]) / 2.0
        };
        let filled: Vec<f64> = (0..rows)
            .map(|row| {
                let value = data[row * cols + column];
                if value.is_finite() {
                    value
                } else {
                    median
                }
            })
            .collect();
        let mean = filled.iter().sum::<f64>() / rows as f64;
        let variance = filled.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / rows as f64;
        let spread = variance.sqrt();
        let spread = if spread == 0.0 { 1.0 } else { spread };
        columns.push(filled.iter().map(|v| (v - mean) / spread).collect());
        kept.push(column);
    }
    let width = kept.len();
    let mut z = vec![0.0; rows * width];
    for (j, column) in columns.iter().enumerate() {
        for (row, value) in column.iter().enumerate() {
            z[row * width + j] = *value;
        }
    }
    Ok(Standardized { z, kept })
}

/// Rank the columns of `data` by how well each tracks either axis of
/// `coords` (the larger absolute correlation with the two axes), best first.
/// Only columns that [`standardize`] keeps are listed.
pub fn rank_features(
    data: &[f64],
    rows: usize,
    cols: usize,
    coords: &[f64],
) -> Result<Vec<usize>, String> {
    let standardized = standardize(data, rows, cols)?;
    if coords.len() != rows * OUTPUT_DIMENSIONS || coords.iter().any(|c| !c.is_finite()) {
        return Err("coords must be finite (x, y) pairs, one per object".to_owned());
    }
    Ok(rank_standardized(&standardized, rows, coords))
}

fn rank_standardized(standardized: &Standardized, rows: usize, coords: &[f64]) -> Vec<usize> {
    let width = standardized.kept.len();
    let mut axes = [vec![0.0; rows], vec![0.0; rows]];
    for (axis, values) in axes.iter_mut().enumerate() {
        let column: Vec<f64> = (0..rows)
            .map(|row| coords[row * OUTPUT_DIMENSIONS + axis])
            .collect();
        let mean = column.iter().sum::<f64>() / rows as f64;
        let variance = column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / rows as f64;
        let spread = variance.sqrt();
        let spread = if spread == 0.0 { 1.0 } else { spread };
        for (target, value) in values.iter_mut().zip(&column) {
            *target = (value - mean) / spread;
        }
    }
    let mut scores: Vec<(usize, f64)> = (0..width)
        .map(|j| {
            let best = axes
                .iter()
                .map(|axis| {
                    let total: f64 = (0..rows)
                        .map(|row| standardized.z[row * width + j] * axis[row])
                        .sum();
                    (total / rows as f64).abs()
                })
                .fold(0.0, f64::max);
            (j, best)
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scores
        .into_iter()
        .map(|(j, _)| standardized.kept[j])
        .collect()
}

/// Project `data` (row-major, `rows` x `cols`, non-finite values allowed)
/// to two dimensions.
///
/// ```
/// use cp_anywhere::projection::{project, Method, UmapParams};
///
/// // Two groups of six objects with four measurements each, row-major.
/// let mut table = Vec::new();
/// for row in 0..12 {
///     let group = (row / 6) as f64;
///     for column in 0..4 {
///         table.push(10.0 * group + ((row * 7 + column * 3) % 5) as f64);
///     }
/// }
/// let umap = Method::Umap(UmapParams {
///     n_epochs: Some(100),
///     ..UmapParams::default()
/// });
/// let fit = project(&table, 12, 4, &umap).unwrap();
/// assert_eq!(fit.coords.len(), 12 * 2); // (x, y) for each object
/// assert_eq!(fit.kept, vec![0, 1, 2, 3]); // every column varies
/// assert_eq!(fit.neighbors, Some(11)); // 15 is limited to the table size
/// ```
pub fn project(
    data: &[f64],
    rows: usize,
    cols: usize,
    method: &Method,
) -> Result<Projection, String> {
    let standardized = standardize(data, rows, cols)?;
    let width = standardized.kept.len();
    if width < OUTPUT_DIMENSIONS {
        return Err(
            "need at least two features that vary between the objects to draw a projection"
                .to_owned(),
        );
    }
    let (coords, explained, curve, epochs, neighbors) = match method {
        Method::Pca => {
            let (coords, explained) = pca(&standardized.z, rows, width)?;
            (coords, Some(explained), None, None, None)
        }
        Method::Umap(params) => {
            let fit = umap(&standardized.z, rows, width, params)?;
            (
                fit.coords,
                None,
                Some((fit.a, fit.b)),
                Some(fit.epochs),
                Some(fit.neighbors),
            )
        }
    };
    let ranked = rank_standardized(&standardized, rows, &coords);
    Ok(Projection {
        coords,
        kept: standardized.kept,
        ranked,
        explained,
        curve,
        epochs,
        neighbors,
    })
}

// ---------------------------------------------------------------------------
// PCA
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random start vector entry in [-0.5, 0.5).
fn start_entry(i: usize, j: usize, salt: usize) -> f64 {
    let mut x = (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add((j as u32).wrapping_mul(40_503))
        .wrapping_add((salt as u32).wrapping_mul(97_531))
        .wrapping_add(12_345);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    f64::from(x) / 4_294_967_296.0 - 0.5
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `ZᵀZ v` without forming `ZᵀZ`.
fn covariance_apply(z: &[f64], rows: usize, width: usize, v: &[f64]) -> Vec<f64> {
    let mut projected = vec![0.0; rows];
    for (row, slot) in projected.iter_mut().enumerate() {
        *slot = dot(&z[row * width..(row + 1) * width], v);
    }
    let mut out = vec![0.0; width];
    for (row, scale) in projected.iter().enumerate() {
        for (target, value) in out.iter_mut().zip(&z[row * width..(row + 1) * width]) {
            *target += value * scale;
        }
    }
    out
}

/// Modified Gram-Schmidt. A direction with no length left (the data has less
/// rank than the block) is replaced with a fresh deterministic one.
fn orthonormalize(vectors: &mut [Vec<f64>], salt: usize) {
    for index in 0..vectors.len() {
        for attempt in 0..8 {
            if attempt > 0 {
                let width = vectors[index].len();
                for (i, slot) in vectors[index].iter_mut().enumerate() {
                    *slot = start_entry(i, index, salt * 8 + attempt);
                }
                let _ = width;
            }
            for previous in 0..index {
                for _ in 0..2 {
                    let (head, tail) = vectors.split_at_mut(index);
                    let overlap = dot(&tail[0], &head[previous]);
                    for (value, basis) in tail[0].iter_mut().zip(&head[previous]) {
                        *value -= overlap * basis;
                    }
                }
            }
            let norm = dot(&vectors[index], &vectors[index]).sqrt();
            if norm > 1e-10 {
                for value in &mut vectors[index] {
                    *value /= norm;
                }
                break;
            }
        }
    }
}

/// Eigen-decomposition of a small symmetric matrix by cyclic Jacobi rotations.
/// Returns eigenvalues in descending order and the matching eigenvectors as
/// columns of the row-major `n x n` matrix.
fn jacobi_eigen(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j] * a[i * n + j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[y * n + y].total_cmp(&a[x * n + x]).then(x.cmp(&y)));
    let values = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vectors = vec![0.0; n * n];
    for (new, &old) in order.iter().enumerate() {
        for k in 0..n {
            vectors[k * n + new] = v[k * n + old];
        }
    }
    (values, vectors)
}

/// The top two principal components of `z` (already centred), by orthogonal
/// iteration on a block of directions with a Rayleigh-Ritz step. Each
/// component's sign is fixed so its largest loading is positive.
fn pca(z: &[f64], rows: usize, width: usize) -> Result<(Vec<f64>, [f64; 2]), String> {
    let total: f64 = z.iter().map(|v| v * v).sum();
    if total <= 0.0 || !total.is_finite() {
        return Err("the features have no variance to project".to_owned());
    }
    let block = width.min(PCA_BLOCK).min(rows);
    let mut basis: Vec<Vec<f64>> = (0..block)
        .map(|j| (0..width).map(|i| start_entry(i, j, 0)).collect())
        .collect();
    orthonormalize(&mut basis, 1);
    let mut previous = [f64::NAN; 2];
    let mut steady = 0;
    let (values, ritz) = loop_ritz(z, rows, width, &mut basis, &mut previous, &mut steady);
    let mut coords = vec![0.0; rows * OUTPUT_DIMENSIONS];
    let mut explained = [0.0; 2];
    for axis in 0..OUTPUT_DIMENSIONS {
        let mut direction = vec![0.0; width];
        for (j, vector) in basis.iter().enumerate() {
            let weight = ritz[j * block + axis];
            for (target, value) in direction.iter_mut().zip(vector) {
                *target += weight * value;
            }
        }
        let mut largest = 0;
        for (i, value) in direction.iter().enumerate() {
            if value.abs() > direction[largest].abs() {
                largest = i;
            }
        }
        if direction[largest] < 0.0 {
            for value in &mut direction {
                *value = -*value;
            }
        }
        for row in 0..rows {
            coords[row * OUTPUT_DIMENSIONS + axis] =
                dot(&z[row * width..(row + 1) * width], &direction);
        }
        explained[axis] = values[axis].max(0.0) / total;
    }
    Ok((coords, explained))
}

fn loop_ritz(
    z: &[f64],
    rows: usize,
    width: usize,
    basis: &mut [Vec<f64>],
    previous: &mut [f64; 2],
    steady: &mut usize,
) -> (Vec<f64>, Vec<f64>) {
    let block = basis.len();
    let mut iteration = 0;
    loop {
        let applied: Vec<Vec<f64>> = basis
            .iter()
            .map(|v| covariance_apply(z, rows, width, v))
            .collect();
        let mut small = vec![0.0; block * block];
        for a in 0..block {
            for b in 0..block {
                small[a * block + b] = dot(&basis[a], &applied[b]);
            }
        }
        for a in 0..block {
            for b in (a + 1)..block {
                let mean = (small[a * block + b] + small[b * block + a]) / 2.0;
                small[a * block + b] = mean;
                small[b * block + a] = mean;
            }
        }
        let (values, vectors) = jacobi_eigen(&small, block);
        let moved = (0..OUTPUT_DIMENSIONS)
            .map(|k| (values[k] - previous[k]).abs() / values[k].abs().max(1e-300))
            .fold(0.0, f64::max);
        *steady = if moved < PCA_TOLERANCE {
            *steady + 1
        } else {
            0
        };
        *previous = [values[0], values[1]];
        iteration += 1;
        if *steady >= 2 || iteration >= PCA_MAX_ITERATIONS {
            return (values, vectors);
        }
        let mut next = applied;
        orthonormalize(&mut next, iteration + 1);
        for (target, source) in basis.iter_mut().zip(next) {
            *target = source;
        }
    }
}

// ---------------------------------------------------------------------------
// UMAP
// ---------------------------------------------------------------------------

/// Fit `1 / (1 + a x^(2b))` to the UMAP target curve (flat to `min_dist`,
/// then an exponential decay with scale `spread`) by Levenberg-Marquardt, as
/// `umap-learn` does with `scipy.optimize.curve_fit`.
pub fn fit_curve(min_dist: f64) -> Result<(f64, f64), String> {
    if !min_dist.is_finite() || !(0.0..=SPREAD).contains(&min_dist) {
        return Err(format!(
            "min_dist must be from 0 to {SPREAD}, got {min_dist}"
        ));
    }
    const POINTS: usize = 300;
    let xs: Vec<f64> = (0..POINTS)
        .map(|i| i as f64 * (SPREAD * 3.0) / (POINTS - 1) as f64)
        .collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| {
            if x < min_dist {
                1.0
            } else {
                libm::exp(-(x - min_dist) / SPREAD)
            }
        })
        .collect();
    let model = |a: f64, b: f64, x: f64| 1.0 / (1.0 + a * libm::pow(x, 2.0 * b));
    let cost = |a: f64, b: f64| -> f64 {
        xs.iter()
            .zip(&ys)
            .map(|(&x, &y)| {
                let r = model(a, b, x) - y;
                r * r
            })
            .sum()
    };
    let (mut a, mut b) = (1.0, 1.0);
    let mut lambda = 1e-3;
    let mut current = cost(a, b);
    for _ in 0..500 {
        let (mut jaa, mut jab, mut jbb, mut ga, mut gb) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&x, &y) in xs.iter().zip(&ys) {
            let power = if x > 0.0 { libm::pow(x, 2.0 * b) } else { 0.0 };
            let denominator = 1.0 + a * power;
            let residual = 1.0 / denominator - y;
            let da = -power / (denominator * denominator);
            let db = if x > 0.0 {
                -a * power * 2.0 * libm::log(x) / (denominator * denominator)
            } else {
                0.0
            };
            jaa += da * da;
            jab += da * db;
            jbb += db * db;
            ga += da * residual;
            gb += db * residual;
        }
        let mut improved = false;
        for _ in 0..40 {
            let (damped_aa, damped_bb) = (jaa * (1.0 + lambda), jbb * (1.0 + lambda));
            let det = damped_aa * damped_bb - jab * jab;
            if det.abs() < 1e-300 {
                lambda *= 10.0;
                continue;
            }
            let step_a = -(damped_bb * ga - jab * gb) / det;
            let step_b = -(damped_aa * gb - jab * ga) / det;
            let (next_a, next_b) = (a + step_a, b + step_b);
            if next_a > 0.0 && next_b > 0.0 {
                let next = cost(next_a, next_b);
                if next < current {
                    let relative = (current - next) / current.max(1e-300);
                    a = next_a;
                    b = next_b;
                    current = next;
                    lambda = (lambda / 3.0).max(1e-12);
                    improved = true;
                    if relative < 1e-14 {
                        return Ok((a, b));
                    }
                    break;
                }
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    Ok((a, b))
}

/// Exact `k` nearest neighbours of every row, the row itself first.
fn nearest_neighbors(z: &[f64], rows: usize, width: usize, k: usize) -> (Vec<usize>, Vec<f64>) {
    let mut indices = Vec::with_capacity(rows * k);
    let mut distances = Vec::with_capacity(rows * k);
    let mut candidates: Vec<(f64, u8, usize)> = Vec::with_capacity(rows);
    for i in 0..rows {
        candidates.clear();
        let row = &z[i * width..(i + 1) * width];
        for j in 0..rows {
            let other = &z[j * width..(j + 1) * width];
            let mut squared = 0.0;
            for (x, y) in row.iter().zip(other) {
                let d = x - y;
                squared += d * d;
            }
            candidates.push((squared, u8::from(j != i), j));
        }
        let order = |a: &(f64, u8, usize), b: &(f64, u8, usize)| {
            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
        };
        candidates.select_nth_unstable_by(k - 1, order);
        candidates[..k].sort_by(order);
        for &(squared, _, j) in &candidates[..k] {
            indices.push(j);
            distances.push(squared.sqrt());
        }
    }
    (indices, distances)
}

/// Per-point kernel width `sigma` and connectivity offset `rho` so each
/// point's memberships sum to `log2(k)`.
fn smooth_knn(distances: &[f64], rows: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let target = libm::log2(k as f64);
    let mean_all = distances.iter().sum::<f64>() / distances.len() as f64;
    let mut sigmas = vec![0.0; rows];
    let mut rhos = vec![0.0; rows];
    for i in 0..rows {
        let own = &distances[i * k..(i + 1) * k];
        let rho = own.iter().copied().find(|&d| d > 0.0).unwrap_or(0.0);
        let (mut lo, mut hi, mut mid) = (0.0, f64::INFINITY, 1.0);
        for _ in 0..SMOOTH_ITERATIONS {
            let mut total = 0.0;
            for &distance in &own[1..] {
                let d = distance - rho;
                total += if d > 0.0 { libm::exp(-(d / mid)) } else { 1.0 };
            }
            if (total - target).abs() < SMOOTH_K_TOLERANCE {
                break;
            }
            if total > target {
                hi = mid;
                mid = (lo + hi) / 2.0;
            } else {
                lo = mid;
                mid = if hi.is_infinite() {
                    mid * 2.0
                } else {
                    (lo + hi) / 2.0
                };
            }
        }
        let floor = if rho > 0.0 {
            MIN_K_DIST_SCALE * (own.iter().sum::<f64>() / k as f64)
        } else {
            MIN_K_DIST_SCALE * mean_all
        };
        sigmas[i] = mid.max(floor);
        rhos[i] = rho;
    }
    (sigmas, rhos)
}

/// The symmetric fuzzy simplicial set of the data as sorted
/// `(row, column, weight)` triples: `A + Aᵀ - A∘Aᵀ` for the directed
/// memberships `A`. `n_neighbors` counts the point itself and is limited to
/// `rows - 1`.
pub fn fuzzy_graph(
    z: &[f64],
    rows: usize,
    width: usize,
    n_neighbors: usize,
) -> Result<Vec<(usize, usize, f64)>, String> {
    check_table(z, rows, width)?;
    let k = neighbor_count(rows, n_neighbors)?;
    let (indices, distances) = nearest_neighbors(z, rows, width, k);
    let (sigmas, rhos) = smooth_knn(&distances, rows, k);
    let mut directed: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for i in 0..rows {
        for slot in 0..k {
            let j = indices[i * k + slot];
            let distance = distances[i * k + slot];
            let weight = if j == i {
                0.0
            } else if distance - rhos[i] <= 0.0 || sigmas[i] == 0.0 {
                1.0
            } else {
                libm::exp(-((distance - rhos[i]) / sigmas[i]))
            };
            if weight > 0.0 {
                directed.insert((i, j), weight);
            }
        }
    }
    let mut union: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for (&(i, j), &w) in &directed {
        let reverse = directed.get(&(j, i)).copied();
        let other = reverse.unwrap_or(0.0);
        union.insert((i, j), (w + other) - w * other);
        if reverse.is_none() {
            union.insert((j, i), w);
        }
    }
    Ok(union
        .into_iter()
        .filter(|&(_, w)| w > 0.0)
        .map(|((i, j), w)| (i, j, w))
        .collect())
}

fn neighbor_count(rows: usize, n_neighbors: usize) -> Result<usize, String> {
    if !(2..=MAX_NEIGHBORS).contains(&n_neighbors) {
        return Err(format!(
            "n_neighbors must be from 2 to {MAX_NEIGHBORS}, got {n_neighbors}"
        ));
    }
    Ok(n_neighbors.min(rows - 1))
}

struct UmapFit {
    coords: Vec<f64>,
    a: f64,
    b: f64,
    epochs: usize,
    neighbors: usize,
}

/// A standard normal draw by the polar method, on `libm` for portable bits.
struct Normal<'a> {
    rng: &'a mut Mt19937,
    spare: Option<f64>,
}

impl Normal<'_> {
    fn draw(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        loop {
            let x = 2.0 * self.rng.next_double() - 1.0;
            let y = 2.0 * self.rng.next_double() - 1.0;
            let r2 = x * x + y * y;
            if r2 < 1.0 && r2 != 0.0 {
                let scale = (-2.0 * libm::log(r2) / r2).sqrt();
                self.spare = Some(scale * x);
                return scale * y;
            }
        }
    }
}

fn clip(value: f64) -> f64 {
    value.clamp(-GRADIENT_CLIP, GRADIENT_CLIP)
}

fn umap(z: &[f64], rows: usize, width: usize, params: &UmapParams) -> Result<UmapFit, String> {
    let epochs = params.n_epochs.unwrap_or(if rows <= LARGE_DATA_ROWS {
        SMALL_DATA_EPOCHS
    } else {
        LARGE_DATA_EPOCHS
    });
    if epochs == 0 || epochs > MAX_EPOCHS {
        return Err(format!(
            "n_epochs must be from 1 to {MAX_EPOCHS}, got {epochs}"
        ));
    }
    let (a, b) = fit_curve(params.min_dist)?;
    let neighbors = neighbor_count(rows, params.n_neighbors)?;
    let graph = fuzzy_graph(z, rows, width, params.n_neighbors)?;

    let (start, _) = pca(z, rows, width)?;
    let largest = start.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let expansion = if largest > 0.0 {
        INIT_MAX_COORD / largest
    } else {
        1.0
    };
    let mut rng = Mt19937::seed(params.seed);
    let mut normal = Normal {
        rng: &mut rng,
        spare: None,
    };
    let mut embedding: Vec<f64> = start
        .iter()
        .map(|v| v * expansion + INIT_NOISE * normal.draw())
        .collect();

    let max_weight = graph.iter().fold(0.0_f64, |m, e| m.max(e.2));
    let threshold = max_weight / epochs as f64;
    let edges: Vec<(usize, usize, f64)> = graph.into_iter().filter(|e| e.2 >= threshold).collect();
    let per_sample: Vec<f64> = edges
        .iter()
        .map(|e| {
            let samples = epochs as f64 * (e.2 / max_weight);
            epochs as f64 / samples
        })
        .collect();
    let per_negative: Vec<f64> = per_sample
        .iter()
        .map(|s| s / NEGATIVE_SAMPLE_RATE as f64)
        .collect();
    let mut next_sample = per_sample.clone();
    let mut next_negative = per_negative.clone();

    for epoch in 0..epochs {
        let alpha = LEARNING_RATE * (1.0 - epoch as f64 / epochs as f64);
        let epoch_f = epoch as f64;
        for (edge, &(j, k, _)) in edges.iter().enumerate() {
            if next_sample[edge] > epoch_f {
                continue;
            }
            let (cx, cy) = (embedding[j * 2], embedding[j * 2 + 1]);
            let (ox, oy) = (embedding[k * 2], embedding[k * 2 + 1]);
            let squared = (cx - ox) * (cx - ox) + (cy - oy) * (cy - oy);
            let coefficient = if squared > 0.0 {
                -2.0 * a * b * libm::pow(squared, b - 1.0) / (a * libm::pow(squared, b) + 1.0)
            } else {
                0.0
            };
            let gx = clip(coefficient * (cx - ox));
            let gy = clip(coefficient * (cy - oy));
            embedding[j * 2] += gx * alpha;
            embedding[j * 2 + 1] += gy * alpha;
            embedding[k * 2] -= gx * alpha;
            embedding[k * 2 + 1] -= gy * alpha;
            next_sample[edge] += per_sample[edge];

            let draws = ((epoch_f - next_negative[edge]) / per_negative[edge]) as usize;
            for _ in 0..draws {
                let other = normal.rng.interval(rows as u32 - 1) as usize;
                let (cx, cy) = (embedding[j * 2], embedding[j * 2 + 1]);
                let (ox, oy) = (embedding[other * 2], embedding[other * 2 + 1]);
                let squared = (cx - ox) * (cx - ox) + (cy - oy) * (cy - oy);
                let coefficient = if squared > 0.0 {
                    2.0 * b / ((0.001 + squared) * (a * libm::pow(squared, b) + 1.0))
                } else if other == j {
                    continue;
                } else {
                    0.0
                };
                let (gx, gy) = if coefficient > 0.0 {
                    (clip(coefficient * (cx - ox)), clip(coefficient * (cy - oy)))
                } else {
                    (GRADIENT_CLIP, GRADIENT_CLIP)
                };
                embedding[j * 2] += gx * alpha;
                embedding[j * 2 + 1] += gy * alpha;
            }
            next_negative[edge] += draws as f64 * per_negative[edge];
        }
    }
    Ok(UmapFit {
        coords: embedding,
        a,
        b,
        epochs,
        neighbors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator for test data (not the production RNG).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
    }

    fn clusters(per: usize, cols: usize, gap: f64) -> (Vec<f64>, Vec<usize>) {
        let mut seed = 12_345;
        let mut data = Vec::new();
        let mut labels = Vec::new();
        for cluster in 0..3 {
            for _ in 0..per {
                for c in 0..cols {
                    let center = if c % 3 == cluster { gap } else { 0.0 };
                    data.push(center + lcg(&mut seed));
                }
                labels.push(cluster);
            }
        }
        (data, labels)
    }

    #[test]
    fn the_curve_fit_matches_the_umap_learn_defaults() {
        let (a, b) = fit_curve(0.1).unwrap();
        assert!((a - 1.576_943_46).abs() < 1e-4, "a = {a}");
        assert!((b - 0.895_060_88).abs() < 1e-4, "b = {b}");
        assert!(fit_curve(-0.1).is_err());
        assert!(fit_curve(1.5).is_err());
        assert!(fit_curve(f64::NAN).is_err());
    }

    #[test]
    fn standardize_drops_flat_and_empty_columns_and_fills_gaps_with_the_median() {
        let nan = f64::NAN;
        // columns: varying with a gap, constant, all missing, varying
        let data = [
            1.0, 5.0, nan, 10.0, 2.0, 5.0, nan, 20.0, nan, 5.0, nan, 30.0, 4.0, 5.0, nan, 40.0,
        ];
        let s = standardize(&data, 4, 4).unwrap();
        assert_eq!(s.kept, vec![0, 3]);
        let width = 2;
        // The gap becomes the median of 1, 2, 4 = 2, so column 0 is [1, 2, 2, 4].
        let mean = 9.0 / 4.0;
        let spread = ((1.25_f64 * 1.25 + 0.25 * 0.25 * 2.0 + 1.75 * 1.75) / 4.0).sqrt();
        assert!((s.z[2 * width] - (2.0 - mean) / spread).abs() < 1e-12);
        for column in 0..width {
            let values: Vec<f64> = (0..4).map(|r| s.z[r * width + column]).collect();
            let mean: f64 = values.iter().sum::<f64>() / 4.0;
            let variance: f64 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
            assert!(mean.abs() < 1e-12 && (variance - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn bad_tables_are_refused() {
        assert!(standardize(&[1.0, 2.0], 2, 1)
            .unwrap_err()
            .contains("at least"));
        assert!(standardize(&[1.0; 5], 3, 2)
            .unwrap_err()
            .contains("expected"));
        let flat = vec![1.0; 12];
        let error = project(&flat, 4, 3, &Method::Pca).unwrap_err();
        assert!(error.contains("at least two features"), "{error}");
    }

    #[test]
    fn pca_recovers_the_variance_of_a_known_plane() {
        // Rows lie on a plane in 5-D: 3 units along one direction, 1 along another.
        let mut seed = 99;
        let (mut data, rows) = (Vec::new(), 200);
        for _ in 0..rows {
            let (s, t) = (lcg(&mut seed) * 6.0, lcg(&mut seed) * 2.0);
            data.extend([s, s + t, t, s - t, 0.5 * s]);
        }
        let projection = project(&data, rows, 5, &Method::Pca).unwrap();
        let [first, second] = projection.explained.unwrap();
        assert!(first > second && second > 0.0);
        // Standardized, the plane has rank 2: nothing is left for a third axis.
        assert!((first + second - 1.0).abs() < 1e-9, "{first} + {second}");
        let again = project(&data, rows, 5, &Method::Pca).unwrap();
        assert_eq!(projection, again);
    }

    #[test]
    fn the_fuzzy_graph_is_symmetric_with_unit_nearest_neighbours() {
        let (data, _) = clusters(20, 6, 6.0);
        let s = standardize(&data, 60, 6).unwrap();
        let graph = fuzzy_graph(&s.z, 60, s.kept.len(), 15).unwrap();
        let mut map = BTreeMap::new();
        for &(i, j, w) in &graph {
            assert!(w > 0.0 && w <= 1.0 + 1e-12, "weight {w}");
            assert_ne!(i, j);
            map.insert((i, j), w);
        }
        for (&(i, j), &w) in &map {
            assert!((map[&(j, i)] - w).abs() < 1e-12);
        }
        // Every point's nearest neighbour is joined to it with full weight.
        let k = 15;
        let (indices, _) = nearest_neighbors(&s.z, 60, s.kept.len(), k);
        for i in 0..60 {
            assert!((map[&(i, indices[i * k + 1])] - 1.0).abs() < 1e-12);
        }
    }

    fn neighbor_purity(coords: &[f64], labels: &[usize], k: usize) -> f64 {
        let rows = labels.len();
        let mut same = 0;
        for i in 0..rows {
            let mut order: Vec<(f64, usize)> = (0..rows)
                .filter(|&j| j != i)
                .map(|j| {
                    let dx = coords[i * 2] - coords[j * 2];
                    let dy = coords[i * 2 + 1] - coords[j * 2 + 1];
                    (dx * dx + dy * dy, j)
                })
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            same += order[..k]
                .iter()
                .filter(|(_, j)| labels[*j] == labels[i])
                .count();
        }
        same as f64 / (rows * k) as f64
    }

    #[test]
    fn umap_keeps_well_separated_groups_together() {
        let (data, labels) = clusters(40, 9, 5.0);
        let method = Method::Umap(UmapParams::default());
        let projection = project(&data, 120, 9, &method).unwrap();
        assert_eq!(projection.coords.len(), 240);
        assert!(projection.coords.iter().all(|v| v.is_finite()));
        assert_eq!(projection.neighbors, Some(15));
        assert_eq!(projection.epochs, Some(500));
        let purity = neighbor_purity(&projection.coords, &labels, 10);
        assert!(purity > 0.99, "neighbour purity {purity}");
    }

    #[test]
    fn umap_is_deterministic_and_the_seed_changes_it() {
        let (data, _) = clusters(15, 6, 4.0);
        let run = |seed: u32| {
            let method = Method::Umap(UmapParams {
                seed,
                n_epochs: Some(100),
                ..UmapParams::default()
            });
            project(&data, 45, 6, &method).unwrap().coords
        };
        let first = run(3);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&first), bits(&run(3)));
        assert_ne!(bits(&first), bits(&run(4)));
    }

    #[test]
    fn umap_settings_are_validated_and_small_tables_still_work() {
        let (data, _) = clusters(10, 6, 4.0);
        let bad = |params: UmapParams| project(&data, 30, 6, &Method::Umap(params)).unwrap_err();
        assert!(bad(UmapParams {
            n_neighbors: 1,
            ..UmapParams::default()
        })
        .contains("n_neighbors"));
        assert!(bad(UmapParams {
            min_dist: 2.0,
            ..UmapParams::default()
        })
        .contains("min_dist"));
        assert!(bad(UmapParams {
            n_epochs: Some(0),
            ..UmapParams::default()
        })
        .contains("n_epochs"));
        // Three objects: the neighbour count falls to 2 (self and one other).
        let tiny = [0.0, 1.0, 5.0, 4.0, 2.0, 9.0, 7.0, 3.0, 1.0];
        let projection = project(&tiny, 3, 3, &Method::Umap(UmapParams::default())).unwrap();
        assert_eq!(projection.neighbors, Some(2));
        assert!(projection.coords.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ranking_puts_the_feature_behind_the_axis_first_and_skips_dropped_columns() {
        let mut seed = 5;
        let rows = 80;
        let mut data = Vec::new();
        for _ in 0..rows {
            let signal = lcg(&mut seed) * 10.0;
            // column 0 is noise, 1 is flat, 2 is the signal, 3 is a weaker copy
            data.extend([lcg(&mut seed), 7.0, signal, signal + lcg(&mut seed) * 8.0]);
        }
        let coords: Vec<f64> = (0..rows)
            .flat_map(|r| [data[r * 4 + 2], lcg(&mut seed)])
            .collect();
        let ranked = rank_features(&data, rows, 4, &coords).unwrap();
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0], 2);
        assert!(!ranked.contains(&1));
        assert!(rank_features(&data, rows, 4, &coords[..10]).is_err());
    }
}
