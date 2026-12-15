//! Standard 3D CellProfiler 4.2.8 region measurements on a unit ZYX grid.
//! The Euler stencil and binary level-zero Lewiner triangulations come from
//! scikit-image 0.21.0. See the BSD-3-Clause notice in `size_shape.rs`.

use std::collections::BTreeMap;
use std::f64::consts::PI;

#[path = "size_shape_solidity.rs"]
mod convex;

include!("size_shape_volume_luts.rs");

const FEATURES: [&str; 17] = [
    "Volume",
    "SurfaceArea",
    "MajorAxisLength",
    "MinorAxisLength",
    "Center_X",
    "Center_Y",
    "Center_Z",
    "BoundingBoxVolume",
    "BoundingBoxMinimum_X",
    "BoundingBoxMaximum_X",
    "BoundingBoxMinimum_Y",
    "BoundingBoxMaximum_Y",
    "BoundingBoxMinimum_Z",
    "BoundingBoxMaximum_Z",
    "Extent",
    "EulerNumber",
    "EquivalentDiameter",
];
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 0],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 1],
    [1, 1, 0],
];
const EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

struct Object {
    voxels: Vec<[usize; 3]>,
    low: [usize; 3],
    high: [usize; 3],
}

/// Measure the 17 standard 3D columns in unit voxel coordinates.
///
/// The input has Z, Y, X axes. Bounding box maxima are exclusive. All columns
/// are packed by ascending present label, including when the IDs have gaps.
/// A nonempty object must have a mixed foreground/background crop for surface
/// area; a full crop and nonempty singleton-axis inputs return an error.
pub fn measure_volume(
    labels: &[u32],
    shape: [usize; 3],
) -> Result<BTreeMap<String, Vec<f64>>, String> {
    measure_volume_with_options(labels, shape, false)
}

/// Measure 3D columns, including Solidity when advanced features are selected.
pub fn measure_volume_with_options(
    labels: &[u32],
    shape: [usize; 3],
    calculate_advanced: bool,
) -> Result<BTreeMap<String, Vec<f64>>, String> {
    if shape.contains(&0) || checked_size(shape) != Some(labels.len()) {
        return Err("MeasureObjectSizeShape: dimensions do not match the volume buffer".into());
    }
    let mut objects = BTreeMap::new();
    let stride = shape[1] * shape[2];
    for (index, &id) in labels.iter().enumerate().filter(|(_, id)| **id != 0) {
        if shape.contains(&1) {
            return Err("MeasureObjectSizeShape: nonempty 3D labels require at least two voxels on each axis".into());
        }
        let coords = [index / stride, index % stride / shape[2], index % shape[2]];
        let object = objects.entry(id).or_insert_with(|| Object {
            voxels: Vec::new(),
            low: coords,
            high: coords,
        });
        object.voxels.push(coords);
        for (axis, &coord) in coords.iter().enumerate() {
            object.low[axis] = object.low[axis].min(coord);
            object.high[axis] = object.high[axis].max(coord);
        }
    }

    let mut columns: [Vec<f64>; FEATURES.len()] =
        std::array::from_fn(|_| Vec::with_capacity(objects.len()));
    let mut solidity = calculate_advanced.then(|| Vec::with_capacity(objects.len()));
    for (id, object) in objects {
        let values = object
            .values(shape)
            .map_err(|error| format!("MeasureObjectSizeShape: label {id}: {error}"))?;
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
        }
        if let Some(solidity) = &mut solidity {
            let extent = std::array::from_fn(|axis| object.high[axis] - object.low[axis] + 1);
            solidity.push(convex::solidity(&object.voxels, object.low, extent));
        }
    }
    Ok(FEATURES
        .iter()
        .zip(columns)
        .map(|(name, values)| (format!("AreaShape_{name}"), values))
        .chain(solidity.map(|values| ("AreaShape_Solidity".into(), values)))
        .collect())
}

fn checked_size(shape: [usize; 3]) -> Option<usize> {
    shape.into_iter().try_fold(1, usize::checked_mul)
}

fn index([z, y, x]: [usize; 3], shape: [usize; 3]) -> usize {
    (z * shape[1] + y) * shape[2] + x
}

impl Object {
    fn values(&self, shape: [usize; 3]) -> Result<[f64; FEATURES.len()], String> {
        let Self { voxels, low, high } = self;
        let count = voxels.len() as f64;
        let extent: [usize; 3] = std::array::from_fn(|axis| high[axis] - low[axis] + 1);
        let bbox = checked_size(extent).expect("bounding box fits the validated input") as f64;
        let mut center = [0.0; 3];
        for voxel in voxels {
            for axis in 0..3 {
                center[axis] += (voxel[axis] - low[axis]) as f64;
            }
        }
        center
            .iter_mut()
            .for_each(|coordinate| *coordinate /= count);
        let (major, minor) = self.axes(center);
        let (euler, surface) = self.geometry(extent, shape)?;
        Ok([
            count,
            surface,
            major,
            minor,
            center[2] + low[2] as f64,
            center[1] + low[1] as f64,
            center[0] + low[0] as f64,
            bbox,
            low[2] as f64,
            (high[2] + 1) as f64,
            low[1] as f64,
            (high[1] + 1) as f64,
            low[0] as f64,
            (high[0] + 1) as f64,
            count / bbox,
            euler as f64,
            (6.0 * count / PI).powf(1.0 / 3.0),
        ])
    }

    fn axes(&self, center: [f64; 3]) -> (f64, f64) {
        let mut covariance = [[0.0; 3]; 3];
        for voxel in &self.voxels {
            let q: [f64; 3] =
                std::array::from_fn(|axis| (voxel[axis] - self.low[axis]) as f64 - center[axis]);
            for i in 0..3 {
                for j in i..3 {
                    covariance[i][j] += q[i] * q[j];
                }
            }
        }
        // Inertia eigenvalues are trace(C) - eigenvalue(C). Substituting
        // into the reference formulas gives sqrt(20 * eigenvalue(C)) at
        // either extreme. Diagonalizing C directly avoids cancellation in
        // the rank-deficient case, where the reference can instead yield
        // a small positive roundoff residue.
        let [min, _, max] = symmetric_eigenvalues(covariance);
        let scale = 20.0 / self.voxels.len() as f64;
        ((scale * max.max(0.0)).sqrt(), (scale * min.max(0.0)).sqrt())
    }

    fn geometry(&self, extent: [usize; 3], shape: [usize; 3]) -> Result<(i64, f64), String> {
        let mut padded = extent;
        for axis in &mut padded {
            *axis = axis.checked_add(2).ok_or("padded bounding box overflows")?;
        }
        // Both algorithms read the same object crop. Euler uses a full
        // false border, but surface area clips it at each input boundary.
        let min: [usize; 3] = std::array::from_fn(|axis| usize::from(self.low[axis] == 0));
        let max: [usize; 3] = std::array::from_fn(|axis| {
            extent[axis] + usize::from(self.high[axis] < shape[axis] - 1)
        });
        let cropped = std::array::from_fn(|axis| max[axis] - min[axis] + 1);
        if checked_size(cropped) == Some(self.voxels.len()) {
            return Err("Surface level must be within volume data range".into());
        }
        let size = checked_size(padded).ok_or("padded bounding box overflows")?;
        let mut voxels = Vec::new();
        voxels
            .try_reserve_exact(size)
            .map_err(|_| "cannot allocate padded bounding box")?;
        voxels.resize(size, false);
        for coordinate in &self.voxels {
            let local = std::array::from_fn(|axis| coordinate[axis] - self.low[axis] + 1);
            voxels[index(local, padded)] = true;
        }
        let mut euler = 0;
        let mut norms = Vec::new();
        for z in 0..padded[0] - 1 {
            for y in 0..padded[1] - 1 {
                for x in 0..padded[2] - 1 {
                    let origin = [z, y, x];
                    let mut pattern = 0;
                    for (bit, &[dz, dy, dx]) in CORNERS.iter().enumerate() {
                        pattern |=
                            usize::from(voxels[index([z + dz, y + dy, x + dx], padded)]) << bit;
                    }
                    euler += i64::from(EULER_COEFS[euler_index(pattern)]);
                    if !TRIANGLES[pattern].is_empty()
                        && (0..3).all(|axis| (min[axis]..max[axis]).contains(&origin[axis]))
                    {
                        let origin = std::array::from_fn(|axis| origin[axis] - min[axis]);
                        visit_triangles(TRIANGLES[pattern], pattern, origin, |vertices| {
                            norms.push(triangle_norm(vertices));
                        });
                    }
                }
            }
        }
        debug_assert_eq!(euler % 8, 0);
        let surface = f64::from(crate::numpy_sum_f32(&norms)) / 2.0;
        Ok((euler / 8, surface))
    }
}

fn euler_index(pattern: usize) -> usize {
    // Weights in the reference's convolution stencil, reversed by convolution.
    [7, 5, 4, 6, 3, 1, 0, 2]
        .into_iter()
        .enumerate()
        .fold(0, |idx, (bit, target)| {
            idx | (((pattern >> bit) & 1) << target)
        })
}

fn symmetric_eigenvalues(mut matrix: [[f64; 3]; 3]) -> [f64; 3] {
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    // Fixed small Jacobi sweeps; the input is a moment matrix of order 3.
    for _ in 0..12 {
        for (i, j) in PAIRS {
            let b = matrix[i][j];
            let gap = matrix[j][j] - matrix[i][i];
            if b.abs() <= f64::EPSILON * gap.abs() || b == 0.0 {
                continue;
            }
            let tau = gap / (2.0 * b);
            let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            matrix[i][i] -= t * b;
            matrix[j][j] += t * b;
            matrix[i][j] = 0.0;
            let k = 3 - i - j;
            let ((a0, a1), (b0, b1)) = ((i.min(k), i.max(k)), (j.min(k), j.max(k)));
            let (a, b) = (matrix[a0][a1], matrix[b0][b1]);
            matrix[a0][a1] = c * a - s * b;
            matrix[b0][b1] = s * a + c * b;
        }
    }
    let mut values = [matrix[0][0], matrix[1][1], matrix[2][2]];
    values.sort_by(f64::total_cmp);
    values
}

pub(crate) fn classic_surface_area(
    shape: [usize; 3],
    low: [usize; 3],
    high: [usize; 3],
    spacing: [f64; 3],
    is_foreground: impl Fn(usize) -> bool,
) -> f64 {
    let mut norms = Vec::new();
    let unit = spacing == [1.0; 3];
    let mut scaled_sum = 0.0;
    for z in low[0]..high[0].min(shape[0] - 1) {
        for y in low[1]..high[1].min(shape[1] - 1) {
            for x in low[2]..high[2].min(shape[2] - 1) {
                let pattern =
                    CORNERS
                        .iter()
                        .enumerate()
                        .fold(0, |pattern, (bit, &[dz, dy, dx])| {
                            pattern
                                | (usize::from(is_foreground(index(
                                    [z + dz, y + dy, x + dx],
                                    shape,
                                ))) << bit)
                        });
                let triangles = CLASSIC_TRIANGLES[pattern];
                if !triangles.is_empty() {
                    visit_triangles(triangles, pattern, [z, y, x], |vertices| {
                        if unit {
                            norms.push(triangle_norm(vertices));
                        } else {
                            // scikit-image scales float32 mesh vertices in
                            // float64 before measuring calibrated triangles.
                            let [a, b, c]: [[f64; 3]; 3] = vertices.map(|point| {
                                std::array::from_fn(|axis| f64::from(point[axis]) * spacing[axis])
                            });
                            let [u, v, w] = std::array::from_fn(|axis| a[axis] - b[axis]);
                            let [r, s, t] = std::array::from_fn(|axis| a[axis] - c[axis]);
                            let [x, y, z] = [v * t - w * s, w * r - u * t, u * s - v * r];
                            scaled_sum += (x * x + y * y + z * z).sqrt();
                        }
                    });
                }
            }
        }
    }
    if unit {
        f64::from(crate::numpy_sum_f32(&norms)) / 2.0
    } else {
        scaled_sum / 2.0
    }
}

fn triangle_norm([a, b, c]: [[f32; 3]; 3]) -> f32 {
    let [u, v, w] = std::array::from_fn(|axis| a[axis] - b[axis]);
    let [r, s, t] = std::array::from_fn(|axis| a[axis] - c[axis]);
    let [x, y, z] = [v * t - w * s, w * r - u * t, u * s - v * r];
    (x * x + y * y + z * z).sqrt()
}

fn visit_triangles(
    triangles: &[u16],
    pattern: usize,
    origin: [usize; 3],
    mut visit: impl FnMut([[f32; 3]; 3]),
) {
    let mut cache: [Option<[f32; 3]>; 13] = [None; 13];
    // Binary level-zero interpolation lands within epsilon of background.
    let weights: [f64; 8] =
        std::array::from_fn(|corner| 1.0 / (f64::EPSILON + ((pattern >> corner) & 1) as f64));
    let mut vertex = |id: usize| {
        *cache[id].get_or_insert_with(|| {
            const ALL: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
            let edge;
            let corners: &[usize] = if id < EDGES.len() {
                let (a, b) = EDGES[id];
                edge = [a, b];
                &edge
            } else {
                &ALL
            };
            let total = corners.iter().map(|&corner| weights[corner]).sum::<f64>();
            std::array::from_fn(|axis| {
                let offset = corners
                    .iter()
                    .map(|&corner| weights[corner] * CORNERS[corner][axis] as f64)
                    .sum::<f64>()
                    / total;
                (origin[axis] as f64 + offset) as f32
            })
        })
    };
    for &triangle in triangles {
        visit([0, 4, 8].map(|shift| vertex(usize::from((triangle >> shift) & 15))));
    }
}
