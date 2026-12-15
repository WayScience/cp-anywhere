//! Count voxel centers in the convex hull used by 3D regionprops Solidity.

use std::collections::BTreeSet;

type Point = [i128; 3];

pub(super) fn solidity(voxels: &[[usize; 3]], low: [usize; 3], extent: [usize; 3]) -> f64 {
    if extent.contains(&1) {
        return f64::INFINITY;
    }
    if extent.into_iter().product::<usize>() == voxels.len() {
        return 1.0;
    }
    // Points between the first and last voxel of an X row are interior to
    // that segment. Omitting them cannot change the center hull.
    let points: Vec<Point> = voxels
        .chunk_by(|a, b| a[..2] == b[..2])
        .flat_map(|row| [row.first().unwrap(), row.last().unwrap()])
        .map(|voxel| std::array::from_fn(|axis| (voxel[axis] - low[axis]) as i128))
        .collect();
    let Some(center_faces) = hull(&points) else {
        // scikit-image first asks Qhull for the hull of the centers alone.
        // If the centers do not span 3D, it returns an empty hull mask.
        return f64::INFINITY;
    };
    let count = voxels.len() as f64;
    let vertices: BTreeSet<_> = center_faces.iter().flat_map(|face| face.vertices).collect();
    // Scale coordinates by two to represent the six half-voxel offsets
    // exactly. Applying them at hull vertices is sufficient.
    let expanded: BTreeSet<Point> = vertices
        .into_iter()
        .flat_map(|i| {
            let center = points[i].map(|v| v * 2);
            (0..3).flat_map(move |axis| {
                [-1, 1].map(|offset| {
                    let mut point = center;
                    point[axis] += offset;
                    point
                })
            })
        })
        .collect();
    let expanded: Vec<_> = expanded.into_iter().collect();
    let faces = hull(&expanded).expect("offsets preserve a full-dimensional hull");
    let planes: BTreeSet<_> = faces
        .into_iter()
        .map(|face| Plane::new(face.normal, expanded[face.vertices[0]]))
        .collect();
    count / count_centers(&planes, extent) as f64
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Plane {
    normal: Point,
    limit: i128,
}

impl Plane {
    fn new(normal: Point, point: Point) -> Self {
        let divisor = normal.into_iter().map(i128::abs).fold(0, gcd);
        let normal = normal.map(|v| v / divisor);
        Self {
            normal,
            limit: dot(normal, point),
        }
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn count_centers(planes: &BTreeSet<Plane>, [depth, rows, cols]: [usize; 3]) -> usize {
    let mut count = 0;
    for z in 0..depth {
        'row: for y in 0..rows {
            let mut low = 0;
            let mut high = (cols - 1) as i128;
            for plane in planes {
                let [a, b, c] = plane.normal;
                // Each plane bounds the integer X centers on this row.
                let rhs = plane.limit - 2 * (a * z as i128 + b * y as i128);
                if c > 0 {
                    high = high.min(rhs.div_euclid(2 * c));
                } else if c < 0 {
                    low = low.max(-rhs.div_euclid(-2 * c));
                } else if rhs < 0 {
                    continue 'row;
                }
                if high < low {
                    continue 'row;
                }
            }
            count += (high - low + 1) as usize;
        }
    }
    count
}

struct Face {
    vertices: [usize; 3],
    normal: Point,
}

impl Face {
    fn new(mut vertices: [usize; 3], points: &[Point], interior_sum: Point) -> Self {
        let [a, b, c] = vertices.map(|i| points[i]);
        let mut normal = cross(sub(b, a), sub(c, a));
        // Orient away from the initial tetrahedron's centroid. Keep four
        // times the centroid so the orientation test is exact.
        if dot(normal, sub(interior_sum, a.map(|v| v * 4))) > 0 {
            vertices.swap(1, 2);
            normal = normal.map(|v| -v);
        }
        Self { vertices, normal }
    }

    fn sees(&self, point: Point, points: &[Point]) -> bool {
        dot(self.normal, sub(point, points[self.vertices[0]])) > 0
    }
}

fn initial_tetrahedron(points: &[Point]) -> Option<[usize; 4]> {
    let first = *points.first()?;
    let (b, direction) = points
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, sub(p, first)))
        .max_by_key(|(_, delta)| magnitude(*delta))?;
    let (c, normal) = points
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, cross(direction, sub(p, first))))
        .max_by_key(|(_, normal)| magnitude(*normal))?;
    let (d, height) = points
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, dot(normal, sub(p, first)).abs()))
        .max_by_key(|&(_, height)| height)?;
    (height != 0).then_some([0, b, c, d])
}

// Incremental triangular hull: a new exterior point replaces the faces it
// sees with triangles joining the point to the visible region's outer edges.
fn hull(points: &[Point]) -> Option<Vec<Face>> {
    let tetrahedron @ [a, b, c, d] = initial_tetrahedron(points)?;
    let interior = std::array::from_fn(|axis| tetrahedron.iter().map(|&i| points[i][axis]).sum());
    let mut faces: Vec<_> = [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]
        .map(|vertices| Face::new(vertices, points, interior))
        .into();
    let mut horizon = BTreeSet::new();
    for (index, &point) in points.iter().enumerate() {
        if tetrahedron.contains(&index) {
            continue;
        }
        faces.retain(|face| {
            if !face.sees(point, points) {
                return true;
            }
            let [a, b, c] = face.vertices;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let edge = (u.min(v), u.max(v));
                if !horizon.remove(&edge) {
                    horizon.insert(edge);
                }
            }
            false
        });
        faces.extend(
            std::mem::take(&mut horizon)
                .into_iter()
                .map(|(u, v)| Face::new([u, v, index], points, interior)),
        );
    }
    Some(faces)
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Point, b: Point) -> i128 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

fn magnitude(a: Point) -> i128 {
    a.into_iter().map(i128::abs).max().unwrap()
}
