//! Dense, unweighted K Means as used by CellProfiler 4.2.8's overlap
//! modules: scikit-learn 1.3.2's greedy k-means++ and single-threaded Lloyd
//! updates, with NumPy RandomState seeded by the ordered pixel/label rows.
//! Source versions and license terms are in `LICENSE-kmeans`.

use crate::mt19937::Mt19937;

type Point = [f64; 2];
const RESTARTS: usize = 10;
const MAX_ITER: usize = 300;

pub(super) fn representatives(rows: &[[u32; 3]], k: usize) -> Vec<(usize, usize)> {
    let seed: Vec<_> = rows.iter().flatten().copied().collect();
    let mut rng = Mt19937::seed_array(&seed);
    let n = rows.len() as f64;
    let mean = [
        rows.iter().map(|r| f64::from(r[0])).sum::<f64>() / n,
        rows.iter().map(|r| f64::from(r[1])).sum::<f64>() / n,
    ];
    let points: Vec<_> = rows
        .iter()
        .map(|r| [f64::from(r[0]) - mean[0], f64::from(r[1]) - mean[1]])
        .collect();
    let norms: Vec<_> = points.iter().map(|&p| dot(p, p)).collect();
    // sklearn scales the requested tolerance of 2 by mean feature variance.
    let tolerance = points.iter().map(|p| p[0] * p[0]).sum::<f64>() / n
        + points.iter().map(|p| p[1] * p[1]).sum::<f64>() / n;
    let weight = 1.0 / n;
    let cdf = cumulative((0..rows.len()).map(|_| weight));
    let cdf_total = cdf[cdf.len() - 1];
    let mut best = Vec::new();
    let mut best_labels = Vec::new();
    let mut best_inertia = f64::INFINITY;
    for _ in 0..RESTARTS {
        let draw = rng.next_double();
        let first = cdf.partition_point(|&v| v / cdf_total <= draw);
        let initial = initialize(&points, &norms, k, first, &mut rng);
        let (centers, labels, inertia) = lloyd(&points, initial, tolerance);
        if inertia < best_inertia && !same_clustering(&labels, &best_labels, k) {
            best = centers;
            best_labels = labels;
            best_inertia = inertia;
        }
    }
    best.into_iter()
        .map(|p| ((p[0] + mean[0]) as usize, (p[1] + mean[1]) as usize))
        .collect()
}

fn cumulative(values: impl Iterator<Item = f64>) -> Vec<f64> {
    values
        .scan(0.0, |total, v| {
            *total += v;
            Some(*total)
        })
        .collect()
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn fused_dot(a: Point, b: Point) -> f64 {
    a[1].mul_add(b[1], a[0] * b[0])
}

// The pinned arm64 reference uses OpenBLAS DDOT for the initial potential
// and DGEMV-T for the candidate potentials. Preserve their different sums:
// a rounding difference can change which tied candidate becomes a center.
fn unit_weight_sum(values: &[f64], candidates: bool) -> f64 {
    let mut lanes = [0.0; 8];
    let split = if candidates {
        values.len() / 32 * 32
    } else {
        0
    };
    for chunk in values[..split].chunks_exact(8) {
        for (acc, &value) in lanes.iter_mut().zip(chunk) {
            *acc += value;
        }
    }
    let mut even = lanes[0] + lanes[2] + lanes[4] + lanes[6];
    let mut odd = lanes[1] + lanes[3] + lanes[5] + lanes[7];
    let tail = values[split..].chunks_exact(4);
    for chunk in tail.clone() {
        even += chunk[0];
        odd += chunk[1];
        even += chunk[2];
        odd += chunk[3];
    }
    tail.remainder()
        .iter()
        .fold(even + odd, |acc, value| acc + value)
}

fn distance_squared(a: Point, b: Point) -> f64 {
    let diff = [a[0] - b[0], a[1] - b[1]];
    dot(diff, diff)
}

fn initialize(
    points: &[Point],
    norms: &[f64],
    k: usize,
    first: usize,
    rng: &mut Mt19937,
) -> Vec<Point> {
    let trials = 2 + (k as f64).ln() as usize;
    let distance = |a: usize, b: usize| {
        ((-2.0 * fused_dot(points[a], points[b]) + norms[a]) + norms[b]).max(0.0)
    };
    let mut centers = vec![points[first]];
    let mut closest: Vec<_> = (0..points.len()).map(|j| distance(first, j)).collect();
    let mut potential = unit_weight_sum(&closest, false);
    let mut best = closest.clone();
    let mut scratch = closest.clone();
    for _ in 1..k {
        let cdf = cumulative(closest.iter().copied());
        let mut best_potential = f64::INFINITY;
        let mut winner = 0;
        for _ in 0..trials {
            let draw = rng.next_double() * potential;
            let candidate = cdf.partition_point(|&v| v < draw).min(points.len() - 1);
            for (j, (slot, &old)) in scratch.iter_mut().zip(&closest).enumerate() {
                *slot = old.min(distance(candidate, j));
            }
            let score = unit_weight_sum(&scratch, true);
            if score < best_potential {
                winner = candidate;
                best_potential = score;
                std::mem::swap(&mut best, &mut scratch);
            }
        }
        std::mem::swap(&mut closest, &mut best);
        centers.push(points[winner]);
        potential = best_potential;
    }
    centers
}

fn assign(points: &[Point], centers: &[Point], labels: &mut [usize]) {
    let norms: Vec<_> = centers.iter().map(|&p| dot(p, p)).collect();
    for (&point, label) in points.iter().zip(labels) {
        let mut best = f64::INFINITY;
        for (i, (&center, &norm)) in centers.iter().zip(&norms).enumerate() {
            // The dropped point norm is the same for every center.
            let score = (-2.0_f64).mul_add(fused_dot(point, center), norm);
            if score < best {
                *label = i;
                best = score;
            }
        }
    }
}

fn lloyd(
    points: &[Point],
    mut centers: Vec<Point>,
    tolerance: f64,
) -> (Vec<Point>, Vec<usize>, f64) {
    let mut labels = vec![0; points.len()];
    let mut last = vec![usize::MAX; points.len()];
    let mut next = vec![[0.0; 2]; centers.len()];
    let mut counts = vec![0; centers.len()];
    let mut strict = false;
    for _ in 0..MAX_ITER {
        assign(points, &centers, &mut labels);
        next.fill([0.0; 2]);
        counts.fill(0);
        for (&point, &j) in points.iter().zip(&labels) {
            next[j][0] += point[0];
            next[j][1] += point[1];
            counts[j] += 1;
        }
        relocate_empty(points, &centers, &labels, &mut next, &mut counts);
        for (center, &count) in next.iter_mut().zip(&counts) {
            if count != 0 {
                let weight = 1.0 / count as f64;
                center[0] *= weight;
                center[1] *= weight;
            }
        }
        let movement = centers
            .iter()
            .zip(&next)
            .map(|(&a, &b)| {
                let shift = distance_squared(a, b).sqrt();
                shift * shift
            })
            .sum::<f64>();
        std::mem::swap(&mut centers, &mut next);
        strict = labels == last;
        if strict || movement <= tolerance {
            break;
        }
        last.copy_from_slice(&labels);
    }
    if !strict {
        assign(points, &centers, &mut labels);
    }
    let inertia = points
        .iter()
        .zip(&labels)
        .map(|(&p, &j)| distance_squared(p, centers[j]))
        .sum();
    (centers, labels, inertia)
}

fn relocate_empty(
    points: &[Point],
    old: &[Point],
    labels: &[usize],
    next: &mut [Point],
    counts: &mut [usize],
) {
    let empty: Vec<_> = counts
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| (n == 0).then_some(i))
        .collect();
    if empty.is_empty() {
        return;
    }
    let distances: Vec<_> = points
        .iter()
        .zip(labels)
        .map(|(&p, &j)| distance_squared(p, old[j]))
        .collect();
    for (new, i) in empty
        .iter()
        .copied()
        .zip(farthest_indices(&distances, empty.len()))
    {
        let j = labels[i];
        let p = points[i];
        next[j][0] -= p[0];
        next[j][1] -= p[1];
        next[new] = p;
        counts[j] -= 1;
        counts[new] = 1;
    }
}

fn farthest_indices(distances: &[f64], n: usize) -> impl Iterator<Item = usize> {
    let mut order: Vec<_> = (0..distances.len()).collect();
    let pivot = order.len() - n;
    argpartition(&mut order, distances, pivot);
    order.into_iter().rev().take(n)
}

// NumPy 1.23.5, npysort/selection.cpp. For a single pivot on finite
// doubles, retain its index swaps: ties in the unsorted tail affect which
// samples are relocated into which empty centers.
fn argpartition(order: &mut [usize], values: &[f64], k: usize) {
    let less = |a: usize, b: usize| values[a] < values[b];
    if k < 3 {
        for i in 0..=k {
            let mut smallest = i;
            for j in i + 1..order.len() {
                if less(order[j], order[smallest]) {
                    smallest = j;
                }
            }
            order.swap(i, smallest);
        }
        return;
    }
    let mut hi = order.len() - 1;
    if k == hi {
        let mut largest = 0;
        for i in 1..order.len() {
            if !less(order[i], order[largest]) {
                largest = i;
            }
        }
        order.swap(k, largest);
        return;
    }
    let mut lo = 0;
    let mut depth = 2 * order.len().ilog2();
    while lo + 1 < hi {
        let (mut left, mut right) = (lo + 1, hi);
        if depth > 0 || right - left < 5 {
            let mid = lo + (hi - lo) / 2;
            for (a, b) in [(hi, mid), (hi, lo), (lo, mid)] {
                if less(order[a], order[b]) {
                    order.swap(a, b);
                }
            }
            order.swap(mid, lo + 1);
        } else {
            let mid = left + median_of_fives(&mut order[left..right], values);
            order.swap(mid, lo);
            left -= 1;
            right += 1;
        }
        depth = depth.saturating_sub(1);
        let pivot = order[lo];
        loop {
            left += 1;
            while less(order[left], pivot) {
                left += 1;
            }
            right -= 1;
            while less(pivot, order[right]) {
                right -= 1;
            }
            if right < left {
                break;
            }
            order.swap(left, right);
        }
        order.swap(lo, right);
        if right >= k {
            hi = right - 1;
        }
        if right <= k {
            lo = left;
        }
    }
    if hi == lo + 1 && less(order[hi], order[lo]) {
        order.swap(hi, lo);
    }
}

fn median_of_fives(order: &mut [usize], values: &[f64]) -> usize {
    let blocks = order.len() / 5;
    for i in 0..blocks {
        let first = i * 5;
        let five = &mut order[first..first + 5];
        let less = |a, b| values[a] < values[b];
        for (a, b) in [(1, 0), (4, 3), (3, 0), (4, 1), (2, 1)] {
            if less(five[a], five[b]) {
                five.swap(a, b);
            }
        }
        let median = if less(five[3], five[2]) {
            if less(five[3], five[1]) {
                1
            } else {
                3
            }
        } else {
            2
        };
        order.swap(first + median, i);
    }
    if blocks > 2 {
        argpartition(&mut order[..blocks], values, blocks / 2);
    }
    blocks / 2
}

fn same_clustering(labels: &[usize], best: &[usize], k: usize) -> bool {
    if best.is_empty() {
        return false;
    }
    let mut mapping = vec![usize::MAX; k];
    for (&a, &b) in labels.iter().zip(best) {
        let slot = &mut mapping[a];
        if *slot == usize::MAX {
            *slot = b;
        } else if *slot != b {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    #[test]
    fn empty_center_relocation_preserves_numpy_partition_ties() {
        let distances = [0., 2., 1., 2., 0., 2., 1., 0., 2., 1., 0., 2.];
        for (n, expected) in [(1, &[11][..]), (2, &[11, 1]), (4, &[11, 1, 3, 8])] {
            let actual: Vec<_> = super::farthest_indices(&distances, n).collect();
            assert_eq!(actual, expected);
        }
    }
}
