//! Exact EMD-Hat transport value (Pele & Werman, as vendored in
//! centrosome 1.2.3) over decimated representative points.

use super::decimate;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decimation {
    KMeans,
    Skeleton,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub decimation: Decimation,
    pub max_points: usize,
    pub max_distance: u32,
    pub penalize_missing: bool,
}

impl Options {
    pub fn from_parts(
        decimation: Decimation,
        max_points: usize,
        max_distance: u32,
        penalize_missing: bool,
    ) -> Result<Self, String> {
        if max_distance == 0 || max_distance > i32::MAX as u32 {
            return Err("Maximum distance must be a positive 32-bit integer".into());
        }
        // The pinned module builds "Maximum # of points" with minval=100 and
        // a default of 250; assigning anything below 100 raises inside its
        // silent setter, so the setting keeps 250. Mirror that revert here.
        let effective_points = if max_points < 100 { 250 } else { max_points };
        Ok(Self {
            decimation,
            max_points: effective_points,
            max_distance,
            penalize_missing,
        })
    }
}

/// The EMD-Hat value: min-cost transport saturating the smaller side's
/// mass over unit-cost-capped edges, plus the mass imbalance times the
/// extra-mass penalty. Equivalent to the vendored emd_hat_int32 for the
/// penalty values CellProfiler passes (0 or the capped maximum), which
/// the oracle sweeps confirm on decimated and undecimated inputs.
pub fn value(
    supplies: &[i64],
    supplies_points: &[(usize, usize)],
    demands: &[i64],
    demands_points: &[(usize, usize)],
    max_distance: u32,
    penalize_missing: bool,
) -> Result<f64, String> {
    let sum = |weights: &[i64], points: &[(usize, usize)]| -> Result<i64, String> {
        if weights.len() != points.len() {
            return Err("weights must match representative points".into());
        }
        Ok(weights.iter().sum())
    };
    let (mut supplies, mut supplies_points, mut demands, mut demands_points) =
        (supplies, supplies_points, demands, demands_points);
    if sum(demands, demands_points)? > sum(supplies, supplies_points)? {
        std::mem::swap(&mut supplies, &mut demands);
        std::mem::swap(&mut supplies_points, &mut demands_points);
    }
    let excess = (sum(supplies, supplies_points)? - sum(demands, demands_points)?) as f64;
    let penalty = f64::from(max_distance);
    let emp = if penalize_missing { penalty } else { 0.0 };
    if demands_points.is_empty() || supplies_points.is_empty() {
        return Ok(excess * emp);
    }
    let cost = |i: usize, j: usize| {
        let (a, b) = (supplies_points[i], demands_points[j]);
        let d2 =
            (a.0.abs_diff(b.0) * a.0.abs_diff(b.0) + a.1.abs_diff(b.1) * a.1.abs_diff(b.1)) as f64;
        (d2.sqrt() as i64).min(i64::from(max_distance))
    };
    Ok(min_cost(supplies, demands, cost) as f64 + excess * emp)
}

/// EMD between the labeled, masked sides of MeasureImageOverlap.
pub(super) fn image_points(overlap: &super::ImageOverlap, opts: &Options) -> Result<f64, String> {
    let shape = [overlap.rows, overlap.width];
    let components = |labels: &[u32]| labels.iter().copied().max().unwrap_or(0) as usize;
    let test_count = components(&overlap.test_labels);
    let truth_count = components(&overlap.truth_labels);
    if test_count == 0 || truth_count == 0 {
        let other = if test_count == 0 {
            overlap.truth_labels.iter().filter(|&&c| c != 0).count()
        } else {
            overlap.test_labels.iter().filter(|&&c| c != 0).count()
        };
        return Ok(if opts.penalize_missing {
            other as f64 * f64::from(opts.max_distance)
        } else {
            0.0
        });
    }
    let foreground = |labels: &[u32], mask: &[bool]| -> Vec<(usize, usize)> {
        labels
            .iter()
            .enumerate()
            .filter(|&(p, &c)| c != 0 && mask[p])
            .map(|(p, _)| (p / overlap.width, p % overlap.width))
            .collect()
    };
    let test_mask = mask_of(&overlap.test_labels, &overlap.mask);
    let truth_mask = mask_of(&overlap.truth_labels, &overlap.mask);
    match opts.decimation {
        Decimation::KMeans => {
            let test_points = foreground(&overlap.test_labels, &overlap.mask);
            let truth_points = foreground(&overlap.truth_labels, &overlap.mask);
            if test_points.len() + truth_points.len() > opts.max_points {
                return Err(
                    "Earth Mover's Distance with K Means decimation is an explicit gap:                      scikit-learn's KMeans is not ported. Use Skeleton decimation or                      raise Maximum points."
                        .into(),
                );
            }
            let ones = |points: &[(usize, usize)]| vec![1i64; points.len()];
            value(
                &ones(&test_points),
                &test_points,
                &ones(&truth_points),
                &truth_points,
                opts.max_distance,
                opts.penalize_missing,
            )
        }
        Decimation::Skeleton => {
            let test_points =
                decimate::skeleton_points(&shape, &overlap.test_labels, opts.max_points)?;
            let truth_points =
                decimate::skeleton_points(&shape, &overlap.truth_labels, opts.max_points)?;
            value(
                &decimate::weights(&shape, &test_points, &test_mask),
                &test_points,
                &decimate::weights(&shape, &truth_points, &truth_mask),
                &truth_points,
                opts.max_distance,
                opts.penalize_missing,
            )
        }
    }
}

fn mask_of(labels: &[u32], combined: &[bool]) -> Vec<bool> {
    labels
        .iter()
        .zip(combined)
        .map(|(&c, &on)| c != 0 && on)
        .collect()
}

/// EMD between two labeled object sets, as MeasureObjectOverlap calls it
/// (source = the test/ID set).
pub(super) fn object_points(
    shape: &[usize],
    truth: &[u32],
    test: &[u32],
    opts: &Options,
) -> Result<f64, String> {
    let [height, width] = shape else {
        unreachable!()
    };
    let _ = (height, width);
    let empty = |labels: &[u32]| labels.iter().all(|&c| c == 0);
    if empty(truth) || empty(test) {
        let other = if empty(test) {
            truth.iter().filter(|&&c| c != 0).count()
        } else {
            test.iter().filter(|&&c| c != 0).count()
        };
        return Ok(if opts.penalize_missing {
            other as f64 * f64::from(opts.max_distance)
        } else {
            0.0
        });
    }
    let foreground = |labels: &[u32]| -> Vec<(usize, usize)> {
        labels
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c != 0)
            .map(|(p, _)| (p / width, p % width))
            .collect()
    };
    match opts.decimation {
        Decimation::KMeans => {
            let test_points = foreground(test);
            let truth_points = foreground(truth);
            if test_points.len() + truth_points.len() > opts.max_points {
                return Err(
                    "Earth Mover's Distance with K Means decimation is an explicit gap:                      scikit-learn's KMeans is not ported. Use Skeleton decimation or                      raise Maximum points."
                        .into(),
                );
            }
            let ones = |points: &[(usize, usize)]| vec![1i64; points.len()];
            value(
                &ones(&test_points),
                &test_points,
                &ones(&truth_points),
                &truth_points,
                opts.max_distance,
                opts.penalize_missing,
            )
        }
        Decimation::Skeleton => {
            let test_points = decimate::skeleton_points(shape, test, opts.max_points)?;
            let truth_points = decimate::skeleton_points(shape, truth, opts.max_points)?;
            let all = |labels: &[u32]| -> Vec<bool> { labels.iter().map(|&c| c != 0).collect() };
            value(
                &decimate::weights(shape, &test_points, &all(test)),
                &test_points,
                &decimate::weights(shape, &truth_points, &all(truth)),
                &truth_points,
                opts.max_distance,
                opts.penalize_missing,
            )
        }
    }
}

/// Successive-shortest-path min-cost flow over the complete bipartite
/// cost graph. Integral weights and costs keep the optimum exact.
fn min_cost(supply: &[i64], demand: &[i64], cost: impl Fn(usize, usize) -> i64) -> i64 {
    let (a, b) = (supply.len(), demand.len());
    // 0 = source, 1..=a = supply nodes, a+1..=a+b = demand nodes, T last.
    let (source, sink, n) = (0, a + b + 1, a + b + 2);
    let mut cap = vec![vec![0i64; n]; n];
    let mut cost_matrix = vec![vec![0i64; n]; n];
    for (i, &w) in supply.iter().enumerate() {
        cap[source][1 + i] = w;
    }
    for i in 0..a {
        for j in 0..b {
            cap[1 + i][1 + a + j] = i64::MAX;
            cap[1 + a + j][1 + i] = 0;
            // Pushed flow returns along the residual arc at the negated
            // cost; without this, SSP treats returned flow as free and
            // finds suboptimal transports.
            let c = cost(i, j);
            cost_matrix[1 + i][1 + a + j] = c;
            cost_matrix[1 + a + j][1 + i] = -c;
        }
    }
    for (j, &w) in demand.iter().enumerate() {
        cap[1 + a + j][sink] = w;
    }
    // Residual capacities in a mirrored array; flow[x][y] implied by caps.
    let mut residual = cap.clone();
    let mut potential = vec![0i64; n];
    let mut total = 0i64;
    let needed: i64 = demand.iter().sum();
    let mut flowed = 0i64;
    while flowed < needed {
        // Dijkstra over nonnegative reduced costs.
        let mut dist: Vec<_> = vec![i64::MAX; n];
        let mut parent: Vec<Option<usize>> = vec![None; n];
        dist[source] = 0;
        let mut heap = std::collections::BinaryHeap::new();
        heap.push(std::cmp::Reverse((0i64, source)));
        while let Some(std::cmp::Reverse((d, node))) = heap.pop() {
            if d != dist[node] {
                continue;
            }
            for next in 0..n {
                if residual[node][next] <= 0 {
                    continue;
                }
                let reduced = cost_matrix[node][next] + potential[node] - potential[next];
                let candidate = d + reduced;
                if candidate < dist[next] {
                    dist[next] = candidate;
                    parent[next] = Some(node);
                    heap.push(std::cmp::Reverse((candidate, next)));
                }
            }
        }
        if dist[sink] == i64::MAX {
            break;
        }
        for node in 0..n {
            if dist[node] < i64::MAX {
                potential[node] += dist[node];
            }
        }
        // Walk the path for the bottleneck.
        let mut bottleneck = i64::MAX;
        let mut node = sink;
        while let Some(prev) = parent[node] {
            bottleneck = bottleneck.min(residual[prev][node]);
            node = prev;
        }
        let push = bottleneck.min(needed - flowed);
        node = sink;
        while let Some(prev) = parent[node] {
            residual[prev][node] -= push;
            residual[node][prev] += push;
            node = prev;
        }
        flowed += push;
        total += potential[sink] * push;
    }
    debug_assert_eq!(flowed, needed);
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_matches_unit_assignment() {
        // Two supplies and one demand: cheapest supply serves it.
        let free = value(&[1, 1], &[(0, 0), (0, 1)], &[1], &[(0, 1)], 250, false).unwrap();
        assert_eq!(free, 0.0);
        let capped = value(&[1, 1], &[(0, 0), (0, 1)], &[1], &[(5, 5)], 3, false).unwrap();
        assert_eq!(capped, 3.0);
        // Penalize the missing two units at the capped distance.
        let penalty = value(&[3], &[(0, 0)], &[1], &[(0, 0)], 7, true).unwrap();
        assert_eq!(penalty, 14.0);
    }
}
