//! Seeded skeleton measurements for CellProfiler 4.2.8.

use crate::segmentation::declump::{distance_transform_edt, neighbor, pixel_permutation};
use crate::segmentation::secondary::propagate_weighted;

mod graph;
pub use graph::Graph;

#[derive(Default)]
pub struct OutputOptions<'a> {
    pub max_hole: Option<usize>,
    pub branchpoints: bool,
    pub intensity: Option<&'a [f64]>,
}

pub struct Output {
    pub values: [Vec<f64>; 4],
    pub branchpoints: Option<Vec<f64>>,
    pub graph: Option<Graph>,
}

pub(crate) const OFFSETS: [(isize, isize); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];
const CARDINAL: [(isize, isize); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];

#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub(crate) height: usize,
    pub(crate) width: usize,
}

impl Grid {
    pub(crate) fn neighbors(
        self,
        pixel: usize,
        offsets: &[(isize, isize)],
    ) -> impl Iterator<Item = usize> + '_ {
        offsets
            .iter()
            .filter_map(move |&(y, x)| neighbor(pixel, self.width, self.height, y, x))
    }

    pub(crate) fn pattern(self, p: usize, on: impl Fn(usize) -> bool) -> u16 {
        OFFSETS.iter().enumerate().fold(0, |bits, (k, &(dy, dx))| {
            if neighbor(p, self.width, self.height, dy, dx).is_some_and(&on) {
                bits | (1 << k)
            } else {
                bits
            }
        })
    }
}

pub(crate) fn connected(mut pattern: u16, diagonal: bool) -> usize {
    let mut total = 0;
    let offsets: &[(isize, isize)] = if diagonal { &OFFSETS } else { &CARDINAL };
    while pattern != 0 {
        total += 1;
        let mut pending = pattern & pattern.wrapping_neg();
        pattern ^= pending;
        while pending != 0 {
            let i = pending.trailing_zeros() as usize;
            pending ^= 1 << i;
            let (y, x) = OFFSETS[i];
            for &(dy, dx) in offsets {
                if let Some(j) = OFFSETS.iter().position(|&p| p == (y + dy, x + dx)) {
                    if pattern & (1 << j) != 0 {
                        pattern ^= 1 << j;
                        pending |= 1 << j;
                    }
                }
            }
        }
    }
    total
}

fn fill_holes(grid: Grid, skeleton: &mut [bool], center: &[bool], limit: usize) {
    let mut seen = vec![false; skeleton.len()];
    let mut region = Vec::new();
    for p in 0..skeleton.len() {
        if seen[p] || skeleton[p] || center[p] {
            continue;
        }
        let mut edge = false;
        region.clear();
        region.push(p);
        seen[p] = true;
        let mut head = 0;
        while head < region.len() {
            let q = region[head];
            head += 1;
            let (y, x) = (q / grid.width, q % grid.width);
            edge |= y == 0 || x == 0 || y + 1 == grid.height || x + 1 == grid.width;
            for r in grid.neighbors(q, &CARDINAL) {
                if !seen[r] && !skeleton[r] && !center[r] {
                    seen[r] = true;
                    region.push(r);
                }
            }
        }
        if !edge && region.len() <= limit {
            for &q in &region {
                skeleton[q] = true;
            }
        }
    }
}

/// `centrosome.cpmorphology.skeletonize`: erode one-pixel neighborhoods in
/// `ordering` order while keeping the Euler number. `None` uses the
/// distance transform, like the pinned bare call. The pinned loop leaves
/// the top row untouched.
pub(crate) fn skeletonize(grid: Grid, skeleton: &mut [bool], ordering: Option<&[f64]>) {
    let distances = match ordering {
        Some(ordering) => ordering.to_vec(),
        None => distance_transform_edt(skeleton, grid.width, grid.height),
    };
    let ties = pixel_permutation(skeleton.len());
    let mut order: Vec<_> = skeleton
        .iter()
        .enumerate()
        .filter_map(|(p, &on)| on.then_some(p))
        .map(|p| {
            let count = grid.pattern(p, |q| skeleton[q]).count_ones();
            (p, count)
        })
        .collect();
    order.sort_unstable_by(|&(a, n), &(b, m)| {
        distances[a]
            .total_cmp(&distances[b])
            .then(m.cmp(&n))
            .then(ties[a].cmp(&ties[b]))
    });
    let removable: [bool; 256] =
        std::array::from_fn(|p| (p as u16).count_ones() >= 2 && connected(p as u16, true) == 1);
    for (p, _) in order {
        if p >= grid.width {
            skeleton[p] = !removable[grid.pattern(p, |q| skeleton[q]) as usize];
        }
    }
}

fn length_table() -> [f32; 256] {
    std::array::from_fn(|bits| {
        let mut length = 0.0f32;
        let contains = |offset| {
            OFFSETS
                .iter()
                .position(|&p| p == offset)
                .is_some_and(|i| bits & (1 << i) != 0)
        };
        // The upstream table accumulates with the x offset as its outer axis.
        for x in -1..=1 {
            for y in -1..=1 {
                if !contains((y, x)) {
                    continue;
                }
                if y == 0 || x == 0 {
                    length += 0.5;
                } else if !contains((y, 0)) && !contains((0, x)) {
                    length += std::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }
        length
    })
}

/// Measure trunks, non-trunk branches, endpoints, and length for retained seeds.
/// The outputs are indexed by seed label minus one, including any gaps.
pub fn measure(
    shape: &[usize],
    labels: &[u32],
    pixels: &[f64],
    max_hole: Option<usize>,
) -> Result<[Vec<f64>; 4], String> {
    measure_outputs(
        shape,
        labels,
        pixels,
        OutputOptions {
            max_hole,
            ..OutputOptions::default()
        },
    )
    .map(|out| out.values)
}

pub fn measure_outputs(
    shape: &[usize],
    labels: &[u32],
    pixels: &[f64],
    options: OutputOptions<'_>,
) -> Result<Output, String> {
    let &[height, width] = shape else {
        return Err("requires a 2D skeleton and 2D seed labels".into());
    };
    if height < 2
        || width < 2
        || height.checked_mul(width) != Some(labels.len())
        || pixels.len() != labels.len()
    {
        return Err(
            "requires same-grid skeleton and seed labels with both dimensions at least two".into(),
        );
    }
    if pixels.iter().any(|&p| p != 0.0 && p != 1.0) {
        return Err("requires a binary skeleton".into());
    }
    let count = labels.iter().copied().max().unwrap_or(0);
    if count > crate::MAX_LABEL || labels.len() > u32::MAX as usize {
        return Err("seed labels or image exceed supported size".into());
    }
    let mut result: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; count as usize]);
    if options.intensity.is_some_and(|p| p.len() != pixels.len()) {
        return Err("requires graph intensity pixels on the skeleton grid".into());
    }
    let mut colors = options.branchpoints.then(|| vec![0.0; pixels.len() * 3]);
    let mut kinds = options.intensity.map(|_| vec![0; pixels.len()]);
    let grid = Grid { height, width };
    // A radius-1.5 disk covers the full 3x3 neighborhood. Reflecting at
    // the border repeats existing pixels, so it does not change min/max.
    let dilation: Vec<_> = labels
        .iter()
        .enumerate()
        .map(|(p, &label)| {
            grid.neighbors(p, &OFFSETS)
                .map(|q| labels[q])
                .fold(label, u32::max)
        })
        .collect();
    let center: Vec<_> = dilation
        .iter()
        .enumerate()
        .map(|(p, &label)| label > 0 && grid.neighbors(p, &OFFSETS).all(|q| dilation[q] > 0))
        .collect();
    let mut skeleton: Vec<_> = (0..labels.len())
        .map(|p| (pixels[p] != 0.0 || dilation[p] != 0) && !center[p])
        .collect();
    if let Some(limit) = options.max_hole {
        fill_holes(grid, &mut skeleton, &center, limit);
    }
    skeletonize(grid, &mut skeleton, None);
    let outside: Vec<_> = skeleton
        .iter()
        .zip(&dilation)
        .map(|(&on, &id)| on && id == 0)
        .collect();
    let (assigned, distance) = propagate_weighted(None, &dilation, &skeleton, width, height, 1.0);
    for (p, val) in skeleton.iter_mut().enumerate() {
        *val &= assigned[p] > 0;
    }
    let branches: [usize; 256] = std::array::from_fn(|p| connected(p as u16, false));
    let lengths = length_table();
    for p in 0..labels.len() {
        let id = assigned[p];
        let pattern = grid.pattern(p, |q| skeleton[q]);
        let forks = branches[pattern as usize];
        let near = id != 0 && distance[p] <= 1.5;
        let far = id != 0 && !near;
        let odd_case = skeleton[width + 1]
            && ((skeleton[p] && pattern & 0b0101_0000 == 0b0101_0000)
                || pattern & 0b0000_1011 == 0b0000_1011);
        let branch = (skeleton[p] && forks > 2) || odd_case;
        let end = skeleton[p] && pattern.count_ones() <= 1;
        let trunks = if skeleton[p]
            && near
            && (outside[p] || grid.neighbors(p, &OFFSETS).any(|q| outside[q]))
        {
            forks.saturating_sub(2)
        } else {
            0
        };
        if id != 0 {
            let ix = id as usize - 1;
            result[0][ix] += trunks as f64;
            result[1][ix] += f64::from(branch && far);
            result[2][ix] += f64::from(end && far);
            if outside[p] {
                let same = grid.pattern(p, |q| outside[q] && assigned[q] == id);
                result[3][ix] += f64::from(lengths[same as usize]);
            }
        }
        if let Some(rgb) = &mut colors {
            let special = [trunks != 0, branch && far, end && far];
            let plain = outside[p] && !special.into_iter().any(|v| v);
            for (c, on) in special.into_iter().enumerate() {
                let value = f64::from(on || plain);
                rgb[3 * p + c] = if dilation[p] == 0 {
                    value
                } else {
                    f64::from((value * 0.875 + 0.1) as f32)
                };
            }
        }
        if let Some(kinds) = &mut kinds {
            kinds[p] = if end {
                b'E'
            } else if trunks != 0 {
                b'T'
            } else if branch {
                b'B'
            } else {
                0
            };
        }
    }
    Ok(Output {
        values: result,
        branchpoints: colors,
        graph: kinds
            .zip(options.intensity)
            .map(|(k, i)| graph::build(grid, &skeleton, &assigned, &k, i)),
    })
}

pub fn columns(
    values: [Vec<f64>; 4],
    image_name: &str,
) -> impl Iterator<Item = (String, Vec<f64>)> + '_ {
    [
        "NumberTrunks",
        "NumberNonTrunkBranches",
        "NumberBranchEnds",
        "TotalObjectSkeletonLength",
    ]
    .into_iter()
    .zip(values)
    .map(move |(feature, values)| (format!("ObjectSkeleton_{feature}_{image_name}"), values))
}
