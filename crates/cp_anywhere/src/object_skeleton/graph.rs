use std::collections::BTreeMap;
use std::fmt::Write;

use super::{Grid, OFFSETS};

/// CellProfiler-style CSV tables for one field. Vertex numbers are one-based.
#[derive(Debug)]
pub struct Graph {
    pub vertices_csv: String,
    pub edges_csv: String,
}

impl Graph {
    fn empty() -> Self {
        Self {
            vertices_csv: "image_number,vertex_number,i,j,labels,kind\n".into(),
            edges_csv: "image_number,v1,v2,length,total_intensity\n".into(),
        }
    }
}

pub(super) fn build(
    grid: Grid,
    skeleton: &[bool],
    labels: &[u32],
    kinds: &[u8],
    intensity: &[f64],
) -> Graph {
    let mut graph = Graph::empty();
    let mut numbers = vec![0; skeleton.len()];
    let mut points = Vec::new();
    for (p, &kind) in kinds.iter().enumerate().filter(|&(_, &k)| k != 0) {
        points.push(p);
        numbers[p] = points.len();
        writeln!(
            graph.vertices_csv,
            "1,{},{},{},{},{}",
            points.len(),
            p / grid.width,
            p % grid.width,
            labels[p],
            char::from(kind)
        )
        .unwrap();
    }
    let patterns: Vec<_> = (0..skeleton.len())
        .map(|p| grid.pattern(p, |q| skeleton[q]))
        .collect();
    let branch: [bool; 256] = std::array::from_fn(|p| super::connected(p as u16, false) > 2);
    let is_branch = |p: usize| branch[patterns[p] as usize];
    let mut components = vec![0; skeleton.len()];
    let mut sizes = vec![0];
    let mut sums = vec![0.0];
    let mut queue = Vec::new();
    for p in 0..skeleton.len() {
        if !skeleton[p] || components[p] != 0 {
            continue;
        }
        let id = sizes.len();
        components[p] = id;
        sizes.push(0);
        sums.push(0.0);
        queue.push(p);
        while let Some(q) = queue.pop() {
            if !is_branch(q) {
                for r in grid.neighbors(q, &OFFSETS) {
                    if skeleton[r]
                        && components[r] == 0
                        && !is_branch(r)
                        && (patterns[q].count_ones() < 3 || patterns[r].count_ones() < 3)
                    {
                        components[r] = id;
                        queue.push(r);
                    }
                }
            }
        }
    }
    let mut incident = vec![Vec::new(); sizes.len()];
    // Sum each edge's intermediate pixels in row-major order, like SciPy.
    for (p, &c) in components.iter().enumerate() {
        if c != 0 && numbers[p] == 0 {
            sizes[c] += 1;
            sums[c] += intensity[p];
        }
    }
    let magnitude = |p: usize, q: usize| f64::from(intensity[p] as f32 + intensity[q] as f32);
    let mut edges = BTreeMap::new();
    let mut put = |v1, v2, length, value| {
        let entry: &mut (usize, f64) = edges.entry((v2, v1)).or_insert((length, value));
        if length < entry.0 {
            *entry = (length, value);
        }
    };
    for &p in &points {
        let v1 = numbers[p];
        for q in grid.neighbors(p, &OFFSETS) {
            let v2 = numbers[q];
            if v2 > v1 && labels[p] == labels[q] {
                put(v1, v2, 2, magnitude(p, q));
            } else if v2 == 0 && components[q] != 0 {
                incident[components[q]].push(v1);
            }
        }
    }
    for (id, group) in incident.iter().enumerate().skip(1) {
        for (i, &a) in group.iter().enumerate() {
            for &b in &group[i + 1..] {
                put(
                    a,
                    b,
                    sizes[id] + 2,
                    magnitude(points[a - 1], points[b - 1]) + sums[id],
                );
            }
        }
    }
    for ((v2, v1), (length, value)) in edges {
        writeln!(graph.edges_csv, "1,{v1},{v2},{length},{value}").unwrap();
    }
    graph
}
