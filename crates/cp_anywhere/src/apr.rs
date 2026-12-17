//! Portable adaptive particle storage for unsigned 16-bit images.
//!
//! This codec uses an absolute sample error bound and a dyadic partition.
//! It does not implement LibAPR's converter or HDF5 file format.

use std::collections::HashMap;

const MAGIC: &[u8; 8] = b"CPAAPR\x01\0";
const HEADER_LEN: usize = 23;
const LEAF: u8 = 0;
const BRANCH: u8 = 1;
/// The same upper bound on decoded samples on native and browser builds.
pub const MAX_SAMPLES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Grid {
    shape: [u32; 3],
    rank: usize,
    samples: usize,
}

impl Grid {
    fn new(shape: &[u32]) -> Result<Self, String> {
        let axes = match *shape {
            [y, x] => [1, y, x],
            [z, y, x] => [z, y, x],
            _ => return Err("APR requires a 2D or 3D shape".into()),
        };
        if axes.contains(&0) {
            return Err("APR dimensions must be positive".into());
        }
        let samples = axes
            .iter()
            .try_fold(1usize, |count, &axis| count.checked_mul(axis as usize))
            .filter(|&count| count <= MAX_SAMPLES)
            .ok_or_else(|| format!("APR images are limited to {MAX_SAMPLES} samples"))?;
        Ok(Self {
            shape: axes,
            rank: shape.len(),
            samples,
        })
    }

    fn root(self) -> Cell {
        Cell {
            origin: [0; 3],
            side: self
                .shape
                .into_iter()
                .max()
                .unwrap_or(1)
                .next_power_of_two(),
        }
    }

    fn index(self, [z, y, x]: [u32; 3]) -> usize {
        ((z * self.shape[1] + y) * self.shape[2] + x) as usize
    }

    fn rows(self, cell: Cell) -> impl Iterator<Item = std::ops::Range<usize>> {
        let [z, y, x] = cell.origin;
        let [end_z, end_y, end_x] = cell.end(self);
        (z..end_z).flat_map(move |z| {
            (y..end_y).map(move |y| self.index([z, y, x])..self.index([z, y, end_x]))
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Cell {
    origin: [u32; 3],
    side: u32,
}

impl Cell {
    fn end(self, grid: Grid) -> [u32; 3] {
        std::array::from_fn(|axis| (self.origin[axis] + self.side).min(grid.shape[axis]))
    }

    fn children(self, grid: Grid) -> impl Iterator<Item = Self> {
        let half = self.side / 2;
        (0..8).filter_map(move |child| {
            let origin =
                std::array::from_fn(|axis| self.origin[axis] + half * ((child >> (2 - axis)) & 1));
            (0..3)
                .all(|axis| origin[axis] < grid.shape[axis])
                .then_some(Self { origin, side: half })
        })
    }
}

/// Encode a C-order `(Y, X)` plane or `(Z, Y, X)` volume as CPA-APR v1.
/// Each reconstructed sample differs by at most `tolerance`. Use zero for a
/// lossless round trip. Output is deterministic and does not require a codec
/// library or a filesystem.
pub fn encode(shape: &[u32], samples: &[u16], tolerance: u16) -> Result<Vec<u8>, String> {
    let grid = Grid::new(shape)?;
    if grid.samples != samples.len() {
        return Err("APR sample count does not match the shape".into());
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    for axis in grid.shape {
        bytes.extend_from_slice(&axis.to_le_bytes());
    }
    bytes.push(grid.rank as u8);
    bytes.extend_from_slice(&tolerance.to_le_bytes());
    encode_cell(grid, grid.root(), samples, tolerance, &mut bytes);
    Ok(bytes)
}

fn encode_cell(grid: Grid, cell: Cell, samples: &[u16], tolerance: u16, bytes: &mut Vec<u8>) {
    if cell.side == 1 {
        bytes.extend_from_slice(&samples[grid.index(cell.origin)].to_le_bytes());
        return;
    }
    if let Some(value) = representative(grid, cell, samples, tolerance) {
        bytes.push(LEAF);
        bytes.extend_from_slice(&value.to_le_bytes());
    } else {
        bytes.push(BRANCH);
        for child in cell.children(grid) {
            encode_cell(grid, child, samples, tolerance, bytes);
        }
    }
}

fn representative(grid: Grid, cell: Cell, samples: &[u16], tolerance: u16) -> Option<u16> {
    let (mut low, mut high) = (u16::MAX, u16::MIN);
    let limit = u32::from(tolerance) * 2;
    for row in grid.rows(cell) {
        for &sample in &samples[row] {
            low = low.min(sample);
            high = high.max(sample);
            if u32::from(high - low) > limit {
                return None;
            }
        }
    }
    Some(low + (high - low) / 2)
}

/// A validated view of a CPA-APR v1 image. It borrows its encoded bytes and
/// does not allocate a dense image until [`Self::reconstruct`] is called.
pub struct AprImage<'a> {
    grid: Grid,
    tolerance: u16,
    count: usize,
    payload: &'a [u8],
}

impl<'a> AprImage<'a> {
    /// Read the header and validate the entire particle stream without expanding it.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN || !bytes.starts_with(MAGIC) {
            return Err("invalid or unsupported CPA-APR header".into());
        }
        let axes = std::array::from_fn::<_, 3, _>(|axis| {
            let offset = MAGIC.len() + 4 * axis;
            u32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("header checked"),
            )
        });
        let grid = match bytes[20] {
            2 if axes[0] == 1 => Grid::new(&axes[1..])?,
            3 => Grid::new(&axes)?,
            _ => return Err("invalid CPA-APR shape rank".into()),
        };
        let tolerance = u16::from_le_bytes([bytes[21], bytes[22]]);
        let payload = &bytes[HEADER_LEN..];
        let mut rest = payload;
        let mut count = 0;
        visit(grid, grid.root(), &mut rest, &mut |_, _| count += 1)?;
        if !rest.is_empty() {
            return Err("trailing data after the CPA-APR image".into());
        }
        Ok(Self {
            grid,
            tolerance,
            count,
            payload,
        })
    }

    /// Original axis order and dimensions, without implicit singleton axes.
    pub fn shape(&self) -> &[u32] {
        &self.grid.shape[3 - self.grid.rank..]
    }

    /// Absolute reconstruction error bound recorded by the encoder.
    pub fn tolerance(&self) -> u16 {
        self.tolerance
    }

    /// Number of stored particles, not the number of reconstructed samples.
    pub fn particle_count(&self) -> usize {
        self.count
    }

    /// Expand the stored values into a C-order buffer of `uint16` samples.
    pub fn reconstruct(&self) -> Result<Vec<u16>, String> {
        let mut output = dense_buffer(self.grid.samples)?;
        self.visit_leaves(|cell, value| {
            for row in self.grid.rows(cell) {
                output[row].fill(value);
            }
        })?;
        Ok(output)
    }

    /// Label connected particles whose stored value is at least `threshold`.
    /// Particles must share a face, not only an edge or a corner. Labels are
    /// assigned by the first sample of each component in C order, starting
    /// at 1. The only dense allocation is the returned label image.
    pub fn segment(&self, threshold: u16) -> Result<Vec<u32>, String> {
        let mut cells = Vec::new();
        self.visit_leaves(|cell, value| {
            if value >= threshold {
                cells.push(cell);
            }
        })?;
        cells.sort_unstable_by_key(|cell| cell.origin);
        let lookup: HashMap<_, _> = cells.iter().copied().zip(0..).collect();
        let mut parents: Vec<_> = (0..cells.len()).collect();
        for (index, &cell) in cells.iter().enumerate() {
            for other in neighbors(self.grid, cell, &lookup) {
                let a = find(&mut parents, index);
                let b = find(&mut parents, other);
                // Keep the earliest raster position as the component root.
                parents[a.max(b)] = a.min(b);
            }
        }
        let mut output = dense_buffer(self.grid.samples)?;
        let mut last_label = 0;
        let mut ids = vec![0; cells.len()];
        for (index, cell) in cells.into_iter().enumerate() {
            let root = find(&mut parents, index);
            if root == index {
                last_label += 1;
                ids[root] = last_label;
            }
            for row in self.grid.rows(cell) {
                output[row].fill(ids[root]);
            }
        }
        Ok(output)
    }

    fn visit_leaves(&self, mut leaf: impl FnMut(Cell, u16)) -> Result<(), String> {
        let mut bytes = self.payload;
        visit(self.grid, self.grid.root(), &mut bytes, &mut leaf)
    }
}

fn neighbors<'a>(
    grid: Grid,
    cell: Cell,
    lookup: &'a HashMap<Cell, usize>,
) -> impl Iterator<Item = usize> + 'a {
    let end = cell.end(grid);
    (0..3).flat_map(move |axis| {
        let previous = cell.origin[axis].checked_sub(1);
        let next = (end[axis] < grid.shape[axis]).then_some(end[axis]);
        [previous, next]
            .into_iter()
            .flatten()
            .filter_map(move |position| {
                let mut point = cell.origin;
                point[axis] = position;
                // Check same-size and larger cells. For a finer neighbor, the
                // smaller cell will find this one when it checks the opposite face.
                let mut side = cell.side;
                let max_side = grid.root().side;
                while side < max_side {
                    let origin = point.map(|coord| coord & !(side - 1));
                    if let Some(&index) = lookup.get(&Cell { origin, side }) {
                        return Some(index);
                    }
                    side *= 2;
                }
                None
            })
    })
}

fn find(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}

fn dense_buffer<T: Default + Clone>(size: usize) -> Result<Vec<T>, String> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(size)
        .map_err(|_| "unable to allocate the dense APR output")?;
    output.resize(size, T::default());
    Ok(output)
}

fn visit(
    grid: Grid,
    cell: Cell,
    bytes: &mut &[u8],
    leaf: &mut impl FnMut(Cell, u16),
) -> Result<(), String> {
    if cell.side > 1 {
        let (tag, rest) = bytes
            .split_first()
            .ok_or("truncated CPA-APR particle stream")?;
        *bytes = rest;
        match *tag {
            BRANCH => {
                for child in cell.children(grid) {
                    visit(grid, child, bytes, leaf)?;
                }
                return Ok(());
            }
            LEAF => {}
            _ => return Err("invalid CPA-APR particle tag".into()),
        }
    }
    let (value, rest) = bytes
        .split_first_chunk::<2>()
        .ok_or("truncated CPA-APR particle value")?;
    *bytes = rest;
    leaf(cell, u16::from_le_bytes(*value));
    Ok(())
}
