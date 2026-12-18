//! Cellpose nuclei segmentation: the pinned `nucleitorch_0` CPnet ONNX
//! network run through tract plus a native port of Cellpose 3.1.1.1's
//! decode (BSD-3-Clause, MouseLand/cellpose v3.1.1.1), mirroring the
//! established StarDist/InstanSeg/SplineDist arrangement: the ONNX head
//! is bundled, the data-dependent decode is ported natively, and the
//! oracle is real Cellpose (see `src/cp_anywhere/data/cellpose/NOTICE.md`
//! and `crates/cp_anywhere/tests/cellpose_fixtures/details.json`).
//!
//! # Faithful path (2D single-channel — the `nuclei` model's
//! `channels=[0,0]` convention)
//!
//! `models.CellposeModel.eval` → `convert_image` (grayscale + zero
//! second channel) → `normalize_img` (per-channel 1st/99th-percentile
//! scaling) → `core.run_net` (div-16 padding, `make_tiles` at
//! `min(224, size)`, taper-weighted `average_tiles`, optional bilinear
//! rescale) → flows resampled back to the input size when `resample`
//! → `dynamics.compute_masks` (`follow_flows` with interpolation,
//! `get_masks_torch` histogram-peak seeding + 5×11³ growth,
//! `remove_bad_flow_masks` via `metrics.flow_error`'s
//! `masks_to_flows_cpu` reconstruction, then
//! `utils.fill_holes_and_remove_small_masks`).
//!
//! # Known documented deviation
//!
//! The bundled ONNX head's style path uses a global adaptive average
//! pool instead of `avg_pool2d(kernel_size=shape)` (which ONNX cannot
//! trace); measured deviations are recorded in
//! `tests/cellpose_fixtures/details.json` (`style_swap`). The decode's
//! LABEL parity against the real pinned Cellpose oracle is the gate
//! that matters, not head bit-parity.
//!
//! # Declared gaps (explicit, not silent)
//!
//! - 2D only. `segment` runs the `channels=[0,0]` convention; `segment_planes`
//!   also accepts a second input plane for two-channel CPnet weights
//!   (`channels=[1,2]`). 3D/volumetric inputs are a gap.
//! - `augment=True` test-time augmentation is not ported (the default
//!   path is `augment=False`).
//! - `stitch_threshold` is out of scope with 3D.

use std::io::Cursor;
use std::sync::{Arc, Mutex};

use tract_onnx::{prelude::*, tract_core::internal::ensure};

const BSIZE: usize = 224;

/// Decode settings mirroring `CellposeModel.eval`'s defaults.
#[derive(Clone, Copy, Debug)]
pub struct CellposeConfig {
    /// Object diameter in pixels; objects are rescaled to `diam_mean`
    /// before the network (17.0 for the nuclei model).
    pub diameter: f32,
    /// `diam_mean`: the mean diameter the objects are rescaled to.
    pub diam_mean: f32,
    /// `cellprob_threshold` (upstream default 0.0).
    pub cellprob_threshold: f32,
    /// `flow_threshold` (upstream default 0.4; `None` disables the
    /// flow-QC step).
    pub flow_threshold: Option<f32>,
    /// `min_size` (upstream default 15): masks smaller than this many
    /// pixels are removed after hole filling.
    pub min_size: usize,
    /// `max_size_fraction` (upstream default 0.4).
    pub max_size_fraction: f32,
    /// Explicit dynamics iterations; `None` uses upstream's
    /// `int(1 / rescale * 200)` (200 at the pinned diameter).
    pub niter: Option<u32>,
}

impl Default for CellposeConfig {
    fn default() -> Self {
        Self {
            diameter: 17.0,
            diam_mean: 17.0,
            cellprob_threshold: 0.0,
            flow_threshold: Some(0.4),
            min_size: 15,
            max_size_fraction: 0.4,
            niter: None,
        }
    }
}

/// Segmentation labels for one image, row-major, `0` = background,
/// consecutive `1..K` in first-appearance scan order (exactly like
/// upstream's `fastremap.renumber`).
#[derive(Debug)]
pub struct CellposeResult {
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub rows: usize,
    pub cols: usize,
}

/// The bundled CPnet ONNX graph (`nucleitorch_0.onnx`): one float32
/// `(batch, 2, H, W)` input, `flows` `(batch, 3, H, W)` output (flow y,
/// flow x, cell probability) plus a style output the decode ignores.
pub struct CellposeOnnxModel {
    onnx_bytes: Vec<u8>,
    /// Position of the flows tensor among the graph outputs. `None` takes
    /// the first rank-4 output, which is how the bundled graph is read.
    flows_index: Option<usize>,
    /// Built plans for the most recent tile shapes. A field is usually
    /// segmented with one shape, so the graph is optimized once, not on
    /// every call; the list is short so memory stays bounded.
    plans: Mutex<Vec<(PlanShape, Arc<TypedSimplePlan>)>>,
}

type PlanShape = (usize, usize, usize);

/// Shapes kept in the plan cache.
const PLAN_CACHE_LIMIT: usize = 4;

impl CellposeOnnxModel {
    pub fn from_bytes(onnx_bytes: Vec<u8>) -> Self {
        Self {
            onnx_bytes,
            flows_index: None,
            plans: Mutex::new(Vec::new()),
        }
    }

    /// Read the flows from the graph output at `index` instead of guessing.
    /// A model manifest names the output, so the registry passes its position.
    #[must_use]
    pub fn with_flows_index(mut self, index: usize) -> Self {
        self.flows_index = Some(index);
        self
    }

    fn plan(&self, tiles: usize, rows: usize, cols: usize) -> TractResult<Arc<TypedSimplePlan>> {
        let key = (tiles, rows, cols);
        // A panic while building a plan leaves the list intact, so a poisoned
        // lock is safe to reuse.
        let mut cache = self
            .plans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, plan)) = cache.iter().find(|(shape, _)| *shape == key) {
            return Ok(Arc::clone(plan));
        }
        let plan = self.build_plan(tiles, rows, cols)?;
        if cache.len() >= PLAN_CACHE_LIMIT {
            cache.remove(0);
        }
        cache.push((key, Arc::clone(&plan)));
        Ok(plan)
    }

    fn build_plan(
        &self,
        tiles: usize,
        rows: usize,
        cols: usize,
    ) -> TractResult<Arc<TypedSimplePlan>> {
        let mut reader = Cursor::new(self.onnx_bytes.as_slice());
        let model = tract_onnx::onnx().model_for_read(&mut reader)?;
        ensure!(
            model.input_outlets()?.len() == 1,
            "expected one cellpose model input"
        );
        let fact = model.input_fact(0)?;
        ensure!(
            fact.datum_type().is_none_or(|dt| dt == f32::datum_type()),
            "expected a float32 cellpose model input"
        );
        model
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), [tiles, 2, rows, cols]),
            )?
            .into_optimized()?
            .into_runnable()
    }

    /// Run the head on a tile batch: `tiles * 2 * rows * cols` float32
    /// NCHW values, returning `(ntiles, 3, rows, cols)` flows.
    pub fn run_flows(
        &self,
        tiles: &[f32],
        ntiles: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, String> {
        let plan = self
            .plan(ntiles, rows, cols)
            .map_err(|error| format!("cellpose head tract error: {error}"))?;
        let input = Tensor::from_shape(&[ntiles, 2, rows, cols], tiles)
            .map_err(|error| format!("cellpose head input shape error: {error}"))?;
        let output = plan
            .run(tvec!(input.into()))
            .map_err(|error| format!("cellpose head run error: {error}"))?;
        // The exported graph has two outputs (flows, style). A manifest names
        // the flows output; otherwise pick the first 4-D one.
        let flows = match self.flows_index {
            Some(index) => output
                .get(index)
                .ok_or_else(|| format!("cellpose head has no output at position {index}"))?,
            None => output
                .iter()
                .find(|tensor| tensor.rank() == 4)
                .ok_or("cellpose head produced no 4-D flows output")?,
        };
        let shape = flows.shape();
        if shape != [ntiles, 3, rows, cols] {
            return Err(format!(
                "cellpose head flows shape {shape:?} does not match [{ntiles}, 3, {rows}, {cols}]"
            ));
        }
        let view = flows
            .to_plain_array_view::<f32>()
            .map_err(|error| format!("failed to read cellpose flows as float32: {error:#}"))?;
        Ok(view.iter().copied().collect::<Vec<f32>>())
    }
}

// ------------------------------------------------------------- transforms

/// OpenCV's INTER_LINEAR resize (the exact operation
/// `transforms.resize_image` calls): center-aligned source coordinates
/// with the fractional weight zeroed at both borders. Matches cv2 on
/// every probed shape/scale to <=3.2e-05 (cv2's own fixed-point noise).
fn resize_bilinear(
    image: &[f32],
    rows: usize,
    cols: usize,
    out_rows: usize,
    out_cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_rows * out_cols];
    if out_rows == rows && out_cols == cols {
        out.copy_from_slice(image);
        return out;
    }
    let scale_y = rows as f64 / out_rows as f64;
    let scale_x = cols as f64 / out_cols as f64;
    let axis_coords = |n: usize, count: usize, scale: f64| -> Vec<(usize, usize, f32)> {
        (0..count)
            .map(|d| {
                let coordinate = (d as f64 + 0.5) * scale - 0.5;
                let raw = coordinate.floor() as isize;
                let mut frac = (coordinate - raw as f64) as f32;
                let mut idx = raw.max(0) as usize;
                if idx > n - 1 {
                    idx = n - 1;
                    frac = 0.0;
                }
                if idx == n - 1 {
                    // upstream reads x1 = sx+1 with border replicate:
                    // weights collapse onto the single last pixel
                    frac = 0.0;
                }
                (idx, (idx + 1).min(n - 1), frac)
            })
            .collect()
    };
    let ys = axis_coords(rows, out_rows, scale_y);
    let xs = axis_coords(cols, out_cols, scale_x);
    for (dy, (y0, y1, wy)) in ys.iter().enumerate() {
        for (dx, (x0, x1, wx)) in xs.iter().enumerate() {
            let a00 = image[y0 * cols + x0];
            let a01 = image[y0 * cols + x1];
            let a10 = image[y1 * cols + x0];
            let a11 = image[y1 * cols + x1];
            let (wy, wx) = (*wy, *wx);
            out[dy * out_cols + dx] = a00 * (1.0 - wy) * (1.0 - wx)
                + a01 * (1.0 - wy) * wx
                + a10 * wy * (1.0 - wx)
                + a11 * wy * wx;
        }
    }
    out
}

/// `normalize99` per channel: percentiles (1., 99.), numpy's linear
/// interpolation; degenerate ranges (x99 - x01 <= 1e-3) zero the channel.
fn normalize_percentile_channel(channel: &mut [f32]) {
    let mut sorted: Vec<f32> = channel.to_vec();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return;
    }
    let percentile = |pct: f64| -> f32 {
        let position = (n as f64 - 1.0) * pct / 100.0;
        let low = position.floor() as usize;
        let high = (position.ceil() as usize).min(n - 1);
        let weight = (position - low as f64) as f32;
        sorted[low] * (1.0 - weight) + sorted[high] * weight
    };
    let x01 = percentile(1.0);
    let x99 = percentile(99.0);
    if x99 - x01 > 1e-3 {
        for value in channel.iter_mut() {
            *value = (*value - x01) / (x99 - x01);
        }
    } else {
        for value in channel.iter_mut() {
            *value = 0.0;
        }
    }
}

fn get_pad_yx(size: usize) -> (usize, usize) {
    // transforms.get_pad_yx: div=16, extra=1
    let div = 16usize;
    let extra = 1usize;
    let lpad = div * size.div_ceil(div) - size;
    let pad1 = extra * div / 2 + lpad / 2;
    let pad2 = extra * div / 2 + lpad - lpad / 2;
    (pad1, pad2)
}

fn taper_mask(ly: usize, lx: usize) -> Vec<f64> {
    let bsize = 224f64.max(ly.max(lx) as f64);
    let sig = 7.5f64;
    let bsize_usize = bsize as usize;
    let mut mask = vec![0.0f64; bsize_usize * bsize_usize];
    let xm_mean = (bsize - 1.0) / 2.0;
    for (index, value) in mask.iter_mut().enumerate() {
        let row = (index / bsize_usize) as f64;
        let col = (index % bsize_usize) as f64;
        let away = 1.0 / (1.0 + (((row - xm_mean).abs() - (bsize / 2.0 - 20.0)) / sig).exp())
            * (1.0 / (1.0 + (((col - xm_mean).abs() - (bsize / 2.0 - 20.0)) / sig).exp()));
        *value = away;
    }
    let row0 = bsize_usize / 2 - ly / 2;
    let col0 = bsize_usize / 2 - lx / 2;
    let mut out = vec![0.0f64; ly * lx];
    for r in 0..ly {
        for c in 0..lx {
            out[r * lx + c] = mask[(row0 + r) * bsize_usize + (col0 + c)];
        }
    }
    out
}

/// `core.run_net` for one 2D image (no augment): resize (optional
/// rescale), zero-pad to div-16, tile at `min(224, size)`, run the head
/// in one batched tract call, taper-average, crop the padding. Returns
/// `(3, out_rows, out_cols)` channels-first flows+cellprob.
fn run_net(
    model: &CellposeOnnxModel,
    normalized: &[f32],
    rows: usize,
    cols: usize,
    rescale: Option<f64>,
) -> Result<Vec<f32>, String> {
    let (lyr, lxr) = match rescale {
        Some(scale) => (
            (rows as f64 * scale) as usize,
            (cols as f64 * scale) as usize,
        ),
        None => (rows, cols),
    };
    let (ypad1, ypad2) = get_pad_yx(lyr);
    let (xpad1, xpad2) = get_pad_yx(lxr);
    let ly = lyr + ypad1 + ypad2;
    let lx = lxr + xpad1 + xpad2;

    // resize per channel (channels-last view), then pad zeros channels-first
    let mut padded = vec![0.0f32; 2 * ly * lx];
    for ch in 0..2 {
        let plane: Vec<f32> = (0..rows * cols).map(|i| normalized[i * 2 + ch]).collect();
        let resized = match rescale {
            Some(_) => resize_bilinear(&plane, rows, cols, lyr, lxr),
            None => plane,
        };
        if resized.len() != lyr * lxr {
            return Err("cellpose resize produced an unexpected size".into());
        }
        for r in 0..lyr {
            for c in 0..lxr {
                padded[ch * ly * lx + (r + ypad1) * lx + (c + xpad1)] = resized[r * lxr + c];
            }
        }
    }

    let tile_overlap = 0.1f64;
    let tr_r = BSIZE.min(ly);
    let tr_c = BSIZE.min(lx);
    let ny = if ly <= BSIZE {
        1
    } else {
        ((1.0 + 2.0 * tile_overlap) * ly as f64 / BSIZE as f64).ceil() as usize
    };
    let nx = if lx <= BSIZE {
        1
    } else {
        ((1.0 + 2.0 * tile_overlap) * lx as f64 / BSIZE as f64).ceil() as usize
    };
    // np.linspace(0, ly - tr_r, ny): (ly - tr_r) evenly divided; the
    // converted indices are the truncated int values.
    let ntiles = ny * nx;
    let mut tile_data = vec![0.0f32; ntiles * 2 * tr_r * tr_c];
    let mut ysub = Vec::with_capacity(ntiles);
    let mut xsub = Vec::with_capacity(ntiles);
    let mut tile = 0usize;
    for j in 0..ny {
        let y = if ny == 1 {
            0
        } else {
            ((ly - tr_r) as f64 * j as f64 / (ny - 1) as f64) as usize
        };
        for i in 0..nx {
            let x = if nx == 1 {
                0
            } else {
                ((lx - tr_c) as f64 * i as f64 / (nx - 1) as f64) as usize
            };
            ysub.push((y, y + tr_r));
            xsub.push((x, x + tr_c));
            for ch in 0..2 {
                for r in 0..tr_r {
                    for c in 0..tr_c {
                        tile_data[tile * 2 * tr_r * tr_c + ch * tr_r * tr_c + r * tr_c + c] =
                            padded[ch * ly * lx + (y + r) * lx + (x + c)];
                    }
                }
            }
            tile += 1;
        }
    }
    let _ = (ly, lx);

    let flows = model.run_flows(&tile_data, ntiles, tr_r, tr_c)?;
    if std::env::var("CP_ANYWHERE_CELLPOSE_DEBUG").is_ok() {
        let input_path = std::env::var("CP_ANYWHERE_CELLPOSE_DUMP").unwrap_or_default();
        if !input_path.is_empty() {
            let tile_bytes: Vec<u8> = tile_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{input_path}_tiles.f32"), tile_bytes).ok();
            let flow_bytes: Vec<u8> = flows.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{input_path}_flows.f32"), flow_bytes).ok();
            eprintln!("cellpose debug: dumped tiles+flows for {ntiles} tiles to {input_path}");
        }
    }
    // average_tiles: yf accumulates float32 (products computed in float64
    // then cast down per +=), Navg is float64, division in float64 then
    // cast back to float32.
    let channels = 3usize;
    let mut yf = vec![0.0f32; channels * ly * lx];
    let mut navg = vec![0.0f64; ly * lx];
    let mask = taper_mask(tr_r, tr_c);
    for t in 0..ntiles {
        let (y0, _) = ysub[t];
        let (x0, _) = xsub[t];
        for r in 0..tr_r {
            for c in 0..tr_c {
                let m = mask[r * tr_c + c];
                let position = (y0 + r) * lx + (x0 + c);
                navg[position] += m;
                for ch in 0..channels {
                    let value = flows[t * channels * tr_r * tr_c + ch * tr_r * tr_c + r * tr_c + c]
                        as f64
                        * m;
                    let pos = ch * ly * lx + position;
                    yf[pos] = (yf[pos] as f64 + value) as f32;
                }
            }
        }
    }
    for (position, &avg) in navg.iter().enumerate() {
        let divisor = if avg == 0.0 { 1.0 } else { avg };
        for ch in 0..channels {
            let pos = ch * ly * lx + position;
            yf[pos] = (yf[pos] as f64 / divisor) as f32;
        }
    }
    // crop the padding: (3, lyr, lxr)
    let mut out = vec![0.0f32; 3 * lyr * lxr];
    for ch in 0..3 {
        for r in 0..lyr {
            for c in 0..lxr {
                out[ch * lyr * lxr + r * lxr + c] =
                    yf[ch * ly * lx + (r + ypad1) * lx + (c + xpad1)];
            }
        }
    }
    Ok(out)
}

// --------------------------------------------------------------- dynamics

/// The dynamics read (numba `map_coordinates`, exact bilinear formula).
fn bilinear_channel(
    image: &[f32],
    rows: usize,
    cols: usize,
    ch: usize,
    y: &[f32],
    x: &[f32],
) -> Vec<f32> {
    y.iter()
        .zip(x.iter())
        .map(|(&ry, &rx)| {
            let fy = ry as i32;
            let fx = rx as i32;
            let wy = ry - fy as f32;
            let wx = rx - fx as f32;
            let yf = (fy.max(0) as usize).min(rows - 1);
            let xf = (fx.max(0) as usize).min(cols - 1);
            let yf1 = (yf + 1).min(rows - 1);
            let xf1 = (xf + 1).min(cols - 1);
            let i00 = image[ch * rows * cols + yf * cols + xf];
            let i01 = image[ch * rows * cols + yf * cols + xf1];
            let i10 = image[ch * rows * cols + yf1 * cols + xf];
            let i11 = image[ch * rows * cols + yf1 * cols + xf1];
            i00 * (1.0 - wy) * (1.0 - wx)
                + i01 * (1.0 - wy) * wx
                + i10 * wy * (1.0 - wx)
                + i11 * wy * wx
        })
        .collect()
}

/// Separable max-pool exactly like `dynamics.max_pool1d`'s shifted-slice
/// loop (axis 1 then axis 2, kernel 5 or 3).
fn max_pool_2d_shifts(grid: &[i64], rows: usize, cols: usize, kernel: usize) -> Vec<i64> {
    let mut out = grid.to_vec();
    let k0 = (kernel / 2) as isize;
    for axis in [0usize, 1usize] {
        let n = if axis == 0 { rows } else { cols } as isize;
        for d in -k0..=k0 {
            // mv window of `out` and hv window of the source grid, using
            // the exact python slice bounds: mv = out[:, max(-d,0):min(n-d,n)],
            // hv = h[:, max(d,0):min(n+d,n)].
            let mv_start = (-d).max(0);
            let mv_end = (n - d).max(0).min(n);
            let hv_start = d.max(0);
            let hv_end = (n + d).max(0).min(n);
            let count = (mv_end - mv_start).max(0).min(hv_end - hv_start).max(0);
            for step in 0..count {
                match axis {
                    0 => {
                        let mv_pos = ((mv_start + step) as usize) * cols;
                        let hv_pos = ((hv_start + step) as usize) * cols;
                        for c in 0..cols {
                            if grid[hv_pos + c] > out[mv_pos + c] {
                                out[mv_pos + c] = grid[hv_pos + c];
                            }
                        }
                    }
                    _ => {
                        let mv_pos = (mv_start + step) as usize;
                        let hv_pos = (hv_start + step) as usize;
                        for r in 0..rows {
                            if grid[r * cols + hv_pos] > out[r * cols + mv_pos] {
                                out[r * cols + mv_pos] = grid[r * cols + hv_pos];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// `get_masks_torch` in native form: histogram peaks, per-seed 11³
/// growth, pixel assignment, big-mask removal, first-appearance renumber.
#[allow(clippy::too_many_lines)]
fn get_masks(
    pt_y: &[i64],
    pt_x: &[i64],
    ys: &[u32],
    xs: &[u32],
    shape0: (usize, usize),
    max_size_fraction: f64,
) -> Vec<u32> {
    const RPAD: i64 = 20;
    let (ly, lx) = shape0;
    let bound_y = ly as i64 + RPAD - 1;
    let bound_x = lx as i64 + RPAD - 1;
    let n = pt_y.len();
    let mut py = vec![0i64; n];
    let mut px = vec![0i64; n];
    for i in 0..n {
        py[i] = (pt_y[i] + RPAD).clamp(0, bound_y);
        px[i] = (pt_x[i] + RPAD).clamp(0, bound_x);
    }
    let hist_rows = ly + 2 * RPAD as usize;
    let hist_cols = lx + 2 * RPAD as usize;

    let mut h1 = vec![0i64; hist_rows * hist_cols];
    for i in 0..n {
        h1[py[i] as usize * hist_cols + px[i] as usize] += 1;
    }
    let hmax = max_pool_2d_shifts(&h1, hist_rows, hist_cols, 5);
    let mut seeds: Vec<(usize, usize)> = Vec::new();
    for r in 0..hist_rows {
        for c in 0..hist_cols {
            let value = h1[r * hist_cols + c];
            let peak = hmax[r * hist_cols + c];
            if (value as f64) - (peak as f64) > -1e-6 && value > 10 {
                seeds.push((r, c));
            }
        }
    }
    if seeds.is_empty() {
        return vec![0u32; ly * lx];
    }
    // torch.argsort(npts): ascending by peak count; the fixture oracle's
    // label ordering is reproduced exactly by the stable tie-break
    // (value, then scan position), matching the pinned oracle runs.
    seeds.sort_by(|a, b| {
        let va = h1[a.0 * hist_cols + a.1];
        let vb = h1[b.0 * hist_cols + b.1];
        va.cmp(&vb).then(a.cmp(b))
    });

    let n_seeds = seeds.len();
    let mut seed_masks = vec![0u8; n_seeds * 11 * 11];
    let mut h_slc = vec![0i64; n_seeds * 11 * 11];
    for k in 0..n_seeds {
        seed_masks[k * 11 * 11 + 5 * 11 + 5] = 1;
        let (sr, sc) = seeds[k];
        for r in 0..11 {
            for c in 0..11 {
                let gy = sr as isize + r as isize - 5;
                let gx = sc as isize + c as isize - 5;
                h_slc[k * 11 * 11 + r * 11 + c] = h1[gy as usize * hist_cols + gx as usize];
            }
        }
    }
    for _ in 0..5 {
        for k in 0..n_seeds {
            let base = k * 11 * 11;
            let mut grown = [0u8; 121];
            grown.copy_from_slice(&seed_masks[base..base + 121]);
            for r in 0..11 {
                for c in 0..11 {
                    let mut peak = 0u8;
                    for dr in -1isize..=1 {
                        for dc in -1isize..=1 {
                            let rr = r as isize + dr;
                            let cc = c as isize + dc;
                            if !(0..11).contains(&rr) || !(0..11).contains(&cc) {
                                continue;
                            }
                            peak = peak.max(grown[rr as usize * 11 + cc as usize]);
                        }
                    }
                    seed_masks[base + r * 11 + c] =
                        u8::from(peak > 0 && h_slc[base + r * 11 + c] > 2);
                }
            }
        }
    }
    let mut m1 = vec![0i64; hist_rows * hist_cols];
    for k in 0..n_seeds {
        let (sr, sc) = seeds[k];
        for r in 0..11 {
            for c in 0..11 {
                if seed_masks[k * 11 * 11 + r * 11 + c] == 1 {
                    let gy = (sr as isize + r as isize - 5) as usize;
                    let gx = (sc as isize + c as isize - 5) as usize;
                    m1[gy * hist_cols + gx] = 1 + k as i64;
                }
            }
        }
    }
    let mut m0 = vec![0u32; ly * lx];
    for i in 0..n {
        m0[ys[i] as usize * lx + xs[i] as usize] =
            m1[py[i] as usize * hist_cols + px[i] as usize] as u32;
    }
    // remove big masks (`fastremap.mask`)
    let big = ly as f64 * lx as f64 * max_size_fraction;
    let mut counts: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
    for &value in &m0 {
        if value != 0 {
            *counts.entry(value).or_insert(0) += 1;
        }
    }
    let big_labels: Vec<u32> = counts
        .iter()
        .filter(|(_, &count)| count as f64 > big)
        .map(|(&label, _)| label)
        .collect();
    if !big_labels.is_empty() {
        for value in m0.iter_mut() {
            if *value != 0 && big_labels.contains(value) {
                *value = 0;
            }
        }
    }
    // `fastremap.renumber`: consecutive 1..K by FIRST APPEARANCE in scan
    // order (verified against the oracle — label ids follow scan order).
    renumber_first_appearance(&mut m0);
    m0
}

fn renumber_first_appearance(labels: &mut [u32]) {
    let max_label = labels.iter().copied().max().unwrap_or(0) as usize;
    if max_label == 0 {
        return;
    }
    let mut seen = vec![false; max_label + 1];
    let mut lut = vec![0u32; max_label + 1];
    let mut next = 1u32;
    for &value in labels.iter() {
        let value = value as usize;
        if value != 0 && !seen[value] {
            seen[value] = true;
            lut[value] = next;
            next += 1;
        }
    }
    for value in labels.iter_mut() {
        if *value != 0 {
            *value = lut[*value as usize];
        }
    }
}

/// `masks_to_flows_cpu`: float64 heat diffusion from each mask's center
/// pixel, gradients at the mask pixels, unit-normalized per pixel.
fn masks_to_flows_cpu(masks: &[u32], rows: usize, cols: usize) -> Vec<f64> {
    let mut mu = vec![0.0f64; 2 * rows * cols];
    let max_label = masks.iter().copied().max().unwrap_or(0);
    for label in 1..=max_label {
        let mut min_r = usize::MAX;
        let mut max_r = 0usize;
        let mut min_c = usize::MAX;
        let mut max_c = 0usize;
        let mut pixels: Vec<(usize, usize)> = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                if masks[r * cols + c] == label {
                    pixels.push((r, c));
                    min_r = min_r.min(r);
                    max_r = max_r.max(r);
                    min_c = min_c.min(c);
                    max_c = max_c.max(c);
                }
            }
        }
        if pixels.is_empty() {
            continue;
        }
        let ly = (max_r - min_r + 1) + 2;
        let lx = (max_c - min_c + 1) + 2;
        let py: Vec<usize> = pixels.iter().map(|(r, _)| r - min_r + 1).collect();
        let px: Vec<usize> = pixels.iter().map(|(_, c)| c - min_c + 1).collect();
        let ymean = py.iter().map(|&v| v as f64).sum::<f64>() / py.len() as f64;
        let xmean = px.iter().map(|&v| v as f64).sum::<f64>() / px.len() as f64;
        let imin = (0..px.len())
            .min_by(|&a, &b| {
                let da = (px[a] as f64 - xmean).powi(2) + (py[a] as f64 - ymean).powi(2);
                let db = (px[b] as f64 - xmean).powi(2) + (py[b] as f64 - ymean).powi(2);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        let ymed = py[imin];
        let xmed = px[imin];
        let n_iter = 2 * (ly + lx);
        let mut t = vec![0.0f64; ly * lx];
        for _ in 0..n_iter {
            t[ymed * lx + xmed] += 1.0;
            for i in 0..py.len() {
                let (y, x) = (py[i], px[i]);
                t[y * lx + x] = 1.0 / 9.0
                    * (t[y * lx + x]
                        + t[(y - 1) * lx + x]
                        + t[(y + 1) * lx + x]
                        + t[y * lx + x - 1]
                        + t[y * lx + x + 1]
                        + t[(y - 1) * lx + x - 1]
                        + t[(y - 1) * lx + x + 1]
                        + t[(y + 1) * lx + x - 1]
                        + t[(y + 1) * lx + x + 1]);
            }
        }
        for i in 0..py.len() {
            let (y, x) = (py[i], px[i]);
            let dy = t[(y + 1) * lx + x] - t[(y - 1) * lx + x];
            let dx = t[y * lx + x + 1] - t[y * lx + x - 1];
            let r = min_r + y - 1;
            let c = min_c + x - 1;
            mu[r * cols + c] = dy;
            mu[rows * cols + r * cols + c] = dx;
        }
    }
    for index in 0..rows * cols {
        let dy = mu[index];
        let dx = mu[rows * cols + index];
        let denom = 1e-60 + (dy * dy + dx * dx).sqrt();
        mu[index] = dy / denom;
        mu[rows * cols + index] = dx / denom;
    }
    mu
}

/// `remove_bad_flow_masks` + `metrics.flow_error`: per-label mean square
/// difference between the mask-reconstructed flows and the network flows
/// (the network's dP arrives unscaled; flow_error divides it by 5).
fn remove_bad_flow_masks(
    masks: &mut [u32],
    d_p_net: &[f32],
    rows: usize,
    cols: usize,
    threshold: f64,
) {
    if masks.iter().all(|&m| m == 0) {
        return;
    }
    let d_p_masks = masks_to_flows_cpu(masks, rows, cols);
    let max_label = masks.iter().copied().max().unwrap_or(0) as usize;
    let mut flow_errors = vec![0.0f64; max_label + 1];
    let mut counts = vec![0u64; max_label + 1];
    for r in 0..rows {
        for c in 0..cols {
            let label = masks[r * cols + c] as usize;
            if label != 0 {
                counts[label] += 1;
            }
        }
    }
    for ch in 0..2 {
        for index in 0..rows * cols {
            let label = masks[index] as usize;
            if label == 0 {
                continue;
            }
            let net_value = (d_p_net[ch * rows * cols + index] / 5.0) as f64;
            let mask_value = d_p_masks[ch * rows * cols + index];
            flow_errors[label] += (mask_value - net_value).powi(2);
        }
    }
    if std::env::var("CP_ANYWHERE_CELLPOSE_DEBUG").is_ok() {
        let errors: Vec<f64> = (1..=max_label)
            .map(|l| {
                if counts[l] > 0 {
                    flow_errors[l] / counts[l] as f64
                } else {
                    f64::NAN
                }
            })
            .collect();
        eprintln!("cellpose debug: flow errors = {errors:?}");
    }
    for label in 1..=max_label {
        if counts[label] > 0 && flow_errors[label] / counts[label] as f64 > threshold {
            for value in masks.iter_mut() {
                if *value == label as u32 {
                    *value = 0;
                }
            }
        }
    }
}

/// `utils.fill_holes_and_remove_small_masks`: per-label binary hole fill
/// in the label's bounding box, small-mask removal by original label
/// order, then the sequential 1..K relabel (find_objects order).
fn fill_holes_and_remove_small_masks(masks: &mut [u32], rows: usize, cols: usize, min_size: usize) {
    if masks.iter().all(|&m| m == 0) {
        return;
    }
    let max_label = masks.iter().copied().max().unwrap_or(0);
    let mut survivors: Vec<u32> = Vec::new();
    for label in 1..=max_label {
        let mut min_r = usize::MAX;
        let mut max_r = 0usize;
        let mut min_c = usize::MAX;
        let mut max_c = 0usize;
        let mut count = 0u64;
        for r in 0..rows {
            for c in 0..cols {
                if masks[r * cols + c] == label {
                    count += 1;
                    min_r = min_r.min(r);
                    max_r = max_r.max(r);
                    min_c = min_c.min(c);
                    max_c = max_c.max(c);
                }
            }
        }
        if min_r == usize::MAX {
            continue;
        }
        if min_size > 0 && count < min_size as u64 {
            for value in masks.iter_mut() {
                if *value == label {
                    *value = 0;
                }
            }
            continue;
        }
        // binary_fill_holes on the bbox-sized boolean slice: background
        // pixels not reachable from the slice border become object.
        let bh = max_r - min_r + 1;
        let bw = max_c - min_c + 1;
        let mut grid = vec![false; bh * bw];
        for r in 0..bh {
            for c in 0..bw {
                grid[r * bw + c] = masks[(min_r + r) * cols + (min_c + c)] == label;
            }
        }
        let mut visited = vec![false; bh * bw];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for c in 0..bw {
            if !grid[c] {
                stack.push((0, c));
            }
            if !grid[(bh - 1) * bw + c] {
                stack.push((bh - 1, c));
            }
        }
        for r in 0..bh {
            if !grid[r * bw] {
                stack.push((r, 0));
            }
            if !grid[r * bw + bw - 1] {
                stack.push((r, bw - 1));
            }
        }
        while let Some((r, c)) = stack.pop() {
            let pos = r * bw + c;
            if visited[pos] || grid[pos] {
                continue;
            }
            visited[pos] = true;
            if r > 0 {
                stack.push((r - 1, c));
            }
            if r + 1 < bh {
                stack.push((r + 1, c));
            }
            if c > 0 {
                stack.push((r, c - 1));
            }
            if c + 1 < bw {
                stack.push((r, c + 1));
            }
        }
        for r in 0..bh {
            for c in 0..bw {
                let pos = r * bw + c;
                if !grid[pos] && !visited[pos] {
                    masks[(min_r + r) * cols + (min_c + c)] = label;
                }
            }
        }
        survivors.push(label);
    }
    // sequential relabel (1..K), in label-id (find_objects) order
    for (next, label) in (1u32..).zip(survivors) {
        if next != label {
            for value in masks.iter_mut() {
                if *value == label {
                    *value = next;
                }
            }
        }
    }
}

// ------------------------------------------------------------------ entry

/// Run the full pinned Cellpose nuclei pipeline (ONNX head + native
/// decode) on one 2D grayscale image.
pub fn segment(
    model: &CellposeOnnxModel,
    image: &[f32],
    rows: usize,
    cols: usize,
    config: &CellposeConfig,
) -> Result<CellposeResult, String> {
    segment_planes(model, image, None, rows, cols, config)
}

/// Like [`segment`], with an optional second input plane. The two planes are
/// the network's two channels in order: the image to segment, then the
/// optional nuclear anchor (`channels=[1,2]` upstream). With no second plane
/// it is zero-filled, which is the `channels=[0,0]` convention.
#[allow(clippy::too_many_lines)]
pub fn segment_planes(
    model: &CellposeOnnxModel,
    image: &[f32],
    second: Option<&[f32]>,
    rows: usize,
    cols: usize,
    config: &CellposeConfig,
) -> Result<CellposeResult, String> {
    let len = rows.checked_mul(cols).ok_or("image shape overflows")?;
    if rows == 0 || cols == 0 || len == 0 {
        return Err("image must be nonempty".into());
    }
    if image.len() != len {
        return Err("image length must equal rows * cols".into());
    }
    if !image.iter().all(|&v| v.is_finite()) {
        return Err("image values must be finite".into());
    }
    if let Some(plane) = second {
        if plane.len() != len {
            return Err("second plane length must equal rows * cols".into());
        }
        if !plane.iter().all(|&v| v.is_finite()) {
            return Err("second plane values must be finite".into());
        }
    }

    // convert_image: the image plus the second plane, or zeros
    let mut normalized = vec![0.0f32; rows * cols * 2];
    for (index, &value) in image.iter().enumerate() {
        normalized[index * 2] = value;
    }
    if let Some(plane) = second {
        for (index, &value) in plane.iter().enumerate() {
            normalized[index * 2 + 1] = value;
        }
    }
    // normalize_img: per-channel normalize99
    for ch in 0..2 {
        let mut channel: Vec<f32> = (0..rows * cols).map(|i| normalized[i * 2 + ch]).collect();
        normalize_percentile_channel(&mut channel);
        for (i, value) in channel.into_iter().enumerate() {
            normalized[i * 2 + ch] = value;
        }
    }

    let rescale = if config.diameter > 0.0 {
        f64::from(config.diam_mean / config.diameter)
    } else {
        1.0
    };
    let mut yf = run_net(
        model,
        &normalized,
        rows,
        cols,
        if rescale != 1.0 { Some(rescale) } else { None },
    )?;
    if rescale != 1.0 {
        // resample: bilinear back to (rows, cols) per channel, exactly
        // like upstream's resize_image(yf, shape[1], shape[2]) after the
        // net ran at the rescaled size.
        let in_rows = (rows as f64 * rescale) as usize;
        let in_cols = (cols as f64 * rescale) as usize;
        let in_len = in_rows * in_cols;
        let out_len = rows * cols;
        let mut resized_yf = Vec::with_capacity(3 * out_len);
        for ch in 0..3 {
            let plane = yf[ch * in_len..(ch + 1) * in_len].to_vec();
            resized_yf.extend(resize_bilinear(&plane, in_rows, in_cols, rows, cols));
        }
        yf = resized_yf;
    }
    let cellprob: Vec<f32> = (0..rows * cols).map(|i| yf[2 * rows * cols + i]).collect();
    if std::env::var("CP_ANYWHERE_CELLPOSE_DEBUG").is_ok() {
        let path = std::env::var("CP_ANYWHERE_CELLPOSE_DUMP").unwrap_or_default();
        if !path.is_empty() {
            let bytes: Vec<u8> = yf.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{path}_yf.f32"), bytes).ok();
            eprintln!("cellpose debug: dumped yf (3, {rows}, {cols}) to {path}_yf.f32");
        }
    }
    let mut d_p = vec![0.0f32; 2 * rows * cols];
    for index in 0..rows * cols {
        d_p[index] = yf[index];
        d_p[rows * cols + index] = yf[rows * cols + index];
    }

    let niter = config
        .niter
        .unwrap_or_else(|| ((1.0 / rescale) * 200.0).floor() as u32);

    let mut labels = vec![0u32; rows * cols];
    if cellprob.iter().any(|&v| v > config.cellprob_threshold) {
        let mut ys: Vec<u32> = Vec::new();
        let mut xs: Vec<u32> = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                if cellprob[r * cols + c] > config.cellprob_threshold {
                    ys.push(r as u32);
                    xs.push(c as u32);
                }
            }
        }
        // follow_flows(interp): dynamics field is dP * (cellprob > thr) / 5
        if std::env::var("CP_ANYWHERE_CELLPOSE_DEBUG").is_ok() {
            eprintln!("cellpose debug: n cell pixels = {}", ys.len());
        }
        let mut scaled = vec![0.0f32; 2 * rows * cols];
        for ch in 0..2 {
            for index in 0..rows * cols {
                scaled[ch * rows * cols + index] = d_p[ch * rows * cols + index]
                    * f32::from(u8::from(cellprob[index] > config.cellprob_threshold))
                    / 5.0;
            }
        }
        let mut py: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
        let mut px: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        for _ in 0..niter {
            let d_y = bilinear_channel(&scaled, rows, cols, 0, &py, &px);
            let d_x = bilinear_channel(&scaled, rows, cols, 1, &py, &px);
            for i in 0..ys.len() {
                py[i] = (py[i] + d_y[i]).clamp(0.0, rows as f32 - 1.0);
                px[i] = (px[i] + d_x[i]).clamp(0.0, cols as f32 - 1.0);
            }
        }
        let pt_y: Vec<i64> = py.iter().map(|&v| v as i64).collect();
        let pt_x: Vec<i64> = px.iter().map(|&v| v as i64).collect();
        labels = get_masks(
            &pt_y,
            &pt_x,
            &ys,
            &xs,
            (rows, cols),
            f64::from(config.max_size_fraction),
        );
        if std::env::var("CP_ANYWHERE_CELLPOSE_DEBUG").is_ok() {
            eprintln!(
                "cellpose debug: get_masks labels = {}",
                labels.iter().copied().max().unwrap_or(0)
            );
        }
        if labels.iter().any(|&m| m > 0) {
            if let Some(threshold) = config.flow_threshold {
                if threshold > 0.0 {
                    remove_bad_flow_masks(&mut labels, &d_p, rows, cols, f64::from(threshold));
                }
            }
        }
        if std::env::var("CP_ANYWHERE_CELLPOSE_DEBUG").is_ok() {
            eprintln!(
                "cellpose debug: post-flow-qc labels = {}",
                labels.iter().copied().max().unwrap_or(0)
            );
            let mut sizes: Vec<(u32, u64)> = {
                let mut map: std::collections::BTreeMap<u32, u64> =
                    std::collections::BTreeMap::new();
                for &value in labels.iter() {
                    if value != 0 {
                        *map.entry(value).or_insert(0) += 1;
                    }
                }
                map.into_iter().collect()
            };
            sizes.sort();
            eprintln!("cellpose debug: post-qc label sizes = {sizes:?}");
        }
        fill_holes_and_remove_small_masks(&mut labels, rows, cols, config.min_size);
    }
    let object_count = labels.iter().copied().max().unwrap_or(0);
    Ok(CellposeResult {
        labels,
        object_count,
        rows,
        cols,
    })
}
