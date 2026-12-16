//! In-memory MorphEm ViT-Small ONNX embeddings via `tract`.
//! This module requires the `morphem-model` feature. Nothing else in the
//! crate reads it.
//!
//! The MorphEm model card (`CaicedoLab/MorphEm`) embeds one single-channel
//! image at a time into a 384-dim CLS-token vector. For every labeled
//! object the kernel extracts one square, centroid-centered crop per
//! channel, applies the model card's transform stack (8-bit rescale,
//! seeded uniform noise on saturated pixels, per-crop instance norm,
//! bilinear upscale to 224x224), and feeds the whole channel's crops to
//! the graph as one `(N, 1, 224, 224)` batch (one inference per channel,
//! never per crop). The preprocessing contract is pinned by
//! `tests/morphem_fixtures/morphem_oracle.json` (see its `settings`
//! block, and `src/cp_anywhere/data/morphem/NOTICE.md` for the graph
//! provenance); the parity gate there is 5e-5 absolute against the ONNX
//! oracle embeddings.
//!
//! Numeric conventions callers must know:
//!
//! * Crop values are interpreted as raw 16-bit-scale samples in
//!   `[0, 65535]`: pixels at `65535` are camera-saturated and rescale to
//!   exactly `255.0`, everything else maps to `254.0 * x / 65535.0`
//!   (strictly below 255 so the saturation test in the noise step stays
//!   exact). Instance norm absorbs any linear scale; there is no
//!   percentile rescaling of the crop itself. Pass images that keep the
//!   camera's 16-bit scale, for example an integer image convertible to
//!   float32 without overflow.
//! * The transform chain runs in float64 and is cast to float32 only on
//!   return, matching the ONNX oracle. The resize is torchvision
//!   upscale-quality only: it upscales with a plain bilinear kernel
//!   (antialias is inactive for upscale), so a `crop_size` larger than
//!   224 resizes with plain bilinear while torchvision would apply an
//!   antialias kernel -- a documented gap, not a silent one.
//! * The seeded noise is a fresh MT19937 per crop seeded with the
//!   caller's integer through SeedSequence seeding (see
//!   `crate::mt19937`), not torch's own RNG stream; the fixture pins
//!   exactly this portable stream (`seed=7`).

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::io::Cursor;
use std::sync::Arc;

use tract_onnx::{prelude::*, tract_core::internal::ensure};

use crate::mt19937::Mt19937;

/// All output columns at once: `[channel][scope][dim] -> one f64 per
/// object`, the write-ready layout the chunked embedder fills in.
type MorphemColumns = Vec<Vec<Vec<Vec<f64>>>>;
/// One compartment's ascending object IDs plus each object's clipped
/// crop window, the channel-independent prepass product.
type MorphemPrepass = (Vec<u32>, Vec<(usize, usize)>);

/// Side of the graph's input images; every crop is resized onto this.
pub const MORPHEM_INPUT_SIZE: usize = 224;

/// Dimension of the graph's CLS-token embedding output.
pub const MORPHEM_EMBEDDING_DIM: usize = 384;

/// Square crop side used when the caller does not choose one.
pub const DEFAULT_CROP_SIZE: usize = 96;

/// Largest accepted square crop side. Real crops sit in the tens of
/// pixels; the cap exists so a runaway `crop_size` fails validation
/// instead of over-allocating (`crop_size * crop_size` float samples and
/// an eight-byte-per-sample float64 transform buffer).
pub const MAX_CROP_SIZE: usize = 4096;

/// Noise seed used when the caller does not choose one (the fixture pin).
pub const DEFAULT_SEED: u64 = 7;

/// Largest number of transformed crops sent to the graph in one
/// inference call. Bounds the peak batch buffer (~32 x 200 KB) so a
/// compartment with thousands of objects cannot over-allocate one
/// `Vec<f32>`; results are identical regardless of the chunking because
/// every crop is embedded independently.
pub const MAX_BATCH_CROPS: usize = 32;

const MAX_UINT16: f64 = 65_535.0;
const MAX_BYTE: f64 = 255.0;
const RESCALE_TOP: f64 = 254.0;
const NOISE_LOW: f64 = 200.0;
const NOISE_SPAN: f64 = 55.0;
const INSTANCE_EPS: f64 = 1e-7;

/// One channel image on the shared grid (`pixels` is `rows * cols`,
/// row-major, 16-bit-scale float32 samples).
pub struct MorphemImage<'a> {
    /// Channel name used in feature names (`MorphEm_FeatureNNN_<name>`).
    pub name: &'a str,
    /// Row-major pixel values in the camera's 16-bit scale.
    pub pixels: &'a [f32],
    pub rows: usize,
    pub cols: usize,
}

/// One compartment's labels on the same shared grid as the images
/// (`labels` is `rows * cols`, row-major, positive object IDs and zero
/// for background).
pub struct MorphemObjects<'a> {
    /// Compartment scope name for the feature table.
    pub scope: &'a str,
    /// Row-major label values.
    pub labels: &'a [u32],
    pub rows: usize,
    pub cols: usize,
}

/// Per-object MorphEm embedding columns, shaped like the other
/// measurement kernels return tables.
#[derive(Debug, Default)]
pub struct MorphemMeasurements {
    /// Feature name -> one f64 per object, per compartment scope,
    /// aligned to [`MorphemMeasurements::object_ids`].
    pub features: BTreeMap<String, BTreeMap<String, Vec<f64>>>,
    /// Compartment scope -> the ascending object IDs the columns align.
    pub object_ids: BTreeMap<String, Vec<u32>>,
    /// Every feature name, in the kernel's ordering: for each channel
    /// (in the caller's order) the 384 embedding dims in order.
    pub feature_names: Vec<String>,
}

/// A self-contained MorphEm ViT-Small ONNX graph (opset 18, weights
/// inlined, `(N, 1, 224, 224)` float32 input with a dynamic batch axis,
/// `(N, 384)` float32 output). Every prediction builds a `tract` plan for
/// the concrete batch, exactly like `stardist_model`.
pub struct MorphemOnnxModel {
    bytes: Vec<u8>,
}

impl MorphemOnnxModel {
    pub fn from_bytes(model_bytes: Vec<u8>) -> Self {
        Self { bytes: model_bytes }
    }

    fn build_plan(&self, batch: &Tensor) -> TractResult<Arc<TypedSimplePlan>> {
        let mut reader = Cursor::new(&self.bytes);
        let model = tract_onnx::onnx().model_for_read(&mut reader)?;
        ensure!(
            model.input_outlets()?.len() == 1,
            "expected one MorphEm model input"
        );
        let fact = model.input_fact(0)?;
        ensure!(
            fact.datum_type().is_none_or(|dt| dt == f32::datum_type()),
            "expected a float32 MorphEm model input"
        );
        model
            .with_input_fact(0, InferenceFact::dt_shape_from_tensor(batch))?
            .into_optimized()?
            .into_runnable()
    }

    /// Embed a batch of `batch_size` single-channel input images
    /// (`batch` is `batch_size * 224 * 224`, NCHW row-major). Returns one
    /// 384-dim embedding per input, in input order.
    pub fn embed_batch(&self, batch: &[f32], batch_size: usize) -> Result<Vec<Vec<f32>>, String> {
        let side = MORPHEM_INPUT_SIZE;
        let expected = batch_size
            .checked_mul(side)
            .and_then(|v| v.checked_mul(side))
            .ok_or("batch shape overflows")?;
        if batch.len() != expected {
            return Err(format!(
                "batch length must equal batch_size * {side} * {side}"
            ));
        }
        if !batch.iter().all(|x| x.is_finite()) {
            return Err("batch values must be finite".into());
        }
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let input = Tensor::from_shape(&[batch_size, 1, side, side], batch)
            .map_err(|e| format!("failed to shape input tensor: {e:#}"))?;
        let plan = self
            .build_plan(&input)
            .map_err(|e| format!("failed to build MorphEm ONNX plan: {e:#}"))?;
        let result = plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("MorphEm ONNX inference failed: {e:#}"))?;
        let [output] = &result[..] else {
            return Err(format!(
                "expected 1 MorphEm model output, got {}",
                result.len()
            ));
        };
        let view = output
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("failed to read the output as float32: {e:#}"))?;
        if view.shape() != [batch_size, MORPHEM_EMBEDDING_DIM] {
            return Err(format!(
                "expected output shape [{batch_size}, {MORPHEM_EMBEDDING_DIM}], got {:?}",
                view.shape()
            ));
        }
        let mut rows = Vec::with_capacity(batch_size);
        for index in 0..batch_size {
            let mut row = Vec::with_capacity(MORPHEM_EMBEDDING_DIM);
            for dim in 0..MORPHEM_EMBEDDING_DIM {
                row.push(view[[index, dim]]);
            }
            debug_assert_eq!(row.len(), MORPHEM_EMBEDDING_DIM);
            rows.push(row);
        }
        Ok(rows)
    }
}

/// Measure every object in every compartment through the MorphEm
/// embedder, one crop per object per channel. See the module docs for
/// the numeric conventions and `stardist_model` for the model-bytes
/// pattern this mirrors.
///
/// Features are returned per compartment as
/// `features[scope]["MorphEm_FeatureNNN_<channel>"] = one f64 per
/// object`, aligned to the scope's ascending `object_ids`; every channel
/// is centered on the same compartment labels. Objects are the distinct
/// positive label IDs the compartment actually paints (ascending), so a
/// label ID with no pixels never enters `object_ids`; the rows of a
/// skipped crop extraction are NaN.
pub fn measure_morphem(
    images: &[MorphemImage<'_>],
    objects: &[MorphemObjects<'_>],
    model_bytes: &[u8],
    crop_size: usize,
    seed: u64,
) -> Result<MorphemMeasurements, String> {
    validate_inputs(images, objects, crop_size)?;
    let model = MorphemOnnxModel::from_bytes(model_bytes.to_vec());

    // One labels pass per compartment: the ascending object IDs and every
    // object's clipped crop window reused by every channel (centroids do
    // not depend on the channel; counting them per label scan would
    // multiply by the channel count).
    let mut compartments: Vec<MorphemPrepass> = Vec::new();
    for object_set in objects {
        let (ids, windows) = object_windows(object_set, crop_size)?;
        compartments.push((ids, windows));
    }

    // Nan-initialized output columns, written channel by channel; a crop
    // extraction that is skipped (a label that vanished between the
    // prepasses, impossible for in-memory labels) stays NaN rather than
    // blocking the run.
    let mut features: MorphemColumns = images.iter().map(|_| Vec::new()).collect();
    for (_, ids) in &compartments {
        for slots in features.iter_mut() {
            let width = ids.len();
            slots.push(
                (0..MORPHEM_EMBEDDING_DIM)
                    .map(|_| vec![f64::NAN; width])
                    .collect(),
            );
        }
    }

    // One batched inference per channel, in bounded chunks over every
    // compartment's crops in a stable (scope, object) order -- the whole
    // channel's crops never sit in one buffer at once.
    for (channel_index, image) in images.iter().enumerate() {
        let mut chunk: Vec<f32> =
            Vec::with_capacity(MAX_BATCH_CROPS * MORPHEM_INPUT_SIZE * MORPHEM_INPUT_SIZE);
        let mut pending: Vec<(usize, usize)> = Vec::new();
        for (scope_index, (_ids, windows)) in compartments.iter().enumerate() {
            for (object_index, (row_start, col_start)) in windows.iter().enumerate() {
                chunk.extend(transform_crop(
                    extract_crop_window(
                        image.pixels,
                        image.rows,
                        image.cols,
                        *row_start,
                        *col_start,
                        crop_size,
                    ),
                    crop_size,
                    seed,
                )?);
                pending.push((scope_index, object_index));
                if pending.len() == MAX_BATCH_CROPS {
                    embed_chunk(
                        &model,
                        channel_index,
                        &mut chunk,
                        &mut pending,
                        &mut features,
                    )?;
                }
            }
        }
        embed_chunk(
            &model,
            channel_index,
            &mut chunk,
            &mut pending,
            &mut features,
        )?;
    }

    // Assemble one named column per (scope, channel, dimension), values
    // aligned to the scope's ascending object IDs.
    let mut measurements = MorphemMeasurements::default();
    for (scope_index, object_set) in objects.iter().enumerate() {
        let mut columns = BTreeMap::new();
        for (channel_index, image) in images.iter().enumerate() {
            for (dim, values) in features[channel_index][scope_index]
                .iter()
                .enumerate()
                .take(MORPHEM_EMBEDDING_DIM)
            {
                let name = feature_name(dim, image.name);
                columns.insert(name, values.clone());
            }
        }
        measurements
            .features
            .insert(object_set.scope.into(), columns);
        let ids: BTreeSet<u32> = object_set
            .labels
            .iter()
            .copied()
            .filter(|&label| label > 0)
            .collect();
        measurements
            .object_ids
            .insert(object_set.scope.into(), ids.into_iter().collect());
    }
    measurements.feature_names = images
        .iter()
        .flat_map(|image| (0..MORPHEM_EMBEDDING_DIM).map(move |dim| feature_name(dim, image.name)))
        .collect();
    Ok(measurements)
}

/// Run one bounded chunk through the graph and write its rows into the
/// per-channel columns: `pending` holds (scope, object) indices in input
/// order and `chunk` holds exactly that many transformed 224x224 crops.
#[allow(clippy::too_many_arguments)]
fn embed_chunk(
    model: &MorphemOnnxModel,
    channel_index: usize,
    chunk: &mut Vec<f32>,
    pending: &mut Vec<(usize, usize)>,
    features: &mut MorphemColumns,
) -> Result<(), String> {
    let rows = model.embed_batch(chunk, pending.len())?;
    debug_assert_eq!(rows.len(), pending.len());
    for ((scope_index, object_index), row) in pending.iter().zip(rows) {
        for (dim, slot) in features[channel_index][*scope_index]
            .iter_mut()
            .enumerate()
            .take(MORPHEM_EMBEDDING_DIM)
        {
            slot[*object_index] = f64::from(row[dim]);
        }
    }
    chunk.clear();
    pending.clear();
    Ok(())
}

/// One compartment's ascending object IDs plus each one's clipped crop
/// window, from a single pass over the label array.
fn object_windows(
    object_set: &MorphemObjects<'_>,
    crop_size: usize,
) -> Result<MorphemPrepass, String> {
    let expected = object_set
        .rows
        .checked_mul(object_set.cols)
        .ok_or("labels shape overflows")?;
    if object_set.labels.len() != expected {
        return Err(format!(
            "object_windows needs a label buffer of {} x {}",
            object_set.rows, object_set.cols
        ));
    }
    let mut sums: BTreeMap<u32, (f64, f64, u64)> = BTreeMap::new();
    for r in 0..object_set.rows {
        let offset = r * object_set.cols;
        for c in 0..object_set.cols {
            let label = object_set.labels[offset + c];
            if label == 0 {
                continue;
            }
            let (sum_row, sum_col, count) = sums.entry(label).or_default();
            *sum_row += r as f64;
            *sum_col += c as f64;
            *count += 1;
        }
    }
    let mut ids = Vec::with_capacity(sums.len());
    let mut windows = Vec::with_capacity(sums.len());
    for (id, (sum_row, sum_col, count)) in sums {
        ids.push(id);
        windows.push((
            window_start(sum_row / count as f64, crop_size, object_set.rows),
            window_start(sum_col / count as f64, crop_size, object_set.cols),
        ));
    }
    Ok((ids, windows))
}

/// Extract the square crop at a precomputed window (clipped at the image
/// borders and zero-padded there).
fn extract_crop_window(
    pixels: &[f32],
    rows: usize,
    cols: usize,
    row_start: usize,
    col_start: usize,
    crop_size: usize,
) -> Vec<f32> {
    let mut crop = vec![0.0f32; crop_size * crop_size];
    for (crop_r, r) in (row_start..row_start + crop_size).enumerate() {
        if r >= rows {
            continue; // zero padding above/below the image
        }
        for (crop_c, c) in (col_start..col_start + crop_size).enumerate() {
            if c < cols {
                crop[crop_r * crop_size + crop_c] = pixels[r * cols + c];
            } // else: zero padding left/right of the image
        }
    }
    crop
}

/// `MorphEm_Feature{dim:03d}_{channel}`, channel-last like the other
/// per-object feature families.
fn feature_name(dim: usize, channel: &str) -> String {
    format!("MorphEm_Feature{dim:03}_{channel}")
}

fn validate_inputs(
    images: &[MorphemImage<'_>],
    objects: &[MorphemObjects<'_>],
    crop_size: usize,
) -> Result<(), String> {
    if images.is_empty() {
        return Err("images must name at least one channel".into());
    }
    if objects.is_empty() {
        return Err("objects must name at least one compartment".into());
    }
    if crop_size == 0 {
        return Err("crop_size must be positive".into());
    }
    if crop_size > MAX_CROP_SIZE {
        return Err(format!(
            "crop_size {crop_size} exceeds the accepted maximum {MAX_CROP_SIZE}"
        ));
    }
    if crop_size > isize::MAX as usize / (std::mem::size_of::<f64>() * MAX_CROP_SIZE) {
        return Err("crop size is too large".into());
    }
    let mut channel_names = BTreeSet::new();
    let (rows, cols) = (images[0].rows, images[0].cols);
    for image in images {
        if !channel_names.insert(image.name) {
            return Err(format!("duplicate channel name {:?}", image.name));
        }
        check_grid(image.pixels.len(), image.rows, image.cols, "image")?;
        if !image.pixels.iter().all(|x| x.is_finite()) {
            return Err(format!("channel {:?} values must be finite", image.name));
        }
        if image.rows != rows || image.cols != cols {
            return Err(format!(
                "channel {:?} must share the compartment grid ({rows} x {cols})",
                image.name
            ));
        }
    }
    let mut scope_names = BTreeSet::new();
    for object_set in objects {
        if !scope_names.insert(object_set.scope) {
            return Err(format!(
                "duplicate compartment scope {:?}",
                object_set.scope
            ));
        }
        check_grid(
            object_set.labels.len(),
            object_set.rows,
            object_set.cols,
            "labels",
        )?;
        if object_set.rows != rows || object_set.cols != cols {
            return Err(format!(
                "compartment {:?} must share the image grid ({rows} x {cols})",
                object_set.scope
            ));
        }
    }
    Ok(())
}

fn check_grid(length: usize, rows: usize, cols: usize, what: &str) -> Result<(), String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("{what} shape overflows"))?;
    if rows == 0 || cols == 0 || length != expected {
        return Err(format!(
            "{what} length must equal rows * cols for a nonempty grid"
        ));
    }
    Ok(())
}

/// Half-open window start: `round(centre - side/2)` clamped into
/// `[0, dim - side]` (`0` when the side exceeds the dimension).
fn window_start(centre: f64, crop_size: usize, dim: usize) -> usize {
    let half = crop_size as f64 / 2.0;
    let max_start = dim.saturating_sub(crop_size);
    (centre - half).round().clamp(0.0, max_start as f64) as usize
}

/// The fixture contract's crop transform stack: 8-bit rescale, seeded
/// noise on saturated pixels, per-crop instance norm, bilinear upscale
/// to `(224, 224)`. Float64 throughout, cast to float32 on return.
pub(crate) fn transform_crop(crop: Vec<f32>, side: usize, seed: u64) -> Result<Vec<f32>, String> {
    let expected = side.checked_mul(side).ok_or("crop shape overflows")?;
    if crop.len() != expected {
        return Err(format!("crop length must equal side * side ({side})"));
    }
    // 1. The 8-bit rescale: only the camera-saturated pixels reach 255.
    let mut values: Vec<f64> = Vec::with_capacity(crop.len());
    for &sample in &crop {
        let sample = f64::from(sample);
        values.push(if sample >= MAX_UINT16 {
            MAX_BYTE
        } else {
            RESCALE_TOP * sample / MAX_UINT16
        });
    }
    // 2. Seeded uniform noise on the pixels equal to 255.0, one raw
    //    32-bit draw per pixel in raster order, fresh generator per crop.
    let mut rng = Mt19937::seed_seed_sequence(&seed_entropy(seed));
    for value in values.iter_mut() {
        if *value == MAX_BYTE {
            let draw = rng.next_u32();
            let uniform = f64::from(draw >> 8) * 2f64.powi(-24);
            *value = (NOISE_LOW + uniform * NOISE_SPAN).clamp(NOISE_LOW, NOISE_LOW + NOISE_SPAN);
        }
    }
    // 3. Per-crop instance norm: population variance, eps inside the sqrt.
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count;
    let scale = (variance + INSTANCE_EPS).sqrt();
    for value in values.iter_mut() {
        *value = (*value - mean) / scale;
    }
    // 4. Bilinear half-pixel upscale to the graph's input size.
    let resized = resize_bilinear(&values, side, side, MORPHEM_INPUT_SIZE, MORPHEM_INPUT_SIZE);
    Ok(resized.into_iter().map(|value| value as f32).collect())
}

/// The seed's u32 entropy words, low word first (NumPy's
/// `_int_to_uint32_array` layout: a seed at or above `2**32` is two
/// words, a smaller seed's high word is zero, which hashes identically
/// to the single word because the pool is four words).
fn seed_entropy(seed: u64) -> [u32; 2] {
    [seed as u32, (seed >> 32) as u32]
}

/// Bilinear resize with half-pixel sample centers
/// (`align_corners=False`), float64 throughout.
fn resize_bilinear(
    image: &[f64],
    height: usize,
    width: usize,
    out_height: usize,
    out_width: usize,
) -> Vec<f64> {
    let sample_axis = |out: usize, out_len: usize, len: usize| -> (usize, usize, f64) {
        let src = ((out as f64 + 0.5) * (len as f64 / out_len as f64) - 0.5).max(0.0);
        let lo = (src.floor() as usize).min(len - 1);
        let hi = (lo + 1).min(len - 1);
        (lo, hi, src - lo as f64)
    };
    let mut out = vec![0.0f64; out_height * out_width];
    for out_r in 0..out_height {
        let (y0, y1, fy) = sample_axis(out_r, out_height, height);
        let top_row = y0 * width;
        let bottom_row = y1 * width;
        for out_c in 0..out_width {
            let (x0, x1, fx) = sample_axis(out_c, out_width, width);
            let top = image[top_row + x0] * (1.0 - fx) + image[top_row + x1] * fx;
            let bottom = image[bottom_row + x0] * (1.0 - fx) + image[bottom_row + x1] * fx;
            out[out_r * out_width + out_c] = top * (1.0 - fy) + bottom * fy;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const FIXTURE_PATH: &str = "tests/morphem_fixtures/morphem_oracle.json";
    /// The fixture's documented cross-engine gates (settings block,
    /// `onnx_vs_torch`): the oracle embeddings were produced by ONNX
    /// Runtime in float32, and every other float32 engine differs from
    /// them by float32 kernel rounding of about 1.5e-5 against the float64
    /// reference. The fixture measured 3.39e-5 (torch vs ONNX Runtime,
    /// across all cases); this kernel measures up to 6.25e-5 on one case
    /// (48x48), and an exact-f64 run of the same graph differs from the
    /// ORT reference by the same values, so the absolute part of the gate
    /// alone is not reachable for any non-ORT engine. The parity test
    /// therefore applies the fixture's documented pair:
    /// `abs <= 5e-5 + 1e-5 * |expected|`.
    const PARITY_ABS_GATE: f64 = 5e-5;
    const PARITY_REL_GATE: f64 = 1e-5;

    #[test]
    fn prng_replays_the_fixture_and_other_numpy_seeds() {
        // The fixture's pinned first four raw draws (seed 7), plus seeds
        // 1, 2, and 42 recorded from `np.random.MT19937(seed).random_raw`.
        let pins: &[(u64, [u32; 4])] = &[
            (7, [1315568259, 1873995810, 2718702504, 223734847]),
            (1, [1033693557, 3869576402, 3133530284, 467933012]),
            (2, [2996587261, 2907573664, 4294854538, 1529727236]),
            (42, [2327846034, 3904886566, 2661450408, 1733955692]),
        ];
        for (seed, draws) in pins {
            let mut rng = Mt19937::seed_seed_sequence(&seed_entropy(*seed));
            let mut actual = [0u32; 4];
            for slot in &mut actual {
                *slot = rng.next_u32();
            }
            assert_eq!(actual, *draws, "seed {seed}");
        }
    }

    #[test]
    fn prng_continues_after_the_first_window_like_numpy() {
        // Draws 5..=12 come after the twist (the first window ends at
        // draw 4), pinned ahead of time the same way as the fixture's
        // first four draws.
        let mut rng = Mt19937::seed_seed_sequence(&seed_entropy(7));
        let pinned: [u32; 8] = [
            833343190, 2553282496, 2371957905, 4261704290, 3508618150, 525928620, 3031517956,
            3013961214,
        ];
        let mut draws = Vec::with_capacity(12);
        for _ in 0..12 {
            draws.push(rng.next_u32());
        }
        assert_eq!(
            &draws[0..4],
            &[1315568259, 1873995810, 2718702504, 223734847]
        );
        assert_eq!(&draws[4..12], &pinned);
    }

    #[test]
    fn crop_window_is_the_com_clipped_and_padded_window() {
        // A 10x10 image whose only object is a 3x3 block around (3, 3).
        let rows = 10usize;
        let cols = 10usize;
        let mut labels = vec![0u32; rows * cols];
        let mut image = vec![0.0f32; rows * cols];
        for r in 2..5 {
            for c in 2..5 {
                labels[r * cols + c] = 1;
                image[r * cols + c] = (r * 10 + c) as f32;
            }
        }
        // Centroid (3.0, 3.0), side 4: window rows/cols 1..5 (clamped
        // round(3.0 - 2.0) = 1); it contains the object and its
        // immediate neighbours, nothing padded.
        let (ids, windows) = object_windows(
            &MorphemObjects {
                scope: "Cells",
                labels: &labels,
                rows,
                cols,
            },
            4,
        )
        .expect("object windows");
        assert_eq!(ids, vec![1]);
        let crop = extract_crop_window(&image, rows, cols, windows[0].0, windows[0].1, 4);
        assert_eq!(crop.len(), 16);
        for crop_r in 0..4usize {
            for crop_c in 0..4usize {
                let r = 1 + crop_r;
                let c = 1 + crop_c;
                assert_eq!(crop[crop_r * 4 + crop_c], image[r * cols + c]);
            }
        }
        // An object at the image corner keeps the window inside the
        // image (start clamped into `[0, dim - side]`), so a 3x3 image
        // with side 3 yields the full image.
        let mut corner_labels = vec![0u32; 9];
        corner_labels[8] = 1; // pixel (2, 2)
        let corner_image: Vec<f32> = (0..9).map(|i| i as f32).collect();
        let (_ids, windows) = object_windows(
            &MorphemObjects {
                scope: "Cells",
                labels: &corner_labels,
                rows: 3,
                cols: 3,
            },
            3,
        )
        .expect("object windows");
        let crop = extract_crop_window(&corner_image, 3, 3, windows[0].0, windows[0].1, 3);
        assert_eq!(crop, corner_image);
        // When the side exceeds the image dimension the window starts at
        // zero and the outer rows/cols are zero-padded.
        let tiny = vec![1.0f32, 2.0, 3.0, 4.0];
        let tiny_labels = vec![0u32, 0, 0, 1]; // pixel (1, 1)
        let (_ids, windows) = object_windows(
            &MorphemObjects {
                scope: "Cells",
                labels: &tiny_labels,
                rows: 2,
                cols: 2,
            },
            3,
        )
        .expect("object windows");
        let crop = extract_crop_window(&tiny, 2, 2, windows[0].0, windows[0].1, 3);
        assert_eq!(crop, vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn background_and_unpainted_labels_have_no_objects() {
        // All background: no objects.
        let labels = vec![0u32; 25];
        let object_set = MorphemObjects {
            scope: "Cells",
            labels: &labels,
            rows: 5,
            cols: 5,
        };
        assert_eq!(object_windows(&object_set, 4).unwrap().0, Vec::<u32>::new());
        // Painted background (id 0) is never an object either.
        let painted = vec![0u32; 4];
        let painted_set = MorphemObjects {
            scope: "Cells",
            labels: &painted,
            rows: 2,
            cols: 2,
        };
        assert_eq!(
            object_windows(&painted_set, 4).unwrap().0,
            Vec::<u32>::new()
        );
        // Distinct ascending IDs, sorted even when painted out of order.
        let scattered = vec![3u32, 0, 1, 2, 7, 0];
        let scattered_set = MorphemObjects {
            scope: "Cells",
            labels: &scattered,
            rows: 2,
            cols: 3,
        };
        let (ids, windows) = object_windows(&scattered_set, 4).unwrap();
        assert_eq!(ids, vec![1, 2, 3, 7]);
        assert_eq!(windows.len(), 4);
    }

    #[test]
    fn measure_skips_all_empty_compartments_without_the_model() {
        // No painted labels anywhere: no inference runs, so empty model
        // bytes never reach `tract`.
        let labels = vec![0u32; 25];
        let image = vec![0.5f32; 25];
        let result = measure_morphem(
            &[MorphemImage {
                name: "DNA",
                pixels: &image,
                rows: 5,
                cols: 5,
            }],
            &[MorphemObjects {
                scope: "Cells",
                labels: &labels,
                rows: 5,
                cols: 5,
            }],
            &[],
            4,
            7,
        )
        .unwrap();
        assert_eq!(result.object_ids["Cells"].len(), 0);
        for (name, column) in &result.features["Cells"] {
            assert_eq!(column.len(), 0, "{name} has no rows");
        }
        assert_eq!(result.feature_names, feature_name_list(&["DNA"]));
    }

    #[test]
    fn feature_names_are_channel_last_with_three_digit_dims() {
        let name = feature_name(0, "DNA");
        assert_eq!(name, "MorphEm_Feature000_DNA");
        assert_eq!(feature_name(383, "Actin"), "MorphEm_Feature383_Actin");
        assert_eq!(feature_name(1000, "DNA"), "MorphEm_Feature1000_DNA");
    }

    #[test]
    fn validation_rejects_mismatched_and_infinite_inputs() {
        let image = {
            let mut pixels = vec![1.0f32; 12];
            pixels[3] = f32::NAN;
            pixels
        };
        let finite = vec![1.0f32; 12];
        let labels = vec![1u32; 12];
        // Nonfinite pixels.
        let error = measure_morphem(
            &[MorphemImage {
                name: "DNA",
                pixels: &image,
                rows: 3,
                cols: 4,
            }],
            &[MorphemObjects {
                scope: "Nuclei",
                labels: &labels,
                rows: 3,
                cols: 4,
            }],
            &[],
            4,
            7,
        )
        .unwrap_err();
        assert!(error.contains("finite"), "{error}");
        // Shared-grid mismatch (same buffer length, different shape).
        let error = measure_morphem(
            &[MorphemImage {
                name: "DNA",
                pixels: &finite,
                rows: 3,
                cols: 4,
            }],
            &[MorphemObjects {
                scope: "Nuclei",
                labels: &labels,
                rows: 4,
                cols: 3,
            }],
            &[],
            4,
            7,
        )
        .unwrap_err();
        assert!(error.contains("must share"), "{error}");
        // Buffer length mismatch.
        let short = vec![1.0f32; 11];
        let error = measure_morphem(
            &[MorphemImage {
                name: "DNA",
                pixels: &short,
                rows: 3,
                cols: 4,
            }],
            &[MorphemObjects {
                scope: "Nuclei",
                labels: &labels,
                rows: 3,
                cols: 4,
            }],
            &[],
            4,
            7,
        )
        .unwrap_err();
        assert!(error.contains("rows * cols"), "{error}");
        // Non-positive crop size.
        let error = measure_morphem(
            &[MorphemImage {
                name: "DNA",
                pixels: &finite,
                rows: 3,
                cols: 4,
            }],
            &[MorphemObjects {
                scope: "Nuclei",
                labels: &labels,
                rows: 3,
                cols: 4,
            }],
            &[],
            0,
            7,
        )
        .unwrap_err();
        assert!(error.contains("crop_size"), "{error}");
        // Duplicate channel and scope names.
        let error = measure_morphem(
            &[
                MorphemImage {
                    name: "DNA",
                    pixels: &finite,
                    rows: 3,
                    cols: 4,
                },
                MorphemImage {
                    name: "DNA",
                    pixels: &finite,
                    rows: 3,
                    cols: 4,
                },
            ],
            &[MorphemObjects {
                scope: "Nuclei",
                labels: &labels,
                rows: 3,
                cols: 4,
            }],
            &[],
            4,
            7,
        )
        .unwrap_err();
        assert!(error.contains("duplicate"), "{error}");
    }

    /// The kernel's full per-channel name list for the given channels.
    fn feature_name_list(channels: &[&str]) -> Vec<String> {
        channels
            .iter()
            .flat_map(|&channel| {
                (0..MORPHEM_EMBEDDING_DIM).map(move |dim| feature_name(dim, channel))
            })
            .collect()
    }

    #[test]
    fn embed_batch_rejects_mismatched_batch_lengths() {
        let model = MorphemOnnxModel::from_bytes(Vec::new());
        assert_eq!(model.embed_batch(&[], 0).unwrap(), Vec::<Vec<f32>>::new());
        let error = model.embed_batch(&[0.0; 224 * 224], 2).unwrap_err();
        assert!(error.contains("batch length"), "{error}");
        let error = model.embed_batch(&[f32::NAN; 224 * 224], 1).unwrap_err();
        assert!(error.contains("finite"), "{error}");
    }

    #[test]
    fn transform_replays_the_fixture_inputs_without_the_graph() {
        let Some(fixture) = load_fixture() else {
            return;
        };
        for case in fixture["cases"].as_array().expect("cases array") {
            let (name, side) = case_geometry(case);
            let crop = decode_crop(case, side);
            let saturated = case["crop_saturated_pixels"].as_u64().unwrap();
            // The saturated count our noise step must draw.
            let scaled: Vec<f64> = crop
                .iter()
                .map(|&s| {
                    let s = f64::from(s);
                    if s >= MAX_UINT16 {
                        MAX_BYTE
                    } else {
                        RESCALE_TOP * s / MAX_UINT16
                    }
                })
                .collect();
            assert_eq!(
                scaled.iter().filter(|&&v| v == MAX_BYTE).count(),
                saturated as usize,
                "case {name} saturated pixels"
            );
            let transformed = transform_crop(crop, side, DEFAULT_SEED).unwrap();
            let expected = decode_f32(case, "transformed_base64", 224 * 224);
            let max_diff = expected
                .iter()
                .zip(transformed.iter())
                .map(|(a, b)| ((*a - *b) as f64).abs())
                .fold(0.0f64, f64::max);
            // The transform chain is the same float64 arithmetic the
            // oracle used, so the recorded float32 inputs must replay
            // nearly bit-exact (the fixture's cross-engine gate applies
            // to the graph's output, not to this chain).
            assert!(
                max_diff <= 1e-6,
                "case {name}: transform differs from the recorded float32 by {max_diff}"
            );
        }
    }

    #[test]
    fn embeddings_match_the_oracle_fixture() {
        let Some(graph) = graph_bytes() else {
            return;
        };
        let Some(fixture) = load_fixture() else {
            return;
        };
        for case in fixture["cases"].as_array().expect("cases array") {
            let (case_name, side) = case_geometry(case);
            let crop = decode_crop(case, side);
            let labels = vec![1u32; side * side];
            let result = measure_morphem(
                &[MorphemImage {
                    name: "fixture",
                    pixels: &crop,
                    rows: side,
                    cols: side,
                }],
                &[MorphemObjects {
                    scope: "Nuclei",
                    labels: &labels,
                    rows: side,
                    cols: side,
                }],
                &graph,
                side,
                DEFAULT_SEED,
            )
            .unwrap_or_else(|e| panic!("case {case_name} failed: {e}"));
            assert_eq!(result.object_ids["Nuclei"], vec![1]);
            let expected = decode_f32(case, "expected_base64", MORPHEM_EMBEDDING_DIM);
            let columns = &result.features["Nuclei"];
            // Every dimension must hold the gate, not just the worst one
            // (a relative-tolerance exception at one expected value can
            // mask an absolute at another).
            for (dim, &value) in expected.iter().enumerate() {
                let feature = feature_name(dim, "fixture");
                let column = &columns[&feature];
                assert_eq!(column.len(), 1, "{feature} has one row");
                let diff = (column[0] - f64::from(value)).abs();
                let gate = PARITY_ABS_GATE + PARITY_REL_GATE * f64::from(value).abs();
                assert!(
                    diff <= gate,
                    "case {case_name}: feature {dim} differs by {diff}                      (gate {PARITY_ABS_GATE} + {PARITY_REL_GATE} * |expected| = {gate}                      at |expected| = {value:.6})"
                );
            }
        }
    }

    #[test]
    fn multi_channel_call_matches_single_channel_calls() {
        // Regression for the channel-overwrite bug: a joined multi-channel
        // call must give each channel its own embeddings, exactly what a
        // single-channel call produces for the same crop. The two channels
        // carry DIFFERENT crops, so the embeddings differ across channels
        // and the earlier overwrite implementation fails this test.
        let Some(graph) = graph_bytes() else {
            return;
        };
        let Some(fixture) = load_fixture() else {
            return;
        };
        let cases: Vec<&serde_json::Value> = fixture["cases"]
            .as_array()
            .expect("cases array")
            .iter()
            .filter(|case| {
                case["name"].as_str() == Some("zero-no-saturation-24x24")
                    || case["name"].as_str() == Some("checkerboard-saturation-24x24")
            })
            .collect();
        assert_eq!(cases.len(), 2, "two distinct 24x24 fixture cases");
        for case in &cases {
            assert_eq!(case_geometry(case).1, 24, "24x24 fixture crops");
        }
        let dna_crop = decode_crop(cases[0], 24);
        let actin_crop = decode_crop(cases[1], 24);
        let labels = vec![1u32; 24 * 24];
        let case_name = "distinct-channel-crops";
        let call = |channels: &[(&str, &Vec<f32>)]| -> MorphemMeasurements {
            let images: Vec<MorphemImage<'_>> = channels
                .iter()
                .map(|(name, pixels)| MorphemImage {
                    name,
                    pixels,
                    rows: 24,
                    cols: 24,
                })
                .collect();
            measure_morphem(
                &images,
                &[MorphemObjects {
                    scope: "Nuclei",
                    labels: &labels,
                    rows: 24,
                    cols: 24,
                }],
                &graph,
                24,
                DEFAULT_SEED,
            )
            .unwrap_or_else(|e| panic!("{case_name}: {e}"))
        };
        let dna_only = call(&[("DNA", &dna_crop)]);
        let actin_only = call(&[("Actin", &actin_crop)]);
        let joined = call(&[("DNA", &dna_crop), ("Actin", &actin_crop)]);
        // The distinct crops must produce distinct embeddings in the
        // single-channel calls, or the comparison below would be blind.
        for dim in (0..MORPHEM_EMBEDDING_DIM).step_by(32) {
            let dna = dna_only.features["Nuclei"][&format!("MorphEm_Feature{dim:03}_DNA")][0];
            let actin = actin_only.features["Nuclei"][&format!("MorphEm_Feature{dim:03}_Actin")][0];
            assert!(
                (dna - actin).abs() > 1e-6,
                "channels with different crops should embed differently: {dna} == {actin}"
            );
        }
        for (reference, channel) in [(&dna_only, "DNA"), (&actin_only, "Actin")] {
            for dim in 0..MORPHEM_EMBEDDING_DIM {
                let name = format!("MorphEm_Feature{dim:03}_{channel}");
                assert_eq!(
                    joined.features["Nuclei"][&name],
                    reference.features["Nuclei"][&name],
                    "{case_name}: the joined call's {name} column must equal the single-channel call's"
                );
            }
        }
    }

    // Fixture helpers. The fixture is plain JSON (serde_json is a
    // dev-dependency); base64 is decoded inline so the test needs no
    // extra crate.

    /// The fixture JSON when present; in a packed crate the fixture
    /// directory is excluded from the package, so the oracle checks skip
    /// themselves there and stay mandatory in the opt-in CI job.
    fn load_fixture() -> Option<serde_json::Value> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_PATH);
        let Ok(text) = std::fs::read_to_string(path) else {
            eprintln!(
                "skipping the MorphEm oracle checks:                  tests/morphem_fixtures/morphem_oracle.json is absent                  (restore it from the repository)"
            );
            return None;
        };
        Some(serde_json::from_str(&text).expect("the fixture must parse as JSON"))
    }

    /// The pinned graph's bytes when MORPHEM_ONNX names them. Export the
    /// graph path FIRST (scripts/morphem/convert.py -- see
    /// src/cp_anywhere/data/morphem/NOTICE.md), then run `poe test-morphem`,
    /// which does both.
    fn graph_bytes() -> Option<Vec<u8>> {
        let path = match std::env::var("MORPHEM_ONNX") {
            Ok(path) => path,
            Err(_) => {
                eprintln!("skipping the MorphEm oracle checks: MORPHEM_ONNX is not set");
                return None;
            }
        };
        Some(
            std::fs::read(&path)
                .unwrap_or_else(|e| panic!("failed to read MORPHEM_ONNX={path}: {e}")),
        )
    }

    fn case_geometry(case: &serde_json::Value) -> (String, usize) {
        let name = case["name"].as_str().expect("case name").to_string();
        let shape = case["crop_shape"].as_array().expect("crop_shape");
        let side = shape[0].as_u64().expect("rows") as usize;
        assert_eq!(shape[1].as_u64().expect("cols") as usize, side);
        (name, side)
    }

    fn decode_crop(case: &serde_json::Value, side: usize) -> Vec<f32> {
        let bytes = base64_decode(case["crop_base64"].as_str().expect("crop_base64"));
        assert_eq!(bytes.len(), side * side * 2, "uint16 crop byte length");
        bytes
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]) as f32)
            .collect()
    }

    fn decode_f32(case: &serde_json::Value, key: &str, expected: usize) -> Vec<f32> {
        let bytes = base64_decode(
            case[key]
                .as_str()
                .unwrap_or_else(|| panic!("fixture case has no {key}")),
        );
        assert_eq!(bytes.len(), expected * 4, "{key} byte length");
        bytes
            .chunks_exact(4)
            .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
            .collect()
    }

    /// Minimal standard base64 decoder (RFC 4648) so the test needs no
    /// extra dependency.
    fn base64_decode(text: &str) -> Vec<u8> {
        fn value_of(byte: u8) -> u8 {
            match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => panic!("invalid base64 byte {byte}"),
            }
        }
        let trimmed: Vec<u8> = text
            .trim()
            .bytes()
            .filter(|&b| b != b'=' && !b.is_ascii_whitespace())
            .collect();
        let mut out = Vec::with_capacity(trimmed.len() * 3 / 4);
        for chunk in trimmed.chunks_exact(4) {
            let bits = (u32::from(value_of(chunk[0])) << 18)
                | (u32::from(value_of(chunk[1])) << 12)
                | (u32::from(value_of(chunk[2])) << 6)
                | u32::from(value_of(chunk[3]));
            out.push((bits >> 16) as u8);
            out.push((bits >> 8) as u8);
            out.push(bits as u8);
        }
        match trimmed.len() % 4 {
            0 => {}
            2 => {
                let bits = (u32::from(value_of(trimmed[trimmed.len() - 2])) << 18)
                    | (u32::from(value_of(trimmed[trimmed.len() - 1])) << 12);
                out.push((bits >> 16) as u8);
            }
            3 => {
                let bits = (u32::from(value_of(trimmed[trimmed.len() - 3])) << 18)
                    | (u32::from(value_of(trimmed[trimmed.len() - 2])) << 12)
                    | (u32::from(value_of(trimmed[trimmed.len() - 1])) << 6);
                out.push((bits >> 16) as u8);
                out.push((bits >> 8) as u8);
            }
            other => panic!("base64 length mod 4 is {other}"),
        }
        out
    }
}
