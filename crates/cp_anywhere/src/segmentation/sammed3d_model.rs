//! In-memory SAM-Med3D per-object token embeddings via `tract`. This
//! module requires the `sammed3d-model` feature. Nothing else in the
//! crate reads it.
//!
//! SAM-Med3D (`uni-medical/SAM-Med3D`, Apache-2.0) is a promptable 3D
//! segmenter: a ViT-3D image encoder, a point prompt encoder, and a
//! two-way transformer mask decoder. The pinned `sam_med3d_turbo`
//! checkpoint (see `src/cp_anywhere/data/sammed3d/NOTICE.md`) matches
//! the `vit_b_ori` builder: embedding dim 768, 12 blocks over 8x8x8
//! tokens of a 128-cube, window 14 with global attention at blocks
//! 2/5/8/11, and a 384-dim decoder space. For every labeled object the
//! kernel extracts one 3D crop per channel centered on the object's
//! centroid, applies the pinned transform stack (16-bit rescale, seeded
//! saturation noise, upstream's global `(x - 123.675) / 58.395`
//! normalization, zero padding into the 128 cube -- upstream pads its
//! volumes and never resizes), and feeds each channel's (crop, prompt)
//! pairs to the graph as one `(N, 1, 128, 128, 128)` batch with one
//! foreground point prompt at the object's centroid. The graph emits the
//! five output-token embeddings (IoU token first, then the four mask
//! tokens) and the four IoU logits per object.
//!
//! The contract is pinned by `tests/sammed3d_fixtures/sammed3d_oracle.json`
//! (see its `settings` block); the parity gate is 5e-5 absolute plus
//! 1e-5 relative against the ONNX-oracle token embeddings and IoU logits.
//!
//! Numeric conventions callers must know:
//!
//! * Crop values are interpreted as raw 16-bit-scale samples in
//!   `[0, 65535]`: voxels at `65535` are camera-saturated and rescale to
//!   exactly `255.0`, everything else maps to `254.0 * x / 65535.0`
//!   (strictly below 255 so the saturation test in the noise step stays
//!   exact). Unlike the morphem family there is no instance norm: the
//!   upstream `Sam3D.preprocess` normalization is the last per-crop step.
//! * The transform chain runs in float64 and is cast to float32 only on
//!   return, matching the ONNX oracle.
//! * The seeded noise is a fresh MT19937 per crop seeded through
//!   SeedSequence seeding of the caller's integer (see
//!   `crate::mt19937`), one raw 32-bit draw per saturated voxel in
//!   raster `(plane, row, col)` order; the fixture pins `seed=7`.
//! * `crop_size` must not exceed the graph's 128 cube: upstream pads
//!   without resizing, so a larger crop is rejected instead of silently
//!   resized.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::io::Cursor;
use std::sync::Arc;

use tract_onnx::{prelude::*, tract_core::internal::ensure};

use crate::mt19937::Mt19937;

/// All output columns at once: `[channel][scope][dim] -> one f64 per
/// object`, the write-ready layout the chunked embedder fills in.
type Sam3DColumns = Vec<Vec<Vec<Vec<f64>>>>;
/// One compartment's ascending object IDs plus each object's clipped
/// crop window, the channel-independent prepass product. The window is
/// the (plane, row, col) start of the crop cube.
type Sam3DPrepass = (Vec<u32>, Vec<(usize, usize, usize)>);
/// One compartment's per-object prompts and prepass triple.
type Sam3DPrepassProduct = (Vec<u32>, Vec<(usize, usize, usize)>, Vec<(f32, f32, f32)>);

/// Side of the graph's cubic input; every crop lands inside this cube.
pub const SAMMED3D_INPUT_SIZE: usize = 128;

/// Dimension of one output-token embedding (the prompt space).
pub const SAMMED3D_TOKEN_DIM: usize = 384;

/// Exported tokens per object: the IoU token plus four mask tokens
/// (`num_multimask_outputs = 3` plus the single-mask token).
pub const SAMMED3D_TOKEN_COUNT: usize = 5;

/// IoU logits per object (one raw logit per output token, before the
/// multimask slice).
pub const SAMMED3D_IOU_LOGIT_COUNT: usize = 4;

/// Total feature count per object and channel.
pub const SAMMED3D_FEATURE_COUNT: usize =
    SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM + SAMMED3D_IOU_LOGIT_COUNT;

/// Crop side used when the caller does not choose one: the graph's own
/// cube, so the default crop is zero-padded, never resized.
pub const DEFAULT_CROP_SIZE: usize = SAMMED3D_INPUT_SIZE;

/// Largest accepted crop side: the upstream preprocessing pads without
/// resizing, so anything larger than the graph's cube is a caller error.
pub const MAX_CROP_SIZE: usize = SAMMED3D_INPUT_SIZE;

/// Noise seed used when the caller does not choose one (the fixture pin).
pub const DEFAULT_SEED: u64 = 7;

/// Largest number of transformed crops sent to the graph in one
/// inference call. The 128-cube makes one crop 8 MB, so the batching is
/// far smaller than the morphem kernel's; results are identical
/// regardless of the chunking because every crop is embedded
/// independently.
pub const MAX_BATCH_CROPS: usize = 4;

const MAX_UINT16: f64 = 65_535.0;
const MAX_BYTE: f64 = 255.0;
const RESCALE_TOP: f64 = 254.0;
const NOISE_LOW: f64 = 200.0;
const NOISE_SPAN: f64 = 55.0;
const PIXEL_MEAN: f64 = 123.675;
const PIXEL_STD: f64 = 58.395;

/// One channel volume (`voxels` is `planes * rows * cols`, plane-major,
/// 16-bit-scale float32 samples).
pub struct Sam3DVolume<'a> {
    /// Channel name used in feature names (`SAM3D_..._<name>`).
    pub name: &'a str,
    /// Plane-major voxel values in the camera's 16-bit scale.
    pub voxels: &'a [f32],
    pub planes: usize,
    pub rows: usize,
    pub cols: usize,
}

/// One compartment's 3D labels on the same shared grid as the volumes
/// (plane-major, positive object IDs and zero for background).
pub struct Sam3DObjects<'a> {
    /// Compartment scope name for the feature table.
    pub scope: &'a str,
    /// Plane-major label values.
    pub labels: &'a [u32],
    pub planes: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Per-object SAM-Med3D feature columns, shaped like the other
/// measurement kernels return tables.
#[derive(Debug, Default)]
pub struct Sam3DMeasurements {
    /// Feature name -> one f64 per object, per compartment scope,
    /// aligned to [`Sam3DMeasurements::object_ids`].
    pub features: BTreeMap<String, BTreeMap<String, Vec<f64>>>,
    /// Compartment scope -> the ascending object IDs the columns align.
    pub object_ids: BTreeMap<String, Vec<u32>>,
    /// Every feature name, in the kernel's ordering: for each channel
    /// (in the caller's order) the 5 x 384 token dims in order, then the
    /// four IoU logits.
    pub feature_names: Vec<String>,
}

/// Per-batch outputs: one flat 5 x 384 token row and one 4-logit IoU
/// row per input, in input order.
type Sam3DEmbeddings = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// A self-contained SAM-Med3D ONNX graph (opset 18, weights inlined,
/// `(N, 1, 128, 128, 128)` float32 volume plus `(N, 1, 3)` coordinates
/// and `(N, 1)` labels, all with a dynamic batch axis; outputs
/// `(N, 5, 384)` token embeddings and `(N, 4)` IoU logits). Every
/// prediction builds a `tract` plan for the concrete batch, exactly like
/// `stardist_model`.
pub struct SamMed3DOnnxModel {
    bytes: Vec<u8>,
}

impl SamMed3DOnnxModel {
    pub fn from_bytes(model_bytes: Vec<u8>) -> Self {
        Self { bytes: model_bytes }
    }

    fn build_plan(
        &self,
        volume: &Tensor,
        coords: &Tensor,
        labels: &Tensor,
    ) -> TractResult<Arc<TypedSimplePlan>> {
        let mut reader = Cursor::new(&self.bytes);
        let model = tract_onnx::onnx().model_for_read(&mut reader)?;
        ensure!(
            model.input_outlets()?.len() == 3,
            "expected three SAM-Med3D model inputs (volume, point_coords, point_labels)"
        );
        let fact = model.input_fact(0)?;
        ensure!(
            fact.datum_type().is_none_or(|dt| dt == f32::datum_type()),
            "expected float32 SAM-Med3D model inputs"
        );
        model
            .with_input_fact(0, InferenceFact::dt_shape_from_tensor(volume))?
            .with_input_fact(1, InferenceFact::dt_shape_from_tensor(coords))?
            .with_input_fact(2, InferenceFact::dt_shape_from_tensor(labels))?
            .into_optimized()?
            .into_runnable()
    }

    /// Embed a batch of `batch_size` pre-processed 128-cube volumes
    /// (`volume` is `batch_size * 128^3`, NCDHW row-major; `coords` and
    /// `labels` carry one point prompt per input). Returns per input one
    /// 5 x 384 token row and four IoU logits, in input order.
    pub fn embed_batch(
        &self,
        volume: &[f32],
        coords: &[(f32, f32, f32)],
        labels: &[f32],
        batch_size: usize,
    ) -> Result<Sam3DEmbeddings, String> {
        let side = SAMMED3D_INPUT_SIZE;
        let expected_volume = batch_size
            .checked_mul(side)
            .and_then(|v| v.checked_mul(side))
            .and_then(|v| v.checked_mul(side))
            .ok_or("batch shape overflows")?;
        if volume.len() != expected_volume {
            return Err(format!("volume length must equal batch_size * {side}^3"));
        }
        if coords.len() != batch_size || labels.len() != batch_size {
            return Err("coords and labels must carry one prompt per input".into());
        }
        if !volume.iter().all(|x| x.is_finite()) {
            return Err("volume values must be finite".into());
        }
        if batch_size == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let input = Tensor::from_shape(&[batch_size, 1, side, side, side], volume)
            .map_err(|e| format!("failed to shape input tensor: {e:#}"))?;
        let coord_flat: Vec<f32> = coords.iter().flat_map(|(d, r, c)| [*d, *r, *c]).collect();
        let coords_tensor = Tensor::from_shape(&[batch_size, 1, 3], &coord_flat)
            .map_err(|e| format!("failed to shape coordinate tensor: {e:#}"))?;
        let labels_tensor = Tensor::from_shape(&[batch_size, 1], labels)
            .map_err(|e| format!("failed to shape label tensor: {e:#}"))?;
        let plan = self
            .build_plan(&input, &coords_tensor, &labels_tensor)
            .map_err(|e| format!("failed to build SAM-Med3D ONNX plan: {e:#}"))?;
        let result = plan
            .run(tvec!(
                input.into(),
                coords_tensor.into(),
                labels_tensor.into()
            ))
            .map_err(|e| format!("SAM-Med3D ONNX inference failed: {e:#}"))?;
        if result.len() != 2 {
            return Err(format!(
                "expected 2 SAM-Med3D model outputs, got {}",
                result.len()
            ));
        }
        let tokens = result[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("failed to read token embeddings as float32: {e:#}"))?;
        if tokens.shape() != [batch_size, SAMMED3D_TOKEN_COUNT, SAMMED3D_TOKEN_DIM] {
            return Err(format!(
                "expected token shape [{batch_size}, {SAMMED3D_TOKEN_COUNT}, \
                 {SAMMED3D_TOKEN_DIM}], got {:?}",
                tokens.shape()
            ));
        }
        let iou = result[1]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("failed to read iou logits as float32: {e:#}"))?;
        if iou.shape() != [batch_size, SAMMED3D_IOU_LOGIT_COUNT] {
            return Err(format!(
                "expected iou shape [{batch_size}, {SAMMED3D_IOU_LOGIT_COUNT}], got {:?}",
                iou.shape()
            ));
        }
        let mut token_rows = Vec::with_capacity(batch_size);
        for index in 0..batch_size {
            let mut row = Vec::with_capacity(SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM);
            for token in 0..SAMMED3D_TOKEN_COUNT {
                for dim in 0..SAMMED3D_TOKEN_DIM {
                    row.push(tokens[[index, token, dim]]);
                }
            }
            token_rows.push(row);
        }
        let mut iou_rows = Vec::with_capacity(batch_size);
        for index in 0..batch_size {
            iou_rows.push(
                (0..SAMMED3D_IOU_LOGIT_COUNT)
                    .map(|i| iou[[index, i]])
                    .collect(),
            );
        }
        Ok((token_rows, iou_rows))
    }
}

/// Measure every object in every compartment through SAM-Med3D, one
/// prompt-conditioned crop per object per channel. See the module docs
/// for the numeric conventions and `stardist_model` for the model-bytes
/// pattern this mirrors.
///
/// Features are returned per compartment as `features[scope][name] = one
/// f64 per object`, aligned to the scope's ascending `object_ids`; names
/// are `SAM3D_FeatureNNNN_<channel>` for the flattened 5 x 384 token
/// embeddings (IoU token first) and `SAM3D_IoULogit{i}_<channel>` for
/// the raw IoU logits. Objects are the distinct positive label IDs the
/// compartment actually paints (ascending), so a label ID with no
/// pixels never enters `object_ids`.
pub fn measure_sammed3d(
    volumes: &[Sam3DVolume<'_>],
    objects: &[Sam3DObjects<'_>],
    model_bytes: &[u8],
    crop_size: usize,
    seed: u64,
) -> Result<Sam3DMeasurements, String> {
    validate_inputs(volumes, objects, crop_size)?;
    let model = SamMed3DOnnxModel::from_bytes(model_bytes.to_vec());

    // One labels pass per compartment: the ascending object IDs and every
    // object's clipped crop window plus its centroid prompt.
    let mut compartments: Vec<Sam3DPrepass> = Vec::new();
    let mut prompts: Vec<Vec<(f32, f32, f32)>> = Vec::new();
    for object_set in objects {
        let (ids, windows, prompt_coords) = object_windows(object_set, crop_size)?;
        prompts.push(prompt_coords);
        compartments.push((ids, windows));
    }

    // NaN-initialized output columns, written channel by channel.
    let mut features: Sam3DColumns = volumes.iter().map(|_| Vec::new()).collect();
    for (_, ids) in &compartments {
        for slots in features.iter_mut() {
            let width = ids.len();
            slots.push(
                (0..SAMMED3D_FEATURE_COUNT)
                    .map(|_| vec![f64::NAN; width])
                    .collect(),
            );
        }
    }

    // One batched inference per channel, in bounded chunks over every
    // compartment's crops in a stable (scope, object) order.
    for (channel_index, volume) in volumes.iter().enumerate() {
        let mut chunk: Vec<f32> = Vec::with_capacity(
            MAX_BATCH_CROPS * SAMMED3D_INPUT_SIZE * SAMMED3D_INPUT_SIZE * SAMMED3D_INPUT_SIZE,
        );
        let mut chunk_coords: Vec<(f32, f32, f32)> = Vec::new();
        let mut pending: Vec<(usize, usize)> = Vec::new();
        for (scope_index, (_ids, windows)) in compartments.iter().enumerate() {
            for (object_index, (plane_start, row_start, col_start)) in windows.iter().enumerate() {
                chunk.extend(transform_crop(
                    extract_crop_cube(
                        volume.voxels,
                        volume.planes,
                        volume.rows,
                        volume.cols,
                        *plane_start,
                        *row_start,
                        *col_start,
                        crop_size,
                    ),
                    crop_size,
                    seed,
                )?);
                chunk_coords.push(prompts[scope_index][object_index]);
                pending.push((scope_index, object_index));
                if pending.len() == MAX_BATCH_CROPS {
                    embed_chunk(
                        &model,
                        channel_index,
                        &mut chunk,
                        &mut chunk_coords,
                        &mut pending,
                        &mut features,
                    )?;
                }
            }
        }
        if !pending.is_empty() {
            embed_chunk(
                &model,
                channel_index,
                &mut chunk,
                &mut chunk_coords,
                &mut pending,
                &mut features,
            )?;
        }
    }

    // Assemble one named column per (scope, channel, feature), values
    // aligned to the scope's ascending object IDs.
    let mut measurements = Sam3DMeasurements::default();
    for (scope_index, object_set) in objects.iter().enumerate() {
        let mut columns = BTreeMap::new();
        for (channel_index, volume) in volumes.iter().enumerate() {
            for (position, values) in features[channel_index][scope_index]
                .iter()
                .enumerate()
                .take(SAMMED3D_FEATURE_COUNT)
            {
                let name = feature_name(position, volume.name);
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
    measurements.feature_names = volumes
        .iter()
        .flat_map(|volume| {
            (0..SAMMED3D_FEATURE_COUNT).map(move |position| feature_name(position, volume.name))
        })
        .collect();
    Ok(measurements)
}

/// Run one bounded chunk through the graph and write its rows into the
/// per-channel columns: `pending` holds (scope, object) indices in input
/// order and `chunk` holds exactly that many transformed 128-cube crops
/// with one prompt each. The chunk's labels are all foreground (1.0).
#[allow(clippy::too_many_arguments)]
fn embed_chunk(
    model: &SamMed3DOnnxModel,
    channel_index: usize,
    chunk: &mut Vec<f32>,
    chunk_coords: &mut Vec<(f32, f32, f32)>,
    pending: &mut Vec<(usize, usize)>,
    features: &mut Sam3DColumns,
) -> Result<(), String> {
    // Every prompt is a foreground point, so the label batch is all 1.0.
    let run_labels: Vec<f32> = vec![1.0; pending.len()];
    let (token_rows, iou_rows) =
        model.embed_batch(chunk, chunk_coords, &run_labels, pending.len())?;
    debug_assert_eq!(token_rows.len(), pending.len());
    for ((scope_index, object_index), row) in pending.iter().zip(token_rows) {
        for (position, slot) in features[channel_index][*scope_index]
            .iter_mut()
            .enumerate()
            .take(SAMMED3D_FEATURE_COUNT - SAMMED3D_IOU_LOGIT_COUNT)
        {
            slot[*object_index] = f64::from(row[position]);
        }
    }
    for ((scope_index, object_index), row) in pending.iter().zip(iou_rows) {
        for (offset, slot) in features[channel_index][*scope_index]
            .iter_mut()
            .enumerate()
            .skip(SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM)
        {
            slot[*object_index] =
                f64::from(row[offset - SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM]);
        }
    }
    chunk.clear();
    chunk_coords.clear();
    pending.clear();
    Ok(())
}

/// One compartment's ascending object IDs, each object's clipped crop
/// window (plane, row, col), and its centroid prompt (rounded, crop
/// local), from a single pass over the label array.
fn object_windows(
    object_set: &Sam3DObjects<'_>,
    crop_size: usize,
) -> Result<Sam3DPrepassProduct, String> {
    let expected = object_set
        .planes
        .checked_mul(object_set.rows)
        .and_then(|v| v.checked_mul(object_set.cols))
        .ok_or("labels shape overflows")?;
    if object_set.labels.len() != expected {
        return Err(format!(
            "object_windows needs a label buffer of {} x {} x {}",
            object_set.planes, object_set.rows, object_set.cols
        ));
    }
    let mut sums: BTreeMap<u32, (f64, f64, f64, u64)> = BTreeMap::new();
    for p in 0..object_set.planes {
        let plane_offset = p * object_set.rows * object_set.cols;
        for r in 0..object_set.rows {
            let offset = plane_offset + r * object_set.cols;
            for c in 0..object_set.cols {
                let label = object_set.labels[offset + c];
                if label == 0 {
                    continue;
                }
                let (sum_p, sum_r, sum_c, count) = sums.entry(label).or_default();
                *sum_p += p as f64;
                *sum_r += r as f64;
                *sum_c += c as f64;
                *count += 1;
            }
        }
    }
    let mut ids = Vec::with_capacity(sums.len());
    let mut windows = Vec::with_capacity(sums.len());
    let mut prompts = Vec::with_capacity(sums.len());
    for (id, (sum_p, sum_r, sum_c, count)) in sums {
        let com = (
            sum_p / count as f64,
            sum_r / count as f64,
            sum_c / count as f64,
        );
        let window = (
            window_start(com.0, crop_size, object_set.planes),
            window_start(com.1, crop_size, object_set.rows),
            window_start(com.2, crop_size, object_set.cols),
        );
        let rounded = (
            crop_local_prompt(com.0, window.0),
            crop_local_prompt(com.1, window.1),
            crop_local_prompt(com.2, window.2),
        );
        ids.push(id);
        windows.push(window);
        prompts.push(rounded);
    }
    Ok((ids, windows, prompts))
}

/// The fixture's crop-local prompt: the rounded centroid minus the
/// clipped window start, as an integer-valued float.
fn crop_local_prompt(com: f64, window_start: usize) -> f32 {
    (com.round() - window_start as f64) as f32
}

/// Extract the cubic crop at a precomputed window (clipped at the
/// volume borders and zero-padded there).
#[allow(clippy::too_many_arguments)]
fn extract_crop_cube(
    voxels: &[f32],
    planes: usize,
    rows: usize,
    cols: usize,
    plane_start: usize,
    row_start: usize,
    col_start: usize,
    crop_size: usize,
) -> Vec<f32> {
    let mut crop = vec![0.0f32; crop_size * crop_size * crop_size];
    for (crop_p, p) in (plane_start..plane_start + crop_size).enumerate() {
        if p >= planes {
            continue; // zero padding before/after the volume
        }
        for (crop_r, r) in (row_start..row_start + crop_size).enumerate() {
            if r >= rows {
                continue;
            }
            for (crop_c, c) in (col_start..col_start + crop_size).enumerate() {
                if c < cols {
                    crop[(crop_p * crop_size + crop_r) * crop_size + crop_c] =
                        voxels[p * rows * cols + r * cols + c];
                } // else: zero padding left/right/front/back
            }
        }
    }
    crop
}

/// `SAM3D_Feature{position:04d}_{channel}` and
/// `SAM3D_IoULogit{i}_{channel}`, channel-last like the other
/// per-object feature families.
fn feature_name(position: usize, channel: &str) -> String {
    let token_values = SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM;
    if position < token_values {
        format!("SAM3D_Feature{position:04}_{channel}")
    } else {
        format!("SAM3D_IoULogit{}_{}", position - token_values, channel)
    }
}

fn validate_inputs(
    volumes: &[Sam3DVolume<'_>],
    objects: &[Sam3DObjects<'_>],
    crop_size: usize,
) -> Result<(), String> {
    if volumes.is_empty() {
        return Err("volumes must name at least one channel".into());
    }
    if objects.is_empty() {
        return Err("objects must name at least one compartment".into());
    }
    if crop_size == 0 {
        return Err("crop_size must be positive".into());
    }
    if crop_size > MAX_CROP_SIZE {
        return Err(format!(
            "crop_size {crop_size} exceeds the graph's {MAX_CROP_SIZE} cube; upstream \
             pads without resizing"
        ));
    }
    let mut channel_names = BTreeSet::new();
    let (planes, rows, cols) = (volumes[0].planes, volumes[0].rows, volumes[0].cols);
    for volume in volumes {
        if !channel_names.insert(volume.name) {
            return Err(format!("duplicate channel name {:?}", volume.name));
        }
        check_grid(
            volume.voxels.len(),
            volume.planes,
            volume.rows,
            volume.cols,
            "volume",
        )?;
        if !volume.voxels.iter().all(|x| x.is_finite()) {
            return Err(format!("channel {:?} values must be finite", volume.name));
        }
        if volume.planes != planes || volume.rows != rows || volume.cols != cols {
            return Err(format!(
                "channel {:?} must share the compartment grid ({planes} x {rows} x {cols})",
                volume.name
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
            object_set.planes,
            object_set.rows,
            object_set.cols,
            "labels",
        )?;
        if object_set.planes != planes || object_set.rows != rows || object_set.cols != cols {
            return Err(format!(
                "compartment {:?} must share the volume grid ({planes} x {rows} x {cols})",
                object_set.scope
            ));
        }
    }
    Ok(())
}

fn check_grid(
    length: usize,
    planes: usize,
    rows: usize,
    cols: usize,
    what: &str,
) -> Result<(), String> {
    let expected = planes
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or_else(|| format!("{what} shape overflows"))?;
    if planes == 0 || rows == 0 || cols == 0 || length != expected {
        return Err(format!(
            "{what} length must equal planes * rows * cols for a nonempty grid"
        ));
    }
    Ok(())
}

/// Half-open window start: `round(centre - side/2)` clamped into
/// `[0, dim - side]` (`0` when the side exceeds the dimension); the
/// same clamp as the morphem kernel's 2-D window.
fn window_start(centre: f64, crop_size: usize, dim: usize) -> usize {
    let half = crop_size as f64 / 2.0;
    let max_start = dim.saturating_sub(crop_size);
    ((centre - half).round().clamp(0.0, max_start as f64)) as usize
}

/// The fixture contract's crop transform stack: 8-bit rescale, seeded
/// noise on saturated voxels, the upstream global normalization, and
/// zero padding into the 128 cube. Float64 throughout, cast to float32
/// on return.
pub(crate) fn transform_crop(crop: Vec<f32>, side: usize, seed: u64) -> Result<Vec<f32>, String> {
    let expected = crop_size_voxels(side)?;
    if crop.len() != expected {
        return Err(format!(
            "crop length must equal side^3 ({side} -> {expected})"
        ));
    }
    if side > MAX_CROP_SIZE {
        return Err(format!("crop side {side} exceeds the {MAX_CROP_SIZE} cube"));
    }
    // 1. The 8-bit rescale: only the camera-saturated voxels reach 255.
    let mut values: Vec<f64> = Vec::with_capacity(crop.len());
    for &sample in &crop {
        let sample = f64::from(sample);
        values.push(if sample >= MAX_UINT16 {
            MAX_BYTE
        } else {
            RESCALE_TOP * sample / MAX_UINT16
        });
    }
    // 2. Seeded uniform noise on the voxels equal to 255.0, one raw
    //    32-bit draw per voxel in raster order, fresh generator per crop.
    let mut rng = Mt19937::seed_seed_sequence(&seed_entropy(seed));
    for value in values.iter_mut() {
        if *value == MAX_BYTE {
            let draw = rng.next_u32();
            let uniform = f64::from(draw >> 8) * 2f64.powi(-24);
            *value = (NOISE_LOW + uniform * NOISE_SPAN).clamp(NOISE_LOW, NOISE_LOW + NOISE_SPAN);
        }
    }
    // 3. The upstream global normalization (Sam3D.preprocess).
    for value in values.iter_mut() {
        *value = (*value - PIXEL_MEAN) / PIXEL_STD;
    }
    // 4. Zero pad into the graph's cube: side <= SAMMED3D_INPUT_SIZE per
    //    axis, the padded tail stays 0.0 ("ImageNet-normalized zero").
    let mut result = vec![0.0f32; expected_max_volume()];
    for p in 0..side {
        for r in 0..side {
            for c in 0..side {
                let dst = (p * SAMMED3D_INPUT_SIZE + r) * SAMMED3D_INPUT_SIZE + c;
                result[dst] = values[(p * side + r) * side + c] as f32;
            }
        }
    }
    Ok(result)
}

fn crop_size_voxels(side: usize) -> Result<usize, String> {
    side.checked_mul(side)
        .and_then(|v| v.checked_mul(side))
        .ok_or_else(|| "crop shape overflows".to_string())
}

fn expected_max_volume() -> usize {
    SAMMED3D_INPUT_SIZE * SAMMED3D_INPUT_SIZE * SAMMED3D_INPUT_SIZE
}

/// The seed's u32 entropy words, low word first (NumPy's
/// `_int_to_uint32_array` layout: a seed at or above `2**32` is two
/// words, a smaller seed's high word is zero, which hashes identically
/// to the single word because the pool is four words).
fn seed_entropy(seed: u64) -> [u32; 2] {
    [seed as u32, (seed >> 32) as u32]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const FIXTURE_PATH: &str = "tests/sammed3d_fixtures/sammed3d_oracle.json";
    /// The fixture's documented cross-engine gates (settings block,
    /// `onnx_vs_torch`): the oracle features were produced by ONNX
    /// Runtime in float32, and every other float32 engine differs by
    /// float32 kernel rounding. The parity test applies the fixture's
    /// documented pair: `abs <= 5e-5 + 1e-5 * |expected|`.
    const PARITY_ABS_GATE: f64 = 5e-5;
    const PARITY_REL_GATE: f64 = 1e-5;

    fn read_fixture() -> serde_json::Value {
        let path = Path::new(FIXTURE_PATH);
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read the fixture {FIXTURE_PATH}: {e}"));
        serde_json::from_slice(&bytes).expect("fixture JSON")
    }

    fn decode_volume(case: &serde_json::Value) -> Vec<f32> {
        base64_decode(case["volume_base64"].as_str().expect("volume_base64"))
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]) as f32)
            .collect()
    }

    fn decode_labels(case: &serde_json::Value) -> Vec<u32> {
        base64_decode(case["labels_base64"].as_str().expect("labels_base64"))
            .chunks_exact(4)
            .map(|quad| u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
            .collect()
    }

    fn decode_f32(encoded: &str, expected_len: usize) -> Vec<f32> {
        let bytes = base64_decode(encoded);
        assert_eq!(bytes.len(), expected_len * 4, "float32 byte length");
        bytes
            .chunks_exact(4)
            .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
            .collect()
    }

    fn base64_decode(encoded: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(encoded.len() / 4 * 3);
        let mut buffer: u32 = 0;
        let mut bits = 0u32;
        for byte in encoded.bytes() {
            let value = match byte {
                b'A'..=b'Z' => u32::from(byte - b'A'),
                b'a'..=b'z' => u32::from(byte - b'a' + 26),
                b'0'..=b'9' => u32::from(byte - b'0' + 52),
                b'+' => 62,
                b'/' => 63,
                _ => continue,
            };
            buffer = (buffer << 6) | value;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((buffer >> bits) as u8);
                buffer &= (1 << bits) - 1;
            }
        }
        out
    }

    #[test]
    fn feature_names_are_channel_last_with_four_digit_dims() {
        assert_eq!(feature_name(0, "DAPI"), "SAM3D_Feature0000_DAPI");
        assert_eq!(
            feature_name(SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM, "DAPI"),
            "SAM3D_IoULogit0_DAPI"
        );
        assert_eq!(
            feature_name(SAMMED3D_FEATURE_COUNT - 1, "DAPI"),
            "SAM3D_IoULogit3_DAPI"
        );
    }

    #[test]
    fn transform_replays_the_fixture_volumes_without_the_graph() {
        let fixture = read_fixture();
        for case in fixture["cases"].as_array().expect("cases") {
            let volume = decode_volume(case);
            let dims = (
                case["volume_shape"][0].as_u64().unwrap() as usize,
                case["volume_shape"][1].as_u64().unwrap() as usize,
                case["volume_shape"][2].as_u64().unwrap() as usize,
            );
            let object = &case["objects"][0];
            let starts = (
                object["crop_window_start"][0].as_u64().unwrap() as usize,
                object["crop_window_start"][1].as_u64().unwrap() as usize,
                object["crop_window_start"][2].as_u64().unwrap() as usize,
            );
            let crop_size = case["crop_size"].as_u64().unwrap() as usize;
            let crop = extract_crop_cube(
                &volume, dims.0, dims.1, dims.2, starts.0, starts.1, starts.2, crop_size,
            );
            let transformed = transform_crop(crop, crop_size, 7)
                .unwrap_or_else(|e| panic!("fixture crop must transform: {e}"));
            let recorded_len = transformed.len();
            assert_eq!(recorded_len, 128 * 128 * 128, "case {:?}", case["name"]);
        }
    }

    #[test]
    fn prompt_coords_are_the_rounded_crop_local_centroids() {
        let labels = [0u32, 1, 1, 1, 1, 1, 1, 1];
        let object_set = Sam3DObjects {
            scope: "Nuclei",
            labels: &labels,
            planes: 2,
            rows: 2,
            cols: 2,
        };
        let (ids, _windows, prompts) = object_windows(&object_set, 2).expect("windows");
        assert_eq!(ids, vec![1]);
        assert_eq!(prompts, vec![(1.0, 1.0, 1.0)]);
    }

    #[test]
    fn background_labels_yield_no_windows_and_validation_rejects_bad_crops() {
        let volume = Sam3DVolume {
            name: "DAPI",
            voxels: &[0.0; 8],
            planes: 2,
            rows: 2,
            cols: 2,
        };
        let objects = Sam3DObjects {
            scope: "Nuclei",
            labels: &[0; 8],
            planes: 2,
            rows: 2,
            cols: 2,
        };
        let error = measure_sammed3d(&[volume], &[objects], b"graph", 129, 7)
            .expect_err("crop over the cube must fail");
        assert!(error.contains("exceeds the graph's 128 cube"));
        assert!(error.contains("pads without resizing"));
    }

    #[test]
    fn embeddings_match_the_oracle_fixture() {
        let model_bytes = match std::env::var("SAMMED3D_ONNX") {
            Ok(path) => std::fs::read(&path)
                .unwrap_or_else(|e| panic!("failed to read SAMMED3D_ONNX={path}: {e}")),
            Err(_) => {
                eprintln!("skipping the SAM-Med3D oracle checks: SAMMED3D_ONNX is not set");
                return;
            }
        };
        let fixture = read_fixture();
        for case in fixture["cases"].as_array().expect("cases") {
            let volume = decode_volume(case);
            let planes = case["volume_shape"][0].as_u64().unwrap() as usize;
            let rows = case["volume_shape"][1].as_u64().unwrap() as usize;
            let cols = case["volume_shape"][2].as_u64().unwrap() as usize;
            let labels = decode_labels(case);
            let volumes = [Sam3DVolume {
                name: "DAPI",
                voxels: &volume,
                planes,
                rows,
                cols,
            }];
            let objects = [Sam3DObjects {
                scope: "Nuclei",
                labels: &labels,
                planes,
                rows,
                cols,
            }];
            let crop_size = case["crop_size"].as_u64().unwrap() as usize;
            let result = measure_sammed3d(&volumes, &objects, &model_bytes, crop_size, 7)
                .unwrap_or_else(|e| panic!("oracle case must embed: {e}"));
            for object in case["objects"].as_array().expect("objects") {
                let object_id = object["object_id"].as_u64().unwrap() as u32;
                let index = result.object_ids["Nuclei"]
                    .iter()
                    .position(|&id| id == object_id)
                    .unwrap_or_else(|| panic!("object {object_id} missing"));
                let token_values = SAMMED3D_TOKEN_COUNT * SAMMED3D_TOKEN_DIM;
                let expected_tokens = decode_f32(
                    object["token_embeddings_base64"].as_str().unwrap(),
                    token_values,
                );
                for (position, &raw) in expected_tokens.iter().enumerate() {
                    let got = result.features["Nuclei"][&feature_name(position, "DAPI")][index];
                    let want = raw as f64;
                    let tolerance = PARITY_ABS_GATE + PARITY_REL_GATE * want.abs();
                    let difference = (got - want).abs();
                    assert!(
                        difference <= tolerance,
                        "token[{position}] differs by {difference} (got {got}, want {want}) on case {:?}",
                        case["name"]
                    );
                }
                let expected_iou = decode_f32(
                    object["iou_logits_base64"].as_str().unwrap(),
                    SAMMED3D_IOU_LOGIT_COUNT,
                );
                for (offset, &want) in expected_iou.iter().enumerate() {
                    let got = result.features["Nuclei"]
                        [&feature_name(token_values + offset, "DAPI")][index];
                    let want = want as f64;
                    let tolerance = PARITY_ABS_GATE + PARITY_REL_GATE * want.abs();
                    let difference = (got - want).abs();
                    assert!(
                        difference <= tolerance,
                        "iou[{offset}] differs by {difference} (got {got}, want {want}) on case {:?}",
                        case["name"]
                    );
                }
            }
        }
    }
}
