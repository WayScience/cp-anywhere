//! Pretrained nuclei models for AutoSegment: StarDist, InstanSeg, Cellpose
//! and SplineDist behind one entry point, [`run_nuclei`].
//!
//! This is the shared-Rust port of the Python pipelines in
//! `src/cp_anywhere/autosegment.py` (`StarDistPipeline`,
//! `InstanSegPipeline`, `CellposePipeline`, `SplineDistPipeline`),
//! nuclei stage only. The classical Cells/Cytoplasm growth stays with the
//! caller. For each model it reproduces the Python preprocessing exactly:
//!
//! - StarDist: `(x - p1) / (p99.8 - p1 + 1e-20)`, float32.
//! - InstanSeg: `(x - p0.1) / max(1e-6, p99.9 - p0.1)`, float32.
//! - SplineDist: `(x - p1) / max(1e-20, p99.8 - p1)`, float32, then
//!   reflect-pad (bottom/right) to a multiple of 16 after normalizing.
//! - Cellpose: the raw values cast to float32.
//!
//! Percentiles are numpy's default (`linear`) method on float64 data,
//! including its two-sided `lerp`.
//!
//! The WASM/npm package cannot read the filesystem, so the caller supplies
//! the ONNX (and SplineDist phi basis) bytes in [`PretrainedModels`]. Every
//! byte string is checked against the SHA-256 pin Python uses before it
//! reaches the runtime. The SHA-256 here is a small self-contained
//! implementation so no dependency is added.
//!
//! Each model is gated by the same Cargo feature as its core module
//! (`stardist-model`, `instanseg-model`, `cellpose-model`,
//! `splinedist-model`). Without the feature the name still exists, but
//! [`run_nuclei`] returns an error that names the missing feature.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

// ---------------------------------------------------------------- pins

/// SHA-256 of `data/stardist/2D_versatile_fluo.onnx` (`_STARDIST_MODEL_SHA256`).
pub const STARDIST_MODEL_SHA256: &str =
    "4d0c5663417544c88a6be2abaf09c4052f1202a71577425baa408d1a2d73741d";
/// SHA-256 of `data/instanseg/instanseg_fcn.onnx` (`_INSTANSEG_FCN_SHA256`).
pub const INSTANSEG_FCN_SHA256: &str =
    "5707bb92e3ddc097f32498c4507a9739280c506ed0a4bf782561a77b9e8aaeb7";
/// SHA-256 of `data/instanseg/instanseg_pixel_classifier.onnx`
/// (`_INSTANSEG_CLASSIFIER_SHA256`).
pub const INSTANSEG_CLASSIFIER_SHA256: &str =
    "a77cde586576ab480d2e2f2dbeae3ba8bcc569494426fa77aa7590435e97c80d";
/// SHA-256 of `data/cellpose/nucleitorch_0.onnx` (`_CELLPOSE_ONNX_SHA256`).
pub const CELLPOSE_ONNX_SHA256: &str =
    "a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0";
/// SHA-256 of `data/splinedist/splinedist.onnx` (`_SPLINEDIST_MODEL_SHA256`).
pub const SPLINEDIST_MODEL_SHA256: &str =
    "c36989c35bdbdcf42f2a750439316a1d109b64fba1cc3f64740089179cbb8953";
/// SHA-256 of `data/splinedist/phi_basis.npy` (`_SPLINEDIST_PHI_SHA256`).
pub const SPLINEDIST_PHI_SHA256: &str =
    "fe1dc838c73a5a461b2bbc3432c74ae6059efcf03a676417f81a3c87e97e829c";

/// `_STARDIST_DEFAULT_PROB_THRESH`.
pub const STARDIST_DEFAULT_PROB_THRESH: f64 = 0.479_071_463_157_368;
/// `_STARDIST_DEFAULT_NMS_THRESH`.
pub const STARDIST_DEFAULT_NMS_THRESH: f64 = 0.3;
/// `_STARDIST_N_RAYS`.
#[cfg(feature = "stardist-model")]
const STARDIST_N_RAYS: usize = 32;
/// `_STARDIST_GRID`.
#[cfg(feature = "stardist-model")]
const STARDIST_GRID: (usize, usize) = (2, 2);
/// `_SPLINEDIST_AXES_DIV_BY`.
const SPLINEDIST_AXES_DIV_BY: usize = 16;

/// StarDist pipeline parameters that belong to the classical Cells stage.
/// Python keeps them in the same parameter map; they have no effect on the
/// nuclei, so [`run_nuclei`] validates and ignores them.
const STARDIST_CELLS_PARAMETERS: [&str; 3] = [
    "cells_threshold_correction_factor",
    "cells_regularization_factor",
    "cells_distance_to_dilate",
];

// ---------------------------------------------------------------- names

/// The pretrained nuclei models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PretrainedName {
    StarDist,
    InstanSeg,
    Cellpose,
    SplineDist,
}

impl PretrainedName {
    /// Every model, in the order Python registers them.
    pub const ALL: [Self; 4] = [
        Self::StarDist,
        Self::InstanSeg,
        Self::Cellpose,
        Self::SplineDist,
    ];

    /// The Python pipeline name (`StarDistPipeline.name` and friends).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StarDist => "stardist",
            Self::InstanSeg => "instanseg",
            Self::Cellpose => "cellpose",
            Self::SplineDist => "splinedist",
        }
    }

    /// The Cargo feature that compiles this model in.
    #[must_use]
    pub const fn feature(self) -> &'static str {
        match self {
            Self::StarDist => "stardist-model",
            Self::InstanSeg => "instanseg-model",
            Self::Cellpose => "cellpose-model",
            Self::SplineDist => "splinedist-model",
        }
    }

    /// True when this build includes the model's Cargo feature.
    #[must_use]
    pub const fn is_available(self) -> bool {
        match self {
            Self::StarDist => cfg!(feature = "stardist-model"),
            Self::InstanSeg => cfg!(feature = "instanseg-model"),
            Self::Cellpose => cfg!(feature = "cellpose-model"),
            Self::SplineDist => cfg!(feature = "splinedist-model"),
        }
    }

    /// The tunable parameters and their defaults. Only StarDist has any;
    /// the other models freeze every upstream setting.
    #[must_use]
    pub fn default_parameters(self) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        if self == Self::StarDist {
            out.insert("prob_thresh".to_string(), STARDIST_DEFAULT_PROB_THRESH);
            out.insert("nms_thresh".to_string(), STARDIST_DEFAULT_NMS_THRESH);
        }
        out
    }
}

impl fmt::Display for PretrainedName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PretrainedName {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|name| name.as_str() == text)
            .ok_or_else(|| {
                format!("unknown pretrained model `{text}`; expected stardist, instanseg, cellpose or splinedist")
            })
    }
}

// ---------------------------------------------------------------- models

/// Caller-supplied model bytes. Nothing here reads the filesystem.
///
/// Fill only the fields for the models you intend to run:
/// StarDist needs `stardist`; InstanSeg needs `instanseg_fcn` and
/// `instanseg_classifier`; Cellpose needs `cellpose`; SplineDist needs
/// `splinedist` and `splinedist_phi`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PretrainedModels<'a> {
    /// `2D_versatile_fluo.onnx`.
    pub stardist: Option<&'a [u8]>,
    /// `instanseg_fcn.onnx`.
    pub instanseg_fcn: Option<&'a [u8]>,
    /// `instanseg_pixel_classifier.onnx`.
    pub instanseg_classifier: Option<&'a [u8]>,
    /// `nucleitorch_0.onnx`.
    pub cellpose: Option<&'a [u8]>,
    /// `splinedist.onnx`.
    pub splinedist: Option<&'a [u8]>,
    /// `phi_basis.npy`.
    pub splinedist_phi: Option<&'a [u8]>,
}

impl<'a> PretrainedModels<'a> {
    /// An empty set; fill the public fields or use the `with_*` helpers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_stardist(mut self, bytes: &'a [u8]) -> Self {
        self.stardist = Some(bytes);
        self
    }

    #[must_use]
    pub fn with_instanseg(mut self, fcn: &'a [u8], classifier: &'a [u8]) -> Self {
        self.instanseg_fcn = Some(fcn);
        self.instanseg_classifier = Some(classifier);
        self
    }

    #[must_use]
    pub fn with_cellpose(mut self, bytes: &'a [u8]) -> Self {
        self.cellpose = Some(bytes);
        self
    }

    #[must_use]
    pub fn with_splinedist(mut self, model: &'a [u8], phi: &'a [u8]) -> Self {
        self.splinedist = Some(model);
        self.splinedist_phi = Some(phi);
        self
    }

    /// Check that every byte string `name` needs is present and matches its
    /// SHA-256 pin. [`run_nuclei`] calls this before running anything.
    pub fn verify(&self, name: PretrainedName) -> Result<(), String> {
        match name {
            PretrainedName::StarDist => {
                check_pin("StarDist model", self.stardist, STARDIST_MODEL_SHA256)?;
            }
            PretrainedName::InstanSeg => {
                check_pin(
                    "InstanSeg fcn model",
                    self.instanseg_fcn,
                    INSTANSEG_FCN_SHA256,
                )?;
                check_pin(
                    "InstanSeg pixel classifier model",
                    self.instanseg_classifier,
                    INSTANSEG_CLASSIFIER_SHA256,
                )?;
            }
            PretrainedName::Cellpose => {
                check_pin("Cellpose model", self.cellpose, CELLPOSE_ONNX_SHA256)?;
            }
            PretrainedName::SplineDist => {
                check_pin("SplineDist model", self.splinedist, SPLINEDIST_MODEL_SHA256)?;
                check_pin(
                    "SplineDist phi basis",
                    self.splinedist_phi,
                    SPLINEDIST_PHI_SHA256,
                )?;
            }
        }
        Ok(())
    }
}

fn check_pin(label: &str, bytes: Option<&[u8]>, pin: &str) -> Result<(), String> {
    let bytes = bytes.ok_or_else(|| format!("{label} bytes were not supplied"))?;
    let actual = sha256_hex(bytes);
    if actual == pin {
        Ok(())
    } else {
        Err(format!(
            "{label} checksum mismatch: expected {pin}, got {actual}"
        ))
    }
}

// ---------------------------------------------------------------- entry

/// Run one pretrained nuclei model on a 2D image and return row-major
/// labels (`rows * cols`, `0` = background).
///
/// `pixels` are the raw image values as float64 (integer images convert
/// exactly). Values must be finite. `params` may only contain StarDist's
/// `prob_thresh` and `nms_thresh` (both in `[0, 1]`; missing ones use the
/// model defaults) plus the Python-side `cells_*` keys, which are validated
/// and ignored here. Every other model has frozen parameters, so any key is
/// an error.
pub fn run_nuclei(
    name: PretrainedName,
    models: &PretrainedModels<'_>,
    pixels: &[f64],
    rows: usize,
    cols: usize,
    params: &BTreeMap<String, f64>,
) -> Result<Vec<u32>, String> {
    if !name.is_available() {
        return Err(format!(
            "{name} is not available: this build lacks the `{}` Cargo feature",
            name.feature()
        ));
    }
    let thresholds = resolve_parameters(name, params)?;
    validate_pixels(name, pixels, rows, cols)?;
    models.verify(name)?;
    let labels = match name {
        PretrainedName::StarDist => run_stardist(models, pixels, rows, cols, thresholds)?,
        PretrainedName::InstanSeg => run_instanseg(models, pixels, rows, cols)?,
        PretrainedName::Cellpose => run_cellpose(models, pixels, rows, cols)?,
        PretrainedName::SplineDist => run_splinedist(models, pixels, rows, cols)?,
    };
    if labels.len() != pixels.len() {
        return Err(format!(
            "{name} returned {} labels for {} pixels",
            labels.len(),
            pixels.len()
        ));
    }
    Ok(labels)
}

/// `(prob_thresh, nms_thresh)`; only StarDist reads them.
fn resolve_parameters(
    name: PretrainedName,
    params: &BTreeMap<String, f64>,
) -> Result<(f64, f64), String> {
    let mut prob = STARDIST_DEFAULT_PROB_THRESH;
    let mut nms = STARDIST_DEFAULT_NMS_THRESH;
    for (key, &value) in params {
        let known = match (name, key.as_str()) {
            (PretrainedName::StarDist, "prob_thresh") => {
                prob = value;
                true
            }
            (PretrainedName::StarDist, "nms_thresh") => {
                nms = value;
                true
            }
            (PretrainedName::StarDist, other) => STARDIST_CELLS_PARAMETERS.contains(&other),
            _ => false,
        };
        if !known {
            return Err(if name == PretrainedName::StarDist {
                format!("unknown {name} parameter `{key}`")
            } else {
                format!("unknown {name} parameter `{key}`: its parameters are frozen")
            });
        }
        if !value.is_finite() {
            return Err(format!("{name} parameter `{key}` must be finite"));
        }
    }
    if name == PretrainedName::StarDist {
        for (label, value) in [("prob_thresh", prob), ("nms_thresh", nms)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} parameter `{label}` must be in [0, 1]"));
            }
        }
    }
    Ok((prob, nms))
}

fn validate_pixels(
    name: PretrainedName,
    pixels: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("{name} image shape overflows"))?;
    if len == 0 {
        return Err(format!("{name} needs a nonempty 2D nuclei image"));
    }
    if pixels.len() != len {
        return Err(format!(
            "{name} image has {} values but rows * cols is {len}",
            pixels.len()
        ));
    }
    if !pixels.iter().all(|v| v.is_finite()) {
        return Err(format!("{name} needs a finite real-valued nuclei image"));
    }
    Ok(())
}

// ------------------------------------------------------------ model runs

#[cfg(feature = "stardist-model")]
fn run_stardist(
    models: &PretrainedModels<'_>,
    pixels: &[f64],
    rows: usize,
    cols: usize,
    (prob_thresh, nms_thresh): (f64, f64),
) -> Result<Vec<u32>, String> {
    use crate::segmentation::stardist::{decode, StarDistDecodeConfig, StarDistShapes};
    use crate::segmentation::stardist_model::StarDistOnnxModel;

    let bytes = models
        .stardist
        .ok_or("StarDist model bytes were not supplied")?;
    let image = percentile_normalize(pixels);
    let model = StarDistOnnxModel::from_bytes(bytes.to_vec(), STARDIST_N_RAYS, STARDIST_GRID);
    let raw = model.predict(&image, rows, cols)?;
    let shapes = StarDistShapes {
        out_rows: raw.out_rows,
        out_cols: raw.out_cols,
        n_rays: raw.n_rays,
        image_rows: rows,
        image_cols: cols,
    };
    let config = StarDistDecodeConfig {
        // The Python binding takes f32 thresholds.
        prob_thresh: prob_thresh as f32,
        nms_thresh: nms_thresh as f32,
        grid: STARDIST_GRID,
        border: 2,
    };
    Ok(decode(&raw.prob, &raw.dist, &shapes, &config)?.labels)
}

#[cfg(not(feature = "stardist-model"))]
fn run_stardist(
    _: &PretrainedModels<'_>,
    _: &[f64],
    _: usize,
    _: usize,
    _: (f64, f64),
) -> Result<Vec<u32>, String> {
    Err(feature_missing(PretrainedName::StarDist))
}

#[cfg(feature = "instanseg-model")]
fn run_instanseg(
    models: &PretrainedModels<'_>,
    pixels: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<u32>, String> {
    use crate::segmentation::instanseg::{InstanSegConfig, InstanSegOnnxModel};

    let fcn = models
        .instanseg_fcn
        .ok_or("InstanSeg fcn model bytes were not supplied")?;
    let classifier = models
        .instanseg_classifier
        .ok_or("InstanSeg pixel classifier model bytes were not supplied")?;
    let image = instanseg_normalize(pixels);
    let model = InstanSegOnnxModel::from_bytes(fcn.to_vec(), classifier.to_vec());
    Ok(model
        .segment(&image, rows, cols, &InstanSegConfig::default())?
        .labels)
}

#[cfg(not(feature = "instanseg-model"))]
fn run_instanseg(
    _: &PretrainedModels<'_>,
    _: &[f64],
    _: usize,
    _: usize,
) -> Result<Vec<u32>, String> {
    Err(feature_missing(PretrainedName::InstanSeg))
}

#[cfg(feature = "cellpose-model")]
fn run_cellpose(
    models: &PretrainedModels<'_>,
    pixels: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<u32>, String> {
    use crate::segmentation::cellpose::{segment, CellposeConfig, CellposeOnnxModel};

    let bytes = models
        .cellpose
        .ok_or("Cellpose model bytes were not supplied")?;
    // Python: np.asarray(image, dtype=np.float32), then a finite check.
    let image: Vec<f32> = pixels.iter().map(|&v| v as f32).collect();
    if !image.iter().all(|v| v.is_finite()) {
        return Err("Cellpose needs a finite real-valued nuclei image".into());
    }
    let model = CellposeOnnxModel::from_bytes(bytes.to_vec());
    Ok(segment(&model, &image, rows, cols, &CellposeConfig::default())?.labels)
}

#[cfg(not(feature = "cellpose-model"))]
fn run_cellpose(
    _: &PretrainedModels<'_>,
    _: &[f64],
    _: usize,
    _: usize,
) -> Result<Vec<u32>, String> {
    Err(feature_missing(PretrainedName::Cellpose))
}

#[cfg(feature = "splinedist-model")]
fn run_splinedist(
    models: &PretrainedModels<'_>,
    pixels: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<u32>, String> {
    use crate::segmentation::splinedist::{
        decode, load_phi_basis, SplineDistOnnxModel, SplineDistThresholds, CONTOUR_SAMPLES,
        CONTROL_POINTS,
    };

    let model_bytes = models
        .splinedist
        .ok_or("SplineDist model bytes were not supplied")?;
    let phi_bytes = models
        .splinedist_phi
        .ok_or("SplineDist phi basis bytes were not supplied")?;
    let (padded, padded_rows, padded_cols) = splinedist_normalize_and_pad(pixels, rows, cols);
    let phi = load_phi_basis(phi_bytes)?;
    let net = SplineDistOnnxModel::from_bytes(model_bytes.to_vec()).run_network(
        &padded,
        padded_rows,
        padded_cols,
        rows,
        cols,
    )?;
    Ok(decode(
        &net.prob,
        &net.coord_channels,
        net.ch_rows,
        net.ch_cols,
        &phi,
        CONTOUR_SAMPLES,
        CONTROL_POINTS,
        &SplineDistThresholds::from_shipped_model(),
        rows,
        cols,
    )?
    .labels)
}

#[cfg(not(feature = "splinedist-model"))]
fn run_splinedist(
    _: &PretrainedModels<'_>,
    _: &[f64],
    _: usize,
    _: usize,
) -> Result<Vec<u32>, String> {
    Err(feature_missing(PretrainedName::SplineDist))
}

#[allow(dead_code)]
fn feature_missing(name: PretrainedName) -> String {
    format!(
        "{name} is not available: this build lacks the `{}` Cargo feature",
        name.feature()
    )
}

// ----------------------------------------------------------- preprocessing

/// `numpy.percentile(values, q)` with the default `linear` method, for
/// ascending `sorted` float64 data and `q` in percent.
///
/// numpy computes the virtual index `(n - 1) * (q / 100)`, clamps it to the
/// array, and interpolates with a two-sided lerp: `a + (b - a) * t` when
/// `t < 0.5`, else `b - (b - a) * (1 - t)`.
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    let virtual_index = (n - 1) as f64 * (q / 100.0);
    if virtual_index >= (n - 1) as f64 {
        return sorted[n - 1];
    }
    if virtual_index <= 0.0 {
        return sorted[0];
    }
    let previous = virtual_index.floor();
    let gamma = virtual_index - previous;
    let a = sorted[previous as usize];
    let b = sorted[previous as usize + 1];
    let diff = b - a;
    if gamma >= 0.5 {
        b - diff * (1.0 - gamma)
    } else {
        a + diff * gamma
    }
}

/// `np.percentile(values, (q_low, q_high))` on float64 input.
fn percentile_pair(values: &[f64], q_low: f64, q_high: f64) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    (
        percentile_sorted(&sorted, q_low),
        percentile_sorted(&sorted, q_high),
    )
}

/// `_percentile_normalize`: 1/99.8 percentiles, `hi - lo + 1e-20`, no clip.
#[cfg(any(test, feature = "stardist-model"))]
fn percentile_normalize(values: &[f64]) -> Vec<f32> {
    let (lo, hi) = percentile_pair(values, 1.0, 99.8);
    let denominator = hi - lo + 1e-20;
    values
        .iter()
        .map(|&v| ((v - lo) / denominator) as f32)
        .collect()
}

/// `_instanseg_normalize`: 0.1/99.9 percentiles, `max(1e-6, hi - lo)`.
#[cfg(any(test, feature = "instanseg-model"))]
fn instanseg_normalize(values: &[f64]) -> Vec<f32> {
    let (lo, hi) = percentile_pair(values, 0.1, 99.9);
    let scale = f64::max(1e-6, hi - lo);
    values.iter().map(|&v| ((v - lo) / scale) as f32).collect()
}

/// `_splinedist_normalize`: 1/99.8 percentiles, `max(1e-20, hi - lo)`.
fn splinedist_normalize(values: &[f64]) -> Vec<f32> {
    let (lo, hi) = percentile_pair(values, 1.0, 99.8);
    let scale = f64::max(1e-20, hi - lo);
    values.iter().map(|&v| ((v - lo) / scale) as f32).collect()
}

/// `np.pad(mode="reflect")` source index for a position past the end of an
/// axis of length `len`; numpy reflects repeatedly when the pad is longer
/// than the axis, which is the same as a period of `2 * (len - 1)`.
fn reflect_after(index: usize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    if index < len {
        return index;
    }
    let period = 2 * (len - 1);
    let m = index % period;
    if m >= len {
        period - m
    } else {
        m
    }
}

/// `_splinedist_normalize_and_pad`: normalize with unpadded statistics,
/// then reflect-pad the bottom and right to a multiple of 16.
/// Returns `(padded, padded_rows, padded_cols)`.
#[cfg_attr(not(feature = "splinedist-model"), allow(dead_code))]
fn splinedist_normalize_and_pad(
    values: &[f64],
    rows: usize,
    cols: usize,
) -> (Vec<f32>, usize, usize) {
    let normalized = splinedist_normalize(values);
    let padded_rows = rows.next_multiple_of(SPLINEDIST_AXES_DIV_BY);
    let padded_cols = cols.next_multiple_of(SPLINEDIST_AXES_DIV_BY);
    if (padded_rows, padded_cols) == (rows, cols) {
        return (normalized, rows, cols);
    }
    let mut padded = Vec::with_capacity(padded_rows * padded_cols);
    for r in 0..padded_rows {
        let source_row = reflect_after(r, rows) * cols;
        for c in 0..padded_cols {
            padded.push(normalized[source_row + reflect_after(c, cols)]);
        }
    }
    (padded, padded_rows, padded_cols)
}

// ----------------------------------------------------------------- SHA-256

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (word, chunk) in w.iter_mut().zip(block.chunks_exact(4)) {
        *word = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(value);
    }
}

/// SHA-256 digest of `data`.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut blocks = data.chunks_exact(64);
    for block in &mut blocks {
        sha256_compress(&mut state, block);
    }
    // Padding: 0x80, zeros, then the bit length as a big-endian u64.
    let rest = blocks.remainder();
    let mut tail = [0u8; 128];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let tail_len = if rest.len() < 56 { 64 } else { 128 };
    let bit_length = (data.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_length.to_be_bytes());
    for block in tail[..tail_len].chunks_exact(64) {
        sha256_compress(&mut state, block);
    }
    let mut out = [0u8; 32];
    for (chunk, word) in out.chunks_exact_mut(4).zip(state) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Lowercase hex SHA-256 of `data` (what Python's `hexdigest()` returns).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    use fmt::Write as _;
    let mut text = String::with_capacity(64);
    for byte in sha256(data) {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn sha256_padding_boundaries_match_reference() {
        // Lengths around the 55/56/63/64-byte padding edges; digests from
        // Python's hashlib over bytes([i % 251 for i in range(n)]).
        let cases: [(usize, &str); 6] = [
            (
                55,
                "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59",
            ),
            (
                56,
                "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562",
            ),
            (
                63,
                "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488",
            ),
            (
                64,
                "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108",
            ),
            (
                119,
                "da18797ed7c3a777f0847f429724a2d8cd5138e6ed2895c3fa1a6d39d18f7ec6",
            ),
            (
                120,
                "f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c",
            ),
        ];
        for (n, expected) in cases {
            let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
            assert_eq!(sha256_hex(&data), expected, "length {n}");
        }
    }

    #[test]
    fn percentile_matches_numpy() {
        // (n, modulus, scale, q_low, q_high, numpy_low, numpy_high) from
        // np.percentile on a_i = ((i * 2654435761) % modulus) * scale - 100.
        #[allow(clippy::type_complexity)]
        let table: [(u64, u64, f64, f64, f64, f64, f64); 28] = [
            (1, 10007, 0.37, 1.0, 99.8, -100.0, -100.0),
            (1, 10007, 0.37, 0.1, 99.9, -100.0, -100.0),
            (1, 17, 1.0, 1.0, 99.8, -100.0, -100.0),
            (1, 17, 1.0, 0.1, 99.9, -100.0, -100.0),
            (2, 10007, 0.37, 1.0, 99.8, -66.8406, 3209.30812),
            (2, 10007, 0.37, 0.1, 99.9, -96.68406, 3212.6240600000006),
            (2, 17, 1.0, 1.0, 99.8, -99.99, -99.002),
            (2, 17, 1.0, 0.1, 99.9, -99.999, -99.001),
            (3, 10007, 0.37, 1.0, 99.8, -41.4142, 3214.3934),
            (3, 10007, 0.37, 0.1, 99.9, -94.14142, 3215.1667),
            (3, 17, 1.0, 1.0, 99.8, -99.98, -98.004),
            (3, 17, 1.0, 0.1, 99.9, -99.998, -98.002),
            (
                7,
                10007,
                0.37,
                1.0,
                99.8,
                -17.038600000000002,
                3211.3001999999997,
            ),
            (7, 10007, 0.37, 0.1, 99.9, -91.70385999999999, 3213.6201),
            (7, 17, 1.0, 1.0, 99.8, -99.94, -94.012),
            (7, 17, 1.0, 0.1, 99.9, -99.994, -94.006),
            (100, 10007, 0.37, 1.0, 99.8, -87.5458, 3547.1825000000003),
            (100, 10007, 0.37, 0.1, 99.9, -98.75458, 3551.7612500000005),
            (100, 17, 1.0, 1.0, 99.8, -100.0, -84.0),
            (100, 17, 1.0, 0.1, 99.9, -100.0, -84.0),
            (
                1000,
                10007,
                0.37,
                1.0,
                99.8,
                -62.304399999999994,
                3594.08814,
            ),
            (1000, 10007, 0.37, 0.1, 99.9, -95.93407, 3598.1540700000005),
            (1000, 17, 1.0, 1.0, 99.8, -100.0, -84.0),
            (1000, 17, 1.0, 0.1, 99.9, -100.0, -84.0),
            (5001, 10007, 0.37, 1.0, 99.8, -62.63, 3596.3),
            (5001, 10007, 0.37, 0.1, 99.9, -96.3, 3598.1500000000024),
            (5001, 17, 1.0, 1.0, 99.8, -100.0, -84.0),
            (5001, 17, 1.0, 0.1, 99.9, -100.0, -84.0),
        ];
        for (n, modulus, scale, q_low, q_high, want_lo, want_hi) in table {
            let data: Vec<f64> = (0..n)
                .map(|i| ((i * 2_654_435_761) % modulus) as f64 * scale - 100.0)
                .collect();
            let (lo, hi) = percentile_pair(&data, q_low, q_high);
            assert_eq!(
                (lo.to_bits(), hi.to_bits()),
                (want_lo.to_bits(), want_hi.to_bits()),
                "n={n} modulus={modulus} q=({q_low}, {q_high}): got ({lo:?}, {hi:?})"
            );
        }
    }

    #[test]
    fn reflect_pad_matches_numpy_reflect() {
        // np.pad(arange(5), (0, 11), mode="reflect")
        let got: Vec<usize> = (0..16).map(|i| reflect_after(i, 5)).collect();
        assert_eq!(got, [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]);
        // A length-1 axis pads with its only value.
        assert_eq!(reflect_after(15, 1), 0);
        // Already-aligned images are returned untouched.
        let values: Vec<f64> = (0..16 * 32).map(f64::from).collect();
        let (padded, r, c) = splinedist_normalize_and_pad(&values, 16, 32);
        assert_eq!((r, c, padded.len()), (16, 32, 16 * 32));
        let (padded, r, c) = splinedist_normalize_and_pad(&values[..5 * 7], 5, 7);
        assert_eq!((r, c, padded.len()), (16, 16, 256));
    }

    #[test]
    fn instanseg_scale_floor_applies_to_flat_images() {
        let flat = vec![7.0; 12];
        assert!(instanseg_normalize(&flat).iter().all(|&v| v == 0.0));
        assert!(percentile_normalize(&flat).iter().all(|&v| v == 0.0));
        assert!(splinedist_normalize(&flat).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn names_round_trip() {
        for name in PretrainedName::ALL {
            assert_eq!(name.as_str().parse::<PretrainedName>(), Ok(name));
            assert_eq!(name.to_string(), name.as_str());
        }
        assert!("unet".parse::<PretrainedName>().is_err());
        assert_eq!(PretrainedName::StarDist.default_parameters().len(), 2);
        assert!(PretrainedName::Cellpose.default_parameters().is_empty());
    }

    fn params(items: &[(&str, f64)]) -> BTreeMap<String, f64> {
        items.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    #[test]
    fn parameters_are_checked() {
        let stardist = PretrainedName::StarDist;
        assert_eq!(
            resolve_parameters(stardist, &BTreeMap::new()),
            Ok((STARDIST_DEFAULT_PROB_THRESH, STARDIST_DEFAULT_NMS_THRESH))
        );
        assert_eq!(
            resolve_parameters(
                stardist,
                &params(&[("prob_thresh", 0.6), ("cells_distance_to_dilate", 10.0)])
            ),
            Ok((0.6, STARDIST_DEFAULT_NMS_THRESH))
        );
        for bad in [
            params(&[("prob_thresh", f64::NAN)]),
            params(&[("prob_thresh", 1.5)]),
            params(&[("nms_thresh", -0.1)]),
            params(&[("min_size", 15.0)]),
        ] {
            assert!(resolve_parameters(stardist, &bad).is_err(), "{bad:?}");
        }
        for name in [
            PretrainedName::InstanSeg,
            PretrainedName::Cellpose,
            PretrainedName::SplineDist,
        ] {
            assert_eq!(
                resolve_parameters(name, &BTreeMap::new()).map(|_| ()),
                Ok(())
            );
            let err = resolve_parameters(name, &params(&[("prob_thresh", 0.5)])).unwrap_err();
            assert!(
                err.contains("prob_thresh") && err.contains("frozen"),
                "{err}"
            );
        }
    }

    #[test]
    fn missing_and_corrupt_models_are_rejected() {
        let empty = PretrainedModels::new();
        for name in PretrainedName::ALL {
            let err = empty.verify(name).unwrap_err();
            assert!(err.contains("not supplied"), "{name}: {err}");
        }
        let junk = [1u8, 2, 3];
        let err = PretrainedModels::new()
            .with_stardist(&junk)
            .verify(PretrainedName::StarDist)
            .unwrap_err();
        assert!(err.contains("checksum mismatch"), "{err}");
        let err = PretrainedModels::new()
            .with_instanseg(&junk, &junk)
            .verify(PretrainedName::InstanSeg)
            .unwrap_err();
        assert!(err.contains("InstanSeg fcn"), "{err}");
    }

    #[test]
    fn run_nuclei_validates_inputs_before_inference() {
        let models = PretrainedModels::new();
        let none = BTreeMap::new();
        for name in PretrainedName::ALL {
            if !name.is_available() {
                let err = run_nuclei(name, &models, &[0.0; 4], 2, 2, &none).unwrap_err();
                assert!(err.contains(name.feature()), "{err}");
                continue;
            }
            assert!(run_nuclei(name, &models, &[0.0; 3], 2, 2, &none)
                .unwrap_err()
                .contains("rows * cols"));
            assert!(run_nuclei(name, &models, &[], 0, 2, &none)
                .unwrap_err()
                .contains("nonempty"));
            assert!(
                run_nuclei(name, &models, &[0.0, f64::NAN, 0.0, 0.0], 2, 2, &none)
                    .unwrap_err()
                    .contains("finite")
            );
            assert!(run_nuclei(name, &models, &[0.0; 4], 2, 2, &none)
                .unwrap_err()
                .contains("not supplied"));
        }
    }
}
