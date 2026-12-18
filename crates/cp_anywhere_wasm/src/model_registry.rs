//! WebAssembly bindings for the model registry. Only compiled with the
//! `cellpose-model` feature (the npm build enables it through `pretrained`).
//!
//! The browser hands over model files as bytes it read itself; nothing is
//! fetched, and no path is ever read. Stage each artifact with `stageArtifact`,
//! then call `register` with the manifest text, which takes the staged bytes.
//! Errors are thrown as text that starts with `[code]`, the same codes Python
//! and Rust use.

use cp_anywhere::model_registry::{
    ModelLimits, ModelRegistry as Registry, ModelSegmentation as Segmentation, SegmentSettings,
};
use wasm_bindgen::prelude::*;

fn thrown(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

/// A set of registered models. Create one per page (or per worker).
#[wasm_bindgen]
pub struct ModelRegistry {
    inner: Registry,
    staged: Vec<(String, Vec<u8>)>,
}

#[wasm_bindgen]
impl ModelRegistry {
    /// `0` for any limit keeps its default.
    #[wasm_bindgen(constructor)]
    pub fn new(max_models: u32, max_pixels: f64, max_artifact_bytes: f64) -> ModelRegistry {
        let defaults = ModelLimits::default();
        let pick = |value: f64, default: usize| {
            if value >= 1.0 && value.is_finite() {
                value as usize
            } else {
                default
            }
        };
        ModelRegistry {
            inner: Registry::with_limits(ModelLimits {
                max_models: pick(f64::from(max_models), defaults.max_models),
                max_pixels: pick(max_pixels, defaults.max_pixels),
                max_artifact_bytes: pick(max_artifact_bytes, defaults.max_artifact_bytes),
                ..defaults
            }),
            staged: Vec::new(),
        }
    }

    /// Hold a model file's bytes under the manifest's artifact key
    /// (`"network"`) until the next `register`.
    #[wasm_bindgen(js_name = stageArtifact)]
    pub fn stage_artifact(&mut self, name: &str, bytes: Vec<u8>) {
        self.staged.retain(|(staged, _)| staged != name);
        self.staged.push((name.to_owned(), bytes));
    }

    /// Drop anything staged.
    #[wasm_bindgen(js_name = clearStaged)]
    pub fn clear_staged(&mut self) {
        self.staged.clear();
    }

    /// Register a model from its manifest text and the staged artifacts. The
    /// staged bytes are released whether or not registration succeeds. Returns
    /// the model's info as JSON.
    pub fn register(&mut self, manifest_json: &str) -> Result<String, JsValue> {
        let staged = std::mem::take(&mut self.staged);
        let views: Vec<(&str, &[u8])> = staged
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        self.inner
            .register(manifest_json, &views)
            .map(|info| info.to_json())
            .map_err(thrown)
    }

    /// Register the bundled `nuclei` model from its pinned ONNX bytes.
    #[wasm_bindgen(js_name = registerBuiltinNuclei)]
    pub fn register_builtin_nuclei(&mut self, onnx: Vec<u8>) -> Result<String, JsValue> {
        self.inner
            .register_builtin_nuclei(&onnx)
            .map(|info| info.to_json())
            .map_err(thrown)
    }

    /// Every registered model, as a JSON list.
    #[wasm_bindgen(js_name = modelsJson)]
    pub fn models_json(&self) -> String {
        self.inner.list_json()
    }

    /// One model's info as JSON; `digest` is needed when an id has several networks.
    #[wasm_bindgen(js_name = getJson)]
    pub fn get_json(&self, model_id: &str, digest: Option<String>) -> Result<String, JsValue> {
        self.inner
            .get(model_id, digest.as_deref())
            .map(|info| info.to_json())
            .map_err(thrown)
    }

    /// Segment one image (`Float32Array`, row-major). `settingsJson` names the
    /// model and any settings that differ from its manifest.
    pub fn segment(
        &self,
        settings_json: &str,
        primary: Vec<f32>,
        secondary: Option<Vec<f32>>,
        rows: u32,
        cols: u32,
    ) -> Result<ModelSegmentation, JsValue> {
        let settings = SegmentSettings::from_json(settings_json).map_err(thrown)?;
        self.inner
            .segment(
                &settings,
                &primary,
                secondary.as_deref(),
                rows as usize,
                cols as usize,
            )
            .map(|inner| ModelSegmentation { inner })
            .map_err(thrown)
    }

    /// Segment, then compare with labels you trust. Returns the report as JSON.
    #[wasm_bindgen(js_name = checkReference)]
    pub fn check_reference(
        &self,
        settings_json: &str,
        primary: Vec<f32>,
        secondary: Option<Vec<f32>>,
        rows: u32,
        cols: u32,
        expected: Vec<u32>,
    ) -> Result<String, JsValue> {
        let settings = SegmentSettings::from_json(settings_json).map_err(thrown)?;
        self.inner
            .check_reference(
                &settings,
                &primary,
                secondary.as_deref(),
                rows as usize,
                cols as usize,
                &expected,
            )
            .map(|report| report.to_json())
            .map_err(thrown)
    }
}

/// Labels from one run. `labels` is a row-major `Uint32Array`, 0 for
/// background and consecutive from 1; `effective` is the settings the run used,
/// as JSON, to save with the result.
#[wasm_bindgen]
pub struct ModelSegmentation {
    inner: Segmentation,
}

#[wasm_bindgen]
impl ModelSegmentation {
    #[wasm_bindgen(getter)]
    pub fn labels(&self) -> Vec<u32> {
        self.inner.labels.clone()
    }

    #[wasm_bindgen(getter, js_name = objectCount)]
    pub fn object_count(&self) -> u32 {
        self.inner.object_count
    }

    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> u32 {
        self.inner.rows as u32
    }

    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> u32 {
        self.inner.cols as u32
    }

    #[wasm_bindgen(getter)]
    pub fn effective(&self) -> String {
        self.inner.effective.to_json()
    }
}
