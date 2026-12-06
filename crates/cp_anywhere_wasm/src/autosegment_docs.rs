//! Browser bindings for AutoSegment's review, report, and segmentation-config
//! documents. Each export is one call into `cp_anywhere::autosegment::documents`,
//! so the browser runs the same code as Python and Rust.
//!
//! Pass JSON text, not parsed objects, when numbers like `1.0` must stay
//! floats: `JSON.stringify` writes `1.0` as `1`.

use cp_anywhere::autosegment::documents;
use wasm_bindgen::prelude::*;

/// `renderReport(evidenceJson, reviewJson)`: the self-contained HTML report.
#[wasm_bindgen(js_name = renderReport)]
pub fn render_report(evidence_json: &str, review_json: &str) -> Result<String, JsValue> {
    documents::render_report_json(evidence_json, review_json)
        .map_err(|error| JsValue::from_str(&error))
}

/// `reviewApply(reviewJson, opJson)`: apply one decision, return the new
/// `review.json` text. The op carries its own `timestamp`.
#[wasm_bindgen(js_name = reviewApply)]
pub fn review_apply(review_json: &str, op_json: &str) -> Result<String, JsValue> {
    documents::review_apply_json(review_json, op_json).map_err(|error| JsValue::from_str(&error))
}

/// `newReview(mode, status)`: the `review.json` text for a fresh record.
#[wasm_bindgen(js_name = newReview)]
pub fn new_review(mode: &str, status: &str) -> Result<String, JsValue> {
    let mode = documents::parse_review_mode(mode).map_err(|error| JsValue::from_str(&error))?;
    Ok(documents::new_review_json(mode, status))
}

/// `segmentationConfigJson(payloadJson)`: the `segmentation-config.json` text.
#[wasm_bindgen(js_name = segmentationConfigJson)]
pub fn segmentation_config_json(payload_json: &str) -> Result<String, JsValue> {
    documents::config_json_json(payload_json).map_err(|error| JsValue::from_str(&error))
}

/// `segmentationConfigJsonFor(payloadJson, configurationJson)`: as
/// `segmentationConfigJson`, with `cppipe_settings` taken from the saved
/// configuration (pass `"null"` when nothing was selected).
#[wasm_bindgen(js_name = segmentationConfigJsonFor)]
pub fn segmentation_config_json_for(
    payload_json: &str,
    configuration_json: &str,
) -> Result<String, JsValue> {
    documents::config_json_for_configuration_json(payload_json, configuration_json)
        .map_err(|error| JsValue::from_str(&error))
}

/// `exportCppipe(configurationJson)`: the seed `.cppipe` text with the
/// selected settings written in.
#[wasm_bindgen(js_name = exportCppipe)]
pub fn export_cppipe(configuration_json: &str) -> Result<String, JsValue> {
    cp_anywhere::autosegment::export_cppipe_json(configuration_json)
        .map_err(|error| JsValue::from_str(&error))
}

/// `capabilityLadder(requestJson)`: score a saved classical selection against
/// reference labels after each cumulative policy change.
#[wasm_bindgen(js_name = capabilityLadder)]
pub fn capability_ladder(request_json: &str) -> Result<String, JsValue> {
    cp_anywhere::autosegment::ladder::capability_ladder_json(request_json)
        .map_err(|error| JsValue::from_str(&error))
}
