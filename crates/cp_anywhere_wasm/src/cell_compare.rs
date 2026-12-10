//! WASM binding for the whole-cell boundary checks and comparison.

use cp_anywhere::autosegment::cell_compare;
use wasm_bindgen::prelude::*;

/// `cellFieldChecks(cells, nuclei, image, rows, cols, reachPx, spacing)`: the
/// per-cell checks for one field as JSON. Label planes and the finite image are
/// flattened row-major. Missing values are `null`.
#[wasm_bindgen(js_name = cellFieldChecks)]
pub fn cell_field_checks(
    cells: Vec<u32>,
    nuclei: Vec<u32>,
    image: Vec<f64>,
    rows: usize,
    cols: usize,
    reach_px: usize,
    spacing: f64,
) -> Result<String, JsValue> {
    cell_compare::field_checks_json(&cells, &nuclei, &image, rows, cols, reach_px, spacing)
        .map_err(|error| JsValue::from_str(&error))
}

/// `cellReferenceMatches(predicted, reference, rows, cols)`: how each reference
/// cell fared, as JSON.
#[wasm_bindgen(js_name = cellReferenceMatches)]
pub fn cell_reference_matches(
    predicted: Vec<u32>,
    reference: Vec<u32>,
    rows: usize,
    cols: usize,
) -> Result<String, JsValue> {
    cell_compare::reference_matches_json(&predicted, &reference, rows, cols)
        .map_err(|error| JsValue::from_str(&error))
}

/// Pool per-field checks, judge each candidate, and recommend. JSON in and out.
#[wasm_bindgen(js_name = assembleCellComparison)]
pub fn assemble_cell_comparison(request_json: &str) -> Result<String, JsValue> {
    cell_compare::assemble_json(request_json).map_err(|error| JsValue::from_str(&error))
}

/// Segment, check and compare whole-cell candidates. JSON in and out.
#[wasm_bindgen(js_name = compareCellCandidates)]
pub fn compare_cell_candidates(request_json: &str) -> Result<String, JsValue> {
    cell_compare::compare_json(request_json).map_err(|error| JsValue::from_str(&error))
}
