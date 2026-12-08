use std::collections::BTreeMap;

use cp_anywhere::image_quality_summary::summarize_thresholds;
use wasm_bindgen::prelude::*;

/// Return experiment threshold Mean, Median and Std as JSON with the exact
/// CellProfiler column names. Concatenate each named column's threshold series
/// in `values`, in `column_names` order, with one entry in `column_lengths` per
/// series. Nonfinite inputs are ignored. An all-nonfinite or empty series yields
/// `{"nonfinite":"NaN"}` for each statistic.
#[wasm_bindgen(js_name = summarizeImageQualityThresholds)]
pub fn summarize_image_quality_thresholds(
    column_names: Vec<String>,
    column_lengths: Vec<u32>,
    values: Vec<f64>,
) -> Result<String, JsValue> {
    if column_names.len() != column_lengths.len() {
        return Err(JsValue::from_str(
            "expected one length per threshold column",
        ));
    }
    let length_error = || JsValue::from_str("threshold column lengths do not match the values");
    let mut columns = BTreeMap::new();
    let mut remaining = values.as_slice();
    for (name, len) in column_names.into_iter().zip(column_lengths) {
        let (series, rest) = remaining
            .split_at_checked(len as usize)
            .ok_or_else(length_error)?;
        if columns.insert(name, series.to_vec()).is_some() {
            return Err(JsValue::from_str("duplicate threshold column"));
        }
        remaining = rest;
    }
    if !remaining.is_empty() {
        return Err(length_error());
    }
    let result = summarize_thresholds(&columns).map_err(|e| JsValue::from_str(&e))?;
    let wire: serde_json::Map<_, _> = result
        .into_iter()
        .map(|(key, value)| (key, super::encode_float(value)))
        .collect();
    Ok(serde_json::Value::Object(wire).to_string())
}
