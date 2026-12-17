//! Typed-array bindings for the shared APR codec.

use cp_anywhere::apr::{encode, AprImage};
use wasm_bindgen::prelude::*;

/// Encode a plane (Y, X) or volume (Z, Y, X) in C order as CPA-APR bytes.
#[wasm_bindgen(js_name = encodeApr)]
pub fn encode_apr(shape: &[u32], samples: &[u16], tolerance: f64) -> Result<Vec<u8>, JsValue> {
    encode(shape, samples, uint16(tolerance, "tolerance")?).map_err(error)
}

/// Read JSON with the original shape, tolerance, and particle count.
#[wasm_bindgen(js_name = inspectApr)]
pub fn inspect_apr(data: &[u8]) -> Result<String, JsValue> {
    let image = AprImage::from_bytes(data).map_err(error)?;
    Ok(serde_json::json!({
        "shape": image.shape(),
        "tolerance": image.tolerance(),
        "particle_count": image.particle_count(),
    })
    .to_string())
}

/// Reconstruct the uint16 samples in C order. Read dimensions with inspectApr.
#[wasm_bindgen(js_name = decodeApr)]
pub fn decode_apr(data: &[u8]) -> Result<Vec<u16>, JsValue> {
    AprImage::from_bytes(data)
        .and_then(|image| image.reconstruct())
        .map_err(error)
}

/// Label face-connected particles at or above a uint16 threshold.
#[wasm_bindgen(js_name = segmentApr)]
pub fn segment_apr(data: &[u8], threshold: f64) -> Result<Vec<u32>, JsValue> {
    let threshold = uint16(threshold, "threshold")?;
    AprImage::from_bytes(data)
        .and_then(|image| image.segment(threshold))
        .map_err(error)
}

fn uint16(value: f64, name: &str) -> Result<u16, JsValue> {
    if !(0.0..=f64::from(u16::MAX)).contains(&value) || value.fract() != 0.0 {
        return Err(JsValue::from_str(&format!(
            "{name} must be an integer in [0, 65535]"
        )));
    }
    Ok(value as u16)
}

fn error(message: String) -> JsValue {
    JsValue::from_str(&message)
}
