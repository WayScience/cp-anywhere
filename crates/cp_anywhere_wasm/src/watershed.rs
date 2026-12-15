use cp_anywhere::segmentation::watershed::{marker_watershed, MarkerWatershedOptions};
use wasm_bindgen::prelude::*;

/// Run basic 3D Distance Watershed on a flat grayscale ZYX volume.
#[wasm_bindgen(js_name = distanceWatershed)]
pub fn distance_watershed_volume(
    surface: &[f64],
    shape: &[u32],
    footprint: usize,
    downsample: Option<u32>,
    float32: Option<bool>,
) -> Result<Vec<u32>, JsValue> {
    let [depth, rows, cols] = shape else {
        return Err(JsValue::from_str(
            "distanceWatershed requires a 3D ZYX shape",
        ));
    };
    let shape = [*depth as usize, *rows as usize, *cols as usize];
    cp_anywhere::segmentation::distance_watershed::distance_watershed_with_options(
        surface,
        &shape,
        footprint,
        downsample.unwrap_or(1) as usize,
        float32.unwrap_or(false),
    )
    .map_err(|error| JsValue::from_str(&error))
}

/// Run marker Watershed on row-major ZYX typed arrays. Nonzero mask bytes
/// are included; omit the mask to flood the entire volume.
#[wasm_bindgen(js_name = markerWatershed)]
pub fn marker_watershed_volume(
    surface: &[f64],
    markers: &[u32],
    shape: &[u32],
    mask: Option<Vec<u8>>,
    connectivity: usize,
    compactness: f64,
    watershed_line: bool,
) -> Result<Vec<u32>, JsValue> {
    let [depth, rows, cols] = shape else {
        return Err(JsValue::from_str("markerWatershed requires a 3D ZYX shape"));
    };
    let shape = [*depth as usize, *rows as usize, *cols as usize];
    let mask = mask.map(|data| data.into_iter().map(|v| v != 0).collect::<Vec<_>>());
    let options = MarkerWatershedOptions {
        connectivity,
        compactness,
        watershed_line,
    };
    marker_watershed(surface, markers, mask.as_deref(), &shape, options)
        .map_err(|error| JsValue::from_str(&error))
}
