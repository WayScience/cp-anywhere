//! WASM binding for per-object image crops and exact masks, as table bytes.

use cp_anywhere::object_export::{export_json, ObjectTable};
use wasm_bindgen::prelude::*;

/// The rows of one export. `summaryJson` holds everything but the bytes: the
/// image id, channels, image column name, and each row's scope, object id, box
/// and area. `imageBlob(i)` and `maskBlob(i)` are row `i`'s bytes, ready to
/// insert into a BLOB column.
#[wasm_bindgen]
pub struct ObjectCropTable {
    table: ObjectTable,
}

#[wasm_bindgen]
impl ObjectCropTable {
    #[wasm_bindgen(getter, js_name = rowCount)]
    pub fn row_count(&self) -> usize {
        self.table.rows.len()
    }

    #[wasm_bindgen(getter, js_name = summaryJson)]
    pub fn summary_json(&self) -> String {
        self.table.summary_json()
    }

    #[wasm_bindgen(js_name = imageBlob)]
    pub fn image_blob(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        self.row(index).map(|row| row.image.clone())
    }

    #[wasm_bindgen(js_name = maskBlob)]
    pub fn mask_blob(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        self.row(index).map(|row| row.mask_rle.clone())
    }
}

impl ObjectCropTable {
    fn row(&self, index: usize) -> Result<&cp_anywhere::object_export::ObjectRow, JsValue> {
        self.table.rows.get(index).ok_or_else(|| {
            JsValue::from_str(&format!(
                "row {index} is out of range for {} rows",
                self.table.rows.len()
            ))
        })
    }
}

/// `exportObjectCrops(requestJson, pixels, labels)`: crops and exact masks for
/// the requested objects. `pixels` holds each channel's little-endian samples
/// back to back, as bytes; `labels` holds each scope's label plane back to back.
/// The request names the image, size, format (`jpeg`, `png`, `tiff` or `apr`),
/// channels (name and dtype) and scopes (name and object ids). Use `jpeg_quality`
/// for JPEG or `apr_tolerance` for CPA-APR (default 0, lossless).
#[wasm_bindgen(js_name = exportObjectCrops)]
pub fn export_object_crops(
    request_json: &str,
    pixels: &[u8],
    labels: &[u32],
) -> Result<ObjectCropTable, JsValue> {
    export_json(request_json, pixels, labels)
        .map(|table| ObjectCropTable { table })
        .map_err(|error| JsValue::from_str(&error))
}
