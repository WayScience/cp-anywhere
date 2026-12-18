//! Typed-array bindings for the shared feature projection.

use cp_anywhere::projection::{project, rank_features, Method, Projection, UmapParams};
use wasm_bindgen::prelude::*;

/// A projection of a table to two dimensions. `coordinates` is a flat
/// `Float64Array` of `(x, y)` pairs, one per row.
#[wasm_bindgen]
pub struct FeatureProjection {
    inner: Projection,
}

#[wasm_bindgen]
impl FeatureProjection {
    #[wasm_bindgen(getter)]
    pub fn coordinates(&self) -> Vec<f64> {
        self.inner.coords.clone()
    }

    /// Input columns that were used.
    #[wasm_bindgen(getter)]
    pub fn kept(&self) -> Vec<u32> {
        self.inner.kept.iter().map(|&c| c as u32).collect()
    }

    /// Kept columns, the best match to the plot axes first.
    #[wasm_bindgen(getter)]
    pub fn ranked(&self) -> Vec<u32> {
        self.inner.ranked.iter().map(|&c| c as u32).collect()
    }

    /// Share of variance on each axis, or an empty array for UMAP.
    #[wasm_bindgen(getter)]
    pub fn explained(&self) -> Vec<f64> {
        self.inner.explained.map(|e| e.to_vec()).unwrap_or_default()
    }

    /// The fitted UMAP curve `[a, b]`, or an empty array for PCA.
    #[wasm_bindgen(getter)]
    pub fn curve(&self) -> Vec<f64> {
        self.inner
            .curve
            .map(|(a, b)| vec![a, b])
            .unwrap_or_default()
    }

    #[wasm_bindgen(getter)]
    pub fn epochs(&self) -> Option<u32> {
        self.inner.epochs.map(|e| e as u32)
    }

    #[wasm_bindgen(getter)]
    pub fn neighbors(&self) -> Option<u32> {
        self.inner.neighbors.map(|n| n as u32)
    }
}

/// A whole number from `low` to `high`. Arguments arrive as `f64` so a
/// fraction or an out-of-range value is refused, not silently coerced.
fn whole(value: f64, name: &str, low: f64, high: f64) -> Result<usize, JsValue> {
    if !value.is_finite() || value.fract() != 0.0 || value < low || value > high {
        return Err(JsValue::from_str(&format!(
            "{name} must be an integer from {low} to {high}"
        )));
    }
    Ok(value as usize)
}

fn table(data: &[f64], columns: f64) -> Result<(usize, usize), JsValue> {
    let columns = whole(columns, "columns", 1.0, 1e7)?;
    if data.len() % columns != 0 {
        return Err(JsValue::from_str(&format!(
            "{} values do not divide into {columns} columns",
            data.len()
        )));
    }
    Ok((data.len() / columns, columns))
}

/// `projectFeatures(data, columns, method, nNeighbors, minDist, nEpochs, seed)`
/// places the rows of a row-major table on a plane. `method` is `"umap"` or
/// `"pca"`; `nEpochs` of 0 picks the default.
#[wasm_bindgen(js_name = projectFeatures)]
pub fn project_features(
    data: &[f64],
    columns: f64,
    method: &str,
    n_neighbors: f64,
    min_dist: f64,
    n_epochs: f64,
    seed: f64,
) -> Result<FeatureProjection, JsValue> {
    let (rows, columns) = table(data, columns)?;
    let method = match method {
        "pca" => Method::Pca,
        "umap" => Method::Umap(UmapParams {
            n_neighbors: whole(n_neighbors, "nNeighbors", 0.0, 1e6)?,
            min_dist,
            n_epochs: match whole(n_epochs, "nEpochs", 0.0, 1e6)? {
                0 => None,
                epochs => Some(epochs),
            },
            seed: whole(seed, "seed", 0.0, f64::from(u32::MAX))? as u32,
        }),
        other => {
            return Err(JsValue::from_str(&format!(
                "method must be \"umap\" or \"pca\", got {other:?}"
            )))
        }
    };
    project(data, rows, columns, &method)
        .map(|inner| FeatureProjection { inner })
        .map_err(|message| JsValue::from_str(&message))
}

/// `rankFeatures(data, columns, coordinates)` ranks the table's columns by how
/// well each tracks the two coordinate axes, best first.
#[wasm_bindgen(js_name = rankFeatures)]
pub fn rank_by_axes(data: &[f64], columns: f64, coordinates: &[f64]) -> Result<Vec<u32>, JsValue> {
    let (rows, columns) = table(data, columns)?;
    rank_features(data, rows, columns, coordinates)
        .map(|ranked| ranked.into_iter().map(|c| c as u32).collect())
        .map_err(|message| JsValue::from_str(&message))
}
