//! Bit-for-bit agreement with the cross-runtime projection fixture.
//!
//! `projection_cases.json` is written from this kernel through the Python
//! binding (`generate_cases.py`); the same file is replayed by the Python
//! tests and by `scripts/wasm/check_projection.mjs` in a WebAssembly build.

use cp_anywhere::projection::{project, Method, UmapParams};
use serde_json::Value;

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn indexes(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

#[test]
fn every_case_reproduces_the_fixture_exactly() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/projection/projection_cases.json")).unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let rows = case["rows"].as_u64().unwrap() as usize;
        let cols = case["cols"].as_u64().unwrap() as usize;
        let request = &case["request"];
        let method = if request["method"] == "pca" {
            Method::Pca
        } else {
            let defaults = UmapParams::default();
            Method::Umap(UmapParams {
                n_neighbors: request["n_neighbors"]
                    .as_u64()
                    .map_or(defaults.n_neighbors, |v| v as usize),
                min_dist: request["min_dist"].as_f64().unwrap_or(defaults.min_dist),
                n_epochs: request["n_epochs"].as_u64().map(|v| v as usize),
                seed: request["seed"].as_u64().map_or(defaults.seed, |v| v as u32),
            })
        };
        let projection = project(&floats(&case["data"]), rows, cols, &method).unwrap();
        assert_eq!(
            bits(&projection.coords),
            bits(&floats(&case["coordinates"])),
            "{name}: coordinates"
        );
        assert_eq!(projection.kept, indexes(&case["kept"]), "{name}: kept");
        assert_eq!(
            projection.ranked,
            indexes(&case["ranked"]),
            "{name}: ranked"
        );
        assert_eq!(
            projection.epochs,
            case["epochs"].as_u64().map(|v| v as usize),
            "{name}: epochs"
        );
        assert_eq!(
            projection.neighbors,
            case["neighbors"].as_u64().map(|v| v as usize),
            "{name}: neighbors"
        );
        let explained = projection.explained.map(|e| bits(&e));
        let want_explained = case["explained"]
            .as_array()
            .map(|_| bits(&floats(&case["explained"])));
        assert_eq!(explained, want_explained, "{name}: explained variance");
        let curve = projection.curve.map(|(a, b)| bits(&[a, b]));
        let want_curve = case["curve"]
            .as_array()
            .map(|_| bits(&floats(&case["curve"])));
        assert_eq!(curve, want_curve, "{name}: curve");
    }
}
