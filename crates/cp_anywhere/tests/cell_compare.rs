//! The whole-cell boundary checks and comparison against the shared fixture.
//!
//! Expected values come from the NumPy specification in
//! `scripts/parity/cell_boundary_reference.py`, except the end-to-end case,
//! which the native core generated so every runtime can be held to it.

#![cfg(feature = "pipeline")]

use cp_anywhere::autosegment::cell_compare::{
    assemble_json, compare_json, field_checks_json, reference_matches_json,
};
use serde_json::Value;

const RTOL: f64 = 1e-9;
const ATOL: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/cell_compare/cell_compare.json"
    ))
    .unwrap()
}

/// Strings, booleans and nulls must match exactly; numbers within tolerance.
fn assert_same(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(e)) => {
            let (a, e) = (a.as_f64().unwrap(), e.as_f64().unwrap());
            assert!((a - e).abs() <= ATOL + RTOL * e.abs(), "{path}: {a} != {e}");
        }
        (Value::Array(a), Value::Array(e)) => {
            assert_eq!(a.len(), e.len(), "{path}: length");
            for (i, (a, e)) in a.iter().zip(e).enumerate() {
                assert_same(a, e, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(e)) => {
            let keys = |m: &serde_json::Map<String, Value>| {
                m.keys().cloned().collect::<std::collections::BTreeSet<_>>()
            };
            assert_eq!(keys(a), keys(e), "{path}: keys");
            for (key, value) in e {
                assert_same(&a[key], value, &format!("{path}.{key}"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

fn plane(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

fn pixels(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn size(case: &Value, key: &str) -> usize {
    usize::try_from(case[key].as_u64().unwrap()).unwrap()
}

#[test]
fn field_checks_match_the_numpy_specification() {
    for case in fixture()["field_checks"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let actual = field_checks_json(
            &plane(&case["cells"]),
            &plane(&case["nuclei"]),
            &pixels(&case["image"]),
            size(case, "rows"),
            size(case, "cols"),
            size(case, "reach_px"),
            case["spacing"].as_f64().unwrap(),
        )
        .unwrap();
        assert_same(
            &serde_json::from_str(&actual).unwrap(),
            &case["expected"],
            name,
        );
    }
}

#[test]
fn reference_matches_agree_with_the_numpy_specification() {
    for case in fixture()["reference_matches"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let actual = reference_matches_json(
            &plane(&case["predicted"]),
            &plane(&case["reference"]),
            size(case, "rows"),
            size(case, "cols"),
        )
        .unwrap();
        assert_same(
            &serde_json::from_str(&actual).unwrap(),
            &case["expected"],
            name,
        );
    }
}

#[test]
fn comparison_assembly_matches_the_independent_specification() {
    for case in fixture()["assemble"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let actual = assemble_json(&case["request"].to_string()).unwrap();
        assert_same(
            &serde_json::from_str(&actual).unwrap(),
            &case["expected"],
            name,
        );
    }
}

#[test]
fn end_to_end_comparison_matches_the_golden_output() {
    let case = &fixture()["compare"];
    let actual = compare_json(&case["request"].to_string()).unwrap();
    assert_same(
        &serde_json::from_str(&actual).unwrap(),
        &case["expected"],
        "compare",
    );
}

#[test]
fn fixed_nuclei_comparison_matches_the_golden_output() {
    let case = &fixture()["compare_fixed_nuclei"];
    let actual = compare_json(&case["request"].to_string()).unwrap();
    assert_same(
        &serde_json::from_str(&actual).unwrap(),
        &case["expected"],
        "compare_fixed_nuclei",
    );
}

#[test]
fn fixed_nuclei_must_fit_the_fields() {
    let mut request = fixture()["compare_fixed_nuclei"]["request"].clone();
    request["fixed_nuclei"] = serde_json::json!([[0, 1]]);
    assert!(compare_json(&request.to_string()).is_err());
    request["fixed_nuclei"][0] = serde_json::json!([]);
    assert!(compare_json(&request.to_string()).is_err());
}

#[test]
fn bad_requests_are_errors_not_panics() {
    let case = &fixture()["assemble"][0]["request"];
    let mut two_baselines = case.clone();
    two_baselines["candidates"][1]["is_baseline"] = Value::Bool(true);
    assert!(assemble_json(&two_baselines.to_string()).is_err());
    assert!(assemble_json("{}").is_err());
    assert!(compare_json("{}").is_err());
}
