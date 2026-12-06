//! Byte-for-byte checks of the Rust `.cppipe` AutoSegment seed against the
//! Python oracle (`cp_anywhere._autosegment_cppipe`).
//!
//! The module under test is compiled straight from its source file so this
//! test works before (and after) `mod cppipe_seed;` is added to
//! `autosegment/mod.rs`. Regenerate the oracle with
//! `tests/data/cppipe_seed_oracle/gen_cppipe_seed_oracle.py`.
#![cfg(feature = "pipeline")]
#![allow(dead_code)]

/// Gives the included module the `crate::autosegment::...` paths it uses in the
/// library.
mod autosegment {
    pub use cp_anywhere::autosegment::*;
}

#[path = "../src/autosegment/cppipe_seed.rs"]
mod cppipe_seed;

use cp_anywhere::autosegment::{ObjectPolicy, Parameters};
use cppipe_seed::{load, seeded_settings, write, write_settings, CppipeSeed, Setting, Settings};
use serde_json::Value;
use std::collections::BTreeMap;
use std::{fs, path::Path};

fn oracle() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/cppipe_seed_oracle/cppipe_seed_oracle.json");
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn input<'a>(oracle: &'a Value, name: &str) -> &'a str {
    oracle["inputs"][name].as_str().unwrap()
}

/// Python file iteration with `newline=""`: lines end in LF, CRLF or CR.
fn split_lines(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let (mut lines, mut start, mut i) = (Vec::new(), 0, 0);
    while i < bytes.len() {
        let end = match bytes[i] {
            b'\n' => i + 1,
            b'\r' if bytes.get(i + 1) == Some(&b'\n') => i + 2,
            b'\r' => i + 1,
            _ => {
                i += 1;
                continue;
            }
        };
        lines.push(text[start..end].to_owned());
        start = end;
        i = end;
    }
    if start < text.len() {
        lines.push(text[start..].to_owned());
    }
    lines
}

fn settings(value: &Value) -> Settings {
    serde_json::from_value(value.clone()).unwrap()
}

fn expect_edits(source: &str, result: &Value) -> String {
    let mut lines = split_lines(source);
    for edit in result["edits"].as_array().unwrap() {
        lines[edit[0].as_u64().unwrap() as usize] = edit[1].as_str().unwrap().to_owned();
    }
    lines.concat()
}

fn check_result(actual: Result<String, String>, source: &str, expected: &Value, label: &str) {
    match expected.get("error") {
        Some(error) => assert_eq!(actual, Err(error.as_str().unwrap().to_owned()), "{label}"),
        None => {
            let want = expect_edits(source, expected);
            let got = actual.unwrap_or_else(|err| panic!("{label}: unexpected error {err}"));
            assert_eq!(got.as_bytes(), want.as_bytes(), "{label}");
        }
    }
}

#[test]
fn load_matches_python_for_every_input() {
    let oracle = oracle();
    let loads = oracle["loads"].as_array().unwrap();
    assert!(loads.len() >= 40);
    for case in loads {
        let name = case["input"].as_str().unwrap();
        let actual = load(input(&oracle, name));
        if let Some(error) = case.get("error") {
            assert_eq!(
                actual.map(|_| ()),
                Err(error.as_str().unwrap().to_owned()),
                "{name}"
            );
            continue;
        }
        let seed = actual.unwrap_or_else(|err| panic!("{name}: {err}"));
        let want = &case["seed"];
        assert_eq!(
            seed.nuclei_image,
            want["nuclei_image"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            seed.cells_image,
            want["cells_image"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            seed.shrink_primary,
            want["shrink_primary"].as_bool().unwrap(),
            "{name}"
        );
        // Compare as JSON so ints and floats must also agree (10 vs 10.0).
        let got = serde_json::to_value(&seed).unwrap();
        assert_eq!(got["primary"], want["primary"], "{name} primary");
        assert_eq!(got["secondary"], want["secondary"], "{name} secondary");
    }
}

#[test]
fn write_matches_python_byte_for_byte() {
    let oracle = oracle();
    let writes = oracle["writes"].as_array().unwrap();
    assert!(writes.len() >= 150);
    let mut seeds: BTreeMap<String, CppipeSeed> = BTreeMap::new();
    let (mut exported, mut rejected) = (0, 0);
    for case in writes {
        let name = case["input"].as_str().unwrap();
        let source = input(&oracle, name);
        let seed = seeds
            .entry(name.to_owned())
            .or_insert_with(|| load(source).unwrap());
        let label = format!(
            "{name} {} {} {}",
            case["label"], case["primary"], case["secondary"]
        );
        let actual = write_settings(
            seed,
            &settings(&case["primary"]),
            &settings(&case["secondary"]),
        );
        match case["result"].get("error") {
            Some(_) => rejected += 1,
            None => exported += 1,
        }
        check_result(actual, source, &case["result"], &label);
    }
    assert!(exported > 100 && rejected > 40, "{exported} {rejected}");
}

#[test]
fn parameter_export_matches_python_seeded_settings() {
    let oracle = oracle();
    for case in oracle["pipelines"].as_array().unwrap() {
        let name = case["input"].as_str().unwrap();
        let source = input(&oracle, name);
        let seed = load(source).unwrap();
        let parameters: Parameters = serde_json::from_value(case["parameters"].clone()).unwrap();
        let label = format!("{name} {}", case["parameters"]);
        let expected = case["result"].clone();
        let python_error = expected.get("error").map(|error| {
            let text = error.as_str().unwrap();
            Value::String(
                text.strip_prefix("CppipeError: ")
                    .unwrap_or(text)
                    .to_owned(),
            )
        });
        let expected = match python_error {
            Some(error) => serde_json::json!({ "error": error }),
            None => expected,
        };
        match seeded_settings(&seed, &parameters) {
            Ok((primary, secondary)) => {
                assert_eq!(primary, settings(&case["primary"]), "{label}");
                assert_eq!(secondary, settings(&case["secondary"]), "{label}");
            }
            Err(err) => assert_eq!(Value::String(err), expected["error"], "{label}"),
        }
        check_result(
            write(&seed, &parameters, seed.policy()),
            source,
            &expected,
            &label,
        );
    }
}

#[test]
fn policy_must_match_the_seed() {
    let oracle = oracle();
    let seed = load(input(&oracle, "propagation")).unwrap();
    let policy = seed.policy();
    assert!(policy.nuclei_exclude_border && !policy.cells_discard_edge);
    assert!(policy.nuclei_size_range_px.is_none());
    let none = Parameters::new();
    assert!(write(&seed, &none, policy).is_ok());
    for bad in [
        ObjectPolicy {
            nuclei_exclude_border: false,
            ..policy
        },
        ObjectPolicy {
            cells_discard_edge: true,
            ..policy
        },
        ObjectPolicy {
            nuclei_size_range_px: Some((0.5, 2.0)),
            ..policy
        },
    ] {
        let err = write(&seed, &none, bad).unwrap_err();
        assert!(err.contains("policy"), "{err}");
    }
}

#[test]
fn seed_survives_a_json_round_trip_and_rejects_tampering() {
    let oracle = oracle();
    let source = input(&oracle, "crlf_other");
    let seed = load(source).unwrap();
    let json = serde_json::to_string(&seed).unwrap();
    let back: CppipeSeed = serde_json::from_str(&json).unwrap();
    let primary = serde_json::json!({"threshold": 0.4});
    let edit = |seed: &CppipeSeed| write_settings(seed, &settings(&primary), &Settings::new());
    assert_eq!(edit(&seed), edit(&back));
    assert_eq!(
        write_settings(&back, &Settings::new(), &Settings::new()).unwrap(),
        source
    );

    let mut value: Value = serde_json::from_str(&json).unwrap();
    value["ipo_offset"] = Value::from(10_000);
    let tampered: CppipeSeed = serde_json::from_value(value).unwrap();
    assert!(edit(&tampered).is_err());
    let mut value: Value = serde_json::from_str(&json).unwrap();
    value["iso_offset"] = Value::from(0);
    let tampered: CppipeSeed = serde_json::from_value(value).unwrap();
    assert!(edit(&tampered).is_err());
}

#[test]
fn settings_serialize_like_python_values() {
    let value = serde_json::to_value(Settings::from([
        ("none".to_owned(), Setting::None),
        ("flag".to_owned(), Setting::Bool(true)),
        ("int".to_owned(), Setting::Int(10)),
        ("float".to_owned(), Setting::Float(10.0)),
        ("text".to_owned(), Setting::Text("li".into())),
        (
            "range".to_owned(),
            Setting::Tuple(vec![Setting::Float(0.0), Setting::Float(1.0)]),
        ),
    ]))
    .unwrap();
    assert_eq!(
        value.to_string(),
        r#"{"flag":true,"float":10.0,"int":10,"none":null,"range":[0.0,1.0],"text":"li"}"#
    );
    let back: Settings = serde_json::from_value(value).unwrap();
    assert_eq!(back["int"], Setting::Int(10));
    assert_eq!(back["float"], Setting::Float(10.0));
}
