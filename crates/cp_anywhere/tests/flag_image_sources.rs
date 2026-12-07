#![cfg(feature = "pipeline")]
//! FlagImage object, rules, and last-cycle behavior against CellProfiler 4.2.8.
//! The fixtures come from `scripts/cppipe/generate_flag_image_sources.py`.

use std::collections::BTreeMap;
use std::{fs, path::Path};

use cp_anywhere::pipeline::flag_image::{self, FlagTable};
use cp_anywhere::pipeline::flag_rules::{
    closest_measurement_name, parse_rules, score_rules, ScoreTable,
};
use cp_anywhere::pipeline::{Dtype, Pipeline, PipelineInputs, Plane};
use cp_anywhere::Column;
use serde_json::Value;

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cppipe/flag_image")
}

fn fixture(name: &str) -> Value {
    let text = fs::read_to_string(root().join(format!("{name}.json"))).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn rules_text(name: &str) -> String {
    fs::read_to_string(root().join(name)).unwrap()
}

fn num(value: &Value) -> f64 {
    match value {
        Value::String(text) => match text.as_str() {
            "NaN" => f64::NAN,
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            other => panic!("unexpected number {other}"),
        },
        other => other.as_f64().unwrap(),
    }
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits() || a == b
}

fn settings(body: &str) -> Vec<String> {
    body.lines()
        .skip(1)
        .map(|line| line.trim_start().split_once(':').unwrap().1.to_owned())
        .collect()
}

fn step(body: &str) -> flag_image::Step {
    let values = settings(body);
    let refs: Vec<&str> = values.iter().map(String::as_str).collect();
    flag_image::parse(&refs).unwrap()
}

fn table(value: &Value) -> FlagTable {
    let mut table = FlagTable::default();
    for (scope, columns) in value.as_object().unwrap() {
        for (name, column) in columns.as_object().unwrap() {
            if scope == "Image" {
                table.set_image(name, num(column));
            } else {
                let values = column.as_array().unwrap().iter().map(num).collect();
                table.set_objects(scope, name, values);
            }
        }
    }
    table
}

fn expected_flags(expected: &Value) -> (Vec<(String, i64)>, bool) {
    let flags = expected["flags"].as_object().unwrap();
    (
        flags
            .iter()
            .map(|(name, value)| (name.clone(), value.as_i64().unwrap()))
            .collect(),
        expected["skip"].as_bool().unwrap(),
    )
}

fn sorted(mut flags: Vec<(String, i64)>) -> Vec<(String, i64)> {
    flags.sort();
    flags
}

#[test]
fn fuzzy_names_match_cellprofiler() {
    let data = fixture("fuzzy");
    let mut matched = 0;
    for case in data["cases"].as_array().unwrap() {
        let columns: Vec<(String, String)> = case["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c[0].as_str().unwrap().to_owned(),
                    c[1].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        let got = closest_measurement_name(
            &columns,
            case["object"].as_str().unwrap(),
            case["feature"].as_str().unwrap(),
            case["full"].as_bool().unwrap(),
            case["fuzzy"].as_bool().unwrap(),
        );
        assert_eq!(got, case["expected"].as_str().unwrap(), "{case}");
        matched += usize::from(!got.is_empty());
    }
    assert!(matched > 100);
}

#[test]
fn rules_parser_matches_cellprofiler() {
    for case in fixture("rules_parse")["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let expected = &case["expected"];
        let parsed = parse_rules(text);
        if expected.get("error").is_some() {
            assert!(parsed.is_err(), "{text:?} should fail but gave {parsed:?}");
            continue;
        }
        let rules = parsed.unwrap_or_else(|e| panic!("{text:?}: {e}"));
        let want = expected["rules"].as_array().unwrap();
        assert_eq!(rules.len(), want.len(), "{text:?}");
        for (rule, want) in rules.iter().zip(want) {
            assert_eq!(rule.object_name, want["object"].as_str().unwrap());
            assert_eq!(rule.feature, want["feature"].as_str().unwrap());
            assert_eq!(rule.comparitor, want["comparitor"].as_str().unwrap());
            assert!(same(rule.threshold, num(&want["threshold"])), "{text:?}");
            for (row, want_row) in rule.weights.iter().zip(want["weights"].as_array().unwrap()) {
                let want_row = want_row.as_array().unwrap();
                assert_eq!(row.len(), want_row.len());
                for (a, b) in row.iter().zip(want_row) {
                    assert!(same(*a, num(b)), "{text:?}");
                }
            }
        }
    }
}

#[test]
fn rule_scores_match_cellprofiler() {
    for case in fixture("rules_score")["cases"].as_array().unwrap() {
        let rules = parse_rules(&rules_text(case["rules"].as_str().unwrap())).unwrap();
        let mut scores = ScoreTable::default();
        for (name, value) in case["table"]["Image"].as_object().unwrap() {
            scores.set_image(name, num(value));
        }
        let fuzzy = case["fuzzy"].as_bool().unwrap();
        let got = score_rules(&rules, &scores, fuzzy);
        if case["expected"].get("error").is_some() {
            assert!(got.is_err(), "{case}");
            continue;
        }
        let got = got.unwrap();
        let want = case["expected"]["scores"][0].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!(same(*a, num(b)), "{case}: {a} vs {b}");
        }
    }
}

#[test]
fn object_tables_match_cellprofiler() {
    let empty = BTreeMap::new();
    for case in fixture("object_tables")["cases"].as_array().unwrap() {
        let step = step(case["body"].as_str().unwrap());
        let table = table(&case["table"]);
        let (flags, skip) = flag_image::evaluate_with(&step, &table, &empty, false).unwrap();
        let (want, want_skip) = expected_flags(&case["expected"]);
        assert_eq!((sorted(flags), skip), (sorted(want), want_skip), "{case}");
        // The mean must use NumPy's pairwise summation, bit for bit.
        let values = table.objects("Nuclei", "AreaShape_Area").unwrap();
        if !values.is_empty() {
            let mean = flag_image::numpy_mean(values);
            assert!(same(mean, num(&case["stats"]["mean"])), "{case}");
        }
    }
}

#[test]
fn last_cycle_matches_cellprofiler() {
    let empty = BTreeMap::new();
    for case in fixture("last_cycle")["cases"].as_array().unwrap() {
        let step = step(case["body"].as_str().unwrap());
        let table = table(&case["table"]);
        let group = case["group"].as_array().unwrap();
        let last = group[0] == group[1];
        let (flags, skip) = flag_image::evaluate_with(&step, &table, &empty, last).unwrap();
        let (want, want_skip) = expected_flags(&case["expected"]);
        assert_eq!((sorted(flags), skip), (sorted(want), want_skip), "{case}");
    }
}

#[test]
fn rules_flags_match_cellprofiler() {
    let data = fixture("rules_flags");
    let mut errors = 0;
    for case in data["cases"].as_array().unwrap() {
        let entry = &data["pipelines"][case["pipeline"].as_str().unwrap()];
        let step = step(entry["body"].as_str().unwrap());
        let file = entry["rules_file"].as_str().unwrap();
        let rules = BTreeMap::from([(file.to_owned(), rules_text(file))]);
        let got = flag_image::evaluate_with(&step, &table(&case["table"]), &rules, false);
        if case["expected"].get("error").is_some() {
            errors += 1;
            assert!(got.is_err(), "{case}");
            continue;
        }
        let (flags, skip) = got.unwrap_or_else(|e| panic!("{case}: {e}"));
        let (want, want_skip) = expected_flags(&case["expected"]);
        assert_eq!((sorted(flags), skip), (sorted(want), want_skip), "{case}");
    }
    assert!(errors > 0);
}

#[test]
fn pipeline_flags_match_cellprofiler() {
    let data = fixture("end_to_end");
    let mut rules = BTreeMap::new();
    for name in ["three_class.txt", "ties.txt"] {
        rules.insert(name.to_owned(), rules_text(name));
    }
    for case in data["cases"].as_array().unwrap() {
        let text = data["pipelines"][case["pipeline"].as_str().unwrap()]
            .as_str()
            .unwrap();
        let pipeline = Pipeline::parse(text).unwrap();
        let plane = |rows: &Value, dtype| {
            let rows = rows.as_array().unwrap();
            let values: Vec<f64> = rows
                .iter()
                .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
                .collect();
            Plane {
                shape: vec![rows.len(), rows[0].as_array().unwrap().len()],
                values,
                dtype,
            }
        };
        let last = case["group"]
            .as_array()
            .is_some_and(|group| group[0] == group[1]);
        let result = pipeline
            .run_with_inputs(PipelineInputs {
                images: vec![("DNA".into(), plane(&case["pixels"], Dtype::Uint8))],
                objects: vec![("Nuclei".into(), plane(&case["labels"], Dtype::Uint32))],
                rules: rules.clone(),
                last_image_set: last,
                ..PipelineInputs::default()
            })
            .unwrap_or_else(|e| panic!("{}: {e}", case["pipeline"]));
        assert_eq!(
            result.skipped,
            case["expected"]["skip"].as_bool().unwrap(),
            "{}",
            case["pipeline"]
        );
        let image = &result.measurements.unwrap().features["Image"];
        for (name, want) in case["expected"]["flags"].as_object().unwrap() {
            let Column::Int(values) = &image[name] else {
                panic!("flag column {name} must be an integer column");
            };
            assert_eq!(values, &[want.as_i64().unwrap()], "{name}");
        }
    }
}
