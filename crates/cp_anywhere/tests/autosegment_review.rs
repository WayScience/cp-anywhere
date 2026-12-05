//! Byte-for-byte checks of the Rust AutoSegment review record and HTML report
//! against `cp_anywhere.autosegment` (the Python oracle).
//!
//! The expected strings live in `data/autosegment_review_oracle.json`, made by
//! `data/gen_autosegment_review_oracle.py` with caller-supplied timestamps.
#![cfg(feature = "pipeline")]
#![allow(dead_code)]

#[path = "../src/autosegment/review.rs"]
mod review;

use review::{
    render_report, OrderedMap, ParamValue, ReportEvidence, ReportSeed, ReviewAction, ReviewMode,
    ReviewState,
};
use serde_json::Value;

const ORACLE: &str = include_str!("data/autosegment_review_oracle.json");

fn text(value: &Value, key: &str) -> String {
    value[key].as_str().expect(key).to_owned()
}

/// Typed so the evidence keeps its key order (a plain `Value` sorts keys).
#[derive(serde::Deserialize)]
struct Case {
    name: String,
    evidence: ReportEvidence,
    review: Value,
    expected_outcomes: Vec<Value>,
    expected_review_json: String,
    expected_html: String,
}

fn replay(spec: &Value) -> (ReviewState, Vec<Result<String, String>>) {
    let mode: ReviewMode = serde_json::from_value(spec["mode"].clone()).unwrap();
    let mut state = ReviewState::new(mode, text(spec, "initial_status"));
    let mut outcomes = Vec::new();
    for op in spec["ops"].as_array().unwrap() {
        let stamp = text(op, "timestamp");
        let reviewer = op["reviewer"].as_str();
        let reason = text(op, "reason");
        let done = match op["action"].as_str().unwrap() {
            "accept" => state.accept(&stamp, reviewer, &reason),
            "reject" => state.reject(&stamp, reviewer, &reason),
            "override" => {
                state.override_selection(&stamp, &text(op, "selected"), reviewer, &reason)
            }
            other => panic!("unknown action {other}"),
        };
        outcomes.push(done.map(|()| state.status.clone()));
    }
    (state, outcomes)
}

#[test]
fn every_oracle_case_matches_python_byte_for_byte() {
    let cases: Vec<Case> = serde_json::from_str(ORACLE).unwrap();
    assert!(cases.len() >= 10, "oracle shrank to {}", cases.len());
    for case in &cases {
        let name = &case.name;
        let (state, outcomes) = replay(&case.review);
        let expected: Vec<Result<String, String>> = case
            .expected_outcomes
            .iter()
            .map(|o| {
                if o["ok"].as_bool().unwrap() {
                    Ok(text(o, "status"))
                } else {
                    Err(text(o, "error"))
                }
            })
            .collect();
        assert_eq!(outcomes, expected, "{name}: outcomes");
        assert_eq!(
            state.to_json(),
            case.expected_review_json,
            "{name}: review.json"
        );
        assert_eq!(
            render_report(&case.evidence, &state),
            case.expected_html,
            "{name}: html"
        );
    }
}

fn evidence(extra: &str) -> ReportEvidence {
    let base = r#"{"status":"selected","selected_pipeline_name":"classical",
        "stage0_profile":{"name":"p","version":"1"},"stage0":{},
        "size":{"source":"off"},"candidates":[],
        "channels":{"nuclei":"DNA","cells":"AGP"},"seed":7,
        "cp_anywhere_version":"0.0.0"}"#;
    let mut value: Value = serde_json::from_str(base).unwrap();
    let extra: Value = serde_json::from_str(extra).unwrap();
    for (key, item) in extra.as_object().unwrap() {
        value[key] = item.clone();
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn disabled_mode_rejects_every_decision_and_changes_nothing() {
    let mut state = ReviewState::new(ReviewMode::Disabled, "not_reviewed");
    let error = state.accept("t", Some("a"), "r").unwrap_err();
    assert_eq!(error, "review controls are disabled for this run");
    assert!(state.override_selection("t", "x", None, "").is_err());
    assert!(state.reject("t", None, "").is_err());
    assert!(state.decisions.is_empty());
    assert_eq!(state.status, "not_reviewed");
}

#[test]
fn status_follows_the_last_decision() {
    let mut state = ReviewState::new(ReviewMode::Required, "awaiting_approval");
    state.reject("t1", Some("a"), "no").unwrap();
    assert_eq!(state.status, "rejected");
    state
        .override_selection("t2", "stardist", None, "")
        .unwrap();
    assert_eq!(state.status, "accepted");
    assert_eq!(state.decisions[0].action, ReviewAction::Reject);
    assert_eq!(state.decisions[1].selected.as_deref(), Some("stardist"));
    assert_eq!(state.decisions[1].timestamp, "t2");
}

#[test]
fn review_json_round_trips_through_serde() {
    let mut state = ReviewState::new(ReviewMode::Optional, "not_reviewed");
    state.accept("t", Some("é"), "ok").unwrap();
    let again: ReviewState = serde_json::from_str(&state.to_json()).unwrap();
    assert_eq!(again, state);
}

#[test]
fn hostile_text_never_reaches_the_report_unescaped() {
    let evidence = evidence(
        r#"{"status":"<img src=x onerror=1>","stage0":{"</td><script>":
        {"status":"pass","criteria_failed":{"\"><b>":true}}},
        "candidates":[{"pipeline_name":"<i>","parameters":{"<k>":"'\"&"},"score":0.5}],
        "channels":{"nuclei":"<n>","cells":"</p>"}}"#,
    );
    let mut state = ReviewState::new(ReviewMode::Optional, "<s>");
    state.accept("<t>", Some("<r>"), "<reason>").unwrap();
    let html = render_report(&evidence, &state);
    for raw in [
        "<img",
        "<script",
        "<b>",
        "<i>",
        "<k>",
        "<n>",
        "<s>",
        "<r>",
        "<t>",
        "</td><script",
    ] {
        assert!(!html.contains(raw), "unescaped {raw:?}");
    }
    assert!(html.contains("&lt;/p&gt;"));
    assert!(html.contains("&lt;img src=x onerror=1&gt;"));
    assert!(html.contains("&#x27;\\&quot;&amp;"));
}

#[test]
fn non_finite_numbers_print_as_python_does() {
    // Verified against CPython: str(round(nan, 4)) == "nan", f"{inf:.4f}" == "inf".
    let mut evidence = evidence(
        r#"{"size":{"source":"estimated","typical_diameter_um":1.0},
        "reference_scores":{"tuning":{"nuclei_f1":1.0,"cells_dice":1.0}},
        "candidates":[{"pipeline_name":"c","parameters":{},"score":0.0},
                      {"pipeline_name":"d","parameters":{},"score":0.0},
                      {"pipeline_name":"e","parameters":{},"score":0.0}]}"#,
    );
    evidence.candidates[0].score = f64::NAN;
    evidence.candidates[1].score = f64::INFINITY;
    evidence.candidates[2].score = f64::NEG_INFINITY;
    evidence.size.typical_diameter_um = Some(f64::NAN);
    evidence
        .reference_scores
        .get_mut("tuning")
        .unwrap()
        .nuclei_f1 = f64::INFINITY;
    evidence
        .reference_scores
        .get_mut("tuning")
        .unwrap()
        .cells_dice = f64::NEG_INFINITY;
    let state = ReviewState::new(ReviewMode::Optional, "not_reviewed");
    let html = render_report(&evidence, &state);
    assert!(html.contains("<td>c</td><td>nan</td>"));
    assert!(html.contains("<td>d</td><td>inf</td>"));
    assert!(html.contains("<td>e</td><td>-inf</td>"));
    assert!(html.contains("Typical diameter: nan um."));
    assert!(html.contains("<td>Tuning</td><td>inf</td><td>-inf</td>"));
}

#[test]
fn seed_words_print_as_exact_decimal() {
    // 2**70 = 1180591620717411303424; words are least significant first.
    let seed: ReportSeed = serde_json::from_str(r#"{"negative":true,"words":[0,0,64]}"#).unwrap();
    assert_eq!(seed.to_string(), "-1180591620717411303424");
    let zero: ReportSeed = serde_json::from_str(r#"{"negative":true,"words":[]}"#).unwrap();
    assert_eq!(zero.to_string(), "0");
    let small: ReportSeed = serde_json::from_str("-5").unwrap();
    assert_eq!(small.to_string(), "-5");
    let big: ReportSeed = serde_json::from_str("18446744073709551615").unwrap();
    assert_eq!(big.to_string(), "18446744073709551615");
}

#[test]
fn accepts_the_auto_classical_json_shape_and_ignores_extra_fields() {
    // Key names follow `AutoClassicalResult` in workflow.rs; the profile,
    // channels, seed and version are the extra fields the report needs.
    let json = r#"{
      "status":"selected","selected_pipeline_name":"classical",
      "selected_parameters":{"nuclei_threshold":0.4,"cells_method":"watershed","log":true},
      "configuration":{"anything":1},"tuning_ids":["a"],"held_out_ids":["b"],
      "stage0":{"a":{"status":"pass","metrics":{"x":1.0},
                     "criteria_failed":{"blur":false},"reasons":[]},
                "b":{"status":"review","metrics":{},"criteria_failed":{"blur":true},
                     "reasons":[{"kind":"flag","detail":"d"}]}},
      "size":{"source":"estimated","typical_diameter_um":12.5,"pooled_diameter_px":null,
              "typical_diameter_px":{"a":10.0},"estimated_diameter_px":{"a":9.0},
              "pixel_size_um":{"a":1.25}},
      "candidates":[{"pipeline_name":"classical","parameters":{"z":1.0,"a":false},
                     "score":0.25,"reference_scores":null}],
      "evaluations":[{"image_id":"a","pipeline_name":"classical","phase":"tuning",
                      "failures":["boom"]}],
      "outcomes":{"a":{"labels":[1]}},
      "reference_scores":{"tuning":{"nuclei_f1":0.5,"cells_dice":0.75}},
      "stage0_profile":{"name":"fluorescence","version":"1.0"},
      "channels":{"nuclei":"DNA","cells":"AGP"},"seed":{"negative":false,"words":[42]},
      "cp_anywhere_version":"9.9.9"}"#;
    let evidence: ReportEvidence = serde_json::from_str(json).unwrap();
    assert_eq!(evidence.evaluations[0].failures, ["boom"]);
    assert_eq!(evidence.stage0.0.len(), 2);
    let state = ReviewState::new(ReviewMode::Optional, "not_reviewed");
    let html = render_report(&evidence, &state);
    // Parameter order is document order, as in Python's dict.
    assert!(html.contains("{&quot;z&quot;: 1.0, &quot;a&quot;: false}"));
    assert!(html.contains("Seed: 42."));
    assert!(html.contains("Typical diameter: 12.5 um."));
    assert!(html.contains("<td>Held out</td><td colspan=\"2\">Not available</td>"));
}

#[test]
fn rejects_unknown_stage0_status_and_bad_review_mode() {
    let bad = r#"{"status":"selected","selected_pipeline_name":null,
        "stage0_profile":{"name":"p","version":"1"},
        "stage0":{"a":{"status":"maybe","criteria_failed":{}}},
        "size":{"source":"off"},"candidates":[],"channels":{},"seed":1,
        "cp_anywhere_version":"v"}"#;
    assert!(serde_json::from_str::<ReportEvidence>(bad).is_err());
    assert!(serde_json::from_str::<ReviewMode>("\"sometimes\"").is_err());
}

#[test]
fn ordered_map_keeps_document_order_and_last_duplicate_wins_in_place() {
    let map: OrderedMap<ParamValue> = serde_json::from_str(r#"{"b":1,"a":true,"b":"x"}"#).unwrap();
    let keys: Vec<&str> = map.0.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["b", "a"]);
    assert_eq!(map.0[0].1, ParamValue::Text("x".into()));
}
