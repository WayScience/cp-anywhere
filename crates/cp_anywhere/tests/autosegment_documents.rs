//! Byte-for-byte checks of the JSON-in/JSON-out AutoSegment document API
//! against `cp_anywhere.autosegment` (`save`, `save_review`, `report`).
//!
//! The expected text lives in `data/autosegment_documents_oracle.json`, made
//! by `data/gen_autosegment_documents_oracle.py` from the real Python methods.
#![cfg(feature = "pipeline")]

use cp_anywhere::autosegment::documents::{
    config_json_json, new_review_json, parse_review_mode, render_report_json, review_apply_json,
};
use cp_anywhere::autosegment::review::ReviewMode;
use serde::Deserialize;
use serde_json::Value;

const ORACLE: &str = include_str!("data/autosegment_documents_oracle.json");

#[derive(Deserialize)]
struct ConfigCase {
    name: String,
    payload_json: String,
    expected_text: String,
}

#[derive(Deserialize)]
struct Step {
    ok: bool,
    #[serde(default)]
    text: String,
    #[serde(default)]
    error: String,
}

#[derive(Deserialize)]
struct DocumentCase {
    name: String,
    evidence_json: String,
    mode: ReviewMode,
    initial_status: String,
    initial_review_text: String,
    ops: Vec<Value>,
    steps: Vec<Step>,
    final_review_text: String,
    expected_html: String,
}

#[derive(Deserialize)]
struct Oracle {
    config: Vec<ConfigCase>,
    documents: Vec<DocumentCase>,
}

fn oracle() -> Oracle {
    serde_json::from_str(ORACLE).unwrap()
}

#[test]
fn every_config_case_matches_python_save_byte_for_byte() {
    let oracle = oracle();
    assert!(oracle.config.len() >= 12, "oracle shrank");
    for case in &oracle.config {
        let actual = config_json_json(&case.payload_json)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(actual, case.expected_text, "{}", case.name);
    }
}

#[test]
fn every_document_case_matches_python_review_and_report() {
    let oracle = oracle();
    assert!(oracle.documents.len() >= 5, "oracle shrank");
    for case in &oracle.documents {
        let name = &case.name;
        let mut review = new_review_json(case.mode, &case.initial_status);
        assert_eq!(review, case.initial_review_text, "{name}: new review");
        assert_eq!(case.ops.len(), case.steps.len(), "{name}");
        for (index, (op, step)) in case.ops.iter().zip(&case.steps).enumerate() {
            let outcome = review_apply_json(&review, &op.to_string());
            if step.ok {
                review = outcome.unwrap_or_else(|error| panic!("{name} op {index}: {error}"));
                assert_eq!(review, step.text, "{name}: review after op {index}");
            } else {
                assert_eq!(outcome, Err(step.error.clone()), "{name} op {index}");
            }
        }
        assert_eq!(review, case.final_review_text, "{name}: final review");
        assert_eq!(
            render_report_json(&case.evidence_json, &review).unwrap(),
            case.expected_html,
            "{name}: html"
        );
    }
}

#[test]
fn review_ops_reject_bad_input_with_plain_messages() {
    let review = new_review_json(ReviewMode::Optional, "not_reviewed");
    let apply = |op: &str| review_apply_json(&review, op);
    assert!(apply("not json").is_err());
    assert!(apply(r#"{"action":"approve","timestamp":"t"}"#).is_err());
    assert!(apply(r#"{"action":"accept"}"#)
        .unwrap_err()
        .contains("timestamp"));
    assert_eq!(
        apply(r#"{"action":"override","timestamp":"t","reason":"x"}"#),
        Err("override needs `selected`".to_owned())
    );
    assert_eq!(
        apply(r#"{"action":"accept","timestamp":"t","selected":"x"}"#),
        Err("`selected` is only valid for override".to_owned())
    );
    assert!(review_apply_json("{}", r#"{"action":"accept","timestamp":"t"}"#).is_err());
}

#[test]
fn reason_and_reviewer_are_optional_and_null_is_python_none() {
    let review = new_review_json(ReviewMode::Optional, "not_reviewed");
    let bare = review_apply_json(&review, r#"{"action":"accept","timestamp":"t"}"#).unwrap();
    let explicit = review_apply_json(
        &review,
        r#"{"action":"accept","timestamp":"t","reviewer":null,"reason":""}"#,
    )
    .unwrap();
    assert_eq!(bare, explicit);
    assert!(bare.contains("\"reviewer\": null"));
    assert!(bare.contains("\"reason\": \"\""));
}

#[test]
fn config_rejects_a_payload_missing_required_fields() {
    let error = config_json_json("{}").unwrap_err();
    assert!(error.contains("cp_anywhere_version"), "{error}");
    assert!(config_json_json("[]").is_err());
}

#[test]
fn config_cppipe_settings_are_emitted_only_when_supplied() {
    let oracle = oracle();
    let case = oracle
        .config
        .iter()
        .find(|c| c.name == "pipeline_classical")
        .unwrap();
    assert!(!case.expected_text.contains("cppipe_settings"));
    assert!(!config_json_json(&case.payload_json)
        .unwrap()
        .contains("cppipe_settings"));
}

#[test]
fn review_mode_names_parse_and_unknown_names_fail() {
    assert_eq!(parse_review_mode("required"), Ok(ReviewMode::Required));
    assert_eq!(parse_review_mode("disabled"), Ok(ReviewMode::Disabled));
    assert_eq!(parse_review_mode("optional"), Ok(ReviewMode::Optional));
    assert!(parse_review_mode("Optional")
        .unwrap_err()
        .contains("optional, required"));
}
