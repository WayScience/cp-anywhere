#![cfg(feature = "pipeline")]

use cp_anywhere::autosegment::search_json;
use serde_json::{json, Value};

fn field(id: &str, group: &str, reference: bool) -> Value {
    let mut nuclei = Vec::new();
    let mut cells = Vec::new();
    let mut nucleus_labels = Vec::new();
    let mut cell_labels = Vec::new();
    for row in 0_i32..40 {
        for col in 0_i32..40 {
            let distance = (row - 20).pow(2) + (col - 20).pow(2);
            nuclei.push(if distance <= 25 { 0.9 } else { 0.05 });
            cells.push(if distance <= 100 { 0.9 } else { 0.05 });
            nucleus_labels.push(u32::from(distance <= 25));
            cell_labels.push(u32::from(distance <= 100));
        }
    }
    let mut field = json!({"id": id, "group": group, "rows": 40, "cols": 40,
        "nuclei": nuclei, "cells": cells, "typical_diameter_px": 10.0});
    if reference {
        field["reference"] = json!({"nuclei": nucleus_labels, "cells": cell_labels});
    }
    field
}

fn request(reference: bool) -> Value {
    json!({"fields": [field("b", "validation", reference), field("a", "training", reference)],
        "primary_candidates": [{"threshold_method": "manual", "threshold_value": 0.5}],
        "cell_candidates": [{"method": "distance_n", "distance_to_dilate": 1.0},
            {"method": "propagation", "threshold": {"threshold_method": "manual", "threshold_value": 0.5}}]})
}

fn run(request: &Value) -> Value {
    serde_json::from_str(&search_json(&request.to_string()).unwrap()).unwrap()
}

#[test]
fn reference_fit_selects_by_dice_after_nuclei_and_reports_held_out_labels() {
    let result = run(&request(true));
    assert_eq!(result["status"], "selected");
    assert_eq!(result["selected"], json!({"primary": 0, "cells": 1}));
    assert_eq!(result["tuning_ids"], json!(["a"]));
    assert_eq!(result["held_out_ids"], json!(["b"]));
    let scores = json!({"nuclei_f1": 1.0, "cells_dice": 1.0});
    assert_eq!(
        result["reference_scores"],
        json!({"tuning": scores, "held_out": scores})
    );
    let outcome = &result["outcomes"]["b"];
    let labels = &field("b", "validation", true)["reference"];
    assert_eq!(outcome["nuclei"], labels["nuclei"]);
    assert_eq!(outcome["cells"], labels["cells"]);
    assert_eq!(outcome["cytoplasm"][20 * 40 + 28], 1);
    assert_eq!(outcome["cytoplasm"][20 * 40 + 20], 0);
}

#[test]
fn heuristic_evaluates_all_pairs_and_excludes_bad_candidates() {
    let mut input = request(false);
    input["primary_candidates"]
        .as_array_mut()
        .unwrap()
        .push(json!({"threshold_method": "manual", "threshold_value": 1.0}));
    let result = run(&input);
    assert_eq!(result["status"], "selected");
    assert_eq!(result["selected"]["primary"], 0);
    let evaluations = result["evaluations"].as_array().unwrap();
    assert_eq!(evaluations.len(), 4);
    assert!(evaluations
        .iter()
        .any(|row| row["failures"] == json!(["no nuclei detected", "whole-cell mask is empty"])));
}

#[test]
fn malformed_input_is_an_error_not_a_panic() {
    let mut input = request(true);
    input["fields"][0]["rows"] = json!(0);
    assert!(search_json(&input.to_string())
        .unwrap_err()
        .contains("rows"));
    input = request(true);
    input["fields"][0]["reference"] = Value::Null;
    assert!(search_json(&input.to_string())
        .unwrap_err()
        .contains("reference"));
}

#[test]
fn gate_excludes_failed_fields_before_splitting_and_checks_minimum() {
    let mut input = request(false);
    let mut flat = field("0", "excluded", false);
    flat["nuclei"] = json!(vec![0.5; 1600]);
    input["fields"].as_array_mut().unwrap().push(flat);
    input["quality"] = json!({
        "minimum_accepted": 2,
        "profile": {"blur_scale": 0, "flag": {
            "name": "QC", "all": false, "skip": true,
            "criteria": [{"measurement": "ImageQuality_PercentMaximal_nuclei", "maximum": 10.0}]
        }}
    });
    let result = run(&input);
    assert_eq!(result["status"], "selected");
    assert_eq!(result["tuning_ids"], json!(["a"]));
    assert_eq!(result["held_out_ids"], json!(["b"]));
    assert_eq!(result["stage0"]["0"]["status"], "fail");
    assert_eq!(result["stage0"]["a"]["status"], "pass");

    input["quality"]["minimum_accepted"] = json!(3);
    let result = run(&input);
    assert_eq!(result["status"], "review_required");
    assert_eq!(result["evaluations"], json!([]));
    assert_eq!(result["selected"], Value::Null);
}
