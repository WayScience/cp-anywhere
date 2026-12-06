//! JSON-in/JSON-out entry points for AutoSegment's review, report, and
//! segmentation-config documents.
//!
//! The Python and WASM bindings call these functions, so each platform runs the
//! same code. There is no clock and no file I/O: the caller supplies every
//! timestamp and writes the returned text (`review.json`, `report.html`,
//! `segmentation-config.json`) wherever it belongs. The text matches Python's
//! `save_review`, `report`, and `save` byte for byte.

use serde::Deserialize;

use super::config_json::{cppipe_settings_value, SegmentationConfig};
use super::cppipe_seed;
use super::replay::ClassicalConfiguration;
use super::review::{render_report, ReportEvidence, ReviewAction, ReviewMode, ReviewState};

/// One reviewer decision, as the caller sends it.
///
/// `timestamp` is the caller's own text (Python writes
/// `datetime.now(UTC).isoformat()`). `selected` is required for `override`
/// and not allowed otherwise. `reviewer` defaults to `null` and `reason` to
/// `""`, as in Python.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReviewOp {
    action: ReviewAction,
    timestamp: String,
    #[serde(default)]
    reviewer: Option<String>,
    #[serde(default)]
    selected: Option<String>,
    #[serde(default)]
    reason: String,
}

/// Read a review mode name: `optional`, `required`, or `disabled`.
pub fn parse_review_mode(text: &str) -> Result<ReviewMode, String> {
    match text {
        "optional" => Ok(ReviewMode::Optional),
        "required" => Ok(ReviewMode::Required),
        "disabled" => Ok(ReviewMode::Disabled),
        other => Err(format!(
            "review mode must be optional, required, or disabled, not {other:?}"
        )),
    }
}

/// The `review.json` text for a fresh review record (no decisions).
pub fn new_review_json(mode: ReviewMode, status: &str) -> String {
    ReviewState::new(mode, status).to_json()
}

/// Apply one decision to a `review.json` text and return the new text.
///
/// `op_json` is `{"action": "accept" | "override" | "reject", "timestamp": ...,
/// "reviewer"?: ..., "selected"?: ..., "reason"?: ...}`. A disabled review
/// returns Python's error text and records nothing.
pub fn review_apply_json(review_json: &str, op_json: &str) -> Result<String, String> {
    let mut review: ReviewState =
        serde_json::from_str(review_json).map_err(|error| format!("invalid review: {error}"))?;
    let op: ReviewOp = serde_json::from_str(op_json)
        .map_err(|error| format!("invalid review operation: {error}"))?;
    let reviewer = op.reviewer.as_deref();
    match (op.action, op.selected.as_deref()) {
        (ReviewAction::Accept, None) => review.accept(&op.timestamp, reviewer, &op.reason),
        (ReviewAction::Reject, None) => review.reject(&op.timestamp, reviewer, &op.reason),
        (ReviewAction::Override, Some(selected)) => {
            review.override_selection(&op.timestamp, selected, reviewer, &op.reason)
        }
        (ReviewAction::Override, None) => Err("override needs `selected`".to_owned()),
        (_, Some(_)) => Err("`selected` is only valid for override".to_owned()),
    }?;
    Ok(review.to_json())
}

/// The self-contained HTML report for a run's evidence and its `review.json`.
///
/// `evidence_json` is the shape [`ReportEvidence`] documents: the
/// `auto_classical` result fields plus `stage0_profile`, `channels`, `seed`,
/// and `cp_anywhere_version`.
pub fn render_report_json(evidence_json: &str, review_json: &str) -> Result<String, String> {
    let evidence: ReportEvidence = serde_json::from_str(evidence_json)
        .map_err(|error| format!("invalid report evidence: {error}"))?;
    let review: ReviewState =
        serde_json::from_str(review_json).map_err(|error| format!("invalid review: {error}"))?;
    Ok(render_report(&evidence, &review))
}

/// The `segmentation-config.json` text for [`SegmentationConfig`] fields.
pub fn config_json_json(payload_json: &str) -> Result<String, String> {
    let config: SegmentationConfig = serde_json::from_str(payload_json)
        .map_err(|error| format!("invalid segmentation config: {error}"))?;
    Ok(config.to_json())
}

/// Like [`config_json_json`], but fills `cppipe_settings` from the saved
/// configuration, so a seeded run needs no separate settings text. Pass
/// `null` for the configuration when no pipeline was selected.
pub fn config_json_for_configuration_json(
    payload_json: &str,
    configuration_json: &str,
) -> Result<String, String> {
    let mut config: SegmentationConfig = serde_json::from_str(payload_json)
        .map_err(|error| format!("invalid segmentation config: {error}"))?;
    let configuration: Option<ClassicalConfiguration> = serde_json::from_str(configuration_json)
        .map_err(|error| format!("invalid configuration: {error}"))?;
    if let Some(configuration) = configuration {
        if let Some(text) = &configuration.cppipe {
            let seed = cppipe_seed::load(text)?;
            config.cppipe_settings = Some(cppipe_settings_value(&seed, &configuration.parameters)?);
        }
    }
    Ok(config.to_json())
}
