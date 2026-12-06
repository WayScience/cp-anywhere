//! AutoSegment human-review record and the self-contained HTML report.
//!
//! Ports `ReviewState`, `AutoSegmentResult.save_review`, and
//! `_render_report` from `cp_anywhere/autosegment.py`. The output is meant to
//! be byte-identical to Python's for the same inputs, including Python's
//! `html.escape`, `json.dumps` (`ensure_ascii`, `", "`/`": "` separators,
//! `indent=2`), and `float.__repr__` number text.
//!
//! The module has no clock and no I/O: callers pass each decision's timestamp
//! (Python uses `datetime.now(UTC).isoformat()`) and write the returned
//! strings wherever they belong (`review.json`, `report.html`). It depends on
//! `serde` and `serde_json` only.
//!
//! [`ReportEvidence`] reads the JSON that `auto_classical` already emits
//! (`AutoClassicalResult`: `status`, `selected_pipeline_name`,
//! `selected_parameters`, `stage0`, `size`, `candidates`, `evaluations`,
//! `reference_scores`; unknown keys such as `configuration` and `outcomes` are
//! ignored) plus the fields the report needs that the search result lacks:
//! `stage0_profile`, `channels`, `seed`, and `cp_anywhere_version`. Maps keep
//! document order, because Python's dicts do. A `BTreeMap`-serialized `stage0`
//! therefore lists images in sorted order, not input order.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap; // codespell:ignore ser
use serde::{Deserialize, Deserializer, Serialize, Serializer};

// Pinned model provenance, copied from `autosegment.py` (_STARDIST_*,
// _INSTANSEG_*, _SPLINEDIST_*). The report names each model whose pipeline
// was a candidate.
pub(crate) const STARDIST_MODEL_NAME: &str = "2D_versatile_fluo";
pub(crate) const STARDIST_MODEL_SHA256: &str =
    "4d0c5663417544c88a6be2abaf09c4052f1202a71577425baa408d1a2d73741d";
pub(crate) const INSTANSEG_MODEL_NAME: &str = "single_channel_nuclei";
pub(crate) const INSTANSEG_FCN_SHA256: &str =
    "5707bb92e3ddc097f32498c4507a9739280c506ed0a4bf782561a77b9e8aaeb7";
pub(crate) const SPLINEDIST_MODEL_NAME: &str = "bbbc038_10";
pub(crate) const SPLINEDIST_MODEL_SHA256: &str =
    "c36989c35bdbdcf42f2a750439316a1d109b64fba1cc3f64740089179cbb8953";

// ---------------------------------------------------------------------------
// Review record
// ---------------------------------------------------------------------------

/// How much human review a run asks for (`review_mode` in Python).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReviewMode {
    Optional,
    Required,
    Disabled,
}

impl ReviewMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Optional => "optional",
            Self::Required => "required",
            Self::Disabled => "disabled",
        }
    }
}

/// One kind of reviewer decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReviewAction {
    Accept,
    Override,
    Reject,
}

impl ReviewAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accept => "accept",
            Self::Override => "override",
            Self::Reject => "reject",
        }
    }
}

/// One audit-trail entry. `selected` is set only for `override`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReviewDecision {
    pub action: ReviewAction,
    pub timestamp: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    pub reviewer: Option<String>,
    pub reason: String,
}

/// Stage 4's human-judgment provenance (`ReviewState` in Python).
///
/// `status` is free text like Python's (`"not_reviewed"`, `"awaiting_approval"`,
/// `"accepted"`, `"rejected"`); the caller picks the starting value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReviewState {
    pub review_mode: ReviewMode,
    pub status: String,
    pub decisions: Vec<ReviewDecision>,
}

impl ReviewState {
    pub fn new(review_mode: ReviewMode, status: impl Into<String>) -> Self {
        Self {
            review_mode,
            status: status.into(),
            decisions: Vec::new(),
        }
    }

    /// Accept the selection: status becomes `"accepted"`.
    pub fn accept(
        &mut self,
        timestamp: &str,
        reviewer: Option<&str>,
        reason: &str,
    ) -> Result<(), String> {
        self.record(ReviewAction::Accept, timestamp, None, reviewer, reason)
    }

    /// Choose another candidate: status becomes `"accepted"`. `selected` is
    /// stored as given, not checked against the candidates (as in Python).
    pub fn override_selection(
        &mut self,
        timestamp: &str,
        selected: &str,
        reviewer: Option<&str>,
        reason: &str,
    ) -> Result<(), String> {
        self.record(
            ReviewAction::Override,
            timestamp,
            Some(selected),
            reviewer,
            reason,
        )
    }

    /// Reject the selection: status becomes `"rejected"`.
    pub fn reject(
        &mut self,
        timestamp: &str,
        reviewer: Option<&str>,
        reason: &str,
    ) -> Result<(), String> {
        self.record(ReviewAction::Reject, timestamp, None, reviewer, reason)
    }

    fn record(
        &mut self,
        action: ReviewAction,
        timestamp: &str,
        selected: Option<&str>,
        reviewer: Option<&str>,
        reason: &str,
    ) -> Result<(), String> {
        if self.review_mode == ReviewMode::Disabled {
            return Err("review controls are disabled for this run".into());
        }
        self.decisions.push(ReviewDecision {
            action,
            timestamp: timestamp.to_owned(),
            selected: selected.map(str::to_owned),
            reviewer: reviewer.map(str::to_owned),
            reason: reason.to_owned(),
        });
        self.status = match action {
            ReviewAction::Accept | ReviewAction::Override => "accepted",
            ReviewAction::Reject => "rejected",
        }
        .to_owned();
        Ok(())
    }

    /// The `review.json` text: Python's `json.dumps(review.to_dict(), indent=2)`.
    /// No trailing newline, like `Path.write_text` of that string.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n  \"review_mode\": ");
        json_string(self.review_mode.as_str(), &mut out);
        out.push_str(",\n  \"status\": ");
        json_string(&self.status, &mut out);
        out.push_str(",\n  \"decisions\": ");
        if self.decisions.is_empty() {
            out.push_str("[]");
        } else {
            out.push_str("[\n");
            for (index, decision) in self.decisions.iter().enumerate() {
                if index > 0 {
                    out.push_str(",\n");
                }
                out.push_str("    {\n      \"action\": ");
                json_string(decision.action.as_str(), &mut out);
                out.push_str(",\n      \"timestamp\": ");
                json_string(&decision.timestamp, &mut out);
                if let Some(selected) = &decision.selected {
                    out.push_str(",\n      \"selected\": ");
                    json_string(selected, &mut out);
                }
                out.push_str(",\n      \"reviewer\": ");
                match &decision.reviewer {
                    Some(reviewer) => json_string(reviewer, &mut out),
                    None => out.push_str("null"),
                }
                out.push_str(",\n      \"reason\": ");
                json_string(&decision.reason, &mut out);
                out.push_str("\n    }");
            }
            out.push_str("\n  ]");
        }
        out.push_str("\n}");
        out
    }
}

// ---------------------------------------------------------------------------
// Report evidence
// ---------------------------------------------------------------------------

/// A JSON object whose keys keep document order (Python `dict` order).
/// A repeated key keeps its first position and takes the last value.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderedMap<V>(pub Vec<(String, V)>);

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<V> OrderedMap<V> {
    pub fn get(&self, key: &str) -> Option<&V> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<V: Serialize> Serialize for OrderedMap<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in &self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl<'de, V: Deserialize<'de>> Deserialize<'de> for OrderedMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Entries<V>(std::marker::PhantomData<V>);
        impl<'de, V: Deserialize<'de>> Visitor<'de> for Entries<V> {
            type Value = OrderedMap<V>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut entries: Vec<(String, V)> = Vec::new();
                while let Some((key, value)) = access.next_entry::<String, V>()? {
                    match entries.iter_mut().find(|(k, _)| *k == key) {
                        Some(slot) => slot.1 = value,
                        None => entries.push((key, value)),
                    }
                }
                Ok(OrderedMap(entries))
            }
        }
        deserializer.deserialize_map(Entries(std::marker::PhantomData))
    }
}

/// A search parameter value: Python's `float | str | bool`, plus integers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Flag(bool),
    Number(serde_json::Number),
    Text(String),
}

/// The run's seed. Matches the shapes of `AutoSeed` (a JSON integer, or
/// `{"negative": bool, "words": [u32...]}` with the magnitude least
/// significant word first) and also accepts any unsigned 64-bit integer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum ReportSeed {
    Integer(i64),
    Unsigned(u64),
    Words { negative: bool, words: Vec<u32> },
}

impl fmt::Display for ReportSeed {
    /// Exact decimal text, as Python's `str(int)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(value) => write!(f, "{value}"),
            Self::Unsigned(value) => write!(f, "{value}"),
            Self::Words { negative, words } => {
                let digits = words_to_decimal(words);
                if *negative && digits != "0" {
                    f.write_str("-")?;
                }
                f.write_str(&digits)
            }
        }
    }
}

fn words_to_decimal(words: &[u32]) -> String {
    let mut limbs = words.to_vec();
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    let mut chunks: Vec<u32> = Vec::new();
    while !limbs.is_empty() {
        let mut remainder = 0_u64;
        for limb in limbs.iter_mut().rev() {
            let current = (remainder << 32) | u64::from(*limb);
            *limb = u32::try_from(current / 1_000_000_000).expect("quotient fits a word");
            remainder = current % 1_000_000_000;
        }
        chunks.push(u32::try_from(remainder).expect("remainder below 1e9"));
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
    }
    let Some((top, rest)) = chunks.split_last() else {
        return "0".into();
    };
    let mut out = top.to_string();
    for chunk in rest.iter().rev() {
        write!(out, "{chunk:09}").expect("write to String");
    }
    out
}

/// Stage 0 decision for one image (`pass`, `review`, or `fail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage0Status {
    Pass,
    Review,
    Fail,
}

impl Stage0Status {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Review => "review",
            Self::Fail => "fail",
        }
    }
}

/// The report's view of a `QualityReport`; metrics and reasons are ignored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0Row {
    pub status: Stage0Status,
    pub criteria_failed: OrderedMap<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0Profile {
    pub name: String,
    pub version: String,
}

/// Where the object size came from (`AutoSizeEvidence`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SizeEvidence {
    pub source: String,
    #[serde(default)]
    pub typical_diameter_um: Option<f64>,
    #[serde(default)]
    pub pooled_diameter_px: Option<f64>,
    #[serde(default)]
    pub typical_diameter_px: OrderedMap<f64>,
    #[serde(default)]
    pub estimated_diameter_px: OrderedMap<f64>,
    #[serde(default)]
    pub pixel_size_um: OrderedMap<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceScoresEvidence {
    pub nuclei_f1: f64,
    pub cells_dice: f64,
}

/// One searched pipeline (`ClassicalTrial`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateEvidence {
    pub pipeline_name: String,
    pub parameters: OrderedMap<ParamValue>,
    pub score: f64,
    #[serde(default)]
    pub reference_scores: Option<ReferenceScoresEvidence>,
}

/// One per-image evaluation row (`AutoEvaluation`). Carried, not rendered:
/// the Python report does not show evaluations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluationEvidence {
    pub image_id: String,
    pub pipeline_name: String,
    pub phase: String,
    pub failures: Vec<String>,
}

/// Everything `render_report` reads from a finished AutoSegment run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportEvidence {
    pub status: String,
    pub selected_pipeline_name: Option<String>,
    /// Carried, not rendered (Python's report shows candidate parameters only).
    #[serde(default)]
    pub selected_parameters: Option<OrderedMap<ParamValue>>,
    pub stage0_profile: Stage0Profile,
    /// Image ID to its Stage 0 row, in report order.
    pub stage0: OrderedMap<Stage0Row>,
    pub size: SizeEvidence,
    pub candidates: Vec<CandidateEvidence>,
    #[serde(default)]
    pub evaluations: Vec<EvaluationEvidence>,
    /// Keyed `"tuning"` and `"held_out"`.
    #[serde(default)]
    pub reference_scores: BTreeMap<String, ReferenceScoresEvidence>,
    /// Role (`nuclei`, `cells`) to channel name, in Python's insertion order.
    pub channels: OrderedMap<String>,
    pub seed: ReportSeed,
    pub cp_anywhere_version: String,
}

// ---------------------------------------------------------------------------
// Python-compatible text
// ---------------------------------------------------------------------------

/// `html.escape(text)` with `quote=True`.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}

/// `json.dumps(str)` with `ensure_ascii=True`.
pub(crate) fn json_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(ch),
            other => {
                let mut units = [0_u16; 2];
                for unit in other.encode_utf16(&mut units) {
                    write!(out, "\\u{unit:04x}").expect("write to String");
                }
            }
        }
    }
    out.push('"');
}

/// `repr(float)` for a finite value; `nan`/`inf` as `str(float)`.
fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.into();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // `{:e}` finds the shortest digit count that round-trips, but on exact
    // ties its digit choice can differ from Python's (David Gay) repr. The
    // correctly rounded text at that length is the closest, ties to even.
    let shortest = format!("{:e}", value.abs());
    let length = shortest
        .split_once('e')
        .expect("exponent marker")
        .0
        .replace('.', "")
        .len();
    let scientific = format!("{:.*e}", length - 1, value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent marker");
    let exponent: i32 = exponent.parse().expect("integer exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let point = exponent + 1; // decimal point position relative to `digits`
    let length = i32::try_from(digits.len()).expect("short digit string");
    if -4 < point && point <= 16 {
        let body = if point <= 0 {
            format!(
                "0.{}{digits}",
                "0".repeat(usize::try_from(-point).expect("non-negative"))
            )
        } else if point >= length {
            format!(
                "{digits}{}.0",
                "0".repeat(usize::try_from(point - length).expect("non-negative"))
            )
        } else {
            let split = usize::try_from(point).expect("positive");
            format!("{}.{}", &digits[..split], &digits[split..])
        };
        format!("{sign}{body}")
    } else {
        let (head, tail) = digits.split_at(1);
        let fraction = if tail.is_empty() {
            String::new()
        } else {
            format!(".{tail}")
        };
        let exp = point - 1;
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{head}{fraction}e{exp_sign}{:02}", exp.abs())
    }
}

/// `json.dumps(float)`: like `repr`, but `NaN`/`Infinity`.
pub(crate) fn json_float(value: f64) -> String {
    if value.is_nan() {
        "NaN".into()
    } else if value.is_infinite() {
        if value < 0.0 { "-Infinity" } else { "Infinity" }.into()
    } else {
        float_repr(value)
    }
}

/// `f"{value:.{precision}f}"`.
fn fixed(value: f64, precision: usize) -> String {
    if value.is_nan() {
        "nan".into()
    } else if value.is_infinite() {
        if value < 0.0 { "-inf" } else { "inf" }.into()
    } else {
        format!("{value:.precision$}")
    }
}

/// `str(round(value, 4))`.
fn round4_text(value: f64) -> String {
    if !value.is_finite() {
        return float_repr(value);
    }
    let rounded: f64 = format!("{value:.4}").parse().expect("decimal text");
    float_repr(rounded)
}

fn json_param(value: &ParamValue, out: &mut String) {
    match value {
        ParamValue::Flag(flag) => out.push_str(if *flag { "true" } else { "false" }),
        ParamValue::Text(text) => json_string(text, out),
        ParamValue::Number(number) => {
            if number.is_i64() || number.is_u64() {
                out.push_str(&number.to_string());
            } else {
                out.push_str(&json_float(number.as_f64().expect("finite number")));
            }
        }
    }
}

/// Compact `json.dumps(dict)` with Python's default separators.
fn json_object<V>(map: &OrderedMap<V>, write: impl Fn(&V, &mut String)) -> String {
    let mut out = String::from("{");
    for (index, (key, value)) in map.0.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        json_string(key, &mut out);
        out.push_str(": ");
        write(value, &mut out);
    }
    out.push('}');
    out
}

fn size_text(size: &SizeEvidence) -> String {
    if let Some(um) = size.typical_diameter_um {
        format!("{} um", fixed(um, 1))
    } else if let Some(px) = size.pooled_diameter_px {
        format!("{} px (no pixel size given)", fixed(px, 1))
    } else {
        "none".into()
    }
}

// ---------------------------------------------------------------------------
// HTML report
// ---------------------------------------------------------------------------

/// The self-contained, offline HTML report (`AutoSegmentResult.report`).
/// Every value from the evidence or review record is escaped; the output
/// embeds no remote resources.
pub fn render_report(evidence: &ReportEvidence, review: &ReviewState) -> String {
    let count = |wanted: Stage0Status| {
        evidence
            .stage0
            .0
            .iter()
            .filter(|(_, row)| row.status == wanted)
            .count()
    };
    let stage0_rows: String = evidence
        .stage0
        .iter()
        .map(|(image_id, row)| {
            format!(
                "<tr><td>{}</td><td>{}</td><td>{}</td></tr>",
                escape(image_id),
                row.status.as_str(),
                escape(&json_object(&row.criteria_failed, |flag, out| out
                    .push_str(if *flag { "true" } else { "false" })))
            )
        })
        .collect();
    let candidate_rows: String = evidence
        .candidates
        .iter()
        .map(|trial| {
            format!(
                "<tr><td>{}</td><td>{}</td><td>{}</td></tr>",
                escape(&trial.pipeline_name),
                escape(&round4_text(trial.score)),
                escape(&json_object(&trial.parameters, json_param))
            )
        })
        .collect();

    let mut reference_note = String::new();
    if !evidence.reference_scores.is_empty() {
        let rows: String = [("tuning", "Tuning"), ("held_out", "Held out")]
            .iter()
            .map(
                |(phase, label)| match evidence.reference_scores.get(*phase) {
                    Some(scores) => format!(
                        "<tr><td>{label}</td><td>{}</td><td>{}</td></tr>",
                        fixed(scores.nuclei_f1, 4),
                        fixed(scores.cells_dice, 4)
                    ),
                    None => {
                        format!("<tr><td>{label}</td><td colspan=\"2\">Not available</td></tr>")
                    }
                },
            )
            .collect();
        reference_note = format!(
            "<h2>Reference agreement</h2><table><tr><th>Split</th><th>Nuclei F1 (IoU 0.5)</th>\
             <th>Cells foreground Dice</th></tr>{rows}</table>"
        );
    }

    let has = |name: &str| evidence.candidates.iter().any(|c| c.pipeline_name == name);
    let mut model_note = String::new();
    if has("stardist") {
        model_note.push_str(&format!(
            "<p>StarDist model: {}. SHA-256: {}.</p>",
            escape(STARDIST_MODEL_NAME),
            escape(STARDIST_MODEL_SHA256)
        ));
    }
    if has("instanseg") {
        model_note.push_str(&format!(
            "<p>InstanSeg model: {}. SHA-256: {}.</p>",
            escape(INSTANSEG_MODEL_NAME),
            escape(INSTANSEG_FCN_SHA256)
        ));
    }
    if has("splinedist") {
        model_note.push_str(&format!(
            "<p>SplineDist model: {}. SHA-256: {}.</p>",
            escape(SPLINEDIST_MODEL_NAME),
            escape(SPLINEDIST_MODEL_SHA256)
        ));
    }

    let selected = evidence
        .selected_pipeline_name
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or("none");
    let seed = escape(&evidence.seed.to_string());
    let channels = escape(&json_object(&evidence.channels, |name, out| {
        json_string(name, out);
    }));

    format!(
        "<!DOCTYPE html>\n\
<html lang=\"en\">\n\
<head><meta charset=\"utf-8\"><title>cp-anywhere AutoSegment report</title></head>\n\
<body>\n\
<h1>cp-anywhere AutoSegment report</h1>\n\
\n\
<h2>Image-quality gate</h2>\n\
<p>Profile: {profile}\n\
({version}).\n\
Accepted: {accepted}. Rejected: {rejected}.\n\
Review: {review_count}.</p>\n\
<table><tr><th>Image</th><th>Status</th><th>Criteria failed</th></tr>\n\
{stage0_rows}</table>\n\
\n\
<h2>Decision summary</h2>\n\
<p>Status: {status}. Selected pipeline:\n\
{selected}.\n\
Seed: {seed}. Channels: {channels}.</p>\n\
\n\
<h2>Object size</h2>\n\
<p>Source: {source}.\n\
Typical diameter: {size}.</p>\n\
\n\
<h2>Parameter search</h2>\n\
<table><tr><th>Pipeline</th><th>Score</th><th>Parameters</th></tr>{candidate_rows}</table>\n\
{reference_note}\n\
\n\
<h2>Human review</h2>\n\
<p>Review mode: {review_mode}.\n\
Status: {review_status}.\n\
Decisions: {decisions}.</p>\n\
\n\
<h2>Reproducibility</h2>\n\
<p>cp-anywhere {cp_version}. Seed {seed}.</p>\n\
{model_note}\n\
<p>This report embeds no remote resources. The method catalog and\n\
literature references are not yet included in this reduced report.</p>\n\
</body>\n\
</html>\n",
        profile = escape(&evidence.stage0_profile.name),
        version = escape(&evidence.stage0_profile.version),
        accepted = count(Stage0Status::Pass),
        rejected = count(Stage0Status::Fail),
        review_count = count(Stage0Status::Review),
        status = escape(&evidence.status),
        selected = escape(selected),
        source = escape(&evidence.size.source),
        size = escape(&size_text(&evidence.size)),
        review_mode = review.review_mode.as_str(),
        review_status = escape(&review.status),
        decisions = review.decisions.len(),
        cp_version = escape(&evidence.cp_anywhere_version),
    )
}
