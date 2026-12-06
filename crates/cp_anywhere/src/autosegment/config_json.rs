//! `segmentation-config.json`: the selected pipeline, settings, and provenance.
//!
//! Ports `AutoSegmentResult.save` from `cp_anywhere/autosegment.py`. The text
//! is byte-identical to `json.dumps(payload, indent=2)`: key order, `ensure_ascii`
//! escapes, Python `float.__repr__` number text, and no trailing newline.
//!
//! The caller supplies the fields Python builds from the finished run
//! ([`SegmentationConfig`]): this module adds the pinned `model` block for the
//! model-backed pipelines and writes the text. Values Python passes through as
//! plain data (`parameters`, `size`, `reference_scores`, the size range, and
//! `cppipe_settings`) are carried as [`JsonValue`], which keeps key order and
//! the difference between `1` and `1.0`. Send the JSON text as produced by
//! Python's `json.dumps`; a JavaScript `JSON.stringify` writes `1.0` as `1`,
//! and the output then says `1`.

use std::fmt;

use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use super::classical::Parameters;
use super::cppipe_seed::{seeded_settings, CppipeSeed, Setting, Settings};
use super::review::{
    json_float, json_string, OrderedMap, ReportSeed, INSTANSEG_FCN_SHA256, INSTANSEG_MODEL_NAME,
    SPLINEDIST_MODEL_NAME, SPLINEDIST_MODEL_SHA256, STARDIST_MODEL_NAME, STARDIST_MODEL_SHA256,
};

// Pinned model provenance that only `save` writes (`_INSTANSEG_*`,
// `_SPLINEDIST_*`, `_CELLPOSE_*` in `autosegment.py`).
const INSTANSEG_TORCHSCRIPT_SHA256: &str =
    "118066231fb7753ffb048bcd2164186397bcc5c8fc4ad7f826efe928b515794c";
const INSTANSEG_SOURCE_URL: &str = "https://github.com/instanseg/instanseg/releases/download/\
instanseg_models_v0.1.2/single_channel_nuclei.zip";
const SPLINEDIST_WEIGHTS_SHA256: &str =
    "4c1bf5547d91f95ebd9723a03a75ec605c0d117cdec0272c10936125a03b9995";
const SPLINEDIST_SOURCE_URL: &str =
    "https://zenodo.org/records/7193306/files/splinedist_models.zip";
const CELLPOSE_MODEL_NAME: &str = "nucleitorch_0";
const CELLPOSE_ONNX_SHA256: &str =
    "a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0";
const CELLPOSE_WEIGHTS_SHA256: &str =
    "89ca45e4a45048d5010d29621466b1274b91b3dcb9714dce9f9e90a9a8671303";
const CELLPOSE_SOURCE_URL: &str = "https://www.cellpose.org/models/nucleitorch_0";

/// Any JSON value, with object keys in document order (Python `dict` order).
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<JsonValue>),
    Object(OrderedMap<JsonValue>),
    /// Number text written as is (an integer beyond 64 bits). Never parsed.
    #[doc(hidden)]
    Raw(String),
}

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Any;
        impl<'de> Visitor<'de> for Any {
            type Value = JsonValue;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_unit<E>(self) -> Result<JsonValue, E> {
                Ok(JsonValue::Null)
            }
            fn visit_none<E>(self) -> Result<JsonValue, E> {
                Ok(JsonValue::Null)
            }
            fn visit_bool<E>(self, value: bool) -> Result<JsonValue, E> {
                Ok(JsonValue::Bool(value))
            }
            fn visit_i64<E>(self, value: i64) -> Result<JsonValue, E> {
                Ok(JsonValue::Number(value.into()))
            }
            fn visit_u64<E>(self, value: u64) -> Result<JsonValue, E> {
                Ok(JsonValue::Number(value.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<JsonValue, E> {
                serde_json::Number::from_f64(value)
                    .map(JsonValue::Number)
                    .ok_or_else(|| E::custom("JSON numbers must be finite"))
            }
            fn visit_str<E>(self, value: &str) -> Result<JsonValue, E> {
                Ok(JsonValue::String(value.to_owned()))
            }
            fn visit_string<E>(self, value: String) -> Result<JsonValue, E> {
                Ok(JsonValue::String(value))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonValue, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(JsonValue::Array(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonValue, A::Error> {
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, JsonValue>()? {
                    match entries.iter_mut().find(|(k, _)| *k == key) {
                        Some(slot) => slot.1 = value,
                        None => entries.push((key, value)),
                    }
                }
                Ok(JsonValue::Object(OrderedMap(entries)))
            }
        }
        deserializer.deserialize_any(Any)
    }
}

impl JsonValue {
    /// Append `json.dumps(value, indent=2)` text; `level` is the nesting depth.
    fn write(&self, level: usize, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Self::Number(number) => {
                if number.is_i64() || number.is_u64() {
                    out.push_str(&number.to_string());
                } else {
                    out.push_str(&json_float(number.as_f64().expect("finite number")));
                }
            }
            Self::String(text) => json_string(text, out),
            Self::Raw(digits) => out.push_str(digits),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    out.push_str(if index == 0 { "\n" } else { ",\n" });
                    indent(level + 1, out);
                    item.write(level + 1, out);
                }
                out.push('\n');
                indent(level, out);
                out.push(']');
            }
            Self::Object(map) => write_object(
                map.0.iter().map(|(key, value)| (key.as_str(), value)),
                level,
                out,
            ),
        }
    }
}

fn indent(level: usize, out: &mut String) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

/// An object whose values are written by [`JsonValue::write`].
fn write_object<'a>(
    entries: impl ExactSizeIterator<Item = (&'a str, &'a JsonValue)>,
    level: usize,
    out: &mut String,
) {
    if entries.len() == 0 {
        out.push_str("{}");
        return;
    }
    out.push('{');
    for (index, (key, value)) in entries.enumerate() {
        out.push_str(if index == 0 { "\n" } else { ",\n" });
        indent(level + 1, out);
        json_string(key, out);
        out.push_str(": ");
        value.write(level + 1, out);
    }
    out.push('\n');
    indent(level, out);
    out.push('}');
}

/// `AutoSegmentResult.policy` as `save` writes it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ObjectPolicyConfig {
    pub nuclei_exclude_border: bool,
    pub cells_discard_edge: bool,
    /// `null` or a two-item list, written as given.
    pub nuclei_size_range_px: Option<JsonValue>,
}

/// The caller-supplied fields of `segmentation-config.json`: everything
/// Python's `save` writes except the `model` block, which this module adds.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SegmentationConfig {
    pub cp_anywhere_version: String,
    pub status: String,
    pub selected_pipeline: Option<String>,
    pub parameters: Option<JsonValue>,
    pub channels: OrderedMap<String>,
    pub seed: ReportSeed,
    pub stage0_accepted: Vec<String>,
    pub stage0_rejected: Vec<String>,
    pub stage0_review: Vec<String>,
    /// `SizeEvidence.to_dict()`.
    pub size: JsonValue,
    pub reference_scores: JsonValue,
    pub object_policy: ObjectPolicyConfig,
    /// Python adds this key only for a seeded `.cppipe` run; leave it out (or
    /// `null`) otherwise.
    #[serde(default)]
    pub cppipe_settings: Option<JsonValue>,
}

fn text(value: &str) -> JsonValue {
    JsonValue::String(value.to_owned())
}

fn object(entries: &[(&str, JsonValue)]) -> JsonValue {
    JsonValue::Object(OrderedMap(
        entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect(),
    ))
}

/// The pinned `model` block for a model-backed pipeline, if any.
fn model_block(pipeline: &str) -> Option<JsonValue> {
    Some(match pipeline {
        "stardist" => object(&[
            ("name", text(STARDIST_MODEL_NAME)),
            ("sha256", text(STARDIST_MODEL_SHA256)),
        ]),
        "instanseg" => object(&[
            ("name", text(INSTANSEG_MODEL_NAME)),
            ("sha256", text(INSTANSEG_FCN_SHA256)),
            ("torchscript_sha256", text(INSTANSEG_TORCHSCRIPT_SHA256)),
            ("source_url", text(INSTANSEG_SOURCE_URL)),
        ]),
        "splinedist" => object(&[
            ("name", text(SPLINEDIST_MODEL_NAME)),
            ("sha256", text(SPLINEDIST_MODEL_SHA256)),
            ("weights_sha256", text(SPLINEDIST_WEIGHTS_SHA256)),
            ("source_url", text(SPLINEDIST_SOURCE_URL)),
        ]),
        "cellpose" => object(&[
            ("name", text(CELLPOSE_MODEL_NAME)),
            ("sha256", text(CELLPOSE_ONNX_SHA256)),
            ("weights_sha256", text(CELLPOSE_WEIGHTS_SHA256)),
            ("source_url", text(CELLPOSE_SOURCE_URL)),
        ]),
        _ => return None,
    })
}

impl SegmentationConfig {
    /// The `segmentation-config.json` text: Python's
    /// `json.dumps(payload, indent=2)`, without a trailing newline.
    pub fn to_json(&self) -> String {
        let strings =
            |items: &[String]| JsonValue::Array(items.iter().map(|item| text(item)).collect());
        let channels = JsonValue::Object(OrderedMap(
            self.channels
                .iter()
                .map(|(key, value)| (key.to_owned(), text(value)))
                .collect(),
        ));
        let policy = &self.object_policy;
        let object_policy = object(&[
            (
                "nuclei_exclude_border",
                JsonValue::Bool(policy.nuclei_exclude_border),
            ),
            (
                "cells_discard_edge",
                JsonValue::Bool(policy.cells_discard_edge),
            ),
            (
                "nuclei_size_range_px",
                policy
                    .nuclei_size_range_px
                    .clone()
                    .unwrap_or(JsonValue::Null),
            ),
        ]);
        let null = JsonValue::Null;
        let selected = self.selected_pipeline.as_deref();

        let mut out = String::from("{");
        let mut field = |key: &str, value: &JsonValue| {
            out.push_str(if out.len() == 1 { "\n  " } else { ",\n  " });
            json_string(key, &mut out);
            out.push_str(": ");
            value.write(1, &mut out);
        };
        field("cp_anywhere_version", &text(&self.cp_anywhere_version));
        field("status", &text(&self.status));
        field("selected_pipeline", &selected.map_or(null.clone(), text));
        field("parameters", self.parameters.as_ref().unwrap_or(&null));
        field("channels", &channels);
        field("seed", &JsonValue::Raw(self.seed.to_string()));
        field("stage0_accepted", &strings(&self.stage0_accepted));
        field("stage0_rejected", &strings(&self.stage0_rejected));
        field("stage0_review", &strings(&self.stage0_review));
        field("size", &self.size);
        field("reference_scores", &self.reference_scores);
        field("object_policy", &object_policy);
        if let Some(settings) = &self.cppipe_settings {
            field("cppipe_settings", settings);
        }
        if let Some(model) = selected.and_then(model_block) {
            field("model", &model);
        }
        out.push_str("\n}");
        out
    }
}

// Key order of the seed settings, as Python's translation builds them. Keys
// the seed lacks are skipped; any others follow in sorted order.
const PRIMARY_ORDER: [&str; 24] = [
    "min_diameter",
    "max_diameter",
    "exclude_size",
    "exclude_border_objects",
    "unclump_method",
    "watershed_method",
    "fill_holes",
    "low_resolution_maxima",
    "smoothing_filter_size",
    "maxima_suppression_size",
    "maximum_object_count",
    "threshold_scope",
    "threshold",
    "threshold_correction_factor",
    "threshold_smoothing_scale",
    "threshold_range",
    "log_transform",
    "assign_middle_to_foreground",
    "adaptive_window_size",
    "robust_background_lower_outlier_fraction",
    "robust_background_upper_outlier_fraction",
    "robust_background_averaging_method",
    "robust_background_variance_method",
    "robust_background_number_of_deviations",
];
const SECONDARY_ORDER: [&str; 18] = [
    "method",
    "fill_holes",
    "discard_edge",
    "regularization_factor",
    "distance_to_dilate",
    "threshold_scope",
    "threshold",
    "threshold_correction_factor",
    "threshold_smoothing_scale",
    "threshold_range",
    "log_transform",
    "assign_middle_to_foreground",
    "adaptive_window_size",
    "robust_background_lower_outlier_fraction",
    "robust_background_upper_outlier_fraction",
    "robust_background_averaging_method",
    "robust_background_variance_method",
    "robust_background_number_of_deviations",
];

fn setting_value(setting: &Setting) -> JsonValue {
    match setting {
        Setting::None => JsonValue::Null,
        Setting::Bool(flag) => JsonValue::Bool(*flag),
        Setting::Int(number) => JsonValue::Number((*number).into()),
        Setting::Float(number) => match serde_json::Number::from_f64(*number) {
            Some(number) => JsonValue::Number(number),
            // Python's `json.dumps` writes these three tokens.
            None if number.is_nan() => JsonValue::Raw("NaN".into()),
            None if *number > 0.0 => JsonValue::Raw("Infinity".into()),
            None => JsonValue::Raw("-Infinity".into()),
        },
        Setting::Text(text) => JsonValue::String(text.clone()),
        Setting::Tuple(items) => JsonValue::Array(items.iter().map(setting_value).collect()),
    }
}

fn ordered(settings: &Settings, order: &[&str]) -> JsonValue {
    let mut entries: Vec<(String, JsonValue)> = order
        .iter()
        .filter_map(|key| {
            settings
                .get(*key)
                .map(|value| ((*key).to_owned(), setting_value(value)))
        })
        .collect();
    entries.extend(
        settings
            .iter()
            .filter(|(key, _)| !order.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), setting_value(value))),
    );
    JsonValue::Object(OrderedMap(entries))
}

/// The `cppipe_settings` block `save` writes for a seeded run: the effective
/// Identify settings after the selected parameters are applied.
pub fn cppipe_settings_value(
    seed: &CppipeSeed,
    parameters: &Parameters,
) -> Result<JsonValue, String> {
    let (primary, secondary) = seeded_settings(seed, parameters)?;
    Ok(JsonValue::Object(OrderedMap(vec![
        ("primary".into(), ordered(&primary, &PRIMARY_ORDER)),
        ("secondary".into(), ordered(&secondary, &SECONDARY_ORDER)),
        (
            "shrink_primary".into(),
            JsonValue::Bool(seed.shrink_primary),
        ),
    ])))
}
