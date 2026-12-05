//! Read and patch a CellProfiler `.cppipe` pipeline for AutoSegment.
//!
//! A Rust port of `cp_anywhere._autosegment_cppipe`. [`load`] finds one enabled
//! `IdentifyPrimaryObjects` that feeds one enabled `IdentifySecondaryObjects`
//! (plus an optional linked `IdentifyTertiaryObjects`, which supplies the
//! shrink policy). [`write_settings`] and [`write`] copy the pipeline text and
//! replace only the setting lines whose value changed. Unrelated modules,
//! disabled modules, inactive threshold slots, unchanged settings and every
//! line ending (LF, CRLF or CR) stay byte-for-byte as they were.
//!
//! Rules that match the Python module:
//! * Distance - N does not threshold. A dormant `Measurement` threshold is
//!   kept as text, but `secondary["threshold"]` is then absent and the method
//!   cannot be switched to one that thresholds.
//! * A setting that has no exact text form (such as a fractional pixel
//!   diameter) is rejected, never rounded. The one exception is
//!   [`seeded_settings`], which rounds `*_distance_to_dilate` to whole pixels
//!   (half to even) exactly as Python's `ClassicalPipeline.seeded_settings`.
//! * Every error is a `String` with the same text Python's `CppipeError` has.
//!
//! One deliberate difference: whole-number settings are `i64`. Python also
//! accepts integers beyond that range; here they are an error.

use std::collections::BTreeMap;

use crate::autosegment::{Choice, ObjectPolicy, ParameterValue, Parameters};

type Res<T> = Result<T, String>;

const IPO: &str = "IdentifyPrimaryObjects";
const ISO: &str = "IdentifySecondaryObjects";
const ITO: &str = "IdentifyTertiaryObjects";
const IPO_REVISION: u32 = 15;
const ISO_REVISION: u32 = 10;
const ITO_REVISION: u32 = 3;
const THRESHOLD_SETTING_VERSION: &str = "12";

const IPO_FIELDS: [&str; 34] = [
    "x_name",
    "y_name",
    "size_range",
    "exclude_size",
    "exclude_border_objects",
    "unclump_method",
    "watershed_method",
    "smoothing_filter_size",
    "maxima_suppression_size",
    "low_res_maxima",
    "fill_holes",
    "automatic_smoothing",
    "automatic_suppression",
    "limit_choice",
    "maximum_object_count",
    "use_advanced",
    "threshold_setting_version",
    "threshold_scope",
    "global_operation",
    "threshold_smoothing_scale",
    "threshold_correction_factor",
    "threshold_range",
    "manual_threshold",
    "thresholding_measurement",
    "two_class_otsu",
    "log_transform",
    "assign_middle_to_foreground",
    "adaptive_window_size",
    "lower_outlier_fraction",
    "upper_outlier_fraction",
    "averaging_method",
    "variance_method",
    "number_of_deviations",
    "local_operation",
];
const ISO_FIELDS: [&str; 28] = [
    "x_name",
    "y_name",
    "method",
    "image_name",
    "distance_to_dilate",
    "regularization_factor",
    "wants_discard_edge",
    "wants_discard_primary",
    "new_primary_objects_name",
    "fill_holes",
    // The same 18 Threshold settings as `IPO_FIELDS[16..]`.
    "threshold_setting_version",
    "threshold_scope",
    "global_operation",
    "threshold_smoothing_scale",
    "threshold_correction_factor",
    "threshold_range",
    "manual_threshold",
    "thresholding_measurement",
    "two_class_otsu",
    "log_transform",
    "assign_middle_to_foreground",
    "adaptive_window_size",
    "lower_outlier_fraction",
    "upper_outlier_fraction",
    "averaging_method",
    "variance_method",
    "number_of_deviations",
    "local_operation",
];
const ITO_FIELDS: [&str; 4] = ["secondary", "primary", "output", "shrink"];

// --- Values ---------------------------------------------------------------

/// One keyword value, with the same variants Python uses (`None`, `bool`,
/// `int`, `float`, `str`, `tuple`). It serializes as plain JSON; an integer
/// stays an integer (`10`) and a float stays a float (`10.0`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Serialize, serde::Deserialize),
    serde(untagged)
)]
pub enum Setting {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Tuple(Vec<Setting>),
}

/// Keyword settings for one Identify module, keyed like the Python dicts.
pub type Settings = BTreeMap<String, Setting>;

/// An enabled, linked Identify pair read from a pipeline, with the text needed
/// to write it back. Build it with [`load`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Serialize, serde::Deserialize))]
pub struct CppipeSeed {
    /// `IdentifyPrimaryObjects` input image name.
    pub nuclei_image: String,
    /// `IdentifySecondaryObjects` input image name.
    pub cells_image: String,
    /// Primary settings. `maximum_object_count`, `smoothing_filter_size` and
    /// `maxima_suppression_size` are `None` when the module picks them itself.
    pub primary: Settings,
    /// Secondary settings. `threshold` is absent for a dormant Measurement
    /// threshold on Distance - N.
    pub secondary: Settings,
    /// True when a linked `IdentifyTertiaryObjects` shrinks the primary objects.
    pub shrink_primary: bool,
    // The original text, one entry per line with its line ending.
    lines: Vec<String>,
    ipo_offset: usize,
    iso_offset: usize,
}

impl CppipeSeed {
    /// The fixed object policy this pipeline implies. It has no size range.
    pub fn policy(&self) -> ObjectPolicy {
        let flag =
            |settings: &Settings, key: &str| matches!(settings.get(key), Some(Setting::Bool(true)));
        ObjectPolicy {
            nuclei_exclude_border: flag(&self.primary, "exclude_border_objects"),
            cells_discard_edge: flag(&self.secondary, "discard_edge"),
            nuclei_size_range_px: None,
        }
    }
}

// --- Python-compatible text helpers ---------------------------------------

/// Python `str.isspace` (Rust's set plus the four ASCII separators).
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn trim_eol(line: &str) -> &str {
    line.trim_end_matches(['\r', '\n'])
}

/// Python `repr(str)`.
fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() || (c.is_whitespace() && c != ' ') => {
                let code = c as u32;
                if code <= 0xff {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xffff {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr(float)`: the shortest text that reads back to the same value.
fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // `{:e}` gives the shortest round-trip digits, e.g. "1.28e0".
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().unwrap_or(0);
    // The value is 0.DIGITS * 10^point.
    let point = exponent + 1;
    let body = if point <= -4 || point > 16 {
        let tail = &digits[1..];
        let fraction = if tail.is_empty() {
            String::new()
        } else {
            format!(".{tail}")
        };
        let exponent = point - 1;
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{}{fraction}e{exponent_sign}{:02}",
            &digits[..1],
            exponent.abs()
        )
    } else if point <= 0 {
        format!("0.{}{digits}", "0".repeat((-point) as usize))
    } else if point as usize >= digits.len() {
        format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
    } else {
        format!(
            "{}.{}",
            &digits[..point as usize],
            &digits[point as usize..]
        )
    };
    format!("{sign}{body}")
}

/// Python `repr(value)` for a keyword value (a list prints like a tuple).
fn repr(value: &Setting) -> String {
    match value {
        Setting::None => "None".into(),
        Setting::Bool(true) => "True".into(),
        Setting::Bool(false) => "False".into(),
        Setting::Int(value) => value.to_string(),
        Setting::Float(value) => py_float_repr(*value),
        Setting::Text(text) => py_str_repr(text),
        Setting::Tuple(items) => {
            let parts: Vec<String> = items.iter().map(repr).collect();
            if parts.len() == 1 {
                format!("({},)", parts[0])
            } else {
                format!("({})", parts.join(", "))
            }
        }
    }
}

/// Python allows single underscores between digits in number text.
fn without_underscores(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    for (index, c) in chars.iter().enumerate() {
        if *c == '_' {
            let digit = |at: Option<&char>| at.is_some_and(char::is_ascii_digit);
            if index == 0 || !digit(chars.get(index - 1)) || !digit(chars.get(index + 1)) {
                return None;
            }
        }
    }
    Some(chars.into_iter().filter(|c| *c != '_').collect())
}

/// Python `float(text)`.
fn py_float(text: &str) -> Option<f64> {
    let text = text.trim_matches(py_space);
    without_underscores(text)?.parse().ok()
}

/// Python `int(text)`, limited to `i64`.
fn py_int(text: &str) -> Option<i64> {
    let text = text.trim_matches(py_space);
    without_underscores(text)?.parse().ok()
}

// --- Numbers --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Num {
    Int(i64),
    Float(f64),
}

impl Num {
    fn as_f64(self) -> f64 {
        match self {
            Num::Int(value) => value as f64,
            Num::Float(value) => value,
        }
    }

    fn text(self) -> String {
        match self {
            Num::Int(value) => value.to_string(),
            Num::Float(value) => py_float_repr(value),
        }
    }
}

impl From<Num> for Setting {
    fn from(value: Num) -> Self {
        match value {
            Num::Int(value) => Setting::Int(value),
            Num::Float(value) => Setting::Float(value),
        }
    }
}

/// Inclusive limits, with the text Python prints for them in messages.
#[derive(Clone, Copy)]
struct Bounds {
    min: f64,
    max: f64,
    text: &'static str,
}

const ANY: Bounds = Bounds {
    min: f64::NEG_INFINITY,
    max: f64::INFINITY,
    text: "[-inf, inf]",
};
const NONNEGATIVE: Bounds = Bounds {
    min: 0.0,
    max: f64::INFINITY,
    text: "[0.0, inf]",
};
const POSITIVE_INTEGER: Bounds = Bounds {
    min: 1.0,
    max: f64::INFINITY,
    text: "[1.0, inf]",
};
const UNIT_RANGE: Bounds = Bounds {
    min: 0.0,
    max: 1.0,
    text: "[0.0, 1.0]",
};
const OBJECT_COUNT: Bounds = Bounds {
    min: 2.0,
    max: f64::INFINITY,
    text: "[2, inf]",
};

/// 2^63, the first `f64` that no longer fits an `i64`.
const I64_LIMIT: f64 = 9_223_372_036_854_775_808.0;

fn parse_number(raw: &str, name: &str, integer: bool) -> Res<Num> {
    let parsed = if integer {
        py_int(raw).map(Num::Int)
    } else {
        py_float(raw).map(Num::Float)
    };
    parsed.ok_or_else(|| format!("invalid {name}: {}", py_str_repr(raw)))
}

/// Python `_number`: a finite number inside `bounds` (a whole number if asked).
fn number(value: &Setting, setting: &str, integer: bool, bounds: Bounds) -> Res<Num> {
    let numeric = match value {
        Setting::Int(value) => Some(*value as f64),
        Setting::Float(value) => Some(*value),
        _ => None,
    };
    if let Some(x) = numeric {
        if bounds.min <= x && x <= bounds.max && x.is_finite() {
            if !integer {
                return Ok(Num::Float(x));
            }
            match value {
                Setting::Int(value) => return Ok(Num::Int(*value)),
                _ if x == x.trunc() && (-I64_LIMIT..I64_LIMIT).contains(&x) => {
                    return Ok(Num::Int(x as i64));
                }
                _ => {}
            }
        }
    }
    let kind = if integer { "an integer" } else { "a number" };
    Err(format!(
        "{setting} must be {kind} in {}; got {}",
        bounds.text,
        repr(value)
    ))
}

/// Python `_range`: an ordered `(minimum, maximum)` pair.
fn range_pair(value: &Setting, setting: &str, integer: bool) -> Res<(Num, Num)> {
    if let Setting::Tuple(items) = value {
        if let [low, high] = items.as_slice() {
            let bounds = if integer {
                POSITIVE_INTEGER
            } else {
                UNIT_RANGE
            };
            let low = number(low, setting, integer, bounds)?;
            let high = number(high, setting, integer, bounds)?;
            if low.as_f64() <= high.as_f64() {
                return Ok((low, high));
            }
        }
    }
    Err(format!(
        "{setting} must be an ordered (minimum, maximum) pair; got {}",
        repr(value)
    ))
}

// --- Choices --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Opt {
    Text(&'static str),
    Flag(bool),
}

impl Opt {
    fn setting(self) -> Setting {
        match self {
            Opt::Text(text) => Setting::Text(text.into()),
            Opt::Flag(flag) => Setting::Bool(flag),
        }
    }

    fn text(self) -> &'static str {
        match self {
            Opt::Text(text) => text,
            Opt::Flag(_) => "",
        }
    }
}

type Choices = &'static [(&'static str, Opt)];

const YES_NO: Choices = &[("Yes", Opt::Flag(true)), ("No", Opt::Flag(false))];
const MIDDLE: Choices = &[
    ("Foreground", Opt::Flag(true)),
    ("Background", Opt::Flag(false)),
];
const UNCLUMP: Choices = &[
    ("None", Opt::Text("none")),
    ("Intensity", Opt::Text("intensity")),
    ("Shape", Opt::Text("shape")),
];
const WATERSHED: Choices = &[
    ("None", Opt::Text("none")),
    ("Intensity", Opt::Text("intensity")),
    ("Shape", Opt::Text("shape")),
    ("Propagate", Opt::Text("propagate")),
];
const FILL_HOLES: Choices = &[
    ("Never", Opt::Text("never")),
    ("After declumping only", Opt::Text("after_declump_only")),
    (
        "After both thresholding and declumping",
        Opt::Text("after_thresholding_and_declump"),
    ),
];
const THRESHOLD_SCOPE: Choices = &[
    ("Global", Opt::Text("global")),
    ("Adaptive", Opt::Text("adaptive")),
];
const GLOBAL_OPERATIONS: Choices = &[
    ("Manual", Opt::Text("manual")),
    ("Otsu", Opt::Text("otsu")),
    ("Minimum Cross-Entropy", Opt::Text("li")),
    ("Robust Background", Opt::Text("robust_background")),
    ("Measurement", Opt::Text("measurement")),
];
const LOCAL_OPERATIONS: Choices = &[
    ("Otsu", Opt::Text("otsu")),
    ("Minimum Cross-Entropy", Opt::Text("li")),
    ("Robust Background", Opt::Text("robust_background")),
    ("Sauvola", Opt::Text("sauvola")),
];
const OTSU_CLASSES: Choices = &[
    ("Two classes", Opt::Text("otsu")),
    ("Three classes", Opt::Text("otsu_three_class")),
];
const AVERAGING: Choices = &[
    ("Mean", Opt::Text("mean")),
    ("Median", Opt::Text("median")),
    ("Mode", Opt::Text("mode")),
];
const VARIANCE: Choices = &[
    ("Standard deviation", Opt::Text("sd")),
    ("Median absolute deviation", Opt::Text("mad")),
];
const SECONDARY_METHOD: Choices = &[
    ("Propagation", Opt::Text("propagation")),
    ("Distance - N", Opt::Text("distance_n")),
    ("Watershed - Image", Opt::Text("watershed_image")),
    ("Watershed - Gradient", Opt::Text("watershed_gradient")),
];
const LIMIT: Choices = &[("Continue", Opt::Flag(false)), ("Erase", Opt::Flag(true))];

/// Python `_choose`: the option for a saved label.
fn choose(choices: Choices, label: &str, setting: &str) -> Res<Opt> {
    choices
        .iter()
        .find(|(name, _)| *name == label)
        .map(|(_, option)| *option)
        .ok_or_else(|| format!("unsupported {setting}: {}", py_str_repr(label)))
}

fn choose_flag(choices: Choices, label: &str, setting: &str) -> Res<bool> {
    Ok(choose(choices, label, setting)? == Opt::Flag(true))
}

/// Python `_display`: the saved label for a value of exactly the same type.
fn display(choices: Choices, value: &Setting, setting: &str) -> Res<(&'static str, Opt)> {
    choices
        .iter()
        .find(|(_, option)| option.setting() == *value)
        .map(|(label, option)| (*label, *option))
        .ok_or_else(|| format!("unsupported {setting}: {}", repr(value)))
}

// --- Modules --------------------------------------------------------------

struct Module {
    name: &'static str,
    offset: usize,
    fields: &'static [&'static str],
    values: BTreeMap<&'static str, String>,
}

impl Module {
    fn raw(&self, field: &str) -> &str {
        self.values.get(field).map_or("", String::as_str)
    }
}

/// Python's module header pattern `([^\s:]+):\[(.*)\][ \t]*` on one full line.
fn module_header(line: &str) -> Option<(&str, &str)> {
    let (name, rest) = line.split_once(':')?;
    if name.is_empty() || name.chars().any(py_space) {
        return None;
    }
    let inner = rest
        .strip_prefix('[')?
        .trim_end_matches([' ', '\t'])
        .strip_suffix(']')?;
    Some((name, inner))
}

fn has_revision(header: &str, revision: u32) -> bool {
    let needle = format!("variable_revision_number:{revision}");
    header.match_indices(&needle).any(|(at, _)| {
        let bytes = header.as_bytes();
        let before = at.checked_sub(1).map(|i| bytes[i]);
        let after = bytes.get(at + needle.len());
        matches!(before, Some(b'[' | b'|')) && matches!(after, Some(b'|' | b']'))
    })
}

fn read_module(
    lines: &[String],
    offset: usize,
    name: &'static str,
    revision: u32,
    fields: &'static [&'static str],
) -> Res<Module> {
    let header = lines
        .get(offset)
        .map(|line| trim_eol(line))
        .and_then(|line| module_header(line).map(|(found, _)| (line, found)))
        .filter(|(_, found)| *found == name)
        .map(|(line, _)| line)
        .ok_or_else(|| format!("{name}: the seed does not match its pipeline text"))?;
    if !has_revision(header, revision) {
        return Err(format!(
            "{name}: unsupported module revision (expected {revision}); \
             re-save in CellProfiler 4.2.8"
        ));
    }
    let mut saved = Vec::new();
    for line in &lines[offset + 1..] {
        if line.chars().all(py_space) || module_header(trim_eol(line)).is_some() {
            break;
        }
        match trim_eol(line).split_once(':') {
            Some((label, value)) if label.starts_with([' ', '\t']) => saved.push(value),
            _ => {
                return Err(format!(
                    "{name}: malformed setting line {}",
                    py_str_repr(line.trim_end_matches(py_space))
                ));
            }
        }
    }
    if saved.len() != fields.len() {
        return Err(format!(
            "{name}: expected {} settings, found {}",
            fields.len(),
            saved.len()
        ));
    }
    Ok(Module {
        name,
        offset,
        fields,
        values: fields
            .iter()
            .copied()
            .zip(saved.into_iter().map(str::to_owned))
            .collect(),
    })
}

/// Split like Python file iteration with `newline=""`: LF, CRLF and CR end a line.
fn split_lines(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let (mut lines, mut start, mut at) = (Vec::new(), 0, 0);
    while at < bytes.len() {
        let end = match bytes[at] {
            b'\n' => at + 1,
            b'\r' if bytes.get(at + 1) == Some(&b'\n') => at + 2,
            b'\r' => at + 1,
            _ => {
                at += 1;
                continue;
            }
        };
        lines.push(text[start..end].to_owned());
        (start, at) = (end, end);
    }
    if start < text.len() {
        lines.push(text[start..].to_owned());
    }
    lines
}

fn enabled_modules(lines: &[String]) -> [Vec<usize>; 3] {
    let mut found: [Vec<usize>; 3] = Default::default();
    for (index, line) in lines.iter().enumerate() {
        let Some((name, inner)) = module_header(trim_eol(line)) else {
            continue;
        };
        let slot = match name {
            IPO => 0,
            ISO => 1,
            ITO => 2,
            _ => continue,
        };
        if !inner.split('|').any(|part| part == "enabled:False") {
            found[slot].push(index);
        }
    }
    found
}

// --- Patching one module --------------------------------------------------

enum Kind {
    Primary,
    Secondary,
}

struct Patch<'a> {
    module: &'a Module,
    values: BTreeMap<&'static str, String>,
    changes: &'a Settings,
    config: Settings,
}

impl<'a> Patch<'a> {
    fn raw(&self, field: &str) -> &'a str {
        let module: &'a Module = self.module;
        module.raw(field)
    }

    /// The caller's value for `key`, or `default`; either way it is recorded.
    fn get(&mut self, key: &str, default: Setting) -> Setting {
        let value = self.changes.get(key).cloned().unwrap_or(default);
        self.config.insert(key.to_owned(), value.clone());
        value
    }

    fn choice(
        &mut self,
        key: &'static str,
        choices: Choices,
        field: Option<&'static str>,
    ) -> Res<Opt> {
        let field = field.unwrap_or(key);
        let original = choose(choices, self.raw(field), field)?;
        let wanted = self.get(key, original.setting());
        let (label, option) = display(choices, &wanted, key)?;
        self.values.insert(field, label.to_owned());
        Ok(option)
    }

    fn numeric(
        &mut self,
        key: &'static str,
        field: Option<&'static str>,
        integer: bool,
        bounds: Bounds,
        auto: Option<&'static str>,
    ) -> Res<()> {
        let field = field.unwrap_or(key);
        let original = parse_number(self.raw(field), field, integer)?;
        let automatic = match auto {
            Some(auto) => choose_flag(YES_NO, self.raw(auto), auto)?,
            None => false,
        };
        let default = if automatic {
            Setting::None
        } else {
            original.into()
        };
        let value = self.get(key, default);
        if let Some(auto) = auto {
            let label = if value == Setting::None { "Yes" } else { "No" };
            self.values.insert(auto, label.to_owned());
            if value == Setting::None {
                return Ok(());
            }
        }
        let wanted = number(&value, key, integer, bounds)?;
        if wanted != original {
            self.values.insert(field, wanted.text());
        }
        Ok(())
    }

    fn range(&mut self, field: &'static str, diameter: bool) -> Res<()> {
        let original = self
            .raw(field)
            .split(',')
            .map(|part| parse_number(part, field, diameter))
            .collect::<Res<Vec<Num>>>()?;
        let value = if diameter {
            let as_tuple = Setting::Tuple(original.iter().map(|n| (*n).into()).collect());
            let (low, high) = range_pair(&as_tuple, field, true)?;
            Setting::Tuple(vec![
                self.get("min_diameter", low.into()),
                self.get("max_diameter", high.into()),
            ])
        } else {
            let as_tuple = Setting::Tuple(original.iter().map(|n| (*n).into()).collect());
            self.get(field, as_tuple)
        };
        let (low, high) = range_pair(&value, field, diameter)?;
        if original != [low, high] {
            self.values
                .insert(field, format!("{},{}", low.text(), high.text()));
        }
        if !diameter {
            self.config.insert(
                field.to_owned(),
                Setting::Tuple(vec![low.into(), high.into()]),
            );
        }
        Ok(())
    }

    fn threshold_method(&mut self, original_method: &str) -> Res<String> {
        let scope = self
            .choice("threshold_scope", THRESHOLD_SCOPE, None)?
            .text();
        let (methods, slot) = if scope == "global" {
            (GLOBAL_OPERATIONS, "global_operation")
        } else {
            (LOCAL_OPERATIONS, "local_operation")
        };
        let classes = choose(OTSU_CLASSES, self.raw("two_class_otsu"), "Otsu classes")?;
        let original = match original_method {
            "manual" => Setting::Float(py_float_or_err(self.raw("manual_threshold"))?),
            "otsu" => classes.setting(),
            other => Setting::Text(other.to_owned()),
        };
        let value = self.get("threshold", original);
        let method = match &value {
            Setting::Text(text) if OTSU_CLASSES.iter().any(|(_, o)| o.text() == text) => {
                let (label, _) = display(OTSU_CLASSES, &value, "Otsu classes")?;
                self.values.insert("two_class_otsu", label.to_owned());
                "otsu".to_owned()
            }
            Setting::Text(text) if text == "manual" || text == "measurement" => {
                return Err(format!(
                    "unsupported threshold: {}; Manual requires a number",
                    repr(&value)
                ));
            }
            Setting::Text(text) => text.clone(),
            _ => {
                let wanted = number(&value, "manual_threshold", false, UNIT_RANGE)?;
                if wanted.as_f64() != py_float_or_err(self.raw("manual_threshold"))? {
                    self.values.insert("manual_threshold", wanted.text());
                }
                "manual".to_owned()
            }
        };
        let (label, _) = display(
            methods,
            &Setting::Text(method.clone()),
            &format!("{scope} threshold method"),
        )?;
        self.values.insert(slot, label.to_owned());
        Ok(method)
    }

    /// `used` is false for Distance - N, which does not threshold.
    fn threshold(&mut self, used: bool) -> Res<()> {
        let version = self.raw("threshold_setting_version");
        if version != THRESHOLD_SETTING_VERSION {
            return Err(format!(
                "unsupported Threshold setting version: {}",
                py_str_repr(version)
            ));
        }
        let global = choose(
            GLOBAL_OPERATIONS,
            self.raw("global_operation"),
            "global threshold method",
        )?;
        let local = choose(
            LOCAL_OPERATIONS,
            self.raw("local_operation"),
            "adaptive threshold method",
        )?;
        let scope = choose(
            THRESHOLD_SCOPE,
            self.raw("threshold_scope"),
            "threshold_scope",
        )?;
        let original_method = if scope == Opt::Text("global") {
            global
        } else {
            local
        }
        .text();
        if original_method == "measurement" {
            // Distance - N does not threshold. Keep the dormant block without
            // claiming it can be used after a switch.
            if !used {
                return Ok(());
            }
            return Err("Measurement thresholding is not supported".into());
        }
        let method = self.threshold_method(original_method)?;
        self.numeric("threshold_correction_factor", None, false, ANY, None)?;
        self.numeric("threshold_smoothing_scale", None, false, NONNEGATIVE, None)?;
        self.range("threshold_range", false)?;
        self.choice("log_transform", YES_NO, None)?;
        self.choice("assign_middle_to_foreground", MIDDLE, None)?;
        self.numeric("adaptive_window_size", None, true, POSITIVE_INTEGER, None)?;
        self.numeric(
            "robust_background_lower_outlier_fraction",
            Some("lower_outlier_fraction"),
            false,
            UNIT_RANGE,
            None,
        )?;
        self.numeric(
            "robust_background_upper_outlier_fraction",
            Some("upper_outlier_fraction"),
            false,
            UNIT_RANGE,
            None,
        )?;
        self.choice(
            "robust_background_averaging_method",
            AVERAGING,
            Some("averaging_method"),
        )?;
        self.choice(
            "robust_background_variance_method",
            VARIANCE,
            Some("variance_method"),
        )?;
        self.numeric(
            "robust_background_number_of_deviations",
            Some("number_of_deviations"),
            false,
            ANY,
            None,
        )?;
        if method == "robust_background" {
            let mut total = 0.0;
            for field in ["lower_outlier_fraction", "upper_outlier_fraction"] {
                total += py_float_or_err(self.values.get(field).map_or("", String::as_str))?;
            }
            if total >= 1.0 {
                return Err("Robust Background outlier fractions must sum to less than one".into());
            }
        }
        Ok(())
    }

    fn primary(&mut self) -> Res<()> {
        if !choose_flag(YES_NO, self.raw("use_advanced"), "Use advanced settings?")? {
            return Err(
                "basic mode is not supported; enable 'Use advanced settings?' and re-save".into(),
            );
        }
        self.range("size_range", true)?;
        self.choice("exclude_size", YES_NO, None)?;
        self.choice("exclude_border_objects", YES_NO, None)?;
        self.choice("unclump_method", UNCLUMP, None)?;
        self.choice("watershed_method", WATERSHED, None)?;
        self.choice("fill_holes", FILL_HOLES, None)?;
        self.choice("low_resolution_maxima", YES_NO, Some("low_res_maxima"))?;
        self.numeric(
            "smoothing_filter_size",
            None,
            true,
            ANY,
            Some("automatic_smoothing"),
        )?;
        self.numeric(
            "maxima_suppression_size",
            None,
            false,
            NONNEGATIVE,
            Some("automatic_suppression"),
        )?;
        let limit = choose_flag(LIMIT, self.raw("limit_choice"), "object count handling")?;
        let original = parse_number(
            self.raw("maximum_object_count"),
            "maximum_object_count",
            true,
        )?;
        let default = if limit {
            original.into()
        } else {
            Setting::None
        };
        let maximum = self.get("maximum_object_count", default);
        let label = if maximum == Setting::None {
            "Continue"
        } else {
            "Erase"
        };
        self.values.insert("limit_choice", label.to_owned());
        if maximum != Setting::None {
            let count = number(&maximum, "maximum_object_count", true, OBJECT_COUNT)?;
            if count != original {
                self.values.insert("maximum_object_count", count.text());
            }
        }
        self.threshold(true)
    }

    fn secondary(&mut self) -> Res<()> {
        let method = self.choice("method", SECONDARY_METHOD, None)?;
        self.choice("fill_holes", YES_NO, None)?;
        let discard = self.choice("discard_edge", YES_NO, Some("wants_discard_edge"))?;
        let discard_primary = choose_flag(
            YES_NO,
            self.raw("wants_discard_primary"),
            "Discard the associated primary objects?",
        )?;
        if discard == Opt::Flag(true) && discard_primary {
            return Err(
                "discarding associated primary objects with border-touching \
                        secondary objects is not supported"
                    .into(),
            );
        }
        self.numeric("regularization_factor", None, false, NONNEGATIVE, None)?;
        self.numeric("distance_to_dilate", None, true, POSITIVE_INTEGER, None)?;
        self.threshold(method != Opt::Text("distance_n"))
    }
}

fn py_float_or_err(raw: &str) -> Res<f64> {
    py_float(raw).ok_or_else(|| format!("invalid manual_threshold: {}", py_str_repr(raw)))
}

/// Python `_translate`: check `changes` and compute the new saved text.
fn translate<'a>(module: &'a Module, kind: Kind, changes: &'a Settings) -> Res<Patch<'a>> {
    let mut patch = Patch {
        module,
        values: module.values.clone(),
        changes,
        config: Settings::new(),
    };
    let outcome = match kind {
        Kind::Primary => patch.primary(),
        Kind::Secondary => patch.secondary(),
    }
    .and_then(|()| {
        let extra: Vec<&str> = changes
            .keys()
            .filter(|key| !patch.config.contains_key(*key))
            .map(String::as_str)
            .collect();
        if extra.is_empty() {
            Ok(())
        } else {
            Err(format!("settings cannot be exported: {}", extra.join(", ")))
        }
    });
    outcome.map_err(|message| format!("{}: {message}", module.name))?;
    Ok(patch)
}

// --- Public API -----------------------------------------------------------

/// The tertiary module's shrink policy, if one is linked to this pair.
fn shrink_primary(lines: &[String], offsets: &[usize], ipo: &Module, iso: &Module) -> Res<bool> {
    let mut value = None;
    for &offset in offsets {
        if offset <= iso.offset {
            continue;
        }
        // Inspect the two subscribers only; unrelated modules stay opaque.
        let subscribers: Vec<&str> = lines
            .iter()
            .skip(offset + 1)
            .take(2)
            .map(|line| {
                trim_eol(line)
                    .split_once(':')
                    .map_or("", |(_, value)| value)
            })
            .collect();
        if subscribers != [iso.raw("y_name"), ipo.raw("y_name")] {
            continue;
        }
        if value.is_some() {
            return Err(
                "multiple IdentifyTertiaryObjects modules linked to the Identify pair".into(),
            );
        }
        let module = read_module(lines, offset, ITO, ITO_REVISION, &ITO_FIELDS)?;
        value = Some(choose_flag(
            YES_NO,
            module.raw("shrink"),
            "IdentifyTertiaryObjects shrink setting",
        )?);
    }
    Ok(value.unwrap_or(false))
}

/// Load one enabled, linked primary/secondary pair from pipeline text.
///
/// A linked tertiary module can supply the shrink policy. Other modules are
/// not imported; callers supply the already-prepared Identify images.
/// Distance - N seeds with a dormant Measurement threshold have no
/// `secondary["threshold"]` and cannot switch methods.
pub fn load(text: &str) -> Result<CppipeSeed, String> {
    let lines = split_lines(text);
    if !lines
        .first()
        .is_some_and(|line| line.starts_with("CellProfiler Pipeline:"))
    {
        return Err("not a CellProfiler .cppipe file (missing header line)".into());
    }
    let [primaries, secondaries, tertiaries] = enabled_modules(&lines);
    let (&[ipo_offset], &[iso_offset]) = (primaries.as_slice(), secondaries.as_slice()) else {
        return Err(
            "expected exactly one enabled IdentifyPrimaryObjects and one enabled \
                    IdentifySecondaryObjects"
                .into(),
        );
    };
    let ipo = read_module(&lines, ipo_offset, IPO, IPO_REVISION, &IPO_FIELDS)?;
    let iso = read_module(&lines, iso_offset, ISO, ISO_REVISION, &ISO_FIELDS)?;
    if ipo.offset >= iso.offset || ipo.raw("y_name") != iso.raw("x_name") {
        return Err(
            "IdentifySecondaryObjects must follow and consume the objects from \
                    IdentifyPrimaryObjects"
                .into(),
        );
    }
    let none = Settings::new();
    let primary = translate(&ipo, Kind::Primary, &none)?.config;
    let secondary = translate(&iso, Kind::Secondary, &none)?.config;
    Ok(CppipeSeed {
        nuclei_image: ipo.raw("x_name").to_owned(),
        cells_image: iso.raw("image_name").to_owned(),
        primary,
        secondary,
        shrink_primary: shrink_primary(&lines, &tertiaries, &ipo, &iso)?,
        lines,
        ipo_offset,
        iso_offset,
    })
}

/// Apply keyword settings to the source pipeline and return the new text.
///
/// This mirrors Python `write_cppipe(path, seed, primary, secondary)`.
/// Unspecified settings, inactive threshold slots and unrelated modules keep
/// their original text. A value that cannot be written exactly (such as a
/// fractional pixel diameter or expansion distance) is an error, not rounded.
pub fn write_settings(
    seed: &CppipeSeed,
    primary: &Settings,
    secondary: &Settings,
) -> Result<String, String> {
    let mut lines = seed.lines.clone();
    let ipo = read_module(&lines, seed.ipo_offset, IPO, IPO_REVISION, &IPO_FIELDS)?;
    let iso = read_module(&lines, seed.iso_offset, ISO, ISO_REVISION, &ISO_FIELDS)?;
    for (module, kind, changes) in [
        (&ipo, Kind::Primary, primary),
        (&iso, Kind::Secondary, secondary),
    ] {
        let patch = translate(module, kind, changes)?;
        for (index, field) in module.fields.iter().enumerate() {
            let value = &patch.values[field];
            if value != module.raw(field) {
                let line = &lines[module.offset + 1 + index];
                let label = line.split(':').next().unwrap_or("");
                let ending = &line[trim_eol(line).len()..];
                lines[module.offset + 1 + index] = format!("{label}:{value}{ending}");
            }
        }
    }
    Ok(lines.concat())
}

fn setting_from(value: &ParameterValue) -> Setting {
    match value {
        ParameterValue::Numeric(value) => Setting::Float(*value),
        ParameterValue::Categorical(Choice::Text(text)) => Setting::Text(text.clone()),
        ParameterValue::Categorical(Choice::Flag(flag)) => Setting::Bool(*flag),
    }
}

/// Python `round(float(value))` for the whole-pixel expansion distance.
fn whole_pixels(value: &ParameterValue) -> Res<i64> {
    let x = match value {
        ParameterValue::Numeric(value) => *value,
        ParameterValue::Categorical(Choice::Flag(flag)) => f64::from(u8::from(*flag)),
        ParameterValue::Categorical(Choice::Text(text)) => py_float(text)
            .ok_or_else(|| format!("could not convert string to float: {}", py_str_repr(text)))?,
    };
    if x.is_nan() {
        return Err("cannot convert float NaN to integer".into());
    }
    if x.is_infinite() {
        return Err("cannot convert float infinity to integer".into());
    }
    let rounded = x.round_ties_even();
    if !(-I64_LIMIT..I64_LIMIT).contains(&rounded) {
        return Err(format!("{} is too large to export", py_float_repr(x)));
    }
    Ok(rounded as i64)
}

/// The effective Identify keywords: the seed's own, then `parameters` on top.
///
/// Mirrors Python `ClassicalPipeline.seeded_settings`. A `nuclei_*` key goes
/// to the primary module (`nuclei_threshold_range_min` replaces only the lower
/// bound), any other prefix goes to the secondary module, and
/// `*_distance_to_dilate` is rounded to whole pixels first (half to even).
pub fn seeded_settings(
    seed: &CppipeSeed,
    parameters: &Parameters,
) -> Result<(Settings, Settings), String> {
    let mut primary = seed.primary.clone();
    let mut secondary = seed.secondary.clone();
    for (key, value) in parameters {
        let (stage, setting) = key
            .split_once('_')
            .ok_or_else(|| format!("parameter {key:?} must look like '<stage>_<setting>'"))?;
        if stage == "nuclei" && setting == "threshold_range_min" {
            let Some(Setting::Tuple(range)) = primary.get("threshold_range") else {
                return Err("the seed pipeline has no threshold_range".into());
            };
            let high = range.get(1).cloned().unwrap_or(Setting::None);
            primary.insert(
                "threshold_range".into(),
                Setting::Tuple(vec![setting_from(value), high]),
            );
        } else if stage == "nuclei" {
            primary.insert(setting.to_owned(), setting_from(value));
        } else if setting == "distance_to_dilate" {
            secondary.insert(setting.to_owned(), Setting::Int(whole_pixels(value)?));
        } else {
            secondary.insert(setting.to_owned(), setting_from(value));
        }
    }
    Ok((primary, secondary))
}

/// Write the selected AutoSegment parameters into a copy of the seed pipeline.
///
/// `policy` must be the seed's own (see [`CppipeSeed::policy`]): the border and
/// size policy are fixed by the pipeline, so any other policy is an error.
pub fn write(
    seed: &CppipeSeed,
    parameters: &Parameters,
    policy: ObjectPolicy,
) -> Result<String, String> {
    let fixed = seed.policy();
    if policy.nuclei_exclude_border != fixed.nuclei_exclude_border
        || policy.cells_discard_edge != fixed.cells_discard_edge
        || policy.nuclei_size_range_px.is_some()
    {
        return Err(
            "policy must match the seed pipeline: the .cppipe fixes the border and size policy"
                .into(),
        );
    }
    let (primary, secondary) = seeded_settings(seed, parameters)?;
    write_settings(seed, &primary, &secondary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (1.0, "1.0"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.28, "1.28"),
            (0.1, "0.1"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.2345e-7, "1.2345e-07"),
            (123456.789, "123456.789"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (123456789012345680.0, "1.2345678901234568e+17"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (1.0000000000000002, "1.0000000000000002"),
            (-2.5, "-2.5"),
            (f64::INFINITY, "inf"),
            (f64::NAN, "nan"),
        ];
        for (value, text) in cases {
            assert_eq!(py_float_repr(value), text);
        }
    }

    #[test]
    fn string_repr_matches_python() {
        assert_eq!(py_str_repr("plain"), "'plain'");
        assert_eq!(py_str_repr("it's"), "\"it's\"");
        assert_eq!(py_str_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_str_repr("tab\there\n"), "'tab\\there\\n'");
        assert_eq!(py_str_repr("back\\slash"), "'back\\\\slash'");
        assert_eq!(py_str_repr("\u{1}\u{a0}"), "'\\x01\\xa0'");
    }

    #[test]
    fn number_text_follows_python() {
        assert_eq!(py_float(" 1.0 "), Some(1.0));
        assert_eq!(py_float("1_0.5"), Some(10.5));
        assert_eq!(py_float("1__0"), None);
        assert_eq!(py_float("_1"), None);
        assert_eq!(py_float("1_"), None);
        assert_eq!(py_float("1_.5"), None);
        assert_eq!(py_float("inf"), Some(f64::INFINITY));
        assert!(py_float("nan").is_some_and(f64::is_nan));
        assert_eq!(py_float(""), None);
        assert_eq!(py_int("5_0"), Some(50));
        assert_eq!(py_int("+7"), Some(7));
        assert_eq!(py_int("5.5"), None);
        assert_eq!(py_int("99999999999999999999"), None);
    }

    #[test]
    fn lines_split_like_python_files() {
        assert_eq!(split_lines("a\r\nb\rc\nd"), ["a\r\n", "b\r", "c\n", "d"]);
        assert_eq!(split_lines("a\n\n"), ["a\n", "\n"]);
        assert!(split_lines("").is_empty());
    }

    #[test]
    fn module_header_pattern() {
        assert_eq!(
            module_header("X:[module_num:1|notes:[]|enabled:True]  \t"),
            Some(("X", "module_num:1|notes:[]|enabled:True"))
        );
        assert_eq!(module_header("    X:[a]"), None);
        assert_eq!(module_header("X Y:[a]"), None);
        assert_eq!(module_header("X:[a] b"), None);
        assert_eq!(module_header("X:a]"), None);
        assert!(has_revision("X:[a|variable_revision_number:15|b]", 15));
        assert!(!has_revision("X:[a|variable_revision_number:150|b]", 15));
        assert!(!has_revision("X:[a|xvariable_revision_number:15|b]", 15));
        assert!(has_revision("X:[variable_revision_number:3]", 3));
    }

    #[test]
    fn integers_beyond_i64_are_rejected_not_rounded() {
        let big = Setting::Float(1e30);
        let err = number(&big, "adaptive_window_size", true, POSITIVE_INTEGER).unwrap_err();
        assert!(err.starts_with("adaptive_window_size must be an integer"));
        assert_eq!(
            number(&Setting::Float(4e18), "n", true, POSITIVE_INTEGER),
            Ok(Num::Int(4_000_000_000_000_000_000))
        );
    }

    #[test]
    fn whole_pixels_rounds_half_to_even_and_rejects_non_finite() {
        let numeric = |x| whole_pixels(&ParameterValue::Numeric(x));
        assert_eq!(numeric(7.5), Ok(8));
        assert_eq!(numeric(6.5), Ok(6));
        assert_eq!(numeric(-0.5), Ok(0));
        assert_eq!(numeric(7.4), Ok(7));
        assert!(numeric(f64::NAN).is_err() && numeric(f64::INFINITY).is_err());
        assert!(numeric(1e30).is_err());
    }
}
