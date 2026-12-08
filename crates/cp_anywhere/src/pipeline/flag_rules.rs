//! CellProfiler Analyst rules for `FlagImage`: a port of
//! `cellprofiler.utilities.rules.Rules` (4.2.8) for whole-image rules.
//!
//! The pieces are the line parser, Python's `difflib.get_close_matches`
//! (used for fuzzy measurement names), and the scorer. Only rules about the
//! `Image` scope are scored, because `FlagImage` rejects any other rule.
//! Rule files are plain text supplied by the host; this module never opens a
//! file, so it runs unchanged in the browser.

use std::collections::{BTreeMap, HashMap};

/// Cutoff `Rules` uses for fuzzy name matching.
const FUZZY_CUTOFF: f64 = 0.7;

/// One `IF (Object_Feature <op> threshold, [true weights], [false weights])` line.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub object_name: String,
    pub feature: String,
    pub comparitor: String,
    pub threshold: f64,
    /// Row 0 scores a true comparison and row 1 a false one. CellProfiler's
    /// parser keeps rows of different lengths, so scoring rejects them.
    pub weights: Vec<Vec<f64>>,
}

/// Measurements one image set holds when `FlagImage` runs.
#[derive(Clone, Debug, Default)]
pub struct ScoreTable {
    image: BTreeMap<String, f64>,
    objects: BTreeMap<String, BTreeMap<String, Vec<f64>>>,
}

impl ScoreTable {
    pub fn set_image(&mut self, name: &str, value: f64) {
        self.image.insert(name.to_owned(), value);
    }

    pub fn set_objects(&mut self, object: &str, name: &str, values: Vec<f64>) {
        self.objects
            .entry(object.to_owned())
            .or_default()
            .insert(name.to_owned(), values);
    }

    pub fn image(&self, name: &str) -> Option<f64> {
        self.image.get(name).copied()
    }

    pub fn objects(&self, object: &str, name: &str) -> Option<&[f64]> {
        self.objects.get(object)?.get(name).map(Vec::as_slice)
    }

    /// Every `(scope, feature)` pair, like `Measurements.get_measurement_columns`.
    pub fn columns(&self) -> Vec<(String, String)> {
        let image = self
            .image
            .keys()
            .map(|name| ("Image".to_owned(), name.clone()));
        let objects = self.objects.iter().flat_map(|(object, columns)| {
            columns.keys().map(|name| (object.clone(), name.clone()))
        });
        image.chain(objects).collect()
    }
}

/// Python `str.isspace`, which is also what `\s` and `str.strip` use.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// Python `float(text)` for ASCII text, including digit-group underscores.
pub fn python_float(text: &str) -> Result<f64, String> {
    let text = strip(text);
    let fail = || format!("could not convert string to float: {text:?}");
    if !text.is_ascii() || text.is_empty() {
        return Err(fail());
    }
    let bytes = text.as_bytes();
    let mut cleaned = String::with_capacity(text.len());
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == b'_' {
            let digit_before = i > 0 && bytes[i - 1].is_ascii_digit();
            let digit_after = bytes.get(i + 1).is_some_and(u8::is_ascii_digit);
            if !(digit_before && digit_after) {
                return Err(fail());
            }
        } else {
            cleaned.push(byte as char);
        }
    }
    cleaned.parse::<f64>().map_err(|_| fail())
}

struct Groups {
    object_name: String,
    feature: String,
    comparitor: &'static str,
    threshold: String,
    on_true: String,
    on_false: String,
}

/// Try to match one stripped line against CellProfiler's regular expression
/// `^IF\s+\((?P<object_name>[^_]+)_(?P<feature>\S+)\s*(?P<comparitor>[><]=?)
/// \s*(?P<threshold>[^,]+),\s*\[\s*(?P<true>[^\]]+)\s*\],\s*\[\s*
/// (?P<false>[^\]]+)\s*\]\s*\)$`, resolving its backtracking the same way.
fn match_line(line: &[char]) -> Option<Groups> {
    let at = |i: usize| line.get(i).copied();
    let skip = |mut i: usize| {
        while at(i).is_some_and(is_space) {
            i += 1;
        }
        i
    };
    let text = |from: usize, to: usize| line[from..to].iter().collect::<String>();
    if at(0)? != 'I' || at(1)? != 'F' {
        return None;
    }
    let start = skip(2);
    if start == 2 || at(start)? != '(' {
        return None;
    }
    let object_start = start + 1;
    let mut object_end = object_start;
    while at(object_end).is_some_and(|c| c != '_') {
        object_end += 1;
    }
    if object_end == object_start || at(object_end)? != '_' {
        return None;
    }
    let feature_start = object_end + 1;
    let mut feature_max = feature_start;
    while at(feature_max).is_some_and(|c| !is_space(c)) {
        feature_max += 1;
    }
    for feature_end in (feature_start + 1..=feature_max).rev() {
        let mut cursor = skip(feature_end);
        let Some(op) = at(cursor).filter(|c| matches!(c, '<' | '>')) else {
            continue;
        };
        cursor += 1;
        let options: &[(usize, &'static str)] = match (op, at(cursor)) {
            ('<', Some('=')) => &[(cursor + 1, "<="), (cursor, "<")],
            ('>', Some('=')) => &[(cursor + 1, ">="), (cursor, ">")],
            ('<', _) => &[(cursor, "<")],
            _ => &[(cursor, ">")],
        };
        for &(rest, comparitor) in options {
            if let Some((threshold, on_true, on_false)) = match_tail(line, rest) {
                return Some(Groups {
                    object_name: text(object_start, object_end),
                    feature: text(feature_start, feature_end),
                    comparitor,
                    threshold,
                    on_true,
                    on_false,
                });
            }
        }
    }
    None
}

/// The part after the comparison: `\s*(?P<threshold>[^,]+),\s*\[...\]...\)$`.
fn match_tail(line: &[char], rest: usize) -> Option<(String, String, String)> {
    let at = |i: usize| line.get(i).copied();
    let skip = |mut i: usize| {
        while at(i).is_some_and(is_space) {
            i += 1;
        }
        i
    };
    // A group `[^X]+` after a greedy `\s*`: when only spaces are left before
    // the delimiter, the regex gives one space back to the group.
    let group = |from: usize, stop: char| -> Option<(usize, usize)> {
        let begin = skip(from);
        let mut end = begin;
        while at(end).is_some_and(|c| c != stop) {
            end += 1;
        }
        if end > begin {
            Some((begin, end))
        } else if begin > from && at(end) == Some(stop) {
            Some((begin - 1, end))
        } else {
            None
        }
    };
    let (threshold_from, comma) = group(rest, ',')?;
    if at(comma)? != ',' {
        return None;
    }
    let mut weights = Vec::new();
    let mut cursor = comma;
    for index in 0..2 {
        if at(cursor)? != ',' {
            return None;
        }
        let open = skip(cursor + 1);
        if at(open)? != '[' {
            return None;
        }
        let (from, close) = group(open + 1, ']')?;
        if at(close)? != ']' {
            return None;
        }
        weights.push(line[from..close].iter().collect::<String>());
        cursor = close + 1;
        if index == 0 && at(cursor) != Some(',') {
            return None;
        }
    }
    let end = skip(cursor);
    if at(end) != Some(')') || end + 1 != line.len() {
        return None;
    }
    let on_false = weights.pop()?;
    let on_true = weights.pop()?;
    Some((
        line[threshold_from..comma].iter().collect(),
        on_true,
        on_false,
    ))
}

fn weights_row(text: &str) -> Result<Vec<f64>, String> {
    text.split(',').map(python_float).collect()
}

/// Parse the text of a rules file; lines that are not rules are ignored.
pub fn parse_rules(text: &str) -> Result<Vec<Rule>, String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut rules = Vec::new();
    for line in normalized.split('\n') {
        let chars: Vec<char> = strip(line).chars().collect();
        let Some(groups) = match_line(&chars) else {
            continue;
        };
        rules.push(Rule {
            object_name: groups.object_name,
            feature: groups.feature,
            comparitor: groups.comparitor.to_owned(),
            threshold: python_float(&groups.threshold)?,
            weights: vec![
                weights_row(&groups.on_true)?,
                weights_row(&groups.on_false)?,
            ],
        });
    }
    if rules.is_empty() {
        return Err("No rules found".into());
    }
    Ok(rules)
}

/// `difflib.SequenceMatcher` with `autojunk=True`, `a` = candidate, `b` = word.
struct Matcher<'a> {
    a: &'a [char],
    b: &'a [char],
    b2j: HashMap<char, Vec<usize>>,
}

impl<'a> Matcher<'a> {
    fn new(a: &'a [char], b: &'a [char]) -> Self {
        let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
        for (j, &c) in b.iter().enumerate() {
            b2j.entry(c).or_default().push(j);
        }
        if b.len() >= 200 {
            let limit = b.len() / 100 + 1;
            b2j.retain(|_, indices| indices.len() <= limit);
        }
        Self { a, b, b2j }
    }

    fn longest(&self, a_start: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
        let (mut best_i, mut best_j, mut best_size) = (a_start, blo, 0);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for i in a_start..ahi {
            let mut new_j2len = HashMap::new();
            if let Some(indices) = self.b2j.get(&self.a[i]) {
                for &j in indices {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = if j > 0 {
                        j2len.get(&(j - 1)).copied().unwrap_or(0)
                    } else {
                        0
                    } + 1;
                    new_j2len.insert(j, k);
                    if k > best_size {
                        (best_i, best_j, best_size) = (i + 1 - k, j + 1 - k, k);
                    }
                }
            }
            j2len = new_j2len;
        }
        while best_i > a_start && best_j > blo && self.a[best_i - 1] == self.b[best_j - 1] {
            (best_i, best_j, best_size) = (best_i - 1, best_j - 1, best_size + 1);
        }
        while best_i + best_size < ahi
            && best_j + best_size < bhi
            && self.a[best_i + best_size] == self.b[best_j + best_size]
        {
            best_size += 1;
        }
        (best_i, best_j, best_size)
    }

    fn matches(&self) -> usize {
        let mut total = 0;
        let mut queue = vec![(0, self.a.len(), 0, self.b.len())];
        while let Some((a_start, ahi, blo, bhi)) = queue.pop() {
            let (i, j, k) = self.longest(a_start, ahi, blo, bhi);
            if k == 0 {
                continue;
            }
            total += k;
            if a_start < i && blo < j {
                queue.push((a_start, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
        total
    }

    fn ratio(&self) -> f64 {
        let length = self.a.len() + self.b.len();
        if length == 0 {
            1.0
        } else {
            2.0 * self.matches() as f64 / length as f64
        }
    }
}

/// `difflib.get_close_matches(word, possibilities, 1, cutoff)`.
fn close_match<'a>(word: &str, possibilities: &'a [String], cutoff: f64) -> Option<&'a str> {
    let b: Vec<char> = word.chars().collect();
    let mut best: Option<(f64, &str)> = None;
    for candidate in possibilities {
        let a: Vec<char> = candidate.chars().collect();
        let ratio = Matcher::new(&a, &b).ratio();
        if ratio < cutoff {
            continue;
        }
        // `heapq.nlargest(1, ...)` over `(ratio, text)`: ties pick the larger text.
        if best.is_none_or(|(score, text)| (ratio, candidate.as_str()) > (score, text)) {
            best = Some((ratio, candidate.as_str()));
        }
    }
    best.map(|(_, text)| text)
}

/// `Rules.Rule.return_fuzzy_measurement_name`: the closest column name, or an
/// empty string. With `full` false the leading `object_name_` is cut off by
/// length, even when the match belongs to another scope (as CellProfiler does).
pub fn closest_measurement_name(
    columns: &[(String, String)],
    object_name: &str,
    feature: &str,
    full: bool,
    allow_fuzzy: bool,
) -> String {
    let names: Vec<String> = columns
        .iter()
        .map(|(scope, name)| format!("{scope}_{name}"))
        .collect();
    let cutoff = if allow_fuzzy { FUZZY_CUTOFF } else { 1.0 };
    let word = format!("{object_name}_{feature}");
    match close_match(&word, &names, cutoff) {
        None => String::new(),
        Some(found) if full => found.to_owned(),
        Some(found) => found
            .chars()
            .skip(object_name.chars().count() + 1)
            .collect(),
    }
}

/// Score a whole image, one total per class, as `Rules.score` does for a
/// single image row. A rule whose measurement is absent is an error, like the
/// failed measurement lookup in CellProfiler.
pub fn score_rules(
    rules: &[Rule],
    table: &ScoreTable,
    allow_fuzzy: bool,
) -> Result<Vec<f64>, String> {
    score_rules_with(
        rules,
        &table.columns(),
        &|name| table.image(name),
        allow_fuzzy,
    )
}

/// [`score_rules`] with explicit candidate columns and image lookup.
pub fn score_rules_with(
    rules: &[Rule],
    columns: &[(String, String)],
    image: &dyn Fn(&str) -> Option<f64>,
    allow_fuzzy: bool,
) -> Result<Vec<f64>, String> {
    let mut total: Option<Vec<f64>> = None;
    for rule in rules {
        if rule.object_name != "Image" {
            return Err(format!(
                "the rules describe objects ({}) instead of images",
                rule.object_name
            ));
        }
        let [on_true, on_false] = rule.weights.as_slice() else {
            return Err("a rule needs true and false weights".into());
        };
        if on_true.len() != on_false.len() {
            return Err("rule weights must list the same number of classes".into());
        }
        let name = closest_measurement_name(columns, "Image", &rule.feature, false, allow_fuzzy);
        let value = image(&name)
            .ok_or_else(|| format!("Image measurement {:?} was not found", rule.feature))?;
        let hit = value.is_finite()
            && match rule.comparitor.as_str() {
                "<" => value < rule.threshold,
                "<=" => value <= rule.threshold,
                ">" => value > rule.threshold,
                ">=" => value >= rule.threshold,
                other => return Err(format!("Unknown comparitor, {other:?}.")),
            };
        let row = if hit { on_true } else { on_false };
        match &mut total {
            None => total = Some(row.clone()),
            Some(sum) if sum.len() == row.len() => {
                sum.iter_mut().zip(row).for_each(|(a, b)| *a += b);
            }
            Some(_) => return Err("rules must list the same number of classes".into()),
        }
    }
    total.ok_or_else(|| "No rules to apply".into())
}

/// `numpy.argmax` of one row: NaN counts as the largest value.
pub fn numpy_argmax(row: &[f64]) -> Option<usize> {
    if let Some(index) = row.iter().position(|v| v.is_nan()) {
        return Some(index);
    }
    let mut best: Option<usize> = None;
    for (index, &value) in row.iter().enumerate() {
        if best.is_none_or(|b| value > row[b]) {
            best = Some(index);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_accepts_what_python_accepts() {
        assert_eq!(python_float(" 1_0 ").unwrap(), 10.0);
        assert_eq!(python_float("+.5").unwrap(), 0.5);
        assert!(python_float("1__0").is_err());
        assert!(python_float("_1").is_err());
        assert!(python_float("").is_err());
        assert!(python_float("١").is_err());
        assert!(python_float("-inf").unwrap().is_infinite());
        assert!(python_float("NaN").unwrap().is_nan());
    }

    #[test]
    fn parses_the_documented_rule_line() {
        let rules = parse_rules(
            "IF (Image_ImageQuality_PowerLogLogSlope_DNA < -2.5, [0.79, -0.79], [-0.94, 0.94])\n",
        )
        .unwrap();
        assert_eq!(rules[0].feature, "ImageQuality_PowerLogLogSlope_DNA");
        assert_eq!(rules[0].weights, [vec![0.79, -0.79], vec![-0.94, 0.94]]);
    }

    #[test]
    fn close_match_prefers_the_larger_name_on_ties() {
        let columns = [
            ("Image".to_owned(), "Aa_DNA".to_owned()),
            ("Image".to_owned(), "Aa_DNB".to_owned()),
        ];
        assert_eq!(
            closest_measurement_name(&columns, "Image", "Aa_DN", false, true),
            "Aa_DNB"
        );
        assert_eq!(
            closest_measurement_name(&columns, "Image", "Aa_DN", false, false),
            ""
        );
    }

    #[test]
    fn argmax_treats_nan_as_largest() {
        assert_eq!(numpy_argmax(&[1.0, 3.0, 3.0]), Some(1));
        assert_eq!(numpy_argmax(&[1.0, f64::NAN, 3.0]), Some(1));
        assert_eq!(numpy_argmax(&[]), None);
    }
}
