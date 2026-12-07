//! `FlagImage`: thresholds on whole-image and object measurements, and
//! CellProfiler Analyst rules, used by the CellProfiler pipeline runner.
//!
//! A flag that runs before segmentation sees only image columns. A flag that
//! follows measurement modules, or reads object measurements, is `late`: the
//! executor evaluates it once the measurement table exists. The classifier
//! source is not supported.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::flag_rules::{
    closest_measurement_name, numpy_argmax, parse_rules, score_rules_with, ScoreTable,
};

/// Measurements one image set holds when a flag is evaluated.
pub type FlagTable = ScoreTable;

const SOURCE_IMAGE: &str = "Whole-image measurement";
const SOURCE_AVERAGE: &str = "Average measurement for all objects in each image";
const SOURCE_ALL: &str = "Measurements for all objects in each image";
const SOURCE_RULES: &str = "Rules";
const SOURCE_CLASSIFIER: &str = "Classifier";
const DIRECTORY_CHOICES: [&str; 5] = [
    "Default Input Folder",
    "Default Output Folder",
    "Default Input Folder sub-folder",
    "Default Output Folder sub-folder",
    "Elsewhere...",
];

#[derive(Debug, Deserialize, Serialize)]
pub struct Step {
    flags: Vec<Flag>,
    /// "Ignore flag skips on last cycle?"
    #[serde(default)]
    pub ignore_on_last: bool,
    /// Evaluated after the measurement stage instead of before segmentation.
    #[serde(default)]
    pub late: bool,
}

impl Step {
    /// True when any criterion reads per-object measurements.
    pub fn reads_objects(&self) -> bool {
        self.flags
            .iter()
            .flat_map(|flag| &flag.criteria)
            .any(|criterion| {
                matches!(
                    criterion.source,
                    Source::AverageObjects | Source::AllObjects
                )
            })
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct Flag {
    name: String,
    all: bool,
    skip: bool,
    criteria: Vec<Criterion>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    #[default]
    Image,
    AverageObjects,
    AllObjects,
    Rules,
}

#[derive(Debug, Deserialize, Serialize)]
struct Criterion {
    measurement: String,
    minimum: Option<f64>,
    maximum: Option<f64>,
    #[serde(default)]
    source: Source,
    #[serde(default)]
    object_name: Option<String>,
    #[serde(default)]
    rules_directory: Option<String>,
    #[serde(default)]
    rules_file: Option<String>,
    #[serde(default)]
    rules_classes: Vec<u32>,
    #[serde(default)]
    allow_fuzzy: bool,
}

/// Translate the saved settings of one FlagImage module (revision 5).
pub fn parse(settings: &[&str]) -> Result<Step, String> {
    fn count(value: &str) -> Result<usize, String> {
        value
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| "expected a positive group count".into())
    }

    fn bound(enabled: &str, value: &str) -> Result<Option<f64>, String> {
        match enabled {
            "No" => Ok(None),
            "Yes" => value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .map(Some)
                .ok_or_else(|| "threshold must be finite".into()),
            _ => Err("expected a Yes/No threshold switch".into()),
        }
    }

    fn named(value: &str, what: &str) -> Result<String, String> {
        if value.trim().is_empty() || value == "None" {
            Err(format!("flag requires a named {what}"))
        } else {
            Ok(value.to_owned())
        }
    }

    fn rules_criterion(
        directory: &str,
        file: &str,
        classes: &str,
        fuzzy: &str,
    ) -> Result<Criterion, String> {
        let (choice, _) = directory
            .split_once('|')
            .ok_or("unsupported rules file location")?;
        if !DIRECTORY_CHOICES.contains(&choice) {
            return Err(format!("unsupported rules file location {choice:?}"));
        }
        if file.trim().is_empty()
            || file == "."
            || file == ".."
            || file.contains(['/', '\\', ':', '\0'])
        {
            return Err(format!(
                "rules file name must be a plain file name, got {file:?}"
            ));
        }
        let rules_classes = classes
            .split(',')
            .map(|class| {
                let class = class.trim();
                if class.is_empty() || !class.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(format!("unsupported rules class number {class:?}"));
                }
                class
                    .parse::<u32>()
                    .ok()
                    .filter(|&class| class > 0)
                    .ok_or_else(|| format!("rules class numbers start at 1, got {class:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let allow_fuzzy = match fuzzy {
            "Yes" => true,
            "No" => false,
            _ => return Err("expected a Yes/No fuzzy matching switch".into()),
        };
        Ok(Criterion {
            measurement: String::new(),
            minimum: None,
            maximum: None,
            source: Source::Rules,
            object_name: None,
            rules_directory: Some(directory.to_owned()),
            rules_file: Some(file.to_owned()),
            rules_classes,
            allow_fuzzy,
        })
    }

    let [flag_count, remaining @ .., last] = settings else {
        return Err("missing flag count or last-cycle setting".into());
    };
    let ignore_on_last = match *last {
        "Yes" => true,
        "No" => false,
        _ => return Err("expected a Yes/No 'Ignore flag skips on last cycle?' switch".into()),
    };
    let flag_count = count(flag_count)?;
    let mut rest = remaining;
    let mut flags = Vec::new();
    for _ in 0..flag_count {
        let [criteria_count, category, name, combination, skip, tail @ ..] = rest else {
            return Err("incomplete flag group".into());
        };
        rest = tail;
        let all = match *combination {
            "Flag if all fail" => true,
            "Flag if any fail" => false,
            _ => return Err(format!("unsupported combination {combination:?}")),
        };
        let skip = match *skip {
            "Yes" => true,
            "No" => false,
            _ => return Err("expected a Yes/No skip switch".into()),
        };
        if category.trim().is_empty() || name.trim().is_empty() {
            return Err("flag category and name must not be empty".into());
        }
        let mut criteria = Vec::new();
        for _ in 0..count(criteria_count)? {
            let [source, object, measurement, wants_min, minimum, wants_max, maximum, directory, file, classes, fuzzy, tail @ ..] =
                rest
            else {
                return Err("incomplete measurement group".into());
            };
            rest = tail;
            let source = match *source {
                SOURCE_IMAGE => Source::Image,
                SOURCE_AVERAGE => Source::AverageObjects,
                SOURCE_ALL => Source::AllObjects,
                SOURCE_RULES => Source::Rules,
                SOURCE_CLASSIFIER => {
                    return Err(
                        "unsupported flag source \"Classifier\": CellProfiler Analyst classifier files are not supported"
                            .into(),
                    )
                }
                other => return Err(format!("unsupported flag source {other:?}")),
            };
            if source == Source::Rules {
                criteria.push(rules_criterion(directory, file, classes, fuzzy)?);
                continue;
            }
            criteria.push(Criterion {
                measurement: named(measurement, "measurement")?,
                minimum: bound(wants_min, minimum)?,
                maximum: bound(wants_max, maximum)?,
                source,
                object_name: match source {
                    Source::Image => None,
                    _ => Some(named(object, "object")?),
                },
                rules_directory: None,
                rules_file: None,
                rules_classes: Vec::new(),
                allow_fuzzy: false,
            });
        }
        flags.push(Flag {
            name: format!("{category}_{name}"),
            all,
            skip,
            criteria,
        });
    }
    if !rest.is_empty() {
        return Err("unexpected settings after the flag groups".into());
    }
    Ok(Step {
        flags,
        ignore_on_last,
        late: false,
    })
}

type FlagValues = Vec<(String, i64)>;

/// NumPy's pairwise float summation, so means match `numpy.mean` bit for bit.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        let mut total = 0.0;
        for value in values {
            total += value;
        }
        total
    } else if n <= 128 {
        let mut r: [f64; 8] = values[..8].try_into().expect("eight values");
        let end = n - n % 8;
        for chunk in values[8..end].chunks_exact(8) {
            for (acc, value) in r.iter_mut().zip(chunk) {
                *acc += value;
            }
        }
        let mut total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for value in &values[end..] {
            total += value;
        }
        total
    } else {
        let mut half = n / 2;
        half -= half % 8;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

/// `numpy.mean` of a nonempty float64 vector.
pub fn numpy_mean(values: &[f64]) -> f64 {
    (0.0 + pairwise_sum(values)) / values.len() as f64
}

/// `numpy.min`/`numpy.max`: any NaN makes the result NaN.
fn numpy_extreme(values: &[f64], keep_smaller: bool) -> f64 {
    let mut best = values[0];
    for &value in values {
        if value.is_nan() {
            return f64::NAN;
        }
        if (keep_smaller && value < best) || (!keep_smaller && value > best) {
            best = value;
        }
    }
    best
}

/// Evaluate whole-image criteria only, looking each one up by name.
pub fn evaluate(
    step: &Step,
    mut measurement: impl FnMut(&str) -> Option<f64>,
) -> Result<(FlagValues, bool), String> {
    let mut table = FlagTable::default();
    for criterion in step.flags.iter().flat_map(|flag| &flag.criteria) {
        if criterion.source == Source::Image {
            if let Some(value) = measurement(&criterion.measurement) {
                table.set_image(&criterion.measurement, value);
            }
        }
    }
    evaluate_with(step, &table, &BTreeMap::new(), false)
}

/// Evaluate every flag against one image set's measurements.
///
/// `rules` maps a rules file name to its text. `last_image_set` is true for
/// the final image set of a group; with "Ignore flag skips on last cycle?"
/// set, a skip request is then dropped (the flag value is still recorded).
pub fn evaluate_with(
    step: &Step,
    table: &FlagTable,
    rules: &BTreeMap<String, String>,
    last_image_set: bool,
) -> Result<(FlagValues, bool), String> {
    let mut values = FlagValues::new();
    let mut skip = false;
    for flag in &step.flags {
        let mut failed = flag.all;
        for criterion in &flag.criteria {
            let outside = criterion_fails(criterion, table, &values, rules)?;
            failed = if flag.all {
                failed && outside
            } else {
                failed || outside
            };
        }
        skip |= flag.skip && failed;
        values.push((flag.name.clone(), i64::from(failed)));
    }
    Ok((values, skip && !(step.ignore_on_last && last_image_set)))
}

fn criterion_fails(
    criterion: &Criterion,
    table: &FlagTable,
    earlier: &FlagValues,
    rules: &BTreeMap<String, String>,
) -> Result<bool, String> {
    let image_value = |name: &str| {
        earlier
            .iter()
            .rev()
            .find(|(flag, _)| flag == name)
            .map(|(_, value)| *value as f64)
            .or_else(|| table.image(name))
    };
    let outside = |low: f64, high: f64| {
        criterion.minimum.is_some_and(|min| low < min)
            || criterion.maximum.is_some_and(|max| high > max)
    };
    let object_values = || {
        let object = criterion.object_name.as_deref().unwrap_or_default();
        table
            .objects(object, &criterion.measurement)
            .ok_or_else(|| {
                format!(
                    "FlagImage needs a prior measurement {object:?} {:?}",
                    criterion.measurement
                )
            })
    };
    match criterion.source {
        Source::Image => {
            let value = image_value(&criterion.measurement).ok_or_else(|| {
                format!(
                    "FlagImage needs a prior image measurement {:?}",
                    criterion.measurement
                )
            })?;
            Ok(outside(value, value))
        }
        Source::AverageObjects => {
            let data = object_values()?;
            if data.is_empty() {
                return Ok(true);
            }
            let mean = numpy_mean(data);
            Ok(outside(mean, mean))
        }
        Source::AllObjects => {
            let data = object_values()?;
            if data.is_empty() {
                return Ok(true);
            }
            Ok(outside(
                numpy_extreme(data, true),
                numpy_extreme(data, false),
            ))
        }
        Source::Rules => rules_fail(criterion, table, earlier, rules),
    }
}

fn rules_fail(
    criterion: &Criterion,
    table: &FlagTable,
    earlier: &FlagValues,
    rules: &BTreeMap<String, String>,
) -> Result<bool, String> {
    let file = criterion.rules_file.as_deref().unwrap_or_default();
    let text = rules
        .get(file)
        .ok_or_else(|| format!("FlagImage needs the text of rules file {file:?}"))?;
    let parsed = parse_rules(text).map_err(|e| format!("FlagImage rules file {file:?}: {e}"))?;
    let mut columns = table.columns();
    columns.extend(
        earlier
            .iter()
            .map(|(name, _)| ("Image".to_owned(), name.clone())),
    );
    if parsed.iter().any(|rule| rule.object_name != "Image") {
        return Err(format!(
            "FlagImage: the rules listed in {file:?} describe objects instead of images"
        ));
    }
    for rule in &parsed {
        let found = closest_measurement_name(
            &columns,
            "Image",
            &rule.feature,
            true,
            criterion.allow_fuzzy,
        );
        if found.is_empty() {
            return Err(format!(
                "FlagImage: the rule described by {:?} has not been measured earlier in the pipeline",
                rule.feature
            ));
        }
    }
    let image = |name: &str| {
        earlier
            .iter()
            .rev()
            .find(|(flag, _)| flag == name)
            .map(|(_, value)| *value as f64)
            .or_else(|| table.image(name))
    };
    let scores = score_rules_with(&parsed, &columns, &image, criterion.allow_fuzzy)
        .map_err(|e| format!("FlagImage rules file {file:?}: {e}"))?;
    if let Some(&class) = criterion
        .rules_classes
        .iter()
        .find(|&&class| class as usize > scores.len())
    {
        return Err(format!(
            "FlagImage: class {class} is not one of the {} classes in {file:?}",
            scores.len()
        ));
    }
    // One image is one row: it is flagged when its best class is selected.
    let hits = if scores.iter().all(|score| score.is_nan()) {
        0
    } else {
        let best = numpy_argmax(&scores).unwrap_or_default();
        criterion
            .rules_classes
            .iter()
            .filter(|&&class| class as usize - 1 == best)
            .count()
    };
    Ok(hits >= 1)
}

#[cfg(test)]
mod tests {
    use super::{evaluate, parse};
    use serde_json::json;

    #[test]
    fn matches_cellprofiler_428_whole_image_flags() {
        // Reference: real FlagImage.run on injected whole-image measurements.
        let cases = [
            (-3.0, 4.0, false, false),
            (-2.0, 4.001, true, false),
            (-3.001, 1.0, true, false),
            (-3.001, 4.001, true, true),
            (f64::NAN, 1.0, false, false),
        ];
        for all in [false, true] {
            let settings = [
                "1",
                "2",
                "QC",
                "Rejected",
                if all {
                    "Flag if all fail"
                } else {
                    "Flag if any fail"
                },
                "Yes",
                "Whole-image measurement",
                "None",
                "Slope",
                "Yes",
                "-3",
                "Yes",
                "-1",
                "Elsewhere...|",
                "rules.txt",
                "",
                "No",
                "Whole-image measurement",
                "None",
                "Percent",
                "No",
                "0",
                "Yes",
                "4",
                "Elsewhere...|",
                "rules.txt",
                "",
                "No",
                "No",
            ];
            let step = parse(&settings).unwrap();
            for (slope, percent, any_fail, all_fail) in cases {
                let expected = if all { all_fail } else { any_fail };
                let (flags, skip) = evaluate(&step, |name| match name {
                    "Slope" => Some(slope),
                    "Percent" => Some(percent),
                    _ => None,
                })
                .unwrap();
                assert_eq!(flags, [("QC_Rejected".into(), i64::from(expected))]);
                assert_eq!(skip, expected);
            }
            assert!(evaluate(&step, |name| (name == "Slope").then_some(-2.0)).is_err());
            assert_eq!(
                serde_json::to_value(&step).unwrap()["flags"][0]["name"],
                json!("QC_Rejected")
            );
        }
    }
}
