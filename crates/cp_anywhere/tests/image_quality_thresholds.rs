//! Intensity and threshold columns of `MeasureImageQuality` against the
//! unmodified CellProfiler 4.2.8 module. The pixels are rebuilt from the same
//! integer hash that `scripts/reference/generate_image_threshold.py` uses.
use std::collections::BTreeMap;

use cp_anywhere::image_quality::{
    all_threshold_specs, measure, Options, ThresholdMethod, ThresholdSpec,
};

const IMAGE: &str = "Orig_DNA";

fn hashed(count: usize, seed: u64, salt: u64) -> Vec<f64> {
    (0..count as u64)
        .map(|i| {
            let mut x =
                (i * 0x9E37_79B1 + (seed * 7 + salt) * 0x85EB_CA6B + 0x165_667B1) & 0xFFFF_FFFF;
            x ^= x >> 15;
            x = (x * 0x2C1B_3C6D) & 0xFFFF_FFFF;
            x ^= x >> 12;
            x = (x * 0x297A_2D39) & 0xFFFF_FFFF;
            x ^= x >> 15;
            x as f64 / 4_294_967_296.0
        })
        .collect()
}

fn pixels_for(kind: &str, rows: usize, cols: usize, seed: u64) -> Vec<f64> {
    let count = rows * cols;
    let (u0, u1, u2) = (
        hashed(count, seed, 0),
        hashed(count, seed, 1),
        hashed(count, seed, 2),
    );
    (0..count)
        .map(|i| {
            let (a, b, c) = (u0[i], u1[i], u2[i]);
            match kind {
                "uniform" => a,
                "bimodal" => {
                    if b < 0.15 {
                        0.55 + 0.35 * a
                    } else {
                        0.04 + 0.12 * c
                    }
                }
                "trimodal" => {
                    let base = if b < 0.1 {
                        0.8 + 0.15 * a
                    } else if b < 0.4 {
                        0.4 * c
                    } else {
                        0.1
                    };
                    base + 0.02 * a
                }
                "dim" => a * 0.01,
                "int8" => (a * 256.0).floor() / 255.0,
                "int16" => (a * 65536.0).floor() / 65535.0,
                "sparse" => {
                    if b < 0.02 {
                        0.5 + 0.5 * a
                    } else {
                        0.0
                    }
                }
                "negative" => a - 0.5,
                "big" => a * 5.0,
                "skew" => a * a * a,
                "saturated" => {
                    if b < 0.3 {
                        1.0
                    } else {
                        a
                    }
                }
                "ramp" => (((i / cols) * 7 + (i % cols) * 3) % 97) as f64 / 96.0,
                "const" => 0.25,
                "zero" => 0.0,
                "nan" => {
                    if b < 0.05 {
                        f64::NAN
                    } else {
                        a
                    }
                }
                "inf" => {
                    if b < 0.05 {
                        f64::INFINITY
                    } else {
                        a
                    }
                }
                other => panic!("unexpected oracle pattern {other}"),
            }
        })
        .collect()
}

fn mask_for(kind: &str, count: usize, seed: u64) -> Option<Vec<bool>> {
    match kind {
        "none" => None,
        "random" => Some(
            hashed(count, seed, 3)
                .into_iter()
                .map(|u| u < 0.7)
                .collect(),
        ),
        "all" => Some(vec![true; count]),
        "empty" => Some(vec![false; count]),
        "single" => Some((0..count).map(|i| i == count / 2).collect()),
        other => panic!("unexpected oracle mask {other}"),
    }
}

fn explicit_specs() -> Vec<ThresholdSpec> {
    // Same order and values as `EXPLICIT` in the generator.
    let spec = |method, object_fraction, two_class, weighted_variance, middle_to_foreground| {
        ThresholdSpec {
            method,
            object_fraction,
            two_class,
            weighted_variance,
            middle_to_foreground,
        }
    };
    vec![
        spec(ThresholdMethod::MoG, 0.29, true, true, true),
        spec(ThresholdMethod::MoG, 0.5, true, true, true),
        spec(ThresholdMethod::MoG, 0.01, true, true, true),
        spec(ThresholdMethod::Otsu, 0.1, false, false, false),
        spec(ThresholdMethod::Kapur, 0.1, true, true, true),
    ]
}

fn close(actual: f64, expected: f64) -> bool {
    actual == expected
        || (actual.is_nan() && expected.is_nan())
        || (actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= 1e-10 + expected.abs() * 1e-9)
}

/// Compare every row; `select_key` chooses columns, `all_rows` the oracle rows.
fn check_oracle(select_key: impl Fn(&str) -> bool, select_row: impl Fn(&str) -> bool) {
    let mut failures = Vec::new();
    let mut exact = 0usize;
    let mut compared = 0usize;
    let mut seen = 0;
    // `IMAGE_THRESHOLD_ORACLE=path` replays a larger, uncommitted sweep that
    // `generate_image_threshold.py --sweep N --out path` wrote.
    let table = match std::env::var_os("IMAGE_THRESHOLD_ORACLE") {
        Some(path) => std::fs::read_to_string(path).unwrap(),
        None => include_str!("image_quality_data/threshold_oracle.tsv").to_owned(),
    };
    for row in table.lines().skip(1) {
        let fields: Vec<_> = row.split('\t').collect();
        let name = fields[0];
        if !select_row(name) {
            continue;
        }
        seen += 1;
        let rows: usize = fields[1].parse().unwrap();
        let cols: usize = fields[2].parse().unwrap();
        let seed: u64 = fields[5].parse().unwrap();
        let pixels = pixels_for(fields[4], rows, cols, seed);
        let mask = mask_for(fields[6], rows * cols, seed);
        let float32 = fields[3] == "float32";
        let source: Vec<f64> = if float32 {
            pixels.iter().map(|&p| f64::from(p as f32)).collect()
        } else {
            pixels
        };
        let expected: BTreeMap<&str, f64> = fields[7..]
            .iter()
            .map(|entry| entry.split_once('=').unwrap())
            .map(|(key, value)| (key, value.parse().unwrap()))
            .collect();
        let mut produced = std::collections::BTreeSet::new();
        let specs = all_threshold_specs();
        let explicit = explicit_specs();
        for (label, options) in [
            (
                "all",
                Options {
                    float32,
                    intensity: true,
                    thresholds: &specs,
                    ..Options::default()
                },
            ),
            (
                "explicit",
                Options {
                    float32,
                    thresholds: &explicit,
                    ..Options::default()
                },
            ),
        ] {
            let actual = measure(&[rows, cols], &source, mask.as_deref(), IMAGE, options);
            if expected.contains_key(format!("ERROR_{label}").as_str()) {
                if actual.is_ok() {
                    failures.push(format!("{name}/{label}: CellProfiler failed, Rust did not"));
                }
                continue;
            }
            let actual = match actual {
                Ok(actual) => actual,
                Err(error) => {
                    failures.push(format!("{name}/{label}: unexpected error {error}"));
                    continue;
                }
            };
            for (key, value) in actual.iter().filter(|(key, _)| select_key(key)) {
                let Some(&oracle) = expected.get(key.as_str()) else {
                    failures.push(format!("{name}: extra column {key}"));
                    continue;
                };
                compared += 1;
                exact += usize::from(value.to_bits() == oracle.to_bits());
                if !close(*value, oracle) {
                    failures.push(format!("{name}/{key}: {value:?} != {oracle:?}"));
                }
            }
            produced.extend(actual.into_keys());
        }
        for key in expected
            .keys()
            .filter(|key| select_key(key) && !key.starts_with("ERROR_"))
        {
            if !produced.contains(*key) {
                failures.push(format!("{name}: missing column {key}"));
            }
        }
    }
    assert!(seen > 0);
    eprintln!("{compared} columns compared, {exact} bit-identical");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn agrees_with_cellprofiler_intensity() {
    check_oracle(
        |key| key.contains("Intensity_") || key.contains("TotalArea"),
        |_| true,
    );
}

#[test]
fn agrees_with_cellprofiler_otsu_thresholds() {
    check_oracle(|key| key.contains("ThresholdOtsu"), |_| true);
}

#[test]
fn agrees_with_cellprofiler_mog_thresholds() {
    check_oracle(|key| key.contains("ThresholdMoG"), |_| true);
}

#[test]
fn agrees_with_cellprofiler_simple_thresholds() {
    check_oracle(
        |key| {
            [
                "Background",
                "RobustBackground",
                "RidlerCalvard",
                "Kapur",
                "MCT",
            ]
            .iter()
            .any(|name| key.contains(&format!("_Threshold{name}_")))
        },
        |_| true,
    );
}

#[test]
fn all_threshold_methods_expand_in_cellprofiler_order() {
    let specs = all_threshold_specs();
    assert_eq!(specs.len(), 15);
    let names: Vec<_> = specs.iter().map(|spec| spec.feature_name(IMAGE)).collect();
    let mut sorted = names.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), 15, "feature names must be unique: {names:?}");
    assert_eq!(names[0], "ImageQuality_ThresholdOtsu_Orig_DNA_3FW");
    assert_eq!(names[3], "ImageQuality_ThresholdOtsu_Orig_DNA_3BS");
    assert_eq!(names[4], "ImageQuality_ThresholdOtsu_Orig_DNA_2W");
    assert_eq!(names[6], "ImageQuality_ThresholdMoG_Orig_DNA_5");
    assert_eq!(names[14], "ImageQuality_ThresholdMCT_Orig_DNA");
}

#[test]
fn mog_names_truncate_the_percentage_like_cellprofiler() {
    let spec = |object_fraction| ThresholdSpec {
        method: ThresholdMethod::MoG,
        object_fraction,
        two_class: true,
        weighted_variance: true,
        middle_to_foreground: true,
    };
    // int(0.29 * 100) is 28 in Python.
    assert_eq!(
        spec(0.29).feature_name("A"),
        "ImageQuality_ThresholdMoG_A_28"
    );
    assert_eq!(
        spec(0.05).feature_name("A"),
        "ImageQuality_ThresholdMoG_A_5"
    );
}

#[test]
fn rejects_unusable_mog_fractions() {
    let spec = ThresholdSpec {
        method: ThresholdMethod::MoG,
        object_fraction: 0.0,
        two_class: true,
        weighted_variance: true,
        middle_to_foreground: true,
    };
    let result = measure(
        &[2, 2],
        &[0.0, 0.1, 0.2, 0.3],
        None,
        "DNA",
        Options {
            thresholds: &[spec],
            ..Options::default()
        },
    );
    assert!(result.is_err());
}
