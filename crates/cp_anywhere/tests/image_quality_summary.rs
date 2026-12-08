use std::collections::BTreeMap;

use cp_anywhere::image_quality_summary::summarize_thresholds;
use serde_json::Value;

fn decode(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| match value["nonfinite"].as_str() {
            Some("NaN") => f64::NAN,
            Some("+Infinity") => f64::INFINITY,
            Some("-Infinity") => f64::NEG_INFINITY,
            _ => panic!("invalid fixture value {value}"),
        })
}

#[test]
fn experiment_thresholds_match_cellprofiler_post_run() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../fixtures/cppipe/image_quality/quality_summary.json"
    ))
    .unwrap();
    for (case, data) in fixture["cases"].as_object().unwrap() {
        let columns: BTreeMap<String, Vec<f64>> = data["columns"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, values)| {
                (
                    key.clone(),
                    values.as_array().unwrap().iter().map(decode).collect(),
                )
            })
            .collect();
        let expected = data["experiment"].as_object().unwrap();
        let actual = summarize_thresholds(&columns).unwrap();
        assert_eq!(
            actual.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>(),
            "{case}"
        );
        for (key, actual) in actual {
            let expected = decode(&expected[&key]);
            assert!(
                (expected.is_nan() && actual.is_nan()) || (actual - expected).abs() < 1e-14,
                "{case}/{key}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn only_per_image_threshold_columns_are_accepted() {
    for key in [
        "ImageQuality_TotalIntensity_DNA",
        "ImageQuality_ThresholdMeanOtsu_DNA_2W",
        "ImageQuality_ThresholdOtsu_DNA",
    ] {
        assert!(
            summarize_thresholds(&BTreeMap::from([(key.into(), vec![0.5])])).is_err(),
            "{key}"
        );
    }
}

#[test]
fn declared_empty_column_has_nan_summaries() {
    let empty = summarize_thresholds(&BTreeMap::from([(
        "ImageQuality_ThresholdKapur_DNA".into(),
        vec![],
    )]))
    .unwrap();
    assert_eq!(empty.len(), 3);
    assert!(empty.values().all(|v| v.is_nan()));
    assert!(summarize_thresholds(&BTreeMap::new()).unwrap().is_empty());
}
