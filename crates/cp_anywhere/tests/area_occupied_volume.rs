#![cfg(feature = "pipeline")]

use std::collections::BTreeMap;

use cp_anywhere::pipeline::{Dtype, Pipeline, PipelineInputs, Plane};
use cp_anywhere::Column;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    shape: Vec<usize>,
    labels: Vec<u32>,
    features: BTreeMap<String, f64>,
}

#[test]
fn area_occupied_volume_cppipe_matches_cellprofiler() {
    check(
        include_str!("../../../fixtures/cppipe/area_occupied_volume/area.cppipe"),
        include_str!("../../../fixtures/cppipe/area_occupied_volume/oracle.json"),
        1e-7,
    );
}

#[test]
fn calibrated_volume_cppipe_matches_cellprofiler() {
    check(
        include_str!("../../../fixtures/cppipe/area_occupied_volume/area_calibrated.cppipe"),
        include_str!("../../../fixtures/cppipe/area_occupied_volume/oracle_calibrated.json"),
        1e-10,
    );
}

#[test]
fn names_and_types_spacing_requires_a_positive_volumetric_setting() {
    let text = include_str!("../../../fixtures/cppipe/area_occupied_volume/area_calibrated.cppipe");
    let invalid = text.replace("spacing in X:0.7", "spacing in X:0");
    assert!(Pipeline::parse(&invalid)
        .unwrap_err()
        .contains("voxel spacing"));
    let planar = invalid.replace("Process as 3D?:Yes", "Process as 3D?:No");
    assert!(Pipeline::parse(&planar).unwrap().plan()["voxel_spacing_zyx"].is_null());
}

fn check(text: &str, oracle: &str, tolerance: f64) {
    let cases: Vec<Case> = serde_json::from_str(oracle).unwrap();
    let pipeline = Pipeline::parse(text).unwrap();
    for case in cases {
        let result = pipeline
            .run_with_inputs(PipelineInputs {
                images: vec![(
                    "Binary".into(),
                    Plane {
                        shape: case.shape.clone(),
                        dtype: Dtype::Bool,
                        values: case.labels.iter().map(|&v| f64::from(v != 0)).collect(),
                    },
                )],
                objects: vec![(
                    "Cells".into(),
                    Plane {
                        shape: case.shape,
                        dtype: Dtype::Uint32,
                        values: case.labels.into_iter().map(f64::from).collect(),
                    },
                )],
                ..PipelineInputs::default()
            })
            .unwrap();
        let measurements = result.measurements.unwrap();
        let actual = &measurements.features["Image"];
        assert!(actual.keys().eq(case.features.keys()));
        for (name, expected) in case.features {
            let Column::Float(values) = &actual[&name] else {
                panic!("expected a float column")
            };
            assert_eq!(values.len(), 1);
            assert!(
                (values[0] - expected).abs() <= tolerance * (1.0 + expected.abs()),
                "{} {name}: {:?} vs {expected}",
                case.name,
                values
            );
        }
    }
}
