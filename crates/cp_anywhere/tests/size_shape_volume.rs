#![cfg(feature = "pipeline")]

use std::collections::{BTreeMap, BTreeSet};

use cp_anywhere::pipeline::{Dtype, Pipeline, PipelineInputs, Plane};
use cp_anywhere::{measure, Column, Families, Input, SizeShapeOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    shape: [usize; 3],
    labels: Vec<u32>,
    columns: Option<BTreeMap<String, Vec<f64>>>,
    error: Option<String>,
    solidity: Option<Vec<serde_json::Value>>,
}

impl Case {
    fn solidity(&self) -> Option<Vec<f64>> {
        self.solidity.as_ref().map(|values| {
            values
                .iter()
                .map(|value| {
                    if value.as_str() == Some("Infinity") {
                        f64::INFINITY
                    } else {
                        value.as_f64().unwrap()
                    }
                })
                .collect()
        })
    }
}

#[derive(Deserialize)]
struct Oracle {
    cases: BTreeMap<String, Case>,
}

fn run(case: &Case, advanced: bool) -> Result<cp_anywhere::ResultTable, String> {
    let image = vec![0.0; case.labels.len()];
    measure(&Input {
        shape: &case.shape,
        images: &[("DNA", &image)],
        objects: &[("Cells", &case.labels)],
        mask: None,
        families: Families::default(),
        size_shape: Some(SizeShapeOptions {
            calculate_zernikes: true,
            calculate_advanced: advanced,
        }),
        neighbors_scopes: &[],
        neighbors_expand: &[],
        neighbors_full_objects: &[],
    })
}

fn oracle() -> Oracle {
    serde_json::from_str(include_str!(
        "../../../fixtures/size_shape_volume/oracle.json"
    ))
    .unwrap()
}

#[test]
fn standard_volume_columns_match_cellprofiler() {
    for (name, case) in oracle().cases {
        let Some(columns) = &case.columns else {
            let error = run(&case, false).unwrap_err();
            assert!(error.contains("MeasureObjectSizeShape"), "{name}: {error}");
            assert!(case.error.is_some(), "missing oracle error for {name}");
            continue;
        };
        let result = run(&case, false).unwrap_or_else(|err| panic!("{name}: {err}"));
        let actual = &result.features["Cells"];
        assert!(
            actual.keys().eq(columns.keys()),
            "{name}: column names differ"
        );
        let present: BTreeSet<_> = case.labels.iter().copied().filter(|&id| id > 0).collect();
        let max = present.last().copied().unwrap_or(0);
        assert_eq!(
            result.object_ids["Cells"],
            (1..=i64::from(max)).collect::<Vec<_>>()
        );
        for (column, expected) in columns {
            let Column::Float(values) = &actual[column] else {
                panic!("{column} must be float")
            };
            assert_eq!(values.len(), max as usize, "{name}.{column}");
            assert_eq!(expected.len(), present.len(), "{name}.{column}");
            let mut expected = expected.iter();
            for (slot, actual) in values.iter().enumerate() {
                let id = slot as u32 + 1;
                if present.contains(&id) {
                    let value = *expected.next().unwrap();
                    // The disconnected two-voxel object has rank one. The
                    // pinned LAPACK inertia path reports a 1.08e-7 residue.
                    if name == "tunnel_and_gap" && column == "AreaShape_MinorAxisLength" && id == 3
                    {
                        assert_eq!(*actual, 0.0);
                        assert!(value > 1e-10 && value < 1.1e-7);
                        continue;
                    }
                    assert!(
                        (actual - value).abs() <= 1e-10 + 1e-10 * value.abs(),
                        "{name}.{column}[{id}]: expected {value:?}, got {actual:?}",
                    );
                } else {
                    assert!(actual.is_nan(), "{name}.{column}[{id}] must be NaN");
                }
            }
        }
    }
}

#[test]
fn advanced_volume_solidity_matches_cellprofiler() {
    for (name, case) in oracle().cases {
        let Some(expected) = case.solidity() else {
            continue;
        };
        let result = run(&case, true).unwrap_or_else(|error| panic!("{name}: {error}"));
        let features = &result.features["Cells"];
        assert_eq!(features.len(), case.columns.as_ref().unwrap().len() + 1);
        let Column::Float(values) = &features["AreaShape_Solidity"] else {
            panic!("Solidity must be float")
        };
        let present: BTreeSet<_> = case.labels.iter().copied().filter(|&id| id > 0).collect();
        assert_eq!(expected.len(), present.len());
        assert_eq!(values.len(), present.last().copied().unwrap_or(0) as usize);
        let mut expected = expected.into_iter();
        for (id, &actual) in (1..).zip(values) {
            if present.contains(&id) {
                assert_eq!(actual, expected.next().unwrap(), "{name} label {id}");
            } else {
                assert!(actual.is_nan(), "{name} gap {id}");
            }
        }
    }
}

#[test]
fn volume_cppipe_matches_oracle_with_supplied_labels() {
    check_volume_cppipe(
        include_str!("../../../fixtures/size_shape_volume/measure_volume.cppipe"),
        false,
    );
    check_volume_cppipe(
        include_str!("../../../fixtures/size_shape_volume/measure_volume_advanced.cppipe"),
        true,
    );
}

fn check_volume_cppipe(text: &str, advanced: bool) {
    let oracle = oracle();
    let case = &oracle.cases["shapes"];
    let result = Pipeline::parse(text)
        .unwrap()
        .run_with_inputs(PipelineInputs {
            // No image on the label grid: geometry must come from the object set.
            images: vec![(
                "DNA".into(),
                Plane {
                    shape: vec![3, 4],
                    values: vec![0.0; 12],
                    dtype: Dtype::Float64,
                },
            )],
            objects: vec![(
                "Cells".into(),
                Plane {
                    shape: case.shape.into(),
                    values: case.labels.iter().copied().map(f64::from).collect(),
                    dtype: Dtype::Uint32,
                },
            )],
            ..PipelineInputs::default()
        })
        .unwrap();
    let measurements = result.measurements.unwrap();
    let actual = &measurements.features["Cells"];
    let mut reference = case.columns.clone().unwrap();
    if advanced {
        reference.insert("AreaShape_Solidity".into(), case.solidity().unwrap());
    }
    assert!(actual.keys().eq(reference.keys()));
    assert_eq!(measurements.object_ids["Cells"], [1, 2, 3, 4]);
    for (feature, expected) in &reference {
        let Column::Float(values) = &actual[feature] else {
            panic!("{feature} must be float")
        };
        assert_eq!(values.len(), expected.len(), "{feature}");
        for (&a, &b) in values.iter().zip(expected) {
            assert!(
                a == b || (b.is_finite() && (a - b).abs() <= 1e-10 + 1e-10 * b.abs()),
                "{feature}: {a} vs {b}"
            );
        }
    }
}
