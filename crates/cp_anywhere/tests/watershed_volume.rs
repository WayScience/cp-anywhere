#![cfg(feature = "pipeline")]

use std::collections::BTreeMap;

use cp_anywhere::pipeline::{Dtype, Pipeline, PipelineInputs, Plane};
use cp_anywhere::segmentation::watershed::{marker_watershed, MarkerWatershedOptions};
use cp_anywhere::{measure, Column, Families, Input};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    shape: [usize; 3],
    surface: Vec<f64>,
    markers: Vec<u32>,
    mask: Option<Vec<bool>>,
    connectivity: usize,
    compactness: f64,
    watershed_line: bool,
    labels: Vec<u32>,
    features: BTreeMap<String, Vec<f64>>,
    count: u32,
    centers: BTreeMap<String, Vec<f64>>,
}

#[test]
fn imported_marker_watershed_matches_cellprofiler() {
    let text = include_str!("data/watershed_volume.cppipe");
    let pipeline = Pipeline::parse(text).unwrap();
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("data/watershed_volume.json")).unwrap();
    let mut checked = 0;
    for case in cases.into_iter().filter(|c| {
        c.connectivity == 2 && c.compactness == 0.25 && c.watershed_line && c.mask.is_some()
    }) {
        let port = |dtype, values| Plane {
            shape: case.shape.to_vec(),
            values,
            dtype,
        };
        let result = pipeline
            .run_with_inputs(PipelineInputs {
                images: vec![
                    ("Surface".into(), port(Dtype::Float32, case.surface)),
                    (
                        "Seeds".into(),
                        port(
                            Dtype::Uint16,
                            case.markers.into_iter().map(f64::from).collect(),
                        ),
                    ),
                    (
                        "Mask".into(),
                        port(
                            Dtype::Bool,
                            case.mask.unwrap().into_iter().map(f64::from).collect(),
                        ),
                    ),
                ],
                ..PipelineInputs::default()
            })
            .unwrap();
        assert_eq!(result.object_shapes["Cells"], case.shape);
        assert_eq!(result.watershed["Cells"], case.labels);
        let features = result.measurements.unwrap().features;
        assert!(
            matches!(&features["Image"]["Count_Cells"], Column::Float(v) if v == &[f64::from(case.count)])
        );
        for (name, expected) in case.features.into_iter().chain(case.centers) {
            let actual = match &features["Cells"][&name] {
                Column::Float(v) => v.clone(),
                Column::Int(v) => v.iter().map(|&n| n as f64).collect(),
            };
            assert_eq!(actual.len(), expected.len(), "{name}");
            for (a, b) in actual.into_iter().zip(expected) {
                assert!((a - b).abs() <= 1e-7 + 1e-6 * b.abs(), "{name}: {a} != {b}");
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 3);
}

#[test]
fn marker_watershed_matches_cellprofiler_labels() {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("data/watershed_volume.json")).unwrap();
    for (i, case) in cases.into_iter().enumerate() {
        let labels = marker_watershed(
            &case.surface,
            &case.markers,
            case.mask.as_deref(),
            &case.shape,
            MarkerWatershedOptions {
                connectivity: case.connectivity,
                compactness: case.compactness,
                watershed_line: case.watershed_line,
            },
        )
        .unwrap();
        assert_eq!(labels, case.labels, "oracle case {i}");
        let measured = measure(&Input {
            shape: &case.shape,
            images: &[("Surface", &case.surface)],
            objects: &[("Cells", &labels)],
            mask: None,
            families: Families {
                object_intensity: true,
                ..Families::default()
            },
            size_shape: None,
            neighbors_scopes: &[],
            neighbors_expand: &[],
            neighbors_full_objects: &[],
        })
        .unwrap();
        let columns = &measured.features["Cells"];
        assert!(columns.keys().eq(case.features.keys()));
        for (name, expected) in &case.features {
            let Column::Float(actual) = &columns[name] else {
                panic!("expected floats")
            };
            assert_eq!(actual.len(), expected.len(), "oracle case {i}, {name}");
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-7 + 1e-6 * expected.abs(),
                    "oracle case {i}, {name}: {actual} != {expected}"
                );
            }
        }
    }
}

#[test]
fn marker_watershed_rejects_mismatched_buffer() {
    let result = marker_watershed(&[0.0; 7], &[0; 8], None, &[2, 2, 2], Default::default());
    assert!(result.is_err());
}
