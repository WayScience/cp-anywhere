#![cfg(feature = "pipeline")]

use cp_anywhere::pipeline::{Dtype, Pipeline, PipelineInputs, Plane};
use cp_anywhere::Column;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Fixture {
    datasets: BTreeMap<String, Dataset>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Dataset {
    shape: Vec<usize>,
    images: BTreeMap<String, Vec<serde_json::Value>>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    dataset: String,
    pipeline: String,
    labels: Vec<u32>,
    count: u32,
}

#[test]
fn advanced_watershed_rejects_invalid_settings() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/watershed_advanced_volume.json")).unwrap();
    let text = &fixture.cases[0].pipeline;
    for (from, to, expected) in [
        (
            "Declump method:Shape",
            "Declump method:Other",
            "Shape or Intensity",
        ),
        (
            "Declump method:Shape",
            "Declump method:Intensity",
            "named reference image",
        ),
        (
            "seed dilation:Cube,1",
            "seed dilation:Disk,1",
            "Ball, Cube or Octahedron",
        ),
    ] {
        let changed = text.replace(from, to);
        assert_ne!(&changed, text);
        assert!(Pipeline::parse(&changed).unwrap_err().contains(expected));
    }
}

#[test]
fn advanced_watershed_matches_cellprofiler() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/watershed_advanced_volume.json")).unwrap();
    for case in fixture.cases {
        let dataset = &fixture.datasets[&case.dataset];
        let images = [
            ("Surface", Dtype::Float32),
            ("Seeds", Dtype::Uint16),
            ("Mask", Dtype::Bool),
            ("ReferenceFloat", Dtype::Float32),
            ("ReferenceUint16", Dtype::Uint16),
            ("ReferenceBool", Dtype::Bool),
        ]
        .into_iter()
        .filter(|(name, _)| dataset.images.contains_key(*name))
        .map(|(name, dtype)| {
            (
                name.to_owned(),
                Plane {
                    shape: dataset.shape.clone(),
                    dtype,
                    values: dataset.images[name]
                        .iter()
                        .map(|v| v.as_f64().or_else(|| v.as_bool().map(f64::from)).unwrap())
                        .collect(),
                },
            )
        })
        .collect();
        let result = Pipeline::parse(&case.pipeline)
            .unwrap()
            .run_with_inputs(PipelineInputs {
                images,
                ..PipelineInputs::default()
            })
            .unwrap();
        assert_eq!(result.watershed["Cells"], case.labels, "{}", case.name);
        assert!(
            matches!( &result.measurements.unwrap().features["Image"]["Count_Cells"],
            Column::Float(values) if values == &[f64::from(case.count)]),
            "{}",
            case.name
        );
    }
}
