#![cfg(feature = "pipeline")]
use cp_anywhere::pipeline::{Dtype, Pipeline, PipelineInputs, Plane};
use cp_anywhere::segmentation::distance_watershed::distance_watershed_with_options;
use cp_anywhere::Column;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    shape: [usize; 3],
    surface: Vec<serde_json::Value>,
    labels: Vec<u32>,
    footprint: usize,
    downsample: usize,
    dtype: String,
    count: u32,
    pipeline_labels: Option<Vec<u32>>,
    pipeline_count: Option<u32>,
}

#[test]
fn distance_watershed_matches_cellprofiler_labels() {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("data/watershed_distance_volume.json")).unwrap();
    for case in cases {
        let pixels: Vec<_> = case
            .surface
            .iter()
            .map(|p| p.as_bool().map(f64::from).or_else(|| p.as_f64()).unwrap())
            .collect();
        let actual = distance_watershed_with_options(
            &pixels,
            &case.shape,
            case.footprint,
            case.downsample,
            case.dtype == "float32",
        )
        .unwrap();
        let text = include_str!("data/watershed_distance_volume.cppipe")
            .replace("Footprint:8", &format!("Footprint:{}", case.footprint))
            .replace("Downsample:1", &format!("Downsample:{}", case.downsample));
        let result = Pipeline::parse(&text)
            .unwrap()
            .run_with_inputs(PipelineInputs {
                images: vec![(
                    "Surface".into(),
                    Plane {
                        shape: case.shape.into(),
                        values: pixels,
                        dtype: match case.dtype.as_str() {
                            "bool" => Dtype::Bool,
                            "float32" => Dtype::Float32,
                            "float64" => Dtype::Float64,
                            dtype => panic!("unexpected oracle dtype: {dtype}"),
                        },
                    },
                )],
                ..PipelineInputs::default()
            })
            .unwrap();
        assert_eq!(
            result.watershed["Cells"],
            case.pipeline_labels
                .as_ref()
                .unwrap_or(&case.labels)
                .as_slice(),
            "pipeline {}",
            case.name
        );
        assert!(
            matches!(&result.measurements.unwrap().features["Image"]["Count_Cells"],
            Column::Float(values) if values == &[f64::from(case.pipeline_count.unwrap_or(case.count))])
        );
        let mismatch = actual.iter().zip(&case.labels).position(|(a, b)| a != b);
        assert_eq!(
            mismatch, None,
            "{} footprint {} at voxel {:?}",
            case.name, case.footprint, mismatch
        );
    }
}
