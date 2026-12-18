//! The model registry end to end: the bundled `nuclei` network registered as
//! a user model must give the same labels as the legacy path, and bad models
//! must be refused with a named reason. Small synthetic ONNX graphs, built
//! here, stand in for models that are structurally wrong.
//!
//! The registry and its checks only exist under the opt-in `cellpose-model`
//! feature; the default build compiles this file to an empty test binary.
#![cfg(feature = "cellpose-model")]

use cp_anywhere::autosegment::pretrained::sha256_hex;
use cp_anywhere::model_registry::{
    ErrorKind, ModelError, ModelLimits, ModelRegistry, SegmentSettings, BUILTIN_NUCLEI_ID,
};
use cp_anywhere::segmentation::cellpose::{
    segment, segment_planes, CellposeConfig, CellposeOnnxModel,
};
use prost::Message;
use std::path::{Path, PathBuf};
use tract_onnx::pb::{
    tensor_proto::{DataLocation, DataType},
    tensor_shape_proto::{dimension::Value as DimValue, Dimension},
    type_proto::{Tensor as TypeTensor, Value as TypeValue},
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto, TensorProto,
    TensorShapeProto, TypeProto, ValueInfoProto,
};

#[path = "support/npy.rs"]
mod npy;

fn onnx_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../src/cp_anywhere/data/cellpose/nucleitorch_0.onnx")
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cellpose_fixtures")
}

fn nuclei_bytes() -> Vec<u8> {
    std::fs::read(onnx_path()).expect("the bundled nucleitorch_0.onnx must be present in the repo")
}

/// A manifest for `bytes` under `id`. `extra` is spliced into `defaults`.
fn manifest_for(id: &str, display: &str, bytes: &[u8], secondary: &str, defaults: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "id": "{id}",
  "display_name": "{display}",
  "adapter": {{"name": "cellpose-cpnet", "version": 1}},
  "upstream": {{"framework": "cellpose", "version": "3.1.1.1", "checkpoint": "test"}},
  "provenance": {{"origin": "user_supplied", "source": "internal test model"}},
  "target": "nuclei",
  "channels": {{"count": 2, "secondary": "{secondary}"}},
  "network": {{
    "artifact": "network",
    "input": {{"layout": "NCHW", "dtype": "float32", "channels": 2}},
    "outputs": {{"flows": "flows", "flow_components": ["flow_y", "flow_x", "cell_probability"]}}
  }},
  "preprocessing": {{"normalize": "percentile_1_99"}},
  "tile": {{"size": 224, "overlap": 0.1}},
  "defaults": {{{defaults}}},
  "artifacts": {{"network": {{"file": "model.onnx", "sha256": "{digest}", "size": {size}}}}}
}}"#,
        digest = sha256_hex(bytes),
        size = bytes.len(),
    )
}

const NUCLEI_DEFAULTS: &str = r#""diam_mean": 17.0, "diameter": 17.0, "cellprob_threshold": 0.0,
    "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4"#;

fn register(
    registry: &mut ModelRegistry,
    manifest: &str,
    bytes: &[u8],
) -> Result<cp_anywhere::model_registry::ModelInfo, ModelError> {
    registry.register(manifest, &[("network", bytes)])
}

fn kind<T: std::fmt::Debug>(result: Result<T, ModelError>) -> ErrorKind {
    result.expect_err("expected an error").kind
}

fn settings(model: &str) -> SegmentSettings {
    SegmentSettings {
        model: model.into(),
        ..SegmentSettings::default()
    }
}

// ----------------------------------------------------- synthetic ONNX graphs

#[derive(Clone)]
struct Net {
    channels: i64,
    elem_type: DataType,
    fixed_batch: Option<i64>,
    fixed_height: Option<i64>,
    output_name: &'static str,
    node_domain: &'static str,
    op_type: &'static str,
    external_weights: bool,
    opset_domain: &'static str,
    /// Changes the weights, so the digest changes.
    seed: u8,
    /// Fill the weights with NaN, so the probe run gives non-finite flows.
    nan_weights: bool,
}

impl Default for Net {
    fn default() -> Self {
        Self {
            channels: 2,
            elem_type: DataType::Float,
            fixed_batch: None,
            fixed_height: None,
            output_name: "flows",
            node_domain: "",
            op_type: "Conv",
            external_weights: false,
            opset_domain: "",
            seed: 1,
            nan_weights: false,
        }
    }
}

fn dim(value: Option<i64>, name: &str) -> Dimension {
    Dimension {
        denotation: String::new(),
        value: Some(match value {
            Some(fixed) => DimValue::DimValue(fixed),
            None => DimValue::DimParam(name.into()),
        }),
    }
}

fn value_info(name: &str, elem_type: DataType, dims: Vec<Dimension>) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        r#type: Some(TypeProto {
            denotation: String::new(),
            value: Some(TypeValue::TensorType(TypeTensor {
                elem_type: elem_type as i32,
                shape: Some(TensorShapeProto { dim: dims }),
            })),
        }),
        ..Default::default()
    }
}

/// A one-layer network: a 1x1 convolution from the input channels to three
/// output channels (flow y, flow x, cell probability).
fn tiny_net(net: &Net) -> Vec<u8> {
    let weights: Vec<u8> = (0..(3 * net.channels))
        .flat_map(|i| {
            let value = if net.nan_weights {
                f32::NAN
            } else {
                ((i as u8).wrapping_mul(net.seed) % 7) as f32 / 10.0 - 0.3
            };
            value.to_le_bytes()
        })
        .collect();
    let mut initializer = TensorProto {
        name: "w".into(),
        dims: vec![3, net.channels, 1, 1],
        data_type: DataType::Float as i32,
        raw_data: weights,
        ..Default::default()
    };
    if net.external_weights {
        initializer.raw_data.clear();
        initializer.data_location = Some(DataLocation::External as i32);
        initializer.external_data = vec![StringStringEntryProto {
            key: "location".into(),
            value: "weights.bin".into(),
        }];
    }
    let graph = GraphProto {
        name: "tiny".into(),
        node: vec![NodeProto {
            input: vec!["image".into(), "w".into()],
            output: vec![net.output_name.into()],
            name: "conv".into(),
            op_type: net.op_type.into(),
            domain: net.node_domain.into(),
            ..Default::default()
        }],
        initializer: vec![initializer],
        input: vec![value_info(
            "image",
            net.elem_type,
            vec![
                dim(net.fixed_batch, "batch"),
                dim(Some(net.channels), ""),
                dim(net.fixed_height, "height"),
                dim(None, "width"),
            ],
        )],
        output: vec![value_info(
            net.output_name,
            DataType::Float,
            vec![
                dim(None, "batch"),
                dim(Some(3), ""),
                dim(None, "height"),
                dim(None, "width"),
            ],
        )],
        ..Default::default()
    };
    ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: net.opset_domain.into(),
            version: 14,
        }],
        graph: Some(graph),
        ..Default::default()
    }
    .encode_to_vec()
}

// ------------------------------------------------------------------ tests

#[test]
fn the_bundled_model_registers_with_its_pinned_identity() {
    let bytes = nuclei_bytes();
    let mut registry = ModelRegistry::new();
    let info = registry.register_builtin_nuclei(&bytes).expect("registers");
    assert_eq!(info.id, BUILTIN_NUCLEI_ID);
    assert_eq!(
        info.digest,
        "a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0"
    );
    assert_eq!(info.identity, format!("nuclei@sha256:{}", info.digest));
    assert_eq!(info.capability.status, "supported");
    assert_eq!(info.capability.scientific_quality, "not_assessed");
    assert_eq!(info.capability.network.flows_output_index, 0);
    assert!(info.capability.network.nodes > 50);
    assert_eq!(registry.list().len(), 1);
    // Registering again is the same entry, not a second one.
    registry
        .register_builtin_nuclei(&bytes)
        .expect("idempotent");
    assert_eq!(registry.list().len(), 1);

    let mut other = bytes.clone();
    other[1000] ^= 1;
    let error = ModelRegistry::new()
        .register_builtin_nuclei(&other)
        .expect_err("a changed file is not nuclei");
    assert_eq!(error.kind, ErrorKind::DigestMismatch);
}

#[test]
fn a_user_registration_of_the_same_network_segments_exactly_like_the_legacy_path() {
    let bytes = nuclei_bytes();
    let mut registry = ModelRegistry::new();
    let manifest = manifest_for(
        "testlab/nuclei-copy",
        "Copy of nuclei",
        &bytes,
        "unused",
        NUCLEI_DEFAULTS,
    );
    let info = register(&mut registry, &manifest, &bytes).expect("registers");
    assert_eq!(info.id, "testlab/nuclei-copy");
    assert_eq!(info.provenance.source, "internal test model");

    let direct = CellposeOnnxModel::from_bytes(bytes);
    let details: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_dir().join("details.json")).unwrap())
            .unwrap();
    let mut checked = 0;
    for (name, probe) in details["probes"].as_object().unwrap() {
        let (shape, image) = npy::read_f32(&fixture_dir().join(format!("probe_{name}_image.npy")));
        let (rows, cols) = (shape[0], shape[1]);
        let diameter = probe["diameter"].as_f64().unwrap() as f32;
        let legacy = segment(
            &direct,
            &image,
            rows,
            cols,
            &CellposeConfig {
                diameter,
                ..CellposeConfig::default()
            },
        )
        .unwrap();
        let mut request = settings("testlab/nuclei-copy");
        request.diameter = Some(diameter);
        let result = registry
            .segment(&request, &image, None, rows, cols)
            .unwrap();
        assert_eq!(result.labels, legacy.labels, "{name}: labels");
        assert_eq!(result.object_count, legacy.object_count, "{name}: count");
        assert_eq!(result.effective.model_digest, info.digest);
        assert_eq!(result.effective.diameter, diameter);
        assert_eq!(result.effective.channels.secondary, "zero_filled");
        checked += 1;
    }
    assert!(checked >= 3);
}

#[test]
fn effective_settings_record_what_ran_and_overrides_win_over_the_manifest() {
    let bytes = nuclei_bytes();
    let mut registry = ModelRegistry::new();
    let manifest = manifest_for(
        "testlab/nuclei-copy",
        "Copy",
        &bytes,
        "unused",
        NUCLEI_DEFAULTS,
    );
    register(&mut registry, &manifest, &bytes).unwrap();
    let (shape, image) = npy::read_f32(&fixture_dir().join("probe_twin_blobs_image.npy"));

    let kept = registry
        .segment(
            &settings("testlab/nuclei-copy"),
            &image,
            None,
            shape[0],
            shape[1],
        )
        .unwrap()
        .effective;
    assert_eq!(
        (kept.diameter, kept.diam_mean, kept.niter),
        (17.0, 17.0, 200)
    );
    assert_eq!(kept.flow_threshold, Some(0.4));
    assert_eq!(kept.shape, [shape[0], shape[1]]);

    let request = SegmentSettings::from_json(
        r#"{"model": "testlab/nuclei-copy", "diameter": 34, "flow_threshold": null, "min_size": 30, "niter": 123}"#,
    )
    .unwrap();
    let changed = registry
        .segment(&request, &image, None, shape[0], shape[1])
        .unwrap()
        .effective;
    assert_eq!(
        (changed.diameter, changed.rescale, changed.niter),
        (34.0, 0.5, 123)
    );
    assert_eq!(changed.flow_threshold, None);
    assert_eq!(changed.min_size, 30);
}

#[test]
fn two_models_with_one_display_name_stay_apart_and_one_id_with_two_networks_needs_a_digest() {
    let (first, second) = (
        tiny_net(&Net::default()),
        tiny_net(&Net {
            seed: 3,
            ..Net::default()
        }),
    );
    assert_ne!(sha256_hex(&first), sha256_hex(&second));
    let defaults = r#""diam_mean": 30.0, "cellprob_threshold": 0.0, "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4"#;
    let mut registry = ModelRegistry::new();
    let a = register(
        &mut registry,
        &manifest_for("lab-a/ao", "AO model", &first, "unused", defaults),
        &first,
    )
    .unwrap();
    let b = register(
        &mut registry,
        &manifest_for("lab-b/ao", "AO model", &second, "unused", defaults),
        &second,
    )
    .unwrap();
    assert_eq!(a.display_name, b.display_name);
    assert_ne!(a.identity, b.identity);
    assert_eq!(registry.get("lab-a/ao", None).unwrap().digest, a.digest);

    // Changed weights under the same id: both are kept; an id alone is ambiguous.
    let c = register(
        &mut registry,
        &manifest_for("lab-a/ao", "AO model v2", &second, "unused", defaults),
        &second,
    )
    .unwrap();
    assert_ne!(c.digest, a.digest);
    assert_eq!(registry.list().len(), 3);
    assert_eq!(
        kind(registry.get("lab-a/ao", None)),
        ErrorKind::AmbiguousModel
    );
    assert_eq!(
        registry
            .get("lab-a/ao", Some(&c.digest))
            .unwrap()
            .display_name,
        "AO model v2"
    );
    assert_eq!(
        registry
            .get("lab-a/ao", Some(&format!("sha256:{}", a.digest)))
            .unwrap()
            .display_name,
        "AO model"
    );
    assert_eq!(
        kind(registry.get("lab-a/ao", Some(&"0".repeat(64)))),
        ErrorKind::UnknownModel
    );
    assert_eq!(
        kind(registry.get("lab-z/none", None)),
        ErrorKind::UnknownModel
    );

    // The same id and network with a different manifest is a conflict, never a silent replace.
    let altered = manifest_for("lab-a/ao", "Renamed", &first, "unused", defaults);
    assert_eq!(
        kind(register(&mut registry, &altered, &first)),
        ErrorKind::Conflict
    );
    // The identical registration is a no-op.
    let again = manifest_for("lab-b/ao", "AO model", &second, "unused", defaults);
    assert_eq!(
        register(&mut registry, &again, &second).unwrap().digest,
        b.digest
    );
    assert_eq!(registry.list().len(), 3);
}

#[test]
fn a_model_that_records_no_diameter_needs_one_from_the_caller() {
    let net = tiny_net(&Net::default());
    let defaults = r#""diam_mean": 30.0, "cellprob_threshold": 0.0, "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4"#;
    let mut registry = ModelRegistry::new();
    register(
        &mut registry,
        &manifest_for("lab/needs-diameter", "x", &net, "unused", defaults),
        &net,
    )
    .unwrap();
    let image = vec![0.5f32; 64 * 64];
    let error = registry
        .segment(&settings("lab/needs-diameter"), &image, None, 64, 64)
        .expect_err("no diameter");
    assert_eq!(error.kind, ErrorKind::InvalidParameter);
    assert!(error.message.contains("diameter"), "{error}");
    let mut with = settings("lab/needs-diameter");
    with.diameter = Some(30.0);
    let result = registry.segment(&with, &image, None, 64, 64).unwrap();
    // A constant image has no objects; that is a valid empty result, not an error.
    assert_eq!((result.object_count, result.labels.len()), (0, 64 * 64));
}

#[test]
fn structurally_wrong_networks_are_refused_with_the_reason() {
    let cases: Vec<(&str, Net, ErrorKind, &str)> = vec![
        (
            "custom operator domain",
            Net {
                node_domain: "com.example",
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "custom domain",
        ),
        (
            "custom operator set",
            Net {
                opset_domain: "com.example",
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "custom operator set",
        ),
        (
            "external weights",
            Net {
                external_weights: true,
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "external",
        ),
        (
            "three input channels",
            Net {
                channels: 3,
                ..Net::default()
            },
            ErrorKind::InvalidChannels,
            "channels",
        ),
        (
            "fixed batch",
            Net {
                fixed_batch: Some(1),
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "batch",
        ),
        (
            "fixed height",
            Net {
                fixed_height: Some(224),
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "height",
        ),
        (
            "integer input",
            Net {
                elem_type: DataType::Int64,
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "float32",
        ),
        (
            "wrong output name",
            Net {
                output_name: "probabilities",
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "flows",
        ),
        (
            "unknown operator",
            Net {
                op_type: "NoSuchOperator",
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "probe run failed",
        ),
        (
            "non-finite flows",
            Net {
                nan_weights: true,
                ..Net::default()
            },
            ErrorKind::UnsupportedArchitecture,
            "non-finite",
        ),
    ];
    for (label, net, expected, needle) in cases {
        let bytes = tiny_net(&net);
        let manifest = manifest_for("lab/bad", "bad", &bytes, "unused", NUCLEI_DEFAULTS);
        let mut registry = ModelRegistry::new();
        let error = register(&mut registry, &manifest, &bytes).expect_err(label);
        assert_eq!(error.kind, expected, "{label}: {error}");
        assert!(error.message.contains(needle), "{label}: {error}");
        assert!(
            registry.list().is_empty(),
            "{label}: nothing is registered on failure"
        );
    }
    // A readable model that is not ONNX at all.
    let junk = b"this is not an onnx file".to_vec();
    let manifest = manifest_for("lab/junk", "junk", &junk, "unused", NUCLEI_DEFAULTS);
    assert_eq!(
        kind(register(&mut ModelRegistry::new(), &manifest, &junk)),
        ErrorKind::UnsupportedArchitecture
    );
    // The good tiny network passes, so the cases above fail for their stated reason.
    let good = tiny_net(&Net::default());
    let manifest = manifest_for("lab/good", "good", &good, "unused", NUCLEI_DEFAULTS);
    let info = register(&mut ModelRegistry::new(), &manifest, &good).unwrap();
    assert_eq!(info.capability.network.probe_flows_shape, [2, 3, 32, 48]);
}

#[test]
fn artifacts_must_be_the_declared_bytes() {
    let good = tiny_net(&Net::default());
    let manifest = manifest_for("lab/a", "a", &good, "unused", NUCLEI_DEFAULTS);
    let mut registry = ModelRegistry::new();
    assert_eq!(
        kind(registry.register(&manifest, &[])),
        ErrorKind::MissingArtifact
    );
    assert_eq!(
        kind(registry.register(&manifest, &[("weights", good.as_slice())])),
        ErrorKind::InvalidManifest
    );
    let mut changed = good.clone();
    let last = changed.len() - 1;
    changed[last] ^= 1;
    let error = register(&mut registry, &manifest, &changed).expect_err("changed bytes");
    assert_eq!(error.kind, ErrorKind::DigestMismatch);
    assert!(
        error.message.contains("No other model is substituted"),
        "{error}"
    );
    let shorter = &good[..good.len() - 1];
    assert_eq!(
        kind(register(&mut registry, &manifest, shorter)),
        ErrorKind::DigestMismatch
    );
    assert!(registry.list().is_empty());
}

#[test]
fn resource_limits_stop_work_before_it_starts() {
    let good = tiny_net(&Net::default());
    let manifest = manifest_for("lab/a", "a", &good, "unused", NUCLEI_DEFAULTS);
    let mut small = ModelRegistry::with_limits(ModelLimits {
        max_artifact_bytes: 100,
        ..ModelLimits::default()
    });
    assert_eq!(
        kind(register(&mut small, &manifest, &good)),
        ErrorKind::ResourceLimit
    );

    let mut tiny_manifest = ModelRegistry::with_limits(ModelLimits {
        max_manifest_bytes: 50,
        ..ModelLimits::default()
    });
    assert_eq!(
        kind(register(&mut tiny_manifest, &manifest, &good)),
        ErrorKind::ResourceLimit
    );

    let mut graph_limit = ModelRegistry::with_limits(ModelLimits {
        max_graph_nodes: 0,
        ..ModelLimits::default()
    });
    assert_eq!(
        kind(register(&mut graph_limit, &manifest, &good)),
        ErrorKind::ResourceLimit
    );

    let mut one = ModelRegistry::with_limits(ModelLimits {
        max_models: 1,
        max_pixels: 100,
        ..ModelLimits::default()
    });
    register(&mut one, &manifest, &good).unwrap();
    let other = tiny_net(&Net {
        seed: 5,
        ..Net::default()
    });
    let second = manifest_for("lab/b", "b", &other, "unused", NUCLEI_DEFAULTS);
    assert_eq!(
        kind(register(&mut one, &second, &other)),
        ErrorKind::ResourceLimit
    );
    let mut request = settings("lab/a");
    request.diameter = Some(17.0);
    let big = vec![0.0f32; 11 * 10];
    assert_eq!(
        kind(one.segment(&request, &big, None, 11, 10)),
        ErrorKind::ResourceLimit
    );
}

#[test]
fn bad_requests_are_named_and_never_become_an_empty_result() {
    let bytes = nuclei_bytes();
    let mut registry = ModelRegistry::new();
    registry.register_builtin_nuclei(&bytes).unwrap();
    let image = vec![0.25f32; 32 * 32];
    let run = |request: &SegmentSettings, image: &[f32], second: Option<&[f32]>, rows, cols| {
        registry.segment(request, image, second, rows, cols)
    };
    let base = settings("nuclei");

    assert_eq!(
        kind(run(&settings("nope"), &image, None, 32, 32)),
        ErrorKind::UnknownModel
    );
    let cells = SegmentSettings {
        target: Some("cells".into()),
        ..base.clone()
    };
    assert_eq!(
        kind(run(&cells, &image, None, 32, 32)),
        ErrorKind::UnsupportedOption
    );
    let nuclei = SegmentSettings {
        target: Some("nuclei".into()),
        ..base.clone()
    };
    assert!(run(&nuclei, &image, None, 32, 32).is_ok());
    assert_eq!(
        kind(run(&base, &image, Some(&image), 32, 32)),
        ErrorKind::InvalidChannels
    );

    for (label, request) in [
        (
            "zero diameter",
            SegmentSettings {
                diameter: Some(0.0),
                ..base.clone()
            },
        ),
        (
            "negative diameter",
            SegmentSettings {
                diameter: Some(-3.0),
                ..base.clone()
            },
        ),
        (
            "nan diameter",
            SegmentSettings {
                diameter: Some(f32::NAN),
                ..base.clone()
            },
        ),
        (
            "huge cellprob",
            SegmentSettings {
                cellprob_threshold: Some(1e6),
                ..base.clone()
            },
        ),
        (
            "negative flow",
            SegmentSettings {
                flow_threshold: Some(Some(-1.0)),
                ..base.clone()
            },
        ),
        (
            "zero fraction",
            SegmentSettings {
                max_size_fraction: Some(0.0),
                ..base.clone()
            },
        ),
        (
            "zero niter",
            SegmentSettings {
                niter: Some(0),
                ..base.clone()
            },
        ),
        (
            "min_size above the image",
            SegmentSettings {
                min_size: Some(5000),
                ..base.clone()
            },
        ),
    ] {
        assert_eq!(
            kind(run(&request, &image, None, 32, 32)),
            ErrorKind::InvalidParameter,
            "{label}"
        );
    }

    let mut with_nan = image.clone();
    with_nan[7] = f32::NAN;
    assert_eq!(
        kind(run(&base, &with_nan, None, 32, 32)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(run(&base, &image[..100], None, 32, 32)),
        ErrorKind::InvalidInput
    );
    assert_eq!(kind(run(&base, &[], None, 0, 32)), ErrorKind::InvalidInput);
}

#[test]
fn a_second_plane_follows_the_manifest_and_matches_the_direct_runner() {
    let bytes = nuclei_bytes();
    let (shape, dna) = npy::read_f32(&fixture_dir().join("probe_bdbc007_dna_image.npy"));
    let (rows, cols) = (shape[0], shape[1]);
    // A second plane with its own structure: a darker copy shifted by 3 pixels.
    let anchor: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            dna[r * cols + (c + 3).min(cols - 1)] * 0.5 + 0.1 * (r as f32 / rows as f32)
        })
        .collect();
    let mut registry = ModelRegistry::new();
    for (id, mode) in [("lab/optional", "optional"), ("lab/required", "required")] {
        let manifest = manifest_for(id, id, &bytes, mode, NUCLEI_DEFAULTS);
        register(&mut registry, &manifest, &bytes).unwrap();
    }
    // Required without a plane, and unused with one, are both refused.
    assert_eq!(
        kind(registry.segment(&settings("lab/required"), &dna, None, rows, cols)),
        ErrorKind::InvalidChannels
    );

    let direct = CellposeOnnxModel::from_bytes(bytes);
    let expected = segment_planes(
        &direct,
        &dna,
        Some(&anchor),
        rows,
        cols,
        &CellposeConfig::default(),
    )
    .unwrap();
    let single =
        segment_planes(&direct, &dna, None, rows, cols, &CellposeConfig::default()).unwrap();
    for id in ["lab/optional", "lab/required"] {
        let result = registry
            .segment(&settings(id), &dna, Some(&anchor), rows, cols)
            .unwrap();
        assert_eq!(result.labels, expected.labels, "{id}");
        assert_eq!(result.effective.channels.secondary, "image");
    }
    // An optional anchor left out is zero-filled and equals the single-plane run.
    let without = registry
        .segment(&settings("lab/optional"), &dna, None, rows, cols)
        .unwrap();
    assert_eq!(without.labels, single.labels);
    assert_eq!(without.effective.channels.secondary, "zero_filled");
    assert_ne!(
        expected.labels, single.labels,
        "the second plane must change the result, or this test proves nothing"
    );
    // A wrong-size or non-finite second plane is refused.
    assert_eq!(
        kind(registry.segment(
            &settings("lab/optional"),
            &dna,
            Some(&anchor[1..]),
            rows,
            cols
        )),
        ErrorKind::InvalidInput
    );
    let mut bad = anchor.clone();
    bad[0] = f32::INFINITY;
    assert_eq!(
        kind(registry.segment(&settings("lab/optional"), &dna, Some(&bad), rows, cols)),
        ErrorKind::InvalidInput
    );
}

#[test]
fn reference_checks_report_agreement_not_correctness() {
    let bytes = nuclei_bytes();
    let mut registry = ModelRegistry::new();
    registry.register_builtin_nuclei(&bytes).unwrap();
    let (shape, image) = npy::read_f32(&fixture_dir().join("probe_twin_blobs_image.npy"));
    let (rows, cols) = (shape[0], shape[1]);
    let (_, oracle) = npy::read_u16(&fixture_dir().join("probe_twin_blobs_oracle_masks.npy"));
    let expected = oracle;
    let report = registry
        .check_reference(&settings("nuclei"), &image, None, rows, cols, &expected)
        .unwrap();
    assert!(report.exact && report.mismatched_pixels == 0);
    assert_eq!(report.objects_result, report.objects_expected);
    let mut wrong = expected.clone();
    for value in wrong.iter_mut().take(rows * cols / 2) {
        *value = 0;
    }
    let report = registry
        .check_reference(&settings("nuclei"), &image, None, rows, cols, &wrong)
        .unwrap();
    assert!(!report.exact && report.foreground_iou < 1.0);
    assert_eq!(
        kind(registry.check_reference(&settings("nuclei"), &image, None, rows, cols, &wrong[1..])),
        ErrorKind::InvalidInput
    );
}

#[test]
fn error_text_starts_with_a_stable_code() {
    let error = ModelRegistry::new()
        .register("{}", &[])
        .expect_err("empty manifest");
    assert!(
        error.to_string().starts_with("[invalid_manifest] "),
        "{error}"
    );
    for (kind, code) in [
        (ErrorKind::ReservedId, "reserved_id"),
        (ErrorKind::DigestMismatch, "digest_mismatch"),
        (
            ErrorKind::UnsupportedArchitecture,
            "unsupported_architecture",
        ),
        (ErrorKind::ResourceLimit, "resource_limit"),
    ] {
        assert_eq!(kind.code(), code);
    }
}

// ------------------------------------------------- real Cellpose, two planes

/// Compare labels with a real Cellpose mask under the same stage-aware rule as
/// `cellpose_parity.rs`: exact unless the oracle's flow check removed masks,
/// where one borderline mask may flip with runtime noise.
fn assert_matches_oracle(
    name: &str,
    labels: &[u32],
    oracle: &[u32],
    stages: &serde_json::Value,
    expected_labels: u64,
) {
    let mismatched = labels.iter().zip(oracle).filter(|(a, b)| a != b).count();
    let removed =
        stages["preflowqc"].as_i64().unwrap_or(0) - stages["postremove"].as_i64().unwrap_or(0);
    if removed == 0 {
        assert_eq!(
            mismatched, 0,
            "{name}: labels must match the oracle exactly"
        );
        assert_eq!(
            u64::from(labels.iter().copied().max().unwrap_or(0)),
            expected_labels,
            "{name}: count"
        );
    } else {
        let count = i64::from(labels.iter().copied().max().unwrap_or(0));
        assert!(
            (count - expected_labels as i64).abs() <= 1,
            "{name}: object count {count} vs {expected_labels}"
        );
        assert!(
            mismatched <= labels.len() / 20,
            "{name}: {mismatched} mismatched pixels"
        );
    }
}

#[test]
fn a_second_plane_reaches_the_network_as_real_cellpose_feeds_it() {
    // `nuclei` run with a real second plane (channels [1, 2]); see
    // scripts/cellpose/export_model.py for why this checks plumbing, not quality.
    let dir = fixture_dir().join("two_plane");
    let details: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("details.json")).unwrap()).unwrap();
    let bytes = nuclei_bytes();
    let mut registry = ModelRegistry::new();
    let manifest = manifest_for(
        "testlab/nuclei-optional",
        "nuclei, optional anchor",
        &bytes,
        "optional",
        NUCLEI_DEFAULTS,
    );
    register(&mut registry, &manifest, &bytes).unwrap();
    let mut checked = 0;
    for (name, case) in details["cases"].as_object().unwrap() {
        let (shape, primary) = npy::read_f32(&dir.join(format!("case_{name}_primary.npy")));
        let (_, secondary) = npy::read_f32(&dir.join(format!("case_{name}_secondary.npy")));
        let (_, oracle) = npy::read_u16(&dir.join(format!("case_{name}_oracle_masks.npy")));
        let mut request = settings("testlab/nuclei-optional");
        request.diameter = Some(case["diameter"].as_f64().unwrap() as f32);
        let result = registry
            .segment(&request, &primary, Some(&secondary), shape[0], shape[1])
            .unwrap();
        assert_matches_oracle(
            name,
            &result.labels,
            &oracle,
            &case["stages"],
            case["oracle_labels"].as_u64().unwrap(),
        );
        // Without the second plane the answer is different, so the plane is not being ignored.
        let alone = registry
            .segment(&request, &primary, None, shape[0], shape[1])
            .unwrap();
        assert_ne!(
            alone.labels, result.labels,
            "{name}: the second plane must matter"
        );
        checked += 1;
    }
    assert_eq!(checked, 2);
}

/// A model this build has never seen, exported with `export_model.py`. Set
/// `CELLPOSE_BYOM_DIR` to a folder holding its `model.json` and `model.onnx`
/// (the fixtures here come from the official `cyto3` weights). Without it the
/// test says so and returns; `CELLPOSE_REQUIRE_BYOM=1` makes that a failure.
#[test]
fn a_model_the_build_never_saw_reproduces_real_cellpose() {
    let Some(folder) = std::env::var_os("CELLPOSE_BYOM_DIR") else {
        assert!(
            std::env::var_os("CELLPOSE_REQUIRE_BYOM").is_none(),
            "CELLPOSE_REQUIRE_BYOM is set but CELLPOSE_BYOM_DIR is not"
        );
        eprintln!("skipped: set CELLPOSE_BYOM_DIR to an exported model folder to run this test");
        return;
    };
    let folder = PathBuf::from(folder);
    let manifest = std::fs::read_to_string(folder.join("model.json")).expect("model.json");
    let declared: serde_json::Value = serde_json::from_str(&manifest).unwrap();
    let file = declared["artifacts"]["network"]["file"].as_str().unwrap();
    let network = std::fs::read(folder.join(file)).expect("the network named by the manifest");

    let mut registry = ModelRegistry::new();
    assert!(
        registry.list().is_empty(),
        "nothing is registered at build time"
    );
    let info = register(&mut registry, &manifest, &network).expect("registers");
    assert_eq!(info.target, "cells");
    assert_eq!(registry.list().len(), 1);

    let dir = fixture_dir().join("byom_cyto3");
    let details: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("details.json")).unwrap()).unwrap();
    assert_eq!(
        declared["id"], details["manifest"]["id"],
        "the folder holds the model the fixtures were made with"
    );
    let mut checked = 0;
    for (name, case) in details["cases"].as_object().unwrap() {
        let (shape, primary) = npy::read_f32(&dir.join(format!("case_{name}_primary.npy")));
        let secondary = case["has_secondary"]
            .as_bool()
            .unwrap()
            .then(|| npy::read_f32(&dir.join(format!("case_{name}_secondary.npy"))).1);
        let (_, oracle) = npy::read_u16(&dir.join(format!("case_{name}_oracle_masks.npy")));
        let mut request = settings(&info.id);
        request.digest = Some(info.digest.clone());
        request.diameter = Some(case["diameter"].as_f64().unwrap() as f32);
        let result = registry
            .segment(&request, &primary, secondary.as_deref(), shape[0], shape[1])
            .unwrap();
        assert_eq!(result.effective.model_digest, info.digest);
        assert_matches_oracle(
            name,
            &result.labels,
            &oracle,
            &case["stages"],
            case["oracle_labels"].as_u64().unwrap(),
        );
        checked += 1;
    }
    assert_eq!(checked, 2);
}

// ----------------------------------------------- shared across the runtimes

/// `fixtures/models/registry_cases.json`: refusals whose codes were written by
/// hand. Python and WebAssembly replay the same file and must give the same code.
#[test]
fn the_shared_cases_give_the_same_codes_as_python_and_webassembly() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/models/registry_cases.json")).unwrap();
    let network = nuclei_bytes();
    let register_cases = cases["register"].as_array().unwrap();
    assert!(register_cases.len() >= 25);
    for case in register_cases {
        let name = case["name"].as_str().unwrap();
        let mut changed = network.clone();
        changed[1000] ^= 1;
        let artifacts: Vec<(&str, &[u8])> = match case["artifact"].as_str().unwrap() {
            "good" => vec![("network", network.as_slice())],
            "none" => vec![],
            "extra" => vec![
                ("network", network.as_slice()),
                ("weights", b"x".as_slice()),
            ],
            "changed" => vec![("network", changed.as_slice())],
            other => panic!("{name}: unknown artifact mode {other}"),
        };
        let mut registry = ModelRegistry::new();
        let error = registry
            .register(case["manifest"].as_str().unwrap(), &artifacts)
            .expect_err(name);
        assert_eq!(
            error.kind.code(),
            case["code"].as_str().unwrap(),
            "{name}: {error}"
        );
        assert!(registry.list().is_empty(), "{name}");
    }

    let mut registry = ModelRegistry::new();
    registry.register_builtin_nuclei(&network).unwrap();
    let segment_cases = cases["segment"].as_array().unwrap();
    for case in segment_cases {
        let name = case["name"].as_str().unwrap();
        let image = &case["image"];
        let rows = image["rows"].as_u64().unwrap() as usize;
        let cols = image["cols"].as_u64().unwrap() as usize;
        let delta = image["length_delta"].as_i64().unwrap_or(0);
        let length = (rows * cols) as i64 + delta;
        let fill = if image["fill"] == "nan" {
            f32::NAN
        } else {
            0.25
        };
        let primary = vec![fill; length as usize];
        let second = vec![0.5f32; length as usize];
        let secondary = image["secondary"]
            .as_bool()
            .unwrap_or(false)
            .then_some(second.as_slice());
        let error = match SegmentSettings::from_json(&case["settings"].to_string()) {
            Ok(settings) => registry
                .segment(&settings, &primary, secondary, rows, cols)
                .expect_err(name),
            Err(error) => error,
        };
        assert_eq!(
            error.kind.code(),
            case["code"].as_str().unwrap(),
            "{name}: {error}"
        );
    }
}

// ---- conversion record (spec section 4: tool, version, opset, source hash)

fn with_conversion(conversion: &str) -> String {
    let bytes = nuclei_bytes();
    let manifest = manifest_for(
        "lab/converted",
        "Converted",
        &bytes,
        "unused",
        NUCLEI_DEFAULTS,
    );
    let marker = "\"artifacts\":";
    assert!(manifest.contains(marker));
    manifest.replacen(
        marker,
        &format!("\"conversion\": {conversion},\n  {marker}"),
        1,
    )
}

fn opset_of_bundled_network() -> i64 {
    let mut registry = ModelRegistry::new();
    let bytes = nuclei_bytes();
    registry
        .register_builtin_nuclei(&bytes)
        .unwrap()
        .capability
        .network
        .opset
}

#[test]
fn a_conversion_record_is_accepted_when_the_opset_matches_the_graph() {
    let opset = opset_of_bundled_network();
    let conversion = format!(
        r#"{{"tool": "torch.onnx.export", "tool_version": "2.8.0", "onnx_opset": {opset},
            "source_sha256": "{}", "environment": {{"cellpose": "3.1.1.1"}}}}"#,
        "a".repeat(64)
    );
    let mut registry = ModelRegistry::new();
    let info = registry
        .register(
            &with_conversion(&conversion),
            &[("network", nuclei_bytes().as_slice())],
        )
        .unwrap();
    assert_eq!(info.capability.network.opset, opset);
}

#[test]
fn a_conversion_record_that_disagrees_with_the_graph_is_refused() {
    let wrong = opset_of_bundled_network() + 1;
    let conversion = format!(r#"{{"tool": "torch.onnx.export", "onnx_opset": {wrong}}}"#);
    let mut registry = ModelRegistry::new();
    let error = registry
        .register(
            &with_conversion(&conversion),
            &[("network", nuclei_bytes().as_slice())],
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidManifest);
    assert!(
        error.message.contains("conversion.onnx_opset"),
        "{}",
        error.message
    );
}

#[test]
fn malformed_conversion_records_are_refused() {
    let opset = opset_of_bundled_network();
    let cases = [
        (
            format!(r#"{{"tool": "x", "onnx_opset": {opset}, "source_sha256": "ABC"}}"#),
            "source_sha256",
        ),
        (
            r#"{"tool": "x", "onnx_opset": 0}"#.to_string(),
            "onnx_opset",
        ),
        (
            r#"{"tool": "x", "onnx_opset": 101}"#.to_string(),
            "onnx_opset",
        ),
        (
            format!(r#"{{"tool": "", "onnx_opset": {opset}}}"#),
            "conversion.tool",
        ),
        (
            format!(r#"{{"tool": "x", "onnx_opset": {opset}, "surprise": 1}}"#),
            "surprise",
        ),
    ];
    for (conversion, needle) in cases {
        let mut registry = ModelRegistry::new();
        let error = registry
            .register(
                &with_conversion(&conversion),
                &[("network", nuclei_bytes().as_slice())],
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidManifest, "{conversion}");
        assert!(
            error.message.contains(needle),
            "{conversion}: {}",
            error.message
        );
    }
}
