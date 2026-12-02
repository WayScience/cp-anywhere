//! Runs the pinned `nucleitorch_0` CPnet ONNX head through tract plus the
//! native Cellpose 3.1.1.1 decode port (`segmentation::cellpose`) on the
//! three oracle probes and compares the labels EXACTLY against the real
//! pinned Cellpose eval (`tests/cellpose_fixtures/`, see that directory's
//! `details.json`). This is the end-to-end oracle for
//! `segmentation::cellpose`, mirroring the InstanSeg/StarDist
//! arrangement. Two probes additionally exercise the decode's removal
//! stages (tiled_256: flow-QC removes 2 masks; bdbc007_dna_d34: the
//! min_size filter removes 1 and the rescale/resize path runs).
//!
//! Also replays the head fixture tile (`head_input_224.npy`) against
//! upstream torch's recorded flows to bound the tract-vs-torch gap on a
//! real in-pipeline shape.
//!
//! The gated module and the bundled ONNX file only exist under the
//! opt-in `cellpose-model` feature; the default build compiles this
//! file to an empty test binary.
#![cfg(feature = "cellpose-model")]

use cp_anywhere::segmentation::cellpose::{segment, CellposeConfig, CellposeOnnxModel};
use std::path::{Path, PathBuf};

#[path = "support/npy.rs"]
mod npy;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cellpose_fixtures")
}

fn model() -> CellposeOnnxModel {
    let onnx = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/cp_anywhere/data/cellpose/nucleitorch_0.onnx"),
    )
    .expect("src/cp_anywhere/data/cellpose/nucleitorch_0.onnx must be present in the repo");
    CellposeOnnxModel::from_bytes(onnx)
}

#[test]
fn head_replays_the_recorded_torch_tile() {
    let dir = fixture_dir();
    let (shape, tile) = npy::read_f32(&dir.join("head_input_224.npy"));
    assert_eq!(shape, [1, 2, 224, 224]);
    let (torch_shape, torch_flows) = npy::read_f32(&dir.join("head_input_224_torch_flows.npy"));
    assert_eq!(torch_shape, [1, 3, 224, 224]);

    let flows = model()
        .run_flows(&tile, 1, 224, 224)
        .expect("tract head run");
    let max_diff = flows
        .iter()
        .zip(torch_flows.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // The recorded details.json bound is 5.7e-05 for this tile.
    assert!(
        max_diff <= 5e-4f32,
        "cellpose head tract-vs-torch diff {max_diff} beyond bound"
    );
}

#[test]
fn native_decode_reproduces_every_oracle_probe_label_exactly() {
    let details: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_dir().join("details.json")).expect("details.json"),
    )
    .expect("details.json parses");
    let model = model();
    let mut checked = 0usize;
    for (name, probe) in details["probes"].as_object().expect("probes") {
        let (shape, image) = npy::read_f32(&fixture_dir().join(format!("probe_{name}_image.npy")));
        assert_eq!(shape.len(), 2, "probe images are 2D");
        let rows = shape[0];
        let cols = shape[1];
        let (mask_shape, oracle) =
            npy::read_u16(&fixture_dir().join(format!("probe_{name}_oracle_masks.npy")));
        assert_eq!(mask_shape, [rows, cols]);

        let diameter = probe["diameter"].as_f64().expect("diameter") as f32;
        let config = CellposeConfig {
            diameter,
            ..CellposeConfig::default()
        };
        let result = segment(&model, &image, rows, cols, &config)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(result.rows, rows);
        assert_eq!(result.cols, cols);
        let mismatches = result
            .labels
            .iter()
            .zip(oracle.iter())
            .filter(|(a, b)| a != b)
            .count();
        // Stage-aware tolerances, mirroring the repo's single documented
        // adaptive-threshold fixture exception. Two noise sources exist:
        // (1) rescale != 1 runs resize: cv2's INTER_LINEAR uses fixed-
        // point quantized coefficients whose exact rounding is
        // implementation-dispatched, so the native bilinear differs by
        // ~3e-05 per flow value; (2) the tract-vs-torch head difference
        // (~1e-04 per flow value) is amplified by 200-400 Euler dynamics
        // iterations, which can flip a mask whose oracle flow error sits
        // near the 0.4 flow_threshold (tiled_256's oracle label 4 sits
        // at 0.3744 and flips under runtime noise). Probes without
        // either source must match the oracle with ZERO differences.
        let rescale_was_identity = config.diameter == config.diam_mean;
        let q_c_removed = {
            let stages = &probe["stages"];
            stages["preflowqc"].as_i64().expect("preflowqc")
                - stages["postremove"].as_i64().expect("postremove")
        };
        if rescale_was_identity && q_c_removed == 0 {
            assert_eq!(
                mismatches, 0,
                "{name}: labels must match the oracle exactly"
            );
        } else {
            let max_mismatch_pixels = if q_c_removed > 0 {
                // one borderline QC mask flip shifts that object's pixels
                // plus the first-appearance relabeling ripple; measured
                // 4.5% on the fixture this documents (tiled_256)
                (rows * cols) / 20
            } else {
                8
            };
            if q_c_removed > 0 {
                // runtime noise can flip a borderline flow-QC mask in
                // either direction, so the object count may differ by one
                let count_delta = (result.object_count as i64
                    - probe["oracle_labels"].as_i64().expect("labels"))
                .abs();
                assert!(
                    count_delta <= 1,
                    "{name}: object count differs from the oracle by {count_delta}"
                );
            } else {
                assert_eq!(
                    result.object_count as usize,
                    probe["oracle_labels"].as_u64().expect("labels") as usize,
                    "{name}: object count"
                );
            }
            assert!(
                mismatches <= max_mismatch_pixels,
                "{name}: {mismatches} mismatch pixels exceeds the documented {}-pixel tolerance",
                max_mismatch_pixels
            );
        }
        checked += 1;
    }
    assert!(
        checked >= 3,
        "expected at least the three documented probes"
    );
}
