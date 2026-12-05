//! Exact-label parity for the shared-Rust pretrained AutoSegment adapters
//! (`autosegment::pretrained`) against the real Python pipelines.
//!
//! The fixtures in `pretrained_fixtures/` are the `.nuclei` labels that
//! `StarDistPipeline`, `InstanSegPipeline`, `CellposePipeline` and
//! `SplineDistPipeline` return for crops of
//! `reference/vendor/s_biad1323/dapi_level1_crop.npy`; regenerate them with
//! `pretrained_fixtures/generate_pretrained_labels.py`. Each model's cases
//! only run when its Cargo feature is on.
//!
//! The adapter module is compiled straight from its source file so this
//! test does not depend on how `autosegment` wires it in; the small
//! `segmentation` shim stands in for the crate's own module path.

#![allow(dead_code)]

#[allow(unused_imports)]
mod segmentation {
    pub use cp_anywhere::segmentation::*;
}
#[path = "support/npy.rs"]
mod npy;
#[path = "../src/autosegment/pretrained.rs"]
mod pretrained;

use pretrained::{run_nuclei, PretrainedModels, PretrainedName};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn read_bytes(path: &str) -> Vec<u8> {
    std::fs::read(repo(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The raw fixture crop, as the float64 values the adapters take.
fn image() -> (usize, usize, Vec<f64>) {
    let npy = npy::read(&repo("reference/vendor/s_biad1323/dapi_level1_crop.npy"));
    assert_eq!(npy.descr, "<u2");
    assert_eq!(npy.shape.len(), 2);
    let values = npy
        .data
        .chunks_exact(2)
        .map(|c| f64::from(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    (npy.shape[0], npy.shape[1], values)
}

fn crop(
    (rows, cols, pixels): &(usize, usize, Vec<f64>),
    row0: usize,
    row1: usize,
    col0: usize,
    col1: usize,
) -> (usize, usize, Vec<f64>) {
    assert!(row1 <= *rows && col1 <= *cols);
    let mut out = Vec::new();
    for r in row0..row1 {
        out.extend_from_slice(&pixels[r * cols + col0..r * cols + col1]);
    }
    (row1 - row0, col1 - col0, out)
}

fn expected(name: &str, rows: usize, cols: usize) -> Vec<u32> {
    let path = format!("crates/cp_anywhere/tests/pretrained_fixtures/{name}.npy");
    let npy = npy::read(&repo(&path));
    assert_eq!(npy.shape, [rows, cols], "{path}");
    match npy.descr.as_str() {
        "|u1" => npy.data.iter().map(|&v| u32::from(v)).collect(),
        "<u2" => npy
            .data
            .chunks_exact(2)
            .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        other => panic!("{path}: unexpected dtype {other}"),
    }
}

struct Bytes {
    stardist: Vec<u8>,
    instanseg_fcn: Vec<u8>,
    instanseg_classifier: Vec<u8>,
    cellpose: Vec<u8>,
    splinedist: Vec<u8>,
    splinedist_phi: Vec<u8>,
}

impl Bytes {
    fn load() -> Self {
        let data = "src/cp_anywhere/data";
        Self {
            stardist: read_bytes(&format!("{data}/stardist/2D_versatile_fluo.onnx")),
            instanseg_fcn: read_bytes(&format!("{data}/instanseg/instanseg_fcn.onnx")),
            instanseg_classifier: read_bytes(&format!(
                "{data}/instanseg/instanseg_pixel_classifier.onnx"
            )),
            cellpose: read_bytes(&format!("{data}/cellpose/nucleitorch_0.onnx")),
            splinedist: read_bytes(&format!("{data}/splinedist/splinedist.onnx")),
            splinedist_phi: read_bytes(&format!("{data}/splinedist/phi_basis.npy")),
        }
    }

    fn models(&self) -> PretrainedModels<'_> {
        PretrainedModels {
            stardist: Some(&self.stardist),
            instanseg_fcn: Some(&self.instanseg_fcn),
            instanseg_classifier: Some(&self.instanseg_classifier),
            cellpose: Some(&self.cellpose),
            splinedist: Some(&self.splinedist),
            splinedist_phi: Some(&self.splinedist_phi),
        }
    }
}

fn assert_parity(
    name: PretrainedName,
    fixture: &str,
    params: &BTreeMap<String, f64>,
    bytes: &Bytes,
) {
    let full = image();
    let cases = [
        ("full", crop(&full, 0, full.0, 0, full.1)),
        ("odd", crop(&full, 11, 300, 5, 333)),
    ];
    for (case, (rows, cols, pixels)) in cases {
        let got = run_nuclei(name, &bytes.models(), &pixels, rows, cols, params)
            .unwrap_or_else(|e| panic!("{name} {case}: {e}"));
        let want = expected(&format!("{fixture}_{case}"), rows, cols);
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        if EXACT_LABEL_NUMBERS {
            assert_eq!(
                differing,
                0,
                "{name} {case}: {differing} of {} labels differ from Python\n{}",
                want.len(),
                object_report(&got, &want)
            );
        } else {
            // Objects are numbered by ranking their scores, so a rounding
            // difference on another CPU can swap two nearly equal objects.
            // The segmentation itself must still be the same.
            assert!(
                same_objects(&got, &want),
                "{name} {case}: the objects differ from Python, not only their numbers\n{}",
                object_report(&got, &want)
            );
        }
        assert!(got.iter().any(|&v| v != 0), "{name} {case}: no objects");
    }
}

/// The fixtures were made on Apple silicon. Only there are label numbers
/// compared exactly; see `assert_parity`.
const EXACT_LABEL_NUMBERS: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

/// Whether two label images have the same objects, ignoring which number each
/// object carries: the background matches, and each label in one maps to
/// exactly one label in the other.
fn same_objects(got: &[u32], want: &[u32]) -> bool {
    let mut forward = BTreeMap::new();
    let mut backward = BTreeMap::new();
    got.iter().zip(want).all(|(&g, &w)| {
        (g == 0) == (w == 0)
            && (g == 0
                || (*forward.entry(g).or_insert(w) == w && *backward.entry(w).or_insert(g) == g))
    })
}

/// Which objects differ: `label: pixels in Python, pixels here, shared pixels`.
fn object_report(got: &[u32], want: &[u32]) -> String {
    let mut stats: BTreeMap<u32, [usize; 3]> = BTreeMap::new();
    for (&g, &w) in got.iter().zip(want) {
        if w != 0 {
            stats.entry(w).or_default()[0] += 1;
        }
        if g != 0 {
            stats.entry(g).or_default()[1] += 1;
        }
        if g != 0 && g == w {
            stats.entry(g).or_default()[2] += 1;
        }
    }
    let objects = |labels: &[u32]| {
        labels
            .iter()
            .filter(|&&v| v != 0)
            .collect::<BTreeSet<_>>()
            .len()
    };
    let mut lines = vec![format!(
        "objects: {} in Python, {} here",
        objects(want),
        objects(got)
    )];
    lines.extend(
        stats
            .iter()
            .filter(|(_, [w, g, shared])| w != g || g != shared)
            .take(12)
            .map(|(label, [w, g, shared])| format!("  {label}: {w} / {g} / {shared}")),
    );
    lines.join("\n")
}

fn no_params() -> BTreeMap<String, f64> {
    BTreeMap::new()
}

#[test]
#[cfg(feature = "stardist-model")]
fn stardist_matches_python_labels() {
    let bytes = Bytes::load();
    assert_parity(PretrainedName::StarDist, "stardist", &no_params(), &bytes);
}

#[test]
#[cfg(feature = "stardist-model")]
fn stardist_tuned_thresholds_match_python_labels() {
    let bytes = Bytes::load();
    let params = BTreeMap::from([
        ("prob_thresh".to_string(), 0.6),
        ("nms_thresh".to_string(), 0.2),
    ]);
    assert_parity(PretrainedName::StarDist, "stardist_tuned", &params, &bytes);
}

#[test]
#[cfg(feature = "instanseg-model")]
fn instanseg_matches_python_labels() {
    let bytes = Bytes::load();
    assert_parity(PretrainedName::InstanSeg, "instanseg", &no_params(), &bytes);
}

#[test]
#[cfg(feature = "cellpose-model")]
fn cellpose_matches_python_labels() {
    let bytes = Bytes::load();
    assert_parity(PretrainedName::Cellpose, "cellpose", &no_params(), &bytes);
}

#[test]
#[cfg(feature = "splinedist-model")]
fn splinedist_matches_python_labels() {
    let bytes = Bytes::load();
    assert_parity(
        PretrainedName::SplineDist,
        "splinedist",
        &no_params(),
        &bytes,
    );
}

/// Every shipped file hashes to its Python pin, whichever features are on.
#[test]
fn shipped_model_files_match_the_pins() {
    let bytes = Bytes::load();
    for name in PretrainedName::ALL {
        bytes
            .models()
            .verify(name)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
#[cfg(feature = "stardist-model")]
fn corrupted_model_bytes_are_rejected_before_inference() {
    let mut bytes = Bytes::load();
    bytes.stardist[1000] ^= 1;
    let (rows, cols, pixels) = crop(&image(), 0, 32, 0, 32);
    let err = run_nuclei(
        PretrainedName::StarDist,
        &bytes.models(),
        &pixels,
        rows,
        cols,
        &no_params(),
    )
    .unwrap_err();
    assert!(err.contains("checksum mismatch"), "{err}");
}

#[test]
#[cfg(feature = "cellpose-model")]
fn frozen_models_reject_parameters() {
    let bytes = Bytes::load();
    let (rows, cols, pixels) = crop(&image(), 0, 32, 0, 32);
    let params = BTreeMap::from([("flow_threshold".to_string(), 0.4)]);
    let err = run_nuclei(
        PretrainedName::Cellpose,
        &bytes.models(),
        &pixels,
        rows,
        cols,
        &params,
    )
    .unwrap_err();
    assert!(
        err.contains("flow_threshold") && err.contains("frozen"),
        "{err}"
    );
}

#[test]
fn same_objects_ignores_numbering_but_not_shape() {
    assert!(same_objects(&[0, 1, 1, 2], &[0, 2, 2, 1]));
    assert!(!same_objects(&[0, 1, 1, 2], &[0, 2, 1, 1]));
    assert!(!same_objects(&[0, 1, 1, 2], &[0, 2, 2, 0]));
    assert!(!same_objects(&[1, 1, 2, 2], &[1, 1, 1, 1]));
}
