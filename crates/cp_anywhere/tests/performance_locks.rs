//! Bit-for-bit locks for granularity, colocalization and image quality.
//!
//! `locks.json` holds the exact outputs of these families from before the
//! speed-ups (see `fixtures/performance_locks/generate_locks.py`). A faster
//! implementation has to give the same bits, not just close numbers. The inputs
//! are rebuilt here from the same integer recipe as the generator, so no pixel
//! files are stored.

use std::collections::BTreeMap;
use std::path::PathBuf;

use cp_anywhere::colocalization::{self, FastCostesMode};
use cp_anywhere::granularity;
use cp_anywhere::image_quality::{self, all_threshold_specs};
use serde_json::Value;

const MAX_U16: i64 = 65535;
const BLOBS: usize = 6;

/// splitmix64, mirrored by `Stream` in `generate_locks.py`.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> i64 {
        (self.next() % n) as i64
    }
}

fn image(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream(seed);
    let mut blobs = Vec::new();
    for _ in 0..BLOBS {
        blobs.push((
            stream.below(rows as u64),
            stream.below(cols as u64),
            3000 + stream.below(40000),
            20 + stream.below(rows.max(cols) as u64 * 4),
        ));
    }
    let mut pixels = Vec::with_capacity(rows * cols);
    for r in 0..rows as i64 {
        for c in 0..cols as i64 {
            let mut value = 0i64;
            for &(br, bc, peak, radius2) in &blobs {
                let distance2 = (r - br).pow(2) + (c - bc).pow(2);
                value = value.max(peak - distance2 * (peak / radius2));
            }
            value += stream.below(1500);
            pixels.push(value.clamp(0, MAX_U16) as f64 / MAX_U16 as f64);
        }
    }
    pixels
}

fn labels(rows: usize, cols: usize, step: usize, radius: i64) -> Vec<u32> {
    let per_row = cols.div_ceil(step);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let (gr, gc) = (r / step, c / step);
            let (cr, cc) = ((gr * step + step / 2) as i64, (gc * step + step / 2) as i64);
            let inside = (r as i64 - cr).pow(2) + (c as i64 - cc).pow(2) <= radius * radius;
            out.push(if inside {
                (gr * per_row + gc + 1) as u32
            } else {
                0
            });
        }
    }
    out
}

fn locks() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/performance_locks/locks.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("locks.json is committed"))
        .expect("locks.json is valid JSON")
}

fn bits_of(text: &Value) -> u64 {
    u64::from_str_radix(text.as_str().expect("hex string"), 16).expect("16 hex digits")
}

/// Same bits, treating every NaN as the same value.
fn same(actual: f64, expected: &Value, what: &str) {
    let want = f64::from_bits(bits_of(expected));
    assert!(
        (actual.is_nan() && want.is_nan()) || actual.to_bits() == want.to_bits(),
        "{what}: got {actual:?} ({:016x}), locked {want:?} ({:016x})",
        actual.to_bits(),
        want.to_bits()
    );
}

/// The spectral slope is the one value allowed to move. Its FFT now ends each
/// transform in a direct 3, 5 or 7 point DFT instead of a Bluestein
/// convolution, which rounds differently in the last place (2.8e-16 relative on
/// a 2160 x 2160 field). CellProfiler's own value comes from a different FFT
/// library, so the port was never bit-exact there; the oracle tests in
/// `image_quality.rs` still hold it to CellProfiler. Everything else is exact.
fn same_or_close(actual: f64, expected: &Value, what: &str) {
    let want = f64::from_bits(bits_of(expected));
    if what.contains("PowerLogLogSlope") && actual.is_finite() && want.is_finite() {
        assert!(
            (actual - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{what}: got {actual:?}, locked {want:?}"
        );
    } else {
        same(actual, expected, what);
    }
}

fn same_all(actual: &[f64], expected: &Value, what: &str) {
    let expected = expected.as_array().expect("array");
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        same(*a, e, &format!("{what}[{i}]"));
    }
}

#[test]
fn granularity_gives_the_locked_bits() {
    for case in locks()["granularity"].as_array().unwrap() {
        let rows = case["rows"].as_u64().unwrap() as usize;
        let cols = case["cols"].as_u64().unwrap() as usize;
        let pixels = image(rows, cols, case["seed"].as_u64().unwrap());
        let nuclei = labels(rows, cols, 12, 3);
        let cells = labels(rows, cols, 12, 5);
        let config = granularity::Config {
            subsample_size: case["subsample_size"].as_f64().unwrap(),
            image_sample_size: case["image_sample_size"].as_f64().unwrap(),
            element_size: case["element_size"].as_u64().unwrap() as usize,
            granular_spectrum_length: case["granular_spectrum_length"].as_u64().unwrap() as usize,
        };
        let objects: [(&str, &[u32]); 2] = [("Cells", &cells), ("Nuclei", &nuclei)];
        let measure = if case["float32"].as_bool().unwrap() {
            granularity::measure_float32
        } else {
            granularity::measure
        };
        let result = measure(&pixels, &objects, None, rows, cols, &config).unwrap();
        let tag = format!("granularity seed {}", case["seed"]);
        same_all(&result.image, &case["image"], &format!("{tag} image"));
        for (name, scales) in &result.objects {
            let locked = case["objects"][name].as_array().unwrap();
            assert_eq!(scales.len(), locked.len(), "{tag} {name}: scales");
            for (scale, (values, want)) in scales.iter().zip(locked).enumerate() {
                same_all(values, want, &format!("{tag} {name} scale {scale}"));
            }
        }
    }
}

#[test]
fn colocalization_gives_the_locked_bits() {
    for case in locks()["colocalization"].as_array().unwrap() {
        let rows = case["rows"].as_u64().unwrap() as usize;
        let cols = case["cols"].as_u64().unwrap() as usize;
        let names: Vec<&str> = case["images"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap())
            .collect();
        let pixels: Vec<Vec<f64>> = (0..names.len())
            .map(|i| image(rows, cols, 100 + i as u64))
            .collect();
        let images: Vec<(&str, &[f64])> = names
            .iter()
            .copied()
            .zip(pixels.iter().map(Vec::as_slice))
            .collect();
        let label_array = labels(rows, cols, 16, 6);

        // The holes the generator cut into masked images B and D.
        let hole = |r0: usize, r1: usize, c0: usize, c1: usize| -> Vec<bool> {
            (0..rows * cols)
                .map(|i| {
                    let (r, c) = (i / cols, i % cols);
                    !((r0..r1).contains(&r) && (c0..c1).contains(&c))
                })
                .collect()
        };
        let mask_b = hole(10, 30, 8, 40);
        let mask_d = hole(40, 60, 20, 50);
        let masked: Vec<&str> = case["masks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap())
            .collect();
        let mask_list: Vec<(&str, &[bool])> = masked
            .iter()
            .map(|&name| {
                (
                    name,
                    if name == "B" {
                        &mask_b[..]
                    } else {
                        &mask_d[..]
                    },
                )
            })
            .collect();

        let config = colocalization::Config {
            threshold_percent: case["threshold_percent"].as_f64().unwrap(),
            fast_costes: FastCostesMode::Faster,
            costes_scale_max: 255.0,
            do_corr_and_slope: true,
            do_manders: true,
            do_rwc: case["do_rwc"].as_bool().unwrap(),
            do_overlap: true,
            do_costes: case["do_costes"].as_bool().unwrap(),
            wants_image_measurements: true,
            wants_object_measurements: true,
        };
        let measure = if case["float32"].as_bool().unwrap() {
            colocalization::measure_prepared_float32
        } else {
            colocalization::measure
        };
        let result = measure(
            &images,
            rows,
            cols,
            (!mask_list.is_empty()).then_some(mask_list.as_slice()),
            Some(&label_array),
            &config,
        )
        .unwrap();
        let tag = format!("colocalization {}", case["name"]);
        let locked_image = case["image"].as_object().unwrap();
        assert_eq!(result.image.len(), locked_image.len(), "{tag}: image keys");
        for (key, value) in &result.image {
            same(*value, &locked_image[key], &format!("{tag} image {key}"));
        }
        let locked_objects = case["objects"].as_object().unwrap();
        assert_eq!(
            result.objects.len(),
            locked_objects.len(),
            "{tag}: object keys"
        );
        for (key, values) in &result.objects {
            same_all(
                values,
                &locked_objects[key],
                &format!("{tag} objects {key}"),
            );
        }
    }
}

#[test]
fn image_quality_gives_the_locked_bits() {
    for case in locks()["quality"].as_array().unwrap() {
        let rows = case["rows"].as_u64().unwrap() as usize;
        let cols = case["cols"].as_u64().unwrap() as usize;
        let pixels = match case["seed"].as_u64() {
            Some(seed) => image(rows, cols, seed),
            None => vec![0.25; rows * cols],
        };
        let mask: Option<Vec<bool>> = case["masked"].as_bool().unwrap().then(|| {
            (0..rows * cols)
                .map(|i| {
                    let (r, c) = (i / cols, i % cols);
                    !((5..20).contains(&r) && (7..30).contains(&c))
                })
                .collect()
        });
        let thresholds = all_threshold_specs();
        let options = image_quality::Options {
            blur_scales: &[3, 5],
            saturation: true,
            include_scaling: true,
            scaling: Some(2.0),
            float32: case["float32"].as_bool().unwrap(),
            intensity: true,
            thresholds: &thresholds,
        };
        let metrics: BTreeMap<String, f64> =
            image_quality::measure(&[rows, cols], &pixels, mask.as_deref(), "X", options).unwrap();
        let tag = format!("quality {rows}x{cols}");
        let locked = case["metrics"].as_object().unwrap();
        assert_eq!(metrics.len(), locked.len(), "{tag}: metric names");
        for (key, value) in &metrics {
            same_or_close(*value, &locked[key], &format!("{tag} {key}"));
        }
    }
}
