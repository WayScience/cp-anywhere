use cp_anywhere::apr::{encode, AprImage};
use serde_json::Value;

#[test]
fn matches_the_shared_python_and_wasm_fixture() {
    let fixture = include_str!("fixtures/apr/particle_cases.json");
    let cases: Vec<Value> = serde_json::from_str(fixture).unwrap();
    for case in cases {
        let shape: Vec<u32> = serde_json::from_value(case["shape"].clone()).unwrap();
        let samples: Vec<u16> = serde_json::from_value(case["samples"].clone()).unwrap();
        let tolerance = serde_json::from_value(case["tolerance"].clone()).unwrap();
        let threshold = serde_json::from_value(case["threshold"].clone()).unwrap();
        let bytes = encode(&shape, &samples, tolerance).unwrap();
        let hex = case["hex"].as_str().unwrap();
        let expected: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        assert_eq!(bytes, expected);
        let image = AprImage::from_bytes(&bytes).unwrap();
        assert_eq!(image.shape(), shape);
        assert_eq!(image.tolerance(), tolerance);
        assert_eq!(
            image.particle_count() as u64,
            case["particle_count"].as_u64().unwrap()
        );
        let decoded: Vec<u16> = serde_json::from_value(case["decoded"].clone()).unwrap();
        let labels: Vec<u32> = serde_json::from_value(case["labels"].clone()).unwrap();
        assert_eq!(image.reconstruct().unwrap(), decoded);
        assert_eq!(image.segment(threshold).unwrap(), labels);
    }
}

#[test]
fn constant_plane_is_one_particle_and_smaller_than_dense() {
    let pixels = vec![417; 64];
    let bytes = encode(&[8, 8], &pixels, 0).unwrap();
    let image = AprImage::from_bytes(&bytes).unwrap();
    assert_eq!(image.shape(), &[8, 8]);
    assert_eq!(image.particle_count(), 1);
    assert!(bytes.len() < pixels.len() * size_of::<u16>());
    assert_eq!(image.reconstruct().unwrap(), pixels);
}

#[test]
fn odd_volume_preserves_uint16_samples_and_axis_order() {
    let voxels: Vec<u16> = (0..30).map(|i| i * 2_183).collect();
    let bytes = encode(&[2, 3, 5], &voxels, 0).unwrap();
    let image = AprImage::from_bytes(&bytes).unwrap();
    assert_eq!(image.shape(), &[2, 3, 5]);
    assert_eq!(image.reconstruct().unwrap(), voxels);
}

#[test]
fn tolerance_bounds_every_sample_even_at_uint16_extremes() {
    let pixels = [0, 2, 65_534, 65_535, 1, 0, 65_535, 65_534];
    let bytes = encode(&[2, 4], &pixels, 1).unwrap();
    let image = AprImage::from_bytes(&bytes).unwrap();
    assert_eq!(image.tolerance(), 1);
    assert_eq!(image.particle_count(), 2);
    let decoded = image.reconstruct().unwrap();
    assert!(pixels.iter().zip(decoded).all(|(&a, b)| a.abs_diff(b) <= 1));
}

#[test]
fn malformed_and_trailing_data_are_rejected() {
    let mut bytes = encode(&[3, 5], &[31; 15], 0).unwrap();
    for end in 0..bytes.len() {
        assert!(AprImage::from_bytes(&bytes[..end]).is_err(), "prefix {end}");
    }
    bytes.push(0);
    assert!(AprImage::from_bytes(&bytes).is_err());
    assert!(encode(&[0, 3], &[], 0).is_err());
    assert!(encode(&[u32::MAX, u32::MAX, u32::MAX], &[], 0).is_err());
    assert!(encode(&[2, 3], &[0; 5], 0).is_err());
}

#[test]
fn threshold_labels_share_faces_across_levels_but_not_corners() {
    let samples = [
        9, 9, 0, 0, // The 2x2 foreground particle meets a fine particle below.
        9, 9, 0, 0, 9, 0, 9, 0, // The right component touches the left only at a corner.
        0, 9, 9, 9,
    ];
    let bytes = encode(&[4, 4], &samples, 0).unwrap();
    let image = AprImage::from_bytes(&bytes).unwrap();
    assert_eq!(
        image.segment(9).unwrap(),
        [1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 2, 0, 0, 2, 2, 2],
    );
    assert_eq!(image.segment(10).unwrap(), [0; 16]);
}

#[test]
fn threshold_labels_join_across_planes_without_joining_diagonals() {
    let samples = [7, 0, 0, 0, 7, 0, 0, 7];
    let bytes = encode(&[2, 2, 2], &samples, 0).unwrap();
    assert_eq!(
        AprImage::from_bytes(&bytes).unwrap().segment(7).unwrap(),
        [1, 0, 0, 0, 1, 0, 0, 2],
    );
}
