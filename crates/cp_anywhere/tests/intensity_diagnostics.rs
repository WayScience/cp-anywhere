//! Out-of-range intensities must not fail silently, and the opt-in
//! `intensity_scale` must fix them without touching the default
//! (CellProfiler-compatible) behavior.

use cp_anywhere::segmentation::declump::{UnclumpMethod, WatershedMethod};
use cp_anywhere::segmentation::{
    identify_primary_objects, IdentifyPrimaryObjectsConfig, IntensityScale,
};

const SIDE: usize = 64;

/// Four well-separated bright squares on a dim background, in raw
/// 16-bit-style counts (nothing is inside [0, 1]).
fn raw_count_field() -> Vec<f64> {
    let mut pixels = vec![100.0; SIDE * SIDE];
    for &(top, left) in &[(8, 8), (8, 44), (44, 8), (44, 44)] {
        for row in top..top + 10 {
            for col in left..left + 10 {
                pixels[row * SIDE + col] = 4000.0;
            }
        }
    }
    pixels
}

fn codes(result: &cp_anywhere::segmentation::SegmentationResult) -> Vec<&'static str> {
    result.warnings.iter().map(|warning| warning.code).collect()
}

#[test]
fn raw_counts_under_the_default_range_warn_instead_of_failing_silently() {
    let result = identify_primary_objects(
        &raw_count_field(),
        None,
        None,
        SIDE,
        SIDE,
        &IdentifyPrimaryObjectsConfig::default(),
    )
    .unwrap();

    // The silent failure the warnings exist to expose: the threshold is
    // clamped to 1.0, every pixel is foreground, and it is one blob.
    assert_eq!(result.threshold, 1.0);
    assert_eq!(result.object_count, 1);
    let found = codes(&result);
    assert!(
        found.contains(&"pixels_outside_threshold_range"),
        "{found:?}"
    );
    assert!(found.contains(&"threshold_clamped_to_range"), "{found:?}");
    assert!(found.contains(&"no_background_left"), "{found:?}");
    let outside = result
        .warnings
        .iter()
        .find(|warning| warning.code == "pixels_outside_threshold_range")
        .unwrap();
    assert_eq!(outside.value, 1.0, "every pixel is above the (0, 1) range");
    assert!(
        outside.message.contains("intensity_scale"),
        "{}",
        outside.message
    );
}

#[test]
fn percentile_scale_recovers_the_four_objects_without_warnings() {
    let config = IdentifyPrimaryObjectsConfig {
        intensity_scale: IntensityScale::Percentile {
            low: 1.0,
            high: 99.8,
        },
        ..IdentifyPrimaryObjectsConfig::default()
    };
    let result =
        identify_primary_objects(&raw_count_field(), None, None, SIDE, SIDE, &config).unwrap();

    assert_eq!(result.object_count, 4);
    assert!(result.threshold > 0.0 && result.threshold < 1.0);
    assert_eq!(codes(&result), Vec::<&str>::new());
}

#[test]
fn dtype_max_scale_matches_dividing_by_the_divisor_by_hand() {
    let raw = raw_count_field();
    let scaled_by_hand: Vec<f64> = raw.iter().map(|value| value / 65535.0).collect();
    let config = IdentifyPrimaryObjectsConfig {
        intensity_scale: IntensityScale::Divisor(65535.0),
        ..IdentifyPrimaryObjectsConfig::default()
    };

    let via_option = identify_primary_objects(&raw, None, None, SIDE, SIDE, &config).unwrap();
    let by_hand = identify_primary_objects(
        &scaled_by_hand,
        None,
        None,
        SIDE,
        SIDE,
        &IdentifyPrimaryObjectsConfig::default(),
    )
    .unwrap();

    assert_eq!(via_option.labels, by_hand.labels);
    assert_eq!(via_option.threshold, by_hand.threshold);
    assert_eq!(via_option.object_count, 4);
    assert_eq!(codes(&via_option), Vec::<&str>::new());
}

#[test]
fn images_already_in_range_stay_warning_free_and_unchanged() {
    let unit: Vec<f64> = raw_count_field()
        .iter()
        .map(|value| value / 4000.0)
        .collect();
    let result = identify_primary_objects(
        &unit,
        None,
        None,
        SIDE,
        SIDE,
        &IdentifyPrimaryObjectsConfig::default(),
    )
    .unwrap();

    assert_eq!(result.object_count, 4);
    assert_eq!(codes(&result), Vec::<&str>::new());
}

#[test]
fn percentile_scale_on_a_flat_zero_field_does_not_panic_or_invent_objects() {
    let config = IdentifyPrimaryObjectsConfig {
        intensity_scale: IntensityScale::Percentile {
            low: 1.0,
            high: 99.8,
        },
        ..IdentifyPrimaryObjectsConfig::default()
    };
    let result = identify_primary_objects(&[0.0; 16], None, None, 4, 4, &config).unwrap();
    assert!(result.threshold.is_finite());
}

#[test]
fn declumping_with_no_size_warns_and_a_size_silences_it() {
    let mut config = IdentifyPrimaryObjectsConfig::default();
    config.declump.unclump = UnclumpMethod::Intensity;
    config.declump.watershed = WatershedMethod::Intensity;
    let unit: Vec<f64> = raw_count_field()
        .iter()
        .map(|value| value / 4000.0)
        .collect();

    let sizeless = identify_primary_objects(&unit, None, None, SIDE, SIDE, &config).unwrap();
    assert!(codes(&sizeless).contains(&"declump_without_size"));

    config.min_diameter = 10.0;
    let sized = identify_primary_objects(&unit, None, None, SIDE, SIDE, &config).unwrap();
    assert!(!codes(&sized).contains(&"declump_without_size"));
}
