//! Object size as an explicit, shared input: the diameter estimate and the
//! CellProfiler declump formulas derived from it.

use cp_anywhere::segmentation::declump::{UnclumpMethod, WatershedMethod};
use cp_anywhere::segmentation::{
    estimate_object_diameter, identify_primary_objects, IdentifyPrimaryObjectsConfig, SizeConfig,
    SizeSource,
};

const SIDE: usize = 96;
const SQUARE: usize = 16;

/// Equivalent diameter of a SQUARE x SQUARE object: 2 * sqrt(area / pi).
fn square_diameter() -> f64 {
    2.0 * ((SQUARE * SQUARE) as f64 / std::f64::consts::PI).sqrt()
}

fn place(field: &mut [f64], top: usize, left: usize, side: usize, value: f64) {
    for row in top..top + side {
        for col in left..left + side {
            field[row * SIDE + col] = value;
        }
    }
}

/// Four 16x16 nuclei with a little deterministic texture, on a dark field.
/// (Much smaller than this and CellProfiler's own formulas keep two
/// maxima in one object: a 10 px square is wider across its diagonal than
/// twice the 5 px suppression window they derive.)
fn textured_nuclei() -> Vec<f64> {
    let mut field = vec![0.05; SIDE * SIDE];
    for &(top, left) in &[(10, 10), (10, 60), (60, 10), (60, 60)] {
        place(&mut field, top, left, SQUARE, 0.8);
        for row in top..top + SQUARE {
            for col in left..left + SQUARE {
                let hash = (row * 31 + col * 17 + row * col) % 7;
                field[row * SIDE + col] += hash as f64 * 0.02;
            }
        }
    }
    field
}

fn mask_of(field: &[f64], above: f64) -> Vec<bool> {
    field.iter().map(|&v| v > above).collect()
}

#[test]
fn estimate_is_the_median_equivalent_diameter() {
    let field = textured_nuclei();
    let estimated = estimate_object_diameter(&mask_of(&field, 0.4), SIDE, SIDE).unwrap();
    assert!((estimated - square_diameter()).abs() < 1e-12, "{estimated}");
}

#[test]
fn estimate_ignores_specks() {
    let mut field = textured_nuclei();
    // Six 2x2 specks: real noise, far below a tenth of a nucleus.
    for index in 0..6 {
        place(&mut field, 30 + index * 8, 40, 2, 0.9);
    }
    let estimated = estimate_object_diameter(&mask_of(&field, 0.4), SIDE, SIDE).unwrap();
    assert!((estimated - square_diameter()).abs() < 1e-12, "{estimated}");
}

#[test]
fn estimate_needs_three_usable_components() {
    let mut field = vec![0.0; SIDE * SIDE];
    place(&mut field, 10, 10, SQUARE, 1.0);
    place(&mut field, 50, 50, SQUARE, 1.0);
    assert_eq!(
        estimate_object_diameter(&mask_of(&field, 0.5), SIDE, SIDE),
        None
    );
    assert_eq!(
        estimate_object_diameter(&vec![false; SIDE * SIDE], SIDE, SIDE),
        None
    );
}

fn declumping() -> IdentifyPrimaryObjectsConfig {
    let mut config = IdentifyPrimaryObjectsConfig::default();
    config.declump.unclump = UnclumpMethod::Intensity;
    config.declump.watershed = WatershedMethod::Intensity;
    config
}

#[test]
fn auto_size_estimates_then_applies_the_cellprofiler_formulas() {
    let config = IdentifyPrimaryObjectsConfig {
        size: Some(SizeConfig {
            auto: true,
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let result =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap();

    let size = result.size.expect("size evidence is always reported");
    assert_eq!(size.source, SizeSource::Estimated);
    let typical = size.typical_diameter_px.unwrap();
    assert!((typical - square_diameter()).abs() < 1e-12);
    assert_eq!(size.estimated_diameter_px, Some(typical));
    // CytoRecorder's rule, with CellProfiler's own formulas on the
    // smallest normal nucleus (0.7 x typical).
    let smallest = 0.7 * typical;
    assert!((size.smoothing_filter_size - 2.35 * smallest / 3.5).abs() < 1e-12);
    assert!((size.maxima_suppression_size - smallest / 1.5).abs() < 1e-12);
    assert!((size.min_diameter - 0.3 * typical).abs() < 1e-12);
    assert_eq!(result.object_count, 4);
    assert!(!result
        .warnings
        .iter()
        .any(|warning| warning.code == "declump_without_size"));
}

#[test]
fn explicit_diameter_wins_and_skips_the_baseline_run() {
    let config = IdentifyPrimaryObjectsConfig {
        size: Some(SizeConfig {
            typical_diameter_px: Some(20.0),
            auto: true,
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let result =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap();
    let size = result.size.unwrap();
    assert_eq!(size.source, SizeSource::Explicit);
    assert_eq!(size.typical_diameter_px, Some(20.0));
    assert_eq!(size.estimated_diameter_px, None);
}

#[test]
fn pixel_size_keeps_the_estimate_inside_the_nucleus_range() {
    let run = |pixel_size_um: f64| {
        let config = IdentifyPrimaryObjectsConfig {
            size: Some(SizeConfig {
                auto: true,
                pixel_size_um: Some(pixel_size_um),
                ..SizeConfig::default()
            }),
            ..declumping()
        };
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config)
            .unwrap()
            .size
            .unwrap()
    };

    // 18.1 px * 1 um = 18.1 um: already inside 6..30 um, kept as is.
    let inside = run(1.0);
    assert_eq!(inside.source, SizeSource::Estimated);
    assert!((inside.typical_diameter_px.unwrap() - square_diameter()).abs() < 1e-12);

    // 18.1 px * 5 um = 90 um is too big: clamped to 30 um = 6 px.
    let too_big = run(5.0);
    assert_eq!(too_big.source, SizeSource::EstimatedClamped);
    assert!((too_big.typical_diameter_px.unwrap() - 6.0).abs() < 1e-12);
}

#[test]
fn pixel_size_alone_gives_the_typical_nucleus_without_looking_at_the_image() {
    let config = IdentifyPrimaryObjectsConfig {
        size: Some(SizeConfig {
            pixel_size_um: Some(0.5),
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let result =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap();
    let size = result.size.unwrap();
    assert_eq!(size.source, SizeSource::PixelSize);
    assert_eq!(
        size.typical_diameter_px,
        Some(24.0),
        "12 um / 0.5 um per px"
    );
}

#[test]
fn no_usable_size_leaves_the_config_alone_and_says_so() {
    let mut field = vec![0.05; SIDE * SIDE];
    place(&mut field, 10, 10, SQUARE, 0.9);
    let config = IdentifyPrimaryObjectsConfig {
        size: Some(SizeConfig {
            auto: true,
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let result = identify_primary_objects(&field, None, None, SIDE, SIDE, &config).unwrap();
    let size = result.size.unwrap();
    assert_eq!(size.source, SizeSource::None);
    assert_eq!(size.typical_diameter_px, None);
    assert!(result
        .warnings
        .iter()
        .any(|warning| warning.code == "declump_without_size"));
}

#[test]
fn an_explicit_min_diameter_is_never_overridden() {
    let config = IdentifyPrimaryObjectsConfig {
        min_diameter: 8.0,
        size: Some(SizeConfig {
            typical_diameter_px: Some(40.0),
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let result =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap();
    let size = result.size.unwrap();
    assert_eq!(size.min_diameter, 8.0);
    assert_eq!(size.smoothing_filter_size, 2.35 * 8.0 / 3.5);
}

#[test]
fn declumping_with_size_beats_declumping_without_on_textured_nuclei() {
    let sizeless =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &declumping())
            .unwrap();
    let sized = identify_primary_objects(
        &textured_nuclei(),
        None,
        None,
        SIDE,
        SIDE,
        &IdentifyPrimaryObjectsConfig {
            size: Some(SizeConfig {
                auto: true,
                ..SizeConfig::default()
            }),
            ..declumping()
        },
    )
    .unwrap();

    assert_eq!(sized.object_count, 4);
    assert!(
        sizeless.object_count > 4 * 4,
        "the size-less run should shred the nuclei (got {})",
        sizeless.object_count
    );
}

#[test]
fn diameter_in_um_is_converted_with_the_pixel_size_and_skips_the_estimate() {
    // 14 um at 0.5 um/px is 28 px, at 2 um/px it is 7 px.
    for (pixel_size_um, expected_px) in [(0.5, 28.0), (2.0, 7.0)] {
        let config = IdentifyPrimaryObjectsConfig {
            size: Some(SizeConfig {
                typical_diameter_um: Some(14.0),
                pixel_size_um: Some(pixel_size_um),
                auto: true,
                ..SizeConfig::default()
            }),
            ..declumping()
        };
        let result =
            identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap();
        let size = result.size.unwrap();
        assert_eq!(size.source, SizeSource::ExplicitUm);
        assert_eq!(size.source.as_str(), "explicit_um");
        assert!((size.typical_diameter_px.unwrap() - expected_px).abs() < 1e-12);
        assert_eq!(
            size.estimated_diameter_px, None,
            "no baseline run is needed"
        );
    }
}

#[test]
fn diameter_in_um_needs_a_pixel_size() {
    let config = IdentifyPrimaryObjectsConfig {
        size: Some(SizeConfig {
            typical_diameter_um: Some(14.0),
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let error =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap_err();
    assert!(
        error.contains("typical_diameter_um needs pixel_size_um"),
        "{error}"
    );
}

#[test]
fn diameter_in_px_and_um_together_is_an_error_not_a_silent_choice() {
    let config = IdentifyPrimaryObjectsConfig {
        size: Some(SizeConfig {
            typical_diameter_px: Some(20.0),
            typical_diameter_um: Some(14.0),
            pixel_size_um: Some(0.5),
            ..SizeConfig::default()
        }),
        ..declumping()
    };
    let error =
        identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config).unwrap_err();
    assert!(error.contains("not both"), "{error}");
}

#[test]
fn bad_diameter_in_um_is_rejected() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let config = IdentifyPrimaryObjectsConfig {
            size: Some(SizeConfig {
                typical_diameter_um: Some(bad),
                pixel_size_um: Some(0.5),
                ..SizeConfig::default()
            }),
            ..declumping()
        };
        let error = identify_primary_objects(&textured_nuclei(), None, None, SIDE, SIDE, &config)
            .unwrap_err();
        assert!(
            error.contains("typical_diameter_um must be"),
            "{bad}: {error}"
        );
    }
}
