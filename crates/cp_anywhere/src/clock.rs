//! A seconds clock that works in a browser build.
//!
//! `std::time::Instant` panics on `wasm32-unknown-unknown`, so a WASM host sets
//! its own clock once at start-up. Native builds need no setup.

use std::sync::OnceLock;

static CLOCK: OnceLock<fn() -> f64> = OnceLock::new();

/// Install the clock. Only the first call has an effect.
pub fn set_clock(clock: fn() -> f64) {
    let _ = CLOCK.set(clock);
}

/// Seconds from an arbitrary start. Differences between two calls are elapsed
/// time. Without a clock on `wasm32` this is always 0, so no limit trips.
pub fn now() -> f64 {
    if let Some(clock) = CLOCK.get() {
        return clock();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
    }
    #[cfg(target_arch = "wasm32")]
    {
        0.0
    }
}

/// Python's `format(value, ".3g")`.
pub fn format_g3(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let scientific = format!("{value:.2e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..3).contains(&exponent) {
        let decimals = usize::try_from(2 - exponent).unwrap_or(0);
        let fixed = format!("{value:.decimals$}");
        return trim_zeros(&fixed);
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!(
        "{}e{sign}{:02}",
        trim_zeros(mantissa),
        exponent.unsigned_abs()
    )
}

fn trim_zeros(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::format_g3;

    #[test]
    fn matches_python_general_format() {
        let cases = [
            (0.0, "0"),
            (1.0, "1"),
            (0.5, "0.5"),
            (12.3456, "12.3"),
            (123.456, "123"),
            (999.9, "1e+03"),
            (1234.5, "1.23e+03"),
            (0.000123456, "0.000123"),
            (0.0000123456, "1.23e-05"),
            (0.00099996, "0.001"),
            (100.0, "100"),
        ];
        for (value, text) in cases {
            assert_eq!(format_g3(value), text, "{value}");
        }
    }
}
