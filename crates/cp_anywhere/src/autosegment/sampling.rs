//! Candidate sampling that preserves Python AutoSegment's existing seed stream.

use std::collections::BTreeMap;

use crate::mt19937::Mt19937;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Deserialize, serde::Serialize),
    serde(untagged)
)]
pub enum Choice {
    Text(String),
    Flag(bool),
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "pipeline", derive(serde::Deserialize), serde(untagged))]
pub enum ParameterRange {
    Uniform(f64, f64),
    Choices(Vec<Choice>),
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "pipeline",
    derive(serde::Serialize, serde::Deserialize),
    serde(untagged)
)]
pub enum ParameterValue {
    Numeric(f64),
    Categorical(Choice),
}

fn choice_index(rng: &mut Mt19937, size: usize) -> usize {
    let bits = usize::BITS - size.leading_zeros();
    loop {
        let index = if bits <= 32 {
            (rng.next_u32() >> (32 - bits)) as usize
        } else {
            let low = u64::from(rng.next_u32());
            let high = u64::from(rng.next_u32() >> (64 - bits));
            (low | high << 32) as usize
        };
        if index < size {
            return index;
        }
    }
}

/// Sample numeric ranges and categorical lists in key order using separate
/// streams, each with the same seed. The seed is the absolute integer as
/// little-endian 32-bit words; an empty slice represents zero.
pub fn sample_parameters(
    space: &BTreeMap<String, ParameterRange>,
    seed_words: &[u32],
) -> Result<BTreeMap<String, ParameterValue>, String> {
    let mut numeric = Mt19937::seed_words(seed_words);
    let mut categorical = Mt19937::seed_words(seed_words);
    space
        .iter()
        .map(|(key, range)| {
            let value = match range {
                ParameterRange::Uniform(low, high) => {
                    if !low.is_finite() || !high.is_finite() || !(high - low).is_finite() {
                        return Err(format!("{key}: uniform bounds and span must be finite"));
                    }
                    ParameterValue::Numeric(low + (high - low) * numeric.next_double())
                }
                ParameterRange::Choices(values) => {
                    if values.is_empty() {
                        return Err(format!("{key}: choices must not be empty"));
                    }
                    ParameterValue::Categorical(
                        values[choice_index(&mut categorical, values.len())].clone(),
                    )
                }
            };
            Ok((key.clone(), value))
        })
        .collect()
}

#[cfg(feature = "pipeline")]
pub fn sample_parameters_json(space: &str, seed_words: &[u32]) -> Result<String, String> {
    let space = serde_json::from_str(space).map_err(|error| error.to_string())?;
    serde_json::to_string(&sample_parameters(&space, seed_words)?)
        .map_err(|error| error.to_string())
}
