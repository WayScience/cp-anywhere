//! MT19937 shared by CellProfiler-compatible jitter and AutoSegment sampling.

const LEN: usize = 624;

fn advance_seed_position(key: &mut [u32; LEN], position: usize) -> usize {
    if position + 1 == LEN {
        key[0] = key[LEN - 1];
        1
    } else {
        position + 1
    }
}

pub(crate) struct Mt19937 {
    key: [u32; LEN],
    pos: usize,
    /// Second value of the last polar-method normal pair (legacy NumPy).
    cached_gauss: Option<f64>,
}

impl Mt19937 {
    /// Legacy NumPy scalar seeding, used for fixed declumping jitter.
    pub(crate) fn seed(seed: u32) -> Self {
        let mut key = [0u32; LEN];
        let mut s = seed;
        for (pos, slot) in key.iter_mut().enumerate() {
            *slot = s;
            s = 1812433253u32
                .wrapping_mul(s ^ (s >> 30))
                .wrapping_add(pos as u32 + 1);
        }
        Self {
            key,
            pos: LEN,
            cached_gauss: None,
        }
    }

    /// CPython seeds with the words of the absolute integer, low word first.
    pub(crate) fn seed_words(words: &[u32]) -> Self {
        let length = words
            .iter()
            .rposition(|&word| word != 0)
            .map_or(0, |i| i + 1);
        let words = if length == 0 {
            &[0][..]
        } else {
            &words[..length]
        };
        Self::seed_array(words)
    }

    /// Legacy NumPy `RandomState.seed(array)` (`init_by_array`). Unlike
    /// `seed_words`, trailing zero words are part of the key.
    pub(crate) fn seed_array(words: &[u32]) -> Self {
        let words = if words.is_empty() { &[0][..] } else { words };
        let mut rng = Self::seed(19_650_218);
        let mut position = 1;
        for j in (0..words.len()).cycle().take(LEN.max(words.len())) {
            let prev = rng.key[position - 1];
            rng.key[position] = (rng.key[position] ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(words[j])
                .wrapping_add(j as u32);
            position = advance_seed_position(&mut rng.key, position);
        }
        for _ in 0..LEN - 1 {
            let prev = rng.key[position - 1];
            rng.key[position] = (rng.key[position]
                ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
            .wrapping_sub(position as u32);
            position = advance_seed_position(&mut rng.key, position);
        }
        rng.key[0] = 0x8000_0000;
        rng
    }

    fn twist(&mut self) {
        const M: usize = 397;
        const MATRIX_A: u32 = 0x9908b0df;
        const UPPER_MASK: u32 = 0x8000_0000;
        const LOWER_MASK: u32 = 0x7fff_ffff;
        for i in 0..LEN {
            let y = (self.key[i] & UPPER_MASK) | (self.key[(i + 1) % LEN] & LOWER_MASK);
            let mag = if y & 1 != 0 { MATRIX_A } else { 0 };
            self.key[i] = self.key[(i + M) % LEN] ^ (y >> 1) ^ mag;
        }
        self.pos = 0;
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        if self.pos == LEN {
            self.twist();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    pub(crate) fn next_double(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }

    /// Legacy NumPy `random_interval`: uniform integer in `0..=max`.
    pub(crate) fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        loop {
            let value = self.next_u32() & mask;
            if value <= max {
                return value;
            }
        }
    }

    /// Legacy NumPy `shuffle` of a one-dimensional array.
    pub(crate) fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.interval(i as u32) as usize;
            values.swap(i, j);
        }
    }

    /// Legacy NumPy `RandomState.normal(size=n)` with loc 0 and scale 1.
    pub(crate) fn next_gauss(&mut self) -> f64 {
        if let Some(value) = self.cached_gauss.take() {
            return value;
        }
        loop {
            let x1 = 2.0 * self.next_double() - 1.0;
            let x2 = 2.0 * self.next_double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.cached_gauss = Some(f * x1);
                return f * x2;
            }
        }
    }

    pub(crate) fn uniform(&mut self, low: f64, high: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| low + (high - low) * self.next_double())
            .collect()
    }
}
