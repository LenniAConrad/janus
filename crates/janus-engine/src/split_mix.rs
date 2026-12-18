//! The engine's one shared deterministic pseudo-random generator.
//!
//! `SplitMix64` (Steele, Lea and Flood, *Fast splittable pseudorandom number
//! generators*, OOPSLA 2014) advances a 64-bit counter by a fixed odd
//! increment and passes it through a bijective mixing function. Janus uses it
//! wherever it needs a reproducible stream rather than an unpredictable one:
//! the synthetic transformer of the `upstream_nnue` parity probe, the
//! starting parameters of a small or `CURRENT/BIG` network trained from
//! scratch, and the mutants of the network loaders' fuzz tests. A seed
//! therefore names the whole sequence, on every host and in every build.
//! It is not cryptographic and is never used where an adversary chooses the
//! input.
//!
//! The sequence is part of the observable contract: a trainer records its
//! seed and expects the same model from it later. The increment, the two
//! mixing multipliers and the three shifts must never change; a unit test
//! pins the first outputs for seed 0 to the published reference values.

/// Used for advancing the counter: the odd 64-bit golden-ratio increment.
const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// A `SplitMix64` stream.
///
/// The whole state is the one counter, so a stream is copied, compared and
/// checkpointed by its [`Self::state`] and resumed with [`Self::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    /// Used for the counter, advanced by [`GAMMA`] before every output.
    state: u64,
}

impl SplitMix64 {
    /// Used for starting a stream, or resuming one from a saved state.
    ///
    /// # Arguments
    ///
    /// * `seed` - initial counter; every value, zero included, is valid
    ///
    /// # Returns
    ///
    /// A stream whose first output is the mix of `seed + GAMMA`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Used for saving a stream's position, for example in a training
    /// checkpoint.
    ///
    /// # Returns
    ///
    /// The counter; [`Self::new`] of it continues the stream exactly.
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Used for drawing the next value of the sequence.
    ///
    /// # Returns
    ///
    /// The next 64 pseudo-random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        Self::mix(self.state)
    }

    /// Apply the `SplitMix64` output permutation to a counter without advancing it.
    #[must_use]
    pub fn mix(mut mixed: u64) -> u64 {
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// Used for drawing an integer below a bound, by the high half of a
    /// 128-bit product (Lemire's multiply-shift).
    ///
    /// One output is consumed per call, so the stream position depends only
    /// on how many values were drawn. The result is biased by less than
    /// `bound / 2^64`, far below anything a seeded initialization can see,
    /// and no rejection loop makes the draw count data-dependent.
    ///
    /// # Arguments
    ///
    /// * `bound` - exclusive upper limit; must be nonzero
    ///
    /// # Returns
    ///
    /// A value in `0..bound`.
    ///
    /// # Panics
    ///
    /// Panics when `bound` is zero.
    pub fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "a draw needs a nonzero bound");
        let product = u128::from(self.next_u64()) * u128::from(bound);
        // The high half of a 64x64-bit product always fits 64 bits.
        u64::try_from(product >> 64).unwrap_or(u64::MAX)
    }

    /// Used for drawing a seeded network's starting parameters onto their
    /// quantization grid: integers uniform in `-range..=range`, each divided
    /// by `unit` the way dequantization divides it.
    ///
    /// Each element consumes exactly one output, in index order, so the
    /// frozen draw order of a from-scratch initialization scheme, small or
    /// `CURRENT/BIG`, is the order of its calls.
    ///
    /// # Arguments
    ///
    /// * `tensor` - destination, filled in index order
    /// * `range` - largest magnitude drawn, in integer units; every scheme
    ///   constant is at most 127, so every draw fits `i16` with room to spare
    /// * `unit` - integer units per float unit
    pub fn fill_uniform_grid(&mut self, tensor: &mut [f32], range: i16, unit: f32) {
        let span = u64::from(range.unsigned_abs()) * 2 + 1;
        for value in tensor {
            // A draw below `2 * range + 1` always fits `i16` for the ranges
            // above; the fallback is unreachable.
            let drawn = i16::try_from(self.below(span)).map_or(0, |offset| offset - range);
            *value = f32::from(drawn) / unit;
        }
    }
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::SplitMix64;

    /// Used for verifying that the first outputs for seed 0 are the reference implementation's.
    ///
    /// These are the values of Vigna's `splitmix64.c` started from zero, so
    /// any edit to the increment, the multipliers or the shifts fails here
    /// rather than silently changing every seeded model.
    #[test]
    fn seed_zero_reproduces_the_reference_sequence() {
        let mut stream = SplitMix64::new(0);
        assert_eq!(stream.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(stream.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(stream.next_u64(), 0x06c4_5d18_8009_454f);
    }

    /// Used for verifying that a saved state resumes the stream exactly where it stopped.
    #[test]
    fn a_saved_state_continues_the_stream() {
        let mut stream = SplitMix64::new(0x6a61_6e75_735f_6d61);
        for _ in 0..17 {
            stream.next_u64();
        }
        let mut resumed = SplitMix64::new(stream.state());
        for _ in 0..64 {
            assert_eq!(stream.next_u64(), resumed.next_u64());
        }
        assert_eq!(stream, resumed);
    }

    /// Used for verifying that bounded draws stay below the bound, reach both ends of a
    /// small range, and consume exactly one output each.
    #[test]
    fn bounded_draws_cover_the_range_and_consume_one_output() {
        let mut stream = SplitMix64::new(7);
        let mut seen = [false; 21];
        for _ in 0..2_000 {
            let value = stream.below(21);
            seen[usize::try_from(value).unwrap()] = true;
        }
        assert!(seen.iter().all(|&hit| hit), "every value of 0..21 appears");
        assert_eq!(SplitMix64::new(9).below(u64::MAX), {
            let mut reference = SplitMix64::new(9);
            let raw = reference.next_u64();
            u64::try_from((u128::from(raw) * u128::from(u64::MAX)) >> 64).unwrap()
        });
        let (mut counted, mut plain) = (SplitMix64::new(3), SplitMix64::new(3));
        counted.below(5);
        plain.next_u64();
        assert_eq!(counted, plain);
    }
}
