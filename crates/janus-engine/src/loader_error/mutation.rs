//! Shared seeded corruption sweeps for model loaders.
//!
//! Complete images exercise file boundaries and payloads. Dense prefix sweeps
//! exercise early framing cheaply and require every case to retain a diagnostic.

use crate::split_mix::SplitMix64;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

/// Used for the words written over every aligned header position: zero, one,
/// the 16-bit and 31-bit boundaries, and the all-ones patterns a count field
/// reads as `-1` or `u32::MAX`. A position already holding one of them
/// is overwritten with itself, which leaves the image valid; a test
/// that requires every case to be refused counts those out with this.
pub(crate) const WORDS: [u32; 8] = [
    0,
    1,
    0x0000_FFFF,
    0x0001_0000,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFE,
    0xFFFF_FFFF,
];

/// Used for failing the sweep on any case whose single parse runs longer than
/// this: every loader refuses a corrupt image from its declared sizes, so a
/// case that takes this long is walking a count the file never backed.
const SLOWEST_CASE: Duration = Duration::from_secs(30);

/// Used for how much of an image a [`sweep`] corrupts.
///
/// The head is where the counts, hashes and tensor shapes live, so every
/// offset of it is truncated and flipped; the body is sampled.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    /// Used for the leading bytes whose every offset is truncated and flipped.
    pub(crate) head_bytes: usize,
    /// Used for the leading bytes whose aligned words take every entry of [`WORDS`].
    pub(crate) head_word_bytes: usize,
    /// Used for the pseudo-random offsets beyond the head that are flipped, and the
    /// same number of pseudo-random lengths that are truncated.
    pub(crate) body_samples: usize,
}

impl Shape {
    /// Used for images that parse in milliseconds: the whole sweep.
    pub(crate) const FULL: Self = Self {
        head_bytes: 512,
        head_word_bytes: 256,
        body_samples: 96,
    };

    /// Used for multi-megabyte images that take a second to parse: a case that
    /// reaches the body costs a full parse, so most of the head is
    /// sampled sparsely and the body very lightly.
    pub(crate) const LARGE: Self = Self {
        head_bytes: 64,
        head_word_bytes: 64,
        body_samples: 8,
    };
}

/// Used for what a [`sweep`] observed, so a test can pin the proportions.
#[derive(Debug)]
pub(crate) struct Report {
    /// Used for the mutated images the parser was given.
    pub(crate) cases: usize,
    /// Used for the mutated images the parser accepted: flips and word overwrites
    /// that landed in a weight tensor or kept every field consistent.
    pub(crate) accepted: usize,
}

/// Keeps the historical full-image sweep's modulo index sequence.
fn modulo_index(stream: &mut SplitMix64, bound: usize) -> usize {
    let bound = u64::try_from(bound).expect("an index bound fits u64");
    usize::try_from(stream.next_u64() % bound).expect("a draw below an index bound fits usize")
}

/// Overwrites a little-endian framing word inside a test image.
fn write_u32(image: &mut [u8], offset: usize, value: u32) {
    image[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// Used for running `parse` on one image under the panic and time guards.
///
/// # Arguments
///
/// * `label` - name of the loader, used in failure messages
/// * `what` - description of the mutation, used in failure messages
/// * `bytes` - the image to parse
/// * `parse` - parser callback under test
///
/// # Returns
///
/// The parser's result.
fn guarded<T>(label: &str, what: &str, bytes: &[u8], parse: &mut impl FnMut(&[u8]) -> T) -> T {
    let started = Instant::now();
    let outcome = catch_unwind(AssertUnwindSafe(|| parse(bytes)));
    let elapsed = started.elapsed();
    let Ok(result) = outcome else {
        panic!(
            "{label}: the parser panicked on {what} ({} bytes)",
            bytes.len()
        );
    };
    assert!(
        elapsed < SLOWEST_CASE,
        "{label}: {what} took {elapsed:?} to parse ({} bytes)",
        bytes.len()
    );
    result
}

/// Used for corrupting `seed` in a fixed pattern and checking the parser.
///
/// The sweep asserts that `seed` itself is accepted when `seed_is_valid`,
/// that every strict prefix of it is refused, and that appended bytes are
/// refused; every format here ends at an exact length and rejects trailing
/// bytes, so none of those can be a valid file. Flips and word overwrites
/// are only counted.
///
/// # Arguments
///
/// * `label` - name of the loader, used in failure messages
/// * `seed` - the image to corrupt, at least one byte
/// * `seed_is_valid` - whether the loader must accept `seed` unchanged
/// * `shape` - how much of `seed` to corrupt
/// * `parse` - returns whether the loader accepted the image
///
/// # Returns
///
/// How many corrupted images were tried and how many were accepted.
pub(crate) fn sweep(
    label: &str,
    seed: &[u8],
    seed_is_valid: bool,
    shape: Shape,
    mut parse: impl FnMut(&[u8]) -> bool,
) -> Report {
    assert!(
        !seed.is_empty(),
        "{label}: an empty seed has nothing to corrupt"
    );
    if seed_is_valid {
        assert!(
            guarded(label, "the pristine image", seed, &mut parse),
            "{label}: the pristine seed was refused"
        );
    }
    let mut stream = SplitMix64::new(0x4A41_4E55_5300_0001 ^ seed.len() as u64);
    let mut report = Report {
        cases: 0,
        accepted: 0,
    };

    let mut lengths: Vec<usize> = (0..seed.len().min(shape.head_bytes)).collect();
    lengths.push(seed.len() - 1);
    for _ in 0..shape.body_samples {
        lengths.push(modulo_index(&mut stream, seed.len()));
    }
    for length in lengths {
        let what = format!("truncation to {length} of {} bytes", seed.len());
        assert!(
            !guarded(label, &what, &seed[..length], &mut parse),
            "{label}: {what} was accepted"
        );
        report.cases += 1;
    }

    for extra in [1_usize, 2, 7, 16, 4_096] {
        let mut grown = seed.to_vec();
        grown.resize(seed.len() + extra, 0xA5);
        let what = format!("{extra} trailing bytes");
        assert!(
            !guarded(label, &what, &grown, &mut parse),
            "{label}: {what} were accepted"
        );
        report.cases += 1;
    }

    let mut work = seed.to_vec();
    let mut offsets: Vec<usize> = (0..seed.len().min(shape.head_bytes)).collect();
    for _ in 0..shape.body_samples {
        offsets.push(modulo_index(&mut stream, seed.len()));
    }
    for offset in offsets {
        let mask = if offset < shape.head_bytes {
            0xFF
        } else {
            1_u8 << modulo_index(&mut stream, 8)
        };
        work[offset] ^= mask;
        let what = format!("byte {offset} xor {mask:#04x}");
        report.accepted += usize::from(guarded(label, &what, &work, &mut parse));
        report.cases += 1;
        work[offset] ^= mask;
    }

    let words = seed.len().min(shape.head_word_bytes) / 4;
    for word in 0..words {
        let at = word * 4;
        for value in WORDS {
            write_u32(&mut work, at, value);
            let what = format!("word at byte {at} set to {value:#010x}");
            report.accepted += usize::from(guarded(label, &what, &work, &mut parse));
            report.cases += 1;
        }
        work[at..at + 4].copy_from_slice(&seed[at..at + 4]);
    }
    report
}

/// Used for the span of the seed that the random edits target: the first
/// 4 KiB, which covers each format's header, the complete tensor and the
/// start of the cut one.
const EDIT_SPAN: usize = 4096;

/// Used for the random mutants a sweep draws beyond its exhaustive
/// truncation and length-field cases.
pub(crate) const RANDOM_MUTANTS: usize = 10_000;

/// Used for the values a length field is forced to: the largest `u32`, the
/// values either side of the sign bit (the reader parses lengths as `i32`),
/// the description cap of `1 << 20` and one past it, and one past the
/// 512 MiB cap on a LEB128 block.
const FORCED_LENGTHS: [u32; 6] = [
    u32::MAX,
    0x8000_0000,
    0x7fff_ffff,
    1 << 20,
    (1 << 20) + 1,
    0x2000_0001,
];

/// Used for describing one loader's seed to [`sweep_prefix`].
pub(crate) struct PrefixSeed {
    /// Used for the seed bytes: a valid header and tensor prefix, cut inside
    /// a later tensor.
    pub(crate) bytes: Vec<u8>,
    /// Used for the offsets of the seed's little-endian `u32` length fields
    /// (the description length and each LEB128 block length), which the
    /// sweep overwrites with [`FORCED_LENGTHS`] and random values.
    pub(crate) length_fields: Vec<usize>,
}

/// Used for reporting where a sweep's mutants were rejected.
#[derive(Debug)]
pub(crate) struct Tally {
    /// Used for the unmutated seed's diagnostic, which names the tensor the
    /// seed is cut in.
    pub(crate) cut: String,
    /// Used for the mutants rejected with the seed's own diagnostic: every
    /// field before the cut still parsed.
    pub(crate) at_cut: usize,
    /// Used for the mutants rejected before the cut, by a damaged header
    /// field, marker, length or tensor value.
    pub(crate) earlier: usize,
}

/// Used for running a loader over every mutant of a prefix seed and
/// requiring each to be rejected.
///
/// The mutants are, in order: the seed cut at every offset from zero to its
/// full length; each length field forced to every [`FORCED_LENGTHS`] value;
/// and [`RANDOM_MUTANTS`] random edits of the first 4 KiB (one to four bit
/// flips, a byte overwrite, insertion or deletion, a random `u32` in a
/// length field, a copied run of the seed's own bytes, or flips followed by
/// a random cut).
///
/// # Arguments
///
/// * `seed` - the seed and its length-field offsets
/// * `stream_seed` - the seed of the mutation stream
/// * `load` - the loader under test, returning its diagnostic as text on
///   rejection, prefixed by its error kind as `{kind:?}: `
///
/// # Returns
///
/// Where the mutants were rejected, the unmutated seed's diagnostic being
/// the cut.
///
/// # Panics
///
/// Panics if the unmutated seed loads, if any mutant loads, if any is
/// rejected as an I/O failure (no file is involved), or if the loader
/// panics on one; the message names the mutant.
pub(crate) fn sweep_prefix(
    seed: &PrefixSeed,
    stream_seed: u64,
    mut load: impl FnMut(&[u8]) -> Result<(), String>,
) -> Tally {
    let cut = guarded(
        "prefix sweep",
        "the pristine prefix",
        &seed.bytes,
        &mut load,
    )
    .expect_err("the unmutated prefix seed must be rejected");
    let mut tally = Tally {
        cut: cut.clone(),
        at_cut: 0,
        earlier: 0,
    };
    let mut check = |number: usize, bytes: &[u8]| {
        let what = format!("mutant {number}");
        let outcome = guarded("prefix sweep", &what, bytes, &mut load);
        let diagnostic = outcome
            .err()
            .unwrap_or_else(|| panic!("mutant {number} ({} bytes) loaded", bytes.len()));
        assert!(
            !diagnostic.starts_with("Io"),
            "mutant {number}: {diagnostic}"
        );
        if diagnostic == cut {
            tally.at_cut += 1;
        } else {
            tally.earlier += 1;
        }
    };

    let mut number = 0;
    for length in 0..=seed.bytes.len() {
        check(number, &seed.bytes[..length]);
        number += 1;
    }
    let mut work = seed.bytes.clone();
    for &field in &seed.length_fields {
        for value in FORCED_LENGTHS {
            write_u32(&mut work, field, value);
            check(number, &work);
            number += 1;
        }
        work[field..field + 4].copy_from_slice(&seed.bytes[field..field + 4]);
    }
    let mut stream = SplitMix64::new(stream_seed);
    for _ in 0..RANDOM_MUTANTS {
        check(number, &random_mutant(seed, &mut stream));
        number += 1;
    }
    tally
}

/// Used for drawing one random edit of the seed's first 4 KiB.
///
/// # Arguments
///
/// * `seed` - the seed and its length-field offsets
/// * `stream` - the mutation stream, advanced
///
/// # Returns
///
/// The mutant bytes.
fn random_mutant(seed: &PrefixSeed, stream: &mut SplitMix64) -> Vec<u8> {
    let mut bytes = seed.bytes.clone();
    let span = bytes.len().min(EDIT_SPAN);
    match below(stream, 7) {
        0 => flip_bits(&mut bytes, span, stream),
        1 => bytes[below(stream, span)] = random_byte(stream),
        2 => {
            let at = below(stream, span + 1);
            bytes.insert(at, random_byte(stream));
        }
        3 => {
            bytes.remove(below(stream, span));
        }
        4 => {
            let field = seed.length_fields[below(stream, seed.length_fields.len())];
            let value = u32::try_from(stream.next_u64() >> 32).expect("a 32-bit shift fits u32");
            write_u32(&mut bytes, field, value);
        }
        5 => {
            let from = below(stream, span);
            let to = below(stream, span);
            let run = below(stream, 64).min(span - from).min(span - to);
            bytes.copy_within(from..from + run, to);
        }
        _ => {
            flip_bits(&mut bytes, span, stream);
            bytes.truncate(below(stream, bytes.len()));
        }
    }
    bytes
}

/// Used for flipping one to four random bits inside the edit span.
///
/// # Arguments
///
/// * `bytes` - the mutant, edited in place
/// * `span` - the number of leading bytes eligible for a flip
/// * `stream` - the mutation stream, advanced
fn flip_bits(bytes: &mut [u8], span: usize, stream: &mut SplitMix64) {
    for _ in 0..=below(stream, 4) {
        let at = below(stream, span);
        bytes[at] ^= 1 << below(stream, 8);
    }
}

/// Used for a uniform index below `bound`.
///
/// # Arguments
///
/// * `stream` - the mutation stream, advanced
/// * `bound` - the exclusive upper bound, nonzero
///
/// # Returns
///
/// A value in `0..bound`.
fn below(stream: &mut SplitMix64, bound: usize) -> usize {
    let bound = u64::try_from(bound).expect("an index bound fits u64");
    usize::try_from(stream.below(bound)).expect("a draw below an index bound fits usize")
}

/// Used for a uniform random byte.
///
/// # Arguments
///
/// * `stream` - the mutation stream, advanced
///
/// # Returns
///
/// The low byte of the next draw.
fn random_byte(stream: &mut SplitMix64) -> u8 {
    stream.next_u64().to_le_bytes()[0]
}
