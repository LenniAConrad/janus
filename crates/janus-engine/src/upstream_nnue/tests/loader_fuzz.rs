//! Seeded mutation fuzz of [`UpstreamNnue::from_bytes`] (`JAN-FUZZ-05`).

use super::*;
use crate::loader_error::mutation::{sweep_prefix, PrefixSeed};
use crate::small_nnue::write_leb128_block;
use crate::split_mix::SplitMix64;

/// Used for a `CURRENT/BIG` prefix seed: the header, the 1,024 transformer
/// biases drawn across the whole `i16` range, so that their LEB128 codes
/// take one to three bytes, and the first 512 bytes of the threat weights,
/// where the file is cut.
///
/// # Returns
///
/// The seed and the offsets of its description and bias-block lengths.
fn prefix_seed() -> PrefixSeed {
    let mut stream = SplitMix64::new(0x4655_5a5a_5550_5354);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&UPSTREAM_VERSION.to_le_bytes());
    bytes.extend_from_slice(&current_big_network_hash().to_le_bytes());
    let description = b"JAN-FUZZ-05 CURRENT/BIG prefix";
    let mut length_fields = vec![bytes.len()];
    bytes.extend_from_slice(&u32::try_from(description.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(description);
    bytes.extend_from_slice(&current_big_feature_hash().to_le_bytes());
    length_fields.push(bytes.len() + LEB128_MAGIC.len());
    let biases: Vec<i32> = (0..TRANSFORMED_DIMENSIONS)
        .map(|_| i32::try_from(stream.below(1 << 16)).unwrap() - (1 << 15))
        .collect();
    write_leb128_block(&mut bytes, biases);
    bytes.extend((0..512).map(|_| stream.next_u64().to_le_bytes()[0]));
    PrefixSeed {
        bytes,
        length_fields,
    }
}

/// Used for proving that a damaged `CURRENT/BIG` file is refused with a
/// diagnostic rather than a panic: every cut of the prefix seed, its two
/// length fields forced to boundary values, and ten thousand random edits.
#[test]
fn mutated_prefixes_are_refused_without_a_panic() {
    let tally = sweep_prefix(&prefix_seed(), 0x5550_5354_5245_414d, |bytes| {
        UpstreamNnue::from_bytes(bytes)
            .map(drop)
            .map_err(|error| format!("{:?}: {}", error.kind(), error.message()))
    });
    assert_eq!(
        tally.cut,
        "InvalidFormat: Stockfish NNUE ended while reading threat weights"
    );
    assert!(tally.at_cut >= 1_000 && tally.earlier >= 1_000, "{tally:?}");
}
