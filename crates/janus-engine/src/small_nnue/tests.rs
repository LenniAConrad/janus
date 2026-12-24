//! Unit tests for the Stockfish small-architecture network.
//!
//! Covers the `.nnue` container (hash checks, declared shape, byte-exact reserialization of
//! the repository network), the float training model and its quantization round trip,
//! and the analytic-versus-finite-difference gradient checks. Tests that need
//! `models/nn-37f18f62d772-small.nnue` read it from the repository `models/` directory.

use super::*;
use crate::loader_error::mutation::{sweep, Shape};
use crate::upstream_nnue::UpstreamNnueErrorKind;

/// Used for locating the repository's small network.
///
/// # Returns
///
/// The path to `models/nn-37f18f62d772-small.nnue`.
fn repository_small_model_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/nn-37f18f62d772-small.nnue")
}

/// Locates the pinned small network and reports the missing fixture once.
#[track_caller]
fn small_model_or_skip() -> Option<std::path::PathBuf> {
    crate::test_fixtures::fixture_or_skip(
        repository_small_model_path(),
        "place the pinned small Stockfish network there",
    )
}

#[test]
#[ignore = "loads the repository small network; run explicitly in release mode"]
fn fixture_nnue_loads_the_real_small_network_and_ends_exactly() {
    let Some(path) = small_model_or_skip() else {
        return;
    };
    let network = SmallNnue::load(path).expect("the repository small network must load");
    let info = network.info();

    assert_eq!(info.half_ka_dimensions, 22_528);
    assert_eq!(info.transformed_dimensions, 128);
    assert_eq!(info.l2, 15);
    assert_eq!(info.l3, 32);
    assert_eq!(info.buckets, 8);
    // The loader requires exact EOF, so a successful load is itself the
    // proof that every declared dimension is right: one wrong count would
    // leave the cursor short or long and the load would have failed.
    assert!(
        !info.description.is_empty(),
        "the network carries a description"
    );
}

/// Used for verifying that the in-memory entry point applies the file-size
/// limit before parsing or allocating tensors, even when the oversized
/// buffer has an invalid header.
#[test]
fn oversized_memory_image_is_refused_before_header_parsing() {
    let bytes = vec![0; MAX_UPSTREAM_MODEL_BYTES + 1];
    let error = SmallNnue::from_bytes(&bytes).unwrap_err();
    assert_eq!(error.kind(), UpstreamNnueErrorKind::ResourceLimit);
    assert_eq!(
        error.message(),
        format!(
            "Stockfish small NNUE buffer is {} bytes; limit is {MAX_UPSTREAM_MODEL_BYTES}",
            bytes.len()
        )
    );
}

/// Used for verifying that description admission preserves valid UTF-8,
/// including empty/non-ASCII text, and refuses malformed encodings instead
/// of silently changing bytes.
#[test]
fn description_is_valid_utf8_and_round_trips_without_replacement() {
    let network = psqt_fixture(&vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT], 0);
    let original = serialize_network(&network);
    for description in [
        &b""[..],
        "Small NNUE \u{2014} \u{265f}".as_bytes(),
        b"embedded\0nul\nand newline",
        b"\xff",
        b"\xc0\xaf",
        b"\xe2\x82",
        b"\xed\xa0\x80",
    ] {
        let mut bytes = original[..8].to_vec();
        bytes.extend_from_slice(&u32::try_from(description.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(description);
        bytes.extend_from_slice(&original[12..]);
        if let Ok(text) = std::str::from_utf8(description) {
            let reloaded = SmallNnue::from_bytes(&bytes).unwrap();
            assert_eq!(reloaded.info().description, text);
            assert_eq!(serialize_network(&reloaded), bytes);
        } else {
            let error = SmallNnue::from_bytes(&bytes).unwrap_err();
            assert_eq!(error.kind(), UpstreamNnueErrorKind::InvalidFormat);
            assert_eq!(
                error.message(),
                "small network description is not valid UTF-8"
            );
        }
    }
}

#[test]
#[ignore = "loads the repository small network; run explicitly in release mode"]
fn fixture_nnue_serializing_the_real_network_reproduces_its_bytes_exactly() {
    let Some(path) = small_model_or_skip() else {
        return;
    };
    // A trainer is only useful if what it writes can be read back, so the
    // writer has to agree with the reader on every field, every hash and
    // every LEB128 byte. Round-tripping the repository network is the
    // check that settles it, and signed LEB128 is canonical, so the
    // standard is byte-identity rather than equivalence.
    let original = std::fs::read(path).expect("the repository small network must be readable");
    let network = SmallNnue::from_bytes(&original).expect("it must load");
    let written = serialize_network(&network);

    assert_eq!(
        written.len(),
        original.len(),
        "serialized length differs: {} against {}",
        written.len(),
        original.len()
    );
    if let Some(offset) = written.iter().zip(&original).position(|(a, b)| a != b) {
        panic!(
            "serialized byte {offset} differs: {:#04x} against {:#04x}",
            written[offset], original[offset]
        );
    }

    // And it loads again to the same network, which is the property a
    // trainer actually depends on.
    let reloaded = SmallNnue::from_bytes(&written).expect("the written bytes must load");
    let position = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        .expect("fixture fen must parse");
    assert_eq!(reloaded.predict(&position), network.predict(&position));
}

#[test]
#[ignore = "loads the repository small network; run explicitly in release mode"]
fn fixture_nnue_modified_network_preserves_psqt_edit_and_unaffected_score() {
    let Some(path) = small_model_or_skip() else {
        return;
    };
    let mut network = SmallNnue::load(path).expect("the repository small network must load");
    let position = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        .expect("fixture fen must parse");
    let before = network.predict(&position);

    // Change the bucket 0 PSQT weights before serializing the network.
    for index in 0..HALF_KA_DIMENSIONS {
        network.ft_psqt[index * BUCKET_COUNT] /= 2;
    }
    let bytes = serialize_network(&network);
    let reloaded = SmallNnue::from_bytes(&bytes).expect("the modified network must load");
    let after = reloaded.predict(&position);

    assert_eq!(
        reloaded.ft_psqt, network.ft_psqt,
        "the modified tensor must survive the round trip"
    );
    // The start position selects bucket 7, so its score is unchanged;
    // bucket 0 is what moved, and asserting on the tensor rather than on
    // the score is what makes this a test of serialization.
    assert_eq!(before, after, "bucket 7 is untouched by a bucket 0 edit");
}

#[test]
fn signed_leb128_round_trips_the_boundaries() {
    // The encoding is where a writer most easily disagrees with a reader,
    // and the disagreements live at the sign boundaries.
    for value in [
        0_i32,
        1,
        -1,
        63,
        64,
        -64,
        -65,
        127,
        128,
        -128,
        -129,
        8191,
        8192,
        -8192,
        -8193,
        i32::from(i16::MIN),
        i32::from(i16::MAX),
        i32::MIN,
        i32::MAX,
    ] {
        let mut encoded = Vec::new();
        write_signed_leb128(&mut encoded, value);
        let mut decoded = 0_i64;
        let mut shift = 0_u32;
        for (index, byte) in encoded.iter().enumerate() {
            decoded |= i64::from(byte & 0x7f) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                if byte & 0x40 != 0 {
                    decoded |= (!0_i64) << shift;
                }
                assert_eq!(index + 1, encoded.len(), "{value} has trailing bytes");
                break;
            }
        }
        assert_eq!(decoded, i64::from(value), "{value} did not round trip");
    }
}

#[test]
#[ignore = "loads the repository networks; run explicitly in release mode"]
fn fixture_nnue_the_current_big_network_is_refused_by_hash_and_named() {
    let big =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/nn-fcf986aea78a.nnue");
    let Some(big) =
        crate::test_fixtures::fixture_or_skip(big, "place the pinned CURRENT/BIG model there")
    else {
        return;
    };
    let error = SmallNnue::load(&big).expect_err("the CURRENT/BIG network must be refused");
    assert_eq!(error.kind(), UpstreamNnueErrorKind::UnsupportedArchitecture);
    assert!(
        error.message().contains("0256acdf"),
        "the refusal must name the hash it found, got {:?}",
        error.message()
    );
}

#[test]
fn the_header_test_separates_the_two_generations() {
    // Both share the stream version, so only the hash distinguishes them
    // and a version-only test would route a CURRENT/BIG file here.
    let mut small = Vec::new();
    small.extend_from_slice(&UPSTREAM_VERSION.to_le_bytes());
    small.extend_from_slice(&NETWORK_HASH.to_le_bytes());
    assert!(SmallNnue::has_small_header(&small));

    let mut big = Vec::new();
    big.extend_from_slice(&UPSTREAM_VERSION.to_le_bytes());
    big.extend_from_slice(&0x0256_acdf_u32.to_le_bytes());
    assert!(!SmallNnue::has_small_header(&big));

    assert!(!SmallNnue::has_small_header(&small[..7]));
    assert!(!SmallNnue::has_small_header(&[]));
}

#[test]
fn the_declared_dimensions_reproduce_stockfish_own_shape() {
    // Stockfish 17 prints `(22528, 128, 15, 32, 1)` when it loads this
    // file. Pinning that tuple here is what ties the constants to the
    // engine that wrote the network rather than to a guess.
    assert_eq!(
        (HALF_KA_DIMENSIONS, TRANSFORMED_DIMENSIONS, L2, L3, 1),
        (22_528, 128, 15, 32, 1)
    );
    assert_eq!(transformer_hash() ^ architecture_hash(), NETWORK_HASH);
}

/// Used for verifying that accepted signed biases scale without overflow,
/// retaining cancellation before saturating an unrepresentable combined
/// positional score.
#[test]
fn forward_material_handles_full_range_serialized_biases() {
    let cases: [(i32, i32, i32); 14] = [
        (0, 0, 0),
        (1, 0, 1),
        (-1, 0, -1),
        (223_696, 0, 264_207),
        (223_697, 0, 264_209),
        (-223_697, 0, -264_209),
        (i32::MAX, 0, i32::MAX),
        (i32::MIN, 0, i32::MIN),
        (i32::MAX, i32::MIN, 388_914_360),
        (i32::MIN, i32::MAX, -388_914_362),
        (1, i32::MAX, i32::MAX),
        (-1, i32::MIN, i32::MIN),
        (8_128, 17, 9_617),
        (-8_128, -17, -9_617),
    ];
    for (forward, output, expected) in cases {
        let mut bytes = architecture_hash().to_le_bytes().to_vec();
        for (inputs, outputs, lane, bias) in [
            (TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS, L2, forward),
            (L2 * 2, L3, 0, 0),
            (L3, 1, 0, output),
        ] {
            for row in 0..outputs {
                bytes.extend_from_slice(&if row == lane { bias } else { 0 }.to_le_bytes());
            }
            bytes.resize(bytes.len() + inputs.div_ceil(32) * 32 * outputs, 0);
        }
        let stack = SmallLayerStack::read(&mut Cursor::new(&bytes)).unwrap();
        assert_eq!(
            stack.propagate(&[0; TRANSFORMED_DIMENSIONS]),
            expected,
            "forward {forward}, output {output}"
        );
    }
}

/// Used for loading a complete byte image with caller-selected PSQT rows and a
/// constant positional output, without requiring the repository model or float
/// trainer.
pub(super) fn psqt_fixture(weights: &[i32], output: i32) -> SmallNnue {
    SmallNnue::from_bytes(&psqt_model_bytes(weights, output))
        .expect("full-range PSQT weights are admitted")
}

/// Serializes a complete synthetic network without an external fixture.
fn psqt_model_bytes(weights: &[i32], output: i32) -> Vec<u8> {
    let mut bytes = Vec::new();
    for word in [UPSTREAM_VERSION, NETWORK_HASH, 0, transformer_hash()] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    write_leb128_block(
        &mut bytes,
        std::iter::repeat(0).take(TRANSFORMED_DIMENSIONS),
    );
    write_leb128_block(
        &mut bytes,
        std::iter::repeat(0).take(TRANSFORMED_DIMENSIONS * HALF_KA_DIMENSIONS),
    );
    write_leb128_block(&mut bytes, weights.iter().copied());
    for _ in 0..BUCKET_COUNT {
        bytes.extend_from_slice(&architecture_hash().to_le_bytes());
        for (inputs, outputs, bias) in [
            (TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS, 0_i32),
            (L2 * 2, L3, 0),
            (L3, 1, output),
        ] {
            for _ in 0..outputs {
                bytes.extend_from_slice(&bias.to_le_bytes());
            }
            bytes.resize(bytes.len() + inputs.div_ceil(32) * 32 * outputs, 0);
        }
    }
    bytes
}

#[test]
fn complete_synthetic_model_sweep_reaches_the_final_bucket() {
    let seed = psqt_model_bytes(&vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT], 0);
    let mut final_byte_rejected = false;
    let report = sweep(
        "synthetic small NNUE",
        &seed,
        true,
        Shape {
            head_bytes: 16,
            head_word_bytes: 12,
            body_samples: 6,
        },
        |bytes| {
            let result = SmallNnue::from_bytes(bytes);
            if bytes.len() == seed.len() - 1 {
                let error = result.as_ref().unwrap_err();
                assert_eq!(error.kind(), UpstreamNnueErrorKind::InvalidFormat);
                assert!(error.message().contains("ended while reading"), "{error}");
                final_byte_rejected = true;
            }
            result.is_ok()
        },
    );
    assert!(final_byte_rejected);
    assert!(report.cases >= 70 && report.accepted > 0, "{report:?}");
}

#[test]
fn psqt_accumulation_retains_large_cancelling_perspectives() {
    let position = Position::start();
    for weight in [i32::MIN, i32::MAX] {
        let network = psqt_fixture(&vec![weight; HALF_KA_DIMENSIONS * BUCKET_COUNT], 0);
        assert_eq!(
            network.predict_all_buckets(&position),
            ([(0, 0); BUCKET_COUNT], 7)
        );
        assert_eq!(network.predict(&position), 0);
    }
}

#[test]
fn psqt_subtraction_widens_before_scaling_and_preserves_signed_rounding() {
    let position = Position::from_fen("k7/8/8/8/8/8/8/4K2R w - - 0 1").unwrap();
    let (features, bucket) = SmallNnue::active_features(&position);
    assert!(features[0].iter().all(|row| !features[1].contains(row)));
    for (white, black, expected) in [
        (i32::MAX, i32::MIN, 134_217_727),
        (i32::MIN, i32::MAX, -134_217_727),
        (31, 0, 0),
        (32, 0, 1),
        (-31, 0, 0),
        (-32, 0, -1),
    ] {
        let mut weights = vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT];
        for (side, value) in [white, black].into_iter().enumerate() {
            weights[features[side][0] * BUCKET_COUNT..][..BUCKET_COUNT].fill(value);
        }
        let network = psqt_fixture(&weights, 0);
        assert_eq!(
            network.predict_all_buckets(&position),
            ([(expected, 0); BUCKET_COUNT], bucket)
        );
        assert_eq!(network.predict(&position), expected);
    }
}

#[test]
fn psqt_scores_saturate_only_at_the_return_boundary() {
    let mut position =
        Position::from_fen("knbqrbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
    let (features, bucket) = SmallNnue::active_features(&position);
    assert_eq!(features[0].len(), 32);
    assert_eq!(features[1].len(), 32);
    assert!(features[0].iter().all(|row| !features[1].contains(row)));
    for (white, black, output, material, expected) in [
        (i32::MAX, i32::MIN, 0, i32::MAX, i32::MAX),
        (i32::MIN, i32::MAX, 0, i32::MIN, i32::MIN),
        (i32::MAX, 0, i32::MAX, i32::MAX, i32::MAX),
        (i32::MIN, 0, i32::MIN, i32::MIN, i32::MIN),
        (i32::MAX, -65, i32::MIN, i32::MAX, 2_013_265_984),
        (i32::MIN, 65, i32::MAX, i32::MIN, -2_013_265_986),
    ] {
        let mut weights = vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT];
        for (side, value) in [white, black].into_iter().enumerate() {
            for &feature in &features[side] {
                weights[feature * BUCKET_COUNT..][..BUCKET_COUNT].fill(value);
            }
        }
        let network = psqt_fixture(&weights, output);
        assert_eq!(
            network.predict_all_buckets(&position),
            ([(material, output / 16); BUCKET_COUNT], bucket)
        );
        assert_eq!(network.predict(&position), expected);
    }
    position = Position::from_fen("knbqrbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b - - 0 1").unwrap();
    let mut weights = vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT];
    for &feature in &features[0] {
        weights[feature * BUCKET_COUNT..][..BUCKET_COUNT].fill(32);
    }
    assert_eq!(psqt_fixture(&weights, 0).predict(&position), -32);
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the repository's small network makes the loader panic,
/// exhaust memory or accept a file that stops short or runs long.
#[test]
#[ignore = "requires the repository small model"]
fn fixture_slow_corrupted_real_small_network_is_refused_without_panicking() {
    let Some(path) = small_model_or_skip() else {
        return;
    };
    let seed = std::fs::read(path).expect("the small model must exist");
    let report = sweep("small NNUE", &seed, true, Shape::FULL, |bytes| {
        SmallNnue::from_bytes(bytes).is_ok()
    });
    assert!(report.cases > 1_000, "the sweep shrank: {report:?}");
}

/// Used for a small-network prefix seed: the header, the 128 transformer
/// biases drawn across the whole `i16` range, so that their LEB128 codes take
/// one to three bytes, and the transformer-weight block's marker, its full
/// declared length and its first 3,584 bytes, where the file is cut.
///
/// # Returns
///
/// The seed and the offsets of its description and two block lengths.
fn fuzz_prefix_seed() -> crate::loader_error::mutation::PrefixSeed {
    let mut stream = crate::split_mix::SplitMix64::new(0x4655_5a5a_534d_414c);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&UPSTREAM_VERSION.to_le_bytes());
    bytes.extend_from_slice(&NETWORK_HASH.to_le_bytes());
    let description = b"JAN-FUZZ-05 small prefix";
    let mut length_fields = vec![bytes.len()];
    bytes.extend_from_slice(&u32::try_from(description.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(description);
    bytes.extend_from_slice(&transformer_hash().to_le_bytes());
    length_fields.push(bytes.len() + LEB128_MAGIC.len());
    let biases: Vec<i32> = (0..TRANSFORMED_DIMENSIONS)
        .map(|_| i32::try_from(stream.below(1 << 16)).unwrap() - (1 << 15))
        .collect();
    write_leb128_block(&mut bytes, biases);
    bytes.extend_from_slice(LEB128_MAGIC);
    length_fields.push(bytes.len());
    let declared = u32::try_from(TRANSFORMED_DIMENSIONS * HALF_KA_DIMENSIONS).unwrap();
    bytes.extend_from_slice(&declared.to_le_bytes());
    bytes.extend((0..3_584).map(|_| stream.next_u64().to_le_bytes()[0]));
    crate::loader_error::mutation::PrefixSeed {
        bytes,
        length_fields,
    }
}

/// Used for proving that a damaged small network is refused with a diagnostic
/// rather than a panic (`JAN-FUZZ-05`): every cut of the prefix seed, its
/// three length fields forced to boundary values, and ten thousand random
/// edits.
#[test]
fn mutated_prefixes_are_refused_without_a_panic() {
    let tally = crate::loader_error::mutation::sweep_prefix(
        &fuzz_prefix_seed(),
        0x534d_414c_5354_524d,
        |bytes| {
            SmallNnue::from_bytes(bytes)
                .map(drop)
                .map_err(|error| format!("{:?}: {}", error.kind(), error.message()))
        },
    );
    assert_eq!(
        tally.cut,
        "InvalidFormat: Stockfish NNUE ended while reading transformer weights"
    );
    assert!(tally.at_cut >= 1_000 && tally.earlier >= 1_000, "{tally:?}");
}

#[cfg(janus_research_tools)]
include!("training_tests.rs");

#[test]
fn occupied_square_features_preserve_the_board_scan_order() {
    use crate::upstream_nnue::{find_king, half_ka_index, stockfish_board};
    for position in [
        Position::start(),
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1")
            .unwrap(),
        Position::from_fen("8/8/8/8/8/8/8/K6k b - - 0 1").unwrap(),
    ] {
        let board = stockfish_board(&position);
        let (sides, _) = SmallNnue::active_features(&position);
        let us = position.side_to_move().index();
        for (side, color) in sides.iter().zip([us, 1 - us]) {
            let king = find_king(&board, color);
            let expected: Vec<_> = board
                .pieces()
                .enumerate()
                .filter(|(_, piece)| *piece != 0)
                .map(|(square, piece)| half_ka_index(color, square, piece, king))
                .collect();
            assert_eq!(side, &expected);
        }
    }
}

#[test]
#[ignore = "loads the repository small network; run explicitly in release mode"]
fn fixture_nnue_refresh_matches_full_inference_across_games_and_undos() {
    use crate::evaluator::Evaluator;
    use std::sync::Arc;

    let Some(path) = small_model_or_skip() else {
        return;
    };
    let network = Arc::new(SmallNnue::load(path).unwrap());
    let mut evaluator = SmallNnueEvaluator::new(Arc::clone(&network));
    let mut seed = 0x34cf_daaa_u32;
    for _ in 0..24 {
        let mut board = Position::start();
        let mut history = Vec::new();
        for _ in 0..160 {
            let moves = board.legal_moves();
            if moves.is_empty() {
                break;
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let mv = moves[seed as usize % moves.len()];
            let undo = board.make_move(mv).unwrap();
            history.push((mv, undo));
            assert_eq!(evaluator.evaluate(&board), network.predict(&board));
        }
        while let Some((mv, undo)) = history.pop() {
            board.unmake_move(mv, undo);
            assert_eq!(evaluator.evaluate(&board), network.predict(&board));
        }
    }
}

/// Check the two dense layers against file-order dot products. The final
/// padding columns carry nonzero bytes and must contribute exactly zero.
#[test]
#[allow(clippy::cast_possible_truncation)]
fn packed_stacks_match_file_order_with_extreme_biases_and_padding() {
    let mut seed = 0x9032_15c5_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 24) as u8
    };
    for trial in 0..16 {
        let mut bytes = architecture_hash().to_le_bytes().to_vec();
        for (columns, rows) in [
            (TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS),
            (32, L3),
            (L3, 1),
        ] {
            for i in 0..rows {
                let bias = match (trial + i) % 8 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    _ => i32::from(next()) * 37 - 4900,
                };
                bytes.extend_from_slice(&bias.to_le_bytes());
            }
            bytes.extend((0..columns * rows).map(|_| next()));
        }
        let stack = SmallLayerStack::read(&mut Cursor::new(&bytes)).unwrap();
        for _ in 0..32 {
            let input = std::array::from_fn(|_| next() & 127);
            let mut first = [0; FC0_OUTPUT_DIMENSIONS];
            stack.fc0.forward_into(&input.map(i32::from), &mut first);
            let mut hidden = [0; L2 * 2];
            for i in 0..L2 {
                hidden[i] = squared_clipped_relu(first[i]);
                hidden[i + L2] = clipped_relu(first[i]);
            }
            let mut second = [0; L3];
            stack.fc1.forward_into(&hidden, &mut second);
            let output = stack.fc2.forward_single(&second.map(clipped_relu));
            assert_eq!(
                stack.propagate(&input),
                add_forward_material(output, first[L2])
            );
        }
    }
}
