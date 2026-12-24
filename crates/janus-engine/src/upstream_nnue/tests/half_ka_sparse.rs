//! HalfKA refresh caches, header detection, sparse and direct first-layer propagation checks.

use super::*;

/// Used for verifying that propagating a padded row equals the logical
/// dot product even when the serialized padding carries nonzero weights.
///
/// This is the whole argument for running FC1 over its stride instead of
/// its logical width: the padding lanes of the input are zero, so those
/// weights contribute nothing regardless of what the stream held there.
/// The saving is one vector step per output row instead of a
/// fourteen-element scalar tail.
#[test]
fn padded_affine_propagation_ignores_nonzero_padding_weights() {
    const LOGICAL: usize = L2 * 2;
    let mut weights = vec![0_u8; L3 * FC1_PADDED_INPUT_DIMENSIONS];
    for (index, weight) in weights.iter_mut().enumerate() {
        // Fill every serialized byte, padding included, with a value that
        // is nonzero and spans the signed range.
        *weight = ((index * 37 % 255) as i32 - 127) as i8 as u8;
    }
    let layer = AffineLayer {
        input_dimensions: LOGICAL,
        padded_input_dimensions: FC1_PADDED_INPUT_DIMENSIONS,
        output_dimensions: L3,
        biases: (0..L3).map(|row| row as i32 * 11 - 40).collect(),
        weights,
    };
    assert!(
        (LOGICAL..FC1_PADDED_INPUT_DIMENSIONS).any(|lane| layer.weights[lane] as i8 != 0),
        "the fixture must actually exercise nonzero padding weights"
    );

    let mut padded = [0_i32; FC1_PADDED_INPUT_DIMENSIONS];
    for (index, lane) in padded[..LOGICAL].iter_mut().enumerate() {
        *lane = (index as i32 * 13) % 128;
    }
    let mut actual = [0_i32; L3];
    layer.forward_into(&padded, &mut actual);

    for (row, &lane_output) in actual.iter().enumerate() {
        let base = row * FC1_PADDED_INPUT_DIMENSIONS;
        let expected = layer.biases[row].wrapping_add((0..LOGICAL).fold(0_i32, |sum, lane| {
            sum.wrapping_add(i32::from(layer.weights[base + lane] as i8).wrapping_mul(padded[lane]))
        }));
        assert_eq!(lane_output, expected, "row {row}");
    }
}

/// Used for verifying that both rebuild and incremental dense tails
/// retain cancellation between accepted signed biases before saturating
/// the final positional score.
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
        let mut bytes = Vec::new();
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
        let stack = Architecture::read(&mut Cursor::new(&bytes)).unwrap();
        assert_eq!(
            stack.propagate(&SparseTransformedFeatures::new()),
            expected,
            "rebuild: forward {forward}, output {output}"
        );
        let mut fc0 = [0; FC0_OUTPUT_DIMENSIONS];
        fc0[L2] = forward;
        assert_eq!(
            stack.propagate_fc0(&fc0),
            expected,
            "incremental: forward {forward}, output {output}"
        );
    }
}

/// Used for verifying that impossible upstream-state capacity is rejected
/// without reaching an infallible vector initialization path.
#[test]
fn fallible_search_state_vector_refuses_capacity_overflow() {
    assert_eq!(
        try_initialized_vec::<u64, _>(usize::MAX, || 0),
        Err(SearchStateError::ResourceExhausted)
    );
}

/// Used for verifying the computed CURRENT/BIG hashes against the
/// pinned local model header.
#[test]
fn current_big_hashes_match_the_local_model_header() {
    assert_eq!(current_big_feature_hash(), 0x6165_ddc9);
    assert_eq!(current_big_arch_hash(), 0x6333_7116);
    assert_eq!(current_big_network_hash(), 0x0256_acdf);
}

/// Used for verifying that header detection accepts only the exact
/// four-byte version prefix.
#[test]
fn fused_half_ka_delta_matches_sequential_quiet_and_capture_updates() {
    let parent = [100_i16; TRANSFORMED_DIMENSIONS];
    let removed = [7_i16; TRANSFORMED_DIMENSIONS];
    let added = [-3_i16; TRANSFORMED_DIMENSIONS];
    let captured = [5_i16; TRANSFORMED_DIMENSIONS];
    let mut quiet = [0_i16; TRANSFORMED_DIMENSIONS];
    write_half_ka_accumulator_delta(&mut quiet, &parent, &removed, &added, None);
    assert_eq!(quiet, [90; TRANSFORMED_DIMENSIONS]);
    let mut capture = [0_i16; TRANSFORMED_DIMENSIONS];
    write_half_ka_accumulator_delta(&mut capture, &parent, &removed, &added, Some(&captured));
    assert_eq!(capture, [85; TRANSFORMED_DIMENSIONS]);

    let parent_psqt = [1_000_i64; LAYER_STACKS];
    let removed_psqt = [20_i32; LAYER_STACKS];
    let added_psqt = [-30_i32; LAYER_STACKS];
    let captured_psqt = [10_i32; LAYER_STACKS];
    let mut quiet_psqt = [0_i64; LAYER_STACKS];
    write_half_ka_psqt_delta(
        &mut quiet_psqt,
        &parent_psqt,
        &removed_psqt,
        &added_psqt,
        None,
    );
    assert_eq!(quiet_psqt, [950; LAYER_STACKS]);
    let mut capture_psqt = [0_i64; LAYER_STACKS];
    write_half_ka_psqt_delta(
        &mut capture_psqt,
        &parent_psqt,
        &removed_psqt,
        &added_psqt,
        Some(&captured_psqt),
    );
    assert_eq!(capture_psqt, [940; LAYER_STACKS]);
}

/// Used for verifying that the empty-cache first-use path reproduces a
/// cold rebuild bit-for-bit and that an unchanged board is a zero-delta
/// cache hit.
#[test]
fn half_ka_refresh_cache_first_use_matches_cold_rebuild() {
    let transformer = synthetic_half_ka_transformer(0x9E37_79B9_7F4A_7C15);
    let mut cache = HalfKaRefreshCache::new(&transformer.biases);
    let position = Position::from_fen(PROFILE_POSITIONS[1].1).unwrap();
    let board = stockfish_board(&position);
    let piece_count = board.pieces().filter(|&piece| piece != 0).count();

    let mut cached_slot = HalfKaSlot::new();
    let mut cold_slot = HalfKaSlot::new();
    for perspective in [WHITE, BLACK] {
        let changed = transformer.refresh_half_ka_perspective_cached(
            &mut cached_slot,
            &board,
            perspective,
            &mut cache,
        );
        assert_eq!(changed, piece_count, "first use adds every piece once");
        transformer.refresh_half_ka_perspective_from_board(&mut cold_slot, &board, perspective);
        assert_eq!(
            cached_slot.accumulation[perspective],
            cold_slot.accumulation[perspective]
        );
        assert_eq!(cached_slot.psqt[perspective], cold_slot.psqt[perspective]);
    }

    for perspective in [WHITE, BLACK] {
        let mut repeat_slot = HalfKaSlot::new();
        let changed = transformer.refresh_half_ka_perspective_cached(
            &mut repeat_slot,
            &board,
            perspective,
            &mut cache,
        );
        assert_eq!(changed, 0, "an unchanged board must be a pure cache hit");
        assert_eq!(
            repeat_slot.accumulation[perspective],
            cold_slot.accumulation[perspective]
        );
        assert_eq!(repeat_slot.psqt[perspective], cold_slot.psqt[perspective]);
    }
}

/// Used for verifying that cached refreshes equal cold rebuilds
/// bit-for-bit across seeded random walks whose kings recross bucket
/// and mirror boundaries, so warm entries are re-diffed against changed
/// boards.
#[test]
fn half_ka_refresh_cache_matches_cold_rebuild_on_seeded_king_walks() {
    let transformer = synthetic_half_ka_transformer(0x1234_5678_9ABC_DEF1);
    let walks = [
        ("8/8/4k3/8/8/4K3/8/R6r w - - 0 1", 0x0123_4567_89AB_CDEF_u64),
        ("4k3/8/8/3pP3/8/8/8/4K2R w K - 0 1", 0xDEAD_BEEF_CAFE_F00D),
        (PROFILE_POSITIONS[1].1, 0x0F1E_2D3C_4B5A_6978),
    ];
    let mut warm_refreshes = 0_usize;
    let mut bucket_crossings = 0_usize;
    for (fen, mut random) in walks {
        let mut cache = HalfKaRefreshCache::new(&transformer.biases);
        let mut position = Position::from_fen(fen).unwrap();
        let mut previous_kings = [
            find_king(&stockfish_board(&position), WHITE),
            find_king(&stockfish_board(&position), BLACK),
        ];
        for _ply in 0..96 {
            let legal = position.legal_moves();
            if legal.is_empty() {
                break;
            }
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let king_moves: Vec<Move> = legal
                .iter()
                .copied()
                .filter(|mv| {
                    position
                        .piece_at(mv.from())
                        .is_some_and(|piece| piece.kind == PieceKind::King)
                })
                .collect();
            let pool: &[Move] = if king_moves.is_empty() || random % 4 == 0 {
                &legal
            } else {
                &king_moves
            };
            let mv = pool[(random as usize) % pool.len()];
            position.make_move(mv).unwrap();

            let board = stockfish_board(&position);
            let mut cached_slot = HalfKaSlot::new();
            let mut cold_slot = HalfKaSlot::new();
            for perspective in [WHITE, BLACK] {
                let king_square = find_king(&board, perspective);
                let flip = 56 * perspective;
                if king_bucket(king_square ^ flip)
                    != king_bucket(previous_kings[perspective] ^ flip)
                {
                    bucket_crossings += 1;
                }
                previous_kings[perspective] = king_square;
                if cache
                    .entry_mut(perspective, king_square)
                    .board
                    .iter()
                    .any(|&piece| piece != 0)
                {
                    warm_refreshes += 1;
                }
                transformer.refresh_half_ka_perspective_cached(
                    &mut cached_slot,
                    &board,
                    perspective,
                    &mut cache,
                );
                transformer.refresh_half_ka_perspective_from_board(
                    &mut cold_slot,
                    &board,
                    perspective,
                );
                assert_eq!(
                    cached_slot.accumulation[perspective], cold_slot.accumulation[perspective],
                    "walk {fen} diverged for perspective {perspective}"
                );
                assert_eq!(
                    cached_slot.psqt[perspective], cold_slot.psqt[perspective],
                    "walk {fen} PSQT diverged for perspective {perspective}"
                );
            }
        }
    }
    assert!(
        warm_refreshes > 0,
        "seeded walks must revisit warm cache entries"
    );
    assert!(
        bucket_crossings > 0,
        "seeded walks must cross king-bucket boundaries"
    );
}

/// Used for verifying that a freshly constructed cache is completely
/// cold: every entry is bias-seeded over an empty board, which is the
/// state [`UpstreamNnueSearchState::try_new`] rebuilds on every
/// `begin_search`.
#[test]
fn half_ka_refresh_cache_reset_state_is_bias_seeded_and_empty() {
    let transformer = synthetic_half_ka_transformer(0xFEED_FACE_1357_9BDF);
    let mut expected = [0_i16; TRANSFORMED_DIMENSIONS];
    expected.copy_from_slice(&transformer.biases);

    let mut polluted = HalfKaRefreshCache::new(&transformer.biases);
    let position = Position::from_fen(PROFILE_POSITIONS[2].1).unwrap();
    let board = stockfish_board(&position);
    let mut slot = HalfKaSlot::new();
    for perspective in [WHITE, BLACK] {
        transformer.refresh_half_ka_perspective_cached(
            &mut slot,
            &board,
            perspective,
            &mut polluted,
        );
    }
    assert!(
        polluted
            .entries
            .iter()
            .any(|entry| entry.board.iter().any(|&piece| piece != 0)),
        "the polluted cache must hold at least one warm entry"
    );

    let fresh = HalfKaRefreshCache::new(&transformer.biases);
    assert_eq!(fresh.entries.len(), HALF_KA_REFRESH_CACHE_ENTRIES);
    for entry in &fresh.entries {
        assert_eq!(entry.accumulation, expected);
        assert_eq!(entry.psqt, [0_i64; LAYER_STACKS]);
        assert_eq!(entry.board, [0_u8; 64]);
    }
}

#[test]
fn stockfish_header_detection_is_exact() {
    assert!(UpstreamNnue::has_upstream_header(
        &UPSTREAM_VERSION.to_le_bytes()
    ));
    assert!(!UpstreamNnue::has_upstream_header(&[0; 3]));
    assert!(!UpstreamNnue::has_upstream_header(b"NNUE"));
}

/// Used for verifying that a foreign architecture hash is rejected
/// with the dedicated error kind.
#[test]
fn unsupported_architecture_is_not_silently_accepted() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&UPSTREAM_VERSION.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    let error = UpstreamNnue::from_bytes(&bytes).unwrap_err();
    assert_eq!(error.kind(), UpstreamNnueErrorKind::UnsupportedArchitecture);
}

/// Used for verifying signed LEB128 decoding, range checking, and
/// exact block consumption.
#[test]
fn signed_leb_decoding_checks_range_and_exact_eof() {
    let mut reader = LebReader::new(&[0x7f, 0x00]);
    assert_eq!(reader.read_signed("test", 0).unwrap(), -1);
    assert_eq!(reader.read_signed("test", 1).unwrap(), 0);
    reader.finish("test").unwrap();

    let mut too_long = LebReader::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0]);
    assert!(too_long.read_signed("test", 0).is_err());
}

/// Check all short encodings, including redundant sign groups. A one-byte
/// value must leave its neighbor intact even if that byte is a continuation.
#[test]
fn signed_leb_short_encodings_preserve_the_next_value() {
    for first in 0..=u8::MAX {
        for second in 0..128 {
            let bytes = [first, second, 0x7f];
            let mut reader = LebReader::new(&bytes);
            let signed = |byte: u8| (i32::from(byte) << 25) >> 25;
            if first < 128 {
                assert_eq!(reader.read_signed("pair", 0).unwrap(), signed(first));
                assert_eq!(reader.read_signed("pair", 1).unwrap(), signed(second));
            } else {
                let expected = signed(second) * 128 + i32::from(first & 127);
                assert_eq!(reader.read_signed("pair", 0).unwrap(), expected);
            }
            assert_eq!(reader.read_signed("pair", 2).unwrap(), -1);
            reader.finish("pair").unwrap();
        }
    }
    let mut reader = LebReader::new(&[1, 0x80]);
    assert_eq!(reader.read_signed("pair", 0).unwrap(), 1);
    let error = reader.read_signed("pair", 1).unwrap_err();
    assert!(error.message().contains("element 1"));
}

/// Check every signed weight, including both sign boundaries of each
/// single-byte group and every possible length of the scalar tail.
#[test]
fn leb_i16_decodes_all_weights_and_short_tails() {
    let weights: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    let mut bytes = Vec::new();
    crate::small_nnue::write_leb128_block(&mut bytes, weights.iter().copied().map(i32::from));
    let mut cursor = Cursor::new(&bytes);
    assert_eq!(
        cursor.read_leb_i16_array(weights.len(), "test").unwrap(),
        weights
    );
    assert!(cursor.is_at_end());

    for len in 0..=23 {
        let expected: Vec<i16> = [-64, 63, 0, -1].into_iter().cycle().take(len).collect();
        let mut block = Vec::new();
        crate::small_nnue::write_leb128_block(&mut block, expected.iter().copied().map(i32::from));
        assert_eq!(
            Cursor::new(&block).read_leb_i16_array(len, "test").unwrap(),
            expected
        );
    }
}

/// Exercise a continuation at each byte of a group and check that a
/// fallback preserves both the input offset and diagnostic element index.
#[test]
fn leb_i16_handles_mixed_groups_and_malformed_tails() {
    let decode = |payload: &[u8], count| {
        let mut bytes = LEB128_MAGIC.to_vec();
        bytes.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(payload);
        Cursor::new(&bytes).read_leb_i16_array(count, "mixed")
    };
    for index in 8..16 {
        let mut bytes = vec![63; index];
        bytes.extend_from_slice(&[0xff, 0x7f]); // non-minimal -1
        bytes.extend_from_slice(&[64; 8]);
        let mut expected = vec![63; index];
        expected.push(-1);
        expected.extend_from_slice(&[-64; 8]);
        assert_eq!(decode(&bytes, expected.len()).unwrap(), expected);
    }
    let mut bytes = vec![0; 8];
    bytes.push(128);
    assert!(decode(&bytes, 9)
        .unwrap_err()
        .message()
        .contains("element 8"));
    assert!(decode(&bytes, 8).is_err());
    bytes.extend_from_slice(&[128, 2]); // 32,768
    assert!(decode(&bytes, 9)
        .unwrap_err()
        .message()
        .contains("mixed[8]"));
    bytes.extend_from_slice(&[0; 8]);
    assert!(decode(&bytes, 17)
        .unwrap_err()
        .message()
        .contains("mixed[8]"));
}

/// Used for verifying that both LEB128 array readers refuse a block with
/// fewer bytes than elements as truncation before reserving the element
/// count, and still decode a block of exactly one byte per element.
#[test]
fn leb_arrays_refuse_a_block_shorter_than_their_count_before_reserving() {
    let mut bytes = LEB128_MAGIC.to_vec();
    bytes.extend_from_slice(&2_i32.to_le_bytes());
    bytes.extend_from_slice(&[0x01, 0x7f]);

    // `usize::MAX` elements cannot be reserved, so reaching the reserve
    // would report a resource limit rather than truncation.
    let short_i16 = Cursor::new(&bytes)
        .read_leb_i16_array(usize::MAX, "test")
        .unwrap_err();
    assert_eq!(short_i16.kind(), UpstreamNnueErrorKind::InvalidFormat);
    assert!(short_i16.message().contains("2 bytes cannot hold"));
    let short_i32 = Cursor::new(&bytes)
        .read_leb_i32_array(3, "test")
        .unwrap_err();
    assert_eq!(short_i32.kind(), UpstreamNnueErrorKind::InvalidFormat);
    assert!(short_i32.message().contains("2 bytes cannot hold 3"));

    let mut exact = Cursor::new(&bytes);
    assert_eq!(exact.read_leb_i16_array(2, "test").unwrap(), vec![1, -1]);
    assert!(exact.is_at_end());
    let mut exact = Cursor::new(&bytes);
    assert_eq!(exact.read_leb_i32_array(2, "test").unwrap(), vec![1, -1]);
}

/// Used for verifying start-position `HalfKA` features against the
/// Java oracle's count and index bounds.
#[test]
fn half_ka_start_position_features_match_java_oracle() {
    let position = Position::default();
    let board = stockfish_board(&position);
    let features = active_half_ka(&board, WHITE);
    assert_eq!(features.as_slice().len(), 32);
    assert_eq!(features.as_slice().iter().copied().min(), Some(21_832));
    assert_eq!(features.as_slice().iter().copied().max(), Some(22_524));
}

/// Used for verifying that sparse collection keeps only nonzero
/// clipped products in dense-lane order.
#[test]
fn transformed_features_collect_only_nonzero_lanes_in_dense_order() {
    let mut first = [0_i32; TRANSFORMED_DIMENSIONS];
    first[0] = 255;
    first[HALF_TRANSFORMED_DIMENSIONS] = 255;
    first[1] = 1;
    first[HALF_TRANSFORMED_DIMENSIONS + 1] = 255;
    first[17] = 128;
    first[HALF_TRANSFORMED_DIMENSIONS + 17] = 128;

    let mut second = [0_i32; TRANSFORMED_DIMENSIONS];
    second[3] = 64;
    second[HALF_TRANSFORMED_DIMENSIONS + 3] = 16;

    let mut sparse = SparseTransformedFeatures::new();
    write_perspective_features(&mut sparse, 0, &first);
    write_perspective_features(&mut sparse, HALF_TRANSFORMED_DIMENSIONS, &second);

    assert_eq!(
        sparse.iter().collect::<Vec<_>>(),
        vec![(0, 127), (17, 32), (515, 2)]
    );
}

/// Used for verifying that transposed sparse FC0 propagation matches
/// the dense row-major layer exactly.
#[test]
fn sparse_fc0_matches_dense_row_major_propagation_exactly() {
    let mut weights = vec![0_u8; FC0_OUTPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS];
    for output in 0..FC0_OUTPUT_DIMENSIONS {
        for input in 0..TRANSFORMED_DIMENSIONS {
            weights[output * TRANSFORMED_DIMENSIONS + input] = test_fc0_weight(output, input);
        }
    }
    let dense_layer = AffineLayer {
        input_dimensions: TRANSFORMED_DIMENSIONS,
        padded_input_dimensions: TRANSFORMED_DIMENSIONS,
        output_dimensions: FC0_OUTPUT_DIMENSIONS,
        biases: (0..FC0_OUTPUT_DIMENSIONS)
            .map(|index| index as i32 * 7 - 101)
            .collect(),
        weights,
    };
    let mut dense_input = [0_i32; TRANSFORMED_DIMENSIONS];
    for (index, value) in [
        (0, 127),
        (1, 3),
        (31, 81),
        (32, 9),
        (511, 64),
        (512, 1),
        (777, 126),
        (1023, 42),
    ] {
        dense_input[index] = value;
    }
    let mut expected = [0_i32; FC0_OUTPUT_DIMENSIONS];
    dense_layer.forward_into(&dense_input, &mut expected);

    let sparse_layer = SparseAffineLayer::from_row_major(dense_layer).unwrap();
    let mut sparse_input = SparseTransformedFeatures::new();
    for (index, &value) in dense_input.iter().enumerate() {
        sparse_input.push_nonzero(index, value);
    }
    let mut actual = [0_i32; FC0_OUTPUT_DIMENSIONS];
    sparse_layer.forward_sparse_into(&sparse_input, &mut actual);

    assert_eq!(actual, expected);
    for (output, input) in [(0, 0), (31, 1), (7, 512), (19, 1023)] {
        assert_eq!(
            sparse_layer.input_major_weights[input * FC0_OUTPUT_DIMENSIONS + output],
            test_fc0_weight(output, input)
        );
    }
}

/// Used for verifying that direct combined-perspective accumulation
/// matches the sparse FC0 oracle for both perspectives.
#[test]
fn direct_combined_fc0_matches_sparse_oracle_across_both_perspectives() {
    let mut weights = vec![0_u8; FC0_OUTPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS];
    for output in 0..FC0_OUTPUT_DIMENSIONS {
        for input in 0..TRANSFORMED_DIMENSIONS {
            weights[output * TRANSFORMED_DIMENSIONS + input] = test_fc0_weight(output, input);
        }
    }
    let biases: Vec<i32> = (0..FC0_OUTPUT_DIMENSIONS)
        .map(|index| index as i32 * 11 - 173)
        .collect();
    let layer = SparseAffineLayer::from_row_major(AffineLayer {
        input_dimensions: TRANSFORMED_DIMENSIONS,
        padded_input_dimensions: TRANSFORMED_DIMENSIONS,
        output_dimensions: FC0_OUTPUT_DIMENSIONS,
        biases: biases.clone(),
        weights,
    })
    .unwrap();

    let mut first_psq = [0_i32; TRANSFORMED_DIMENSIONS];
    let mut first_threats = [0_i32; TRANSFORMED_DIMENSIONS];
    first_psq[0] = 300;
    first_threats[0] = 10;
    first_psq[HALF_TRANSFORMED_DIMENSIONS] = 255;
    first_psq[1] = -300;
    first_threats[1] = 20;
    first_psq[HALF_TRANSFORMED_DIMENSIONS + 1] = 255;
    first_psq[2] = 64;
    first_psq[HALF_TRANSFORMED_DIMENSIONS + 2] = 16;
    first_psq[3] = 1;
    first_psq[HALF_TRANSFORMED_DIMENSIONS + 3] = 255;
    first_psq[HALF_TRANSFORMED_DIMENSIONS - 1] = 128;
    first_psq[TRANSFORMED_DIMENSIONS - 1] = 128;

    let mut second_psq = [0_i32; TRANSFORMED_DIMENSIONS];
    let mut second_threats = [0_i32; TRANSFORMED_DIMENSIONS];
    second_psq[4] = 200;
    second_threats[4] = 100;
    second_psq[HALF_TRANSFORMED_DIMENSIONS + 4] = 254;
    second_psq[17] = 256;
    second_psq[HALF_TRANSFORMED_DIMENSIONS + 17] = 3;
    second_psq[HALF_TRANSFORMED_DIMENSIONS - 1] = 64;
    second_psq[TRANSFORMED_DIMENSIONS - 1] = 64;

    let mut sparse = SparseTransformedFeatures::new();
    write_combined_perspective_features(&mut sparse, 0, &first_psq, &first_threats);
    write_combined_perspective_features(
        &mut sparse,
        HALF_TRANSFORMED_DIMENSIONS,
        &second_psq,
        &second_threats,
    );
    assert_eq!(
        sparse.iter().collect::<Vec<_>>(),
        vec![(0, 127), (2, 2), (511, 32), (516, 126), (529, 1), (1023, 8)]
    );
    let mut expected = [0_i32; FC0_OUTPUT_DIMENSIONS];
    layer.forward_sparse_into(&sparse, &mut expected);

    let mut actual = [0_i32; FC0_OUTPUT_DIMENSIONS];
    layer.initialize_output(&mut actual);
    assert_eq!(actual.as_slice(), biases.as_slice());
    layer.accumulate_combined_perspective(
        &mut actual,
        0,
        &narrowed(&first_psq),
        &narrowed(&first_threats),
    );
    layer.accumulate_combined_perspective(
        &mut actual,
        HALF_TRANSFORMED_DIMENSIONS,
        &narrowed(&second_psq),
        &narrowed(&second_threats),
    );

    assert_eq!(actual, expected);
    assert_ne!(actual.as_slice(), biases.as_slice());
}

/// Used for verifying both sparse FC0 paths at the density edges the
/// nonzero-lane scan must handle.
///
/// Covers no active lanes, every lane active, and exactly one active
/// lane, comparing the direct combined-perspective accumulation and
/// the sparse feature collection against the dense row-major oracle.
#[test]
fn sparse_fc0_density_edges_match_the_dense_oracle() {
    let mut weights = vec![0_u8; FC0_OUTPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS];
    for output in 0..FC0_OUTPUT_DIMENSIONS {
        for input in 0..TRANSFORMED_DIMENSIONS {
            weights[output * TRANSFORMED_DIMENSIONS + input] = test_fc0_weight(output, input);
        }
    }
    let biases: Vec<i32> = (0..FC0_OUTPUT_DIMENSIONS)
        .map(|index| index as i32 * 13 - 59)
        .collect();
    let make_layer = || AffineLayer {
        input_dimensions: TRANSFORMED_DIMENSIONS,
        padded_input_dimensions: TRANSFORMED_DIMENSIONS,
        output_dimensions: FC0_OUTPUT_DIMENSIONS,
        biases: biases.clone(),
        weights: weights.clone(),
    };
    let dense = make_layer();
    let layer = SparseAffineLayer::from_row_major(make_layer()).unwrap();

    let zero = [0_i32; TRANSFORMED_DIMENSIONS];
    let saturated = [255_i32; TRANSFORMED_DIMENSIONS];
    let mut single = [0_i32; TRANSFORMED_DIMENSIONS];
    single[37] = 300;
    single[37 + HALF_TRANSFORMED_DIMENSIONS] = 90;

    for (name, first, second, expected_nonzero) in [
        ("all_zero", &zero, &zero, 0_usize),
        (
            "all_nonzero",
            &saturated,
            &saturated,
            TRANSFORMED_DIMENSIONS,
        ),
        ("single_lane", &single, &zero, 1),
    ] {
        let mut dense_input = [0_i32; TRANSFORMED_DIMENSIONS];
        for (offset, accumulation) in [(0, first), (HALF_TRANSFORMED_DIMENSIONS, second)] {
            for index in 0..HALF_TRANSFORMED_DIMENSIONS {
                let left = accumulation[index].clamp(0, 255);
                let right = accumulation[index + HALF_TRANSFORMED_DIMENSIONS].clamp(0, 255);
                dense_input[offset + index] = (left * right) / 512;
            }
        }
        let mut expected = [0_i32; FC0_OUTPUT_DIMENSIONS];
        dense.forward_into(&dense_input, &mut expected);

        let mut direct = [0_i32; FC0_OUTPUT_DIMENSIONS];
        layer.initialize_output(&mut direct);
        layer.accumulate_combined_perspective(&mut direct, 0, &narrowed(first), &narrowed(&zero));
        layer.accumulate_combined_perspective(
            &mut direct,
            HALF_TRANSFORMED_DIMENSIONS,
            &narrowed(second),
            &narrowed(&zero),
        );
        assert_eq!(direct, expected, "{name} direct combined accumulation");

        let mut features = SparseTransformedFeatures::new();
        write_perspective_features(&mut features, 0, first);
        write_perspective_features(&mut features, HALF_TRANSFORMED_DIMENSIONS, second);
        assert_eq!(features.len, expected_nonzero, "{name} collected lanes");
        let mut sparse = [0_i32; FC0_OUTPUT_DIMENSIONS];
        layer.forward_sparse_into(&features, &mut sparse);
        assert_eq!(sparse, expected, "{name} sparse propagation");
    }
}

/// A short first half must not shift the second half's weights or the
/// high factors of the product. The last output can be the sole consumer.
#[test]
fn fc0_skips_only_provably_unused_trailing_quads() {
    const HALF: usize = HALF_TRANSFORMED_DIMENSIONS;
    for (first, second) in [(0, 0), (0, 1), (3, 5), (128, 128), (129, 511), (512, 0)] {
        let mut weights = vec![0_u8; FC0_OUTPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS];
        let last = (FC0_OUTPUT_DIMENSIONS - 1) * TRANSFORMED_DIMENSIONS;
        if first > 0 {
            weights[last + first - 1] = 3;
        }
        if second > 0 {
            weights[last + HALF + second - 1] = 255;
        }
        let dense = AffineLayer {
            input_dimensions: TRANSFORMED_DIMENSIONS,
            padded_input_dimensions: TRANSFORMED_DIMENSIONS,
            output_dimensions: FC0_OUTPUT_DIMENSIONS,
            biases: vec![i32::MAX; FC0_OUTPUT_DIMENSIONS],
            weights,
        };
        let mut input = [32; TRANSFORMED_DIMENSIONS];
        input[HALF..].fill(48);
        let mut expected = [0; FC0_OUTPUT_DIMENSIONS];
        dense.forward_into(&input, &mut expected);
        let layer = SparseAffineLayer::from_row_major(dense).unwrap();
        let mut actual = [0; FC0_OUTPUT_DIMENSIONS];
        layer.initialize_output(&mut actual);
        for (offset, high) in [(0, 128), (HALF, 192)] {
            let mut psq = [128; TRANSFORMED_DIMENSIONS];
            psq[HALF..].fill(high);
            layer.accumulate_combined_perspective(
                &mut actual,
                offset,
                &psq,
                &[0; TRANSFORMED_DIMENSIONS],
            );
        }
        assert_eq!(actual, expected, "widths {first} and {second}");
    }
}

/// Used for verifying that an incomplete serialized FC0 matrix is
/// rejected as invalid format.
#[test]
fn sparse_fc0_rejects_inconsistent_serialized_layout() {
    let malformed = AffineLayer {
        input_dimensions: TRANSFORMED_DIMENSIONS,
        padded_input_dimensions: TRANSFORMED_DIMENSIONS,
        output_dimensions: FC0_OUTPUT_DIMENSIONS,
        biases: vec![0; FC0_OUTPUT_DIMENSIONS],
        weights: vec![0; FC0_OUTPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS - 1],
    };
    let error = SparseAffineLayer::from_row_major(malformed)
        .err()
        .expect("an incomplete serialized FC0 matrix must be rejected");
    assert_eq!(error.kind(), UpstreamNnueErrorKind::InvalidFormat);
}
