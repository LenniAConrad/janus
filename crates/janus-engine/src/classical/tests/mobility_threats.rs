//! Mobility, outpost, threat and pawn-structure term checks.

use super::*;

/// Used for verifying that opening lines around a bishop increases the
/// mobility term.
#[test]
fn open_lines_increase_piece_mobility() {
    let blocked = Position::from_fen("4k3/8/8/8/8/8/1P1P4/2B1K3 w - - 0 1").unwrap();
    let open = Position::from_fen("4k3/8/8/8/8/1P1P4/8/2B1K3 w - - 0 1").unwrap();
    assert!(Classical::breakdown(&open).mobility > Classical::breakdown(&blocked).mobility);
}

/// Used for verifying that the mobility tables match the Java values and
/// clamp out-of-range counts to their last entry.
///
/// Also verifies that pawns and kings always score zero mobility.
#[test]
fn mobility_tables_match_java_and_clamp_to_their_last_entry() {
    assert_eq!(mobility_scores::<false>(PieceKind::Knight, 6), (10, 18));
    assert_eq!(
        mobility_scores::<false>(PieceKind::Knight, usize::MAX),
        (14, 9)
    );
    assert_eq!(mobility_scores::<false>(PieceKind::Bishop, 13), (34, 40));
    assert_eq!(
        mobility_scores::<false>(PieceKind::Bishop, usize::MAX),
        (34, 40)
    );
    assert_eq!(mobility_scores::<false>(PieceKind::Rook, 13), (32, 57));
    assert_eq!(mobility_scores::<false>(PieceKind::Rook, 14), (31, 49));
    assert_eq!(
        mobility_scores::<false>(PieceKind::Rook, usize::MAX),
        (31, 49)
    );
    assert_eq!(mobility_scores::<false>(PieceKind::Queen, 11), (22, 35));
    assert_eq!(mobility_scores::<false>(PieceKind::Queen, 12), (20, 42));
    assert_eq!(
        mobility_scores::<false>(PieceKind::Queen, usize::MAX),
        (33, 75)
    );
    assert_eq!(mobility_scores::<false>(PieceKind::Pawn, 4), (0, 0));
    assert_eq!(mobility_scores::<false>(PieceKind::King, 4), (0, 0));
}

/// Used for locking STR-297's materialized tables and last-entry clamp.
#[test]
fn mobility_candidate_tables_match_the_frozen_affine_fit() {
    assert_eq!(mobility_scores::<true>(PieceKind::Knight, 0), (-27, -34));
    assert_eq!(mobility_scores::<true>(PieceKind::Knight, 6), (-2, -4));
    assert_eq!(
        mobility_scores::<true>(PieceKind::Knight, usize::MAX),
        (1, -10)
    );
    assert_eq!(mobility_scores::<true>(PieceKind::Bishop, 3), (9, -11));
    assert_eq!(
        mobility_scores::<true>(PieceKind::Bishop, usize::MAX),
        (30, 18)
    );
    assert_eq!(mobility_scores::<true>(PieceKind::Rook, 12), (7, 41));
    assert_eq!(
        mobility_scores::<true>(PieceKind::Rook, usize::MAX),
        (8, 33)
    );
    assert_eq!(mobility_scores::<true>(PieceKind::Queen, 17), (0, 0));
    assert_eq!(mobility_scores::<true>(PieceKind::Queen, 27), (8, 16));
    assert_eq!(
        mobility_scores::<true>(PieceKind::Queen, usize::MAX),
        (8, 16)
    );
    assert_eq!(mobility_scores::<true>(PieceKind::Pawn, 4), (0, 0));
    assert_eq!(mobility_scores::<true>(PieceKind::King, 4), (0, 0));
}

/// Used for locking STR-297's exact MG/EG phase endpoints and symmetric
/// taper.
#[test]
fn mobility_candidate_uses_the_existing_phase_rule() {
    let (middle, ending) = mobility_scores::<true>(PieceKind::Rook, 12);
    let positive = AttackMaps {
        mobility_mg: [middle, 0],
        mobility_eg: [ending, 0],
        ..AttackMaps::default()
    };
    let negative = AttackMaps {
        mobility_mg: [0, middle],
        mobility_eg: [0, ending],
        ..AttackMaps::default()
    };
    assert_eq!(mobility_term(&positive, MAX_PHASE), middle);
    assert_eq!(mobility_term(&positive, 0), ending);
    assert_eq!(
        mobility_term(&positive, MAX_PHASE / 2),
        -mobility_term(&negative, MAX_PHASE / 2)
    );
}

/// Used for proving STR-297 changes only mobility and its contribution
/// to king pressure on top of the STR-280 composed baseline.
#[test]
fn mobility_candidate_is_an_isolated_str280_composition() {
    for fen in [
        "4k3/8/8/8/4R3/8/8/4K3 b - - 0 1",
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w kq - 4 10",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let baseline = Classical::research_mobility_breakdown(&position, false);
        let candidate = Classical::research_mobility_breakdown(&position, true);
        assert_eq!(
            baseline,
            Classical::research_king_danger_breakdown(&position, true)
        );
        assert_eq!(
            candidate,
            ClassicalBreakdown {
                mobility: candidate.mobility,
                king_pressure: candidate.king_pressure,
                ..baseline
            }
        );
        assert_eq!(
            Classical::research_mobility_evaluate_position(&position, false),
            Classical::research_king_danger_evaluate_position(&position, true)
        );
    }
}

/// Used for verifying that STR-297's white-relative mobility delta negates
/// under an exact vertical color reflection.
#[test]
fn mobility_candidate_delta_is_color_symmetric() {
    let white = Position::from_fen("4k3/8/8/8/4R3/8/8/4K3 b - - 0 1").unwrap();
    let black = Position::from_fen("4k3/8/8/4r3/8/8/8/4K3 w - - 0 1").unwrap();
    let white_base = Classical::research_mobility_breakdown(&white, false).mobility;
    let white_candidate = Classical::research_mobility_breakdown(&white, true).mobility;
    let black_base = Classical::research_mobility_breakdown(&black, false).mobility;
    let black_candidate = Classical::research_mobility_breakdown(&black, true).mobility;
    assert_eq!(white_base, -black_base);
    assert_eq!(white_candidate, -black_candidate);
    assert_eq!(
        white_candidate - white_base,
        -(black_candidate - black_base)
    );
}

/// Used for verifying that both colors' starting-position mobility
/// totals match the Java oracle.
#[test]
fn starting_mobility_totals_match_the_java_oracle() {
    let maps = AttackMaps::build_with_mobility::<false>(&Position::start(), false);
    assert_eq!(maps.mobility_mg, [-71, -71]);
    assert_eq!(maps.mobility_eg, [-109, -109]);
}

/// Used for verifying that safe mobility keeps raw blocker squares in
/// the attack union but excludes own pieces and pawn-controlled squares
/// from the mobility count.
#[test]
fn safe_mobility_keeps_raw_blockers_but_excludes_own_and_pawn_control() {
    let position = Position::from_fen("4k3/8/8/3p4/3R1P2/8/8/4K3 w - - 0 1").unwrap();
    let maps = AttackMaps::build_with_mobility::<false>(&position, false);
    let expected = ["d5", "d3", "d2", "d1", "c4", "b4", "a4", "e4", "f4"]
        .into_iter()
        .fold(0_u64, |bits, text| {
            bits | text.parse::<Square>().unwrap().bit()
        });
    assert_eq!(
        maps.by_kind[Color::White.index()][PieceKind::Rook.index()],
        expected
    );
    // f4 is friendly; c4/e4 are controlled by the black pawn on d5.
    // The remaining six targets select the refitted rook table's entry.
    assert_eq!(maps.mobility_mg, [13, 0]);
    assert_eq!(maps.mobility_eg, [28, 0]);
}

/// Used for verifying that the enemy king square stays in the raw attack
/// union but never counts as a safe mobility target.
#[test]
fn safe_mobility_excludes_the_enemy_king() {
    let position = Position::from_fen("4k3/8/8/8/4R3/8/8/4K3 b - - 0 1").unwrap();
    let maps = AttackMaps::build_with_mobility::<false>(&position, false);
    // The e4 rook has twelve safe targets; e8 remains in its raw attack
    // mask but is not a mobility target.
    assert!(maps.attacks("e8".parse().unwrap(), Color::White));
    assert_eq!(maps.mobility_mg, [29, 0]);
    assert_eq!(maps.mobility_eg, [59, 0]);
}

/// Used for verifying that safe mobility is pseudo-legal: pins and
/// non-pawn enemy control do not reduce it, while enemy pawn control
/// does.
#[test]
fn safe_mobility_is_pseudo_legal_and_ignores_non_pawn_control() {
    let pinned = Position::from_fen("k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1").unwrap();
    let pinned_maps = AttackMaps::build_with_mobility::<false>(&pinned, false);
    assert_eq!(pinned_maps.mobility_mg, [10, 29]);
    assert_eq!(pinned_maps.mobility_eg, [18, 59]);

    let bishop_control = Position::from_fen("7k/8/8/8/1b2N3/8/8/K7 w - - 0 1").unwrap();
    let bishop_maps = AttackMaps::build_with_mobility::<false>(&bishop_control, false);
    assert_eq!(bishop_maps.mobility_mg[Color::White.index()], 14);
    assert_eq!(bishop_maps.mobility_eg[Color::White.index()], 9);

    let pawn_control = Position::from_fen("7k/4p3/8/8/4N3/8/8/K7 w - - 0 1").unwrap();
    let pawn_maps = AttackMaps::build_with_mobility::<false>(&pawn_control, false);
    assert_eq!(pawn_maps.mobility_mg[Color::White.index()], 10);
    assert_eq!(pawn_maps.mobility_eg[Color::White.index()], 18);
}

/// Used for verifying that mobility accumulators, the tapered mobility
/// term, and its symmetric rounding are all color symmetric.
#[test]
fn mobility_is_color_symmetric() {
    let white = Position::from_fen("4k3/8/8/8/4R3/8/8/4K3 b - - 0 1").unwrap();
    let black = Position::from_fen("4k3/8/8/4r3/8/8/8/4K3 w - - 0 1").unwrap();
    let white_maps = AttackMaps::build_with_mobility::<false>(&white, false);
    let black_maps = AttackMaps::build_with_mobility::<false>(&black, false);
    assert_eq!(
        white_maps.mobility_mg[Color::White.index()],
        black_maps.mobility_mg[Color::Black.index()]
    );
    assert_eq!(
        white_maps.mobility_eg[Color::White.index()],
        black_maps.mobility_eg[Color::Black.index()]
    );
    assert_eq!(
        Classical::breakdown(&white).mobility,
        -Classical::breakdown(&black).mobility
    );

    let positive_half = AttackMaps {
        mobility_mg: [1, 0],
        ..AttackMaps::default()
    };
    let negative_half = AttackMaps {
        mobility_mg: [0, 1],
        ..AttackMaps::default()
    };
    assert_eq!(mobility_term(&positive_half, MAX_PHASE / 2), 1);
    assert_eq!(mobility_term(&negative_half, MAX_PHASE / 2), -1);
}

/// Used for verifying that an attacked, undefended heavy piece raises
/// the threat term relative to a safe one.
#[test]
fn hanging_heavy_piece_registers_as_a_threat() {
    let attacked = Position::from_fen("k7/4q3/8/8/8/8/8/4R2K w - - 0 1").unwrap();
    let quiet = Position::from_fen("k7/3q4/8/8/8/8/8/4R2K w - - 0 1").unwrap();
    assert!(Classical::breakdown(&attacked).threats > Classical::breakdown(&quiet).threats);
}

/// Used for verifying that the rich attack-map accumulators match the
/// Java `AttackInfo` oracle on an outpost fixture.
#[test]
fn rich_attack_maps_match_java_outpost_oracle() {
    let position = Position::from_fen("4k3/8/8/3N4/2P5/8/8/4K3 w - - 0 1").unwrap();
    let maps = AttackMaps::build(&position);

    // Captured from chess.classical.AttackInfo on the same FEN. Keeping
    // raw accumulators here catches semantic drift hidden by tapering.
    assert_eq!(maps.attacked_twice, [0, 0]);
    assert_eq!(maps.king_attackers, [1, 0]);
    assert_eq!(maps.king_attacker_weight, [11, 0]);
    assert_eq!(maps.king_ring_hits, [1, 0]);
    assert_eq!(maps.mobility_mg, [14, 0]);
    assert_eq!(maps.mobility_eg, [9, 0]);
    // Re-pinned 2026-08-12 by `STR-20260812-392`, which raised the
    // knight outpost midgame bonus from 27 to 28. The oracle pinned
    // fidelity to the Java engine Janus was ported from; the port is still
    // faithful in *shape*, and the constants are now fitted rather than
    // inherited, so a value divergence here is intended.
    assert_eq!(maps.activity_mg, [22, 0]);
    assert_eq!(maps.activity_eg, [13, 0]);
}

/// Used for proving the hoisted outpost square set equals the mask it
/// replaced, for both colors, on every fixture.
///
/// `piece_activity` used to rebuild `outpost_mask` for each minor that
/// missed its own outpost test; the set now lives in [`AttackMaps`] and is
/// filled once per color. That is only a throughput change if the fill
/// happens after both pawn unions are final — a fill hoisted one loop too
/// early would see a half-built enemy pawn union and quietly widen the set,
/// handing out reachable-outpost bonuses that were never earned.
///
/// The evaluation checksum would catch that on positions where a minor
/// actually reaches such a square, but this compares the sets directly, so
/// a divergence fails here even when no piece is placed to observe it.
#[test]
fn hoisted_outpost_sets_match_the_recomputed_mask() {
    let mut compared = 0;
    let mut nonempty = [0, 0];
    for fen in [
        "4k3/8/8/3N4/2P5/8/8/4K3 w - - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r1bq1rk1/pp2bppp/2np1n2/2p1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "2rq1rk1/pb1nbppp/1p2pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 11",
        "8/8/5k2/8/2nN4/2P5/6K1/8 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let maps = AttackMaps::build(&position);
        for color in [Color::White, Color::Black] {
            let own = maps.by_kind[color.index()][PieceKind::Pawn.index()];
            let enemy = maps.by_kind[color.opposite().index()][PieceKind::Pawn.index()];
            // Keep the original per-square test independent of the rank masks.
            let mut expected = 0;
            for square in Square::in_bitboard(own & !enemy) {
                if (3..=5).contains(&relative_rank(color, square)) {
                    expected |= square.bit();
                }
            }
            assert_eq!(
                maps.outposts[color.index()],
                expected,
                "outpost set mismatch for {color:?} on {fen}"
            );
            if expected != 0 {
                nonempty[color.index()] += 1;
            }
            compared += 1;
        }
    }
    assert_eq!(compared, 16);
    // An all-empty sweep would pass the equality above while proving
    // nothing, so require both colors to have real outposts somewhere.
    assert!(
        nonempty[0] > 0 && nonempty[1] > 0,
        "sets empty: {nonempty:?}"
    );
}

/// Used for verifying that the rich attack maps and per-side threat
/// pairs match the Java typed-threat oracle on a knight/queen fixture.
///
#[test]
fn rich_attack_maps_match_java_typed_threat_oracle() {
    let position = Position::from_fen("4k3/8/5q2/3N4/8/8/8/4K3 w - - 0 1").unwrap();
    let maps = AttackMaps::build(&position);

    assert_eq!(maps.attacked_twice, [0, 12_328]);
    assert_eq!(maps.king_attackers, [1, 1]);
    // Re-pinned 2026-08-12 by `STR-20260812-392`: the queen's king-attack
    // weight moved from 19 to 20. Intended divergence from the Java oracle.
    assert_eq!(maps.king_attacker_weight, [11, 20]);
    assert_eq!(maps.king_ring_hits, [1, 2]);
    assert_eq!(maps.mobility_mg, [14, 30]);
    assert_eq!(maps.mobility_eg, [9, 67]);
    assert_eq!(maps.activity_mg, [-6, 0]);
    assert_eq!(maps.activity_eg, [0, 0]);
    // With the released Java-calibrated weights this fixture's white
    // pair was (100, 94); the STR-20260724-170 Texel weights shifted the
    // typed queen threat and hanging values to (98, 95), and
    // `STR-20260812-392`'s fitted weights move them again to (104, 98).
    assert_eq!(
        side_threats::<false>(&position, &maps, Color::White),
        (104, 101)
    );
    assert_eq!(
        side_threats::<false>(&position, &maps, Color::Black),
        (30, 0)
    );
}

/// Used for locking every STR-298 materialized family value without
/// relying on a particular board activating all target classes.
#[test]
fn threat_candidate_weights_match_the_frozen_group_fit() {
    assert_eq!(THREAT_CANDIDATE_HANGING, (20, 15));
    assert_eq!(THREAT_CANDIDATE_RESTRICTED_MG, 4);
    assert_eq!(THREAT_CANDIDATE_SAFE_PAWN, (64, 42));
    assert_eq!(THREAT_CANDIDATE_PAWN_PUSH, (19, 11));
    assert_eq!(THREAT_CANDIDATE_QUEEN_KNIGHT, (6, 3));
    assert_eq!(THREAT_CANDIDATE_QUEEN_SLIDER, (14, 2));

    let targets = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
        PieceKind::King,
    ];
    assert_eq!(
        targets.map(minor_threat_scores::<true>),
        [(5, 13), (27, 21), (27, 21), (40, 31), (47, 59), (0, 0)]
    );
    assert_eq!(
        targets.map(rook_threat_scores::<true>),
        [(3, 19), (19, 24), (19, 24), (0, 12), (33, 24), (0, 0)]
    );
}

/// Used for proving the candidate keeps the released tapering rule and
/// changes the typed oracle only through its frozen family values.
#[test]
fn threat_candidate_uses_exact_phase_endpoints() {
    let position = Position::from_fen("4k3/8/5q2/3N4/8/8/8/4K3 w - - 0 1").unwrap();
    let maps = AttackMaps::build(&position);

    assert_eq!(
        side_threats::<true>(&position, &maps, Color::White),
        (87, 74)
    );
    assert_eq!(
        side_threats::<true>(&position, &maps, Color::Black),
        (24, 0)
    );
    assert_eq!(rich_threat_term::<true>(&position, &maps, MAX_PHASE), 63);
    assert_eq!(rich_threat_term::<true>(&position, &maps, 0), 74);
    assert_eq!(
        rich_threat_term::<true>(&position, &maps, game_phase(&position)),
        72
    );
}

/// Used for proving STR-298 changes only the threat field on top of the
/// fitted STR-280 composition while its disabled arm stays exact.
#[test]
fn threat_candidate_is_an_isolated_str280_composition() {
    for fen in [
        "4k3/8/5q2/3N4/8/8/8/4K3 w - - 0 1",
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w kq - 4 10",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let baseline = Classical::research_threat_breakdown(&position, false);
        let candidate = Classical::research_threat_breakdown(&position, true);
        assert_eq!(
            baseline,
            Classical::research_king_danger_breakdown(&position, true)
        );
        assert_eq!(
            candidate,
            ClassicalBreakdown {
                threats: candidate.threats,
                ..baseline
            }
        );
        assert_eq!(
            candidate.white_score() - baseline.white_score(),
            candidate.threats - baseline.threats
        );
        assert_eq!(
            Classical::research_threat_evaluate_position(&position, false),
            Classical::research_king_danger_evaluate_position(&position, true)
        );
    }
}

/// Used for verifying that the STR-298 white-relative delta negates under
/// an exact vertical color reflection.
#[test]
fn threat_candidate_delta_is_color_symmetric() {
    let white = Position::from_fen("4k3/8/5q2/3N4/8/8/8/4K3 w - - 0 1").unwrap();
    let black = Position::from_fen("4k3/8/8/8/3n4/5Q2/8/4K3 b - - 0 1").unwrap();
    let white_base = Classical::research_threat_breakdown(&white, false).threats;
    let white_candidate = Classical::research_threat_breakdown(&white, true).threats;
    let black_base = Classical::research_threat_breakdown(&black, false).threats;
    let black_candidate = Classical::research_threat_breakdown(&black, true).threats;

    assert_eq!(white_base, -black_base);
    assert_eq!(white_candidate, -black_candidate);
    assert_eq!(
        white_candidate - white_base,
        -(black_candidate - black_base)
    );
}

/// Used for locking both STR-299 doubled-pawn weights to the trace fit.
#[test]
fn pawn_structure_candidate_weights_match_the_frozen_fit() {
    // Re-pinned 2026-08-13 by `STR-20260812-392` round two's refit; the
    // STR-299 candidate weight it is contrasted against is unchanged.
    assert_eq!(DOUBLED_PAWN_PENALTY, 12);
    assert_eq!(PAWN_STRUCTURE_CANDIDATE_DOUBLED_PENALTY, 3);
}

/// Used for proving each existing per-file extra-pawn unit changes by ten.
#[test]
fn pawn_structure_candidate_scales_only_doubled_units() {
    let doubled = Position::from_fen("4k3/8/8/8/8/4P3/4P3/4K3 w - - 0 1").unwrap();
    let tripled = Position::from_fen("4k3/8/8/8/4P3/4P3/4P3/4K3 w - - 0 1").unwrap();
    let isolated = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();

    let delta = |position: &Position| {
        Classical::research_pawn_structure_breakdown(position, true).pawns
            - Classical::research_pawn_structure_breakdown(position, false).pawns
    };
    assert_eq!(delta(&doubled), 9);
    assert_eq!(delta(&tripled), 18);
    assert_eq!(delta(&isolated), 0);
}

/// Used for proving STR-299 changes only the pawn field atop STR-280.
#[test]
fn pawn_structure_candidate_is_an_isolated_str280_composition() {
    for fen in [
        "4k3/8/8/8/8/4P3/4P3/4K3 w - - 0 1",
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w kq - 4 10",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let baseline = Classical::research_pawn_structure_breakdown(&position, false);
        let candidate = Classical::research_pawn_structure_breakdown(&position, true);
        assert_eq!(
            baseline,
            Classical::research_king_danger_breakdown(&position, true)
        );
        assert_eq!(candidate.material, baseline.material);
        assert_eq!(candidate.piece_square, baseline.piece_square);
        assert_eq!(candidate.bishops, baseline.bishops);
        assert_eq!(candidate.rooks, baseline.rooks);
        assert_eq!(candidate.kings, baseline.kings);
        assert_eq!(candidate.mobility, baseline.mobility);
        assert_eq!(candidate.activity, baseline.activity);
        assert_eq!(candidate.threats, baseline.threats);
        assert_eq!(candidate.king_pressure, baseline.king_pressure);
        assert_eq!(candidate.tempo, baseline.tempo);
        assert_eq!(
            candidate.white_score() - baseline.white_score(),
            candidate.pawns - baseline.pawns
        );
        assert_eq!(
            Classical::research_pawn_structure_evaluate_position(&position, false),
            Classical::research_king_danger_evaluate_position(&position, true)
        );
    }
}

/// Used for verifying color symmetry and the opaque search-evaluator path.
#[test]
fn pawn_structure_candidate_is_color_symmetric_and_searchable() {
    let white = Position::from_fen("4k3/8/8/8/8/4P3/4P3/4K3 w - - 0 1").unwrap();
    let black = Position::from_fen("4k3/4p3/4p3/8/8/8/8/4K3 b - - 0 1").unwrap();
    let white_base = Classical::research_pawn_structure_breakdown(&white, false).pawns;
    let white_candidate = Classical::research_pawn_structure_breakdown(&white, true).pawns;
    let black_base = Classical::research_pawn_structure_breakdown(&black, false).pawns;
    let black_candidate = Classical::research_pawn_structure_breakdown(&black, true).pawns;

    assert_eq!(white_base, -black_base);
    assert_eq!(white_candidate, -black_candidate);
    assert_eq!(
        white_candidate - white_base,
        -(black_candidate - black_base)
    );
    for candidate in [false, true] {
        let expected = Classical::research_pawn_structure_evaluate_position(&white, candidate);
        assert_eq!(
            expected,
            Classical::research_pawn_structure_evaluate_position(&black, candidate)
        );
        let mut evaluator = Classical::research_pawn_structure(candidate);
        assert_eq!(evaluator.evaluate(&white), expected);
    }
}

/// Used for locking STR-304's fitted endpoint weights and file geometry.
#[test]
fn king_pawn_file_proximity_uses_fitted_phase_weights() {
    let position = Position::from_fen("7k/8/8/8/8/8/P7/K7 w - - 0 1").unwrap();
    let pawns = position.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn));
    let files = occupied_pawn_files(pawns);

    assert_eq!(KING_PAWN_FILE_PROXIMITY, (7, 2));
    assert_eq!(files, 1);
    assert_eq!(nearest_occupied_file_distance(files, 0), 0);
    assert_eq!(nearest_occupied_file_distance(files, 7), 7);
    assert_eq!(king_pawn_file_proximity_term(&position, MAX_PHASE), 49);
    assert_eq!(king_pawn_file_proximity_term(&position, 0), 14);
}

/// Used for proving neutral pawn layouts stay inert and malformed FENs do
/// not reach the research scorer.
#[test]
fn king_pawn_file_proximity_handles_neutral_and_invalid_inputs() {
    let no_pawns = Position::from_fen("7k/8/8/8/8/8/8/K7 w - - 0 1").unwrap();
    let same_file = Position::from_fen("k7/8/8/8/8/8/P7/K7 w - - 0 1").unwrap();

    assert_eq!(king_pawn_file_proximity_term(&no_pawns, MAX_PHASE), 0);
    assert_eq!(king_pawn_file_proximity_term(&same_file, MAX_PHASE), 0);
    assert_eq!(nearest_occupied_file_distance(0, 3), 7);
    assert!(Position::from_fen("8/8/8/8/8/8/P7/K7 w - - 0 1").is_err());
}

/// Used for proving STR-304 changes only the king field atop STR-280.
#[test]
fn king_pawn_file_proximity_is_an_isolated_str280_composition() {
    let position =
        Position::from_fen("r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/P1P2PPP/R2Q1RK1 w kq - 4 10")
            .unwrap();
    let baseline = Classical::research_king_pawn_proximity_breakdown(&position, false);
    let candidate = Classical::research_king_pawn_proximity_breakdown(&position, true);

    assert_eq!(
        baseline,
        Classical::research_king_danger_breakdown(&position, true)
    );
    assert_eq!(
        candidate,
        ClassicalBreakdown {
            kings: candidate.kings,
            ..baseline
        }
    );
    assert_eq!(
        candidate.white_score() - baseline.white_score(),
        candidate.kings - baseline.kings
    );
    assert_eq!(
        Classical::research_king_pawn_proximity_evaluate_position(&position, false),
        Classical::research_king_danger_evaluate_position(&position, true)
    );
}

/// Used for verifying exact color reflection and bounded promotion
/// handling.
#[test]
fn king_pawn_file_proximity_is_symmetric_and_bounded() {
    let white = Position::from_fen("7k/8/8/8/8/8/P7/K7 w - - 0 1").unwrap();
    let black = Position::from_fen("k7/p7/8/8/8/8/8/7K b - - 0 1").unwrap();
    let promoted = Position::from_fen("n5nk/8/8/8/8/8/P7/KN5N w - - 0 1").unwrap();
    let delta = |position: &Position| {
        let baseline = Classical::research_king_pawn_proximity_breakdown(position, false);
        let candidate = Classical::research_king_pawn_proximity_breakdown(position, true);
        candidate.kings - baseline.kings
    };

    assert_eq!(delta(&white), -delta(&black));
    assert_eq!(delta(&white), 14);
    assert!(delta(&promoted).abs() <= KING_PAWN_FILE_PROXIMITY_TERM_LIMIT);
    for candidate in [false, true] {
        assert_eq!(
            Classical::research_king_pawn_proximity_evaluate_position(&white, candidate),
            Classical::research_king_pawn_proximity_evaluate_position(&black, candidate)
        );
    }
}

/// Used for verifying that every rich attack-state term negates exactly
/// when the position is mirrored between the colors.
#[test]
fn rich_attack_state_is_color_symmetric() {
    let white = Position::from_fen("4k3/8/8/3N4/2P5/8/8/4K3 w - - 0 1").unwrap();
    let black = Position::from_fen("4k3/8/8/2p5/3n4/8/8/4K3 b - - 0 1").unwrap();
    let white_terms = Classical::research_breakdown(&white, true);
    let black_terms = Classical::research_breakdown(&black, true);

    assert_eq!(white_terms.activity, -black_terms.activity);
    assert_eq!(white_terms.threats, -black_terms.threats);
    assert_eq!(white_terms.king_pressure, -black_terms.king_pressure);
    assert_eq!(white_terms.mobility, -black_terms.mobility);
    assert_eq!(white_terms.white_score(), -black_terms.white_score());
}

/// Used for verifying safe-check extraction, release-term identity, and
/// exact color symmetry without activating a candidate score.
#[test]
fn king_danger_features_are_named_and_color_symmetric() {
    let black_attack = Position::from_fen("6k1/8/8/6n1/8/8/8/6K1 w - - 0 1").unwrap();
    let white_attack = Position::from_fen("6k1/8/8/8/6N1/8/8/6K1 b - - 0 1").unwrap();
    let black = Classical::research_king_danger_features(&black_attack);
    let white = Classical::research_king_danger_features(&white_attack);

    assert_eq!(black.safe_knight_checks_x100, -110);
    assert_eq!(white.safe_knight_checks_x100, 110);
    assert_eq!(black.safe_bishop_checks_x100, 0);
    assert_eq!(black.safe_rook_checks_x100, 0);
    assert_eq!(black.safe_queen_checks_x100, 0);
    assert_eq!(
        black.current_pressure,
        Classical::research_king_danger_breakdown(&black_attack, false).king_pressure
    );
    assert_eq!(
        Classical::breakdown(&black_attack).king_pressure,
        Classical::research_king_danger_breakdown(&black_attack, true).king_pressure
    );
    assert_eq!(black.current_pressure, -white.current_pressure);
    assert_eq!(
        black.pressure_squared_over_256,
        -white.pressure_squared_over_256
    );
    assert_eq!(black.phase, white.phase);
}

/// Used for verifying that safe-check destinations honor both colors'
/// occupancy rather than treating every geometric target as available.
#[test]
fn safe_checks_respect_source_and_destination_occupancy() {
    let open = "6k1/8/8/6n1/8/8/8/6K1 w - - 0 1";
    let attacker_occupied = "6k1/8/8/6n1/8/5p1p/8/6K1 w - - 0 1";
    let defender_occupied = "6k1/8/8/6n1/8/5P1P/8/6K1 w - - 0 1";

    assert_eq!(fixture_safe_checks(open, Color::White), [2, 0, 0, 0]);
    assert_eq!(
        fixture_safe_checks(attacker_occupied, Color::White),
        [0, 0, 0, 0]
    );
    assert_eq!(
        fixture_safe_checks(defender_occupied, Color::White),
        [2, 0, 0, 0]
    );
}

/// Recompute the nearest file with the former outward scan.
#[test]
fn king_to_pawn_distance_matches_every_file_mask() {
    for files in 0..=u8::MAX {
        for file in 0..8 {
            let king = 1_u8 << file;
            let expected = (0..8)
                .find(|distance| files & ((king << distance) | (king >> distance)) != 0)
                .unwrap_or(7);
            assert_eq!(nearest_occupied_file_distance(files, file), expected);
        }
    }
}
