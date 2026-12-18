//! Endgame scaling, whole-evaluation symmetry, pawn-term, quiet-prior and research-flavour checks.

use super::*;
use crate::split_mix::SplitMix64;

/// Used for verifying that the opposite-bishop scaling preserves army-swap
/// symmetry: a position and its exact color mirror score identically from
/// the mover's perspective (HCE-172).
#[test]
fn opposite_bishop_scaling_is_color_symmetric() {
    let white_edge = Position::from_fen("2b1k3/8/8/8/8/8/3PP3/2B1K3 w - - 0 1").unwrap();
    let black_edge = Position::from_fen("2b1k3/3pp3/8/8/8/8/8/2B1K3 b - - 0 1").unwrap();

    assert_eq!(
        opposite_colored_bishop_scale_percent(&white_edge),
        opposite_colored_bishop_scale_percent(&black_edge)
    );
    assert_eq!(
        Classical::evaluate_position(&white_edge),
        Classical::evaluate_position(&black_edge)
    );
}

/// Used for the fixed half of the army-swap corpus.
///
/// The first twelve are the `janus-uci` bench positions (`BENCH_POSITIONS`),
/// copied because the engine crate cannot import them; the fourth already
/// carries asymmetric castling rights. The last three reach paths that random
/// play from the start position rarely finds.
const ARMY_SWAP_FIXTURES: [&str; 15] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "3r1k2/4npp1/1ppr3p/p6P/P2PPPP1/1NR5/5K2/2R5 w - - 0 1",
    "2q1rr1k/3bbnnp/p2p1pp1/2pPp3/PpP1P1P1/1P2BNNP/2BQ1PRK/7R b - - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "8/8/8/8/8/4k3/4p3/4K3 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    "r4rk1/1b2bppp/ppq2n2/2p1p3/2P1P3/1PN1BN2/P3QPPP/2RR2K1 w - - 0 1",
    // Opposite-coloured bishops with a two-pawn edge, so the HCE-172 scale
    // multiplies the whole score by less than 100 percent.
    "2b1k3/8/8/8/8/8/3PP3/2B1K3 w - - 0 1",
    // Two queens of one colour, from the AUDIT-20260807-336 violation list.
    "1Q3b2/2Q5/3P2k1/5pp1/3n4/3q4/KP6/8 b - - 0 1",
    // A live en-passant target, which the swap reflects from d6 to d3.
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
];

/// Used for seeding the army-swap walk, so every run replays the same games.
const ARMY_SWAP_WALK_SEED: u64 = 0x2026_1108_a5e5_5eed;

/// Used for building the exact army swap of a FEN: ranks reflected top to
/// bottom, piece colours exchanged, the move given to the other side,
/// castling rights exchanged and the en-passant target reflected between the
/// sixth and third ranks.
///
/// The clocks are copied unchanged. Only orthodox `KQkq` castling letters are
/// accepted, which is all the fixtures and a walk from the start position
/// produce; Shredder-FEN rook files are refused rather than swapped wrongly.
///
/// # Arguments
///
/// * `fen` - six-field FEN as [`Position::to_fen`] writes it
///
/// # Returns
///
/// The army-swapped six-field FEN, castling letters in canonical order.
///
/// # Panics
///
/// Panics when the FEN lacks six fields or carries a side-to-move, castling
/// or en-passant token the swap does not handle.
fn army_swap_fen(fen: &str) -> String {
    let fields: Vec<&str> = fen.split_whitespace().collect();
    assert_eq!(fields.len(), 6, "army swap needs a six-field FEN: {fen}");
    // Digits are caseless, so swapping case exchanges exactly the colours.
    let swap_colour = |ch: char| {
        if ch.is_ascii_uppercase() {
            ch.to_ascii_lowercase()
        } else {
            ch.to_ascii_uppercase()
        }
    };
    let placement = fields[0]
        .split('/')
        .rev()
        .map(|rank| rank.chars().map(swap_colour).collect::<String>())
        .collect::<Vec<String>>()
        .join("/");
    let side_to_move = match fields[1] {
        "w" => "b",
        "b" => "w",
        other => panic!("army swap met side to move {other:?} in {fen}"),
    };
    let castling = if fields[2] == "-" {
        String::from("-")
    } else {
        assert!(
            fields[2].chars().all(|ch| "KQkq".contains(ch)),
            "army swap handles only orthodox castling letters: {fen}"
        );
        [('k', 'K'), ('q', 'Q'), ('K', 'k'), ('Q', 'q')]
            .into_iter()
            .filter(|&(source, _)| fields[2].contains(source))
            .map(|(_, swapped)| swapped)
            .collect()
    };
    let en_passant = match fields[3].split_at(1) {
        ("-", "") => String::from("-"),
        (file, "6") => format!("{file}3"),
        (file, "3") => format!("{file}6"),
        _ => panic!("army swap met en-passant target {} in {fen}", fields[3]),
    };
    let (halfmove, fullmove) = (fields[4], fields[5]);
    format!("{placement} {side_to_move} {castling} {en_passant} {halfmove} {fullmove}")
}

/// Used for the breakdown an exact army swap must produce: every
/// white-relative term with its sign flipped, tempo included.
///
/// # Arguments
///
/// * `terms` - breakdown of the original position
///
/// # Returns
///
/// The same breakdown with each field negated.
fn negated_breakdown(terms: ClassicalBreakdown) -> ClassicalBreakdown {
    ClassicalBreakdown {
        material: -terms.material,
        piece_square: -terms.piece_square,
        pawns: -terms.pawns,
        bishops: -terms.bishops,
        rooks: -terms.rooks,
        kings: -terms.kings,
        mobility: -terms.mobility,
        activity: -terms.activity,
        threats: -terms.threats,
        king_pressure: -terms.king_pressure,
        tempo: -terms.tempo,
    }
}

/// Used for asserting the army-swap symmetry of one position.
///
/// # Arguments
///
/// * `position` - position compared against its army swap
///
/// # Returns
///
/// The position's side-to-move score, so the caller can reject a corpus that
/// only ever scores zero.
///
/// # Panics
///
/// Panics naming both FENs when the swap is not a canonical involution, when
/// the side-to-move scores differ, or when a breakdown term fails to negate.
fn assert_army_swap_symmetric(position: &Position) -> i32 {
    let fen = position.to_fen();
    let swapped_fen = army_swap_fen(&fen);
    assert_eq!(
        army_swap_fen(&swapped_fen),
        fen,
        "army swap is not an involution on {fen}"
    );
    let swapped = Position::from_fen(&swapped_fen)
        .unwrap_or_else(|error| panic!("swap {swapped_fen} of {fen} is refused: {error}"));
    assert_eq!(
        swapped.to_fen(),
        swapped_fen,
        "army swap of {fen} does not round-trip"
    );
    let terms = Classical::breakdown(position);
    let swapped_terms = Classical::breakdown(&swapped);
    let score = Classical::evaluate_position(position);
    assert_eq!(
        Classical::evaluate_position(&swapped),
        score,
        "score differs between {fen} and {swapped_fen}:\n{terms:?}\n{swapped_terms:?}"
    );
    assert_eq!(
        swapped_terms,
        negated_breakdown(terms),
        "a white-relative term fails to negate between {fen} and {swapped_fen}"
    );
    score
}

/// Used for verifying that the released evaluation is exactly army-swap
/// symmetric as a whole, not only term by term.
///
/// An army swap reflects the board top to bottom, exchanges every piece's
/// colour, gives the move to the other side, exchanges the castling rights
/// and reflects the en-passant target. The side-to-move score of
/// [`Classical::evaluate_position`] must come out unchanged: the doc of
/// `opposite_colored_bishop_scale_percent` promises that the whole-score
/// scaling preserves army-swap symmetry, `TEMPO` always favours the mover,
/// and `opposite_bishop_scaling_is_color_symmetric` checks the promise on a
/// single pair. Every breakdown field is a white-relative contribution, so
/// each must negate exactly, which is how `AUDIT-20260807-336` localized the
/// 58 corpus positions that once broke this through a script since archived.
/// The corpus is the fixtures plus a seeded 400-position walk of legal moves
/// from the start position.
#[test]
fn whole_evaluation_is_exactly_army_swap_symmetric() {
    let mut checked = 0_usize;
    let mut nonzero = 0_usize;
    let mut scaled = 0_usize;
    let mut tally = |position: &Position| {
        nonzero += usize::from(assert_army_swap_symmetric(position) != 0);
        scaled += usize::from(opposite_colored_bishop_scale_percent(position) < 100);
        checked += 1;
    };
    for fen in ARMY_SWAP_FIXTURES {
        tally(&Position::from_fen(fen).unwrap());
    }
    // Seeded random play, restarting from the start position every hundred
    // plies and whenever a game ends.
    let mut stream = SplitMix64::new(ARMY_SWAP_WALK_SEED);
    let mut position = Position::start();
    for walked in 1..=400 {
        tally(&position);
        let moves = position.legal_moves();
        if moves.is_empty() || walked % 100 == 0 {
            position = Position::start();
        } else {
            let draw = stream.below(u64::try_from(moves.len()).unwrap());
            let index = usize::try_from(draw).unwrap();
            position.make_move(moves[index]).unwrap();
        }
    }
    assert_eq!(checked, ARMY_SWAP_FIXTURES.len() + 400);
    // An evaluator gone inert would pass vacuously; tempo alone keeps a level
    // position off zero, so most scores must be nonzero.
    assert!(
        nonzero * 2 > checked,
        "only {nonzero} of {checked} scores are nonzero"
    );
    assert!(scaled > 0, "no position reached the opposite-bishop scale");
}

/// Used for verifying that the released evaluator equals the rich
/// research flavor carrying the promoted king-danger scorer, and differs
/// from both the frozen compact flavor and the pre-promotion term.
#[test]
fn released_classical_uses_the_measured_rich_attack_state() {
    let position = Position::from_fen("4k3/8/5q2/3N4/8/8/8/4K3 w - - 0 1").unwrap();
    let released = Classical::breakdown(&position);
    let promoted = Classical::research_king_danger_breakdown(&position, true);
    let before_promotion = Classical::research_king_danger_breakdown(&position, false);
    let compact = Classical::research_breakdown(&position, false);

    assert_eq!(released, promoted);
    assert_ne!(released.king_pressure, before_promotion.king_pressure);
    assert_ne!(released.white_score(), compact.white_score());
}

/// Used for verifying that pawnless scaling fires only for a pawnless
/// stronger side holding less than a rook of extra material.
#[test]
fn pawnless_scaling_targets_only_unwinnable_material() {
    // Rook versus bishop with no pawns is the classical draw: the edge is
    // well under a rook, so scale down. (Bishop and knight versus a bare
    // king is deliberately *not* used here — it is 739 of edge and is a
    // genuine win, which the threshold correctly leaves alone.)
    let drawn = Position::from_fen("4k3/8/8/8/8/8/4b3/R3K3 w - - 0 1").unwrap();
    assert_eq!(
        pawnless_scale_percent(&drawn, 300),
        PAWNLESS_DRAW_FLOOR_PERCENT
    );

    // The same edge with a pawn is winnable and untouched.
    let with_pawn = Position::from_fen("4k3/8/8/8/8/8/4P3/R3K3 w - - 0 1").unwrap();
    assert_eq!(pawnless_scale_percent(&with_pawn, 300), 100);

    // A rook of extra material is winnable even without pawns.
    let winnable = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    assert_eq!(pawnless_scale_percent(&winnable, 300), 100);

    // The rule follows the side the score favours, not the board: here
    // White is pawnless and cannot win, while Black holds a pawn and can,
    // so only the White-favourable score is scaled down.
    let asymmetric = Position::from_fen("4k3/4p3/8/8/8/8/4b3/R3K3 w - - 0 1").unwrap();
    assert_eq!(
        pawnless_scale_percent(&asymmetric, 300),
        PAWNLESS_DRAW_FLOOR_PERCENT
    );
    assert_eq!(pawnless_scale_percent(&asymmetric, -300), 100);

    // A dead-equal score is never rescaled.
    assert_eq!(pawnless_scale_percent(&drawn, 0), 100);
    assert_eq!(
        pawn_count_scaled_score(&drawn, 300, PAWNLESS_SCALE_PERCENT),
        300
    );
}

/// Used for verifying that the per-king danger conversion is color
/// symmetric, reduces to the aggregate scorer when only one side is in
/// danger, and differs from it when both sides' checks would cancel.
#[test]
fn per_king_danger_is_symmetric_and_differs_only_on_cancellation() {
    let one_sided =
        Position::from_fen("r2q1rk1/1b3p2/1pn1p3/2b2n2/2B2Q2/PpB1PN2/3N1P2/R3K2R b KQ - 0 1")
            .unwrap();
    let phase = game_phase(&one_sided);
    let attacks = AttackMaps::build(&one_sided);
    let per_king = per_king_danger_pressure(&one_sided, &attacks, phase);
    let aggregate =
        king_danger_candidate_pressure(king_danger_features(&one_sided, &attacks, phase));

    // Both flavours stay inside the released clamp.
    assert!(per_king.abs() <= 2 * KING_DANGER_TERM_LIMIT);
    assert!(aggregate.abs() <= KING_DANGER_TERM_LIMIT);

    // Exact vertical colour reflection negates the per-king term.
    let mirrored =
        Position::from_fen("r3k2r/3n1p2/pPb1pn2/2b2q2/2B2N2/1PN1P3/1B3P2/R2Q1RK1 w kq - 0 1")
            .unwrap();
    let mirrored_attacks = AttackMaps::build(&mirrored);
    assert_eq!(
        per_king_danger_pressure(&mirrored, &mirrored_attacks, game_phase(&mirrored)),
        -per_king
    );

    // A position with no king-zone attackers scores zero in both flavours.
    let quiet = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    let quiet_attacks = AttackMaps::build(&quiet);
    assert_eq!(
        per_king_danger_pressure(&quiet, &quiet_attacks, game_phase(&quiet)),
        king_danger_candidate_pressure(king_danger_features(
            &quiet,
            &quiet_attacks,
            game_phase(&quiet)
        ))
    );
}

/// Used for verifying that the bad-bishop feature counts only pawns on the
/// bishop's own square color, grows with blocked center pawns, and negates
/// under reflection.
///
/// Every fixture is deliberately asymmetric — one side owns the bishop —
/// because a mirrored fixture would cancel to zero and pass regardless of
/// what the arithmetic did.
#[test]
fn bishop_pawn_term_counts_only_same_colored_pawns_and_is_symmetric() {
    // f1 is a light square; b2 and f2 are dark, so nothing obstructs.
    let opposite = Position::from_fen("4k3/8/8/8/8/8/1P3P2/4KB2 w - - 0 1").unwrap();
    assert_eq!(bishop_pawn_term(&opposite, game_phase(&opposite), 100), 0);

    // c2 and e2 are light, matching the bishop on f1.
    let obstructed = Position::from_fen("4k3/8/8/8/8/8/2P1P3/4KB2 w - - 0 1").unwrap();
    let white_penalty = bishop_pawn_term(&obstructed, game_phase(&obstructed), 100);
    assert!(white_penalty < 0, "obstructed white bishop is penalized");

    // The same structure with every white pawn's push obstructed must
    // penalize strictly more, which is the whole point of the multiplier.
    let fixed = Position::from_fen("4k3/8/8/8/3p1p2/3P1P2/8/4KB2 w - - 0 1").unwrap();
    assert!(bishop_pawn_term(&fixed, game_phase(&fixed), 100) < white_penalty);

    let mirrored = Position::from_fen("4kb2/2p1p3/8/8/8/8/8/4K3 b - - 0 1").unwrap();
    assert_eq!(
        bishop_pawn_term(&mirrored, game_phase(&mirrored), 100),
        -white_penalty
    );

    // The zero ramp is the exact released baseline, and the research
    // evaluator at that ramp must reproduce the release scorer.
    assert_eq!(bishop_pawn_term(&obstructed, game_phase(&obstructed), 0), 0);
    assert_eq!(
        Classical::research_bishop_pawns_evaluate_position(&obstructed, 0),
        Classical::evaluate_position(&obstructed)
    );
    assert!(
        Classical::research_bishop_pawns_evaluate_position(&obstructed, 100)
            < Classical::evaluate_position(&obstructed)
    );
}

/// Used for verifying that the added connected-pawn feature recognizes
/// both geometries, ignores loose pawns, and negates under reflection.
#[test]
fn connected_pawn_term_recognizes_both_geometries_and_is_symmetric() {
    let lone = Position::from_fen("4k3/8/8/8/8/8/P6P/4K3 w - - 0 1").unwrap();
    assert_eq!(connected_pawn_term(&lone, game_phase(&lone), 100), 0);

    let phalanx = Position::from_fen("4k3/8/8/8/8/8/PP6/4K3 w - - 0 1").unwrap();
    assert!(connected_pawn_term(&phalanx, game_phase(&phalanx), 100) > 0);

    let supported = Position::from_fen("4k3/8/8/8/8/1P6/P7/4K3 w - - 0 1").unwrap();
    let white_score = connected_pawn_term(&supported, game_phase(&supported), 100);
    assert!(white_score > 0);

    let mirrored = Position::from_fen("4k3/p7/1p6/8/8/8/8/4K3 b - - 0 1").unwrap();
    assert_eq!(
        connected_pawn_term(&mirrored, game_phase(&mirrored), 100),
        -white_score
    );

    // Since STR-319 was confirmed and promoted, the release breakdown
    // carries the term and the research arm is the pre-promotion contrast.
    let released = Classical::breakdown(&supported);
    let before_promotion = Classical::breakdown_with_attack_state(&supported, true, true, false);
    assert_eq!(
        released.pawns,
        before_promotion.pawns + connected_pawn_term(&supported, game_phase(&supported), 100)
    );
    assert_ne!(released.pawns, before_promotion.pawns);
}

/// Used for proving the precomputed connected-pawn table reproduces the
/// taper it replaced, at every phase and every rank.
///
/// Two failure modes matter and neither shows up as a crash. The table is
/// phase-major, so a transposed fill still indexes in range for low phases
/// and returns another rank's bonus; and the released ramp divides before
/// tapering, so folding the two in the other order changes results by a
/// centipawn on exactly the entries where the division truncates.
///
/// The reference below is the arithmetic as it stood before the table: the
/// same scan, with the taper computed per pawn. Comparing against it over
/// every phase is the equivalence claim stated directly.
#[test]
fn connected_pawn_table_matches_the_computed_taper() {
    /// Used for the pre-table arithmetic, recomputed per pawn.
    fn reference(position: &Position, phase: i32) -> i32 {
        const FILE_A: u64 = 0x0101_0101_0101_0101;
        const FILE_H: u64 = 0x8080_8080_8080_8080;
        let mut score = 0;
        for color in [Color::White, Color::Black] {
            let sign = color_sign(color);
            let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
            let phalanx = pawns & (((pawns & !FILE_H) << 1) | ((pawns & !FILE_A) >> 1));
            let supported = pawns & pawn_attack_mask(color, pawns);
            let connected = phalanx | supported;
            for square in Square::in_bitboard(connected) {
                let relative_rank = if color == Color::White {
                    square.rank()
                } else {
                    9 - square.rank()
                };
                let (middle, ending) = CONNECTED_PAWN_BONUS[usize::from(relative_rank.min(8))];
                score += sign
                    * tapered_score(
                        middle * CONNECTED_PAWN_SCALE_PERCENT / 100,
                        ending * CONNECTED_PAWN_SCALE_PERCENT / 100,
                        phase,
                    );
            }
        }
        score
    }

    for phase in 0..=MAX_PHASE {
        for rank in 0..9 {
            let (middle, ending) = CONNECTED_PAWN_BONUS[rank];
            assert_eq!(
                CONNECTED_PAWN_TAPERED[usize::try_from(phase).unwrap()][rank],
                tapered_score(
                    middle * CONNECTED_PAWN_SCALE_PERCENT / 100,
                    ending * CONNECTED_PAWN_SCALE_PERCENT / 100,
                    phase,
                ),
                "table entry differs at phase {phase}, rank {rank}"
            );
        }
    }

    let mut nonzero = 0;
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2np1n2/2p1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/8/8/2PPP3/8/4K3 w - - 0 1",
        "4k3/2ppp3/8/8/8/8/2PPP3/4K3 w - - 0 1",
        "8/8/1k6/8/8/6K1/5PP1/8 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        for phase in 0..=MAX_PHASE {
            let fast = connected_pawn_term(&position, phase, CONNECTED_PAWN_SCALE_PERCENT);
            assert_eq!(fast, reference(&position, phase), "{fen} at phase {phase}");
            if fast != 0 {
                nonzero += 1;
            }
        }
    }
    // Agreeing on a set of zeroes would prove nothing.
    assert!(nonzero > 50, "term never fired: {nonzero}");
}

/// Used for proving the absolute-pin term is inert at its released weight
/// and fires correctly when weighted.
///
/// The released `(0, 0)` makes this dead code, and dead code is exactly
/// what a screen cannot distinguish from a null result. So this asserts
/// both halves: zero weight scores zero on a position that *does* contain a
/// pin, and a non-zero weight penalises the pinned side by the amount the
/// per-kind scale predicts.
///
/// The pin set is the move generator's own, so the geometry is not
/// re-derived here -- only the scoring built on top of it.
#[test]
fn absolute_pin_term_is_inert_at_zero_and_fires_when_weighted() {
    // Black knight on d7 is pinned to the king on e8 by the white bishop
    // on a4: it cannot move without exposing the king.
    let pinned = Position::from_fen("4k3/3n4/8/8/B7/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        pinned.absolute_pins(Color::Black).count_ones(),
        1,
        "fixture must contain exactly one black pin"
    );
    assert_eq!(
        pinned.absolute_pins(Color::White),
        0,
        "White has no pins here"
    );

    let phase = game_phase(&pinned);
    assert_eq!(
        absolute_pin_term(&pinned, phase, (0, 0)),
        0,
        "the released weight must be an exact no-op even where a pin exists"
    );

    // White-relative: Black is pinned, so the score must be POSITIVE.
    let weighted = absolute_pin_term(&pinned, phase, (20, 10));
    assert!(
        weighted > 0,
        "a black pin must score in White's favour, got {weighted}"
    );

    // A knight carries the full scale; the same pin on a rook must cost
    // less, because a rook pinned along its own line keeps most moves.
    let rook_pinned = Position::from_fen("4k3/3r4/8/8/B7/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(rook_pinned.absolute_pins(Color::Black).count_ones(), 1);
    let rook_score = absolute_pin_term(&rook_pinned, game_phase(&rook_pinned), (20, 10));
    assert!(
        rook_score < weighted,
        "a pinned rook must cost less than a pinned knight: {rook_score} vs {weighted}"
    );

    // And the term must negate under colour reflection.
    // Bishop on a5, not a4: the a4 diagonal runs a4-b3-c2-d1 and misses
    // e1 entirely, so it would pin nothing. Verified empirically
    // before being written down.
    let mirrored = Position::from_fen("4k3/8/8/b7/8/8/3N4/4K3 w - - 0 1").unwrap();
    assert_eq!(mirrored.absolute_pins(Color::White).count_ones(), 1);
    let mirrored_score = absolute_pin_term(&mirrored, game_phase(&mirrored), (20, 10));
    assert_eq!(
        mirrored_score, -weighted,
        "the term must negate exactly under colour reflection"
    );
}

/// Used for verifying that the backward-pawn feature recognizes the
/// geometry, ignores supported and safe pawns, and negates under
/// reflection.
#[test]
fn backward_pawn_term_requires_unsafe_stop_and_no_support() {
    // The c3 pawn's stop square c4 is attacked by the enemy d5 pawn and
    // no friendly pawn stands on b or d at or behind it.
    let backward = Position::from_fen("4k3/8/4p3/3p4/8/2P5/8/4K3 w - - 0 1").unwrap();
    let white_score = backward_pawn_term(&backward, game_phase(&backward), BACKWARD_PAWN_PENALTY);
    assert!(white_score < 0);

    // A neighbour on an adjacent file at the same rank removes the
    // backwardness even though the stop square is still attacked.
    let supported = Position::from_fen("4k3/8/4p3/3p4/8/1PP5/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        backward_pawn_term(&supported, game_phase(&supported), BACKWARD_PAWN_PENALTY),
        0
    );

    // A safe stop square is never backward.
    let safe = Position::from_fen("4k3/8/8/8/8/2P5/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        backward_pawn_term(&safe, game_phase(&safe), BACKWARD_PAWN_PENALTY),
        0
    );

    // Exact vertical colour reflection negates the term.
    let mirrored = Position::from_fen("4k3/8/2p5/8/3P4/4P3/8/4K3 b - - 0 1").unwrap();
    assert_eq!(
        backward_pawn_term(&mirrored, game_phase(&mirrored), BACKWARD_PAWN_PENALTY),
        -white_score
    );
}

/// Used for verifying that the frozen promotion delta consumed by the
/// parameterized twin and the sparse model is exactly the released minus
/// pre-promotion king-pressure difference, and vanishes when the
/// safe-check gate is inactive.
#[test]
fn promoted_king_danger_delta_matches_the_retained_contrast() {
    let quiet = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    assert_eq!(king_danger_promoted_delta(&quiet), 0);
    assert_eq!(
        Classical::breakdown(&quiet),
        Classical::research_king_danger_breakdown(&quiet, false)
    );

    let active =
        Position::from_fen("r2q1rk1/1b3p2/1pn1p3/2b2n2/2B2Q2/PpB1PN2/3N1P2/R3K2R b KQ - 0 1")
            .unwrap();
    let delta = king_danger_promoted_delta(&active);
    assert_ne!(delta, 0);
    assert_eq!(
        Classical::breakdown(&active).king_pressure,
        Classical::research_king_danger_breakdown(&active, false).king_pressure + delta
    );

    let mirrored =
        Position::from_fen("r3k2r/3n1p2/pPb1pn2/2b2q2/2B2N2/1PN1P3/1B3P2/R2Q1RK1 w kq - 0 1")
            .unwrap();
    assert_eq!(king_danger_promoted_delta(&mirrored), -delta);
}

/// Used for verifying that knight, rook, pawn, and castling quiet-move
/// priors match the Java calibration values.
#[test]
fn classical_quiet_priors_match_java_calibration() {
    let evaluator = Classical;

    let knight = Position::from_fen("4k3/8/8/8/8/8/8/4K1N1 w - - 0 1").unwrap();
    let knight_move = knight.parse_uci_move("g1f3").unwrap();
    assert_eq!(
        evaluator.quiet_move_order_prior(&knight, knight_move),
        11_072
    );

    let rook = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let rook_move = rook.parse_uci_move("a1d1").unwrap();
    assert_eq!(evaluator.quiet_move_order_prior(&rook, rook_move), 1_152);

    let pawn = Position::start();
    let pawn_move = pawn.parse_uci_move("e2e4").unwrap();
    assert_eq!(evaluator.quiet_move_order_prior(&pawn, pawn_move), 1_200);

    let advanced_pawn = Position::from_fen("4k3/8/8/4P3/8/8/8/4K3 w - - 0 1").unwrap();
    let advanced_push = advanced_pawn.parse_uci_move("e5e6").unwrap();
    assert_eq!(
        evaluator.quiet_move_order_prior(&advanced_pawn, advanced_push),
        6_600
    );

    let castle = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let castle_move = castle.parse_uci_move("e1g1").unwrap();
    assert_eq!(
        evaluator.quiet_move_order_prior(&castle, castle_move),
        30_000
    );
}

/// Used for verifying that mirrored knight and pawn quiet moves receive
/// identical priors for both colors.
#[test]
fn classical_quiet_priors_are_color_symmetric() {
    let evaluator = Classical;
    let white = Position::from_fen("4k3/8/8/8/8/8/8/4K1N1 w - - 0 1").unwrap();
    let black = Position::from_fen("4k1n1/8/8/8/8/8/8/4K3 b - - 0 1").unwrap();
    let white_prior =
        evaluator.quiet_move_order_prior(&white, white.parse_uci_move("g1f3").unwrap());
    let black_prior =
        evaluator.quiet_move_order_prior(&black, black.parse_uci_move("g8f6").unwrap());
    assert_eq!(white_prior, black_prior);

    let white_pawn = Position::start();
    let mut black_pawn = Position::start();
    let null = black_pawn.make_null().unwrap();
    let white_prior =
        evaluator.quiet_move_order_prior(&white_pawn, white_pawn.parse_uci_move("e2e4").unwrap());
    let black_prior =
        evaluator.quiet_move_order_prior(&black_pawn, black_pawn.parse_uci_move("e7e5").unwrap());
    assert_eq!(white_prior, black_prior);
    black_pawn.unmake_null(null);
}

/// Used for verifying that captures, en passant, and promotions all
/// receive a zero quiet-move prior.
#[test]
fn captures_and_promotions_have_no_classical_quiet_prior() {
    let evaluator = Classical;
    let capture = Position::from_fen("q6k/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let capture_move = capture.parse_uci_move("a1a8").unwrap();
    assert_eq!(evaluator.quiet_move_order_prior(&capture, capture_move), 0);

    let en_passant = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let en_passant_move = en_passant.parse_uci_move("e5d6").unwrap();
    assert_eq!(
        evaluator.quiet_move_order_prior(&en_passant, en_passant_move),
        0
    );

    let promotion = Position::from_fen("7k/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let promotion_move = promotion.parse_uci_move("a7a8q").unwrap();
    assert_eq!(
        evaluator.quiet_move_order_prior(&promotion, promotion_move),
        0
    );
}

/// Used for verifying that castled-king recognition accepts only the c-
/// and g-files on the color's home rank.
#[test]
fn castled_square_requires_a_castling_file_and_home_rank() {
    assert!(is_castled_king_square(Color::White, Square::C1));
    assert!(is_castled_king_square(Color::White, Square::G1));
    assert!(is_castled_king_square(Color::Black, Square::C8));
    assert!(is_castled_king_square(Color::Black, Square::G8));
    assert!(!is_castled_king_square(Color::White, "b1".parse().unwrap()));
    assert!(!is_castled_king_square(Color::White, "g4".parse().unwrap()));
    assert!(!is_castled_king_square(Color::Black, "c7".parse().unwrap()));
}

/// Used for verifying that shelter counting accepts nearby forward pawns
/// and rejects distant or backward pawns for both colors.
#[test]
fn shelter_counts_only_nearby_forward_pawns() {
    let white_shelter = Position::from_fen("k7/8/8/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
    let white_king = white_shelter.king_square(Color::White);
    assert_eq!(
        shelter_file_count(&white_shelter, Color::White, white_king),
        3
    );

    let distant = Position::from_fen("k7/5PPP/8/8/8/8/8/6K1 w - - 0 1").unwrap();
    let distant_king = distant.king_square(Color::White);
    assert_eq!(shelter_file_count(&distant, Color::White, distant_king), 0);

    let behind = Position::from_fen("k7/8/8/8/6K1/8/5PPP/8 w - - 0 1").unwrap();
    let advanced_king = behind.king_square(Color::White);
    assert_eq!(shelter_file_count(&behind, Color::White, advanced_king), 0);

    let black_shelter = Position::from_fen("6k1/5ppp/8/8/8/8/8/K7 b - - 0 1").unwrap();
    let black_king = black_shelter.king_square(Color::Black);
    assert_eq!(
        shelter_file_count(&black_shelter, Color::Black, black_king),
        3
    );
}

/// Used for pinning the plumbing between every research evaluator constructor
/// and the `Classical::research_*` function it wraps.
///
/// Each flavour is built once through its public constructor with arguments
/// chosen to differ from one another, so a swapped or dropped field changes the
/// score, and is then reused along legal walks from varied roots. Its score and
/// windowed score must equal a direct call with the same arguments, its cache
/// policy must be persistent, and its quiet-move prior must be the release
/// HCE's. `research_space` and `research_eval_batch` keep their own
/// `SearchEvaluator` implementations and are not part of this wrapper.
#[test]
fn research_evaluators_match_their_direct_functions() {
    let mut flavours = research_flag_pairs();
    flavours.extend(research_composed_pairs());
    #[cfg(janus_research_tools)]
    flavours.extend(research_parameter_pairs());
    flavours.extend(research_scale_pairs());
    let roots = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "1r5k/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
        "8/5k2/4p3/2Np4/3P4/3K1P2/7b/8 w - - 69 92",
        "8/5pk1/4pr2/8/3Q1P2/7K/8/8 b - - 76 136",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        // Doubled pawns for White only: `research_pawn_structure` changes just
        // the weight of an extra pawn on a file, no other root has one, and
        // doubled pawns on both sides would cancel in the White-relative score.
        "4k3/pppp1ppp/8/8/8/2P5/PPP2PPP/4K3 w - - 0 1",
    ];
    let mut positions = 0;
    let mut distinct_scores = 0;
    let mut walked_scores: Vec<Vec<i32>> = vec![Vec::new(); flavours.len()];
    for (root_index, fen) in roots.iter().enumerate() {
        let mut position = Position::from_fen(fen).unwrap();
        for ply in 0..6 {
            positions += 1;
            let reference = flavours[0].2(&position);
            for (index, (name, evaluator, direct)) in flavours.iter_mut().enumerate() {
                let expected = direct(&position);
                let score = evaluator.evaluate(&position);
                assert_eq!(score, expected, "{name} on {}", position.to_fen());
                walked_scores[index].push(score);
                assert_eq!(
                    evaluator.evaluate_windowed(&position, -INFINITY, INFINITY),
                    (expected, true),
                    "{name} windowed on {}",
                    position.to_fen()
                );
                assert_eq!(
                    evaluator.evaluation_cache_policy(),
                    EvaluationCachePolicy::PersistentPosition,
                    "{name}"
                );
                if expected != reference {
                    distinct_scores += 1;
                }
                for mv in position.legal_moves() {
                    assert_eq!(
                        evaluator.quiet_move_order_prior(&position, mv),
                        classical_quiet_move_prior(&position, mv),
                        "{name} prior on {}",
                        position.to_fen()
                    );
                }
            }
            let moves = position.legal_moves();
            if moves.is_empty() {
                break;
            }
            let index = (ply * 17 + root_index * 29) % moves.len();
            position.make_move(moves[index]).unwrap();
        }
    }
    assert!(positions >= 36, "{positions} positions walked");
    assert!(
        distinct_scores > 100,
        "flavours should disagree with attack_state(false) on many positions"
    );
    assert_same_family_flavours_differ(&flavours, &walked_scores);
}
