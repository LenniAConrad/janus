//! UCI move text under fuzzing: the shape parser and the legal-move resolver.
//!
//! Every move a GUI sends -- in `position ... moves`, and in `go searchmoves`
//! -- passes through [`Move::from_str`] and then
//! [`Position::parse_uci_move`], and only the second knows the position. The
//! resolver's contract is that it **returns legal moves only**: it accepts
//! king-to-final-square aliases for Chess960 castles, so the text it accepts is
//! not simply the text of a legal move, and a mistake there plays an illegal
//! move into the engine's own game. `perft_oracle.rs` pins the aliases on four
//! hand-made positions; this file checks the contract on walked ones, and on
//! fixed ones where promotions and aliases are certain, with every text a
//! coordinate move can have:
//!
//! * every from-square, to-square and promotion suffix -- none, the four
//!   pieces in either case, and two invalid letters -- 45,056 texts, through
//!   the shape parser;
//! * every from-square, to-square and lowercase suffix -- none, the four
//!   pieces, and an invalid letter -- 24,576 texts, through the resolver, on
//!   positions drawn from random legal play in both dialects. The resolver
//!   sees a text only as the shape parser's move, and the first grid shows an
//!   upper-case suffix parses to the same move as its lower-case one, so
//!   enumerating both cases here would double the cost and test nothing new;
//!   random texts still carry upper-case suffixes to it;
//! * random strings of zero to eight bytes, mostly from the move alphabet,
//!   decoded lossily so that multibyte characters appear.
//!
//! Properties:
//!
//! * **nothing panics** -- a panic names the input that caused it;
//! * **the shape parser is exact**: it accepts a text exactly when it is two
//!   distinct lowercase squares and an optional promotion letter, and the
//!   move prints back as the text, its suffix lowercased;
//! * **the resolver accepts legal moves only**: every `Ok` is in
//!   [`Position::legal_moves`], and it differs from what the text names only
//!   as a suffix-free Chess960 castle alias from the same square;
//! * **and every legal move**: each legal move resolves from its raw text
//!   and from position-aware output in both UCI notation conventions.
//!
//! `JANUS_FUZZ_ITERATIONS` counts texts: 20,000 random ones for the shape
//! parser by default, and for the resolver whole walked positions of 25,088
//! texts each, at least two and four by default. `JANUS_FUZZ_SEED` sets the
//! stream; the seed line on standard error replays any run.

// Each test binary compiles the whole fuzz kit and uses only part of it.
#[allow(dead_code)]
mod common;

use common::{
    fuzz_run, lossy, mutate, random_bytes, random_start, random_utf8, walked_position,
    without_panic, SplitMix64, DEFAULT_ITERATIONS,
};
use janus_core::{CastlingRight, Move, Position, Square};

/// Used for the bytes UCI move text gives meaning to, which random strings
/// favour so that many reach the resolver rather than failing on shape.
const MOVE_ALPHABET: &[u8] = b"abcdefgh12345678qrbnQRBN0x";

/// Used for every promotion suffix the shape grid appends: none, the four
/// promotion pieces in both cases, and a king and a pawn, which no move may
/// promote to.
const SUFFIXES: [&str; 11] = ["", "q", "r", "b", "n", "Q", "R", "B", "N", "k", "p"];

/// Used for every promotion suffix the resolver grid appends: none, the four
/// promotion pieces in the case UCI prints, and a king.
const RESOLVER_SUFFIXES: [&str; 6] = ["", "q", "r", "b", "n", "k"];

/// Used for the number of texts the resolver grid gives one position.
const GRID: usize = 64 * 64 * RESOLVER_SUFFIXES.len();

/// Used for the random texts each walked position receives besides the grid.
const RANDOM_PER_POSITION: usize = 512;

/// Used for the walked positions the default run checks, half in each
/// dialect.
const DEFAULT_POSITIONS: usize = 4;

/// Used for the positions every run checks before the walked ones, with the
/// dialect each is parsed in: the moves a walk rarely reaches and the
/// resolver treats specially. A white promotion by capture; a Chess960 king
/// whose kingside castle has a king-to-final-square alias and whose queenside
/// castle leaves it where it stands; the same for Black, mirrored; and a king
/// step to the square that also names a castle, where the exact move wins.
/// An orthodox position exercises both wire encodings for orthodox castling.
const FIXED: [(&str, bool); 5] = [
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        false,
    ),
    ("4k3/8/8/8/8/8/8/R1K4R w HA - 0 1", true),
    ("r5kr/8/8/8/8/8/8/4K3 b ha - 0 1", true),
    ("4k3/8/8/8/8/8/8/5K1R w H - 0 1", true),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", false),
];

/// Used for every square, in index order.
///
/// # Returns
///
/// All 64 squares.
fn squares() -> Vec<Square> {
    (0..64).filter_map(Square::new).collect()
}

/// Used for deciding, without the parser, whether `text` is well-formed UCI
/// coordinate move text.
///
/// # Arguments
///
/// * `text` - candidate move text
///
/// # Returns
///
/// `true` when `text` is two distinct lowercase squares and, optionally, one
/// of `qrbn` in either case.
fn well_formed(text: &str) -> bool {
    let bytes = text.as_bytes();
    let square =
        |file: u8, rank: u8| (b'a'..=b'h').contains(&file) && (b'1'..=b'8').contains(&rank);
    (bytes.len() == 4 || bytes.len() == 5)
        && square(bytes[0], bytes[1])
        && square(bytes[2], bytes[3])
        && bytes[0..2] != bytes[2..4]
        && (bytes.len() == 4 || b"qrbnQRBN".contains(&bytes[4]))
}

/// Used for checking the shape parser on one text against [`well_formed`].
///
/// # Arguments
///
/// * `text` - candidate move text
///
/// # Returns
///
/// Whether the parser accepted `text`.
///
/// # Panics
///
/// Panics, naming `text`, when the parser panics, disagrees with
/// [`well_formed`], or accepts a move that does not print back as `text`.
fn check_shape(text: &str) -> bool {
    let parsed = without_panic("Move::from_str", &text, || text.parse::<Move>());
    assert_eq!(
        parsed.is_ok(),
        well_formed(text),
        "Move::from_str on {text:?} returned {parsed:?}"
    );
    if let Ok(mv) = parsed {
        assert_eq!(
            mv.to_string(),
            text.to_ascii_lowercase(),
            "{text:?} does not print back"
        );
    }
    parsed.is_ok()
}

/// Used for counting what the resolver accepted, so that a run which
/// accepted nothing cannot pass as one which found nothing.
#[derive(Default)]
struct Tally {
    /// Used for counting texts the resolver accepted.
    accepted: usize,
    /// Used for counting accepted texts that named a promotion.
    promotions: usize,
    /// Used for counting accepted texts that were Chess960 castle aliases.
    aliases: usize,
}

/// Used for checking the resolver on one text in one position.
///
/// # Arguments
///
/// * `position` - the position the text is resolved in
/// * `fen` - `position`'s FEN, for failure messages; printing it per text
///   would cost more than the resolver
/// * `legal` - `position`'s legal moves
/// * `text` - candidate move text
/// * `tally` - counters to update
///
/// # Panics
///
/// Panics, naming the position and `text`, when the resolver panics, returns
/// a move outside `legal`, or returns a move that differs from the text other
/// than as a Chess960 castle alias.
fn check_resolver(position: &Position, fen: &str, legal: &[Move], text: &str, tally: &mut Tally) {
    let resolved = without_panic("Position::parse_uci_move", &(fen, text), || {
        position.parse_uci_move(text)
    });
    let Ok(resolved) = resolved else {
        return;
    };
    assert!(
        legal.contains(&resolved),
        "{fen}: {text:?} resolved to {resolved}, which is not legal"
    );
    tally.accepted += 1;
    if resolved.promotion().is_some() {
        tally.promotions += 1;
    }
    if resolved.to_string() != text.to_ascii_lowercase() {
        assert!(
            position.is_chess960()
                && position.is_castling_move(resolved)
                && text.len() == 4
                && text.starts_with(&resolved.from().to_string()),
            "{fen}: {text:?} resolved to {resolved}, which it does not name"
        );
        tally.aliases += 1;
    }
}

/// Used for verifying the shape parser exactly on every coordinate text the
/// grid holds.
#[test]
fn every_square_pair_and_suffix_parses_exactly_when_well_formed() {
    let mut accepted = 0_usize;
    for from in squares() {
        for to in squares() {
            for suffix in SUFFIXES {
                accepted += usize::from(check_shape(&format!("{from}{to}{suffix}")));
            }
        }
    }
    // Two distinct squares, with no suffix or one of eight letters.
    assert_eq!(accepted, 64 * 63 * 9);
}

/// Used for verifying that no short random text panics the shape parser and
/// that it accepts exactly the well-formed ones.
#[test]
fn no_short_text_panics_the_shape_parser() {
    let mut run = fuzz_run(0x4d6f_7665_5368_6170, DEFAULT_ITERATIONS);
    let mut accepted = 0_usize;
    for _ in 0..run.iterations {
        let text = random_text(&mut run.rng);
        accepted += usize::from(check_shape(&text));
    }
    if run.iterations >= 1_000 {
        assert!(
            accepted >= run.iterations / 20,
            "only {accepted} of {} texts were well-formed",
            run.iterations
        );
    }
}

/// Used for drawing one random text of zero to eight bytes.
///
/// Half are coordinate texts -- two random squares and a suffix from
/// [`SUFFIXES`] -- of which half are then mutated; the rest are random bytes
/// favouring [`MOVE_ALPHABET`], or random UTF-8 characters. Raw bytes alone
/// are well-formed a few times in ten thousand draws, which tests the
/// rejection path and little else.
///
/// # Arguments
///
/// * `rng` - the run's stream
///
/// # Returns
///
/// The text, at most eight bytes before lossy decoding.
fn random_text(rng: &mut SplitMix64) -> String {
    let mut bytes = match rng.below(8) {
        0 => random_utf8(rng, 8, MOVE_ALPHABET).into_bytes(),
        1..=3 => random_bytes(rng, 8, MOVE_ALPHABET),
        _ => {
            let squares = squares();
            let text = format!(
                "{}{}{}",
                rng.pick(&squares),
                rng.pick(&squares),
                rng.pick(&SUFFIXES)
            );
            if rng.one_in(2) {
                mutate(rng, text.as_bytes(), b"e7e8q", MOVE_ALPHABET)
            } else {
                text.into_bytes()
            }
        }
    };
    // Cutting may split a multibyte character, which lossy decoding turns
    // into U+FFFD: more multibyte input, not less.
    bytes.truncate(8);
    lossy(&bytes)
}

/// Used for checking every grid text, every legal move's raw and formatted
/// text, and [`RANDOM_PER_POSITION`] random texts on one position.
///
/// # Arguments
///
/// * `position` - the position the texts are resolved in
/// * `rng` - the run's stream
/// * `tally` - counters to update
///
/// # Panics
///
/// Panics, naming the position and the text, when a property fails.
fn check_position(position: &Position, rng: &mut SplitMix64, tally: &mut Tally) {
    let fen = position.to_fen();
    let legal = position.legal_moves();
    for from in squares() {
        for to in squares() {
            for suffix in RESOLVER_SUFFIXES {
                let text = format!("{from}{to}{suffix}");
                check_resolver(position, &fen, &legal, &text, tally);
            }
        }
    }
    let mut chess960_receiver = None;
    for &mv in &legal {
        assert_eq!(
            position.parse_uci_move(&mv.to_string()).ok(),
            Some(mv),
            "{fen}: legal move {mv} is refused as its own text"
        );
        for flag in [false, true] {
            let text = position.uci_move_string(mv, flag);
            let (receiver, expected) =
                if flag && !position.is_chess960() && position.is_castling_move(mv) {
                    // The requested wire dialect uses rook-source notation and
                    // needs a receiver with the same castling encoding.
                    let receiver = chess960_receiver
                        .get_or_insert_with(|| Position::from_fen_in_variant(&fen, true).unwrap());
                    let kingside = mv.to().file() > mv.from().file();
                    let right = CastlingRight::for_side(position.side_to_move(), kingside);
                    let rook = position.castling_rook_square(right).unwrap();
                    (&*receiver, Move::new(mv.from(), rook, None))
                } else {
                    (position, mv)
                };
            assert_eq!(
                receiver.parse_uci_move(&text),
                Ok(expected),
                "{fen}: legal move {mv} formatted as {text:?} with UCI_Chess960={flag}"
            );
        }
    }
    for _ in 0..RANDOM_PER_POSITION {
        let text = random_text(rng);
        check_resolver(position, &fen, &legal, &text, tally);
    }
}

/// Used for verifying, on fixed and walked positions in both dialects, that
/// every move text the resolver accepts is legal, and that every legal move
/// is accepted from its raw text and both output conventions.
#[test]
fn every_move_text_accepted_on_a_walked_position_is_legal() {
    let per_position = GRID + RANDOM_PER_POSITION;
    let mut run = fuzz_run(0x5061_7273_6555_4349, DEFAULT_POSITIONS * per_position);
    let mut tally = Tally::default();
    for (fen, chess960) in FIXED {
        let position = Position::from_fen_in_variant(fen, chess960)
            .unwrap_or_else(|error| panic!("the fixed position {fen} is illegal: {error}"));
        check_position(&position, &mut run.rng, &mut tally);
    }
    // The fixed positions guarantee both special cases whatever the walks
    // reach, so a resolver that stopped producing either is caught.
    assert!(tally.promotions >= 4, "promotions: {}", tally.promotions);
    assert!(tally.aliases >= 2, "castle aliases: {}", tally.aliases);

    let positions = run.iterations.div_ceil(per_position).max(2);
    for index in 0..positions {
        let start = random_start(&mut run.rng, index % 2 == 1);
        let position = walked_position(&mut run.rng, &start, 80);
        check_position(&position, &mut run.rng, &mut tally);
    }
}
