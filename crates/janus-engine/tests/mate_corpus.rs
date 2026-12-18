//! A frozen corpus of forced mates, checked two independent ways.
//!
//! `oracle/golden/v1/mate-corpus.tsv` holds positions where the side to move
//! has exactly one first move that forces mate within one, two or three
//! moves, and (for two and three) that first move is quiet: no capture, no
//! promotion and no check. A mate found by a search that prunes, reduces and
//! trusts a transposition table is easy to lose to a bug in any of those; a
//! mate that must be found through a quiet move is where a loss shows first.
//!
//! * **The corpus is verified without the search.** [`forced_first_moves`]
//!   is an exhaustive mate solver written against `janus-core`'s legal move
//!   generator alone. Every row must be a mate in exactly the stated number
//!   of moves, and its stored move must be the only first move that forces
//!   it. A corrupted or mistyped row fails here, whatever the engine does.
//! * **The search is measured against it.** Classical alpha-beta at a fixed
//!   node budget, one thread, must return the stored move with a mate score on
//!   at least [`FLOOR`] rows per distance. A row is solved when the stored move
//!   comes back with any mate for the side to move; a longer mate than the
//!   shortest still wins the game. The search is deterministic at `Threads=1`,
//!   so the floor is a regression bound and not a flaky timing threshold.
//! * **The corpus regenerates.** The slow tier replays the seeded generator and
//!   compares byte for byte, so the file is provably what the recipe in its
//!   header says. `JANUS_MATE_CORPUS_UPDATE=1` rewrites it deliberately.
//!
//! The positions are the last few plies of seeded uniformly random games, out
//! of the orthodox array, that ended in checkmate. The corpus is *not* a
//! strength measure: nothing here says how well Janus plays, only that it still
//! finds mates it used to find.

use janus_core::{Move, Position};
use janus_engine::{mate_moves, AlphaBeta, Classical, SearchLimits};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Used for the frozen corpus, compiled in so the test needs no working directory.
const CORPUS: &str = include_str!("../../../oracle/golden/v1/mate-corpus.tsv");

/// Used for locating the corpus in the checkout, for the deliberate rewrite.
const CORPUS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../oracle/golden/v1/mate-corpus.tsv"
);

/// Used for naming the variable that makes the regeneration test rewrite the
/// corpus instead of comparing against it.
const UPDATE_VARIABLE: &str = "JANUS_MATE_CORPUS_UPDATE";

/// Used for the seed of the generator's single random stream; part of the frozen recipe.
const SEED: u64 = 0x4d61_7465_436f_7270;

/// Used for the number of rows the corpus holds for a mate in one, two and three moves.
const QUOTAS: [usize; 3] = [10, 40, 30];

/// Used for the number of plies back from a checkmate within which positions are
/// examined; only the positions with the mating side to move are, so three of them.
const TAIL: usize = 6;

/// Used for the largest halfmove clock a kept position may carry.
const MAX_HALFMOVE_CLOCK: u32 = 80;

/// Used for the longest random game, in plies.
const LAST_PLY: usize = 400;

/// Used for the most random games the generator plays before it gives up. Reaching it
/// with a quota unfilled means the recipe and the corpus have drifted apart.
const MAX_GAMES: usize = 200_000;

/// Used for the node budget each corpus position gets in the search test.
const NODES: u64 = 50_000;

/// Used for the number of rows per mate distance the search must solve: one, two, three.
///
/// Set from the measured counts at `NODES` on the commit that froze the corpus
/// (10, 34 and 12), less a tenth, so retuning noise passes and a change that
/// breaks mate scores or quiet-move reductions wholesale does not. The floor is
/// a regression bound, not a target: Stockfish 18 on one thread at 200,000
/// nodes solves 78 of the 80 rows, so the three-move column in particular is
/// a measured weakness of the Classical search (`JAN-SEARCH-MATE-IN-THREE`).
const FLOOR: [usize; 3] = [10, 31, 10];

/// Used for the generator's only source of randomness: Steele, Lea and
/// Flood's `SplitMix64`, which the engine's other test crates also use.
struct SplitMix64 {
    /// Used for the stream's running state.
    state: u64,
}

impl SplitMix64 {
    /// Used for drawing one value and advancing the stream.
    ///
    /// # Returns
    ///
    /// The next 64 pseudo-random bits.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// Used for picking an index.
    ///
    /// # Arguments
    ///
    /// * `bound` - exclusive upper bound, at least one
    ///
    /// # Returns
    ///
    /// A value in `0..bound`; the modulo bias is irrelevant for a bound this
    /// small against 64 bits.
    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next_u64() % u64::try_from(bound).unwrap_or(1)).unwrap_or(0)
    }
}

/// Used for asking whether the defender, to move, loses by force.
///
/// # Arguments
///
/// * `position` - position with the defender to move
/// * `moves` - how many further moves the attacker has, counting the one that
///   answers this position
///
/// # Returns
///
/// `true` when the defender is mated now, or every legal reply allows the
/// attacker a mate within `moves`. Stalemate and a defender with no reply
/// left to lose to are `false`.
fn defender_loses(position: &mut Position, moves: u32) -> bool {
    let replies = position.legal_moves();
    if replies.is_empty() {
        return position.in_check(position.side_to_move());
    }
    if moves == 0 {
        return false;
    }
    for reply in replies {
        let undo = position.make_move(reply).expect("a legal move applies");
        let mated = attacker_mates(position, moves);
        position.unmake_move(reply, undo);
        if !mated {
            return false;
        }
    }
    true
}

/// Used for asking whether the side to move can force mate.
///
/// # Arguments
///
/// * `position` - position with the attacker to move
/// * `moves` - how many moves the attacker has, counting the one to play now
///
/// # Returns
///
/// `true` when some legal move leaves the defender losing by force within the
/// remaining `moves - 1` replies.
fn attacker_mates(position: &mut Position, moves: u32) -> bool {
    if moves == 0 {
        return false;
    }
    for mv in position.legal_moves() {
        let undo = position.make_move(mv).expect("a legal move applies");
        let mates = defender_loses(position, moves - 1);
        position.unmake_move(mv, undo);
        if mates {
            return true;
        }
    }
    false
}

/// Used for listing every first move that forces mate.
///
/// # Arguments
///
/// * `position` - position with the attacker to move
/// * `moves` - mate distance in full moves
///
/// # Returns
///
/// All legal moves after which the defender is mated within `moves - 1`
/// further attacker moves, in generation order.
fn forced_first_moves(position: &mut Position, moves: u32) -> Vec<Move> {
    let mut found = Vec::new();
    for mv in position.legal_moves() {
        let undo = position.make_move(mv).expect("a legal move applies");
        let mates = defender_loses(position, moves - 1);
        position.unmake_move(mv, undo);
        if mates {
            found.push(mv);
        }
    }
    found
}

/// Used for deciding whether a first move is a quiet one.
///
/// # Arguments
///
/// * `position` - position before the move
/// * `mv` - a legal move in it
///
/// # Returns
///
/// `true` when it captures nothing, promotes nothing and gives no check.
fn is_quiet(position: &Position, mv: Move) -> bool {
    if mv.promotion().is_some() || position.is_capture(mv) {
        return false;
    }
    let mut after = position.clone();
    after.make_move(mv).expect("a legal move applies");
    !after.in_check(after.side_to_move())
}

/// Used for replaying the recipe in the corpus header.
///
/// Plays seeded uniformly random games from the orthodox array. A game that
/// ends in checkmate offers the positions [`TAIL`] plies back from the mate,
/// where the side to move has a forced mate far more often than anywhere else
/// in random play, and each is asked for its shortest forced mate up to three
/// moves. A position is kept when that mate has exactly one first move, the
/// move is quiet for distances above one, the distance's quota is open, and
/// the placement has not been kept before.
///
/// # Returns
///
/// The corpus file's text: header, then `id`, `mate_in`, `move`, `fen`
/// separated by tabs, ordered by distance and then by discovery.
///
/// # Panics
///
/// Panics when [`MAX_GAMES`] games do not fill every quota.
fn generate() -> String {
    let mut rng = SplitMix64 { state: SEED };
    let mut kept: [Vec<(Move, String)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut seen: HashSet<String> = HashSet::new();
    let mut games = 0_usize;
    while kept
        .iter()
        .zip(QUOTAS)
        .any(|(rows, quota)| rows.len() < quota)
    {
        assert!(
            games < MAX_GAMES,
            "{MAX_GAMES} games did not fill the quotas {QUOTAS:?}"
        );
        games += 1;
        let mut position = Position::start();
        let mut trail: Vec<Position> = Vec::new();
        let mut mated = false;
        for _ in 0..LAST_PLY {
            let legal = position.legal_moves();
            if legal.is_empty() {
                mated = position.in_check(position.side_to_move());
                break;
            }
            trail.push(position.clone());
            let chosen = legal[rng.below(legal.len())];
            position.make_move(chosen).expect("a legal move applies");
        }
        if !mated {
            continue;
        }
        for back in (1..=TAIL).step_by(2) {
            let Some(index) = trail.len().checked_sub(back) else {
                break;
            };
            let mut candidate = trail[index].clone();
            // A clock near the fifty-move limit makes the search score the root
            // as a draw before it looks for the mate, which tests the rule and
            // not the mate finding.
            if candidate
                .to_fen()
                .split_whitespace()
                .nth(4)
                .and_then(|text| text.parse::<u32>().ok())
                > Some(MAX_HALFMOVE_CLOCK)
            {
                continue;
            }
            for (slot, moves) in [1_u32, 2, 3].into_iter().enumerate() {
                let firsts = forced_first_moves(&mut candidate, moves);
                if firsts.is_empty() {
                    continue;
                }
                let fen = candidate.to_fen();
                let placement = fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
                if let [only] = firsts[..] {
                    let eligible = moves == 1 || is_quiet(&candidate, only);
                    if eligible && kept[slot].len() < QUOTAS[slot] && seen.insert(placement) {
                        kept[slot].push((only, fen));
                    }
                }
                break;
            }
        }
    }
    let mut text = String::new();
    writeln!(
        text,
        "# Forced mates found by exhaustive search over janus-core's legal moves, from the last {TAIL}\n\
         # plies of seeded random orthodox games that ended in checkmate (SplitMix64 seed {SEED:#x}).\n\
         # Each position has exactly one first move that forces mate in the stated number of moves and\n\
         # no shorter forced mate; for two and three moves that move is quiet (no capture, promotion\n\
         # or check) and the halfmove clock is at most {MAX_HALFMOVE_CLOCK}. Regenerate with JANUS_MATE_CORPUS_UPDATE=1 and the slow tier's mate_corpus test.\n\
         # id\tmate_in\tmove\tfen"
    )
    .expect("writing to a String cannot fail");
    let mut id = 0_usize;
    for (index, rows) in kept.iter().enumerate() {
        for (mv, fen) in rows {
            id += 1;
            writeln!(text, "m{id:03}\t{}\t{mv}\t{fen}", index + 1)
                .expect("writing to a String cannot fail");
        }
    }
    eprintln!("mate corpus: {games} games");
    text
}

/// One parsed corpus row.
struct Row {
    /// Used for the row's name, `m001` onwards.
    id: String,
    /// Used for the stated mate distance in moves.
    mate_in: u32,
    /// Used for the stored first move in UCI text.
    mv: String,
    /// Used for the position's FEN.
    fen: String,
}

/// Used for reading the compiled-in corpus.
///
/// # Returns
///
/// Every data row, in file order.
///
/// # Panics
///
/// Panics on a row that does not have exactly four tab-separated fields.
fn rows() -> Vec<Row> {
    CORPUS
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 4, "malformed corpus row: {line}");
            Row {
                id: fields[0].to_owned(),
                mate_in: fields[1].parse().expect("mate_in is a number"),
                mv: fields[2].to_owned(),
                fen: fields[3].to_owned(),
            }
        })
        .collect()
}

/// Used for verifying that the corpus has the shape its header promises.
#[test]
fn the_corpus_holds_the_promised_number_of_rows_per_distance() {
    let rows = rows();
    for (index, quota) in QUOTAS.into_iter().enumerate() {
        let distance = u32::try_from(index + 1).expect("three distances");
        let count = rows.iter().filter(|row| row.mate_in == distance).count();
        assert_eq!(count, quota, "mate-in-{distance} rows");
    }
    let distinct: HashSet<&str> = rows.iter().map(|row| row.fen.as_str()).collect();
    assert_eq!(distinct.len(), rows.len(), "a position appears twice");
}

/// Used for verifying every row by exhaustive search, without the engine.
///
/// The stored move must be a legal move, the only first move that forces mate
/// within the stated distance, and no forced mate may exist in fewer moves, so
/// the stated distance is the distance. Quiet-key rows must also give no check.
#[test]
fn every_row_is_the_unique_shortest_forced_mate_by_exhaustive_search() {
    for row in rows() {
        let mut position = Position::from_fen(&row.fen)
            .unwrap_or_else(|error| panic!("{}: {} did not parse: {error}", row.id, row.fen));
        for shorter in 1..row.mate_in {
            assert!(
                forced_first_moves(&mut position, shorter).is_empty(),
                "{}: {} has a mate in {shorter}, so it is not a mate in {}",
                row.id,
                row.fen,
                row.mate_in
            );
        }
        let firsts = forced_first_moves(&mut position, row.mate_in);
        let names: Vec<String> = firsts.iter().map(ToString::to_string).collect();
        assert_eq!(
            names,
            vec![row.mv.clone()],
            "{}: {} forces mate in {} through {names:?}",
            row.id,
            row.fen,
            row.mate_in
        );
        if row.mate_in > 1 {
            assert!(
                is_quiet(&position, firsts[0]),
                "{}: {} is not a quiet key move",
                row.id,
                row.mv
            );
        }
    }
}

/// Used for measuring the search against the corpus at a fixed node budget.
///
/// A row counts as solved when the search returns the stored move and reports
/// a mate for the side to move, whatever its length. `Threads=1` and
/// a fresh table per position make the count a pure function of the code.
#[test]
fn the_search_solves_at_least_the_floor_of_every_distance() {
    let mut solved = [0_usize; 3];
    let mut failures = Vec::new();
    for row in rows() {
        let position = Position::from_fen(&row.fen).expect("the corpus parses");
        let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 16);
        let result = searcher
            .search(&position, SearchLimits::depth(24).with_nodes(NODES))
            .unwrap_or_else(|error| panic!("{}: search failed: {error:?}", row.id));
        let found = result.best_move.map(|mv| mv.to_string());
        let mating = mate_moves(result.score).is_some_and(|distance| distance > 0);
        if found.as_deref() == Some(row.mv.as_str()) && mating {
            solved[usize::try_from(row.mate_in).expect("a small distance") - 1] += 1;
        } else {
            failures.push(format!(
                "{} mate in {}: {} {found:?} score {} nodes {} depth {}",
                row.id, row.mate_in, row.fen, result.score, result.nodes, result.depth
            ));
        }
    }
    eprintln!("mate corpus: solved {solved:?} of {QUOTAS:?} at {NODES} nodes");
    for (index, floor) in FLOOR.into_iter().enumerate() {
        assert!(
            solved[index] >= floor,
            "mate in {}: solved {} of {}, floor {floor}; misses:\n{}",
            index + 1,
            solved[index],
            QUOTAS[index],
            failures.join("\n")
        );
    }
}

/// Used for deciding whether [`UPDATE_VARIABLE`] asks for the corpus to be
/// rewritten.
///
/// Only the exact value `1` does: `0`, an empty value or any other text must
/// not silently replace the frozen file with whatever the generator produced
/// and pass without comparing.
///
/// # Arguments
///
/// * `value` - the variable's value, or `None` when it is unset
///
/// # Returns
///
/// `true` when the file is to be rewritten.
fn update_requested(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

/// Used for proving that only the documented value `1` rewrites the corpus.
#[test]
fn only_the_value_one_requests_a_rewrite() {
    use std::ffi::OsStr;
    assert!(update_requested(Some(OsStr::new("1"))));
    for value in ["0", "", "true", "yes", "11", " 1"] {
        assert!(!update_requested(Some(OsStr::new(value))), "{value:?}");
    }
    assert!(!update_requested(None));
}

/// Used for verifying that the committed file is what its recipe produces.
///
/// With `JANUS_MATE_CORPUS_UPDATE=1` the file is rewritten instead, which is
/// how a deliberate change to the recipe lands.
#[test]
#[ignore = "replays the generator: minutes in a debug build; run in release by the slow gate"]
fn the_corpus_regenerates_byte_for_byte_from_its_recipe() {
    let generated = generate();
    if update_requested(std::env::var_os(UPDATE_VARIABLE).as_deref()) {
        std::fs::write(CORPUS_PATH, &generated).expect("the corpus path is writable");
        return;
    }
    assert!(
        generated == CORPUS,
        "mate-corpus.tsv differs from its recipe; rerun with {UPDATE_VARIABLE}=1 if the recipe changed on purpose"
    );
}

/// Explicit mate searches get the distance as an input. Check the quiet key
/// and exact distance separately from the ordinary search regression floor.
#[test]
fn explicit_mate_search_finds_the_unique_key_at_each_distance() {
    for row in rows() {
        let position = Position::from_fen(&row.fen).unwrap();
        let moves = u8::try_from(row.mate_in).unwrap();
        let limits = SearchLimits::depth(2 * moves - 1)
            .with_nodes(NODES)
            .with_mate_moves(moves);
        let result = AlphaBeta::with_tt_entries(Classical, 1 << 16)
            .search(&position, limits)
            .unwrap();
        assert_eq!(result.best_move.unwrap().to_string(), row.mv, "{}", row.id);
        assert_eq!(
            mate_moves(result.score),
            Some(i32::from(moves)),
            "{}",
            row.id
        );
        assert!(result.nodes <= NODES, "{}", row.id);
    }
}
