//! The FEN parser under fuzzing, called directly.
//!
//! Oracle tools use [`Position::from_fen`] and [`Position::from_fen_in_variant`];
//! GUI input uses [`Position::from_fen_tolerant_in_variant`]. These are the
//! engine's widest input surface. `scripts/uci_fuzz.py` reaches them through a running engine,
//! a few hundred commands a second; here the parser is called in-process, on
//! tens of thousands of inputs in a debug build:
//!
//! * mutations of orthodox FENs, of Chess960 FENs in Shredder-FEN and X-FEN
//!   dialects, of FENs reached by random legal play, and of the hostile FENs
//!   the UCI fuzzer sends;
//! * random ASCII, random UTF-8 with multibyte and Unicode-whitespace
//!   characters, and random bytes decoded lossily.
//!
//! Three properties are checked on each input, in both dialects:
//!
//! * **nothing panics** -- a panic names the input that caused it;
//! * **`from_fen` is `from_fen_in_variant(.., false)`**, as it documents;
//! * **every accepted input survives its own FEN** -- `to_fen` parses back in
//!   the same dialect, prints the same text again, and has the same
//!   repetition key, so no field is accepted that the printer cannot
//!   reproduce.
//!
//! `JANUS_FUZZ_ITERATIONS` sets the input count, 20,000 by default, and
//! `JANUS_FUZZ_SEED` the stream; the seed line on standard error replays any
//! run.

// Each test binary compiles the whole fuzz kit and uses only part of it.
#[allow(dead_code)]
mod common;

use common::{
    chess960_start_fen, fuzz_run, lossy, mutate, random_ascii, random_bytes, random_start,
    random_utf8, walked_position, without_panic, SplitMix64, CHESS960_FENS, DEFAULT_ITERATIONS,
    ORTHODOX_FENS,
};
use janus_core::Position;

/// Used for the bytes FEN gives meaning to, which mutations and random text
/// favour so that inputs keep reaching the parser's later fields.
const FEN_ALPHABET: &[u8] = b"pnbrqkPNBRQK12345678/ -wbKQkqABCDEFGHabcdefgh0123456789";

/// Used as Chess960 seeds in X-FEN, whose `KQkq` letters name the outermost
/// rook on each side and are accepted only in the Chess960 dialect.
const XFEN_SEEDS: [&str; 2] = [
    "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w KQkq - 0 1",
    "1r2k1r1/pppppppp/8/8/8/8/PPPPPPPP/1R2K1R1 b Kq - 3 7",
];

/// Used for the walked positions a run mutates; drawing them once keeps the
/// cost of legal play out of the per-input loop.
const WALKED_POOL: usize = 256;

/// Used for replacement values of the fields after the placement, by field
/// index: side to move, castling, en passant, and the two clocks. Each list
/// mixes valid values with near misses -- a ninth rank, a sign, a value one
/// past `u16`, rook letters in the wrong order -- because the cross-field
/// checks are only reached once every field parses alone.
const FIELD_VALUES: [&[&str]; 5] = [
    &["w", "b", "W", "B", "-", "wb"],
    &[
        "-", "KQkq", "K", "Qk", "kq", "KQ", "q", "HAha", "GEge", "HBhb", "Hh", "A", "ah", "hH",
        "AH", "KQkqK", "--",
    ],
    &[
        "-", "a3", "c3", "e3", "h3", "a6", "d6", "f6", "h6", "e4", "e9", "i3", "E3", "--",
    ],
    &[
        "0", "1", "50", "99", "100", "+7", "-1", "007", "65535", "65536", " ",
    ],
    &[
        "1",
        "2",
        "40",
        "0",
        "+1",
        "-1",
        "65535",
        "65536",
        "99999999999999999999",
    ],
];

/// Used for building a FEN from fields of two others, so that every field
/// parses alone and the cross-field checks -- castling rooks against the
/// placement, the en-passant square against the side to move -- are reached
/// far more often than byte mutation reaches them.
///
/// Each field comes from `first` or `second` at random; a missing field is
/// left out, which yields four- and five-field inputs. Half the time one field
/// after the placement is replaced from [`FIELD_VALUES`].
///
/// # Arguments
///
/// * `rng` - the run's stream
/// * `first` - one parent FEN
/// * `second` - the other parent FEN
///
/// # Returns
///
/// The recombined text, fields joined by single spaces.
fn recombine(rng: &mut SplitMix64, first: &str, second: &str) -> String {
    let parents: [Vec<&str>; 2] = [
        first.split_whitespace().collect(),
        second.split_whitespace().collect(),
    ];
    let mut fields: Vec<&str> = (0..6)
        .filter_map(|index| parents[rng.below(2)].get(index).copied())
        .collect();
    if rng.one_in(2) {
        let field = rng.below(FIELD_VALUES.len());
        let value = *rng.pick(FIELD_VALUES[field]);
        if let Some(slot) = fields.get_mut(field + 1) {
            *slot = value;
        }
    }
    fields.join(" ")
}

/// Used for the hostile FENs `scripts/uci_fuzz.py` sends as `BAD_FENS`, kept
/// in step with that list by hand. Every one must be refused.
///
/// # Returns
///
/// The list, including its last entry, twenty white-king symbols, which is
/// built rather than written out so its length is exact.
fn bad_fens() -> Vec<String> {
    let mut fens: Vec<String> = [
        "",
        "8/8/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e9 0 1",
        "pppppppp/8/8/8/8/8/8/K6k w - - 0 1",
        "K7/8/8/8/8/8/8/7K w - - 0 1",
    ]
    .iter()
    .map(|&fen| fen.to_owned())
    .collect();
    fens.push("\u{2654}".repeat(20));
    fens
}

/// Used for the unmutated inputs a run starts from: every seed the kit and
/// this file know, valid or hostile.
///
/// # Returns
///
/// The orthodox, Shredder-FEN, X-FEN and hostile seeds.
fn seed_corpus() -> Vec<String> {
    ORTHODOX_FENS
        .iter()
        .chain(CHESS960_FENS.iter())
        .chain(XFEN_SEEDS.iter())
        .map(|&fen| fen.to_owned())
        .chain(bad_fens())
        .collect()
}

/// Used for counting what a run exercised, so a run that accepted nothing
/// cannot pass as a run that found nothing.
#[derive(Default)]
struct Tally {
    /// Used for counting inputs accepted in the orthodox dialect and then in the Chess960 one.
    accepted: [usize; 2],
}

/// Used for checking one input against all three properties, in both
/// dialects.
///
/// # Arguments
///
/// * `input` - candidate FEN text
/// * `tally` - counters to update
///
/// # Returns
///
/// Whether either dialect accepted `input`.
///
/// # Panics
///
/// Panics, naming `input`, when a parser panics or a property fails.
fn check(input: &str, tally: &mut Tally) -> bool {
    let plain = without_panic("Position::from_fen", &input, || Position::from_fen(input));
    let mut accepted = false;
    for chess960 in [false, true] {
        let tolerant = without_panic(
            "Position::from_fen_tolerant_in_variant",
            &(input, chess960),
            || Position::from_fen_tolerant_in_variant(input, chess960),
        );
        if let Ok((position, _)) = tolerant {
            let printed = position.to_fen();
            let dialect = position.is_chess960();
            let strict = Position::from_fen_in_variant(&printed, dialect).unwrap_or_else(|error| {
                panic!("repaired {input:?} printed invalid FEN {printed:?}: {error}")
            });
            assert_eq!(strict, position, "{input:?}");
            let (again, repairs) =
                Position::from_fen_tolerant_in_variant(&printed, dialect).unwrap();
            assert_eq!(again, position, "{input:?}");
            assert!(repairs.is_empty(), "{input:?}: {repairs:?}");
        }
        let parsed = without_panic("Position::from_fen_in_variant", &(input, chess960), || {
            Position::from_fen_in_variant(input, chess960)
        });
        if !chess960 {
            assert_eq!(
                plain.as_ref().ok(),
                parsed.as_ref().ok(),
                "from_fen and from_fen_in_variant(.., false) disagree on {input:?}"
            );
        }
        let Ok(position) = parsed else {
            continue;
        };
        let printed = without_panic("Position::to_fen", &input, || position.to_fen());
        let reparsed = Position::from_fen_in_variant(&printed, chess960).unwrap_or_else(|error| {
            panic!("{input:?} parsed (chess960 {chess960}), its FEN {printed:?} did not: {error}")
        });
        assert_eq!(
            reparsed.to_fen(),
            printed,
            "the FEN of {input:?} (chess960 {chess960}) is not a fixed point"
        );
        assert_eq!(
            reparsed.key(),
            position.key(),
            "{input:?} (chess960 {chess960}) parsed back through {printed:?} to another key"
        );
        tally.accepted[usize::from(chess960)] += 1;
        accepted = true;
    }
    accepted
}

/// Used for drawing one fuzz input.
///
/// # Arguments
///
/// * `rng` - the run's stream
/// * `seeds` - fixed seed FENs
/// * `walked` - FENs reached by random legal play
///
/// # Returns
///
/// The input, and whether it was derived from a FEN and differs from it, as
/// opposed to random text or a derivation that restored its source.
fn draw(rng: &mut SplitMix64, seeds: &[String], walked: &[String]) -> (String, bool) {
    let choice = rng.below(10);
    let source = match choice {
        0 | 1 => rng.pick(seeds).clone(),
        2..=6 => rng.pick(walked).clone(),
        7 => return (random_ascii(rng, 96, FEN_ALPHABET), false),
        8 => return (random_utf8(rng, 64, FEN_ALPHABET), false),
        _ => return (lossy(&random_bytes(rng, 96, FEN_ALPHABET)), false),
    };
    let donor = if rng.one_in(2) {
        rng.pick(seeds)
    } else {
        rng.pick(walked)
    };
    // Field recombination half the time, byte mutation otherwise, and both
    // now and then.
    let (recombined, mutated) = match rng.below(5) {
        0 | 1 => (true, false),
        2 => (true, true),
        _ => (false, true),
    };
    let mut input = source.clone();
    if recombined {
        input = recombine(rng, &input, donor);
    }
    if mutated {
        input = lossy(&mutate(
            rng,
            input.as_bytes(),
            donor.as_bytes(),
            FEN_ALPHABET,
        ));
    }
    let changed = input != source;
    (input, changed)
}

/// Used for verifying the seeds themselves before any is mutated: every valid
/// seed survives its own FEN, and every hostile FEN from the UCI fuzzer is
/// refused in both dialects.
#[test]
fn every_seed_fen_round_trips_and_every_hostile_one_is_refused() {
    let mut tally = Tally::default();
    let hostile = bad_fens();
    for seed in seed_corpus() {
        let accepted = check(&seed, &mut tally);
        assert_eq!(
            accepted,
            !hostile.contains(&seed),
            "{seed:?} was accepted: {accepted}"
        );
    }
    for index in [0, 518, 959] {
        assert!(check(&chess960_start_fen(index), &mut tally));
    }
    // Every orthodox seed parses in both dialects, the Shredder-FEN ones in
    // both because rook-file letters select Chess960 by themselves, and the
    // X-FEN ones only in Chess960.
    assert_eq!(
        tally.accepted,
        [
            ORTHODOX_FENS.len() + CHESS960_FENS.len() + 3,
            ORTHODOX_FENS.len() + CHESS960_FENS.len() + XFEN_SEEDS.len() + 3,
        ]
    );
}

/// Used for verifying that no input panics the FEN parser and that every
/// input it accepts survives its own FEN, over mutated and random inputs.
#[test]
fn no_fen_input_panics_and_every_accepted_one_round_trips() {
    let mut run = fuzz_run(0x4645_4e5f_6675_7a7a, DEFAULT_ITERATIONS);
    let seeds = seed_corpus();
    let walked: Vec<String> = (0..WALKED_POOL)
        .map(|index| {
            let start = random_start(&mut run.rng, index % 2 == 1);
            walked_position(&mut run.rng, &start, 120).to_fen()
        })
        .collect();

    let mut tally = Tally::default();
    let (mut mutants, mut accepted_mutants) = (0_usize, 0_usize);
    for _ in 0..run.iterations {
        let (input, mutated) = draw(&mut run.rng, &seeds, &walked);
        let accepted = check(&input, &mut tally);
        if mutated {
            mutants += 1;
            accepted_mutants += usize::from(accepted);
        }
    }

    // A run that accepted nothing would satisfy every assertion above. The
    // floors scale with the run and sit well under what the default seed
    // reaches (about 68 % mutants, 13 % accepted mutants, 14 % accepted as
    // Chess960); below a thousand inputs chance alone could breach them.
    if run.iterations >= 1_000 {
        assert!(
            mutants >= run.iterations / 2,
            "only {mutants} of {} inputs were mutations",
            run.iterations
        );
        assert!(
            accepted_mutants >= run.iterations / 20,
            "only {accepted_mutants} of {mutants} mutated FENs were accepted"
        );
        assert!(
            tally.accepted[1] >= run.iterations / 20,
            "only {} inputs were accepted as Chess960",
            tally.accepted[1]
        );
    }
}
