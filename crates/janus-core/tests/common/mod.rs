//! The dependency-free fuzz kit shared by `janus-core`'s integration tests.
//!
//! Every random choice a test in this directory makes comes from
//! [`SplitMix64`], so "the same run" means one thing here and a failing fuzz
//! run is reproduced from the one seed line it printed. Each integration test
//! file is its own crate and includes this module with `mod common;`; a file
//! uses only part of the kit, which is why every `mod common;` carries an
//! explained `dead_code` allowance.
//!
//! # One generator, not three
//!
//! Before `JAN-FUZZ-01` the random walks in `key_properties.rs` and
//! `perft_oracle.rs` each carried a private generator: a 64-bit LCG and a
//! xorshift64. Neither test pins a value that depends on its generator's exact
//! sequence -- no key, count or hash is compared against a stored number; each
//! asserts only coverage floors, such as "more than fifty positions had a
//! capturable en-passant square" -- so both moved onto this generator rather
//! than the kit preserving their sequences. Every floor was re-measured on the
//! new walks before the switch was committed. The new walks did reach one case
//! the old ones never had, a pinned en-passant capturer, and it exposed a fault
//! in a test's oracle rather than in the rules; the en-passant test in
//! `key_properties.rs` records it.
//!
//! # What a fuzz test gets
//!
//! * [`SplitMix64`], seeded and stateless across runs;
//! * [`LegalWalk`] and [`walked_position`], random legal play from an orthodox
//!   or Chess960 start, including all 960 Chess960 back ranks through
//!   [`chess960_start_fen`];
//! * byte mutators -- [`flip_bit`], [`overwrite_byte`], [`insert_byte`],
//!   [`delete_byte`], [`truncate`] and [`splice`], composed by [`mutate`] -- and
//!   random ASCII, UTF-8 and byte strings;
//! * [`fuzz_run`], which reads `JANUS_FUZZ_ITERATIONS` and `JANUS_FUZZ_SEED`
//!   and prints the seed line.

use janus_core::{Move, Position};
use std::env::VarError;
use std::fmt::Debug;
use std::io::Write;
use std::panic::{catch_unwind, UnwindSafe};

/// Used for naming the environment variable that overrides a fuzz test's
/// input count.
pub const ITERATIONS_VARIABLE: &str = "JANUS_FUZZ_ITERATIONS";

/// Used for naming the environment variable that overrides a fuzz test's
/// default seed, to explore inputs the fixed seed never reaches.
pub const SEED_VARIABLE: &str = "JANUS_FUZZ_SEED";

/// Used as the input count of a fuzz test that does not choose its own: what a
/// debug build gets through in a few seconds on a loaded host.
pub const DEFAULT_ITERATIONS: usize = 20_000;

/// Used for bounding `JANUS_FUZZ_ITERATIONS`, so a mistyped count cannot keep
/// a test running for days. A larger request is clamped, and the seed line
/// says so.
pub const MAX_ITERATIONS: usize = 10_000_000;

/// Used for every random choice in the integration tests: Steele, Lea and
/// Flood's `SplitMix64`.
///
/// Its whole state is one `u64` advanced by a fixed odd constant, so every
/// seed, zero included, gives a full-period stream, and its output function
/// mixes thoroughly enough that seeds differing in one bit give unrelated
/// streams. That is what lets a test derive one independent walk per index as
/// `base ^ index`.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    /// Used for holding the counter the output function mixes; advanced by
    /// `0x9e37_79b9_7f4a_7c15` on every draw.
    state: u64,
}

impl SplitMix64 {
    /// Used for starting a stream that is the same on every run and host.
    ///
    /// # Arguments
    ///
    /// * `seed` - initial state; every value, zero included, is valid
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Used for drawing the next 64 random bits.
    ///
    /// # Returns
    ///
    /// The mixed value of the advanced counter.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// Used for drawing an index below `bound`.
    ///
    /// The draw is the high half of the 128-bit product of 64 random bits and
    /// `bound`, which uses the generator's best bits and needs no division.
    ///
    /// # Arguments
    ///
    /// * `bound` - exclusive upper limit; must be positive
    ///
    /// # Returns
    ///
    /// A value in `0..bound`.
    ///
    /// # Panics
    ///
    /// Panics when `bound` is zero, which is a test asking to choose from
    /// nothing.
    pub fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "cannot draw an index below zero");
        let product = u128::from(self.next_u64()) * bound as u128;
        usize::try_from(product >> 64).expect("the high half is below the usize bound")
    }

    /// Used for a random yes-or-no with probability `1 / denominator`.
    ///
    /// # Arguments
    ///
    /// * `denominator` - the inverse probability of `true`; must be positive
    ///
    /// # Returns
    ///
    /// `true` once in `denominator` draws on average.
    pub fn one_in(&mut self, denominator: usize) -> bool {
        self.below(denominator) == 0
    }

    /// Used for drawing one uniformly random byte.
    ///
    /// # Returns
    ///
    /// The top eight bits of the next draw.
    pub fn byte(&mut self) -> u8 {
        self.next_u64().to_be_bytes()[0]
    }

    /// Used for choosing one element of a non-empty slice.
    ///
    /// # Arguments
    ///
    /// * `items` - candidates; must not be empty
    ///
    /// # Returns
    ///
    /// A reference to the chosen element.
    pub fn pick<'items, T>(&mut self, items: &'items [T]) -> &'items T {
        &items[self.below(items.len())]
    }
}

/// Used for a random game: a position that plays uniformly random legal moves
/// from its start.
///
/// Every move it plays comes from [`Position::legal_moves`] of the position it
/// is played in, so a walk never leaves the set of positions reachable by
/// legal play from its start.
pub struct LegalWalk {
    /// Used for tracking the position after every move played so far.
    position: Position,
    /// Used for giving the walk its own stream, so that two walks with different seeds
    /// are independent whatever else the test draws in between.
    rng: SplitMix64,
}

impl LegalWalk {
    /// Used for starting a walk.
    ///
    /// # Arguments
    ///
    /// * `start` - the position the walk plays from; its variant is kept
    /// * `seed` - the walk's stream seed
    pub const fn new(start: Position, seed: u64) -> Self {
        Self {
            position: start,
            rng: SplitMix64::new(seed),
        }
    }

    /// Used for reading the position the walk has reached.
    ///
    /// # Returns
    ///
    /// The position after every move [`Self::step`] has played.
    pub const fn position(&self) -> &Position {
        &self.position
    }

    /// Used for taking the position the walk has reached.
    ///
    /// # Returns
    ///
    /// The position after every move [`Self::step`] has played.
    pub fn into_position(self) -> Position {
        self.position
    }

    /// Used for playing one uniformly random legal move.
    ///
    /// # Returns
    ///
    /// The move played, or `None` when the side to move is mated or
    /// stalemated, in which case the position is unchanged.
    ///
    /// # Panics
    ///
    /// Panics when a move from [`Position::legal_moves`] fails to apply,
    /// which is a rules bug rather than a property of the walk.
    pub fn step(&mut self) -> Option<Move> {
        let legal = self.position.legal_moves();
        if legal.is_empty() {
            return None;
        }
        let chosen = legal[self.rng.below(legal.len())];
        self.position
            .make_move(chosen)
            .expect("a legal move must apply");
        Some(chosen)
    }
}

/// Used for drawing a position from random legal play.
///
/// # Arguments
///
/// * `rng` - the test's stream, which seeds the walk and its length
/// * `start` - the position to play from
/// * `max_plies` - longest walk; the length is uniform in `0..=max_plies`
///
/// # Returns
///
/// The position after the walk, which ends early at mate or stalemate.
pub fn walked_position(rng: &mut SplitMix64, start: &Position, max_plies: usize) -> Position {
    let plies = rng.below(max_plies + 1);
    let mut walk = LegalWalk::new(start.clone(), rng.next_u64());
    for _ in 0..plies {
        if walk.step().is_none() {
            break;
        }
    }
    walk.into_position()
}

/// Used as orthodox walk starts and FEN mutation seeds: the initial position
/// and the Chess Programming Wiki perft positions, which between them hold
/// every castling right, an en-passant square, and pawns one step from
/// promotion.
pub const ORTHODOX_FENS: [&str; 6] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "rnbqkb1r/pp1p1ppp/2p5/4P3/2B5/8/PPP1NnPP/RNBQK2R b KQkq - 0 6",
];

/// Used as Chess960 walk starts and FEN mutation seeds, in Shredder-FEN: two
/// starts, a middlegame, and the castles `perft_oracle.rs` pins by hand -- a
/// king that does not move, a king already on its final square, and a king
/// step that is also a castle alias.
pub const CHESS960_FENS: [&str; 7] = [
    "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
    "nrbbnkqr/pppppppp/8/8/8/8/PPPPPPPP/NRBBNKQR w HBhb - 0 1",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
    "r5kr/8/8/8/8/8/8/4K3 b ha - 0 1",
    "4k3/8/8/8/8/8/8/6KR w H - 0 1",
    "4k3/8/8/8/8/8/8/5K1R w H - 0 1",
];

/// Used for naming a Chess960 start by its Scharnagl number.
///
/// The number fixes the back rank as `light bishop + 4 * (dark bishop + 4 *
/// (queen + 6 * knights))`: the light-squared bishop on file b, d, f or h,
/// the dark-squared one on a, c, e or g, the queen on one of the six files
/// left, the knights on one of the ten pairs of the five left, and rook,
/// king, rook on the last three in that order. Number 518 is the orthodox
/// array.
///
/// # Arguments
///
/// * `index` - Scharnagl number in `0..960`
///
/// # Returns
///
/// The start as six-field Shredder-FEN with all four castling rights.
///
/// # Panics
///
/// Panics when `index` is 960 or more.
pub fn chess960_start_fen(index: usize) -> String {
    /// Used for the ten ways to put two knights on five free files, as
    /// positions among those files in Scharnagl's order.
    const KNIGHT_PAIRS: [(usize, usize); 10] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
        (3, 4),
    ];
    assert!(
        index < 960,
        "Chess960 starts are numbered 0..960, not {index}"
    );
    let mut rank: [Option<u8>; 8] = [None; 8];
    rank[2 * (index % 4) + 1] = Some(b'B');
    rank[2 * (index / 4 % 4)] = Some(b'B');
    let free = |rank: &[Option<u8>; 8]| -> Vec<usize> {
        (0..8).filter(|&file| rank[file].is_none()).collect()
    };
    let queen = free(&rank)[index / 16 % 6];
    rank[queen] = Some(b'Q');
    let (first, second) = KNIGHT_PAIRS[index / 96];
    let open = free(&rank);
    rank[open[first]] = Some(b'N');
    rank[open[second]] = Some(b'N');
    let last = free(&rank);
    rank[last[0]] = Some(b'R');
    rank[last[1]] = Some(b'K');
    rank[last[2]] = Some(b'R');
    let white: String = rank
        .iter()
        .map(|piece| char::from(piece.unwrap_or(b'?')))
        .collect();
    let file = |column: usize, base: u8| char::from(base + u8::try_from(column).unwrap_or(0));
    format!(
        "{}/pppppppp/8/8/8/8/PPPPPPPP/{white} w {}{}{}{} - 0 1",
        white.to_ascii_lowercase(),
        file(last[2], b'A'),
        file(last[0], b'A'),
        file(last[2], b'a'),
        file(last[0], b'a'),
    )
}

/// Used for drawing a start position in either variant.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `chess960` - whether to draw a Chess960 start
///
/// # Returns
///
/// An orthodox position from [`ORTHODOX_FENS`], or a Chess960 position:
/// half the time one of [`CHESS960_FENS`], otherwise one of the 960 starts.
/// Chess960 positions are parsed in the Chess960 dialect.
pub fn random_start(rng: &mut SplitMix64, chess960: bool) -> Position {
    let fen = if !chess960 {
        (*rng.pick(&ORTHODOX_FENS)).to_owned()
    } else if rng.one_in(2) {
        (*rng.pick(&CHESS960_FENS)).to_owned()
    } else {
        chess960_start_fen(rng.below(960))
    };
    Position::from_fen_in_variant(&fen, chess960)
        .unwrap_or_else(|error| panic!("the kit's start {fen} is illegal: {error}"))
}

/// Used for inverting one random bit of `bytes`; empty input is unchanged.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `bytes` - input to mutate in place
pub fn flip_bit(rng: &mut SplitMix64, bytes: &mut [u8]) {
    if !bytes.is_empty() {
        let at = rng.below(bytes.len());
        bytes[at] ^= 1 << rng.below(8);
    }
}

/// Used for drawing a byte half the time from `alphabet` and otherwise from
/// all 256, so mutations keep producing near-valid input.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `alphabet` - bytes the format under test gives meaning to; may be empty
///
/// # Returns
///
/// The drawn byte.
fn fresh_byte(rng: &mut SplitMix64, alphabet: &[u8]) -> u8 {
    if !alphabet.is_empty() && rng.one_in(2) {
        *rng.pick(alphabet)
    } else {
        rng.byte()
    }
}

/// Used for replacing one random byte of `bytes`; empty input is unchanged.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `bytes` - input to mutate in place
/// * `alphabet` - bytes the replacement favours, see [`fresh_byte`]
pub fn overwrite_byte(rng: &mut SplitMix64, bytes: &mut [u8], alphabet: &[u8]) {
    if !bytes.is_empty() {
        let at = rng.below(bytes.len());
        bytes[at] = fresh_byte(rng, alphabet);
    }
}

/// Used for inserting one byte at a random offset, the end included.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `bytes` - input to mutate in place
/// * `alphabet` - bytes the insertion favours, see [`fresh_byte`]
pub fn insert_byte(rng: &mut SplitMix64, bytes: &mut Vec<u8>, alphabet: &[u8]) {
    let at = rng.below(bytes.len() + 1);
    let byte = fresh_byte(rng, alphabet);
    bytes.insert(at, byte);
}

/// Used for removing one random byte; empty input is unchanged.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `bytes` - input to mutate in place
pub fn delete_byte(rng: &mut SplitMix64, bytes: &mut Vec<u8>) {
    if !bytes.is_empty() {
        let at = rng.below(bytes.len());
        bytes.remove(at);
    }
}

/// Used for cutting `bytes` to a random length, possibly zero or unchanged.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `bytes` - input to mutate in place
pub fn truncate(rng: &mut SplitMix64, bytes: &mut Vec<u8>) {
    let length = rng.below(bytes.len() + 1);
    bytes.truncate(length);
}

/// Used for joining a random prefix of `bytes` to a random suffix of `donor`.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `bytes` - input to mutate in place; keeps a prefix
/// * `donor` - second input; supplies the suffix
pub fn splice(rng: &mut SplitMix64, bytes: &mut Vec<u8>, donor: &[u8]) {
    let cut = rng.below(bytes.len() + 1);
    let from = rng.below(donor.len() + 1);
    bytes.truncate(cut);
    bytes.extend_from_slice(&donor[from..]);
}

/// Used for applying one to three random mutations in sequence: one half the
/// time, because a single change is what most often leaves a structured input
/// valid enough to reach the code past its first check, and two or three
/// otherwise.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `input` - bytes to start from
/// * `donor` - second input for [`splice`]
/// * `alphabet` - bytes the format under test gives meaning to
///
/// # Returns
///
/// The mutated bytes, which need not be UTF-8.
pub fn mutate(rng: &mut SplitMix64, input: &[u8], donor: &[u8], alphabet: &[u8]) -> Vec<u8> {
    let mut bytes = input.to_vec();
    let rounds = if rng.one_in(2) { 1 } else { 2 + rng.below(2) };
    for _ in 0..rounds {
        match rng.below(6) {
            0 => flip_bit(rng, &mut bytes),
            1 => overwrite_byte(rng, &mut bytes, alphabet),
            2 => insert_byte(rng, &mut bytes, alphabet),
            3 => delete_byte(rng, &mut bytes),
            4 => truncate(rng, &mut bytes),
            _ => splice(rng, &mut bytes, donor),
        }
    }
    bytes
}

/// Used for drawing random bytes, which are usually not UTF-8.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `max_length` - longest output; the length is uniform in `0..=max_length`
/// * `alphabet` - bytes to favour, see [`fresh_byte`]; may be empty
///
/// # Returns
///
/// The drawn bytes.
pub fn random_bytes(rng: &mut SplitMix64, max_length: usize, alphabet: &[u8]) -> Vec<u8> {
    let length = rng.below(max_length + 1);
    (0..length).map(|_| fresh_byte(rng, alphabet)).collect()
}

/// Used for drawing random ASCII text: `alphabet` bytes, printable ASCII, and
/// the occasional control character.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `max_length` - longest output; the length is uniform in `0..=max_length`
/// * `alphabet` - ASCII bytes to favour; non-ASCII bytes in it are skipped
///
/// # Returns
///
/// The drawn text, every byte of which is ASCII.
pub fn random_ascii(rng: &mut SplitMix64, max_length: usize, alphabet: &[u8]) -> String {
    let length = rng.below(max_length + 1);
    let mut text = String::with_capacity(length);
    for _ in 0..length {
        let byte = match rng.below(8) {
            0..=3 if !alphabet.is_empty() => *rng.pick(alphabet),
            7 => *rng.pick(b"\0\t\n\r\x0b\x0c\x1b\x7f"),
            _ => 0x20 + rng.byte() % 0x5f,
        };
        if byte.is_ascii() {
            text.push(char::from(byte));
        }
    }
    text
}

/// Used for drawing random UTF-8 text that mixes `alphabet` ASCII with
/// multibyte characters a parser slicing by byte would split: Latin-1,
/// Unicode whitespace that `split_whitespace` honours, full-width digits,
/// chess symbols, CJK, and four-byte emoji.
///
/// # Arguments
///
/// * `rng` - the test's stream
/// * `max_chars` - most characters; the count is uniform in `0..=max_chars`
/// * `alphabet` - ASCII bytes to favour
///
/// # Returns
///
/// The drawn text.
pub fn random_utf8(rng: &mut SplitMix64, max_chars: usize, alphabet: &[u8]) -> String {
    /// Used for the character ranges drawn besides `alphabet`, each inclusive.
    const RANGES: [(u32, u32); 7] = [
        (0x80, 0xff),
        (0x2000, 0x200b),
        (0x3000, 0x3000),
        (0xff10, 0xff19),
        (0x2654, 0x265f),
        (0x4e00, 0x4e20),
        (0x1_f600, 0x1_f64f),
    ];
    let count = rng.below(max_chars + 1);
    let mut text = String::new();
    for _ in 0..count {
        if !alphabet.is_empty() && rng.one_in(2) {
            text.push(char::from(*rng.pick(alphabet)));
            continue;
        }
        let (low, high) = *rng.pick(&RANGES);
        let span = usize::try_from(high - low + 1).expect("a range spans fewer than 2^32 values");
        let offset = u32::try_from(rng.below(span)).expect("an offset below a u32 span fits");
        text.push(char::from_u32(low + offset).unwrap_or(char::REPLACEMENT_CHARACTER));
    }
    text
}

/// Used for turning fuzz bytes into the `&str` the parsers take, keeping
/// invalid sequences as U+FFFD, which is itself multibyte input.
///
/// # Arguments
///
/// * `bytes` - fuzz bytes
///
/// # Returns
///
/// The lossy UTF-8 decoding.
pub fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Used for running one parser call and, if it panics, failing the test with
/// the input that made it panic.
///
/// The library's own panic message is still printed by the panic hook; this
/// adds the input, escaped, which a panic deep in a parser cannot know.
///
/// # Arguments
///
/// * `what` - the call, as the failure message should name it
/// * `input` - the input, printed with `Debug` escaping on failure
/// * `call` - the call to make
///
/// # Returns
///
/// What `call` returned.
///
/// # Panics
///
/// Panics, naming `what` and `input`, when `call` panics.
pub fn without_panic<T>(
    what: &str,
    input: &impl Debug,
    call: impl FnOnce() -> T + UnwindSafe,
) -> T {
    catch_unwind(call).unwrap_or_else(|_| panic!("{what} panicked on input {input:?}"))
}

/// Used for one fuzz test's configuration: its stream and its input count.
pub struct FuzzRun {
    /// Used for supplying the stream every input of the run is drawn from.
    pub rng: SplitMix64,
    /// Used for counting how many inputs the run makes, in the unit the test documents.
    pub iterations: usize,
}

/// Used for reading an unsigned number from the environment.
///
/// # Arguments
///
/// * `name` - variable to read; unset or blank means absent
///
/// # Returns
///
/// The decimal or `0x`-prefixed hexadecimal value, `_` separators allowed.
///
/// # Panics
///
/// Panics on a value that is not such a number, because running with the
/// default instead would report a longer or different run than was asked for.
fn environment_number(name: &str) -> Option<u64> {
    let text = match std::env::var(name) {
        Ok(text) => text,
        Err(VarError::NotPresent) => return None,
        Err(VarError::NotUnicode(_)) => panic!("{name} is not valid Unicode"),
    };
    let digits: String = text.trim().chars().filter(|&ch| ch != '_').collect();
    if digits.is_empty() {
        return None;
    }
    let parsed = match digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => digits.parse::<u64>(),
    };
    Some(parsed.unwrap_or_else(|error| panic!("{name}={text:?} is not a number: {error}")))
}

/// Used for starting a fuzz test: choosing its seed and input count, and
/// printing them.
///
/// `JANUS_FUZZ_SEED` replaces `default_seed` and `JANUS_FUZZ_ITERATIONS`
/// replaces `default_iterations`, clamped to `1..=`[`MAX_ITERATIONS`]. The
/// seed line is one write straight to the standard error handle, not
/// `eprintln!`, because libtest captures `eprintln!` and discards it for a
/// passing test; the line is printed for every run, so any run can be
/// replayed. It names the test by its thread, which libtest names after the
/// test.
///
/// # Arguments
///
/// * `default_seed` - the test's fixed seed
/// * `default_iterations` - the test's input count, in its own unit
///
/// # Returns
///
/// The run's stream and input count.
pub fn fuzz_run(default_seed: u64, default_iterations: usize) -> FuzzRun {
    let seed = environment_number(SEED_VARIABLE).unwrap_or(default_seed);
    let requested = environment_number(ITERATIONS_VARIABLE).map_or(default_iterations, |count| {
        usize::try_from(count).unwrap_or(usize::MAX)
    });
    let iterations = requested.clamp(1, MAX_ITERATIONS);
    let current = std::thread::current();
    let test = current.name().unwrap_or("unnamed thread");
    let clamped = if iterations == requested {
        String::new()
    } else {
        format!(" (clamped from {requested})")
    };
    let line = format!(
        "fuzz seed: {test}: {SEED_VARIABLE}={seed:#x} {ITERATIONS_VARIABLE}={iterations}{clamped}\n"
    );
    // A seed line that cannot be written changes nothing about the run.
    let _ = std::io::stderr().lock().write_all(line.as_bytes());
    FuzzRun {
        rng: SplitMix64::new(seed),
        iterations,
    }
}
