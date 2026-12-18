//! Strict FEN diagnostics paired with their nearest accepted inputs.
//!
//! Parsing bounds the rank and file before constructing a square. A digit can
//! advance the file at most eight squares past the board before parsing stops.
//! En-passant rank validation likewise keeps both pawn offsets on the board.
//! Those arithmetic guards have no rejecting FEN. Castling metadata that only
//! internal state can represent is exercised in the castling validator tests.

use janus_core::Position;

// Each correction inserts, removes, or replaces one character.
const CASES: &[(&str, &str, &str)] = &[
    // Field count, placement, active color and clocks.
    (
        "4k3/8/8/8/8/8/8/4K3 w - - 01",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "four or six fields, got 5",
    ),
    (
        "4k3/88/8/8/8/8/4K3 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "must contain eight ranks",
    ),
    (
        "4k3/9/8/8/8/8/8/4K3 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "invalid FEN rank: 9",
    ),
    (
        "4k3/8/8/8/8/8/8/4K0N2 w - -",
        "4k3/8/8/8/8/8/8/4KN2 w - -",
        "invalid FEN rank: 4K0N2",
    ),
    (
        "4k3/18/8/8/8/8/8/4K3 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "invalid FEN rank: 18",
    ),
    (
        "4k3/8/8/8/8/8/8/4X3 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "invalid FEN piece: X",
    ),
    (
        "4k3/8N/8/8/8/8/8/4K3 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "FEN rank is too wide: 8N",
    ),
    (
        "4k3/8/8/8/8/8/8/4K2 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "FEN rank width is 7, expected 8",
    ),
    (
        "4k3/8/8/8/8/8/8/4K3 W - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "invalid FEN active color: W",
    ),
    (
        "4k3/8/8/8/8/8/8/4K3 w - - +0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "invalid halfmove clock: +0",
    ),
    (
        "4k3/8/8/8/8/8/8/4K3 w - - 0 65536",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 65535",
        "invalid fullmove number: 65536",
    ),
    (
        "4k3/8/8/8/8/8/8/4K3 w - - 0 0",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "fullmove number must be positive",
    ),
    // Kings, material, and the player who just moved.
    (
        "4k3/8/8/8/8/8/8/4B3 w - -",
        "4k3/8/8/8/8/8/8/4K3 w - -",
        "must contain one white king",
    ),
    (
        "4k3/8/8/8/8/8/8/K3K3 w - -",
        "4k3/8/8/8/8/8/8/N3K3 w - -",
        "must contain one white king",
    ),
    (
        "4k3/8/8/8/8/N7/PPPPPPPP/RNBQKBNR w - -",
        "4k3/8/8/8/8/n7/PPPPPPPP/RNBQKBNR w - -",
        "17 white pieces; limit is 16",
    ),
    (
        "4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - -",
        "4k3/8/8/8/8/N7/PPPPPPPP/4K3 w - -",
        "too many white pawns",
    ),
    (
        "7k/8/8/8/8/8/PPPPPPPP/3QKQ2 w - -",
        "7k/8/8/8/8/8/1PPPPPPP/3QKQ2 w - -",
        "1 excess white pieces but only 0 missing pawns",
    ),
    (
        "4k3/8/8/8/8/8/8/P3K3 w - -",
        "4k3/8/8/8/8/8/8/N3K3 w - -",
        "pawns may not occupy rank one or eight",
    ),
    (
        "4k3/8/8/8/8/8/8/K3R3 w - -",
        "4k3/8/8/8/8/8/8/K3R3 b - -",
        "side not to move is in check",
    ),
    // En-passant target and double-push history.
    (
        "4k3/8/8/3p4/8/8/8/4K3 w - d9",
        "4k3/8/8/3p4/8/8/8/4K3 w - d6",
        "invalid square: d9",
    ),
    (
        "4k3/8/8/3p4/8/8/8/4K3 w - d3",
        "4k3/8/8/3p4/8/8/8/4K3 w - d6",
        "en-passant target is on the wrong rank",
    ),
    (
        "4k3/8/8/3P4/8/8/8/4K3 w - d6",
        "4k3/8/8/3p4/8/8/8/4K3 w - d6",
        "en-passant target has no passed pawn",
    ),
    (
        "4k3/8/4n3/3p4/8/8/8/4K3 w - e6",
        "4k3/8/4n3/3p4/8/8/8/4K3 w - d6",
        "en-passant target is occupied",
    ),
    (
        "4k3/n7/8/pp6/8/8/8/4K3 w - a6",
        "4k3/n7/8/pp6/8/8/8/4K3 w - b6",
        "en-passant pawn source is occupied",
    ),
    // Orthodox, Shredder-FEN and X-FEN castling rights.
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w H- - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w H - 0 1",
        "invalid castling field: H-",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w QK - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w Q - 0 1",
        "non-canonical castling field: QK",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w I - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w H - 0 1",
        "invalid castling character: I",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w hH - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w h - 0 1",
        "invalid Chess960 castling order: hH; White's rook files come before Black's",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w AH - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w H - 0 1",
        "invalid Chess960 castling order: AH; the kingside rook file comes before the queenside one",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w ah - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w h - 0 1",
        "invalid Chess960 castling order: ah; the kingside rook file comes before the queenside one",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w HH - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w H - 0 1",
        "duplicate Chess960 castling side: HH",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2R w E - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w H - 0 1",
        "Chess960 rook cannot share the king file",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3N2R w Kh - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w Kh - 0 1",
        "Chess960 castling requires a king",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2N w Ka - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2N w Aa - 0 1",
        "Chess960 castling right names the king side, which has no rook on the home rank",
    ),
    (
        "r3k2r/8/8/8/8/8/8/N3K2R w Qa - 0 1",
        "r3k2r/8/8/8/8/8/8/N3K2R w Ha - 0 1",
        "Chess960 castling right names the queen side, which has no rook on the home rank",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R3K2N w K - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2N w Q - 0 1",
        "castling rook missing on h1",
    ),
    (
        "r3k2r/8/8/8/8/8/4K3/R6R w K - 0 1",
        "r3k2r/8/8/8/8/8/4K3/R6R w - - 0 1",
        "castling king and rook must be on their home rank",
    ),
    (
        "r3k2r/8/8/8/8/8/8/R2K3R w K - 0 1",
        "r3k2r/8/8/8/8/8/8/R2K3R w H - 0 1",
        "orthodox castling king is not on the e-file",
    ),
];

#[test]
fn every_strict_fen_rejection_names_its_cause() {
    for &(invalid, valid, cause) in CASES {
        let error = Position::from_fen(invalid).expect_err(invalid);
        assert!(
            error.message().contains(cause),
            "{invalid}: expected {cause:?}, got {error}"
        );
        Position::from_fen(valid)
            .unwrap_or_else(|error| panic!("valid neighbour {valid}: {error}"));
    }
}
