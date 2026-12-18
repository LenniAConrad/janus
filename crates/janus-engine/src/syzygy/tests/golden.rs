//! Exact side-to-move WDL and signed DTZ fixtures from python-chess 1.11.2.

use super::{config, required_dtz, required_wdl, Position, Prober, Tablebases};

/// Three-man positions, `KQvKQ`, and pawn endings in the pinned CI subset.
pub(super) const CI: &[(&str, i32, i32)] = &[
    ("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1", 2, 13),
    ("4k3/8/8/8/8/8/8/Q3K3 b - - 37 1", -2, -16),
    ("8/8/4k3/8/8/8/8/R3K3 w - - 84 1", 2, 27),
    ("8/8/4k3/8/8/8/8/N3K3 w - - 0 1", 0, 0),
    ("8/3k4/8/8/8/2P5/8/4K3 w - - 0 1", 0, 0),
    ("7k/8/8/4q3/8/2Q5/8/K7 w - - 14 1", 2, 1),
    ("8/8/3K4/1p6/kP6/8/8/8 w - - 0 1", 2, 3),
    ("8/8/p2k2P1/6K1/8/8/8/8 b - - 0 1", -2, -5),
    ("8/8/4k3/8/8/2PP4/8/4K3 w - - 0 1", 2, 1),
    ("8/8/4k3/8/8/2PP4/8/4K3 b - - 0 1", -2, -2),
    ("4k3/8/2pp4/8/8/4K3/8/8 w - - 17 1", -2, -2),
];

/// En passant improves the verdict for each color relative to the quiet table.
pub(super) const EN_PASSANT: &[(&str, i32, i32)] = &[
    ("8/8/8/3pP3/8/8/8/2k1K3 w - d6 0 1", 2, 1),
    ("8/8/8/3pP3/8/8/8/2k1K3 w - - 0 1", 0, 0),
    ("8/8/8/8/6Pp/8/8/3k1K2 b - g3 0 1", 0, 0),
    ("8/8/8/8/6Pp/8/8/3k1K2 b - - 0 1", -2, -1),
];

/// Cursed and blessed results that require five-man tables.
pub(super) const FULL: &[(&str, i32, i32)] = &[
    ("8/3n4/8/2k5/8/2BB2K1/8/8 w - - 0 1", 1, 105),
    ("8/5K2/4N3/7b/7k/6b1/8/8 w - - 0 1", -1, -110),
];

/// Both sides to move on `KQQQQvK` and `KQQQQQvK` from the Lichess mirror.
const LARGE: &[(&str, i32, i32)] = &[
    ("Q3Q3/7K/Q7/8/6k1/8/1Q6/8 w - - 0 1", 2, 3),
    ("2Q5/8/7Q/6Q1/8/3K4/7Q/4k3 b - - 0 1", -2, -2),
    ("8/2Q5/7Q/8/6Q1/7Q/1k1K1Q2/8 w - - 0 1", 2, 3),
    ("Q2k4/8/8/8/8/1QQ1Q2K/8/5Q2 b - - 0 1", -2, -2),
];

/// Pins the verdict and distance independently, and verifies probe restoration.
pub(super) fn check(prober: &mut Prober, rows: &[(&str, i32, i32)]) {
    for &(fen, wdl, dtz) in rows {
        let mut position = Position::from_fen(fen)
            .unwrap_or_else(|error| panic!("invalid golden FEN {fen}: {error}"));
        assert_eq!(required_wdl(prober, &mut position).value(), wdl, "{fen}");
        assert_eq!(position.to_fen(), fen);
        assert_eq!(required_dtz(prober, &mut position), dtz, "{fen}");
        assert_eq!(position.to_fen(), fen);
    }
}

/// Probes both cardinalities and sides through actual six- and seven-man files.
#[test]
#[ignore = "requires KQQQQvK and KQQQQQvK with lower tables via JANUS_SYZYGY_LARGE_PATH"]
fn real_large_tables_match_exact_distances() {
    let Some(paths) = crate::test_fixtures::env_or_skip(
        "JANUS_SYZYGY_LARGE_PATH",
        "set it to directories with KQQQQvK, KQQQQQvK and the lower tables",
    ) else {
        return;
    };
    let mut prober = Prober::new(&config(Tablebases::new(&paths).unwrap()));
    check(&mut prober, LARGE);
}
