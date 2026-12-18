//! GUI metadata normalization preserves strict parsing and board invariants.

use janus_core::Position;

#[test]
fn strict_fen_rejects_signed_clock_fields() {
    for clocks in ["+0 1", "0 +1", "0 +0", "-1 1", "0 -1"] {
        let fen = format!("4k3/8/8/8/8/8/8/4K3 w - - {clocks}");
        assert!(Position::from_fen(&fen).is_err(), "{fen}");
        assert!(
            Position::from_fen_tolerant_in_variant(&fen, false).is_err(),
            "{fen}"
        );
    }
}

#[test]
fn strict_fen_acceptance_is_unchanged() {
    for fen in [
        "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 0",
        "4k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/R3K2R w KQ e4 0 1",
        "4k3/8/8/8/8/8/8/R3K2R w KQ - 7",
        "r3k2r/8/8/8/8/8/8/R3K2R w kqKQ - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w AHah - 0 1",
    ] {
        assert!(Position::from_fen(fen).is_err(), "{fen}");
        assert!(Position::from_fen_in_variant(fen, false).is_err(), "{fen}");
        assert!(
            Position::from_fen_tolerant_in_variant(fen, false).is_ok(),
            "{fen}"
        );
    }
    let fen = "4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1";
    assert_eq!(
        Position::from_fen(fen).unwrap().to_fen(),
        "4k3/8/8/3p4/8/8/8/4K3 w - - 0 1"
    );
    assert_eq!(
        Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - -")
            .unwrap()
            .fullmove_number(),
        1
    );
}

#[test]
fn tolerant_fen_refuses_invalid_boards_and_malformed_metadata() {
    for fen in [
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "4k3/8/8/8/8/8/8/K3R3 w - - 0 1",
        "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 W - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - e9 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - -1 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 65536",
        "4k3/8/8/8/8/8/8/4K3 w K- - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w KK - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KH - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w X - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",
    ] {
        for chess960 in [false, true] {
            assert!(
                Position::from_fen_tolerant_in_variant(fen, chess960).is_err(),
                "{chess960}: {fen}"
            );
        }
    }
}

#[test]
fn chess960_repairs_keep_the_session_dialect_and_rook_identity() {
    let fen = "1r2k1r1/pppppppp/8/8/8/8/8/1R2K1R1 w qkQK - 0 0";
    let (position, repairs) = Position::from_fen_tolerant_in_variant(fen, true).unwrap();
    assert_eq!(
        position.to_fen(),
        "1r2k1r1/pppppppp/8/8/8/8/8/1R2K1R1 w GBgb - 0 1"
    );
    assert_eq!(repairs.len(), 2);
    assert!(position.parse_uci_move("e1g1").is_ok());
    for fen in [
        "4k3/8/8/8/8/8/8/1R2K1R1 w AHah - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1",
        "4k3/8/8/8/8/8/7K/8 w H - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",
    ] {
        let (position, notes) = Position::from_fen_tolerant_in_variant(fen, true).unwrap();
        assert!(!notes.is_empty(), "{fen}");
        let (again, notes) =
            Position::from_fen_tolerant_in_variant(&position.to_fen(), true).unwrap();
        assert_eq!(again, position, "{fen}");
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(
            Position::from_fen_in_variant(&position.to_fen(), true).unwrap(),
            position
        );
    }
}
