//! Shared draw-rule regressions for every Janus search implementation.
//!
//! Exercises [`Position::is_insufficient_material`] against small FEN
//! corpora of dead positions and of material that still admits a mating
//! sequence.

use janus_core::Position;

/// Used for verifying that material-only dead positions are recognized as
/// insufficient material.
///
/// Covers bare kings, a lone knight, a lone bishop, and bishop-only
/// configurations confined to a single square color, on one side or split
/// across both sides.
#[test]
fn material_only_dead_positions_are_recognized() {
    let positions = [
        "7k/8/8/8/8/8/8/K7 w - - 0 1",
        "7k/8/8/8/8/8/8/KN6 w - - 0 1",
        "7k/8/8/8/8/8/8/KB6 w - - 0 1",
        "7k/8/8/8/8/4B3/8/K1B5 w - - 0 1",
        "5b1k/8/8/8/8/4B3/8/K7 w - - 0 1",
    ];

    for fen in positions {
        let position = Position::from_fen(fen).unwrap();
        assert!(position.is_insufficient_material(), "expected draw: {fen}");
    }
}

/// Used for verifying that material still admitting a mating sequence is not
/// reported as insufficient.
///
/// Covers two friendly bishops on opposite square colors, knights on both
/// sides, and a single pawn.
#[test]
fn material_with_a_possible_mating_sequence_remains_playable() {
    let positions = [
        "7k/8/8/8/8/3B4/8/K1B5 w - - 0 1",
        "7k/8/8/8/8/8/6n1/KN6 w - - 0 1",
        "7k/8/8/8/8/8/P7/K7 w - - 0 1",
    ];

    for fen in positions {
        let position = Position::from_fen(fen).unwrap();
        assert!(
            !position.is_insufficient_material(),
            "expected playable material: {fen}"
        );
    }
}
