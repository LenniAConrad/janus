//! Datagen probes and reachable threat and HalfKA rows.

use super::*;

#[test]
fn the_threat_index_program_can_never_name_6628_of_its_rows() {
    // Independent check of an external 2026-09-12 claim, from Janus's
    // own tables rather than from their transcription of them. The cause
    // is `semi_excluded`: an attacker and victim of the same type leave
    // the `from < to` ordering lane at the sentinel, so every row that
    // lane would address is allocated and unreachable.
    let tables = ThreatTables::current().expect("the threat tables build");

    let support = threat_row_support(&tables);
    let addressable = support.addressable;
    let reachable = addressable.iter().filter(|flag| **flag).count();

    assert!(
        support.raw_index_bound > THREAT_DIMENSIONS,
        "a semi-excluded lane adds its offsets to the sentinel, so the raw index \
             reaches past the allocation and a total map must be sized for that"
    );
    assert_eq!(addressable.len(), 60_720, "the allocated row count");
    assert_eq!(reachable, 54_092, "rows the index program can name");
    assert_eq!(
        reachable,
        super::REACHABLE_THREAT_ROWS,
        "the shipped constant"
    );
    assert_eq!(
        THREAT_DIMENSIONS - reachable,
        6_628,
        "rows it can never name"
    );
}

#[test]
fn the_unreachable_threat_rows_lie_where_the_same_type_rule_predicts() {
    // The per-attacker breakdown is the fingerprint: a white pawn loses
    // its whole black-pawn victim lane because a white pawn's captures
    // always increase the square index, while a black pawn's always
    // decrease it and it therefore loses nothing.
    let tables = ThreatTables::current().expect("the threat tables build");
    let addressable = enumerate_addressable_threat_rows(&tables);

    let expected: [(usize, usize); 12] = [
        (1, 132),
        (2, 336),
        (3, 560),
        (4, 896),
        (5, 1_456),
        (6, 0),
        (9, 0),
        (10, 336),
        (11, 560),
        (12, 896),
        (13, 1_456),
        (14, 0),
    ];
    for (piece, want) in expected {
        let base = tables.helper_global_offsets[piece];
        let span = super::NUM_VALID_TARGETS[piece] * tables.helper_piece_offsets[piece];
        let dead = addressable[base..base + span]
            .iter()
            .filter(|flag| !**flag)
            .count();
        assert_eq!(dead, want, "unreachable rows for piece code {piece}");
    }
}

#[test]
fn the_half_ka_index_program_can_never_address_1538_of_its_rows() {
    // Independent check of an external 2026-09-12 certificate and
    // DIAG-20260914-664, from Janus's own enumeration of the four
    // guards rather than from a transcription of theirs. Unlike
    // `FullThreats`'s dead rows, these are not an index-program gap:
    // they are positions no legal game can ever reach.
    let support = super::half_ka_row_support();
    let reachable = support.addressable.iter().filter(|flag| **flag).count();

    assert_eq!(support.addressable.len(), 22_528, "the allocated row count");
    assert_eq!(reachable, 20_990, "rows a legal position can address");
    assert_eq!(
        reachable,
        super::REACHABLE_HALF_KA_ROWS,
        "the shipped constant"
    );
    assert_eq!(
        HALF_KA_DIMENSIONS - reachable,
        1_538,
        "rows no legal position can ever address"
    );
}

#[cfg(janus_research_tools)]
include!("datagen_checks.rs");
