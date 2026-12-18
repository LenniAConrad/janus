//! Real-table coverage over the small, checksum-pinned subset downloaded by CI.
//!
//! The pinned subset covers all three-man materials, `KQvKQ`, `KPvKP` and
//! `KPPvK`. The pawn sweep excludes positions already one step from promotion
//! into four-man materials outside that subset. Every admitted probe must work.

use super::*;

/// Used for checking one admitted position without skipping failed probes or child moves.
///
/// Return its WDL verdict and number of child probes for coverage accounting.
fn check_position(prober: &mut Prober, position: &mut Position) -> (Wdl, usize) {
    let mut children = 0;
    let fen = position.to_fen();
    let parent = required_wdl(prober, position);
    let dtz = required_dtz(prober, position);
    assert_eq!(
        dtz.signum(),
        outcome(parent),
        "{fen}: {parent:?}, DTZ {dtz}"
    );
    let legal = position.legal_moves();
    if legal.is_empty() {
        assert_eq!(
            outcome(parent),
            if position.in_check(position.side_to_move()) {
                -1
            } else {
                0
            },
            "{fen}"
        );
    } else {
        let mut best = i32::MIN;
        for mv in &legal {
            let undo = position.make_move(*mv).unwrap();
            let child = required_wdl(prober, position);
            position.unmake_move(*mv, undo);
            best = best.max(-outcome(child));
            children += 1;
        }
        assert_eq!(outcome(parent), best, "{fen}: negamax differs");
        let filter = required_root_filter(prober, position, &legal);
        assert!(!filter.moves.is_empty(), "{fen}: empty root filter");
        for mv in &filter.moves {
            assert!(legal.contains(mv));
            let undo = position.make_move(*mv).unwrap();
            let child = required_wdl(prober, position);
            position.unmake_move(*mv, undo);
            assert_eq!(outcome(parent), -outcome(child), "{fen}: kept {mv}");
        }
        let subset: Vec<_> = legal.iter().copied().step_by(2).collect();
        let restricted = required_root_filter(prober, position, &subset);
        assert!(!restricted.moves.is_empty());
        assert!(restricted.moves.iter().all(|mv| subset.contains(mv)));
        let winners: Vec<_> = subset
            .iter()
            .filter(|mv| filter.moves.contains(mv))
            .collect();
        if !winners.is_empty() {
            assert_eq!(
                restricted.moves.len(),
                winners.len(),
                "{fen}: changed ranking"
            );
            assert!(winners.iter().all(|mv| restricted.moves.contains(mv)));
        }
    }
    (parent, children)
}

#[test]
#[ignore = "requires the pinned CI Syzygy subset via JANUS_SYZYGY_PATH"]
fn pinned_subset_wdl_dtz_and_root_filter() {
    const RANK_7: u64 = 0xff00;
    const RANK_2: u64 = 0x00ff_0000_0000_0000;

    // This CI leg must fail, rather than silently skip, when misconfigured.
    assert!(std::env::var("JANUS_SYZYGY_PATH").is_ok());
    let mut prober = real_set_prober(false).expect("CI must install real tables");
    let mut sweep = Sweep(0x4349_5359_5a59_0001);
    let (mut three, mut kqvkq, mut kpvkp, mut kppvk) = (0, 0, 0, 0);
    let (mut pawns, mut decisive, mut children) = (0, 0, 0);
    let mut en_passant = [0; 2];
    for _ in 0..200_000 {
        if three == 2_000 && kqvkq == 100 && kpvkp == 100 && kppvk == 100 {
            break;
        }
        let Some(mut position) = random_endgame(&mut sweep) else {
            continue;
        };
        let men = position.occupancy().count_ones();
        let white_pawns = position.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn));
        let black_pawns = position.piece_bitboard(Piece::new(Color::Black, PieceKind::Pawn));
        let queen = |color| {
            position
                .piece_bitboard(Piece::new(color, PieceKind::Queen))
                .is_power_of_two()
        };
        // A quiet promotion needs a four-man table outside the pinned subset.
        // The root and DTZ child probes can each try a pawn move after king
        // moves, so exclude four-man pawns on rank seven (white) or two (black).
        let count = match (men, white_pawns.count_ones(), black_pawns.count_ones()) {
            (3, _, _) if three < 2_000 => &mut three,
            (4, 0, 0) if kqvkq < 100 && queen(Color::White) && queen(Color::Black) => &mut kqvkq,
            (4, _, _) if white_pawns & RANK_7 != 0 || black_pawns & RANK_2 != 0 => continue,
            (4, 1, 1) if kpvkp < 100 => &mut kpvkp,
            (4, 2, 0) | (4, 0, 2) if kppvk < 100 => &mut kppvk,
            _ => continue,
        };
        let (parent, child_visits) = check_position(&mut prober, &mut position);
        children += child_visits;
        *count += 1;
        if white_pawns | black_pawns != 0 {
            pawns += 1;
        }
        if position.en_passant_square().is_some() {
            en_passant[position.side_to_move().index()] += 1;
        }
        if outcome(parent) != 0 {
            decisive += 1;
        }
    }
    assert_eq!(three, 2_000);
    assert_eq!(kqvkq, 100, "KQvKQ positions");
    assert_eq!(kpvkp, 100, "KPvKP positions");
    assert_eq!(kppvk, 100, "KPPvK positions");
    assert!(pawns >= 100, "only {pawns} pawn positions");
    assert!(
        en_passant.iter().all(|&count| count >= 20),
        "en passant by side: {en_passant:?}"
    );
    assert!(decisive >= 500, "only {decisive} decisive positions");
    assert!(children >= 10_000, "only {children} child probes");
    println!("Syzygy CI: {three} three-man, {kqvkq} KQvKQ, {kpvkp} KPvKP, {kppvk} KPPvK, {pawns} pawn positions, en passant by side {en_passant:?}, {decisive} decisive, {children} child probes");
}
