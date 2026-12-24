//! FullThreats row accumulation, mask enumeration, delta rebuild and origin-table checks.

use super::*;

/// Used for verifying pairwise threat-row accumulation against scalar
/// addition for empty, even, and odd feature lists.
#[test]
fn pairwise_threat_rows_match_scalar_accumulation_for_empty_even_and_odd_lists() {
    const ROWS: usize = 3;
    const EMPTY: [usize; 0] = [];
    const EVEN: [usize; 2] = [0, 1];
    const ODD: [usize; 3] = [0, 1, 2];

    let weights: Vec<u8> = (0..ROWS * TRANSFORMED_DIMENSIONS)
        .map(|index| {
            let signed = ((index * 29 + 17) % 255) as i32 - 127;
            (signed as i8) as u8
        })
        .collect();
    let psqt: Vec<i32> = (0..ROWS * LAYER_STACKS)
        .map(|index| (index as i32 * 31) - 211)
        .collect();

    for features in [&EMPTY[..], &EVEN[..], &ODD[..]] {
        let initial_accumulation: [i32; TRANSFORMED_DIMENSIONS] =
            std::array::from_fn(|index| (index as i32 % 97) - 48);
        let initial_psqt: [i64; LAYER_STACKS] = std::array::from_fn(|index| index as i64 * 13 - 37);
        let mut expected_accumulation = initial_accumulation;
        let mut expected_psqt = initial_psqt;
        for &feature in features {
            let base = feature * TRANSFORMED_DIMENSIONS;
            for (target, &weight) in expected_accumulation
                .iter_mut()
                .zip(&weights[base..base + TRANSFORMED_DIMENSIONS])
            {
                *target += i32::from(weight as i8);
            }
            let psqt_base = feature * LAYER_STACKS;
            for (target, &weight) in expected_psqt
                .iter_mut()
                .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
            {
                *target += i64::from(weight);
            }
        }

        let mut actual_accumulation = initial_accumulation.map(|lane| lane as i16);
        let mut actual_psqt = initial_psqt;
        add_i8_features(
            &mut actual_accumulation,
            &mut actual_psqt,
            features,
            &weights,
            &psqt,
        );
        assert_eq!(
            actual_accumulation.map(i32::from),
            expected_accumulation,
            "{features:?}"
        );
        assert_eq!(actual_psqt, expected_psqt, "{features:?}");

        let mut delta_accumulation = initial_accumulation.map(|lane| lane as i16);
        let mut delta_psqt = initial_psqt;
        for &feature in features {
            apply_feature_delta(
                &mut delta_accumulation,
                &mut delta_psqt,
                feature,
                1,
                &weights,
                &psqt,
            );
        }
        assert_eq!(
            delta_accumulation.map(i32::from),
            expected_accumulation,
            "{features:?}"
        );
        assert_eq!(delta_psqt, expected_psqt, "{features:?}");
        for &feature in features.iter().rev() {
            apply_feature_delta(
                &mut delta_accumulation,
                &mut delta_psqt,
                feature,
                -1,
                &weights,
                &psqt,
            );
        }
        assert_eq!(
            delta_accumulation.map(i32::from),
            initial_accumulation,
            "{features:?}"
        );
        assert_eq!(delta_psqt, initial_psqt, "{features:?}");
    }
}

/// Account for the shared move dependency as well as both threat sums.
#[test]
fn lazy_threat_slots_stay_within_worker_memory_bound() {
    const MAX_SEARCH_PLIES: usize = 128;
    const MAX_ADDED_BYTES: usize = 3 * 1024 * 1024 / 2;
    let slot_bytes =
        std::mem::size_of::<ThreatSlot>() + std::mem::size_of::<Option<search_state::PlyLink>>();
    assert!(slot_bytes * MAX_SEARCH_PLIES <= MAX_ADDED_BYTES);
}

/// Used for verifying the mask enumerator contacts exactly the squares the
/// ray-order visitor does, for every attacker on arbitrary boards.
///
/// The corpus walk covers one legal game. This covers the shapes a game
/// does not reach -- pawns on the back ranks, knights cornered, boards
/// packed far denser than chess allows -- because `contact_targets` is
/// pure geometry over a board array and must agree with the visitor there
/// too. Both are enumerated per attacker, so a disagreement names the
/// piece rather than showing up as a mismatched list.
#[test]
fn the_mask_enumerator_contacts_the_same_squares_as_the_ray_visitor() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut compared = 0_usize;
    let mut contacts = 0_usize;
    for board_index in 0..512 {
        let mut board = StockfishBoard::EMPTY;
        // Densities from sparse to nearly full, so blockers vary.
        let fill = 4 + (board_index % 29);
        for _ in 0..fill * 2 {
            let square = (next() % 64) as usize;
            // Stockfish codes: 1..=6 White, 9..=14 Black.
            let piece = 1 + (next() % 6) as usize + 8 * (next() % 2) as usize;
            board.codes[square] = u8::try_from(piece).unwrap();
        }
        let placement = Placement::of(&board);
        for from in 0..64 {
            let attacker = board.piece(from);
            if attacker == 0 || type_of(attacker) == KING {
                continue;
            }
            let mut walked = 0_u64;
            let mut walked_count = 0_usize;
            visit_threat_contacts_from(placement, attacker, from, |instance| {
                assert_eq!(instance.from(), from);
                assert_eq!(instance.attacker(), attacker);
                assert_eq!(instance.victim(), board.piece(instance.to()));
                walked |= 1_u64 << instance.to();
                walked_count += 1;
            });
            // The visitor must not emit one square twice, or the mask would
            // agree while the two collections differed in length.
            assert_eq!(
                walked.count_ones() as usize,
                walked_count,
                "board {board_index} square {from} emitted a square twice"
            );
            assert_eq!(
                contact_targets(placement, attacker, from),
                walked,
                "board {board_index} square {from} piece {attacker}"
            );
            compared += 1;
            contacts += walked_count;
        }
    }
    // A pass over empty boards would agree trivially.
    assert!(
        compared > 5_000 && contacts > 10_000,
        "the corpus must exercise real attackers: {compared} pieces, {contacts} contacts"
    );
}

/// Used for verifying that reverse attacks cover every forward contact.
///
/// The move-derived delta finds the pieces whose contacts can change by
/// casting rays *from* the squares a move disturbed. That is only sound if
/// every piece whose contact set includes a square is found by casting
/// from it, so the property checked here is a **superset**: reverse
/// attacks may name a piece that has no contact -- a slider whose line
/// merely passes through an empty square, which is precisely the piece
/// whose contacts change when that square fills -- but must never miss one
/// that does.
#[test]
fn reverse_attacks_cover_every_forward_contact() {
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut contacts = 0_u64;
    for board_index in 0..400 {
        let mut board = StockfishBoard::EMPTY;
        let fill = 4 + (board_index % 28);
        for _ in 0..fill * 2 {
            let square = usize::try_from(next() % 64).unwrap();
            let piece =
                1 + usize::try_from(next() % 6).unwrap() + 8 * usize::try_from(next() % 2).unwrap();
            board.codes[square] = u8::try_from(piece).unwrap();
        }
        let placement = Placement::of(&board);
        let context = ReverseContext::of(&board);
        let reverse: Vec<u64> = (0..64)
            .map(|target| contact_attackers_of(&board, placement.occupied, context, target))
            .collect();
        for (from, attacker) in board.pieces().enumerate() {
            if attacker == 0 || type_of(attacker) == KING {
                continue;
            }
            let mut targets = contact_targets(placement, attacker, from);
            while targets != 0 {
                let to = usize::try_from(targets.trailing_zeros()).unwrap();
                targets &= targets - 1;
                assert!(
                    reverse[to] & (1_u64 << from) != 0,
                    "board {board_index}: {from} contacts {to} but is not a reverse attacker"
                );
                contacts += 1;
            }
        }
    }
    assert!(contacts > 20_000, "too few contacts exercised: {contacts}");
}

/// Precomputed masks a reverse-attack query needs, built once per board.
///
/// [`contact_attackers_of`] needs to know where the knights and pawns are.
/// Rebuilding those masks inside the query made it scan the board three times
/// per disturbed square, which costs more than the enumeration the delta is
/// meant to replace -- so they are built once and passed in.
#[derive(Clone, Copy)]
struct ReverseContext {
    /// Used for marking the squares holding a knight of either color.
    knights: u64,
    /// Used for marking the squares holding a pawn, indexed by color selector.
    pawns: [u64; 2],
}

impl ReverseContext {
    /// Used for building the masks from one board in a single pass.
    fn of(board: &StockfishBoard) -> Self {
        let mut context = Self {
            knights: 0,
            pawns: [0; 2],
        };
        for (square, occupant) in board.pieces().enumerate() {
            if occupant == 0 {
                continue;
            }
            let bit = 1_u64 << square;
            match type_of(occupant) {
                KNIGHT => context.knights |= bit,
                PAWN => context.pawns[color_of(occupant)] |= bit,
                _ => {}
            }
        }
        context
    }
}

/// Used for collecting the squares whose pieces could contact `target`.
///
/// The reverse of [`contact_targets`]: rays and patterns cast *from* `target`
/// find every non-king piece whose contact set can include it. A slider whose
/// line merely passes through `target` is found too, because a ray cast from
/// `target` outward is not blocked by whatever stands on `target` itself --
/// which is the case that matters, since a square changing occupancy is
/// exactly what lengthens or shortens such a line.
///
/// # Arguments
///
/// * `board` - Stockfish-indexed board naming the piece on each square
/// * `occupied` - occupancy mask the ray casts stop at; callers pass the
///   parent's or the child's
/// * `context` - knight and pawn masks precomputed for the board
/// * `target` - the square whose potential attackers are wanted
///
/// # Returns
///
/// A mask of origin squares, kings excluded.
fn contact_attackers_of(
    board: &StockfishBoard,
    occupied: u64,
    context: ReverseContext,
    target: usize,
) -> u64 {
    let rays = &RAY_MASKS[target];
    let mut sources = 0_u64;
    for direction in 0..8 {
        let blockers = rays[direction] & occupied;
        if blockers == 0 {
            continue;
        }
        let from = if DIRECTION_TOWARD_HIGHER[direction] {
            blockers.trailing_zeros() as usize
        } else {
            blockers.ilog2() as usize
        };
        let kind = type_of(board.piece(from));
        let diagonal = direction < 4;
        if kind == QUEEN || (diagonal && kind == BISHOP) || (!diagonal && kind == ROOK) {
            sources |= 1_u64 << from;
        }
    }
    sources |= KNIGHT_ATTACKS[target] & context.knights;
    // A pawn contacts `target` diagonally from behind, and contacts it head-on
    // when both are pawns -- the format's pawn-on-pawn push. `PAWN_ATTACKS`
    // is symmetric for this purpose: the squares a white pawn attacks from
    // `target` are the squares a black pawn attacks `target` from.
    for color in [WHITE, BLACK] {
        let pawns = context.pawns[color];
        sources |= PAWN_ATTACKS[color ^ 1][target] & pawns;
        let forward = if color == WHITE { 1_i32 } else { -1 };
        let behind = rank(target) as i32 - forward;
        if (0..8).contains(&behind) {
            // Unconditional. The pawn-on-pawn push contact exists only when the
            // target *is* a pawn, but which board answers that changes the
            // answer: a pawn pushed onto by another and then captured by a
            // piece leaves the pusher's contacts changed while the later board
            // shows no pawn there. Naming the pusher regardless keeps this a
            // superset, which is all it must be (`PERF-20260914-658`).
            sources |= (1_u64 << square(file(target), behind as usize)) & pawns;
        }
    }
    sources
}

/// Used for verifying that a delta rebuild equals a full enumeration.
///
/// Apply the replayed step to the parent's canonical contacts and compare
/// the entire ordered collection against a full enumeration. Castling has no
/// step; check its complete rebuild against the forward mask enumerator.
#[test]
fn a_delta_rebuild_equals_a_full_enumeration() {
    let mut position = Position::start();
    let mut state = 0x0f1e_2d3c_4b5a_6978_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut delta = StepDelta::new();
    let mut moves_checked = 0_u64;
    let mut castles = 0_u64;
    let mut en_passant = 0_u64;
    let mut promotions = 0_u64;

    for ply in 0..6_000 {
        if ply % 50 == 49 {
            position = Position::start();
        }
        let legal = position.legal_moves();
        if legal.is_empty() {
            position = Position::start();
            continue;
        }
        let index = usize::try_from(next() % legal.len() as u64).unwrap();
        let mv = legal[index];
        let mut child_position = position.clone();
        let undo = child_position.make_move(mv).unwrap();
        if undo.was_castle() {
            castles += 1;
        }
        if mv.promotion().is_some() {
            promotions += 1;
        }
        if undo.captured().is_some_and(|(_, square)| square != mv.to()) {
            en_passant += 1;
        }
        assert_delta_rebuild(&position, &child_position, mv, undo, &mut delta);
        moves_checked += 1;
        position = child_position;
    }
    assert!(moves_checked > 4_000, "too few moves: {moves_checked}");

    check_forced_delta_cases();
    // The walk's own counts are printed rather than asserted: they measure
    // how often random play reaches these moves, which is not the property
    // under test now that the forced cases cover them.
    println!(
        "delta_rebuild moves={moves_checked} walk_castles={castles} \
             walk_en_passant={en_passant} walk_promotions={promotions}"
    );
}

/// Used for checking the delta rebuild on moves random play barely reaches.
///
/// Each of these moves two pieces, or removes one from neither square the
/// move names, so the naive "from and to" reading of a move misses it.
/// Random play produced six castles, three en-passant captures and two
/// promotions in six thousand plies and no Chess960 at all, which is not
/// coverage worth relying on.
fn check_forced_delta_cases() {
    let mut delta = StepDelta::new();
    let forced: [(&str, &str); 8] = [
        // Kingside and queenside castling, orthodox.
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
        // Chess960 castling, where king and rook start adjacent.
        (
            "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
            "f1g1",
        ),
        // En passant for each colour: the captured pawn is on neither
        // square the move names.
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1", "e4d3"),
        // Promotion, quiet and with a capture: the piece at `to` is not
        // the piece that left `from`.
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8n"),
    ];
    for (fen, uci) in forced {
        let start = Position::from_fen(fen).unwrap_or_else(|error| {
            panic!("{fen} failed to parse: {error}");
        });
        let mv = start
            .parse_uci_move(uci)
            .unwrap_or_else(|error| panic!("{uci} in {fen}: {error}"));
        let mut child = start.clone();
        let undo = child.make_move(mv).unwrap();
        assert_delta_rebuild(&start, &child, mv, undo, &mut delta);
    }
}

/// Compares the result of applying the current replay against full child contacts.
fn assert_delta_rebuild(
    parent: &Position,
    child: &Position,
    mv: Move,
    undo: Undo,
    delta: &mut StepDelta,
) {
    let child_board = stockfish_board(child);
    let expected = active_threat_instances(&child_board);
    let rebuilt: Vec<ThreatInstance> = if let Some(step) = move_step(mv, undo) {
        let mut scratch = child_board;
        let mut occupied = stockfish_occupancy_of(&child_board);
        delta.clear();
        step.replay_backward(&mut scratch, &mut occupied, delta);

        let parent_contacts = active_threat_instances(&stockfish_board(parent));
        let mut contacts: std::collections::BTreeMap<_, _> = parent_contacts
            .as_slice()
            .iter()
            .map(|&contact| (contact, 1_i32))
            .collect();
        for &removed in delta.removed() {
            *contacts.entry(removed).or_default() -= 1;
        }
        for &added in delta.added() {
            *contacts.entry(added).or_default() += 1;
        }
        contacts
            .into_iter()
            .filter_map(|(contact, count)| match count {
                0 => None,
                1 => Some(contact),
                _ => panic!("invalid contact count {count} after {mv}"),
            })
            .collect()
    } else {
        assert!(undo.was_castle(), "only castling has no step");
        let placement = Placement::of(&child_board);
        let mut contacts = Vec::new();
        for (from, attacker) in child_board.pieces().enumerate() {
            if attacker == 0 || type_of(attacker) == KING {
                continue;
            }
            let mut mask = contact_targets(placement, attacker, from);
            while mask != 0 {
                let to = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                contacts.push(ThreatInstance::new(
                    attacker,
                    from,
                    child_board.piece(to),
                    to,
                ));
            }
        }
        contacts
    };
    assert_eq!(
        rebuilt,
        expected.as_slice(),
        "delta rebuild differs after {mv} from {}",
        parent.to_fen()
    );
}

/// Used for verifying that one masked bit scan finds the square a ray
/// walk stops at, for every square, direction, and occupancy shape.
///
/// The corpus test above compares `active_threats` against a scalar
/// *square-scanning* reference, but both sides reach the same ray code, so
/// it cannot see a wrong blocker. This one keeps the square-by-square walk
/// `PERF-20260914-627` replaced and checks the replacement against it
/// directly: 64 squares x 8 directions x 4,096 pseudo-random occupancies,
/// plus the two shapes a bit scan gets wrong if the direction table is
/// flipped -- an empty ray and a ray occupied at both ends.
#[test]
fn every_ray_bit_scan_finds_the_square_the_walk_stops_at() {
    /// Used for providing the walk this replaced, kept as the reference.
    fn walked_blocker(from: usize, direction: usize, occupied: u64) -> Option<usize> {
        let (file_delta, rank_delta) = QUEEN_DIRECTIONS[direction];
        let mut to_file = file(from) as i32 + file_delta;
        let mut to_rank = rank(from) as i32 + rank_delta;
        while on_board(to_file, to_rank) {
            let to = square(to_file as usize, to_rank as usize);
            if occupied & (1_u64 << to) != 0 {
                return Some(to);
            }
            to_file += file_delta;
            to_rank += rank_delta;
        }
        None
    }

    fn scanned_blocker(from: usize, direction: usize, occupied: u64) -> Option<usize> {
        let blockers = RAY_MASKS[from][direction] & occupied;
        if blockers == 0 {
            return None;
        }
        Some(if DIRECTION_TOWARD_HIGHER[direction] {
            blockers.trailing_zeros() as usize
        } else {
            blockers.ilog2() as usize
        })
    }

    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut checked = 0_usize;
    let mut blocked = 0_usize;
    for (from, rays) in RAY_MASKS.iter().enumerate() {
        for (direction, &ray) in rays.iter().enumerate() {
            // Sparse, dense, and both-ends occupancies, plus the empty ray.
            let mut occupancies = vec![0_u64, ray, !0_u64];
            for _ in 0..64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                occupancies.push(state);
                occupancies.push(state & ray);
            }
            for &occupied in &occupancies {
                let walked = walked_blocker(from, direction, occupied);
                assert_eq!(
                    scanned_blocker(from, direction, occupied),
                    walked,
                    "square {from} direction {direction} occupancy {occupied:#018x}"
                );
                checked += 1;
                blocked += usize::from(walked.is_some());
            }
        }
    }
    // A vacuous pass -- every ray empty -- would agree trivially.
    assert!(
        blocked * 4 > checked,
        "the corpus must mostly hit blockers: {blocked} of {checked}"
    );
}

#[test]
fn piece_indexed_threat_origins_match_scalar_order_on_corpus_and_walk() {
    let tables = ThreatTables::current().unwrap();
    for &(name, fen) in &PROFILE_POSITIONS {
        let position = Position::from_fen(fen).unwrap();
        assert_threat_enumeration_matches_scalar(&position, &tables, name);
    }

    let mut position = Position::default();
    for ply in 0..256 {
        assert_threat_enumeration_matches_scalar(&position, &tables, "deterministic walk");
        let legal = position.legal_moves();
        if legal.is_empty() {
            break;
        }
        let mv = legal[(ply * 37 + 11) % legal.len()];
        position.make_move(mv).unwrap();
    }
}

/// Used for verifying that replaying one move backward restores the parent's
/// board and records exactly the contact difference between the two
/// positions.
///
/// The seed chain's exactness reduces to this claim: for every non-castling
/// move, the contacts a step reports as created minus those it reports as
/// destroyed, counted as a multiset, equal the child's canonical contacts
/// minus the parent's. Checked over every move of a walk that restarts often
/// enough to stay out of bare endgames, and over forced en passant,
/// promotion, pawn-push and x-ray cases that random play reaches rarely.
#[test]
fn a_replayed_step_records_the_exact_contact_difference() {
    let mut delta = StepDelta::new();
    let mut position = Position::start();
    let mut state = 0x5eed_c4a1_7d3b_9e21_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0_u64;
    let mut castles = 0_u64;
    for ply in 0..6_000 {
        if ply % 50 == 49 {
            position = Position::start();
        }
        let legal = position.legal_moves();
        if legal.is_empty() {
            position = Position::start();
            continue;
        }
        let mv = legal[usize::try_from(next() % legal.len() as u64).unwrap()];
        if assert_step_difference(&position, mv, &mut delta) {
            checked += 1;
        } else {
            castles += 1;
        }
        position.make_move(mv).unwrap();
    }
    assert!(checked > 4_000, "too few moves: {checked}");

    let forced: [(&str, &str); 10] = [
        // En passant for each colour: the captured pawn is on neither
        // square the move names.
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1", "e4d3"),
        // En passant opening a rank between a rook and a queen.
        ("8/8/8/r2pP2Q/8/8/8/1K2k3 w - d6 0 1", "e5d6"),
        // Promotion, quiet and with a capture.
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8n"),
        // Pawn-on-pawn push contacts made and broken, for both colours.
        ("4k3/8/8/3p4/8/3P4/8/4K3 w - - 0 1", "d3d4"),
        ("4k3/8/3p4/8/3P4/8/8/4K3 b - - 0 1", "d6d5"),
        ("4k3/8/8/3p4/3P4/8/8/4K3 w - - 0 1", "e1e2"),
        // A capture that opens two slider lines through the origin.
        ("q3k3/8/8/3r4/4B3/8/6Q1/4K2R w - - 0 1", "e4d5"),
        // A king stepping between sliders, as a victim only.
        ("4k3/8/8/8/8/8/R6R/4K3 w - - 0 1", "e1e2"),
    ];
    for (fen, uci) in forced {
        let position = Position::from_fen(fen)
            .unwrap_or_else(|error| panic!("{fen} failed to parse: {error}"));
        let mv = position
            .parse_uci_move(uci)
            .unwrap_or_else(|error| panic!("{uci} in {fen}: {error}"));
        assert!(
            assert_step_difference(&position, mv, &mut delta),
            "{uci} in {fen} has a step"
        );
    }
    println!("step_replay moves={checked} walk_castles={castles}");
}

/// Used for checking one move's replayed step against both positions'
/// enumerated contacts.
///
/// # Arguments
///
/// * `position` - the parent position
/// * `mv` - a legal move from it
/// * `delta` - reusable difference buffer
///
/// # Returns
///
/// `false` for castling, which has no step; `true` once the step restored
/// the parent's board and its difference matched exactly.
fn assert_step_difference(position: &Position, mv: Move, delta: &mut StepDelta) -> bool {
    let parent_board = stockfish_board(position);
    let parent_contacts = active_threat_instances(&parent_board);
    let mut child = position.clone();
    let undo = child.make_move(mv).unwrap();
    let Some(step) = move_step(mv, undo) else {
        assert!(undo.was_castle(), "only castling has no step: {mv}");
        return false;
    };
    let child_board = stockfish_board(&child);
    let child_contacts = active_threat_instances(&child_board);
    let mut scratch = child_board;
    let mut occupied = stockfish_occupancy_of(&child_board);
    delta.clear();
    step.replay_backward(&mut scratch, &mut occupied, delta);
    let fen = position.to_fen();
    assert_eq!(
        scratch, parent_board,
        "replayed board after {mv} from {fen}"
    );
    assert_eq!(
        occupied,
        stockfish_occupancy_of(&parent_board),
        "replayed occupancy after {mv} from {fen}"
    );

    let mut net = std::collections::BTreeMap::new();
    for &contact in child_contacts.as_slice() {
        *net.entry(contact).or_insert(0_i32) += 1;
    }
    for &contact in parent_contacts.as_slice() {
        *net.entry(contact).or_insert(0_i32) -= 1;
    }
    for &contact in delta.added() {
        *net.entry(contact).or_insert(0_i32) -= 1;
    }
    for &contact in delta.removed() {
        *net.entry(contact).or_insert(0_i32) += 1;
    }
    net.retain(|_, count| *count != 0);
    assert!(
        net.is_empty(),
        "step difference after {mv} from {fen} misses {:?}",
        net.iter()
            .map(|(contact, count)| (
                contact.attacker(),
                contact.from(),
                contact.victim(),
                contact.to(),
                *count
            ))
            .collect::<Vec<_>>()
    );
    true
}
