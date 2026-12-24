//! Deterministic unit tests for the alpha-beta search implementation.

use super::exchange::{evaluator_material_value, see_value, static_exchange_eval};
use super::history::{capture_gravity_i16, continuation_index, history_index, CAPTURE_HISTORY_MAX};
use super::negamax::{
    bound_aligned_tt_estimate, hindsight_depth_change, late_move_reduction_for,
    main_search_losing_capture_pruning_allowed, null_move_verification_min_ply,
    probcut_trigger_allowed, requires_null_move_verification, singular_trigger_allowed,
    LateMoveReductionContext, LmrMove, LmrNode, FUTILITY_MAX_DEPTH,
    NULL_MOVE_VERIFICATION_MIN_DEPTH, PROBCUT_MIN_DEPTH, PROBCUT_REDUCTION, SINGULAR_MIN_DEPTH,
    SINGULAR_TT_DEPTH_MARGIN,
};
use super::params::SINGULAR_MARGIN;
use super::root::{
    accepted_partial_root, helper_skips_iteration, HELPER_SKIP_PHASE, HELPER_SKIP_SIZE,
};
use super::*;
use crate::evaluator::Evaluator;
use janus_core::Square;

/// Root drivers: warm-state ablations, mate probes, root whitelists, MultiPV and exchange-policy checks.
mod root_and_mate;

/// Transposition-table keys, capture and quiet history, LMR, RFP, null-move verification and singular extensions.
mod tt_history;

/// ProbCut, fallible admission, evaluation cache, null-move repetition boundary and static-cache checks.
mod probcut_state;

/// Tactical generator, exchange parity, principal-variation legality, draw rules, limits and helper schedules.
mod lines_and_limits;

/// Used for evaluating a capture through the mailbox reference exchange.
///
/// Mirrors [`static_exchange_eval`] exactly, differing only in which exchange
/// simulation it calls, so the two can be compared move for move.
///
/// # Arguments
///
/// * `position` - position the capture is played from
/// * `mv` - capture whose exchange is simulated
///
/// # Returns
///
/// The exchange balance in centipawns, or zero when `mv` captures nothing.
///
/// # Panics
///
/// Panics when an en-passant victim square cannot be reconstructed.
fn mailbox_static_exchange_eval<const EVALUATOR_UNITS: bool>(position: &Position, mv: Move) -> i32 {
    let Some(victim) = captured_piece(position, mv) else {
        return 0;
    };
    let capture_square = if position.piece_at(mv.to()).is_some() {
        mv.to()
    } else {
        Square::from_file_row(mv.to().file(), mv.from().row())
            .expect("en-passant captured square is on board")
    };
    mailbox_exchange_after_move::<EVALUATOR_UNITS>(
        position,
        mv,
        see_value::<EVALUATOR_UNITS>(victim.kind),
        Some(capture_square),
    )
}

/// Used for evaluating a quiet move through the mailbox reference exchange.
///
/// Deliberately **omits** the released fast path, which returns the promotion
/// gain without simulating whenever the destination has no attacker under the
/// post-move occupancy. Running the full simulation here means the comparison
/// test also proves that shortcut is sound rather than assuming it.
///
/// # Arguments
///
/// * `position` - position the quiet move is played from
/// * `mv` - quiet move whose destination exchange is simulated
///
/// # Returns
///
/// The exchange balance in centipawns, or zero when `mv` is a capture or a
/// Chess960 castle onto its own rook.
fn mailbox_quiet_exchange_eval<const EVALUATOR_UNITS: bool>(position: &Position, mv: Move) -> i32 {
    if position.piece_at(mv.to()).is_some() || captured_piece(position, mv).is_some() {
        return 0;
    }
    if position.piece_at(mv.from()).is_none() {
        return 0;
    }
    mailbox_exchange_after_move::<EVALUATOR_UNITS>(position, mv, 0, None)
}

/// Used for simulating the exchange on a mailbox board.
///
/// Superseded by [`exchange_after_move`]; retained as the reference the
/// equivalence test compares against.
///
/// Shared by the capture and quiet entry points, which differ only in the
/// balance the exchange opens at and whether a separate square is vacated —
/// en passant removes a pawn that is not on the destination.
///
/// # Arguments
///
/// * `position` - position the move is played from
/// * `mv` - move whose destination exchange is simulated
/// * `initial_victim_value` - material the move itself wins, zero for a quiet
/// * `capture_square` - square the captured piece vacates, if any
///
/// # Returns
///
/// The exchange balance in centipawns from the mover's view.
fn mailbox_exchange_after_move<const EVALUATOR_UNITS: bool>(
    position: &Position,
    mv: Move,
    initial_victim_value: i32,
    capture_square: Option<Square>,
) -> i32 {
    let Some(moving) = position.piece_at(mv.from()) else {
        return 0;
    };

    // Only occupied squares can hold an attacker, so the exchange walks the
    // occupancy bitboard rather than all sixty-four squares. Empty squares
    // contributed nothing to either loop, so the simulated exchange is
    // unchanged.
    let mut board = [None; 64];
    let mut occupied = position.occupancy();
    let mut remaining = occupied;
    while remaining != 0 {
        let index = remaining.trailing_zeros();
        remaining &= remaining - 1;
        let square = Square::new(u8::try_from(index).expect("bit index is a square"))
            .expect("occupancy bit is a square");
        board[index as usize] = position.piece_at(square);
    }
    board[mv.from().index() as usize] = None;
    occupied &= !(1_u64 << mv.from().index());
    if let Some(square) = capture_square {
        board[square.index() as usize] = None;
        occupied &= !(1_u64 << square.index());
    }
    let placed_kind = mv.promotion().unwrap_or(moving.kind);
    board[mv.to().index() as usize] = Some(Piece::new(moving.color, placed_kind));
    occupied |= 1_u64 << mv.to().index();

    let mut gains = [0_i32; 64];
    let mut gain_count = 1_usize;
    let promotion_gain = mv.promotion().map_or(0, |kind| {
        see_value::<EVALUATOR_UNITS>(kind) - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
    });
    gains[0] = initial_victim_value + promotion_gain;
    let mut occupant = placed_kind;
    let mut side = moving.color.opposite();

    while let Some((attacker_square, attacker)) = least_valuable_attacker(
        &board,
        occupied & potential_attacker_mask(mv.to()),
        mv.to(),
        side,
    ) {
        let next = see_value::<EVALUATOR_UNITS>(occupant) - gains[gain_count - 1];
        let promoted = attacker.kind == PieceKind::Pawn
            && ((side == Color::White && mv.to().row() == 0)
                || (side == Color::Black && mv.to().row() == 7));
        let next_occupant = if promoted {
            PieceKind::Queen
        } else {
            attacker.kind
        };
        let next = if promoted {
            next + see_value::<EVALUATOR_UNITS>(PieceKind::Queen)
                - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
        } else {
            next
        };
        gains[gain_count] = next;
        gain_count += 1;
        board[attacker_square.index() as usize] = None;
        occupied &= !(1_u64 << attacker_square.index());
        board[mv.to().index() as usize] = Some(Piece::new(side, next_occupant));
        occupied |= 1_u64 << mv.to().index();
        occupant = next_occupant;
        side = side.opposite();
    }

    for index in (1..gain_count).rev() {
        gains[index - 1] = -(-gains[index - 1]).max(gains[index]);
    }
    gains[0]
}

/// Used for masking the squares from which any piece could geometrically
/// reach a target square.
///
/// A square off every rook ray, bishop ray, knight jump and king step from the
/// target can never attack it under any occupancy, so the static exchange
/// simulation can skip it without consulting [`piece_attacks`]. Pawn attack
/// squares are a subset of the king pattern, so they need no separate term.
///
/// The table is built once on first use and indexed by target square.
///
/// # Arguments
///
/// * `target` - square being fought over
///
/// # Returns
///
/// Bitboard of every square that could hold an attacker of `target`.
#[inline]
fn potential_attacker_mask(target: Square) -> u64 {
    static MASKS: std::sync::OnceLock<[u64; 64]> = std::sync::OnceLock::new();
    let masks = MASKS.get_or_init(|| {
        let mut table = [0_u64; 64];
        for (index, slot) in table.iter_mut().enumerate() {
            let file = i16::try_from(index % 8).expect("file fits i16");
            let row = i16::try_from(index / 8).expect("row fits i16");
            let mut mask = 0_u64;
            for other in 0_usize..64 {
                if other == index {
                    continue;
                }
                let other_file = i16::try_from(other % 8).expect("file fits i16");
                let other_row = i16::try_from(other / 8).expect("row fits i16");
                let file_delta = file - other_file;
                let row_delta = row - other_row;
                let straight = file_delta == 0 || row_delta == 0;
                let diagonal = file_delta.abs() == row_delta.abs();
                let knight = matches!((file_delta.abs(), row_delta.abs()), (1, 2) | (2, 1));
                let king = file_delta.abs().max(row_delta.abs()) == 1;
                if straight || diagonal || knight || king {
                    mask |= 1_u64 << other;
                }
            }
            *slot = mask;
        }
        table
    });
    masks[target.index() as usize]
}

/// Used for finding the least valuable geometrical attacker of `target` for
/// `side`.
///
/// Ties in material value resolve to the lowest square index, keeping the
/// exchange simulation deterministic.
///
/// # Arguments
///
/// * `board` - mailbox board state of the simulated exchange
/// * `occupied` - squares still holding a piece, already narrowed to those
///   that can geometrically reach `target`; empty squares cannot hold an
///   attacker, so the scan visits only set bits
/// * `target` - square being fought over
/// * `side` - color whose attackers are considered
///
/// # Returns
///
/// The attacker's square and piece, or `None` when no attacker remains.
fn least_valuable_attacker(
    board: &[Option<Piece>; 64],
    occupied: u64,
    target: Square,
    side: Color,
) -> Option<(Square, Piece)> {
    let mut best: Option<(Square, Piece, i32)> = None;
    for square in Square::in_bitboard(occupied) {
        let square = Square::new(square.index()).expect("occupancy bit is a square");
        let Some(piece) = board[square.index() as usize] else {
            continue;
        };
        if piece.color != side || !piece_attacks(board, square, target, piece) {
            continue;
        }
        let value = material_value(piece.kind);
        if best.map_or(true, |(best_square, _, best_value)| {
            value < best_value || (value == best_value && square < best_square)
        }) {
            best = Some((square, piece, value));
        }
    }
    best.map(|(square, piece, _)| (square, piece))
}

/// Used for testing a piece's geometric attack on a mailbox board without
/// pin filtering.
///
/// # Arguments
///
/// * `board` - mailbox board state of the simulated exchange
/// * `from` - square the piece attacks from
/// * `target` - square being attacked
/// * `piece` - piece whose movement pattern is applied
///
/// # Returns
///
/// `true` when the piece geometrically attacks `target` from `from`.
fn piece_attacks(board: &[Option<Piece>; 64], from: Square, target: Square, piece: Piece) -> bool {
    let file_delta = i16::from(target.file()) - i16::from(from.file());
    let row_delta = i16::from(target.row()) - i16::from(from.row());
    match piece.kind {
        PieceKind::Pawn => {
            row_delta == if piece.color == Color::White { -1 } else { 1 } && file_delta.abs() == 1
        }
        PieceKind::Knight => matches!((file_delta.abs(), row_delta.abs()), (1, 2) | (2, 1)),
        PieceKind::King => file_delta.abs().max(row_delta.abs()) == 1,
        PieceKind::Bishop => {
            file_delta.abs() == row_delta.abs()
                && ray_is_clear(board, from, target, file_delta.signum(), row_delta.signum())
        }
        PieceKind::Rook => {
            (file_delta == 0 || row_delta == 0)
                && ray_is_clear(board, from, target, file_delta.signum(), row_delta.signum())
        }
        PieceKind::Queen => {
            (file_delta == 0 || row_delta == 0 || file_delta.abs() == row_delta.abs())
                && ray_is_clear(board, from, target, file_delta.signum(), row_delta.signum())
        }
    }
}

/// Used for testing whether every intermediate square on a slider ray is
/// empty.
///
/// # Arguments
///
/// * `board` - mailbox board state of the simulated exchange
/// * `from` - square the slider starts from
/// * `target` - square the ray must reach
/// * `file_step` - per-square file increment of the ray
/// * `row_step` - per-square row increment of the ray
///
/// # Returns
///
/// `true` when the ray reaches `target` without hitting a piece or leaving
/// the board.
fn ray_is_clear(
    board: &[Option<Piece>; 64],
    from: Square,
    target: Square,
    file_step: i16,
    row_step: i16,
) -> bool {
    if file_step == 0 && row_step == 0 {
        return false;
    }
    let mut file = i16::from(from.file()) + file_step;
    let mut row = i16::from(from.row()) + row_step;
    while file != i16::from(target.file()) || row != i16::from(target.row()) {
        if !(0..8).contains(&file) || !(0..8).contains(&row) {
            return false;
        }
        let index = usize::try_from(row * 8 + file).expect("checked ray square is non-negative");
        if board[index].is_some() {
            return false;
        }
        file += file_step;
        row += row_step;
    }
    true
}

/// Position-independent evaluator used by ordering-only fixtures.
///
/// Every position evaluates to zero, so fixtures exercise ordering and
/// search mechanics without evaluation noise.
struct NeutralEvaluator;

impl Evaluator for NeutralEvaluator {
    /// Used for returning a constant zero score for every position.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored position
    ///
    /// # Returns
    ///
    /// Always zero centipawns.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        0
    }
}

impl SearchEvaluator for NeutralEvaluator {}

/// Position-independent evaluator scoring White as a fixed number of
/// centipawns better.
///
/// The field is the advantage: every position evaluates to `+advantage`
/// for White to move and `-advantage` for Black to move, so fixtures can
/// force non-mate fail-high search values without evaluation noise.
struct WhiteAdvantageEvaluator(i32);

impl Evaluator for WhiteAdvantageEvaluator {
    /// Used for returning a constant White advantage from the side to
    /// move's perspective.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose side to move selects the sign
    ///
    /// # Returns
    ///
    /// The configured advantage for White to move, its negation for Black
    /// to move.
    fn evaluate(&mut self, position: &Position) -> i32 {
        if position.side_to_move() == Color::White {
            self.0
        } else {
            -self.0
        }
    }
}

impl SearchEvaluator for WhiteAdvantageEvaluator {}

/// Zero-scoring evaluator that records every move notification it
/// receives and can refuse one move.
///
/// It reports incremental search state so that the search sends it
/// `move_played` for each move it actually makes; a move that pruning
/// should have skipped therefore never reaches `notifications`.
struct NotificationEvaluator {
    /// Used for holding the move whose notification fails the test, or `None`
    /// to record every move.
    forbidden: Option<Move>,
    /// Used for recording the moves notified in the order the search played
    /// them.
    notifications: Vec<Move>,
}

impl Evaluator for NotificationEvaluator {
    /// Used for returning a constant zero score for every position.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored position
    ///
    /// # Returns
    ///
    /// Always zero centipawns.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        0
    }
}

impl SearchEvaluator for NotificationEvaluator {
    /// Used for opting into per-move notifications.
    ///
    /// # Returns
    ///
    /// Always `true`.
    fn uses_incremental_search_state(&self) -> bool {
        true
    }

    /// Used for recording each played move and rejecting the forbidden one.
    ///
    /// # Arguments
    ///
    /// * `_child` - ignored child position
    /// * `mv` - move the search played
    /// * `_undo` - ignored undo record
    /// * `_ply` - ignored search ply
    ///
    /// # Panics
    ///
    /// Panics when `mv` is the forbidden move.
    fn move_played(&mut self, _child: &Position, mv: Move, _undo: janus_core::Undo, _ply: usize) {
        assert_ne!(
            Some(mv),
            self.forbidden,
            "a pruned move reached the evaluator"
        );
        self.notifications.push(mv);
    }
}

/// Evaluator used for proving that search-state admission failures stop
/// alpha-beta before the first leaf evaluation.
struct RefusingSearchStateEvaluator {
    /// Used for counting accidental evaluations after the planned
    /// admission refusal.
    evaluations: usize,
}

impl Evaluator for RefusingSearchStateEvaluator {
    /// Used for recording any leaf evaluation that escaped the admission
    /// guard.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored position
    ///
    /// # Returns
    ///
    /// A neutral score after incrementing the diagnostic counter.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        self.evaluations += 1;
        0
    }
}

impl SearchEvaluator for RefusingSearchStateEvaluator {
    /// Used for deterministically refusing per-search evaluator state.
    ///
    /// # Arguments
    ///
    /// * `_root` - ignored search root
    /// * `_max_plies` - ignored search depth bound
    ///
    /// # Returns
    ///
    /// No successful value is produced.
    ///
    /// # Errors
    ///
    /// Always returns [`crate::evaluator::SearchStateError::ResourceExhausted`].
    fn begin_search(
        &mut self,
        _root: &Position,
        _max_plies: usize,
    ) -> Result<(), crate::evaluator::SearchStateError> {
        Err(crate::evaluator::SearchStateError::ResourceExhausted)
    }
}

/// Used for building bounded depth limits with a shared node budget.
///
/// # Arguments
///
/// * `depth` - maximum iterative-deepening depth for the fixture
///
/// # Returns
///
/// Limits with the given depth and a 200,000-node budget.
fn shallow_limits(depth: u8) -> SearchLimits {
    SearchLimits::depth(depth).with_nodes(200_000)
}

/// Owns the state borrowed by a test context configured with one-ply limits.
struct OnePlySearch<E> {
    evaluator: E,
    table: TableStorage,
    stop: AtomicBool,
    ordering_history: OrderingHistory,
}

impl<E: SearchEvaluator> OnePlySearch<E> {
    fn new(evaluator: E, table: TableStorage, stop: AtomicBool) -> Self {
        Self {
            evaluator,
            table,
            stop,
            ordering_history: OrderingHistory::try_new().unwrap(),
        }
    }

    fn context(&mut self) -> SearchContext<'_, E> {
        SearchContext::for_test(
            &mut self.evaluator,
            &mut self.table,
            shallow_limits(1),
            &self.stop,
            &mut self.ordering_history,
        )
    }
}

impl OnePlySearch<Classical> {
    fn classical(stop: AtomicBool) -> Self {
        Self::new(
            Classical,
            TableStorage::Local(TranspositionTable::new(16)),
            stop,
        )
    }
}

impl OnePlySearch<NotificationEvaluator> {
    fn recording_moves(forbidden: Option<Move>) -> Self {
        Self::new(
            NotificationEvaluator {
                forbidden,
                notifications: Vec::new(),
            },
            TableStorage::Local(TranspositionTable::new(1 << 10)),
            AtomicBool::new(false),
        )
    }
}

impl<'a, E: SearchEvaluator> SearchContext<'a, E> {
    /// Used for constructing the context almost every tree-level fixture
    /// wants: generation 1, no game history, no tablebase prober and no
    /// correction history.
    ///
    /// The start instant is taken now. That is only observable through a
    /// hard deadline in `limits`; fixtures that backdate the start or
    /// attach a clock call [`Self::new`] directly, as do fixtures that
    /// pass real game history.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - evaluator the fixture drives or inspects afterwards
    /// * `table` - transposition table the fixture may have pre-stored into
    /// * `limits` - search limits, usually from [`shallow_limits`]
    /// * `stop` - external stop token the fixture leaves unset
    /// * `ordering_history` - storage cleared for the fixture's root
    ///
    /// # Returns
    ///
    /// A context identical to the one [`Self::new`] builds for those
    /// arguments with the defaults above.
    ///
    /// # Panics
    ///
    /// Panics under the same condition as [`Self::new`].
    fn for_test(
        evaluator: &'a mut E,
        table: &'a mut TableStorage,
        limits: SearchLimits,
        stop: &'a AtomicBool,
        ordering_history: &'a mut OrderingHistory,
    ) -> Self {
        Self::new(
            evaluator,
            table,
            1,
            &[],
            limits,
            stop,
            Instant::now(),
            None,
            0,
            &mut [],
            ordering_history,
        )
    }
}

/// Used for naming the key a search stores a position under when its
/// evaluator promises equal scores under [`Position::key`], as
/// [`Classical`] does: the clock-bucketed key.
///
/// # Arguments
///
/// * `position` - position whose table key is wanted
///
/// # Returns
///
/// [`bucketed_transposition_key`] of the position's repetition key and clock.
fn search_tt_key(position: &Position) -> u64 {
    bucketed_transposition_key(position.key(), position.halfmove_clock())
}

/// Used for retaining captures and promotions from a full legal list while
/// preserving generator order, as the reference the tactical generator is
/// compared against.
///
/// # Arguments
///
/// * `position` - position the moves belong to
/// * `moves` - legal moves filtered in place to tactical moves
fn retain_tactical_moves(position: &Position, moves: &mut Vec<Move>) {
    moves.retain(|mv| position.is_capture(*mv) || mv.promotion().is_some());
}

/// Used for asserting that every reported line is legal from `root` and at
/// least `min(depth, 4)` moves long.
///
/// No upper bound is asserted: the collected part of a line may run past
/// `depth` through extensions, and only the table continuation is capped.
///
/// # Arguments
///
/// * `root` - position every line starts from
/// * `depth` - iteration depth the line was reported at
/// * `line` - reported principal variation
fn assert_full_legal_line(root: &Position, depth: u8, line: &[Move]) {
    assert!(
        line.len() >= usize::from(depth).min(4),
        "depth {depth} reported a {}-move line {line:?}",
        line.len()
    );
    let mut replay = root.clone();
    for mv in line {
        assert!(
            replay.legal_moves().contains(mv),
            "illegal move {mv} in {line:?}"
        );
        replay.make_move(*mv).unwrap();
    }
}

/// Used for computing one move-ordering score inside a throwaway search
/// context.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - move to score without a TT move or killer state
///
/// # Returns
///
/// The deterministic ordering score of `mv` at the root ply.
fn move_order_for_test(position: &Position, mv: Move) -> i32 {
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );
    context.move_order_score(position, mv, None, 0)
}

#[test]
fn attacked_by_lesser_matches_the_mailbox_attack_reference() {
    let fens = [
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    let mut threatened = 0_usize;
    for fen in fens {
        let position = Position::from_fen(fen).expect("fixture FEN parses");
        let mut board = [None; 64];
        for index in 0_u8..64 {
            let square = Square::new(index).expect("index is a square");
            board[usize::from(index)] = position.piece_at(square);
        }
        for target in Square::in_bitboard(u64::MAX) {
            for kind in [
                PieceKind::Pawn,
                PieceKind::Knight,
                PieceKind::Bishop,
                PieceKind::Rook,
                PieceKind::Queen,
                PieceKind::King,
            ] {
                for enemy in [Color::White, Color::Black] {
                    let reference = !matches!(kind, PieceKind::King)
                        && Square::in_bitboard(position.color_occupancy(enemy)).any(|from| {
                            let attacker = board[usize::from(from.index())]
                                .expect("an occupied square holds a piece");
                            material_value(attacker.kind) < material_value(kind)
                                && piece_attacks(&board, from, target, attacker)
                        });
                    assert_eq!(
                        super::exchange::attacked_by_lesser(&position, target, kind, enemy),
                        reference,
                        "{fen}: {kind:?} on {} against {enemy:?}",
                        target.index()
                    );
                    assert_eq!(
                        super::exchange::LesserThreats::new(&position, enemy).mask(kind)
                            & target.bit()
                            != 0,
                        reference,
                        "{fen}: per-list sets, {kind:?} on {} against {enemy:?}",
                        target.index()
                    );
                    threatened += usize::from(reference);
                }
            }
        }
    }
    // Both outcomes must occur, or the comparison proves nothing.
    assert!(threatened > 100 && threatened < 5 * 64 * 6 * 2);
}

#[test]
fn gives_direct_check_matches_the_post_move_mailbox_attack() {
    let fens = [
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "4k3/8/8/3N4/8/2B5/1Q6/4K2R w K - 0 1",
        "4k3/8/8/8/8/5p2/8/R3K3 b Q - 0 1",
        "k7/8/8/8/8/8/8/1Q2K1NR w - - 0 1",
    ];
    let mut checks = 0_usize;
    let mut quiets = 0_usize;
    for fen in fens {
        let position = Position::from_fen(fen).expect("fixture FEN parses");
        let mover = position.side_to_move();
        let king = position.king_square(mover.opposite());
        for mv in position.legal_moves() {
            if position.is_capture(mv) || mv.promotion().is_some() || position.is_castling_move(mv)
            {
                continue;
            }
            let moving = position
                .piece_at(mv.from())
                .expect("legal move has a mover");
            let mut board = [None; 64];
            for index in 0_u8..64 {
                let square = Square::new(index).expect("index is a square");
                board[usize::from(index)] = position.piece_at(square);
            }
            board[usize::from(mv.from().index())] = None;
            board[usize::from(mv.to().index())] = Some(moving);
            let reference = piece_attacks(&board, mv.to(), king, moving);
            assert_eq!(
                super::exchange::gives_direct_check(&position, mv, moving),
                reference,
                "{fen}: {}",
                position.uci_move_string(mv, false)
            );
            assert_eq!(
                super::exchange::CheckSquares::new(&position, moving.color)
                    .gives_direct_check(mv, moving.kind),
                reference,
                "{fen}: per-list squares, {}",
                position.uci_move_string(mv, false)
            );
            checks += usize::from(reference);
            quiets += 1;
        }
    }
    // Both outcomes must occur, or the comparison proves nothing.
    assert!(
        checks >= 10 && checks < quiets,
        "{checks} checks in {quiets} quiets"
    );
}
