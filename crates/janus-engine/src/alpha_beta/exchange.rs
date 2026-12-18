//! Static exchange evaluation for the alpha-beta search and MCTS ordering.
//!
//! Holds the two material scales an exchange is measured on, the capture and
//! quiet exchange simulations over piece bitboards, and the attacker-mask
//! tables they share. Everything is a pure function of a position and a move.

#[cfg(janus_search_stats)]
use super::search_stats;
use crate::classical::classical_material_value;
use janus_core::{Color, Move, Piece, PieceKind, Position, Square};

/// Used for selecting the material scale a static exchange is measured on.
///
/// Use the search scale when comparing against zero or another search quantity.
/// Use the evaluator scale when comparing against a static evaluation.
///
/// # Arguments
///
/// * `kind` - piece kind to value
///
/// # Returns
///
/// The piece's value on the selected scale.
pub(super) const fn see_value<const EVALUATOR_UNITS: bool>(kind: PieceKind) -> i32 {
    if EVALUATOR_UNITS {
        evaluator_material_value(kind)
    } else {
        material_value(kind)
    }
}

/// Used for valuing a piece on the evaluator's scale.
///
/// These are `classical.rs`'s `MATERIAL` values carried through the same
/// `SEARCH_SCORE_SCALE_PERCENT` calibration that every evaluator score passes
/// through, so a value returned here is directly comparable with a static
/// evaluation. The king keeps the search table's sentinel because no
/// evaluation prices it.
///
/// # Arguments
///
/// * `kind` - piece kind to value
///
/// # Returns
///
/// The piece's value in evaluator centipawns.
pub(super) const fn evaluator_material_value(kind: PieceKind) -> i32 {
    classical_material_value(kind)
}

/// Used for retrieving the coarse centipawn value consumed by ordering and
/// exchange search.
///
/// # Arguments
///
/// * `kind` - piece kind to value
///
/// # Returns
///
/// The kind's coarse material value in centipawns.
pub(super) const fn material_value(kind: PieceKind) -> i32 {
    match kind {
        PieceKind::Pawn => 100,
        PieceKind::Knight | PieceKind::Bishop => 300,
        PieceKind::Rook => 500,
        PieceKind::Queen => 900,
        PieceKind::King => 20_000,
    }
}

/// Used for resolving the captured piece, including an en-passant victim.
///
/// A Chess960 castle is encoded as the king landing on its own rook, so a
/// destination holding a piece of the mover's colour is not a victim: the
/// castle captures nothing, as [`Position::is_capture`] already says. No
/// other legal move reaches a friendly piece, and an orthodox castle lands
/// on an empty square, so this changes nothing outside Chess960.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - move whose victim is resolved
///
/// # Returns
///
/// The captured piece, or `None` when `mv` captures nothing, including a
/// Chess960 castle.
pub(crate) fn captured_piece(position: &Position, mv: Move) -> Option<Piece> {
    captured_piece_with_mover(position, mv, position.piece_at(mv.from()))
}

/// Resolves the victim when the caller has already looked up the moving piece.
pub(super) fn captured_piece_with_mover(
    position: &Position,
    mv: Move,
    moving: Option<Piece>,
) -> Option<Piece> {
    if let Some(piece) = position.piece_at(mv.to()) {
        return (!moving.is_some_and(|moving| moving.color == piece.color)).then_some(piece);
    }
    let moving = moving?;
    if moving.kind != PieceKind::Pawn
        || position.en_passant_square() != Some(mv.to())
        || mv.from().file() == mv.to().file()
    {
        return None;
    }
    let captured = Square::from_file_row(mv.to().file(), mv.from().row())?;
    position.piece_at(captured)
}

/// Exchange information obtained without extra work during move ordering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CaptureExchange {
    /// Ordering skipped SEE (a TT move or a one-move list).
    Unscored,
    /// The ordinary losing-capture policy excludes this move.
    NonLosing,
    /// The exchange score in conventional material units.
    Evaluated(i32),
}

impl CaptureExchange {
    /// Classifies the capture with the cheap material gates used by ordering.
    pub(super) fn classify(position: &Position, mv: Move) -> Self {
        let Some(moving) = position.piece_at(mv.from()) else {
            return Self::NonLosing;
        };
        let Some(victim) = position.piece_at(mv.to()) else {
            // En passant lands on an empty square.
            return Self::NonLosing;
        };
        Self::classify_capture(position, mv, moving, victim)
    }

    /// Classifies an exchange when the mover and victim are already known.
    pub(super) fn classify_capture(
        position: &Position,
        mv: Move,
        moving: Piece,
        victim: Piece,
    ) -> Self {
        // En passant has equal pawn values and skips SEE here too.
        if mv.promotion().is_some()
            || victim.color == moving.color
            || material_value(victim.kind) >= material_value(moving.kind)
        {
            return Self::NonLosing;
        }
        Self::Evaluated(static_exchange_eval::<false>(position, mv))
    }

    /// Reports whether an already classified exchange loses material.
    pub(super) const fn loses_material(self) -> bool {
        matches!(self, Self::Evaluated(score) if score < 0)
    }

    /// Applies the ordinary losing-capture policy, classifying lazily when needed.
    pub(super) fn is_losing(self, position: &Position, mv: Move) -> bool {
        let exchange = if self == Self::Unscored {
            Self::classify(position, mv)
        } else {
            self
        };
        exchange.loses_material()
    }

    /// Returns full SEE for the `ProbCut` threshold, including for moves the
    /// ordinary losing-capture policy excludes.
    pub(super) fn score(self, position: &Position, mv: Move) -> i32 {
        match self {
            Self::Evaluated(score) => score,
            Self::Unscored | Self::NonLosing => static_exchange_eval::<false>(position, mv),
        }
    }
}

/// Applies the production losing-capture policy to a move in a test fixture.
#[cfg(test)]
pub(super) fn is_losing_capture(position: &Position, mv: Move) -> bool {
    CaptureExchange::Unscored.is_losing(position, mv)
}

/// Used for computing conventional pin-agnostic static exchange evaluation in
/// centipawns.
///
/// The exchange is simulated on a mailbox copy of the board with least
/// valuable attackers recapturing first, including pawn promotions to queens
/// on the back ranks, and the gain sequence is minimaxed backwards. An
/// occupancy bitboard is carried alongside the mailbox so each recapture scan
/// visits only occupied squares that can geometrically reach the contested
/// square, rather than all sixty-four.
///
/// # Arguments
///
/// * `position` - position the capture belongs to
/// * `mv` - capture whose exchange balance is evaluated
///
/// # Returns
///
/// The exchange balance in centipawns from the capturer's view.
///
/// # Panics
///
/// Panics when an en-passant victim square cannot be reconstructed, which
/// legal en-passant moves prevent.
pub(crate) fn static_exchange_eval<const EVALUATOR_UNITS: bool>(
    position: &Position,
    mv: Move,
) -> i32 {
    let Some(victim) = captured_piece(position, mv) else {
        return 0;
    };
    let capture_square = if position.piece_at(mv.to()).is_some() {
        Some(mv.to())
    } else {
        Square::from_file_row(mv.to().file(), mv.from().row())
    };
    let Some(capture_square) = capture_square else {
        return 0;
    };
    exchange_after_move::<EVALUATOR_UNITS>(
        position,
        mv,
        see_value::<EVALUATOR_UNITS>(victim.kind),
        Some(capture_square),
    )
}

/// Used for evaluating the exchange a *quiet* move exposes itself to.
///
/// A quiet move captures nothing, so its exchange opens with a gain of zero
/// and the opponent moving first: the value is negative exactly when the
/// destination square is defended more cheaply than the arriving piece is
/// worth. This material-only signal never consults the static evaluator.
///
/// A Chess960 castle is exempt like a capture, because its encoded
/// destination is the rook's square rather than the one the king lands on.
///
/// # Arguments
///
/// * `position` - position the quiet move is played from
/// * `mv` - quiet move whose destination exchange is simulated
///
/// # Returns
///
/// The exchange balance in centipawns from the mover's view; zero or positive
/// when the destination cannot be profitably taken, and zero for a capture or
/// a Chess960 castle.
pub(super) fn quiet_exchange_eval<const EVALUATOR_UNITS: bool>(
    position: &Position,
    mv: Move,
) -> i32 {
    // An occupied destination is a capture or a Chess960 castle onto the
    // mover's own rook; only en passant captures onto an empty square.
    if position.piece_at(mv.to()).is_some() || captured_piece(position, mv).is_some() {
        return 0;
    }
    let Some(moving) = position.piece_at(mv.from()) else {
        return 0;
    };
    // The simulation's first act is to copy the whole occupancy into a
    // sixty-four square array, which is by far its cost, and it is wasted
    // whenever the destination has no enemy attacker at all — the common case
    // for a quiet move. The test is made against the *post-move* occupancy,
    // with the mover removed from its origin and placed on the destination,
    // because a departure can discover a slider onto the square and such an
    // attacker is real. Under that occupancy an empty attacker set proves the
    // exchange terminates immediately, and the value the full simulation would
    // have returned is exactly the promotion gain.
    let post_move_occupancy =
        (position.occupancy() & !(1_u64 << mv.from().index())) | (1_u64 << mv.to().index());
    if !position.is_attacked_under(mv.to(), moving.color.opposite(), post_move_occupancy) {
        return mv.promotion().map_or(0, |kind| {
            see_value::<EVALUATOR_UNITS>(kind) - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
        });
    }
    exchange_after_move::<EVALUATOR_UNITS>(position, mv, 0, None)
}

/// Used for testing whether an enemy piece worth less than `kind` attacks
/// `square` in the current position.
///
/// "Less" is the coarse material order: a knight or bishop is threatened by
/// pawns, a rook by pawns and minor pieces, a queen by anything but a queen or
/// king. A pawn or king is never threatened by a lesser piece. Sliders are
/// traced under the current occupancy, so a quiet move's own origin still
/// blocks; this is the ordering signal, not an exchange.
///
/// # Arguments
///
/// * `position` - position the square belongs to
/// * `square` - square tested for a cheaper attacker
/// * `kind` - kind of the piece standing on, or arriving at, `square`
/// * `enemy` - colour whose attackers are counted
///
/// # Returns
///
/// `true` when at least one enemy piece cheaper than `kind` attacks `square`.
///
/// The search asks [`LesserThreats`] instead; this per-square form is the
/// reference the tests hold both against.
#[cfg(test)]
pub(super) fn attacked_by_lesser(
    position: &Position,
    square: Square,
    kind: PieceKind,
    enemy: Color,
) -> bool {
    let tiers: usize = match kind {
        PieceKind::Pawn | PieceKind::King => return false,
        PieceKind::Knight | PieceKind::Bishop => 1,
        PieceKind::Rook => 2,
        PieceKind::Queen => 3,
    };
    let (pawns, knights, _) = see_attacker_tables();
    let index = square.index();
    let target = usize::from(index);
    let enemy_board = |kind| position.piece_bitboard(Piece::new(enemy, kind));
    if pawns[see_color_index(enemy)][target] & enemy_board(PieceKind::Pawn) != 0 {
        return true;
    }
    if tiers < 2 {
        return false;
    }
    let occupied = position.occupancy();
    if knights[target] & enemy_board(PieceKind::Knight) != 0
        || janus_core::sliding_attacks::bishop_attacks(index, occupied)
            & enemy_board(PieceKind::Bishop)
            != 0
    {
        return true;
    }
    tiers == 3
        && janus_core::sliding_attacks::rook_attacks(index, occupied) & enemy_board(PieceKind::Rook)
            != 0
}

/// Squares that enemy pieces cheaper than each moving kind attack, computed
/// once for a whole ordered move list.
///
/// The test-only reference `attacked_by_lesser` answers one square at a time
/// and traces two slider rays per call, which costs about 4 % of search time
/// when every quiet asks it twice. These three sets answer the same question
/// for every square at once: each is a superset of the one before, in the
/// coarse material order `attacked_by_lesser` uses, and sliders are traced
/// under the same occupancy, so [`Self::attacks`] equals it everywhere.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct LesserThreats {
    /// Used for the squares enemy pawns attack, which threaten a knight or
    /// bishop.
    pawns: u64,
    /// Used for the squares enemy pawns, knights or bishops attack, which
    /// threaten a rook.
    minors: u64,
    /// Used for the squares enemy pawns, minors or rooks attack, which
    /// threaten a queen.
    rooks: u64,
}

impl LesserThreats {
    /// Used for tracing every cheaper enemy attacker of `position` once.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose occupancy blocks the sliders
    /// * `enemy` - colour whose attackers are collected
    ///
    /// # Returns
    ///
    /// The three nested attack sets.
    pub(super) fn new(position: &Position, enemy: Color) -> Self {
        let (pawn_origins, knights, _) = see_attacker_tables();
        let enemy_board = |kind| position.piece_bitboard(Piece::new(enemy, kind));
        let occupied = position.occupancy();
        // A pawn of `enemy` on `from` attacks exactly the squares from which a
        // pawn of the other colour would attack `from`.
        let pawn_table = &pawn_origins[see_color_index(enemy.opposite())];
        let mut pawns = 0;
        for from in Square::in_bitboard(enemy_board(PieceKind::Pawn)) {
            pawns |= pawn_table[usize::from(from.index())];
        }
        let mut minors = pawns;
        for from in Square::in_bitboard(enemy_board(PieceKind::Knight)) {
            minors |= knights[usize::from(from.index())];
        }
        for from in Square::in_bitboard(enemy_board(PieceKind::Bishop)) {
            minors |= janus_core::sliding_attacks::bishop_attacks(from.index(), occupied);
        }
        let mut rooks = minors;
        for from in Square::in_bitboard(enemy_board(PieceKind::Rook)) {
            rooks |= janus_core::sliding_attacks::rook_attacks(from.index(), occupied);
        }
        Self {
            pawns,
            minors,
            rooks,
        }
    }

    /// Used for testing whether a cheaper enemy piece attacks `square` for a
    /// piece of `kind`, exactly as `attacked_by_lesser` would.
    ///
    /// # Arguments
    ///
    /// * `square` - square tested for a cheaper attacker
    /// * `kind` - kind of the piece standing on, or arriving at, `square`
    ///
    /// # Returns
    ///
    /// `true` when at least one enemy piece cheaper than `kind` attacks
    /// `square`; always `false` for a pawn or king.
    pub(super) const fn attacks(&self, square: Square, kind: PieceKind) -> bool {
        let set = match kind {
            PieceKind::Pawn | PieceKind::King => return false,
            PieceKind::Knight | PieceKind::Bishop => self.pawns,
            PieceKind::Rook => self.minors,
            PieceKind::Queen => self.rooks,
        };
        set & (1_u64 << square.index()) != 0
    }
}

/// Used for testing whether a quiet move checks the enemy king directly from
/// its destination.
///
/// Only the arriving piece's own attack counts: discovered checks, castling
/// and the king itself are never reported. Sliders are traced from the enemy
/// king under the current occupancy, in which the mover still stands on its
/// origin; a slider approaching along its own line therefore still sees the
/// king, because the first blocker on that ray is the mover.
///
/// # Arguments
///
/// * `position` - position the quiet move is played from
/// * `mv` - quiet move being tested
/// * `moving` - piece standing on the move's source square
///
/// # Returns
///
/// `true` when `moving` would attack the enemy king from `mv.to()`.
///
/// The search asks [`CheckSquares`] instead; this per-move form is the
/// reference the tests hold both against.
#[cfg(test)]
pub(super) fn gives_direct_check(position: &Position, mv: Move, moving: Piece) -> bool {
    let king = position.king_square(moving.color.opposite());
    let (pawns, knights, _) = see_attacker_tables();
    let index = king.index();
    let target = usize::from(index);
    let occupied = position.occupancy();
    let checking_squares = match moving.kind {
        PieceKind::Pawn => pawns[see_color_index(moving.color)][target],
        PieceKind::Knight => knights[target],
        PieceKind::Bishop => janus_core::sliding_attacks::bishop_attacks(index, occupied),
        PieceKind::Rook => janus_core::sliding_attacks::rook_attacks(index, occupied),
        PieceKind::Queen => {
            janus_core::sliding_attacks::bishop_attacks(index, occupied)
                | janus_core::sliding_attacks::rook_attacks(index, occupied)
        }
        PieceKind::King => 0,
    };
    checking_squares & mv.to().bit() != 0
}

/// Squares from which each kind of the side to move would attack the enemy
/// king, traced once for a node's move list.
///
/// The test-only reference `gives_direct_check` traces the king's slider rays
/// on every call. These
/// sets are the same rays and tables traced once, under the same occupancy, so
/// [`Self::gives_direct_check`] equals it for every quiet of the list. Quiet
/// futility pruning reads them to spare a quiet move that gives check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CheckSquares {
    /// Used for the squares a pawn of the side to move would check from.
    pawn: u64,
    /// Used for the squares a knight would check from.
    knight: u64,
    /// Used for the squares a bishop would check from; a queen adds `rook`.
    bishop: u64,
    /// Used for the squares a rook would check from; a queen adds `bishop`.
    rook: u64,
}

impl CheckSquares {
    /// Used for tracing the checking squares around the enemy king once.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose occupancy blocks the king's rays
    /// * `mover` - colour of the side whose quiets are ordered
    ///
    /// # Returns
    ///
    /// The per-kind checking squares around the opposing king.
    pub(super) fn new(position: &Position, mover: Color) -> Self {
        let king = position.king_square(mover.opposite());
        let (pawns, knights, _) = see_attacker_tables();
        let index = king.index();
        let target = usize::from(index);
        let occupied = position.occupancy();
        Self {
            pawn: pawns[see_color_index(mover)][target],
            knight: knights[target],
            bishop: janus_core::sliding_attacks::bishop_attacks(index, occupied),
            rook: janus_core::sliding_attacks::rook_attacks(index, occupied),
        }
    }

    /// Used for testing whether a quiet move checks the enemy king directly
    /// from its destination, exactly as `gives_direct_check` would.
    ///
    /// # Arguments
    ///
    /// * `mv` - quiet move being tested
    /// * `kind` - kind of the piece standing on the move's source square
    ///
    /// # Returns
    ///
    /// `true` when a piece of `kind` would attack the enemy king from
    /// `mv.to()`; always `false` for the king itself.
    pub(super) fn gives_direct_check(&self, mv: Move, kind: PieceKind) -> bool {
        let squares = match kind {
            PieceKind::Pawn => self.pawn,
            PieceKind::Knight => self.knight,
            PieceKind::Bishop => self.bishop,
            PieceKind::Rook => self.rook,
            PieceKind::Queen => self.bishop | self.rook,
            PieceKind::King => 0,
        };
        squares & mv.to().bit() != 0
    }
}

/// Per-target attacker masks for the occupancy-independent piece kinds.
///
/// Pawn masks indexed by colour then target square, then the knight and king
/// masks indexed by target square.
type SeeAttackerTables = ([[u64; 64]; 2], [u64; 64], [u64; 64]);

/// Used for masking, per target square, the squares a pawn, knight or king
/// attacks it from.
///
/// The three patterns are derived from the very same delta predicates
/// `piece_attacks` (in `alpha_beta/tests/mod.rs`) applies, so the tables cannot
/// disagree with the mailbox reference by construction. Slider attackers are
/// not tabulated: they depend on occupancy and come from the move generator's
/// magic tables.
///
/// # Returns
///
/// Pawn attacker masks indexed by colour then target, then the knight and
/// king attacker masks indexed by target.
fn see_attacker_tables() -> &'static SeeAttackerTables {
    static TABLES: std::sync::OnceLock<SeeAttackerTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut pawns = [[0_u64; 64]; 2];
        let mut knights = [0_u64; 64];
        let mut kings = [0_u64; 64];
        for target_square in Square::in_bitboard(u64::MAX) {
            let target = usize::from(target_square.index());
            let file = i16::from(target_square.file());
            let row = i16::from(target_square.row());
            for from_square in Square::in_bitboard(u64::MAX) {
                let from = usize::from(from_square.index());
                if from == target {
                    continue;
                }
                let from_file = i16::from(from_square.file());
                let from_row = i16::from(from_square.row());
                let file_delta = file - from_file;
                let row_delta = row - from_row;
                let bit = 1_u64 << from;
                // Mirrors the test reference `piece_attacks`: a white pawn attacks one row lower
                // in index order, a black pawn one row higher.
                if file_delta.abs() == 1 {
                    if row_delta == -1 {
                        pawns[0][target] |= bit;
                    } else if row_delta == 1 {
                        pawns[1][target] |= bit;
                    }
                }
                if matches!((file_delta.abs(), row_delta.abs()), (1, 2) | (2, 1)) {
                    knights[target] |= bit;
                }
                if file_delta.abs().max(row_delta.abs()) == 1 {
                    kings[target] |= bit;
                }
            }
        }
        (pawns, knights, kings)
    })
}

/// Used for indexing the exchange's per-colour bitboards.
///
/// # Arguments
///
/// * `color` - colour whose slot is wanted
///
/// # Returns
///
/// `0` for white and `1` for black, matching `see_attacker_tables`.
const fn see_color_index(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

/// Used for collecting every piece geometrically attacking the contested
/// square under the exchange's current occupancy.
///
/// # Arguments
///
/// * `target` - square being fought over
/// * `occupied` - occupancy of the simulated board
/// * `by_kind` - original piece bitboards indexed by kind
/// * `by_color` - original occupancy masks indexed by colour
///
/// # Returns
///
/// Bitboard of attackers, never including the contested square itself.
#[inline]
fn see_attackers(target: Square, occupied: u64, by_kind: &[u64; 6], by_color: &[u64; 2]) -> u64 {
    let (pawns, knights, kings) = see_attacker_tables();
    let index = target.index();
    let target_index = usize::from(index);
    let bishops_queens = by_kind[PieceKind::Bishop.index()] | by_kind[PieceKind::Queen.index()];
    let rooks_queens = by_kind[PieceKind::Rook.index()] | by_kind[PieceKind::Queen.index()];
    let pawn_board = by_kind[PieceKind::Pawn.index()];
    let attackers = (pawns[0][target_index] & pawn_board & by_color[0])
        | (pawns[1][target_index] & pawn_board & by_color[1])
        | (knights[target_index] & by_kind[PieceKind::Knight.index()])
        | (kings[target_index] & by_kind[PieceKind::King.index()])
        | (janus_core::sliding_attacks::bishop_attacks(index, occupied) & bishops_queens)
        | (janus_core::sliding_attacks::rook_attacks(index, occupied) & rooks_queens);
    attackers & occupied
}

/// Used for selecting the attacker the exchange must play next.
///
/// The mailbox reference scanned squares in increasing index order and kept
/// the strictly cheapest, so its rule is *minimum material value, ties broken
/// by lowest square index*. Knights and bishops are **both worth 300**, which
/// makes their tie a single tier rather than two: taking knights before
/// bishops would pick a different attacker whenever a bishop sits on a lower
/// square, and would not be the same function.
///
/// # Arguments
///
/// * `attackers` - this side's attackers of the contested square
/// * `by_kind` - original piece bitboards indexed by kind
///
/// # Returns
///
/// The chosen attacker's square index and kind, or `None` when the side has
/// no attacker left.
#[inline]
fn see_least_valuable(attackers: u64, by_kind: &[u64; 6]) -> Option<(u8, PieceKind)> {
    if attackers == 0 {
        return None;
    }
    if let Some(square) = Square::lowest_in(attackers & by_kind[PieceKind::Pawn.index()]) {
        return Some((square.index(), PieceKind::Pawn));
    }
    let knights = by_kind[PieceKind::Knight.index()];
    let bishops = by_kind[PieceKind::Bishop.index()];
    if let Some(square) = Square::lowest_in(attackers & (knights | bishops)) {
        let kind = if knights & square.bit() != 0 {
            PieceKind::Knight
        } else {
            PieceKind::Bishop
        };
        return Some((square.index(), kind));
    }
    for kind in [PieceKind::Rook, PieceKind::Queen, PieceKind::King] {
        if let Some(square) = Square::lowest_in(attackers & by_kind[kind.index()]) {
            return Some((square.index(), kind));
        }
    }
    None
}

/// Used for simulating the exchange on a move's destination square.
///
/// Shared by the capture and quiet entry points, which differ only in the
/// balance the exchange opens at and whether a separate square is vacated —
/// en passant removes a pawn that is not on the destination.
///
/// The piece and color masks describe the original squares. Each capture
/// removes one square from the simulated occupancy, which filters out
/// departed attackers and reveals any slider behind them. The occupant's
/// kind tracks the piece on the contested square separately.
///
/// `mailbox_exchange_after_move`, in `alpha_beta/tests/mod.rs`, is retained as the
/// reference that `bitboard_exchange_matches_the_mailbox_reference` compares
/// against.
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
pub(super) fn exchange_after_move<const EVALUATOR_UNITS: bool>(
    position: &Position,
    mv: Move,
    initial_victim_value: i32,
    capture_square: Option<Square>,
) -> i32 {
    let Some(moving) = position.piece_at(mv.from()) else {
        return 0;
    };
    let target = mv.to();
    let remaining = !(mv.from().bit() | target.bit() | capture_square.map_or(0, Square::bit));
    let by_kind = PieceKind::ALL.map(|kind| {
        let white = position.piece_bitboard(Piece::new(Color::White, kind));
        let black = position.piece_bitboard(Piece::new(Color::Black, kind));
        white | black
    });
    let by_color = [Color::White, Color::Black].map(|color| position.color_occupancy(color));
    let mut occupied = position.occupancy() & remaining;
    let placed_kind = mv.promotion().unwrap_or(moving.kind);

    let mut gains = [0_i32; 64];
    let mut gain_count = 1_usize;
    let promotion_gain = mv.promotion().map_or(0, |kind| {
        see_value::<EVALUATOR_UNITS>(kind) - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
    });
    gains[0] = initial_victim_value + promotion_gain;
    let mut occupant = placed_kind;
    let mut side = moving.color.opposite();

    loop {
        let attackers = see_attackers(target, occupied, &by_kind, &by_color);
        #[cfg(janus_search_stats)]
        search_stats::record_exchange(u64::from(attackers.count_ones()));
        let side_attackers = attackers & by_color[see_color_index(side)];
        let Some((attacker_square, attacker_kind)) = see_least_valuable(side_attackers, &by_kind)
        else {
            break;
        };
        let next = see_value::<EVALUATOR_UNITS>(occupant) - gains[gain_count - 1];
        let promoted = attacker_kind == PieceKind::Pawn
            && ((side == Color::White && target.row() == 0)
                || (side == Color::Black && target.row() == 7));
        let next_occupant = if promoted {
            PieceKind::Queen
        } else {
            attacker_kind
        };
        let next = if promoted {
            next + see_value::<EVALUATOR_UNITS>(PieceKind::Queen)
                - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
        } else {
            next
        };
        gains[gain_count] = next;
        gain_count += 1;
        occupied &= !(1_u64 << attacker_square);
        occupant = next_occupant;
        side = side.opposite();
    }

    for index in (1..gain_count).rev() {
        gains[index - 1] = -(-gains[index - 1]).max(gains[index]);
    }
    gains[0]
}
