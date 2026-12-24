//! Static exchange evaluation for the alpha-beta search and MCTS ordering.
//!
//! Holds the two material scales an exchange is measured on, the capture and
//! quiet exchange simulations over piece bitboards, and the attacker-mask
//! tables they share. Everything is a pure function of a position and a move.

#[cfg(janus_search_stats)]
use super::search_stats;
use crate::classical::classical_material_value;
use janus_core::non_sliding_attacks::{
    king_attacks, knight_attacks, pawn_attack_mask, pawn_origins,
};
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
pub(super) struct CaptureExchange(i16);

impl CaptureExchange {
    /// Ordering skipped SEE for a table move or a one-move list.
    pub(super) const UNSCORED: Self = Self(i16::MAX);
    /// Ordering found no victim, including for a non-capturing promotion.
    pub(super) const NON_CAPTURE: Self = Self(i16::MAX - 1);
    /// The ordinary losing-capture policy excludes this capture.
    const NON_LOSING: Self = Self(i16::MAX - 2);
    /// The sign is known but a caller needing the exact balance must run SEE.
    const LOSING: Self = Self(i16::MIN);

    /// Reuse ordering's victim check. Only a table move or a forced reply
    /// can reach the main loop without an ordering classification.
    pub(super) fn is_capture(self, position: &Position, mv: Move) -> bool {
        if self == Self::UNSCORED {
            position.is_capture(mv)
        } else {
            self != Self::NON_CAPTURE
        }
    }

    /// SEE cannot gain more than the victim or lose more than the mover
    /// plus a recapturing promotion (20,800). Keep out-of-range values
    /// uncached if those material scales ever grow. Only the sign is
    /// needed for ordering, and `ProbCut` can recompute the full score.
    fn evaluated(score: i32) -> Self {
        match i16::try_from(score) {
            Ok(value) if value < Self::NON_LOSING.0 => Self(value),
            _ if score < 0 => Self::LOSING,
            _ => Self::NON_LOSING,
        }
    }

    /// Classifies the capture with the cheap material gates used by ordering.
    fn classify(position: &Position, mv: Move) -> Self {
        let Some(moving) = position.piece_at(mv.from()) else {
            return Self::NON_CAPTURE;
        };
        let Some(victim) = captured_piece_with_mover(position, mv, Some(moving)) else {
            return Self::NON_CAPTURE;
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
            return Self::NON_LOSING;
        }
        // A defending pawn is the first reply in pin-agnostic SEE. Even
        // taking that pawn back leaves a loss if the opponent stops there.
        // A promoting reply costs its promotion gain but gives the same
        // extra value back on recapture. Our own pawn cannot promote on a
        // square attacked by an enemy pawn.
        if material_value(moving.kind)
            > material_value(victim.kind) + material_value(PieceKind::Pawn)
            && pawn_origins(mv.to(), victim.color)
                & position.piece_bitboard(Piece::new(victim.color, PieceKind::Pawn))
                != 0
        {
            return Self::LOSING;
        }
        // The equal-pawn gate above excludes en passant. The known
        // victim is on the destination for every remaining capture.
        Self::evaluated(exchange_after_move::<false, false>(
            position,
            mv,
            moving,
            material_value(victim.kind),
            Some(mv.to()),
            0,
        ))
    }

    /// Reports whether an already classified exchange loses material.
    pub(super) const fn loses_material(self) -> bool {
        self.0 < 0
    }

    /// Applies the ordinary losing-capture policy, classifying lazily when needed.
    pub(super) fn is_losing(self, position: &Position, mv: Move) -> bool {
        let exchange = if self == Self::UNSCORED {
            Self::classify(position, mv)
        } else {
            self
        };
        exchange.loses_material()
    }

    /// Returns full SEE for the `ProbCut` threshold, including for moves the
    /// ordinary losing-capture policy excludes.
    pub(super) fn score(self, position: &Position, mv: Move) -> i32 {
        if self == Self::LOSING || self.0 >= Self::NON_LOSING.0 {
            static_exchange_eval::<false>(position, mv)
        } else {
            i32::from(self.0)
        }
    }
}

/// Applies the production losing-capture policy to a move in a test fixture.
#[cfg(test)]
pub(super) fn is_losing_capture(position: &Position, mv: Move) -> bool {
    CaptureExchange::UNSCORED.is_losing(position, mv)
}

/// Used for computing conventional pin-agnostic static exchange evaluation in
/// centipawns.
///
/// Use the least valuable attacker under the evolving occupancy. Each
/// player may stop, so the two stopping bounds converge during the
/// forward pass. Captures always request the full exchange score.
///
/// # Arguments
///
/// * `position` - position the capture belongs to
/// * `mv` - capture whose exchange balance is evaluated
///
/// # Returns
///
/// The exchange balance in centipawns from the capturer's view.
pub(crate) fn static_exchange_eval<const EVALUATOR_UNITS: bool>(
    position: &Position,
    mv: Move,
) -> i32 {
    let Some(moving) = position.piece_at(mv.from()) else {
        return 0;
    };
    let Some(victim) = captured_piece_with_mover(position, mv, Some(moving)) else {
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
    exchange_after_move::<EVALUATOR_UNITS, false>(
        position,
        mv,
        moving,
        see_value::<EVALUATOR_UNITS>(victim.kind),
        Some(capture_square),
        0,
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
#[cfg(test)]
pub(super) fn quiet_exchange_eval<const EVALUATOR_UNITS: bool>(
    position: &Position,
    mv: Move,
) -> i32 {
    quiet_exchange::<EVALUATOR_UNITS, false>(position, mv, 0, false, false)
}

/// Enemy attacks shared by the quiet moves of one unchanged node.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct QuietThreats {
    /// All enemy attacks under the current occupancy.
    all: u64,
    /// The cheapest recaptures, independent of slider occupancy.
    pawns: u64,
}

impl QuietThreats {
    /// Complete the ordering masks with the enemy king and queens.
    pub(super) fn new(position: &Position, ordered: Option<LesserThreats>) -> Self {
        let enemy = position.side_to_move().opposite();
        let lesser = ordered.unwrap_or_else(|| LesserThreats::new(position, enemy));
        let [pawns, _, through_rooks] = lesser.tiers;
        let mut attacks = through_rooks | king_attacks(position.king_square(enemy));
        let queen = Piece::new(enemy, PieceKind::Queen);
        for from in Square::in_bitboard(position.piece_bitboard(queen)) {
            attacks |= position.attacks_for_piece(from, queen);
        }
        Self {
            all: attacks,
            pawns,
        }
    }

    /// A quiet can only reveal a new slider if its origin was attacked.
    /// An existing attack survives a quiet that leaves the target occupied.
    /// Use the same board and side to move that produced the masks.
    pub(super) fn below(self, position: &Position, mv: Move, threshold: i32) -> bool {
        debug_assert!(threshold <= 0);
        let attacked = self.all & mv.to().bit() != 0;
        if !attacked && self.all & mv.from().bit() == 0 {
            return false;
        }
        quiet_exchange::<false, true>(
            position,
            mv,
            threshold,
            attacked,
            self.pawns & mv.to().bit() != 0,
        ) < threshold
    }
}

/// Evaluate a quiet move exactly or stop when the threshold is decided.
fn quiet_exchange<const EVALUATOR_UNITS: bool, const BOUNDED: bool>(
    position: &Position,
    mv: Move,
    threshold: i32,
    attacked: bool,
    pawn_attacked: bool,
) -> i32 {
    let Some(moving) = position.piece_at(mv.from()) else {
        return 0;
    };
    // An occupied destination includes Chess960 castling onto a rook.
    // En passant is the only capture with an empty destination.
    if position.piece_at(mv.to()).is_some()
        || captured_piece_with_mover(position, mv, Some(moving)).is_some()
    {
        return 0;
    }
    // Away from promotion ranks the mover can always stop after losing
    // this piece. If the first attacker is a pawn, taking it back wins
    // at most a pawn since the opponent may also stop immediately.
    if BOUNDED && !matches!(mv.to().row(), 0 | 7) {
        let loss = -see_value::<EVALUATOR_UNITS>(moving.kind);
        if threshold <= loss {
            return threshold;
        }
        if pawn_attacked && loss + see_value::<EVALUATOR_UNITS>(PieceKind::Pawn) < threshold {
            return threshold - 1;
        }
    }
    // A departure can uncover a slider hidden behind the origin.
    let post_move_occupancy =
        (position.occupancy() & !(1_u64 << mv.from().index())) | (1_u64 << mv.to().index());
    if !attacked
        && !position.is_attacked_under(mv.to(), moving.color.opposite(), post_move_occupancy)
    {
        return mv.promotion().map_or(0, |kind| {
            see_value::<EVALUATOR_UNITS>(kind) - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
        });
    }
    exchange_after_move::<EVALUATOR_UNITS, BOUNDED>(position, mv, moving, 0, None, threshold)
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
    let enemy_board = |kind| position.piece_bitboard(Piece::new(enemy, kind));
    if pawn_origins(square, enemy) & enemy_board(PieceKind::Pawn) != 0 {
        return true;
    }
    if tiers < 2 {
        return false;
    }
    let occupied = position.occupancy();
    if knight_attacks(square) & enemy_board(PieceKind::Knight) != 0
        || janus_core::sliding_attacks::bishop_attacks(square, occupied)
            & enemy_board(PieceKind::Bishop)
            != 0
    {
        return true;
    }
    tiers == 3
        && janus_core::sliding_attacks::rook_attacks(square, occupied)
            & enemy_board(PieceKind::Rook)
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
/// under the same occupancy. Each bit in [`Self::mask`] matches the
/// corresponding square test.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct LesserThreats {
    /// Cumulative attacks through pawns, minor pieces and rooks respectively.
    tiers: [u64; 3],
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
        let enemy_board = |kind| position.piece_bitboard(Piece::new(enemy, kind));
        let occupied = position.occupancy();
        let pawns = pawn_attack_mask(enemy, enemy_board(PieceKind::Pawn));
        let mut minors = pawns;
        for from in Square::in_bitboard(enemy_board(PieceKind::Knight)) {
            minors |= knight_attacks(from);
        }
        for from in Square::in_bitboard(enemy_board(PieceKind::Bishop)) {
            minors |= janus_core::sliding_attacks::bishop_attacks(from, occupied);
        }
        let mut rooks = minors;
        for from in Square::in_bitboard(enemy_board(PieceKind::Rook)) {
            rooks |= janus_core::sliding_attacks::rook_attacks(from, occupied);
        }
        Self {
            tiers: [pawns, minors, rooks],
        }
    }

    /// Squares attacked by cheaper enemy pieces for this mover. Pawns and
    /// kings receive no threat term in move ordering.
    pub(super) const fn mask(&self, kind: PieceKind) -> u64 {
        let tier = match kind {
            PieceKind::Pawn | PieceKind::King => return 0,
            PieceKind::Knight | PieceKind::Bishop => 0,
            PieceKind::Rook => 1,
            PieceKind::Queen => 2,
        };
        self.tiers[tier]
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
    let occupied = position.occupancy();
    let checking_squares = match moving.kind {
        PieceKind::Pawn => pawn_origins(king, moving.color),
        PieceKind::Knight => knight_attacks(king),
        PieceKind::Bishop => janus_core::sliding_attacks::bishop_attacks(king, occupied),
        PieceKind::Rook => janus_core::sliding_attacks::rook_attacks(king, occupied),
        PieceKind::Queen => {
            janus_core::sliding_attacks::bishop_attacks(king, occupied)
                | janus_core::sliding_attacks::rook_attacks(king, occupied)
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
        let occupied = position.occupancy();
        Self {
            pawn: pawn_origins(king, mover),
            knight: knight_attacks(king),
            bishop: janus_core::sliding_attacks::bishop_attacks(king, occupied),
            rook: janus_core::sliding_attacks::rook_attacks(king, occupied),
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
    let bishops_queens = by_kind[PieceKind::Bishop.index()] | by_kind[PieceKind::Queen.index()];
    let rooks_queens = by_kind[PieceKind::Rook.index()] | by_kind[PieceKind::Queen.index()];
    let pawn_board = by_kind[PieceKind::Pawn.index()];
    let attackers = (pawn_origins(target, Color::White) & pawn_board & by_color[0])
        | (pawn_origins(target, Color::Black) & pawn_board & by_color[1])
        | (knight_attacks(target) & by_kind[PieceKind::Knight.index()])
        | (king_attacks(target) & by_kind[PieceKind::King.index()])
        | (janus_core::sliding_attacks::bishop_attacks(target, occupied) & bishops_queens)
        | (janus_core::sliding_attacks::rook_attacks(target, occupied) & rooks_queens);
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
/// Either player can stop trading on their turn. In the original mover's
/// units, a stop by the mover supplies a lower bound and a stop by the
/// opponent supplies an upper bound. Later choices can only narrow that
/// interval. The actual material balance can still lie outside it.
///
/// `mailbox_exchange_after_move`, in `alpha_beta/tests/mod.rs`, is retained as the
/// reference that `bitboard_exchange_matches_the_mailbox_reference` compares
/// against.
///
/// # Arguments
///
/// * `position` - position the move is played from
/// * `mv` - move whose destination exchange is simulated
/// * `moving` - piece on the source square before any promotion
/// * `initial_victim_value` - material the move itself wins, zero for a quiet
/// * `capture_square` - square the captured piece vacates, if any
/// * `threshold` - nonpositive quiet-move cutoff, ignored for exact scores
///
/// # Returns
///
/// The mover's balance, or a score on the same side of the requested cutoff.
fn exchange_after_move<const EVALUATOR_UNITS: bool, const BOUNDED: bool>(
    position: &Position,
    mv: Move,
    moving: Piece,
    initial_victim_value: i32,
    capture_square: Option<Square>,
    threshold: i32,
) -> i32 {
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

    let promotion_gain = mv.promotion().map_or(0, |kind| {
        see_value::<EVALUATOR_UNITS>(kind) - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn)
    });
    // The opponent can decline the first recapture. The original mover
    // has no stopping score until the opponent takes the placed piece.
    let mut balance = initial_victim_value + promotion_gain;
    // For a threshold test, a stop on either side of the one-point
    // window decides the comparison. Captures keep the full interval.
    let (mut lower, mut upper) = if BOUNDED {
        (threshold.saturating_sub(1), threshold)
    } else {
        (i32::MIN, balance)
    };
    let mut occupant = placed_kind;
    let mut side = moving.color.opposite();

    let mut attackers = see_attackers(target, occupied, &by_kind, &by_color);
    let queens = by_kind[PieceKind::Queen.index()];
    let orthogonal = by_kind[PieceKind::Rook.index()] | queens;
    let diagonal = by_kind[PieceKind::Bishop.index()] | queens;
    loop {
        #[cfg(janus_search_stats)]
        search_stats::record_exchange(u64::from(attackers.count_ones()));
        let side_attackers = attackers & by_color[side.index()];
        let Some((attacker_square, attacker_kind)) = see_least_valuable(side_attackers, &by_kind)
        else {
            return if side == moving.color { lower } else { upper };
        };
        let mut gain = see_value::<EVALUATOR_UNITS>(occupant);
        let promoted = attacker_kind == PieceKind::Pawn
            && ((side == Color::White && target.row() == 0)
                || (side == Color::Black && target.row() == 7));
        occupant = if promoted {
            gain += see_value::<EVALUATOR_UNITS>(PieceKind::Queen)
                - see_value::<EVALUATOR_UNITS>(PieceKind::Pawn);
            PieceKind::Queen
        } else {
            attacker_kind
        };
        if side == moving.color {
            balance += gain;
            // The opponent could stop here, so the mover can do no
            // better than its earlier stopping score if this fails low.
            if balance <= lower {
                return lower;
            }
            upper = upper.min(balance);
        } else {
            balance -= gain;
            if balance >= upper {
                return upper;
            }
            lower = lower.max(balance);
        }
        // Removing the attacker cannot block any line. Only the ray
        // through its origin can reveal more sliders. A knight's origin
        // is on neither a straight nor a diagonal ray from the target.
        occupied &= !(1_u64 << attacker_square);
        if attacker_kind != PieceKind::Knight {
            let index = target.index();
            if attacker_square / 8 == index / 8 || attacker_square % 8 == index % 8 {
                attackers |=
                    janus_core::sliding_attacks::rook_attacks(target, occupied) & orthogonal;
            } else {
                attackers |=
                    janus_core::sliding_attacks::bishop_attacks(target, occupied) & diagonal;
            }
        }
        attackers &= occupied;
        #[cfg(test)]
        assert_eq!(
            attackers,
            see_attackers(target, occupied, &by_kind, &by_color)
        );
        side = side.opposite();
    }
}

/// The first recapture can promote. The new queen still costs a pawn
/// net of the promotion gain when the other side takes it back.
#[test]
fn pawn_reply_proves_a_loss_but_probcut_recovers_the_exact_score(
) -> Result<(), janus_core::CoreError> {
    let position = Position::from_fen("7k/8/8/8/8/8/2pQ4/K2rR3 w - - 0 1")?;
    let capture = position.parse_uci_move("d2d1")?;
    let exchange = CaptureExchange::classify(&position, capture);
    assert_eq!(exchange, CaptureExchange::LOSING);
    assert_eq!(exchange.score(&position, capture), -300);
    Ok(())
}

/// The compact cache preserves the full range of conventional exchanges.
/// Verify sign and full-score recovery across both reserved values too.
#[test]
fn cached_exchange_preserves_scores_and_recomputes_uncached_values(
) -> Result<(), janus_core::CoreError> {
    let position = Position::from_fen("k7/8/2p5/3p4/4Q3/8/8/4K3 w - - 0 1")?;
    let mv = position.parse_uci_move("e4d5")?;
    let actual = static_exchange_eval::<false>(&position, mv);
    assert!(actual < 0);
    for score in -20_800..=20_800 {
        let cached = CaptureExchange::evaluated(score);
        assert_eq!(cached.loses_material(), score < 0);
        assert_eq!(cached.score(&position, mv), score);
    }
    for score in [i32::MIN, -32_768, 32_766, 32_767, i32::MAX] {
        let cached = CaptureExchange::evaluated(score);
        assert_eq!(cached.loses_material(), score < 0);
        assert_eq!(cached.score(&position, mv), actual);
    }
    assert!(CaptureExchange::UNSCORED.is_losing(&position, mv));
    assert!(!CaptureExchange::NON_LOSING.is_losing(&position, mv));
    assert_eq!(CaptureExchange::UNSCORED.score(&position, mv), actual);
    assert_eq!(CaptureExchange::NON_LOSING.score(&position, mv), actual);
    Ok(())
}
