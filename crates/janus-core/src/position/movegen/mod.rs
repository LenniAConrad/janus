//! Shared safe-Rust move generation translated from the frozen CRTK CPU core.
//!
//! This module owns Janus's sole production pseudo/legal generator, attack
//! queries, pin classification, and reusable move scratch. CRTK's bitboard
//! masks, deterministic lookup tables, and legality control flow are adapted to
//! Janus's typed state and pre-existing observable move order.

// Bit scans and magic indices are bounded by the board and table widths.
#![allow(clippy::cast_possible_truncation)]

mod sliding;

use super::{
    CastlingRight, Position, BISHOP_DIRECTIONS, KING_OFFSETS, KNIGHT_OFFSETS, QUEEN_DIRECTIONS,
    ROOK_DIRECTIONS,
};
use crate::{Color, Move, Piece, PieceKind, Square};
pub(crate) use sliding::{bishop_attacks, rook_attacks};

/// Used for sizing the fixed per-ply move scratch, a capacity inherited from
/// CRTK's default that no reachable chess position exceeds.
const MAX_MOVES: usize = 256;
/// Used for initializing safe fixed-capacity move arrays with a placeholder
/// value that never escapes the buffer's logical length.
const EMPTY_MOVE: Move = Move::new(Square::A8, Square::A8, None);
/// Used for masking every square on file A in Janus/CRTK index order.
const FILE_A: u64 = 0x0101_0101_0101_0101;
/// Used for masking every square on file H in Janus/CRTK index order.
const FILE_H: u64 = 0x8080_8080_8080_8080;
/// Used for masking every square on rank eight.
const RANK_8: u64 = 0x0000_0000_0000_00ff;
/// Used for masking every square on rank six.
const RANK_6: u64 = 0x0000_0000_00ff_0000;
/// Used for masking every square on rank three.
const RANK_3: u64 = 0x0000_ff00_0000_0000;
/// Used for masking every square on rank one.
const RANK_1: u64 = 0xff00_0000_0000_0000;
/// Used for indicating whether numeric square indices increase from source to
/// target on each [`QUEEN_DIRECTIONS`] ray, selecting the bit-scan direction
/// that emits slider targets in stable near-to-far order.
const SLIDER_RAY_ASCENDING: [bool; 8] = [false, true, false, true, false, true, false, true];

/// Used for storing the non-slider attack tables and empty-board line guards
/// shared by every position, built at compile time.
///
/// The tables have no runtime input, so evaluating [`AttackTables::new`] in
/// the compiler yields exactly the tables the former lazy initializer built.
/// A lookup is then a plain static read with no readiness check, and the
/// callers carry no cold initializer call.
static ATTACKS: AttackTables = AttackTables::new();

/// Reusable bounded move storage for one generation ply.
///
/// Valid moves occupy `moves[..len]`. Chess positions cannot reach the
/// translated 256-move bound; an invariant failure panics safely instead of
/// writing beyond the array.
#[derive(Clone)]
pub(crate) struct MoveBuffer {
    /// Used for storing encoded moves, with unused slots holding
    /// [`EMPTY_MOVE`].
    moves: [Move; MAX_MOVES],
    /// Used for tracking the number of initialized logical entries.
    len: usize,
}

impl Default for MoveBuffer {
    /// Used for creating an empty buffer without heap allocation.
    ///
    /// # Returns
    ///
    /// Buffer with every slot holding [`EMPTY_MOVE`] and a logical length of
    /// zero.
    fn default() -> Self {
        Self {
            moves: [EMPTY_MOVE; MAX_MOVES],
            len: 0,
        }
    }
}

impl MoveBuffer {
    /// Used for removing all logical entries while retaining the fixed
    /// backing storage.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    /// Used for appending one generated move within the proven
    /// chess-position bound.
    ///
    /// # Arguments
    ///
    /// * `mv` - encoded move to append after the current logical entries
    ///
    /// # Panics
    ///
    /// Panics when the buffer already holds [`MAX_MOVES`] entries, which no
    /// reachable chess position produces.
    #[inline]
    fn push(&mut self, mv: Move) {
        assert!(self.len < MAX_MOVES, "move buffer capacity exceeded");
        self.moves[self.len] = mv;
        self.len += 1;
    }

    /// Used for retrieving the initialized move slice in deterministic
    /// generation order.
    ///
    /// # Returns
    ///
    /// Slice covering exactly the logical entries `moves[..len]`.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    /// Used for copying the initialized moves into the stable public vector
    /// representation.
    ///
    /// # Returns
    ///
    /// Newly allocated vector holding the logical entries in buffer order.
    fn to_vec(&self) -> Vec<Move> {
        self.as_slice().to_vec()
    }
}

/// Destination deltas in Janus offset order for each of the 256 possible
/// subsets of a leaper's eight jumps. The board-edge and occupancy masks
/// have already removed unreachable squares before this lookup.
struct JumpOrder {
    /// Packs the eight possible target bits into the top byte of a product.
    multiplier: u64,
    /// One nonzero byte per jump, first jump in the low byte.
    lists: [u64; 256],
}

impl JumpOrder {
    /// Decode only reachable jumps. Byte addition reverses the relative
    /// displacement stored by `new`, including for negative offsets.
    #[inline]
    fn emit(&self, from: Square, targets: u64, mut push: impl FnMut(Move)) {
        let mut jumps = self.lists[self.index(from.index(), targets)];
        while jumps != 0 {
            let to = from.index().wrapping_add(jumps as u8);
            push(Move::new(from, square(to), None));
            jumps >>= 8;
        }
    }

    /// Rotate the source to bit seven so each relative jump has a fixed
    /// bit position even when the rotation crosses bit 63.
    #[inline]
    const fn index(&self, from: u8, targets: u64) -> usize {
        let relative = targets.rotate_left(7_u32.wrapping_sub(from as u32));
        (relative.wrapping_mul(self.multiplier) >> 56) as usize
    }

    /// Build every subset at d5, where all eight destinations exist.
    /// The collision check verifies the multiplier at compile time.
    const fn new(offsets: &[(i8, i8); 8], multiplier: u64) -> Self {
        const FROM: u8 = 27;
        let mut order = Self {
            multiplier,
            lists: [0; 256],
        };
        let mut subset = 1;
        while subset < 256 {
            let mut targets = 0;
            let mut list = 0;
            let mut i = offsets.len();
            while i > 0 {
                i -= 1;
                if subset & (1 << i) != 0 {
                    let (file, row) = offsets[i];
                    let Some(to) = Square::offset_index(FROM, file, row) else {
                        panic!("all central jumps must fit");
                    };
                    targets |= 1_u64 << to;
                    list = (list << 8) | to.wrapping_sub(FROM) as u64;
                }
            }
            let index = order.index(FROM, targets);
            assert!(index != 0 && order.lists[index] == 0);
            order.lists[index] = list;
            subset += 1;
        }
        order
    }
}

/// The shifts at bits 2, 38, 44 and 58 gather the knight targets into
/// the top byte. The constructor checks all 256 indices for uniqueness.
static KNIGHT_ORDER: JumpOrder = JumpOrder::new(&KNIGHT_OFFSETS, 0x0400_1040_0000_0004);
/// The king's adjacent squares use shifts at bits 0, 42, 53 and 60.
static KING_ORDER: JumpOrder = JumpOrder::new(&KING_OFFSETS, 0x1020_0400_0000_0001);

/// Precomputed pawn and leaper attacks and empty-board slider lines.
///
/// Every table is indexed by the 0..64 square index. The empty-board line
/// masks guard slider lookups and pin scans so magic-table queries only run
/// when a relevant slider actually shares a line with the origin.
struct AttackTables {
    /// Used for looking up knight attacks indexed by origin square.
    knights: [u64; 64],
    /// Used for looking up king attacks indexed by origin square.
    kings: [u64; 64],
    /// Used for looking up pawn attacks indexed first by color and then by
    /// origin square.
    pawns: [[u64; 64]; 2],
    /// Used for guarding rook-slider lookups with empty-board rook lines,
    /// avoiding unnecessary magic-table queries.
    rook_lines: [u64; 64],
    /// Used for guarding bishop-slider lookups with empty-board bishop lines,
    /// avoiding unnecessary magic-table queries.
    bishop_lines: [u64; 64],
    /// Used for emitting slider targets from empty-board rays kept in exact
    /// [`QUEEN_DIRECTIONS`] order for stable emission.
    slider_rays: [[u64; 8]; 64],
}

impl AttackTables {
    /// Used for building the direct translation of CRTK's static
    /// attack-table initializer.
    ///
    /// For each square this fills the knight, king, and per-color pawn jump
    /// masks, the combined empty-board rook and bishop lines, and one
    /// empty-board ray per [`QUEEN_DIRECTIONS`] entry.
    ///
    /// # Returns
    ///
    /// Fully populated table set for all 64 squares.
    const fn new() -> Self {
        let mut tables = Self {
            knights: [0; 64],
            kings: [0; 64],
            pawns: [[0; 64]; 2],
            rook_lines: [0; 64],
            bishop_lines: [0; 64],
            slider_rays: [[0; 8]; 64],
        };
        let mut square = 0_u8;
        while square < 64 {
            let index = square as usize;
            tables.knights[index] = jump_attacks(square, &KNIGHT_OFFSETS);
            tables.kings[index] = jump_attacks(square, &KING_OFFSETS);
            tables.pawns[Color::White.index()][index] = pawn_attacks(square, Color::White);
            tables.pawns[Color::Black.index()][index] = pawn_attacks(square, Color::Black);
            tables.rook_lines[index] = ray_mask(square, 1, 0)
                | ray_mask(square, -1, 0)
                | ray_mask(square, 0, 1)
                | ray_mask(square, 0, -1);
            tables.bishop_lines[index] = ray_mask(square, 1, 1)
                | ray_mask(square, 1, -1)
                | ray_mask(square, -1, 1)
                | ray_mask(square, -1, -1);
            let mut direction = 0;
            while direction < QUEEN_DIRECTIONS.len() {
                let (file_delta, row_delta) = QUEEN_DIRECTIONS[direction];
                tables.slider_rays[index][direction] = ray_mask(square, file_delta, row_delta);
                direction += 1;
            }
            square += 1;
        }
        tables
    }
}

/// Used for retrieving the shared non-slider attack tables.
///
/// # Returns
///
/// Reference to the process-wide [`AttackTables`] static.
#[inline]
fn attacks() -> &'static AttackTables {
    &ATTACKS
}

/// The adjacent squares a king attacks from `square`, regardless of occupancy.
#[must_use]
#[inline]
pub fn king_attacks(square: Square) -> u64 {
    attacks().kings[square.index() as usize]
}

/// Squares a knight attacks from `square`. A knight can also reach the
/// square from each of these origins.
#[must_use]
#[inline]
pub fn knight_attacks(square: Square) -> u64 {
    attacks().knights[square.index() as usize]
}

/// Squares from which a pawn of `color` attacks `target`. Reversing the
/// capture direction is equivalent to changing the pawn's colour.
#[must_use]
#[inline]
pub fn pawn_origins(target: Square, color: Color) -> u64 {
    attacks().pawns[color.opposite().index()][target.index() as usize]
}

/// Used for building all pawn attacks for a bitboard of one color's pawns.
///
/// Shifts the whole pawn set at once, masking the a- and h-files so captures
/// never wrap around the board edge.
///
/// # Arguments
///
/// * `color` - color owning the pawns, defining the attack direction
/// * `pawns` - bitboard of the color's pawns
///
/// # Returns
///
/// Bitboard of every square the pawns attack.
#[must_use]
#[inline]
pub const fn pawn_attack_mask(color: Color, pawns: u64) -> u64 {
    match color {
        Color::White => ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7),
        Color::Black => ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9),
    }
}

/// Used for producing the translated pseudo-legal sequence in pre-entry Janus
/// order.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
///
/// # Returns
///
/// Vector of movement-correct moves without any legality filtering.
pub(crate) fn pseudo_legal_moves(position: &Position) -> Vec<Move> {
    let mut moves = MoveBuffer::default();
    generate_pseudo_legal_moves(position, &mut moves);
    moves.to_vec()
}

/// Used for producing the translated tactical pseudo-legal subsequence in
/// Janus order.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
///
/// # Returns
///
/// Vector of pseudo-legal captures, en passant, and promotions only.
#[cfg(test)]
pub(crate) fn pseudo_legal_tactical_moves(position: &Position) -> Vec<Move> {
    let mut moves = MoveBuffer::default();
    generate_pseudo_legal_tacticals(position, &mut moves);
    moves.to_vec()
}

/// Selects stable subsequences of the ordered generator.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MoveSet {
    /// All moves, including castles.
    All,
    /// Captures, en passant, and all promotions.
    Tactical,
    /// Non-captures excluding promotions, including castles.
    Quiet,
}

/// Fills the caller's vector directly, retaining its allocation.
fn legal_moves_into(info: &mut CheckInfo<'_>, out: &mut Vec<Move>, moves: MoveSet) {
    out.clear();
    let mut emitter = LegalEmitter {
        legality: info.legality(),
        push: |mv| out.push(mv),
    };
    generate_ordered_moves(info.position, moves, &mut emitter);
}

/// Used for producing every legal move as a freshly allocated vector.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
///
/// # Returns
///
/// The complete ordered legal move list.
pub(crate) fn legal_moves(position: &Position) -> Vec<Move> {
    let mut legal = MoveBuffer::default();
    generate_legal_moves(position, &mut legal);
    legal.to_vec()
}

/// Used for producing legal captures and promotions while leaving the input
/// position unchanged.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
///
/// # Returns
///
/// Vector of legal tactical moves in stable Janus order.
pub(crate) fn legal_tactical_moves(position: &Position) -> Vec<Move> {
    let mut legal = Vec::new();
    position.check_info().legal_tactical_moves_into(&mut legal);
    legal
}

/// Used for filling caller-owned scratch directly with legal moves in stable
/// Janus order.
///
/// The buffer is cleared before generation so it can be reused across plies.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
/// * `legal` - reusable output buffer receiving the legal moves
pub(crate) fn generate_legal_moves(position: &Position, legal: &mut MoveBuffer) {
    legal.clear();
    let mut emitter = LegalEmitter {
        legality: MoveLegality::new(position),
        push: |mv| legal.push(mv),
    };
    generate_ordered_moves(position, MoveSet::All, &mut emitter);
}

/// Used for counting legal moves without materializing the full move list.
///
/// In the common case — a present unchecked king, no absolutely pinned
/// friendly piece, and no usable en-passant target — every movement-correct
/// pawn, knight, and slider move is legal, so those families are counted by
/// popcounting exactly the target masks the ordered walk would emit, with
/// promotions expanded arithmetically. Only king moves and castles pass
/// through the shared legality constraints individually, using `scratch` for
/// their emission. Any other case falls back to exact full generation into
/// `scratch`, so the returned count always equals the length of
/// [`generate_legal_moves`] output.
///
/// # Arguments
///
/// * `position` - position whose side to move is counted for
/// * `scratch` - reusable buffer receiving king/castle or fallback emission
///
/// # Returns
///
/// Number of fully legal moves for the side to move.
pub(crate) fn count_legal_moves(position: &Position, scratch: &mut MoveBuffer) -> usize {
    count_legal_moves_with(MoveLegality::new(position), scratch)
}

/// Counts using already prepared geometry, including the existence fallback.
fn count_legal_moves_with(legality: MoveLegality<'_>, scratch: &mut MoveBuffer) -> usize {
    let position = legality.position;
    let color = position.side_to_move;
    let common_case = legality.constraints.bulk_count_is_safe(position);
    scratch.clear();
    let mut emitter = LegalEmitter {
        legality,
        push: |mv| scratch.push(mv),
    };
    if !common_case {
        generate_ordered_moves(position, MoveSet::All, &mut emitter);
        return scratch.as_slice().len();
    }

    let bulk = count_pawn_moves(position, color) + count_piece_moves(position, color);
    generate_jumps(
        position,
        color,
        PieceKind::King,
        &mut emitter,
        piece_targets(position, color, MoveSet::All),
    );
    generate_castles(position, color, &mut emitter);
    bulk + scratch.as_slice().len()
}

/// Used for deciding only whether the side to move has any legal move.
///
/// Callers that ask this question are testing for mate or stalemate, and the
/// answer is overwhelmingly `true`, so the cost that matters is the cost of
/// the affirmative case. In the same common case [`count_legal_moves_with`]
/// identifies — a present unchecked king, no absolutely pinned friendly
/// piece, and no usable en-passant target — every movement-correct pawn,
/// knight, and slider move is legal, so a non-zero bulk popcount already
/// proves existence without emitting a move. Otherwise, try nearby king
/// moves one at a time before falling back to an exact count. This often
/// resolves checks and lone-king endings on the first safe square.
///
/// The result is identical to `!legal_moves(position).is_empty()` by
/// construction, since the fallback is [`count_legal_moves_with`], whose count is
/// pinned to the generated list length by the perft cross-checks.
///
/// # Arguments
///
/// * `position` - position whose side to move is queried
/// * `constraints` - its prepared legality constraints
///
/// # Returns
///
/// `true` when at least one fully legal move exists.
fn has_legal_move(position: &Position, constraints: LegalConstraints) -> bool {
    let color = position.side_to_move;
    // Both operands are non-negative popcount sums, so `a + b > 0` is exactly
    // `a > 0 || b > 0` -- but `||` stops at the first non-zero instead of
    // always paying for both. Pawns answer first because they do so most
    // often. Exact counting still backs the uncommon cases, and the sum
    // at the other call site is left alone: there the value IS the count.
    if constraints.bulk_count_is_safe(position)
        && (count_pawn_moves(position, color) > 0 || count_piece_moves(position, color) > 0)
    {
        return true;
    }
    let legality = MoveLegality::with_constraints(position, constraints);
    let king = constraints.king;
    let destinations = king_attacks(king) & piece_targets(position, color, MoveSet::All);
    for to in Square::in_bitboard(destinations) {
        if legality.move_is_legal(PieceKind::King, Move::new(king, to, None)) {
            return true;
        }
    }
    count_legal_moves_with(legality, &mut MoveBuffer::default()) > 0
}

/// Used for computing the geometric attacks produced by the piece occupying
/// `square`.
///
/// Pawn, knight, and king attacks come from the precomputed tables; sliders
/// consult the magic tables under the current full-board occupancy.
///
/// # Arguments
///
/// * `position` - position supplying the occupant and occupancy
/// * `square` - origin square to query
///
/// # Returns
///
/// Attack bitboard of the occupying piece, or `0` for an empty square.
pub(crate) fn attacks_from(position: &Position, square: Square) -> u64 {
    let Some(piece) = position.piece_at(square) else {
        return 0;
    };
    attacks_for_piece(position, square, piece)
}

/// Used for computing geometric attacks when the caller already knows the
/// piece occupying `square`.
///
/// The supplied piece must match the position's occupant. Keeping that
/// invariant at typed-bitboard callers avoids a redundant mailbox lookup while
/// preserving the same attack tables and occupancy-sensitive slider geometry
/// as [`attacks_from`]. Debug builds verify the caller contract.
///
/// # Arguments
///
/// * `position` - position supplying the matching occupant and occupancy
/// * `square` - occupied origin square to query
/// * `piece` - piece known to occupy `square`
///
/// # Returns
///
/// Attack bitboard of `piece` under the position's current occupancy.
#[inline]
pub(crate) fn attacks_for_piece(position: &Position, square: Square, piece: Piece) -> u64 {
    debug_assert_eq!(position.piece_at(square), Some(piece));
    let index = square.index() as usize;
    match piece.kind {
        PieceKind::Pawn => attacks().pawns[piece.color.index()][index],
        PieceKind::Knight => knight_attacks(square),
        PieceKind::Bishop => bishop_attacks(square.index(), position.occupancy()),
        PieceKind::Rook => rook_attacks(square.index(), position.occupancy()),
        PieceKind::Queen => {
            bishop_attacks(square.index(), position.occupancy())
                | rook_attacks(square.index(), position.occupancy())
        }
        PieceKind::King => king_attacks(square),
    }
}

/// Used for testing whether `square` is attacked by `by` in the current
/// occupancy.
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards and occupancy
/// * `square` - square under test
/// * `by` - attacking color
///
/// # Returns
///
/// `true` when at least one piece of `by` attacks `square`.
pub(crate) fn is_square_attacked(position: &Position, square: Square, by: Color) -> bool {
    is_square_attacked_with(position, square, by, position.occupancy(), 0)
}

/// Used for testing whether `color`'s cached king square is attacked.
///
/// # Arguments
///
/// * `position` - position supplying the cached king square
/// * `color` - side whose king is tested
///
/// # Returns
///
/// `true` when the king's square is attacked by the opponent.
pub(crate) fn is_king_attacked(position: &Position, color: Color) -> bool {
    is_square_attacked(position, position.king_square(color), color.opposite())
}

/// Used for finding the `color` pawns that attack `target` geometrically.
///
/// # Arguments
///
/// * `position` - position supplying the pawn bitboard
/// * `target` - attacked square
/// * `color` - color of the attacking pawns
///
/// # Returns
///
/// Bitboard of `color` pawns whose attack masks include `target`.
fn pawn_attackers(position: &Position, target: Square, color: Color) -> u64 {
    pawn_origins(target, color) & position.piece_bitboard(Piece::new(color, PieceKind::Pawn))
}

/// Sink receiving movement-correct moves from the one stable ordered walk.
///
/// Implementations decide whether an emitted move is stored unfiltered
/// (pseudo-legal) or passed through the shared legality constraints first.
trait MoveEmitter {
    /// Used for observing one move together with its moving piece family.
    ///
    /// # Arguments
    ///
    /// * `kind` - piece family performing the move
    /// * `mv` - encoded movement-correct move
    fn emit(&mut self, kind: PieceKind, mv: Move);

    /// Emits one slider's reachable destinations in the stable ray order.
    fn emit_sliders(&mut self, kind: PieceKind, from: Square, targets: u64);
}

/// Unfiltered sink backing the public pseudo-legal contracts.
struct PseudoEmitter<'a> {
    /// Used for storing emitted moves in caller-owned fixed-capacity output.
    moves: &'a mut MoveBuffer,
}

impl MoveEmitter for PseudoEmitter<'_> {
    /// Used for appending one movement-correct move without a legality
    /// constraint.
    ///
    /// # Arguments
    ///
    /// * `_kind` - moving piece family, unused by the pseudo-legal sink
    /// * `mv` - encoded move appended to the output buffer
    #[inline]
    fn emit(&mut self, _kind: PieceKind, mv: Move) {
        self.moves.push(mv);
    }

    #[inline]
    fn emit_sliders(&mut self, kind: PieceKind, from: Square, targets: u64) {
        emit_slider_targets(kind, from, targets, |mv| self.moves.push(mv));
    }
}

/// Side-to-move check information shared by legal move queries at a node.
///
/// The immutable position borrow prevents reuse after a board change. Pin
/// and evasion masks are prepared on the first legal move query, so a search
/// that exits after checking the king pays only for the checker mask.
pub struct CheckInfo<'a> {
    /// Board held immutable for the lifetime of the view.
    position: &'a Position,
    /// Enemy pieces attacking the side-to-move king.
    checkers: u64,
    /// Non-king legality masks, populated only on a move query.
    constraints: Option<LegalConstraints>,
}

impl<'a> CheckInfo<'a> {
    /// Starts a view of the unchanged position with its checker mask.
    pub(super) fn new(position: &'a Position) -> Self {
        Self {
            position,
            checkers: position.side_to_move_checkers(),
            constraints: None,
        }
    }

    /// Returns the bitboard of pieces checking the side to move.
    #[must_use]
    pub const fn checkers(&self) -> u64 {
        self.checkers
    }

    /// Returns whether the side to move is in check.
    #[must_use]
    pub const fn in_check(&self) -> bool {
        self.checkers != 0
    }

    /// Clears and refills `out` with [`Position::legal_moves`] in order.
    pub fn legal_moves_into(&mut self, out: &mut Vec<Move>) {
        legal_moves_into(self, out, MoveSet::All);
    }

    /// Clears and refills `out` with [`Position::legal_tactical_moves`] in order.
    pub fn legal_tactical_moves_into(&mut self, out: &mut Vec<Move>) {
        legal_moves_into(self, out, MoveSet::Tactical);
    }

    /// Clears and refills `out` with [`Position::legal_quiet_moves_into`] output.
    pub fn legal_quiet_moves_into(&mut self, out: &mut Vec<Move>) {
        legal_moves_into(self, out, MoveSet::Quiet);
    }

    /// Returns whether the side to move has any fully legal move.
    #[must_use]
    pub fn has_legal_move(&mut self) -> bool {
        // A single push only vacates its source. Use exact pins after
        // move generation, or conservatively exclude every slider line
        // through the king when no pins have been computed yet.
        if !self.in_check() {
            let color = self.position.side_to_move;
            let excluded = if let Some(constraints) = self.constraints {
                constraints.pinned
            } else {
                let king = self.position.king_square(color).index() as usize;
                attacks().rook_lines[king] | attacks().bishop_lines[king]
            };
            let pawns = self
                .position
                .piece_bitboard(Piece::new(color, PieceKind::Pawn))
                & !excluded;
            let pushes = match color {
                Color::White => pawns >> 8,
                Color::Black => pawns << 8,
            };
            if pushes & !self.position.occupancy() != 0 {
                return true;
            }
        }
        has_legal_move(self.position, self.constraints())
    }

    /// Reuses the node's cached king, pin and evasion information.
    fn legality(&mut self) -> MoveLegality<'a> {
        MoveLegality::with_constraints(self.position, self.constraints())
    }

    /// Prepares the masks only when a move query first needs them.
    fn constraints(&mut self) -> LegalConstraints {
        let position = self.position;
        let checkers = self.checkers;
        *self
            .constraints
            .get_or_insert_with(|| LegalConstraints::new(position, checkers))
    }
}

/// Immutable geometry shared by every move in one direct legal generation.
#[derive(Clone, Copy)]
struct LegalConstraints {
    /// Used for anchoring absolute-pin rays at the friendly king.
    king: Square,
    /// Evasion destinations for non-kings. All bits set means no check,
    /// a capture-or-block mask means single check, and zero means double check.
    non_king_targets: u64,
    /// Used for marking friendly sources whose departure can uncover an
    /// enemy slider.
    pinned: u64,
}

impl LegalConstraints {
    /// Derives evasion and pin geometry from the side-to-move checker mask.
    ///
    /// With one checker the non-king targets shrink to that
    /// checker's capture-or-block squares; with two or more checkers they
    /// become empty so only king moves survive.
    ///
    /// # Arguments
    ///
    /// * `position` - position supplying attack and pin state
    /// * `checkers` - pieces found attacking the side-to-move king
    ///
    /// # Returns
    ///
    /// Constraint set valid for every move of one generation pass.
    fn new(position: &Position, checkers: u64) -> Self {
        #[cfg(test)]
        existence_tests::CONSTRAINT_BUILDS.set(existence_tests::CONSTRAINT_BUILDS.get() + 1);
        let color = position.side_to_move;
        let king = position.king_square(color);
        let non_king_targets = match checkers.count_ones() {
            0 => u64::MAX,
            // A pawn or king checker is adjacent and a knight is unaligned,
            // so only a slider can have any blocking squares.
            1 => checkers | BETWEEN[king.index() as usize][checkers.trailing_zeros() as usize],
            _ => 0,
        };
        Self {
            king,
            non_king_targets,
            pinned: pinned_pieces(position, color),
        }
    }

    /// Bulk popcounts are legal only when no non-king move needs a check,
    /// pin, or en-passant test.
    fn bulk_count_is_safe(self, position: &Position) -> bool {
        self.non_king_targets == u64::MAX
            && self.pinned == 0
            && en_passant_mask(position, position.side_to_move) == 0
    }
}

/// Retains a geometrically valid double-push target if any capture leaves
/// the capturing side's king safe.
pub(super) fn legal_en_passant(
    position: &Position,
    color: Color,
    target: Option<Square>,
) -> Option<Square> {
    en_passant_targets(position, color, target).1
}

/// Return the double-push history hint and the legal capture target, in
/// that order. A pinned pawn can supply the hint even when no capture is
/// legal. Check every candidate until one leaves the king safe.
pub(super) fn en_passant_targets(
    position: &Position,
    color: Color,
    target: Option<Square>,
) -> (Option<Square>, Option<Square>) {
    let Some(target) = target else {
        return (None, None);
    };
    let mut pawns = pawn_attackers(position, target, color);
    if pawns == 0 {
        return (None, None);
    }
    while pawns != 0 {
        let from = square(pawns.trailing_zeros() as u8);
        if en_passant_is_safe(position, color, from, target) {
            return (Some(target), Some(target));
        }
        pawns &= pawns - 1;
    }
    (Some(target), None)
}

/// The capturing pawn leaves its rank, the passed pawn disappears from
/// that same rank, and the destination can block a checking line. Exclude
/// the passed pawn from the attack masks as well as from occupancy.
fn en_passant_is_safe(position: &Position, color: Color, from: Square, target: Square) -> bool {
    let captured = square(from.row() * 8 + target.file()).bit();
    let occupied = (position.occupancy() & !(from.bit() | captured)) | target.bit();
    !is_square_attacked_with(
        position,
        position.king_square(color),
        color.opposite(),
        occupied,
        captured,
    )
}

/// Validates one or more movement-correct candidates from the same position.
struct MoveLegality<'a> {
    /// Used for reading rules and attack state from the unchanged root
    /// position.
    position: &'a Position,
    /// Used for identifying the side whose moves are being generated.
    color: Color,
    /// Used for applying the generation-wide legality geometry.
    constraints: LegalConstraints,
}

impl<'a> MoveLegality<'a> {
    /// Derives the immutable constraints once for the position's side to move.
    fn new(position: &'a Position) -> Self {
        CheckInfo::new(position).legality()
    }

    /// Reuses known geometry for another query of the same board.
    fn with_constraints(position: &'a Position, constraints: LegalConstraints) -> Self {
        Self {
            position,
            color: position.side_to_move,
            constraints,
        }
    }

    /// Used for testing a non-castling king destination under its final
    /// occupancy.
    ///
    /// Removes the king from its source square, adds it to the destination,
    /// and excludes any captured piece from the attacker set so sliders see
    /// through neither stale square.
    ///
    /// # Arguments
    ///
    /// * `mv` - candidate king move
    ///
    /// # Returns
    ///
    /// `true` when the destination is not attacked under the adjusted
    /// occupancy.
    fn king_destination_is_safe(&self, mv: Move) -> bool {
        let captured = self.position.color_occupancy(self.color.opposite()) & mv.to().bit();
        let occupancy = (self.position.occupancy() & !mv.from().bit()) | mv.to().bit();
        !is_square_attacked_with(
            self.position,
            mv.to(),
            self.color.opposite(),
            occupancy,
            captured,
        )
    }

    /// Tests the king's source, transit and destination for a path-clear castle.
    ///
    /// # Arguments
    ///
    /// * `right` - the castle whose king and rook paths have been cleared
    fn castle_is_safe(&self, right: CastlingRight) -> bool {
        if self.constraints.non_king_targets != u64::MAX {
            return false;
        }
        let Some((king_to, final_occupancy)) =
            self.position.castle_destination_and_occupancy(right)
        else {
            return false;
        };
        let king_from = self.constraints.king;
        let enemy = self.color.opposite();
        let transit_occupancy = self.position.occupancy() & !king_from.bit();
        let first_file = king_from.file().min(king_to.file()) + 1;
        let end_file = king_from.file().max(king_to.file());
        for file in first_file..end_file {
            let transit = square(king_from.row() * 8 + file);
            // The rook stays on its source during transit. If the king crosses
            // that square in Chess960, it takes over the same occupancy bit.
            // Both participants are friendly, so the attacker sets stay intact.
            if is_square_attacked_with(
                self.position,
                transit,
                enemy,
                transit_occupancy | transit.bit(),
                0,
            ) {
                return false;
            }
        }
        !is_square_attacked_with(self.position, king_to, enemy, final_occupancy, 0)
    }

    /// Used for applying the direct ordinary constraints or the exact
    /// special-move boundary.
    ///
    /// Castling uses the cached source check and probes attacks across the
    /// king's transit and final squares under the corresponding occupancies.
    /// Other king moves use the adjusted-occupancy destination test. En passant
    /// uses the occupancy after both pawns leave their squares. Remaining moves must land inside the evasion
    /// targets and, when pinned, stay on their king ray.
    ///
    /// # Arguments
    ///
    /// * `moving_kind` - piece family performing the move
    /// * `mv` - candidate movement-correct move
    ///
    /// # Returns
    ///
    /// `true` when the move is fully legal for the side to move.
    fn move_is_legal(&self, moving_kind: PieceKind, mv: Move) -> bool {
        if moving_kind == PieceKind::King {
            let king_piece = Piece::new(self.color, PieceKind::King);
            if let Some(right) = self.position.castle_right_for_move(king_piece, mv.to()) {
                return self.castle_is_safe(right);
            }
            return self.king_destination_is_safe(mv);
        }

        if moving_kind == PieceKind::Pawn
            && self
                .position
                .is_en_passant_move(Piece::new(self.color, PieceKind::Pawn), mv)
        {
            return en_passant_is_safe(self.position, self.color, mv.from(), mv.to());
        }

        if self.constraints.non_king_targets & mv.to().bit() == 0 {
            return false;
        }
        if self.constraints.pinned & mv.from().bit() != 0 {
            let king_square = self.constraints.king;
            if !same_king_ray(king_square, mv.from(), mv.to()) {
                return false;
            }
        }
        true
    }
}

/// Sends legal moves straight to caller-owned storage, preserving order.
struct LegalEmitter<'a, Push> {
    legality: MoveLegality<'a>,
    push: Push,
}

impl<Push: FnMut(Move)> MoveEmitter for LegalEmitter<'_, Push> {
    /// Used for appending one move only when the direct shared constraints
    /// accept it.
    ///
    /// # Arguments
    ///
    /// * `kind` - piece family performing the move
    /// * `mv` - encoded movement-correct candidate move
    #[inline]
    fn emit(&mut self, kind: PieceKind, mv: Move) {
        if self.legality.move_is_legal(kind, mv) {
            (self.push)(mv);
        }
    }

    #[inline]
    fn emit_sliders(&mut self, kind: PieceKind, from: Square, targets: u64) {
        let constraints = self.legality.constraints;
        let mut targets = targets & constraints.non_king_targets;
        if constraints.pinned & from.bit() != 0 {
            // A pinned slider can only move along the ray through its origin.
            let king_rays = &attacks().slider_rays[constraints.king.index() as usize];
            let pin_ray = king_rays
                .iter()
                .copied()
                .find(|ray| ray & from.bit() != 0)
                .unwrap_or(0);
            targets &= pin_ray;
        }
        emit_slider_targets(kind, from, targets, &mut self.push);
    }
}

/// Checks an internally encoded candidate without walking any piece list.
pub(super) fn is_legal(position: &Position, mv: Move) -> bool {
    let Some(moving) = position.piece_at(mv.from()) else {
        return false;
    };
    let color = position.side_to_move;
    if moving.color != color {
        return false;
    }

    let to = mv.to().bit();
    let movement_matches = if moving.kind == PieceKind::Pawn {
        let targets = pawn_target_masks(position, color, mv.from().bit());
        let promotes = to & (RANK_8 | RANK_1) != 0;
        mv.promotion().is_some() == promotes
            && to & (targets.single | targets.double | targets.left | targets.right) != 0
    } else if mv.promotion().is_some() {
        false
    } else if let Some(right) = position.castle_right_for_move(moving, mv.to()) {
        position.castle_path_is_clear(right)
    } else {
        let attacks = piece_attacks(moving.kind, mv.from().index(), position.occupancy());
        to & attacks & piece_targets(position, color, MoveSet::All) != 0
    };
    movement_matches && MoveLegality::new(position).move_is_legal(moving.kind, mv)
}

/// Used for emitting all pseudo-legal moves through the translated bitboard
/// path.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
/// * `moves` - reusable output buffer, cleared before generation
fn generate_pseudo_legal_moves(position: &Position, moves: &mut MoveBuffer) {
    moves.clear();
    let mut emitter = PseudoEmitter { moves };
    generate_ordered_moves(position, MoveSet::All, &mut emitter);
}

/// Used for emitting captures, en passant, and quiet/capture promotions only.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
/// * `moves` - reusable output buffer, cleared before generation
#[cfg(test)]
fn generate_pseudo_legal_tacticals(position: &Position, moves: &mut MoveBuffer) {
    moves.clear();
    let mut emitter = PseudoEmitter { moves };
    generate_ordered_moves(position, MoveSet::Tactical, &mut emitter);
}

/// Used for walking every piece family once in the stable observable Janus
/// order.
///
/// The order is pawns, knights, bishops, rooks, queens, kings, and finally
/// castles; castles are skipped entirely in tactical mode.
///
/// # Arguments
///
/// * `position` - position whose side to move is generated for
/// * `moves` - selected subsequence of the complete list
/// * `emitter` - sink deciding whether emitted moves are kept
fn generate_ordered_moves(position: &Position, moves: MoveSet, emitter: &mut impl MoveEmitter) {
    let color = position.side_to_move;
    let allowed = piece_targets(position, color, moves);
    generate_pawns(position, color, emitter, moves);
    generate_jumps(position, color, PieceKind::Knight, emitter, allowed);
    generate_sliders(position, color, PieceKind::Bishop, emitter, allowed);
    generate_sliders(position, color, PieceKind::Rook, emitter, allowed);
    generate_sliders(position, color, PieceKind::Queen, emitter, allowed);
    generate_jumps(position, color, PieceKind::King, emitter, allowed);
    if moves != MoveSet::Tactical {
        generate_castles(position, color, emitter);
    }
}

/// Board-wide destination mask for non-pawns. Castling has its own emitter
/// because its internal target can be occupied by the friendly rook.
fn piece_targets(position: &Position, color: Color, moves: MoveSet) -> u64 {
    let enemy_king = position.piece_bitboard(Piece::new(color.opposite(), PieceKind::King));
    match moves {
        MoveSet::All => !position.color_occupancy(color) & !enemy_king,
        MoveSet::Tactical => position.color_occupancy(color.opposite()) & !enemy_king,
        MoveSet::Quiet => !position.occupancy(),
    }
}

/// Movement geometry for non-pawns, before masking friendly or enemy targets.
#[inline]
fn piece_attacks(kind: PieceKind, from: u8, occupancy: u64) -> u64 {
    match kind {
        PieceKind::Knight => attacks().knights[from as usize],
        PieceKind::King => attacks().kings[from as usize],
        PieceKind::Bishop => bishop_attacks(from, occupancy),
        PieceKind::Rook => rook_attacks(from, occupancy),
        PieceKind::Queen => bishop_attacks(from, occupancy) | rook_attacks(from, occupancy),
        PieceKind::Pawn => unreachable!("pawns use direction-specific target masks"),
    }
}

/// Used for emitting one color's pawn moves from CRTK target masks in Janus
/// origin order.
///
/// Single pushes, double pushes, and both capture directions are computed as
/// whole-board shift masks first, then walked per origin pawn so emission
/// order follows ascending source indices. Tactical mode restricts single
/// pushes to promotions and drops double pushes; the enemy king is never a
/// capture target.
///
/// # Arguments
///
/// * `position` - position supplying pawn, occupancy, and en-passant state
/// * `color` - side whose pawns are generated
/// * `emitter` - sink deciding whether emitted moves are kept
/// * `moves` - selected subsequence of pawn moves
fn generate_pawns(
    position: &Position,
    color: Color,
    emitter: &mut impl MoveEmitter,
    moves: MoveSet,
) {
    let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
    let PawnTargets {
        mut single,
        mut double,
        mut left,
        mut right,
    } = pawn_target_masks(position, color, pawns);

    let promotion_rank = if color == Color::White {
        RANK_8
    } else {
        RANK_1
    };
    match moves {
        MoveSet::All => {}
        MoveSet::Tactical => {
            single &= promotion_rank;
            double = 0;
        }
        MoveSet::Quiet => {
            single &= !promotion_rank;
            left = 0;
            right = 0;
        }
    }
    let (single_sources, double_sources, left_sources, right_sources) = if color == Color::White {
        (single << 8, double << 16, left << 9, right << 7)
    } else {
        (single >> 8, double >> 16, left >> 7, right >> 9)
    };
    let mut sources = single_sources | double_sources | left_sources | right_sources;
    while sources != 0 {
        let from_index = sources.trailing_zeros() as u8;
        sources &= sources - 1;
        let from = square(from_index);
        let from_bit = 1_u64 << from_index;

        if single_sources & from_bit != 0 {
            let target = if color == Color::White {
                from_index - 8
            } else {
                from_index + 8
            };
            emit_pawn_move(from, square(target), emitter);
        }

        if double_sources & from_bit != 0 {
            let target = if color == Color::White {
                from_index - 16
            } else {
                from_index + 16
            };
            emitter.emit(PieceKind::Pawn, Move::new(from, square(target), None));
        }

        if left_sources & from_bit != 0 {
            let target = if color == Color::White {
                from_index - 9
            } else {
                from_index + 7
            };
            emit_pawn_move(from, square(target), emitter);
        }

        if right_sources & from_bit != 0 {
            let target = if color == Color::White {
                from_index - 7
            } else {
                from_index + 9
            };
            emit_pawn_move(from, square(target), emitter);
        }
    }
}

/// Whole-board pawn destination masks shared by emission and bulk counting.
///
/// Each mask maps one pawn source to at most one destination, so the mask
/// population equals the number of distinct pawn moves before promotion
/// expansion.
struct PawnTargets {
    /// Used for holding single-push destinations onto empty squares.
    single: u64,
    /// Used for holding double-push destinations through empty squares.
    double: u64,
    /// Used for holding lower-file-diagonal capture destinations.
    left: u64,
    /// Used for holding higher-file-diagonal capture destinations.
    right: u64,
}

/// Used for computing the translated CRTK pawn destination masks once per
/// side.
///
/// Captures target enemy pieces except the enemy king plus the usable
/// en-passant square; pushes require empty destinations, and double pushes
/// additionally require an empty intermediate square.
///
/// # Arguments
///
/// * `position` - position supplying occupancy and en-passant state
/// * `color` - side whose pawn destinations are computed
/// * `pawns` - sources to consider, either all friendly pawns or one pawn
///
/// # Returns
///
/// The four whole-board destination masks for `color`'s pawns.
fn pawn_target_masks(position: &Position, color: Color, pawns: u64) -> PawnTargets {
    let empty = !position.occupancy();
    let enemies = position.color_occupancy(color.opposite())
        & !position.piece_bitboard(Piece::new(color.opposite(), PieceKind::King));
    let capturable = enemies | en_passant_mask(position, color);

    if color == Color::White {
        let single = (pawns >> 8) & empty;
        PawnTargets {
            single,
            double: ((single & RANK_3) >> 8) & empty,
            left: ((pawns & !FILE_A) >> 9) & capturable,
            right: ((pawns & !FILE_H) >> 7) & capturable,
        }
    } else {
        let single = (pawns << 8) & empty;
        PawnTargets {
            single,
            double: ((single & RANK_6) << 8) & empty,
            left: ((pawns & !FILE_A) << 7) & capturable,
            right: ((pawns & !FILE_H) << 9) & capturable,
        }
    }
}

/// Used for counting one side's pawn moves directly from the destination
/// masks.
///
/// Valid only in the bulk common case: an unchecked king, no pinned friendly
/// piece, and no usable en-passant target, where every movement-correct pawn
/// move is legal. Each destination inside a mask stems from exactly one
/// source pawn, so popcounts equal move counts; back-rank destinations add
/// three extra moves each for the four-way promotion expansion.
///
/// # Arguments
///
/// * `position` - position supplying pawn, occupancy, and en-passant state
/// * `color` - side whose pawn moves are counted
///
/// # Returns
///
/// Number of legal pawn moves including every promotion choice.
fn count_pawn_moves(position: &Position, color: Color) -> usize {
    let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
    let targets = pawn_target_masks(position, color, pawns);
    let promotion_rank = if color == Color::White {
        RANK_8
    } else {
        RANK_1
    };
    let ordinary = targets.single.count_ones()
        + targets.double.count_ones()
        + targets.left.count_ones()
        + targets.right.count_ones();
    let promoting = (targets.single & promotion_rank).count_ones()
        + (targets.left & promotion_rank).count_ones()
        + (targets.right & promotion_rank).count_ones();
    (ordinary + 3 * promoting) as usize
}

/// Used for counting one side's knight and slider moves directly from attack
/// masks.
///
/// Valid only in the bulk common case: an unchecked king, no pinned friendly
/// piece, and no usable en-passant target, where every movement-correct
/// non-king move is legal. Queen counts split into disjoint diagonal and
/// orthogonal attack sets, so combined bishop/queen and rook/queen scans sum
/// exactly.
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards and occupancy
/// * `color` - side whose knight and slider moves are counted
///
/// # Returns
///
/// Number of legal knight, bishop, rook, and queen moves.
fn count_piece_moves(position: &Position, color: Color) -> usize {
    let occupancy = position.occupancy();
    let allowed = !position.color_occupancy(color)
        & !position.piece_bitboard(Piece::new(color.opposite(), PieceKind::King));
    let mut count = 0_u32;
    let mut knights = position.piece_bitboard(Piece::new(color, PieceKind::Knight));
    while knights != 0 {
        let from = knights.trailing_zeros() as usize;
        knights &= knights - 1;
        count += (attacks().knights[from] & allowed).count_ones();
    }
    let queens = position.piece_bitboard(Piece::new(color, PieceKind::Queen));
    let mut diagonal = position.piece_bitboard(Piece::new(color, PieceKind::Bishop)) | queens;
    while diagonal != 0 {
        let from = diagonal.trailing_zeros() as u8;
        diagonal &= diagonal - 1;
        count += (bishop_attacks(from, occupancy) & allowed).count_ones();
    }
    let mut orthogonal = position.piece_bitboard(Piece::new(color, PieceKind::Rook)) | queens;
    while orthogonal != 0 {
        let from = orthogonal.trailing_zeros() as u8;
        orthogonal &= orthogonal - 1;
        count += (rook_attacks(from, occupancy) & allowed).count_ones();
    }
    count as usize
}

/// Used for emitting one ordinary pawn move or its four promotion variants.
///
/// Back-rank destinations expand into knight, bishop, rook, and queen
/// promotions in that fixed order; every other destination emits one plain
/// pawn move.
///
/// # Arguments
///
/// * `from` - pawn origin square
/// * `to` - pawn destination square
/// * `emitter` - sink deciding whether emitted moves are kept
fn emit_pawn_move(from: Square, to: Square, emitter: &mut impl MoveEmitter) {
    if to.bit() & (RANK_8 | RANK_1) != 0 {
        for promotion in [
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
        ] {
            emitter.emit(PieceKind::Pawn, Move::new(from, to, Some(promotion)));
        }
    } else {
        emitter.emit(PieceKind::Pawn, Move::new(from, to, None));
    }
}

/// Emits leaper moves in the stable Janus offset order.
///
/// The shared tables provide the attack mask and the destinations in offset
/// order. The enemy king is never a target.
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards and occupancies
/// * `color` - side whose leapers are generated
/// * `kind` - leaper family, either knight or king
/// * `emitter` - sink deciding whether emitted moves are kept
/// * `allowed` - destinations admitted by the selected move set
///
/// # Panics
///
/// Panics via `unreachable!` when `kind` is neither
/// [`PieceKind::Knight`] nor [`PieceKind::King`].
fn generate_jumps(
    position: &Position,
    color: Color,
    kind: PieceKind,
    emitter: &mut impl MoveEmitter,
    allowed: u64,
) {
    let tables = attacks();
    let (masks, order) = match kind {
        PieceKind::Knight => (&tables.knights, &KNIGHT_ORDER),
        PieceKind::King => (&tables.kings, &KING_ORDER),
        _ => unreachable!("only knights and kings make jumps"),
    };
    let mut pieces = position.piece_bitboard(Piece::new(color, kind));
    while pieces != 0 {
        let from_index = pieces.trailing_zeros() as u8;
        pieces &= pieces - 1;
        let targets = masks[from_index as usize] & allowed;
        if targets == 0 {
            continue;
        }
        order.emit(square(from_index), targets, |mv| emitter.emit(kind, mv));
    }
}

/// Used for emitting one slider's target mask in exact Janus direction and
/// distance order.
///
/// Directions index into the [`QUEEN_DIRECTIONS`]-ordered rays: bishops use
/// rays 0..4, rooks 4..8, and queens all eight. Within each ray the scan
/// direction from [`SLIDER_RAY_ASCENDING`] emits targets from nearest to
/// farthest.
///
/// # Arguments
///
/// * `kind` - slider family selecting the ray range
/// * `from` - slider origin square
/// * `targets` - precomputed reachable-target bitboard
/// * `push` - sink receiving the moves in order
///
/// # Panics
///
/// Panics via `unreachable!` when `kind` is not a bishop, rook, or queen.
#[inline]
fn emit_slider_targets(kind: PieceKind, from: Square, targets: u64, mut push: impl FnMut(Move)) {
    if targets == 0 {
        return;
    }
    // Legality masks have already been applied for the legal emitter.
    // A single target needs no direction or distance ordering.
    if targets.is_power_of_two() {
        push(Move::new(
            from,
            square(targets.trailing_zeros() as u8),
            None,
        ));
        return;
    }
    let rays = &attacks().slider_rays[from.index() as usize];
    let directions = match kind {
        PieceKind::Bishop => 0..4,
        PieceKind::Rook => 4..8,
        PieceKind::Queen => 0..8,
        _ => unreachable!("slider emission requires bishop, rook, or queen"),
    };
    for direction in directions {
        let mut ray_targets = targets & rays[direction];
        while ray_targets != 0 {
            let to_index = if SLIDER_RAY_ASCENDING[direction] {
                ray_targets.trailing_zeros() as u8
            } else {
                (u64::BITS - 1 - ray_targets.leading_zeros()) as u8
            };
            ray_targets ^= 1_u64 << to_index;
            push(Move::new(from, square(to_index), None));
        }
    }
}

/// Used for emitting slider targets through magic attacks and Janus's stable
/// ray adapter.
///
/// Attack sets come from the magic tables under the current occupancy; the
/// enemy king is masked out of every target set before emission through
/// [`emit_slider_targets`].
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards and occupancy
/// * `color` - side whose sliders are generated
/// * `kind` - slider family, one of bishop, rook, or queen
/// * `emitter` - sink deciding whether emitted moves are kept
/// * `allowed` - destinations admitted by the selected move set
///
/// # Panics
///
/// Panics via `unreachable!` when `kind` is not a bishop, rook, or queen.
fn generate_sliders(
    position: &Position,
    color: Color,
    kind: PieceKind,
    emitter: &mut impl MoveEmitter,
    allowed: u64,
) {
    let occupancy = position.occupancy();
    let mut pieces = position.piece_bitboard(Piece::new(color, kind));
    while pieces != 0 {
        let from_index = pieces.trailing_zeros() as u8;
        pieces &= pieces - 1;
        let targets = piece_attacks(kind, from_index, occupancy) & allowed;
        emitter.emit_sliders(kind, square(from_index), targets);
    }
}

/// Used for emitting path-clear castles in the pre-entry kingside-then-
/// queenside order.
///
/// Each side is emitted only when its right is held, the path between the
/// involved squares is clear, and a concrete encoded target exists. Legality
/// of the transit itself is left to the emitter.
///
/// # Arguments
///
/// * `position` - position supplying rights, rook squares, and path state
/// * `color` - side whose castles are generated
/// * `emitter` - sink deciding whether emitted moves are kept
fn generate_castles(position: &Position, color: Color, emitter: &mut impl MoveEmitter) {
    let king = position.king_square(color);
    for kingside in [true, false] {
        let right = CastlingRight::for_side(color, kingside);
        if position.castling_rights.contains(right) && position.castle_path_is_clear(right) {
            if let Some(target) = position.castle_move_target(right) {
                emitter.emit(PieceKind::King, Move::new(king, target, None));
            }
        }
    }
}

/// Used for computing a safe en-passant target bit for pseudo pawn
/// generation.
///
/// The stored target only contributes when it sits on the capturing color's
/// valid rank (six for White, three for Black) and the target square itself
/// is empty.
///
/// # Arguments
///
/// * `position` - position supplying the stored en-passant target
/// * `color` - capturing side
///
/// # Returns
///
/// Single-bit mask of the usable en-passant target, or `0` when none exists.
fn en_passant_mask(position: &Position, color: Color) -> u64 {
    position.en_passant.map_or(0, |target| {
        let valid_rank = if color == Color::White {
            target.rank() == 6
        } else {
            target.rank() == 3
        };
        if valid_rank && position.piece_at(target).is_none() {
            target.bit()
        } else {
            0
        }
    })
}

/// Used for finding the concrete pieces of `by` that currently attack
/// `target`.
///
/// Pawn, knight, and king attackers come straight from the shared tables;
/// bishop/queen and rook/queen attackers consult the magic tables only when
/// the empty-board line guards show a candidate on a shared line.
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards and occupancy
/// * `target` - attacked square
/// * `by` - attacking color
///
/// # Returns
///
/// Bitboard of every `by` piece attacking `target` under the current
/// occupancy.
pub(super) fn attackers_to(position: &Position, target: Square, by: Color) -> u64 {
    attackers_to_with(position, target, by, position.occupancy())
}

/// Used for finding every `by` piece attacking `target` under a supplied
/// occupancy.
///
/// Identical to [`attackers_to`] except that slider rays are traced through
/// `occupancy` rather than the position's own. Callers simulating a move —
/// where a piece has left its origin and may have opened a line — must pass
/// the post-move occupancy, because an attacker discovered by the departure is
/// a real attacker and the position's occupancy would hide it.
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards
/// * `target` - square under attack
/// * `by` - attacking color
/// * `occupancy` - full-board occupancy used for slider lookups
///
/// # Returns
///
/// Bitboard of every `by` piece attacking `target` under `occupancy`.
pub(crate) fn attackers_to_with(
    position: &Position,
    target: Square,
    by: Color,
    occupancy: u64,
) -> u64 {
    let index = target.index() as usize;
    let queens = position.piece_bitboard(Piece::new(by, PieceKind::Queen));
    let bishop_queens = position.piece_bitboard(Piece::new(by, PieceKind::Bishop)) | queens;
    let rook_queens = position.piece_bitboard(Piece::new(by, PieceKind::Rook)) | queens;
    let bishop_checkers = if attacks().bishop_lines[index] & bishop_queens != 0 {
        bishop_attacks(target.index(), occupancy) & bishop_queens
    } else {
        0
    };
    let rook_checkers = if attacks().rook_lines[index] & rook_queens != 0 {
        rook_attacks(target.index(), occupancy) & rook_queens
    } else {
        0
    };
    (attacks().pawns[by.opposite().index()][index]
        & position.piece_bitboard(Piece::new(by, PieceKind::Pawn)))
        | (attacks().knights[index] & position.piece_bitboard(Piece::new(by, PieceKind::Knight)))
        | (attacks().kings[index] & position.piece_bitboard(Piece::new(by, PieceKind::King)))
        | bishop_checkers
        | rook_checkers
}

/// Used for testing whether `to` remains on the pinned source's ray from
/// `king`.
///
/// The cross-product equality requires king, source, and destination to be
/// collinear, while the positive dot product keeps the destination on the
/// same side of the king as the source.
///
/// # Arguments
///
/// * `king` - friendly king anchoring the pin ray
/// * `from` - pinned piece's source square
/// * `to` - candidate destination square
///
/// # Returns
///
/// `true` when moving from `from` to `to` stays on the king ray.
fn same_king_ray(king: Square, from: Square, to: Square) -> bool {
    let from_file = i16::from(from.file()) - i16::from(king.file());
    let from_row = i16::from(from.row()) - i16::from(king.row());
    let to_file = i16::from(to.file()) - i16::from(king.file());
    let to_row = i16::from(to.row()) - i16::from(king.row());
    from_file * to_row == from_row * to_file && from_file * to_file + from_row * to_row > 0
}

/// Finds friendly pieces whose departure would expose their king to an enemy
/// slider. Only a single occupied interior square on an aligned enemy
/// slider's ray can be pinned, and the blocker must be friendly.
pub(crate) fn pinned_pieces(position: &Position, color: Color) -> u64 {
    let king = position.king_square(color).index() as usize;
    let enemy = color.opposite();
    let queens = position.piece_bitboard(Piece::new(enemy, PieceKind::Queen));
    let rooks = position.piece_bitboard(Piece::new(enemy, PieceKind::Rook));
    let bishops = position.piece_bitboard(Piece::new(enemy, PieceKind::Bishop));
    let mut sliders = (attacks().rook_lines[king] & (rooks | queens))
        | (attacks().bishop_lines[king] & (bishops | queens));
    let own = position.color_occupancy(color);
    let occupied = position.occupancy();
    let mut pinned = 0;
    while sliders != 0 {
        let target = sliders.trailing_zeros() as usize;
        sliders &= sliders - 1;
        let blockers = BETWEEN[king][target] & occupied;
        if blockers.is_power_of_two() {
            pinned |= blockers & own;
        }
    }
    pinned
}

/// Used for testing attacks with a caller-supplied occupancy and optional
/// removed attacker.
///
/// Non-slider attackers are checked first from the shared tables; slider
/// checks run only when the empty-board line guards admit a candidate.
/// `excluded_attacker` removes pieces (such as one being captured) from
/// every attacker set without mutating the position.
///
/// # Arguments
///
/// * `position` - position supplying piece bitboards
/// * `square` - square under test
/// * `by` - attacking color
/// * `occupancy` - full-board occupancy used for slider lookups
/// * `excluded_attacker` - bitboard of `by` pieces to ignore
///
/// # Returns
///
/// `true` when a non-excluded `by` piece attacks `square` under `occupancy`.
fn is_square_attacked_with(
    position: &Position,
    square: Square,
    by: Color,
    occupancy: u64,
    excluded_attacker: u64,
) -> bool {
    let index = square.index() as usize;
    let included = !excluded_attacker;
    let pawn_sources = attacks().pawns[by.opposite().index()][index];
    if pawn_sources & position.piece_bitboard(Piece::new(by, PieceKind::Pawn)) & included != 0
        || attacks().knights[index]
            & position.piece_bitboard(Piece::new(by, PieceKind::Knight))
            & included
            != 0
        || attacks().kings[index]
            & position.piece_bitboard(Piece::new(by, PieceKind::King))
            & included
            != 0
    {
        return true;
    }

    let queens = position.piece_bitboard(Piece::new(by, PieceKind::Queen)) & included;
    let bishop_queens =
        (position.piece_bitboard(Piece::new(by, PieceKind::Bishop)) & included) | queens;
    if attacks().bishop_lines[index] & bishop_queens != 0
        && bishop_attacks(square.index(), occupancy) & bishop_queens != 0
    {
        return true;
    }
    let rook_queens =
        (position.piece_bitboard(Piece::new(by, PieceKind::Rook)) & included) | queens;
    attacks().rook_lines[index] & rook_queens != 0
        && rook_attacks(square.index(), occupancy) & rook_queens != 0
}

/// Builds the on-board attack mask from one origin.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `offsets` - file/row deltas of the leaper family
///
/// # Returns
///
/// The attack bitboard.
const fn jump_attacks(square: u8, offsets: &[(i8, i8); 8]) -> u64 {
    let mut mask = 0_u64;
    let mut next = 0;
    while next < offsets.len() {
        let (file, row) = offsets[next];
        if let Some(target) = Square::offset_index(square, file, row) {
            mask |= 1_u64 << target;
        }
        next += 1;
    }
    mask
}

/// Used for building a one-direction empty-board line excluding its origin.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `file_delta` - per-step file component of the direction
/// * `row_delta` - per-step row component of the direction
///
/// # Returns
///
/// Bitboard of every square along the direction until the board edge.
const fn ray_mask(square: u8, file_delta: i8, row_delta: i8) -> u64 {
    let mut mask = 0_u64;
    let mut distance = 1_i8;
    while let Some(target) =
        Square::offset_index(square, file_delta * distance, row_delta * distance)
    {
        mask |= 1_u64 << target;
        distance += 1;
    }
    mask
}

/// Strictly interior squares on each rank, file, or diagonal, indexed by its
/// two endpoints. Identical or unaligned endpoints give an empty mask.
///
/// Store the accumulated mask before adding the destination to exclude both
/// ends. The array is built in the static initializer at compile time.
static BETWEEN: [[u64; 64]; 64] = {
    let mut between = [[0; 64]; 64];
    let mut from = 0;
    while from < 64 {
        let mut direction = 0;
        while direction < QUEEN_DIRECTIONS.len() {
            let (file, row) = QUEEN_DIRECTIONS[direction];
            let mut mask = 0;
            let mut distance = 1;
            while let Some(to) = Square::offset_index(from, file * distance, row * distance) {
                between[from as usize][to as usize] = mask;
                mask |= 1_u64 << to;
                distance += 1;
            }
            direction += 1;
        }
        from += 1;
    }
    between
};

/// Used for building pawn attacks from one origin square for the requested
/// color.
///
/// White pawns attack toward decreasing row indices and Black pawns toward
/// increasing row indices, on both diagonal files that stay on the board.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `color` - color of the attacking pawn
///
/// # Returns
///
/// Bitboard of at most two diagonal attack targets.
const fn pawn_attacks(square: u8, color: Color) -> u64 {
    let row_delta = if matches!(color, Color::White) { -1 } else { 1 };
    let mut mask = 0_u64;
    if let Some(target) = Square::offset_index(square, -1, row_delta) {
        mask |= 1_u64 << target;
    }
    if let Some(target) = Square::offset_index(square, 1, row_delta) {
        mask |= 1_u64 << target;
    }
    mask
}

/// Used for converting a proven in-range board index to its typed square.
///
/// # Arguments
///
/// * `index` - board index proven to lie in 0..64 by the generation logic
///
/// # Returns
///
/// Typed square for the given index.
///
/// Generator indices are produced from bit scans and offsets proven on the
/// board, so the mask applied here never changes a valid index. Debug builds
/// assert that: an index of 64 or more (for example the `trailing_zeros` of an
/// empty bitboard) would otherwise wrap silently to a valid square.
#[inline]
fn square(index: u8) -> Square {
    debug_assert!(index < 64, "square index {index} is off the board");
    Square::from_low_bits(u16::from(index))
}

/// Compare the shared attack tables with the former exchange evaluator's
/// coordinate predicates for all 4,096 pairs, including off-rank pawns.
#[test]
fn shared_attack_masks_match_exchange_geometry() {
    for target in Square::in_bitboard(u64::MAX) {
        for from in Square::in_bitboard(u64::MAX) {
            let df = from.file().abs_diff(target.file());
            let dr = from.row().abs_diff(target.row());
            let knight = matches!((df, dr), (1, 2) | (2, 1));
            let king = df.max(dr) == 1;
            assert_eq!(knight_attacks(target) & from.bit() != 0, knight);
            assert_eq!(king_attacks(target) & from.bit() != 0, king);
            for color in [Color::White, Color::Black] {
                let forward = match color {
                    Color::White => from.row() == target.row() + 1,
                    Color::Black => target.row() == from.row() + 1,
                };
                let pawn = df == 1 && forward;
                assert_eq!(pawn_origins(target, color) & from.bit() != 0, pawn);
                assert_eq!(
                    pawn_attack_mask(color, from.bit()) & target.bit() != 0,
                    pawn
                );
            }
        }
    }
}

/// Compare every subset against the geometric walk, including origins
/// near an edge where some offsets never fit on the board.
#[test]
fn ordered_jumps_match_every_destination_subset() {
    let mut actual = Vec::with_capacity(8);
    for (offsets, order) in [
        (&KNIGHT_OFFSETS, &KNIGHT_ORDER),
        (&KING_OFFSETS, &KING_ORDER),
    ] {
        for from in Square::in_bitboard(u64::MAX) {
            let destinations: Vec<_> = offsets
                .iter()
                .filter_map(|&(file, row)| from.offset(file, row))
                .collect();
            let mask = destinations.iter().fold(0, |bits, to| bits | to.bit());
            let mut targets = mask;
            loop {
                actual.clear();
                order.emit(from, targets, |mv| actual.push(mv));
                let expected = destinations
                    .iter()
                    .filter(|to| targets & to.bit() != 0)
                    .map(|&to| Move::new(from, to, None));
                assert!(actual.iter().copied().eq(expected), "{from} {targets:#x}");
                if targets == 0 {
                    break;
                }
                targets = (targets - 1) & mask;
            }
        }
    }
}

/// A lone slider destination can lie on any ray, even when it is the
/// most distant square on that ray.
#[test]
fn lone_slider_target_emits_exactly_one_move() {
    for from in Square::in_bitboard(u64::MAX) {
        for kind in [PieceKind::Bishop, PieceKind::Rook, PieceKind::Queen] {
            for to in Square::in_bitboard(piece_attacks(kind, from.index(), 0)) {
                let mut moves = Vec::new();
                emit_slider_targets(kind, from, to.bit(), |mv| moves.push(mv));
                assert_eq!(moves, [Move::new(from, to, None)]);
            }
        }
    }
}

/// Tests pinning the debug-build guard on generator square indices.
#[cfg(test)]
mod square_index_tests {
    use super::square;

    /// Used for proving the last on-board index converts exactly.
    #[test]
    fn the_last_board_index_is_h1() {
        assert_eq!(square(63).index(), 63);
    }

    /// Used for proving an off-board index is a loud failure in debug builds.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "off the board")]
    fn an_off_board_index_panics_in_debug_builds() {
        let _ = square(64);
    }
}

/// Tests pinning the short-circuited legal-move existence predicate.
#[cfg(test)]
mod existence_tests {
    use crate::{Position, Square};
    use std::cell::Cell;

    std::thread_local! {
        /// Counts geometry builds on the current test thread.
        pub(super) static CONSTRAINT_BUILDS: Cell<usize> = const { Cell::new(0) };
    }

    /// A pin forces the existence query through the exact-count fallback.
    #[test]
    fn existence_fallback_builds_constraints_once() {
        let position =
            Position::from_fen("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1").expect("fixture parses");
        CONSTRAINT_BUILDS.set(0);
        assert!(position.has_legal_move());
        assert_eq!(CONSTRAINT_BUILDS.get(), 1);
    }

    /// Make and undo carry only the checker mask for the current board.
    #[test]
    fn checker_cache_follows_real_and_null_moves() {
        let fixtures = [
            ("k7/8/8/8/8/8/8/1R5K w - - 0 1", "b1b8", "b8"),
            ("4k3/8/8/3pP3/8/8/8/K3R3 w - d6 0 1", "e5d6", "e1"),
            ("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8q", "a8"),
            ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", "f1"),
        ];
        for (fen, mv, checker) in fixtures {
            let mut position = Position::from_fen(fen).expect("fixture parses");
            assert!(!position.in_check_cached());
            assert_eq!(position.checkers, 0);
            let mv = position.parse_uci_move(mv).expect("fixture move is legal");
            let undo = position.make_move(mv).expect("fixture move applies");
            assert_eq!(position.checkers, super::super::CHECKERS_UNKNOWN);
            assert!(position.in_check_cached());
            let checker = checker.parse::<Square>().expect("checker square parses");
            assert_eq!(position.check_info().checkers(), checker.bit());
            let child = position.clone();
            assert!(position.make_null().is_err());
            assert_eq!(position.checkers, child.checkers);
            position.unmake_move(mv, undo);
            assert_eq!(position.checkers, 0);
            assert!(!position.check_info().in_check());

            let undo = position.make_null().expect("root is not in check");
            assert_eq!(position.checkers, super::super::CHECKERS_UNKNOWN);
            let in_check = super::is_king_attacked(&position, position.side_to_move());
            assert_eq!(position.in_check_cached(), in_check);
            position.unmake_null(undo);
            assert_eq!(position.checkers, 0);
        }
    }

    /// Multiple move queries at the same node share the check and pin masks.
    #[test]
    fn check_info_reuses_geometry_across_move_queries() {
        let bit = |name: &str| name.parse::<Square>().expect("fixture square").bit();
        let fixtures = [
            ("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1", 0, bit("e2")),
            ("k7/8/8/8/1b6/8/3R4/4K3 w - - 0 1", 0, bit("d2")),
            ("k3r3/8/8/8/8/4R3/4R3/4K3 w - - 0 1", 0, 0),
            ("k3r3/8/8/8/8/8/4n3/4K3 w - - 0 1", 0, 0),
            ("k3r3/8/8/8/8/8/8/2B1K3 w - - 0 1", bit("e8"), 0),
            ("k3r3/8/8/8/1b6/8/8/4K3 w - - 0 1", bit("e8") | bit("b4"), 0),
            ("k7/8/8/8/8/5n2/8/4K3 w - - 0 1", bit("f3"), 0),
            ("k7/8/8/4KPpr/8/8/8/8 w - g6 0 1", 0, 0),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0, 0),
        ];
        for (fen, checkers, pinned) in fixtures {
            let position = Position::from_fen(fen).expect("fixture parses");
            let expected = position.legal_moves_slow();
            let mut moves = Vec::new();
            CONSTRAINT_BUILDS.set(0);
            let mut checks = position.check_info();
            assert_eq!(checks.checkers(), checkers, "{fen}");
            assert_eq!(
                checks.in_check(),
                position.in_check(position.side_to_move())
            );
            assert_eq!(CONSTRAINT_BUILDS.get(), 0, "{fen}");
            checks.legal_tactical_moves_into(&mut moves);
            assert!(
                moves.iter().copied().eq(expected
                    .iter()
                    .copied()
                    .filter(|mv| position.is_capture(*mv) || mv.promotion().is_some())),
                "{fen}"
            );
            checks.legal_quiet_moves_into(&mut moves);
            assert!(
                moves.iter().copied().eq(expected
                    .iter()
                    .copied()
                    .filter(|mv| !position.is_capture(*mv) && mv.promotion().is_none())),
                "{fen}"
            );
            assert_eq!(checks.has_legal_move(), !expected.is_empty(), "{fen}");
            checks.legal_moves_into(&mut moves);
            assert_eq!(moves, expected, "{fen}");
            assert_eq!(checks.constraints().pinned, pinned, "{fen}");
            assert_eq!(CONSTRAINT_BUILDS.get(), 1, "{fen}");
        }
    }

    /// A prepared pin mask distinguishes pawns on a king ray from
    /// pawns actually pinned to the king. In check the shortcut is off.
    #[test]
    fn prepared_mobility_matches_the_full_list_on_pins_and_checks() {
        for fen in [
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1",
            "k3r3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "8/8/8/8/1n1b4/8/1P6/K1k5 w - - 0 1",
            "7k/p5Q1/6K1/8/8/8/8/8 b - - 0 1",
            "7k/p4Q2/P5K1/8/8/8/8/8 b - - 0 1",
            "k7/8/8/8/8/5p1p/5P1P/6BK w - - 0 1",
            "R5nk/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "k7/8/8/4KPpr/8/8/8/8 w - g6 0 1",
            "7k/6Q1/8/8/8/8/8/K7 b - - 0 1",
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let expected = !position.legal_moves_slow().is_empty();
            let mut view = position.check_info();
            let mut tactical = Vec::new();
            view.legal_tactical_moves_into(&mut tactical);
            assert!(view.constraints.is_some());
            assert_eq!(view.has_legal_move(), expected, "{fen}");
            assert_eq!(position.has_legal_move(), expected, "{fen}");
        }
    }

    /// Single pushes and promotions can establish legality before the
    /// first full move query. Check the subsequent query still builds pins.
    #[test]
    fn unaligned_pawn_push_defers_pin_detection() {
        for fen in [
            "4k3/8/8/8/8/8/P7/4K3 w - - 0 1",
            "4k3/7p/8/8/8/8/8/4K3 b - - 0 1",
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/7p/4K3 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let mut checks = position.check_info();
            assert!(checks.has_legal_move(), "{fen}");
            assert!(checks.constraints.is_none(), "{fen}");
            let mut moves = Vec::new();
            checks.legal_moves_into(&mut moves);
            assert_eq!(moves, position.legal_moves_slow(), "{fen}");
            assert!(checks.constraints.is_some(), "{fen}");
        }
    }

    /// The b2 pawn is pinned in the first stalemate. The distant pawn
    /// cannot answer checkmate in the second position, and is blocked in
    /// the third. None of those apparent pushes may escape the full test.
    #[test]
    fn apparent_pawn_push_does_not_hide_terminal_positions() {
        for fen in [
            "8/8/8/8/1n1b4/8/1P6/K1k5 w - - 0 1",
            "7k/p5Q1/6K1/8/8/8/8/8 b - - 0 1",
            "7k/p4Q2/P5K1/8/8/8/8/8 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            assert!(position.legal_moves_slow().is_empty(), "{fen}");
            assert!(!position.has_legal_move(), "{fen}");
        }
    }

    /// Used for proving the short-circuited `has_legal_move` matches ground truth.
    ///
    /// `STR-20260817-426` replaced `count_pawn_moves + count_piece_moves > 0`
    /// with `||`. THE PERFT ORACLES DO NOT COVER THIS: perft enumerates moves
    /// and never consults this predicate, so a wrong answer here would leave
    /// every perft count intact while mis-reporting mate and stalemate. The
    /// only meaningful oracle is the full legal move list, so that is what
    /// this compares against -- including one ply deeper, where the pinned,
    /// in-check and en-passant states the `common_case` guard rejects live.
    #[test]
    fn has_legal_move_agrees_with_the_full_move_list() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "k7/8/1Q6/8/8/8/8/7K b - - 0 1",
            "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
            "4k3/8/8/8/8/8/4p3/4K3 w - - 0 1",
            "8/8/8/2k5/8/8/2K5/8 w - - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 1",
        ];
        let mut compared = 0;
        for fen in fens {
            let position = Position::from_fen(fen).expect("fixture parses");
            assert_eq!(
                position.has_legal_move(),
                !position.legal_moves().is_empty(),
                "{fen}"
            );
            compared += 1;
            for mv in position.legal_moves() {
                let mut child = position.clone();
                if child.make_move(mv).is_err() {
                    continue;
                }
                assert_eq!(
                    child.has_legal_move(),
                    !child.legal_moves().is_empty(),
                    "{fen} after {mv}"
                );
                compared += 1;
            }
        }
        assert!(compared >= 163, "coverage shrank: {compared}");
    }
}
