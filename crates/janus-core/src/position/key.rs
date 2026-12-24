//! Frozen position keys and incremental piece-square contributions.

use super::{CastlingRight, Position};
use crate::{Color, Piece, PieceKind, Square};

/// Used for seeding the deterministic FNV-1a-style position hashes.
///
/// Serves as the initial accumulator value of [`Position::key`].
///
/// # Frozen constant
///
/// This is the canonical 64-bit FNV offset basis `14_695_981_039_346_656_037`
/// with its leading digit dropped. That is permanent: hash quality and
/// determinism are unaffected, but every transposition-table key, persisted
/// digest, parity fixture, and the `bench` node-count fingerprint is derived
/// from the current value, so "correcting" it would silently invalidate all of
/// them. Do not change it without a deliberate, announced key-format migration.
const FNV_OFFSET: u64 = 1_469_598_103_934_665_603;
/// Used for mixing folded state into the deterministic FNV-1a-style hashes.
///
/// Every folded value in [`Position::key`] and
/// [`Position::tt_key_from_repetition_key`] is multiplied by this 64-bit FNV
/// prime.
const FNV_PRIME: u64 = 1_099_511_628_211;

/// Used for one piece-on-square hash contribution.
///
/// The table is a deterministic xorshift sequence rather than stored random
/// data, so the crate embeds no blob and the values are reproducible from the
/// source alone.
///
/// # Arguments
///
/// * `piece` - piece occupying the square
/// * `square` - square the piece sits on
///
/// # Returns
///
/// The hash contribution to exclusive-or into the running key.
#[inline]
pub(super) fn piece_square_key(piece: Piece, square: Square) -> u64 {
    PIECE_SQUARE_KEYS[piece.index()][square.index() as usize]
}

/// Used for the Zobrist piece-square words, built at compile time.
///
/// The chain has no runtime input -- it is a fixed xorshift64 seeded with a
/// literal -- so a `const fn` walking the same nesting order emits the same
/// 768 words as the previous `OnceLock`. Only the moment of evaluation moves.
///
/// The win is not the atomic load. Removing the cold initialiser lets the
/// caller inline, which is what took make and unmake from `29.3` to `24.4` ns
/// on Kiwipete. Sizing this with perft would hide it: make/unmake is only
/// about `0.6` ns of a `3.9` ns perft node.
pub(super) static PIECE_SQUARE_KEYS: [[u64; 64]; 12] = build_piece_square_keys();

/// Used for materialising [`PIECE_SQUARE_KEYS`] at compile time.
///
/// # Returns
///
/// The Zobrist words, in piece-major then square order.
const fn build_piece_square_keys() -> [[u64; 64]; 12] {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut built = [[0_u64; 64]; 12];
    let mut piece = 0;
    while piece < 12 {
        let mut square = 0;
        while square < 64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            built[piece][square] = state;
            square += 1;
        }
        piece += 1;
    }
    built
}

/// Splits the placement hash by pawn structure and non-pawn color. Rotations
/// distinguish the pawn colors and the non-pawn kinds within each key.
#[inline]
const fn structure_slot(piece: Piece) -> (usize, u32) {
    match piece.kind {
        PieceKind::Pawn => (0, matches!(piece.color, Color::White) as u32),
        kind => (1 + piece.color.index(), (kind as u32 - 1) * 11),
    }
}

/// `SplitMix64` finalizer used by the existing search correction tables.
#[inline]
const fn mix_structure(board: u64) -> u64 {
    let mut mixed = board;
    mixed ^= mixed >> 30;
    mixed = mixed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed ^= mixed >> 27;
    mixed = mixed.wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

impl Position {
    /// Placement keys for both pawn colors together, then white and black
    /// non-pawns respectively. Search uses these to index evaluation
    /// correction history. All three ignore side to move, castling, en
    /// passant and clocks.
    #[must_use]
    #[inline]
    pub const fn structure_keys(&self) -> [u64; 3] {
        self.structure_keys
    }

    /// Initializes the mixed placement keys once the FEN board is complete.
    pub(super) fn init_structure_keys(&mut self) {
        let mut keys = [0; 3];
        for color in [Color::White, Color::Black] {
            for kind in PieceKind::ALL {
                let piece = Piece::new(color, kind);
                let (slot, rotation) = structure_slot(piece);
                keys[slot] ^= mix_structure(self.piece_bitboard(piece)).rotate_left(rotation);
            }
        }
        self.structure_keys = keys;
    }

    /// Replaces one changed piece kind's contribution after the board writes.
    /// The exact changed-square mask recovers the old bitboard. Mixing the
    /// mask itself would change the key because the finalizer is nonlinear.
    #[inline]
    pub(super) fn update_structure_key(&mut self, piece: Piece, changed: u64) {
        let board = self.piece_bitboard(piece);
        let (slot, rotation) = structure_slot(piece);
        let delta = mix_structure(board ^ changed) ^ mix_structure(board);
        self.structure_keys[slot] ^= delta.rotate_left(rotation);
    }

    /// Used for keying a pawn-structure cache over pawns.
    ///
    /// Maintained incrementally by piece placement and removal, so this is a
    /// field read rather than a board walk.
    ///
    /// Identical colored pawn placement produces the same key regardless of
    /// kings, other pieces, side to move, variant, castling, en passant, or
    /// clocks. Like any finite hash, equality does not prove identical input.
    /// Only pawn-dependent results belong in a cache using this key; king
    /// geometry and non-pawn blockers must be evaluated separately.
    ///
    /// # Returns
    ///
    /// The incremental pawn placement hash.
    #[must_use]
    pub const fn pawn_key(&self) -> u64 {
        self.pawn_key
    }

    /// Used for computing the deterministic repetition key.
    ///
    /// The piece-placement component is maintained incrementally by every
    /// state transition; this call mixes in the side to move, the castling
    /// rights with their rook identities, the variant and the effective
    /// en-passant square. Clocks are excluded, so two positions that differ
    /// only in their halfmove or fullmove counters share a key. An en-passant
    /// square is included only when it enables at least one legal capture.
    /// Inactive castling-rook metadata is ignored. The variant flag remains
    /// part of the key even after all castling rights have been lost.
    ///
    /// This finite hash can collide and contains no repetition history. It
    /// does not by itself establish a draw or distinguish a real position
    /// occurrence from a search-only null move.
    ///
    /// # Returns
    ///
    /// The clock-free FNV-1a-style hash of the repetition-relevant state.
    pub fn key(&self) -> u64 {
        let mut hash = FNV_OFFSET ^ self.piece_key;
        hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= self.side_to_move.index() as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= u64::from(self.castling_rights.bits());
        hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= u64::from(self.chess960);
        hash = hash.wrapping_mul(FNV_PRIME);
        for right in CastlingRight::ALL {
            let value = self.castling_rook_square(right).map_or(64, Square::index);
            hash ^= u64::from(value);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash ^= u64::from(self.en_passant.map_or(64, Square::index));
        hash.wrapping_mul(FNV_PRIME)
    }

    /// Returns the repetition key extended with both exact FEN clocks.
    /// The final en-passant fold uses the legal target in canonical FEN.
    /// Game history and evaluator configuration are the caller's responsibility.
    #[must_use]
    pub fn tt_key(&self) -> u64 {
        self.tt_key_from_repetition_key(self.key())
    }

    /// Used for extending a previously computed repetition key with both FEN
    /// clocks and the canonical en-passant field.
    ///
    /// `repetition_key` must be the value returned by [`Self::key`] for this
    /// position. Search code that already needs the repetition key can use
    /// this helper to avoid hashing the board a second time for the
    /// transposition table.
    ///
    /// # Arguments
    ///
    /// * `repetition_key` - value of [`Self::key`] for this exact position
    ///
    /// # Returns
    ///
    /// The transposition-table key equal to [`Self::tt_key`].
    #[must_use]
    pub fn tt_key_from_repetition_key(&self, repetition_key: u64) -> u64 {
        self.clocked_key(repetition_key, self.en_passant)
    }

    /// Returns the exact-clock key for an evaluator that can inspect
    /// [`Self::double_push_history_square`]. Pass [`Self::key`] for this
    /// position. Ineffective double-push evidence can distinguish inputs
    /// even when the rules position and clocks coincide.
    ///
    /// # Arguments
    ///
    /// * `repetition_key` - value of [`Self::key`] for this exact position
    #[must_use]
    pub fn tt_key_with_history_from_repetition_key(&self, repetition_key: u64) -> u64 {
        self.clocked_key(repetition_key, self.double_push_history)
    }

    fn clocked_key(&self, repetition_key: u64, target: Option<Square>) -> u64 {
        let mut hash = repetition_key;
        hash ^= u64::from(self.halfmove_clock);
        hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= u64::from(self.fullmove_number);
        hash = hash.wrapping_mul(FNV_PRIME);
        hash ^= u64::from(target.map_or(64, Square::index));
        hash.wrapping_mul(FNV_PRIME)
    }
}
