//! Castling rights, rook identities, and Chess960 travel geometry.

use super::Position;
use crate::{Color, Move, Piece, PieceKind, Square};

/// One castling permission. Its discriminant is the rook identity slot.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum CastlingRight {
    /// White may castle toward the kingside rook.
    WhiteKingside,
    /// White may castle toward the queenside rook.
    WhiteQueenside,
    /// Black may castle toward the kingside rook.
    BlackKingside,
    /// Black may castle toward the queenside rook.
    BlackQueenside,
}

impl CastlingRight {
    /// Canonical FEN and position-hash order.
    pub(super) const ALL: [Self; 4] = [
        Self::WhiteKingside,
        Self::WhiteQueenside,
        Self::BlackKingside,
        Self::BlackQueenside,
    ];

    /// The permission for this player and wing.
    #[inline]
    pub const fn for_side(color: Color, kingside: bool) -> Self {
        match (color, kingside) {
            (Color::White, true) => Self::WhiteKingside,
            (Color::White, false) => Self::WhiteQueenside,
            (Color::Black, true) => Self::BlackKingside,
            (Color::Black, false) => Self::BlackQueenside,
        }
    }

    /// The player whose king the right applies to.
    #[inline]
    pub const fn color(self) -> Color {
        match self {
            Self::WhiteKingside | Self::WhiteQueenside => Color::White,
            Self::BlackKingside | Self::BlackQueenside => Color::Black,
        }
    }

    /// Whether the castle uses the rook on the higher-file side of the king.
    #[inline]
    pub const fn is_kingside(self) -> bool {
        matches!(self, Self::WhiteKingside | Self::BlackKingside)
    }

    /// Index into the rook identities in canonical FEN order.
    #[inline]
    pub(super) const fn slot(self) -> usize {
        self as usize
    }

    /// Its bit in the frozen position key and active-rights mask.
    #[inline]
    pub(super) const fn bit(self) -> u8 {
        1 << self.slot()
    }
}

/// A compact mask of the four independent castling permissions.
///
/// The low four bits store the white kingside, white queenside, black
/// kingside, and black queenside permissions in that order. Rook identity is
/// stored separately by [`Position`] because Chess960 rights identify a rook
/// file as well as a side.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct CastlingRights(u8);

impl CastlingRights {
    /// Used for retrieving the raw four-bit permission mask.
    ///
    /// # Returns
    ///
    /// The underlying byte with one bit per castling permission.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether this individual permission remains active.
    #[inline]
    pub const fn contains(self, right: CastlingRight) -> bool {
        self.0 & right.bit() != 0
    }

    /// Whether the player retains either castling permission.
    #[inline]
    pub const fn any_for(self, color: Color) -> bool {
        self.0 & Self::color_mask(color) != 0
    }

    /// Both permission bits for the given player.
    #[inline]
    pub(super) const fn color_mask(color: Color) -> u8 {
        CastlingRight::for_side(color, true).bit() | CastlingRight::for_side(color, false).bit()
    }

    /// Activates the indicated permission when reading FEN.
    #[inline]
    pub(super) fn insert(&mut self, right: CastlingRight) {
        self.0 |= right.bit();
    }

    /// Strips rights discarded by a position transition.
    #[inline]
    pub(super) fn retain(&mut self, keep: u8) {
        self.0 &= keep;
    }
}

impl Position {
    /// Back rank in board coordinates for either castling side.
    pub(super) const fn home_row(color: Color) -> u8 {
        match color {
            Color::White => Square::A1.row(),
            Color::Black => Square::A8.row(),
        }
    }

    /// Used for retrieving the active castling-permission mask.
    #[inline]
    pub const fn castling_rights(&self) -> CastlingRights {
        self.castling_rights
    }

    /// Used for retrieving the rook square identified by one active castling
    /// permission.
    ///
    /// The returned identity is the rook's source square, including for Chess960.
    ///
    /// # Arguments
    ///
    /// * `right` - castling permission to look up
    ///
    /// # Returns
    ///
    /// The rook's source square, or `None` when the permission is inactive.
    #[inline]
    pub fn castling_rook_square(&self, right: CastlingRight) -> Option<Square> {
        if self.castling_rights.contains(right) {
            self.castling_rook(right)
        } else {
            None
        }
    }

    /// Used for retrieving the FIDE-defined final king square for a castle.
    ///
    /// Orthodox castles move the king here; Chess960 castles end here too,
    /// although Janus encodes their move as king-to-rook.
    ///
    /// # Arguments
    ///
    /// * `color` - castling player
    /// * `kingside` - `true` for kingside, `false` for queenside
    ///
    /// # Returns
    ///
    /// The g- or c-file destination on the player's home rank.
    #[must_use]
    pub const fn castle_king_target(color: Color, kingside: bool) -> Square {
        match (color, kingside) {
            (Color::White, true) => Square::G1,
            (Color::White, false) => Square::C1,
            (Color::Black, true) => Square::G8,
            (Color::Black, false) => Square::C8,
        }
    }

    /// Used for retrieving the FIDE-defined final rook square for a castle.
    ///
    /// # Arguments
    ///
    /// * `color` - castling player
    /// * `kingside` - `true` for kingside, `false` for queenside
    ///
    /// # Returns
    ///
    /// The f- or d-file destination on the player's home rank.
    pub(super) fn castle_rook_target(color: Color, kingside: bool) -> Square {
        match (color, kingside) {
            (Color::White, true) => Square::F1,
            (Color::White, false) => Square::D1,
            (Color::Black, true) => Square::F8,
            (Color::Black, false) => Square::D8,
        }
    }

    /// Used for retrieving the source square of the rook identified by an
    /// active or lost right.
    ///
    /// # Arguments
    ///
    /// * `right` - castling permission
    ///
    /// # Returns
    ///
    /// The recorded rook square, or `None` when no rook identity was recorded for it.
    pub(super) fn castling_rook(&self, right: CastlingRight) -> Option<Square> {
        self.castling_rooks[right.slot()]
    }

    /// Used for retrieving the internal move destination for the requested
    /// castling right.
    ///
    /// Orthodox moves target the king destination; Chess960 moves target the
    /// participating rook so even stationary-king castles remain
    /// representable.
    ///
    /// # Arguments
    ///
    /// * `right` - castling permission
    ///
    /// # Returns
    ///
    /// The internal destination square, or `None` when a Chess960 right has
    /// no recorded rook.
    pub(super) fn castle_move_target(&self, right: CastlingRight) -> Option<Square> {
        let color = right.color();
        let kingside = right.is_kingside();
        if self.chess960 {
            self.castling_rook(right)
        } else {
            Some(Self::castle_king_target(color, kingside))
        }
    }

    /// Used for deriving the final king square and post-castle occupancy of a
    /// castle without mutating or cloning the position.
    ///
    /// Both castling participants are lifted from their source squares and
    /// placed on their FIDE destinations, yielding the exact occupancy a
    /// completed castle produces. The returned occupancy lets a caller probe
    /// the king's final-square safety with an attack scan instead of a full
    /// make/unmake on a working clone. Overlapping source and destination
    /// squares — reachable only in Chess960 — resolve correctly because the
    /// sources are cleared before the destinations are set.
    ///
    /// # Arguments
    ///
    /// * `right` - castling permission identifying the castle
    ///
    /// # Returns
    ///
    /// `Some((king_to, occupancy))` where `king_to` is the FIDE king
    /// destination and `occupancy` is the full-board occupancy after the
    /// castle, or `None` when the rook source is absent.
    pub(super) fn castle_destination_and_occupancy(
        &self,
        right: CastlingRight,
    ) -> Option<(Square, u64)> {
        let color = right.color();
        let kingside = right.is_kingside();
        let king_from = self.king_square(color);
        let rook_from = self.castling_rook(right)?;
        let king_to = Self::castle_king_target(color, kingside);
        let rook_to = Self::castle_rook_target(color, kingside);
        let occupancy = (self.occupancy() & !king_from.bit() & !rook_from.bit())
            | king_to.bit()
            | rook_to.bit();
        Some((king_to, occupancy))
    }

    /// Used for identifying an internally encoded castle under the active
    /// rights.
    ///
    /// # Arguments
    ///
    /// * `piece` - piece occupying the move's source square
    /// * `target` - move destination square
    ///
    /// # Returns
    ///
    /// The matched permission, or `None` when the mover is not a king or
    /// no active right targets `target`.
    pub(super) fn castle_right_for_move(
        &self,
        piece: Piece,
        target: Square,
    ) -> Option<CastlingRight> {
        if piece.kind != PieceKind::King {
            return None;
        }
        for kingside in [true, false] {
            let right = CastlingRight::for_side(piece.color, kingside);
            if self.castling_rights.contains(right)
                && self.castle_move_target(right) == Some(target)
            {
                return Some(right);
            }
        }
        None
    }

    /// Used for testing whether `mv` encodes castling under the active
    /// rights.
    ///
    /// # Arguments
    ///
    /// * `mv` - candidate move to classify
    ///
    /// # Returns
    ///
    /// `true` when the source holds a king whose destination matches an
    /// active castling right's internal target.
    pub fn is_castling_move(&self, mv: Move) -> bool {
        self.piece_at(mv.from())
            .and_then(|piece| self.castle_right_for_move(piece, mv.to()))
            .is_some()
    }

    /// Used for checking Chess960-aware king and rook travel paths for
    /// blockers.
    ///
    /// # Arguments
    ///
    /// * `right` - castling permission to examine
    ///
    /// # Returns
    ///
    /// `true` when the recorded rook is present and both inclusive travel
    /// paths hold no piece other than the castling king and rook.
    pub(super) fn castle_path_is_clear(&self, right: CastlingRight) -> bool {
        let color = right.color();
        let kingside = right.is_kingside();
        let king_from = self.king_square(color);
        let Some(rook_from) = self.castling_rook(right) else {
            return false;
        };
        if self.piece_at(rook_from) != Some(Piece::new(color, PieceKind::Rook)) {
            return false;
        }
        let king_to = Self::castle_king_target(color, kingside);
        let rook_to = Self::castle_rook_target(color, kingside);
        self.horizontal_path_empty(king_from, king_to, king_from, rook_from)
            && self.horizontal_path_empty(rook_from, rook_to, king_from, rook_from)
    }

    /// Used for checking an inclusive same-rank path while ignoring two
    /// participating pieces.
    ///
    /// # Arguments
    ///
    /// * `from` - one end of the path
    /// * `to` - other end of the path
    /// * `allowed_one` - first square whose occupant is ignored
    /// * `allowed_two` - second square whose occupant is ignored
    ///
    /// # Returns
    ///
    /// `true` when both ends share a row and no non-ignored square in the
    /// inclusive file range is occupied.
    ///
    /// # Panics
    ///
    /// Panics if a file/row pair fails to form a square, which the inclusive
    /// on-board range never produces.
    fn horizontal_path_empty(
        &self,
        from: Square,
        to: Square,
        allowed_one: Square,
        allowed_two: Square,
    ) -> bool {
        if from.row() != to.row() {
            return false;
        }
        let low = from.file().min(to.file());
        let high = from.file().max(to.file());
        for file in low..=high {
            let Some(square) = Square::from_file_row(file, from.row()) else {
                return false;
            };
            if square != allowed_one && square != allowed_two && self.piece_at(square).is_some() {
                return false;
            }
        }
        true
    }
}
