//! Position-aware conversion between UCI text and legal moves.

use super::Position;
use crate::{CoreError, Move, Piece, PieceKind};
use core::fmt;

impl Position {
    /// Used for formatting one legal move using orthodox or UCI Chess960
    /// castling notation.
    ///
    /// The internal encoding follows the position's FEN-derived variant.
    /// With `UCI_Chess960` enabled, a castle targets the rook source square.
    /// With the option off, it targets the king's final square if the king
    /// travels at least two files. Shorter castles use the rook source so
    /// their text can be replayed even when the FEN alone selects Chess960.
    ///
    /// Non-castling moves, and moves whose source is empty, use [`Move`]'s
    /// ordinary long-algebraic formatting.
    ///
    /// # Arguments
    ///
    /// * `mv` - move in the position's internal encoding
    /// * `uci_chess960` - whether the consumer expects king-to-rook castles
    ///
    /// # Returns
    ///
    /// The long-algebraic move text in the requested convention.
    #[must_use]
    pub fn uci_move_string(&self, mv: Move, uci_chess960: bool) -> String {
        self.uci_move_display(mv, uci_chess960).to_string()
    }

    /// Used for formatting a move directly into a text sink without allocating a string.
    ///
    /// Uses the same castling convention as [`Self::uci_move_string`]. The
    /// returned value owns its notation snapshot, so later position changes
    /// cannot affect its text. It exposes formatting only: notation targets
    /// need not be legal destinations in the position's internal encoding.
    /// This function does not validate move legality.
    ///
    /// # Arguments
    ///
    /// * `mv` - move in the position's internal encoding
    /// * `uci_chess960` - whether castling text targets the rook's source
    ///
    /// # Returns
    ///
    /// An allocation-free display value with the selected long-algebraic text.
    #[must_use]
    pub fn uci_move_display(&self, mv: Move, uci_chess960: bool) -> impl fmt::Display {
        let Some(piece) = self.piece_at(mv.from()) else {
            return mv;
        };
        let Some(right) = self.castle_right_for_move(piece, mv.to()) else {
            return mv;
        };
        let king_target = Self::castle_king_target(piece.color, right.is_kingside());
        let target = if uci_chess960 || mv.from().file().abs_diff(king_target.file()) < 2 {
            self.castling_rook(right).unwrap_or(mv.to())
        } else {
            king_target
        };
        Move::new(mv.from(), target, None)
    }

    /// Used for resolving a UCI move against this position while requiring
    /// it to be legal.
    ///
    /// For Chess960, both king-to-rook UCI notation and king-to-final-square
    /// notation are accepted; the returned value uses king-to-rook encoding.
    /// An exact legal encoding takes precedence over a castle alias. The
    /// context-free text parser rejects identical source/destination squares,
    /// so a stationary-king castle must use king-to-rook notation.
    /// Castle aliases cannot carry a promotion suffix; genuine promotions
    /// must match the legal move's complete encoding.
    ///
    /// # Arguments
    ///
    /// * `text` - long-algebraic UCI move text
    ///
    /// # Returns
    ///
    /// The matching legal move in the internal encoding.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the text is not a well-formed
    /// long-algebraic move or does not identify a legal move in this
    /// position.
    pub fn parse_uci_move(&self, text: &str) -> Result<Move, CoreError> {
        self.parse_uci_move_with_buffer(text, &mut Vec::new())
    }

    /// Used for resolving a legal UCI move while reusing caller-owned move storage.
    ///
    /// Uses the same legality and Chess960 alias rules as [`Self::parse_uci_move`].
    /// Well-formed text replaces `legal` with this position's legal moves, so a
    /// buffer may be reused across positions without retaining stale moves.
    /// Malformed text leaves the buffer unchanged. Its allocation stays with the
    /// caller for subsequent requests; no previous contents are trusted.
    ///
    /// # Arguments
    ///
    /// * `text` - long-algebraic UCI move text
    /// * `legal` - scratch move buffer, cleared and refilled after text parsing
    ///
    /// # Returns
    ///
    /// The matching legal move in the internal encoding.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] for malformed text or a move illegal in this position.
    pub fn parse_uci_move_with_buffer(
        &self,
        text: &str,
        legal: &mut Vec<Move>,
    ) -> Result<Move, CoreError> {
        let parsed = text.parse::<Move>()?;
        self.legal_moves_into(legal);
        self.resolve_legal_uci_move(text, parsed, legal)
    }

    /// Used for resolving several UCI texts against this unchanged position.
    ///
    /// Results follow input order, including duplicates and individual errors;
    /// an invalid entry does not stop later entries. Resolution uses the same
    /// legality and Chess960 alias rules as [`Self::parse_uci_move`].
    ///
    /// The iterator borrows this position, preventing mutation while its legal
    /// moves are cached. It generates that list once, on the first well-formed
    /// text, and owns it until dropped; empty or entirely malformed input never
    /// generates moves. Texts are consumed lazily without retaining copies.
    ///
    /// # Arguments
    ///
    /// * `texts` - long-algebraic UCI texts for this one position
    ///
    /// # Returns
    ///
    /// An iterator yielding a legal internal move or [`CoreError`] for each
    /// malformed or illegal text. Advancing it does not change the position.
    pub fn parse_uci_moves<'a>(
        &'a self,
        texts: impl Iterator<Item = &'a str> + 'a,
    ) -> impl Iterator<Item = Result<Move, CoreError>> + 'a {
        let mut legal = None;
        texts.map(move |text| {
            let parsed = text.parse::<Move>()?;
            self.resolve_legal_uci_move(
                text,
                parsed,
                legal.get_or_insert_with(|| self.legal_moves()),
            )
        })
    }

    /// Used for matching parsed UCI text against legal moves generated for this position.
    ///
    /// Callers must supply this exact position's complete legal list and the
    /// move parsed from `text`. Exact encodings win over Chess960 aliases;
    /// failure preserves the diagnostic's original spelling.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when no legal encoding or castle alias matches.
    fn resolve_legal_uci_move(
        &self,
        text: &str,
        parsed: Move,
        legal: &[Move],
    ) -> Result<Move, CoreError> {
        if legal.contains(&parsed) {
            return Ok(parsed);
        }
        if self.chess960 && parsed.promotion().is_none() {
            let piece = self.piece_at(parsed.from());
            if piece == Some(Piece::new(self.side_to_move, PieceKind::King)) {
                for &mv in legal {
                    if mv.from() != parsed.from() || mv.promotion().is_some() {
                        continue;
                    }
                    let king = Piece::new(self.side_to_move, PieceKind::King);
                    let Some(right) = self.castle_right_for_move(king, mv.to()) else {
                        continue;
                    };
                    let kingside = right.is_kingside();
                    if parsed.to() == Self::castle_king_target(self.side_to_move, kingside) {
                        return Ok(mv);
                    }
                }
            }
        }
        Err(CoreError::new(format!("illegal move in position: {text}")))
    }
}
