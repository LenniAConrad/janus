//! Repair optional GUI metadata through the strict parser and shared rule checks.
//!
//! Board contents and clocks still pass the strict FEN validator. Castling
//! permissions are tested separately so stale rights can be dropped without
//! repairing pieces. En-passant uses the same legality test as repetition keys.

use super::{CastlingRight, CastlingRights, CoreError, Position, Square};

impl Position {
    /// Parse GUI FEN input, returning the position and one message per repair.
    ///
    /// Four to six fields are accepted. Missing clocks default to `0 1`, and a
    /// zero fullmove number becomes one. Castling flags may be reordered;
    /// permissions without their home king or rook are dropped. A syntactically
    /// valid en-passant square is cleared unless some legal capture can use it.
    /// Rook-file letters select Chess960, as in [`Self::from_fen_in_variant`].
    ///
    /// Diagnostics describe accepted repairs only; callers should emit them once
    /// after installing the entire requested position and any replayed moves.
    /// At most six borrowed field slots and four castling flags are retained.
    ///
    /// # Errors
    ///
    /// Rejects malformed fields, duplicate castling sides, invalid clock values
    /// other than fullmove zero, and every board invariant rejected by the
    /// strict parser apart from the documented repairs.
    pub fn from_fen_tolerant_in_variant(
        fen: &str,
        chess960: bool,
    ) -> Result<(Self, Vec<String>), CoreError> {
        let mut fields = fen.split_whitespace();
        let count = fields.clone().count();
        if !(4..=6).contains(&count) {
            return Err(CoreError::new(format!(
                "FEN must have four to six fields, got {count}: {fen}"
            )));
        }
        let [placement, active, castling, ep, halfmove, fullmove] =
            std::array::from_fn(|_| fields.next().unwrap_or_default());
        let mut repairs = Vec::new();
        let halfmove = if count < 5 {
            repairs.push("missing halfmove clock; using 0".to_owned());
            "0"
        } else {
            halfmove
        };
        let fullmove = if count < 6 {
            repairs.push("missing fullmove number; using 1".to_owned());
            "1"
        } else if fullmove.bytes().all(|byte| byte == b'0') {
            repairs.push("fullmove number 0; using 1".to_owned());
            "1"
        } else {
            fullmove
        };
        let chess960 = chess960
            || castling
                .bytes()
                .any(|ch| matches!(ch, b'A'..=b'H' | b'a'..=b'h'));
        let mut position = Self::from_fen_in_variant(
            &format!("{placement} {active} - - {halfmove} {fullmove}"),
            chess960,
        )?;
        position.repair_castling(castling, &mut repairs)?;
        if ep != "-" {
            position.en_passant = Some(ep.parse::<Square>()?);
            if position.validate_en_passant().is_err()
                || super::movegen::legal_en_passant(
                    &position,
                    position.side_to_move,
                    position.en_passant,
                )
                .is_none()
            {
                position.en_passant = None;
                repairs.push(format!("uncapturable en-passant square {ep}; cleared"));
            }
            position.double_push_history = position.en_passant;
        }
        position.validate_fen()?;
        Ok((position, repairs))
    }

    /// Install valid castling flags in any order, recording dropped stale ones.
    ///
    /// Each flag passes the strict dialect parser and castling validator on a
    /// disposable copy. Only validated state is adopted. The seen-side mask also
    /// includes dropped flags, so duplicates cannot be hidden by stale metadata.
    ///
    /// # Errors
    ///
    /// Rejects unknown characters, mixed dashes, more than four flags, duplicate
    /// sides, or missing kings. The board has already passed strict validation.
    fn repair_castling(&mut self, text: &str, repairs: &mut Vec<String>) -> Result<(), CoreError> {
        if text == "-" {
            return Ok(());
        }
        if text.is_empty() || text.len() > 4 {
            return Err(CoreError::new(format!("invalid castling field: {text}")));
        }
        let mut seen = CastlingRights::default();
        let mut previous = 0;
        let mut reordered = false;
        for ch in text.chars() {
            if text.chars().filter(|&candidate| candidate == ch).count() > 1 {
                return Err(CoreError::new(format!("duplicate castling flag: {text}")));
            }
            let right = match ch {
                'K' => CastlingRight::WhiteKingside,
                'Q' => CastlingRight::WhiteQueenside,
                'k' => CastlingRight::BlackKingside,
                'q' => CastlingRight::BlackQueenside,
                'A'..='H' | 'a'..='h' => {
                    let color = if ch.is_ascii_uppercase() {
                        super::Color::White
                    } else {
                        super::Color::Black
                    };
                    let king = self.king_square(color);
                    let file = ch.to_ascii_lowercase() as u8 - b'a';
                    if file == king.file() {
                        repairs.push(format!("stale castling right {ch}; dropped"));
                        continue;
                    }
                    CastlingRight::for_side(color, file > king.file())
                }
                _ => return Err(CoreError::new(format!("invalid castling character: {ch}"))),
            };
            if seen.contains(right) {
                return Err(CoreError::new(format!("duplicate castling side: {text}")));
            }
            seen.insert(right);
            reordered |= right.slot() < previous;
            previous = right.slot();
            let mut probe = self.clone();
            if probe.parse_castling(&ch.to_string()).is_ok() && probe.validate_castling().is_ok() {
                *self = probe;
            } else {
                repairs.push(format!("stale castling right {ch}; dropped"));
            }
        }
        if reordered {
            repairs.push("castling rights reordered".to_owned());
        }
        Ok(())
    }
}
