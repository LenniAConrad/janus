//! Strict FEN parsing, validation, and serialization.

use super::{CastlingRight, Position};
use crate::{Color, CoreError, Piece, PieceKind, Square};
use core::fmt::Write as _;

/// Used for bounding each color's army to the number of pieces reachable from
/// an orthodox or Chess960 initial position.
const MAX_ARMY_PIECES: u32 = 16;
/// Used for deriving how many promotions a color's missing pawns can explain.
const INITIAL_PAWNS: u32 = 8;
/// Used for counting non-pawn material beyond the unpromoted initial army.
///
/// Each excess knight, bishop, rook, or queen consumes one missing pawn's
/// promotion allowance.
const INITIAL_PROMOTION_TARGETS: [(PieceKind, u32); 4] = [
    (PieceKind::Knight, 2),
    (PieceKind::Bishop, 2),
    (PieceKind::Rook, 2),
    (PieceKind::Queen, 1),
];

/// Used for constructing the orthodox initial chess position.
///
/// Six-field FEN consumed by [`Position::start`] and available to callers
/// that need the canonical starting string.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    /// Used for parsing a strict four- or six-field FEN.
    ///
    /// Castling accepts canonical `KQkq` notation for orthodox chess and
    /// Shredder-FEN rook-file letters for Chess960, which X-FEN may mix with
    /// `KQkq` letters naming the outermost rook on their side. Four-field
    /// input defaults the clocks to `0 1`. The resulting position must contain
    /// exactly one king per color and must not leave the side that just moved
    /// in check.
    /// A valid target records evidence of a double push for history encoders.
    /// The rules target is present only if a pawn can legally capture there.
    /// The caller supplies any repetition history separately.
    ///
    /// # Arguments
    ///
    /// * `fen` - whitespace-separated FEN text with four or six fields
    ///
    /// # Returns
    ///
    /// The fully validated parsed position.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when any field is malformed or violates a
    /// validated position invariant, including piece counts, pawn placement,
    /// castling-rook identity, and en-passant consistency.
    ///
    /// # Examples
    ///
    /// ```
    /// use janus_core::{Color, Position, START_FEN};
    ///
    /// assert_eq!(Position::from_fen(START_FEN)?, Position::start());
    ///
    /// // Four fields are enough; the clocks default to `0 1`.
    /// let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -";
    /// let kiwipete = Position::from_fen(fen)?;
    /// assert_eq!(kiwipete.side_to_move(), Color::White);
    /// assert_eq!(kiwipete.to_fen(), format!("{fen} 0 1"));
    ///
    /// // A board without kings is refused, not repaired.
    /// assert!(Position::from_fen("8/8/8/8/8/8/8/8 w - - 0 1").is_err());
    /// # Ok::<(), janus_core::CoreError>(())
    /// ```
    pub fn from_fen(fen: &str) -> Result<Self, CoreError> {
        Self::from_fen_in_variant(fen, false)
    }

    /// Used for parsing a FEN in the dialect a UCI session selected with
    /// `UCI_Chess960`.
    ///
    /// With `chess960` clear this is exactly [`Self::from_fen`]. With it set
    /// the position is Chess960 whatever its castling field says, which is what
    /// makes a session's own castle notation readable back: a Chess960 session
    /// prints castles king-to-rook, and a position parsed as orthodox refuses
    /// them. Canonical `KQkq` letters then follow X-FEN and name the outermost
    /// rook on that side of the king, so the king need not stand on the
    /// e-file; rook-file letters are read exactly as [`Self::from_fen`] reads
    /// them.
    /// Fields borrow the input in six stack slots; excess fields are counted
    /// for diagnostics without retaining an input-sized token collection.
    ///
    /// # Arguments
    ///
    /// * `fen` - whitespace-separated FEN text with four or six fields
    /// * `chess960` - whether the session plays Chess960
    ///
    /// # Returns
    ///
    /// The fully validated parsed position.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] under the same conditions as [`Self::from_fen`],
    /// and, in Chess960, when a `KQkq` letter names a side of the king with no
    /// rook on the home rank.
    pub fn from_fen_in_variant(fen: &str, chess960: bool) -> Result<Self, CoreError> {
        let mut fields = fen.split_whitespace();
        let field_count = fields.clone().count();
        if field_count != 4 && field_count != 6 {
            return Err(CoreError::new(format!(
                "FEN must have four or six fields, got {field_count}: {fen}"
            )));
        }
        let [placement, active, castling, en_passant, halfmove, fullmove] =
            std::array::from_fn(|_| fields.next().unwrap_or_default());

        let mut position = Self::empty();
        position.chess960 = chess960;
        position.parse_placement(placement)?;
        position.side_to_move = match active {
            "w" => Color::White,
            "b" => Color::Black,
            value => return Err(CoreError::new(format!("invalid FEN active color: {value}"))),
        };
        position.parse_castling(castling)?;
        position.en_passant = if en_passant == "-" {
            None
        } else {
            Some(en_passant.parse::<Square>()?)
        };
        if field_count == 6 {
            position.halfmove_clock = parse_clock(halfmove, "halfmove clock")?;
            position.fullmove_number = parse_clock(fullmove, "fullmove number")?;
            if position.fullmove_number == 0 {
                return Err(CoreError::new("fullmove number must be positive"));
            }
        }
        position.validate_fen()?;
        position.double_push_history = position.en_passant;
        position.en_passant =
            super::movegen::legal_en_passant(&position, position.side_to_move, position.en_passant);
        position.init_structure_keys();
        Ok(position)
    }

    /// Used for parsing the eight slash-separated FEN ranks into synchronized
    /// storage.
    ///
    /// Digits encode runs of empty squares and may not repeat back to back;
    /// piece letters are placed through the `put` primitive so every board
    /// index stays synchronized. Rank slices borrow the input; their count is
    /// checked before any placement mutation.
    ///
    /// # Arguments
    ///
    /// * `placement` - first FEN field describing the board contents
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the rank count, a digit run, a piece
    /// letter, or a rank width is malformed.
    fn parse_placement(&mut self, placement: &str) -> Result<(), CoreError> {
        let ranks = placement.split('/');
        if ranks.clone().count() != 8 {
            return Err(CoreError::new("FEN placement must contain eight ranks"));
        }
        for (row, rank) in ranks.enumerate() {
            let mut file = 0_u8;
            let mut previous_digit = false;
            for ch in rank.chars() {
                if let Some(empty) = ch.to_digit(10) {
                    if !(1..=8).contains(&empty) || previous_digit {
                        return Err(CoreError::new(format!("invalid FEN rank: {rank}")));
                    }
                    file = file
                        .checked_add(empty as u8)
                        .ok_or_else(|| CoreError::new(format!("invalid FEN rank: {rank}")))?;
                    previous_digit = true;
                    continue;
                }
                let piece = Piece::from_fen(ch)
                    .ok_or_else(|| CoreError::new(format!("invalid FEN piece: {ch}")))?;
                if file >= 8 {
                    return Err(CoreError::new(format!("FEN rank is too wide: {rank}")));
                }
                let square = Square::from_file_row(file, row as u8).ok_or_else(|| {
                    CoreError::new(format!("FEN square is off the board: {rank}"))
                })?;
                self.put(piece, square);
                file += 1;
                previous_digit = false;
            }
            if file != 8 {
                return Err(CoreError::new(format!(
                    "FEN rank width is {file}, expected 8: {rank}"
                )));
            }
        }
        Ok(())
    }

    /// Used for parsing orthodox or Shredder-FEN castling rights and rook
    /// identities.
    ///
    /// Canonical `KQkq` subsets keep orthodox semantics with fixed corner
    /// rooks. Rook-file letters switch the position to Chess960: white
    /// entries must precede black entries, a kingside entry must precede its
    /// queenside partner, and each side of each color may appear only once.
    /// A `KQkq` letter among rook-file letters is X-FEN for the outermost
    /// rook on its side, so it reads as that rook's file letter. X-FEN writes
    /// a file letter only for an inner castling rook, so a field such as `Gkq`
    /// mixes the two forms (`JAN-UCI-030`).
    ///
    /// # Arguments
    ///
    /// * `text` - third FEN field, with `-` meaning no rights
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] for empty or non-canonical fields, unknown
    /// characters, misordered or duplicate Chess960 entries, a missing king,
    /// a rook sharing the king's file, or a mixed-in `KQkq` letter whose side
    /// has no rook on the home rank.
    pub(super) fn parse_castling(&mut self, text: &str) -> Result<(), CoreError> {
        if text == "-" {
            return Ok(());
        }
        if text.is_empty() || text.contains('-') {
            return Err(CoreError::new(format!("invalid castling field: {text}")));
        }

        if text.chars().all(|ch| matches!(ch, 'K' | 'Q' | 'k' | 'q')) {
            let canonical = ['K', 'Q', 'k', 'q']
                .into_iter()
                .filter(|&candidate| text.contains(candidate));
            if !canonical.eq(text.chars()) {
                return Err(CoreError::new(format!(
                    "non-canonical castling field: {text}"
                )));
            }
            for ch in text.chars() {
                let (right, rook) = match ch {
                    'K' => (CastlingRight::WhiteKingside, Square::H1),
                    'Q' => (CastlingRight::WhiteQueenside, Square::A1),
                    'k' => (CastlingRight::BlackKingside, Square::H8),
                    'q' => (CastlingRight::BlackQueenside, Square::A8),
                    _ => unreachable!(),
                };
                let rook = if self.chess960 {
                    self.outermost_castling_rook(right)?
                } else {
                    rook
                };
                self.castling_rights.insert(right);
                self.castling_rooks[right.slot()] = Some(rook);
            }
            return Ok(());
        }

        self.chess960 = true;
        let mut seen_black = false;
        let mut seen_white_queenside = false;
        let mut seen_black_queenside = false;
        for ch in text.chars() {
            // X-FEN: a `KQkq` letter here names the outermost rook on its
            // side, so it is read as that rook's file letter and then passes
            // the same order, duplicate and king-file checks.
            let ch = match ch {
                'K' | 'Q' | 'k' | 'q' => {
                    let right = match ch {
                        'K' => CastlingRight::WhiteKingside,
                        'Q' => CastlingRight::WhiteQueenside,
                        'k' => CastlingRight::BlackKingside,
                        _ => CastlingRight::BlackQueenside,
                    };
                    let base = if ch.is_ascii_uppercase() { b'A' } else { b'a' };
                    char::from(base + self.outermost_castling_rook(right)?.file())
                }
                other => other,
            };
            let (color, file) = if ('A'..='H').contains(&ch) {
                if seen_black {
                    return Err(CoreError::new(format!(
                        "invalid Chess960 castling order: {text}; White's rook files come \
                         before Black's"
                    )));
                }
                (Color::White, ch as u8 - b'A')
            } else if ('a'..='h').contains(&ch) {
                seen_black = true;
                (Color::Black, ch as u8 - b'a')
            } else {
                return Err(CoreError::new(format!("invalid castling character: {ch}")));
            };
            let king = self.fen_castling_king(color)?;
            if file == king.file() {
                return Err(CoreError::new("Chess960 rook cannot share the king file"));
            }
            let kingside = file > king.file();
            if color == Color::White && !kingside {
                seen_white_queenside = true;
            } else if color == Color::White && seen_white_queenside {
                return Err(CoreError::new(format!(
                    "invalid Chess960 castling order: {text}; the kingside rook file comes \
                     before the queenside one"
                )));
            } else if color == Color::Black && !kingside {
                seen_black_queenside = true;
            } else if color == Color::Black && seen_black_queenside {
                return Err(CoreError::new(format!(
                    "invalid Chess960 castling order: {text}; the kingside rook file comes \
                     before the queenside one"
                )));
            }
            let right = CastlingRight::for_side(color, kingside);
            if self.castling_rights.contains(right) {
                return Err(CoreError::new(format!(
                    "duplicate Chess960 castling side: {text}"
                )));
            }
            let row = if color == Color::White { 7 } else { 0 };
            self.castling_rights.insert(right);
            self.castling_rooks[right.slot()] = Square::from_file_row(file, row);
        }
        Ok(())
    }

    /// Reads the staged king square after checking its bitboard is nonempty.
    ///
    /// Castling parsing precedes the final king count check so malformed FENs
    /// keep their existing diagnostic order.
    fn fen_castling_king(&self, color: Color) -> Result<Square, CoreError> {
        if self.piece_bitboard(Piece::new(color, PieceKind::King)) == 0 {
            return Err(CoreError::new("Chess960 castling requires a king"));
        }
        Ok(self.king_square(color))
    }

    /// Used for resolving an X-FEN `KQkq` letter in a Chess960 position to the
    /// outermost rook on that side of the king.
    ///
    /// # Arguments
    ///
    /// * `right` - the castling right the letter names
    ///
    /// # Returns
    ///
    /// The home-rank square of the rook farthest from the king on that side.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the color has no king, or no rook of its own
    /// color on the home rank on that side of the king.
    fn outermost_castling_rook(&self, right: CastlingRight) -> Result<Square, CoreError> {
        let color = right.color();
        let king = self.fen_castling_king(color)?;
        let row = if color == Color::White { 7 } else { 0 };
        let rook = Piece::new(color, PieceKind::Rook);
        let kingside = right.is_kingside();
        let holds_rook = |file: &u8| {
            Square::from_file_row(*file, row)
                .is_some_and(|square| self.piece_at(square) == Some(rook))
        };
        let file = if kingside {
            ((king.file() + 1)..8).rev().find(holds_rook)
        } else {
            (0..king.file()).find(holds_rook)
        };
        file.and_then(|file| Square::from_file_row(file, row))
            .ok_or_else(|| {
                CoreError::new(format!(
                    "Chess960 castling right names the {} side, which has no rook on the home \
                     rank",
                    if kingside { "king" } else { "queen" }
                ))
            })
    }

    /// Used for validating cross-field rules after all FEN fields have been
    /// parsed.
    ///
    /// Checks exactly one king per color, reachable army and promotion counts,
    /// at most eight pawns per color, no pawns on rank one or eight, and that
    /// the side not to move is not in check, then delegates to the castling and
    /// en-passant validators.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when any validated invariant fails.
    pub(super) fn validate_fen(&self) -> Result<(), CoreError> {
        for color in [Color::White, Color::Black] {
            if self
                .piece_bitboard(Piece::new(color, PieceKind::King))
                .count_ones()
                != 1
            {
                return Err(CoreError::new(format!("FEN must contain one {color} king")));
            }
            let piece_count = self.color_occupancy(color).count_ones();
            if piece_count > MAX_ARMY_PIECES {
                return Err(CoreError::new(format!(
                    "FEN has {piece_count} {color} pieces; limit is {MAX_ARMY_PIECES}"
                )));
            }
            let pawn_count = self
                .piece_bitboard(Piece::new(color, PieceKind::Pawn))
                .count_ones();
            if pawn_count > INITIAL_PAWNS {
                return Err(CoreError::new(format!("FEN has too many {color} pawns")));
            }
            let promotion_count = INITIAL_PROMOTION_TARGETS
                .into_iter()
                .map(|(kind, initial)| {
                    self.piece_bitboard(Piece::new(color, kind))
                        .count_ones()
                        .saturating_sub(initial)
                })
                .sum::<u32>();
            let promotion_budget = INITIAL_PAWNS - pawn_count;
            if promotion_count > promotion_budget {
                return Err(CoreError::new(format!(
                    "FEN has {promotion_count} excess {color} pieces but only {promotion_budget} missing pawns"
                )));
            }
        }
        let back_ranks = 0xff_u64 | (0xff_u64 << 56);
        let pawns = self.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn))
            | self.piece_bitboard(Piece::new(Color::Black, PieceKind::Pawn));
        if pawns & back_ranks != 0 {
            return Err(CoreError::new("pawns may not occupy rank one or eight"));
        }
        // A legal FEN cannot leave the player who just moved in check.
        if self.in_check(self.side_to_move.opposite()) {
            return Err(CoreError::new("side not to move is in check"));
        }
        self.validate_castling()?;
        self.validate_en_passant()?;
        Ok(())
    }

    /// Used for validating active castling rights against the king and
    /// recorded rooks.
    ///
    /// Every active right must name a rook square that holds a same-colored
    /// rook on the shared home rank, on the correct side of the king;
    /// orthodox positions additionally require the king on its e-file home
    /// square.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] describing the first violated castling
    /// invariant.
    pub(super) fn validate_castling(&self) -> Result<(), CoreError> {
        for right in CastlingRight::ALL {
            if !self.castling_rights.contains(right) {
                continue;
            }
            let index = right.slot();
            let rook_square = self.castling_rooks[index]
                .ok_or_else(|| CoreError::new("castling right has no rook square"))?;
            let color = right.color();
            if self.piece_at(rook_square) != Some(Piece::new(color, PieceKind::Rook)) {
                return Err(CoreError::new(format!(
                    "castling rook missing on {rook_square}"
                )));
            }
            let king = self.king_square(color);
            let home_row = if color == Color::White { 7 } else { 0 };
            if king.row() != home_row || rook_square.row() != home_row {
                return Err(CoreError::new(
                    "castling king and rook must be on their home rank",
                ));
            }
            let kingside = right.is_kingside();
            if (kingside && rook_square.file() <= king.file())
                || (!kingside && rook_square.file() >= king.file())
            {
                return Err(CoreError::new(
                    "castling rook is on the wrong side of its king",
                ));
            }
            if !self.chess960 {
                let expected = if color == Color::White {
                    Square::E1
                } else {
                    Square::E8
                };
                if king != expected {
                    // Naming the accepted dialect, because this is what a GUI
                    // sending X-FEN gets: `KQkq` is orthodox notation, and a
                    // Chess960 position whose king has left the e-file must
                    // name its rooks by file. Without the second sentence the
                    // operator is told the request is wrong but not what a
                    // right one looks like.
                    return Err(CoreError::new(
                        "orthodox castling king is not on the e-file; Chess960 rights use \
                         Shredder-FEN rook-file letters, kingside before queenside and \
                         White before Black (for example GEge), or X-FEN KQkq once the \
                         position is parsed as Chess960 (UCI_Chess960)",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Used for validating that the en-passant target describes a
    /// just-passed pawn.
    ///
    /// The target must be empty and on rank six when white is to move or
    /// rank three when black is to move, and the enemy pawn that just made
    /// the double push must stand on the square beyond the target. The pawn's
    /// two-rank origin on the other side of the target must be empty.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the target is occupied, lies on the wrong
    /// rank, points off the board, has no passed pawn behind it, or has an
    /// occupied pawn origin.
    pub(super) fn validate_en_passant(&self) -> Result<(), CoreError> {
        let Some(target) = self.en_passant else {
            return Ok(());
        };
        if self.piece_at(target).is_some() {
            return Err(CoreError::new("en-passant target is occupied"));
        }
        let (rank, pawn_offset, pawn_color) = match self.side_to_move {
            Color::White => (6, 1_i8, Color::Black),
            Color::Black => (3, -1_i8, Color::White),
        };
        if target.rank() != rank {
            return Err(CoreError::new("en-passant target is on the wrong rank"));
        }
        let pawn_square = target
            .offset(0, pawn_offset)
            .ok_or_else(|| CoreError::new("invalid en-passant target"))?;
        if self.piece_at(pawn_square) != Some(Piece::new(pawn_color, PieceKind::Pawn)) {
            return Err(CoreError::new("en-passant target has no passed pawn"));
        }
        let source_square = target
            .offset(0, -pawn_offset)
            .ok_or_else(|| CoreError::new("invalid en-passant target"))?;
        if self.piece_at(source_square).is_some() {
            return Err(CoreError::new("en-passant pawn source is occupied"));
        }
        Ok(())
    }

    /// Used for serializing this position as a canonical six-field FEN in one owned buffer.
    ///
    /// An en-passant square is written only when a legal capture exists.
    /// Chess960 castling rights use Shredder-FEN rook-file letters. Clock
    /// fields are always included, even when the position was parsed from
    /// four fields. Square and counter formatting appends directly to that
    /// buffer without allocating intermediate field strings.
    ///
    /// # Returns
    ///
    /// The complete six-field FEN string.
    pub fn to_fen(&self) -> String {
        let mut output = String::with_capacity(88);
        for row in 0..8_u8 {
            let mut empty = 0_u8;
            for file in 0..8_u8 {
                if let Some(piece) =
                    Square::from_file_row(file, row).and_then(|square| self.piece_at(square))
                {
                    if empty != 0 {
                        output.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    output.push(piece.fen());
                } else {
                    empty += 1;
                }
            }
            if empty != 0 {
                output.push((b'0' + empty) as char);
            }
            if row != 7 {
                output.push('/');
            }
        }
        output.push(' ');
        output.push(if self.side_to_move == Color::White {
            'w'
        } else {
            'b'
        });
        output.push(' ');
        let before = output.len();
        for (right, orthodox) in [
            (CastlingRight::WhiteKingside, 'K'),
            (CastlingRight::WhiteQueenside, 'Q'),
            (CastlingRight::BlackKingside, 'k'),
            (CastlingRight::BlackQueenside, 'q'),
        ] {
            if !self.castling_rights.contains(right) {
                continue;
            }
            // A Chess960 right always owns a rook square; the orthodox letter is
            // only the fallback for a state `validate` would have refused.
            let rook = self.castling_rook(right);
            if let (true, Some(square)) = (self.chess960, rook) {
                let base = if right.color() == Color::White {
                    b'A'
                } else {
                    b'a'
                };
                output.push((base + square.file()) as char);
            } else {
                output.push(orthodox);
            }
        }
        if output.len() == before {
            output.push('-');
        }
        output.push(' ');
        if let Some(square) = self.en_passant {
            // These formatters only append to a String, which cannot return fmt::Error.
            let _ = write!(output, "{square}");
        } else {
            output.push('-');
        }
        let _ = write!(output, " {} {}", self.halfmove_clock, self.fullmove_number);
        output
    }
}

/// FEN clocks use unsigned decimal digits. Rust integer parsing also accepts a plus sign.
fn parse_clock(field: &str, name: &str) -> Result<u16, CoreError> {
    let invalid = || CoreError::new(format!("invalid {name}: {field}"));
    if !field.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid());
    }
    field.parse().map_err(|_| invalid())
}
