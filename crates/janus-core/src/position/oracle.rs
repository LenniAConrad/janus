//! Test-only legacy scans and slow make/unmake oracle for [`Position`].
//!
//! Holds the pre-PERF121 geometric attack scans, the pre-shared-movegen
//! pseudo-legal generators, and the make/unmake legality filter that
//! `attack_tests` compares the shared `movegen` implementation against. The
//! module is declared under `#[cfg(test)]`, so none of this reaches a
//! non-test build. It is a second inherent `impl Position` in a child module,
//! which lets it read the private mailbox and bitboard state directly.

use super::{
    movegen, CastlingRight, Position, BISHOP_DIRECTIONS, KING_OFFSETS, KNIGHT_OFFSETS,
    QUEEN_DIRECTIONS, ROOK_DIRECTIONS,
};
use crate::{Color, Move, Piece, PieceKind, Square};

impl Position {
    /// Uses real board mutations to check the king's source and transit.
    ///
    /// The slow legal generators test the destination after playing the
    /// complete castle. During transit the king vacates its source and
    /// replaces the rook only on the square where their paths overlap.
    ///
    /// # Arguments
    ///
    /// * `mv` - candidate castling move in the internal encoding
    pub(super) fn castle_transit_is_safe(&self, mv: Move) -> bool {
        let Some(moving) = self.piece_at(mv.from()) else {
            debug_assert!(
                false,
                "castle_transit_is_safe called with an empty source square"
            );
            return true;
        };
        let Some(right) = self.castle_right_for_move(moving, mv.to()) else {
            return true;
        };
        if self.in_check(moving.color) {
            return false;
        }
        let kingside = right.is_kingside();
        let target = Self::castle_king_target(moving.color, kingside);
        if target.file() == mv.from().file() {
            return true;
        }
        let delta = if target.file() > mv.from().file() {
            1
        } else {
            -1
        };
        let mut file = mv.from().file() as i8 + delta;
        // The final square is checked after the complete castle is made. Here
        // we test only genuinely traversed intermediate squares with the king's
        // source vacated and the rook still on its source when possible.
        while file != target.file() as i8 {
            let Some(transit) = Square::from_file_row(file as u8, mv.from().row()) else {
                return false;
            };
            let mut probe = self.clone();
            probe.take(mv.from());
            if probe.piece_at(transit) == Some(Piece::new(moving.color, PieceKind::Rook)) {
                probe.take(transit);
            }
            if probe.piece_at(transit).is_some() {
                return false;
            }
            probe.put(moving, transit);
            if probe.is_square_attacked(transit, moving.color.opposite()) {
                return false;
            }
            file += delta;
        }
        true
    }

    /// Used for reproducing the pre-PERF121 geometric attack implementation
    /// in parity tests.
    ///
    /// # Arguments
    ///
    /// * `square` - source square whose piece is queried
    ///
    /// # Returns
    ///
    /// Bitboard matching the legacy per-offset and per-ray attack scan.
    pub(super) fn legacy_attacks_from(&self, square: Square) -> u64 {
        let Some(piece) = self.piece_at(square) else {
            return 0;
        };
        match piece.kind {
            PieceKind::Pawn => {
                let row_delta = if piece.color == Color::White { -1 } else { 1 };
                [-1, 1]
                    .into_iter()
                    .filter_map(|file_delta| square.offset(file_delta, row_delta))
                    .fold(0_u64, |attacks, target| attacks | target.bit())
            }
            PieceKind::Knight => Self::jump_attacks(square, &KNIGHT_OFFSETS),
            PieceKind::Bishop => self.slider_attacks(square, &[(-1, -1), (-1, 1), (1, -1), (1, 1)]),
            PieceKind::Rook => self.slider_attacks(square, &[(-1, 0), (1, 0), (0, -1), (0, 1)]),
            PieceKind::Queen => {
                self.slider_attacks(square, &[(-1, -1), (-1, 1), (1, -1), (1, 1)])
                    | self.slider_attacks(square, &[(-1, 0), (1, 0), (0, -1), (0, 1)])
            }
            PieceKind::King => Self::jump_attacks(
                square,
                &[
                    (-1, -1),
                    (-1, 0),
                    (-1, 1),
                    (0, -1),
                    (0, 1),
                    (1, -1),
                    (1, 0),
                    (1, 1),
                ],
            ),
        }
    }

    /// Used for building an edge-clipped attack mask from fixed jump
    /// offsets.
    ///
    /// # Arguments
    ///
    /// * `square` - jumping piece's source square
    /// * `offsets` - file/row deltas to apply
    ///
    /// # Returns
    ///
    /// Bitboard of every on-board offset target.
    fn jump_attacks(square: Square, offsets: &[(i8, i8)]) -> u64 {
        offsets.iter().fold(0_u64, |attacks, &(file, row)| {
            attacks | square.offset(file, row).map_or(0, Square::bit)
        })
    }

    /// Used for tracing sliding rays through empty squares, including the
    /// first blocker.
    ///
    /// # Arguments
    ///
    /// * `square` - sliding piece's source square
    /// * `directions` - file/row ray directions to walk
    ///
    /// # Returns
    ///
    /// Bitboard of every reachable ray square up to and including the first
    /// occupied one.
    fn slider_attacks(&self, square: Square, directions: &[(i8, i8)]) -> u64 {
        let occupied = self.occupancy();
        let mut attacks = 0_u64;
        for &(file_delta, row_delta) in directions {
            let mut distance = 1;
            while let Some(target) = square.offset(file_delta * distance, row_delta * distance) {
                let target_bit = target.bit();
                attacks |= target_bit;
                if occupied & target_bit != 0 {
                    break;
                }
                distance += 1;
            }
        }
        attacks
    }

    /// Used for reproducing the pre-PERF121 square-attack scan in
    /// translation tests.
    ///
    /// # Arguments
    ///
    /// * `square` - square being probed
    /// * `by` - attacking side
    ///
    /// # Returns
    ///
    /// `true` when the legacy pawn, knight, king, or slider scan finds an
    /// attacker.
    pub(super) fn legacy_is_square_attacked(&self, square: Square, by: Color) -> bool {
        if self.legacy_pawn_attackers(square, by) != 0 {
            return true;
        }

        let knights = self.piece_bitboard(Piece::new(by, PieceKind::Knight));
        for (file_delta, row_delta) in KNIGHT_OFFSETS {
            if let Some(source) = square.offset(file_delta, row_delta) {
                if knights & source.bit() != 0 {
                    return true;
                }
            }
        }

        let king = self.piece_bitboard(Piece::new(by, PieceKind::King));
        for file_delta in -1..=1 {
            for row_delta in -1..=1 {
                if (file_delta != 0 || row_delta != 0)
                    && square
                        .offset(file_delta, row_delta)
                        .is_some_and(|source| king & source.bit() != 0)
                {
                    return true;
                }
            }
        }

        let queen = self.piece_bitboard(Piece::new(by, PieceKind::Queen));
        let diagonal_attackers = self.piece_bitboard(Piece::new(by, PieceKind::Bishop)) | queen;
        let orthogonal_attackers = self.piece_bitboard(Piece::new(by, PieceKind::Rook)) | queen;
        let occupied = self.occupancy();
        for (file_delta, row_delta, diagonal) in [
            (1, 0, false),
            (-1, 0, false),
            (0, 1, false),
            (0, -1, false),
            (1, 1, true),
            (1, -1, true),
            (-1, 1, true),
            (-1, -1, true),
        ] {
            let mut distance = 1;
            while let Some(source) = square.offset(file_delta * distance, row_delta * distance) {
                let source_bit = source.bit();
                if occupied & source_bit != 0 {
                    let attackers = if diagonal {
                        diagonal_attackers
                    } else {
                        orthogonal_attackers
                    };
                    if attackers & source_bit != 0 {
                        return true;
                    }
                    break;
                }
                distance += 1;
            }
        }
        false
    }

    /// Used for generating movement-correct captures and promotions that may
    /// expose the moving king.
    ///
    /// The order is exactly the tactical subsequence of
    /// [`Self::pseudo_legal_moves`]: pawn promotions/captures, then captures
    /// by knights, bishops, rooks, queens, and the king.
    ///
    /// # Returns
    ///
    /// The ordered pseudo-legal tactical move list for the side to move.
    pub(super) fn pseudo_legal_tactical_moves(&self) -> Vec<Move> {
        movegen::pseudo_legal_tactical_moves(self)
    }

    /// Used for reproducing the pre-PERF121 tactical emission sequence in
    /// parity tests.
    ///
    /// # Returns
    ///
    /// Tactical moves emitted in the legacy pawn, knight, bishop, rook,
    /// queen, king order.
    pub(super) fn legacy_pseudo_legal_tactical_moves(&self) -> Vec<Move> {
        let mut moves = Vec::with_capacity(32);
        let color = self.side_to_move;
        self.generate_pawn_tacticals(color, &mut moves);
        self.generate_jump_captures(color, PieceKind::Knight, &KNIGHT_OFFSETS, &mut moves);
        self.generate_slider_captures(color, PieceKind::Bishop, &BISHOP_DIRECTIONS, &mut moves);
        self.generate_slider_captures(color, PieceKind::Rook, &ROOK_DIRECTIONS, &mut moves);
        self.generate_slider_captures(color, PieceKind::Queen, &QUEEN_DIRECTIONS, &mut moves);
        self.generate_jump_captures(color, PieceKind::King, &KING_OFFSETS, &mut moves);
        moves
    }

    /// Used for reproducing the pre-PERF121 full pseudo-emission sequence in
    /// parity tests.
    ///
    /// # Returns
    ///
    /// Moves emitted in the legacy pawn, knight, bishop, rook, queen, king,
    /// castle order.
    pub(super) fn legacy_pseudo_legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::with_capacity(64);
        let color = self.side_to_move;
        self.generate_pawns(color, &mut moves);
        self.generate_jumps(color, PieceKind::Knight, &KNIGHT_OFFSETS, &mut moves);
        self.generate_sliders(color, PieceKind::Bishop, &BISHOP_DIRECTIONS, &mut moves);
        self.generate_sliders(color, PieceKind::Rook, &ROOK_DIRECTIONS, &mut moves);
        self.generate_sliders(color, PieceKind::Queen, &QUEEN_DIRECTIONS, &mut moves);
        self.generate_jumps(color, PieceKind::King, &KING_OFFSETS, &mut moves);
        self.generate_castles(color, &mut moves);
        moves
    }

    /// Used for retaining fully legal moves while avoiding redundant
    /// make/unmake probes for moves that provably cannot expose their own
    /// king.
    ///
    /// Every move is verified while the side is checked. Outside check, king
    /// moves, castling, en passant, and moves by absolutely pinned pieces
    /// remain on the conservative full-verification path. Any other
    /// generated move leaves every current king-attacker ray blocked and is
    /// therefore legal. Cached king, pin, and en-passant geometry identifies
    /// that common case before the source piece or exact special-move type
    /// must be decoded.
    ///
    /// # Arguments
    ///
    /// * `moves` - pseudo-legal move list filtered in place
    ///
    /// # Panics
    ///
    /// Panics when a retained move's source square holds no piece, which
    /// generated input never produces.
    pub(super) fn retain_legal_moves(&self, moves: &mut Vec<Move>) {
        let color = self.side_to_move;
        let in_check = self.in_check(color);
        let pinned = if in_check {
            0
        } else {
            self.absolutely_pinned_pieces(color)
        };
        let king = self.king_square(color);
        let en_passant_target = self.en_passant;
        let mut working = None;
        moves.retain(|mv| {
            let mv = *mv;
            let from = mv.from();
            let pinned_source = pinned & from.bit() != 0;
            let king_source = king == from;
            let targets_en_passant = en_passant_target.is_some_and(|target| mv.to() == target);
            if !in_check && !king_source && !pinned_source && !targets_en_passant {
                return true;
            }

            let moving = self.piece_at(from).expect("generated move has a piece");
            let castling = self.castle_right_for_move(moving, mv.to()).is_some();
            if castling && !self.castle_transit_is_safe(mv) {
                return false;
            }
            let en_passant = self.is_en_passant_move(moving, mv);
            if !in_check
                && moving.kind != PieceKind::King
                && !castling
                && !en_passant
                && !pinned_source
            {
                return true;
            }

            let probe = working.get_or_insert_with(|| self.clone());
            let Ok(undo) = probe.make_move(mv) else {
                return false;
            };
            let legal = !probe.in_check(color);
            probe.unmake_move(mv, undo);
            legal
        });
    }

    /// Used for reproducing the original make/unmake-every-move legality
    /// path in tests.
    ///
    /// Keeping the slow implementation beside the optimized filter makes the
    /// proof obligation executable over curated positions and long legal
    /// walks.
    ///
    /// # Returns
    ///
    /// The legal move list produced by probing every pseudo-legal move.
    ///
    /// # Panics
    ///
    /// Panics when a generated move's source square holds no piece, which
    /// generated input never produces.
    pub(super) fn legal_moves_slow(&self) -> Vec<Move> {
        let color = self.side_to_move;
        let mut working = self.clone();
        let mut moves = self.pseudo_legal_moves();
        moves.retain(|mv| {
            let mv = *mv;
            let moving = self
                .piece_at(mv.from())
                .expect("generated move has a piece");
            if self.castle_right_for_move(moving, mv.to()).is_some()
                && !self.castle_transit_is_safe(mv)
            {
                return false;
            }
            let Ok(undo) = working.make_move(mv) else {
                return false;
            };
            let legal = !working.in_check(color);
            working.unmake_move(mv, undo);
            legal
        });
        moves
    }

    /// Visits the side's pieces of this kind in ascending square order.
    fn piece_squares(&self, color: Color, kind: PieceKind) -> impl Iterator<Item = Square> {
        let mut pieces = self.piece_bitboard(Piece::new(color, kind));
        std::iter::from_fn(move || {
            if pieces == 0 {
                return None;
            }
            let square = Square::new(pieces.trailing_zeros() as u8).unwrap();
            pieces &= pieces - 1;
            Some(square)
        })
    }

    /// Used for appending pawn pushes, captures, en passant, and all
    /// promotion choices.
    ///
    /// Single pushes precede double pushes from the starting rank; captures
    /// toward the lower then higher file follow, with the en-passant target
    /// treated as capturable.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pawns are generated
    /// * `moves` - output list receiving the generated moves
    fn generate_pawns(&self, color: Color, moves: &mut Vec<Move>) {
        let row_delta = if color == Color::White { -1 } else { 1 };
        let start_rank = if color == Color::White { 2 } else { 7 };
        let promotion_rank = if color == Color::White { 8 } else { 1 };
        for from in self.piece_squares(color, PieceKind::Pawn) {
            if let Some(to) = from.offset(0, row_delta) {
                if self.piece_at(to).is_none() {
                    Self::push_pawn_move(from, to, promotion_rank, moves);
                    if from.rank() == start_rank {
                        if let Some(double) = from.offset(0, row_delta * 2) {
                            if self.piece_at(double).is_none() {
                                moves.push(Move::new(from, double, None));
                            }
                        }
                    }
                }
            }
            for file_delta in [-1, 1] {
                let Some(to) = from.offset(file_delta, row_delta) else {
                    continue;
                };
                let capturable = self
                    .piece_at(to)
                    .is_some_and(|piece| piece.color != color && piece.kind != PieceKind::King)
                    || self.en_passant == Some(to);
                if capturable {
                    Self::push_pawn_move(from, to, promotion_rank, moves);
                }
            }
        }
    }

    /// Used for appending only pawn captures, capture promotions, quiet
    /// promotions, and en passant in their full-generator order.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pawns are generated
    /// * `moves` - output list receiving the generated moves
    fn generate_pawn_tacticals(&self, color: Color, moves: &mut Vec<Move>) {
        let row_delta = if color == Color::White { -1 } else { 1 };
        let promotion_rank = if color == Color::White { 8 } else { 1 };
        for from in self.piece_squares(color, PieceKind::Pawn) {
            if let Some(to) = from.offset(0, row_delta) {
                if to.rank() == promotion_rank && self.piece_at(to).is_none() {
                    Self::push_pawn_move(from, to, promotion_rank, moves);
                }
            }
            for file_delta in [-1, 1] {
                let Some(to) = from.offset(file_delta, row_delta) else {
                    continue;
                };
                let capturable = self
                    .piece_at(to)
                    .is_some_and(|piece| piece.color != color && piece.kind != PieceKind::King)
                    || self.en_passant == Some(to);
                if capturable {
                    Self::push_pawn_move(from, to, promotion_rank, moves);
                }
            }
        }
    }

    /// Used for appending one ordinary pawn move or its four legal promotion
    /// variants.
    ///
    /// Promotions are emitted in knight, bishop, rook, queen order.
    ///
    /// # Arguments
    ///
    /// * `from` - pawn source square
    /// * `to` - pawn destination square
    /// * `promotion_rank` - rank on which this pawn promotes
    /// * `moves` - output list receiving the generated moves
    fn push_pawn_move(from: Square, to: Square, promotion_rank: u8, moves: &mut Vec<Move>) {
        if to.rank() == promotion_rank {
            for kind in [
                PieceKind::Knight,
                PieceKind::Bishop,
                PieceKind::Rook,
                PieceKind::Queen,
            ] {
                moves.push(Move::new(from, to, Some(kind)));
            }
        } else {
            moves.push(Move::new(from, to, None));
        }
    }

    /// Used for appending non-captures and enemy captures for a leaping
    /// piece kind.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pieces are generated
    /// * `kind` - leaping piece kind (knight or king)
    /// * `offsets` - file/row jump deltas for the kind
    /// * `moves` - output list receiving the generated moves
    fn generate_jumps(
        &self,
        color: Color,
        kind: PieceKind,
        offsets: &[(i8, i8)],
        moves: &mut Vec<Move>,
    ) {
        for from in self.piece_squares(color, kind) {
            for &(file_delta, row_delta) in offsets {
                if let Some(to) = from.offset(file_delta, row_delta) {
                    self.push_if_available(color, from, to, moves);
                }
            }
        }
    }

    /// Used for appending enemy captures for a leaping piece kind in normal
    /// jump order.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pieces are generated
    /// * `kind` - leaping piece kind (knight or king)
    /// * `offsets` - file/row jump deltas for the kind
    /// * `moves` - output list receiving the generated captures
    fn generate_jump_captures(
        &self,
        color: Color,
        kind: PieceKind,
        offsets: &[(i8, i8)],
        moves: &mut Vec<Move>,
    ) {
        for from in self.piece_squares(color, kind) {
            for &(file_delta, row_delta) in offsets {
                let Some(to) = from.offset(file_delta, row_delta) else {
                    continue;
                };
                if self
                    .piece_at(to)
                    .is_some_and(|target| target.color != color && target.kind != PieceKind::King)
                {
                    moves.push(Move::new(from, to, None));
                }
            }
        }
    }

    /// Used for appending ray moves through empties and at most one enemy
    /// capture per ray.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pieces are generated
    /// * `kind` - sliding piece kind (bishop, rook, or queen)
    /// * `directions` - file/row ray directions for the kind
    /// * `moves` - output list receiving the generated moves
    fn generate_sliders(
        &self,
        color: Color,
        kind: PieceKind,
        directions: &[(i8, i8)],
        moves: &mut Vec<Move>,
    ) {
        for from in self.piece_squares(color, kind) {
            for &(file_delta, row_delta) in directions {
                let mut distance = 1;
                while let Some(to) = from.offset(file_delta * distance, row_delta * distance) {
                    if let Some(target) = self.piece_at(to) {
                        if target.color != color && target.kind != PieceKind::King {
                            moves.push(Move::new(from, to, None));
                        }
                        break;
                    }
                    moves.push(Move::new(from, to, None));
                    distance += 1;
                }
            }
        }
    }

    /// Used for appending at most the first enemy capture on each slider
    /// ray.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pieces are generated
    /// * `kind` - sliding piece kind (bishop, rook, or queen)
    /// * `directions` - file/row ray directions for the kind
    /// * `moves` - output list receiving the generated captures
    fn generate_slider_captures(
        &self,
        color: Color,
        kind: PieceKind,
        directions: &[(i8, i8)],
        moves: &mut Vec<Move>,
    ) {
        for from in self.piece_squares(color, kind) {
            for &(file_delta, row_delta) in directions {
                let mut distance = 1;
                while let Some(to) = from.offset(file_delta * distance, row_delta * distance) {
                    if let Some(target) = self.piece_at(to) {
                        if target.color != color && target.kind != PieceKind::King {
                            moves.push(Move::new(from, to, None));
                        }
                        break;
                    }
                    distance += 1;
                }
            }
        }
    }

    /// Used for retrieving friendly pieces absolutely pinned to `color`'s
    /// king by an enemy bishop, rook, or queen.
    ///
    /// The conservative legality fast path needs only the set of pieces that
    /// require verification; it deliberately does not try to prove that
    /// moves along a pin ray are legal.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pinned pieces are collected
    ///
    /// # Returns
    ///
    /// Bitboard of pinned friendly pieces.
    fn absolutely_pinned_pieces(&self, color: Color) -> u64 {
        let king = self.king_square(color);
        let enemy = color.opposite();
        let queen = self.piece_bitboard(Piece::new(enemy, PieceKind::Queen));
        let diagonal_attackers = self.piece_bitboard(Piece::new(enemy, PieceKind::Bishop)) | queen;
        let orthogonal_attackers = self.piece_bitboard(Piece::new(enemy, PieceKind::Rook)) | queen;
        let mut pinned = 0;
        for &(file_delta, row_delta) in &BISHOP_DIRECTIONS {
            pinned |=
                self.pinned_in_direction(king, color, diagonal_attackers, file_delta, row_delta);
        }
        for &(file_delta, row_delta) in &ROOK_DIRECTIONS {
            pinned |=
                self.pinned_in_direction(king, color, orthogonal_attackers, file_delta, row_delta);
        }
        pinned
    }

    /// Used for finding the single friendly blocker pinned by an enemy
    /// slider on one ray.
    ///
    /// # Arguments
    ///
    /// * `king` - pinned side's king square, the ray origin
    /// * `color` - side owning the potential pinned piece
    /// * `enemy_sliders` - enemy sliders able to attack along this ray
    /// * `file_delta` - per-step file component of the ray
    /// * `row_delta` - per-step row component of the ray
    ///
    /// # Returns
    ///
    /// The pinned piece's bit when exactly one friendly blocker stands
    /// between the king and a matching enemy slider, otherwise zero.
    fn pinned_in_direction(
        &self,
        king: Square,
        color: Color,
        enemy_sliders: u64,
        file_delta: i8,
        row_delta: i8,
    ) -> u64 {
        let occupied = self.occupancy();
        let friendly = self.color_occupancy(color);
        let mut candidate = 0;
        let mut distance = 1;
        while let Some(square) = king.offset(file_delta * distance, row_delta * distance) {
            let bit = square.bit();
            if occupied & bit != 0 {
                if candidate == 0 && friendly & bit != 0 {
                    candidate = bit;
                } else {
                    return if candidate != 0 && enemy_sliders & bit != 0 {
                        candidate
                    } else {
                        0
                    };
                }
            }
            distance += 1;
        }
        0
    }

    /// Used for appending a move unless its target is friendly or is an
    /// enemy king.
    ///
    /// # Arguments
    ///
    /// * `color` - moving side
    /// * `from` - move source square
    /// * `to` - move destination square
    /// * `moves` - output list receiving the move when it is available
    fn push_if_available(&self, color: Color, from: Square, to: Square, moves: &mut Vec<Move>) {
        if self.piece_at(to).map_or(true, |target| {
            target.color != color && target.kind != PieceKind::King
        }) {
            moves.push(Move::new(from, to, None));
        }
    }

    /// Used for appending path-clear castles under the active rights.
    ///
    /// King safety is intentionally deferred to legal-move filtering.
    ///
    /// # Arguments
    ///
    /// * `color` - castling side
    /// * `moves` - output list receiving kingside then queenside castles
    fn generate_castles(&self, color: Color, moves: &mut Vec<Move>) {
        let king = self.king_square(color);
        for kingside in [true, false] {
            let right = CastlingRight::for_side(color, kingside);
            if !self.castling_rights.contains(right) || !self.castle_path_is_clear(right) {
                continue;
            }
            if let Some(target) = self.castle_move_target(right) {
                moves.push(Move::new(king, target, None));
            }
        }
    }

    /// Used for reproducing the pre-PERF121 pawn-source scan in attack
    /// parity tests.
    ///
    /// # Arguments
    ///
    /// * `target` - square being attacked
    /// * `color` - side owning the attacking pawns
    ///
    /// # Returns
    ///
    /// Bitboard of pawns of `color` attacking `target`, computed by probing
    /// both diagonal origin squares.
    fn legacy_pawn_attackers(&self, target: Square, color: Color) -> u64 {
        let origin_row_delta = if color == Color::White { 1 } else { -1 };
        let pawns = self.piece_bitboard(Piece::new(color, PieceKind::Pawn));
        let mut attackers = 0_u64;
        for file_delta in [-1, 1] {
            if let Some(origin) = target.offset(file_delta, origin_row_delta) {
                if pawns & origin.bit() != 0 {
                    attackers |= origin.bit();
                }
            }
        }
        attackers
    }
}
