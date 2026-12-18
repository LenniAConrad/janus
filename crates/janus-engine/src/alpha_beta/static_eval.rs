//! Static evaluation of a node: the cached evaluator score, the structural
//! correction history that learns the evaluator's bias for a pawn or piece
//! structure, and the hash keys that index it.

use super::{
    clamp_static_score, Bound, Color, Move, Position, SearchContext, SearchEvaluator,
    NO_STATIC_SCORE,
};
use crate::score::is_decisive;

/// Used for sizing one correction-history table over structural hash cells.
///
/// The index is a mixed structural key reduced modulo this power of two, so
/// distinct structures may share a cell. Correction history tolerates that:
/// a collision blends two unrelated residual estimates toward each other and
/// the gravity update in [`CorrectionEntry::update`] decays the error away
/// again, whereas a transposition collision would return a wrong bound.
pub(super) const CORRECTION_ENTRIES: usize = 1 << 14;

/// Number of correction tables per side to move: pawns and both non-pawn keys.
pub(super) const CORRECTION_TABLES: usize = 3;

/// Used for bounding the magnitude a correction-history cell may reach.
///
/// The stored unit is a centipawn scaled by [`CORRECTION_GRAIN`], so this
/// bound caps any single correction at `CORRECTION_LIMIT / CORRECTION_GRAIN`
/// centipawns. Keeping the cap small is deliberate: the mechanism is meant to
/// remove a systematic evaluator bias for a pawn structure, not to override
/// the evaluation.
pub(super) const CORRECTION_LIMIT: i32 = 1_024;

/// Used for bounding one correction-history update.
///
/// A quarter of [`CORRECTION_LIMIT`] means no single node can move a cell more
/// than a quarter of the way to saturation, so a cell reflects a pattern seen
/// repeatedly rather than one deep search that happened to disagree.
const CORRECTION_MAX_BONUS: i32 = CORRECTION_LIMIT / 4;

/// Used for scaling stored correction units back into centipawns.
pub(super) const CORRECTION_GRAIN: i32 = 32;

/// Used for scaling the search-versus-static residual into a stored bonus.
///
/// The residual is multiplied by the remaining depth and divided by this
/// constant, so a deep disagreement moves the cell further than a shallow one.
const CORRECTION_BONUS_DIVISOR: i32 = 4;

/// One correction-history cell holding a scaled centipawn residual.
///
/// Stored as [`i16`] to limit the footprint of the persistent tables.
/// [`CORRECTION_LIMIT`] bounds the value far below the type's range.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CorrectionEntry(pub(super) i16);

impl CorrectionEntry {
    /// Used for blending one observed residual into the cell.
    ///
    /// The update is the standard history "gravity" form: the increment is
    /// damped in proportion to how close the cell already sits to
    /// [`CORRECTION_LIMIT`], so the value converges instead of saturating and
    /// old evidence decays without an explicit ageing pass.
    ///
    /// # Arguments
    ///
    /// * `bonus` - clamped scaled residual observed at one node
    pub(super) fn update(&mut self, bonus: i32) {
        let value = i32::from(self.0);
        let blended = value + bonus - value * bonus.abs() / CORRECTION_LIMIT;
        self.0 = i16::try_from(blended.clamp(-CORRECTION_LIMIT, CORRECTION_LIMIT)).unwrap_or(0);
    }

    /// Used for reading the cell as a scaled centipawn residual.
    ///
    /// # Returns
    ///
    /// The stored value widened to [`i32`].
    pub(super) const fn value(self) -> i32 {
        self.0 as i32
    }
}

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Used for computing a clamped, cached static score for `position`.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `ply` - distance from the root, forwarded to incremental evaluators
    ///
    /// # Returns
    ///
    /// The clamped static score in the selected evaluator's unit.
    pub(super) fn static_score(&mut self, position: &Position, ply: usize) -> i32 {
        let key = position.key();
        self.static_score_with_key(position, key, ply)
    }

    /// Used for computing a clamped static score with a caller-supplied
    /// repetition key.
    ///
    /// Only evaluators explicitly admitting the repetition-key domain reuse
    /// scores across FEN clock variants. Other evaluators bypass this cache;
    /// the transposition table retains its separate clock-sensitive key.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `key` - clock-free repetition key identifying the position
    /// * `ply` - distance from the root, forwarded to incremental evaluators
    ///
    /// # Returns
    ///
    /// The clamped static score in the selected evaluator's unit.
    pub(super) fn static_score_with_key(
        &mut self,
        position: &Position,
        key: u64,
        ply: usize,
    ) -> i32 {
        let entry = if self.cache_position_scores {
            let entry = self.eval_cache.entry(key);
            if let Some(score) = entry.score(key) {
                return score;
            }
            Some(entry)
        } else {
            None
        };
        let raw = if self.incremental_evaluator {
            self.evaluator.evaluate_at(position, ply)
        } else {
            self.evaluator.evaluate(position)
        };
        let score = clamp_static_score(raw);
        if let Some(entry) = entry {
            entry.store(key, score);
        }
        score
    }

    /// Used for locating one correction cell.
    ///
    /// # Arguments
    ///
    /// * `side` - side to move at the corrected node
    /// * `table` - index of the structural view
    /// * `key` - structural key for that table
    ///
    /// # Returns
    ///
    /// Index into [`Self::correction_history`].
    fn correction_slot(side: Color, table: usize, key: u64) -> usize {
        let mixed = key ^ (key >> 32);
        let cell =
            usize::try_from(mixed & u64::from(u32::MAX)).unwrap_or(0) & (CORRECTION_ENTRIES - 1);
        (side.index() * CORRECTION_TABLES + table) * CORRECTION_ENTRIES + cell
    }

    /// Used for correcting one raw static evaluation by learned structural
    /// residuals.
    ///
    /// Every active table contributes its stored residual; the sum is scaled
    /// back into centipawns and clamped so a correction can never manufacture
    /// a mate or tablebase score.
    ///
    /// An empty table means no workspace was supplied, which only happens in
    /// unit tests that build a context directly. Those fixtures use the raw
    /// score; the searcher admits the tables before a root search.
    ///
    /// # Arguments
    ///
    /// * `raw` - clamped static evaluation as produced by the evaluator
    /// * `side` - side to move at the corrected node
    /// * `keys` - structural keys from [`Position::structure_keys`]
    ///
    /// # Returns
    ///
    /// The corrected static evaluation, or `raw` unchanged when correction is
    /// disabled.
    pub(super) fn apply_correction(
        &self,
        raw: i32,
        side: Color,
        keys: [u64; CORRECTION_TABLES],
    ) -> i32 {
        if self.correction_history.is_empty() {
            return raw;
        }
        let mut total = 0;
        for (table, key) in keys.into_iter().enumerate() {
            total += self.correction_history[Self::correction_slot(side, table, key)].value();
        }
        clamp_static_score(raw + total / CORRECTION_GRAIN)
    }

    /// Used for blending one node's search-versus-static residual into every
    /// active correction table.
    ///
    /// The caller has already established that the node is eligible: it was
    /// not in check, it was not a singular verification, its best move was
    /// quiet, its score is outside the decisive bands, and its bound points in
    /// the same direction as the residual. Those conditions are what keep the
    /// tables measuring evaluator bias rather than search noise.
    ///
    /// # Arguments
    ///
    /// * `side` - side to move at the node
    /// * `keys` - structural keys from [`Position::structure_keys`]
    /// * `depth` - remaining depth searched at the node
    /// * `residual` - search score minus corrected static evaluation
    pub(super) fn update_correction_history(
        &mut self,
        side: Color,
        keys: [u64; CORRECTION_TABLES],
        depth: i32,
        residual: i32,
    ) {
        if self.correction_history.is_empty() {
            return;
        }
        let bonus = correction_bonus(depth, residual);
        for (table, key) in keys.into_iter().enumerate() {
            let slot = Self::correction_slot(side, table, key);
            self.correction_history[slot].update(bonus);
        }
    }

    /// Used for deciding whether one completed node may teach the correction
    /// tables.
    ///
    /// # Arguments
    ///
    /// * `in_check` - whether the node's side to move was in check
    /// * `exclusion_active` - whether a singular verification excluded a move
    /// * `best_move` - best move found at the node
    /// * `best_score` - score returned by the node
    /// * `static_eval` - corrected static evaluation at the node
    /// * `bound` - transposition bound the score carries
    /// * `depth` - remaining depth searched at the node
    /// * `position` - position at the node, used to classify the best move
    ///
    /// # Returns
    ///
    /// `true` when the residual is a usable observation of evaluator bias.
    // The eight node facts are each read once by the predicate; the single caller in
    // negamax.rs step 15 already holds them as locals, so a struct adds nothing here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn correction_update_allowed(
        in_check: bool,
        exclusion_active: bool,
        best_move: Move,
        best_score: i32,
        static_eval: i32,
        bound: Bound,
        depth: i32,
        position: &Position,
    ) -> bool {
        if in_check
            || exclusion_active
            || depth <= 0
            || static_eval == NO_STATIC_SCORE
            || is_decisive(best_score)
        {
            return false;
        }
        if position.is_capture(best_move) || best_move.promotion().is_some() {
            return false;
        }
        match bound {
            Bound::Exact => true,
            Bound::Lower => best_score > static_eval,
            Bound::Upper => best_score < static_eval,
        }
    }
}

/// Used for the bounded bonus one search residual teaches the correction
/// tables. The product is widened so a tablebase-range residual at a deep node
/// cannot overflow `i32`; every product that fit gives the same bonus as before.
///
/// # Arguments
///
/// * `depth` - remaining depth searched at the node
/// * `residual` - search score minus corrected static evaluation
///
/// # Returns
///
/// The bonus, clamped to `-CORRECTION_MAX_BONUS..=CORRECTION_MAX_BONUS`.
pub(super) fn correction_bonus(depth: i32, residual: i32) -> i32 {
    let bonus = i64::from(residual) * i64::from(CORRECTION_GRAIN) * i64::from(depth)
        / i64::from(CORRECTION_BONUS_DIVISOR);
    let bound = i64::from(CORRECTION_MAX_BONUS);
    i32::try_from(bonus.clamp(-bound, bound)).unwrap_or(0)
}
