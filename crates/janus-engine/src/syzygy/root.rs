//! Root-move ranking and filtering with DTZ tables and a WDL fallback.
//!
//! When the root position is inside the available tables the engine should
//! never leave the proven result: every root move is ranked by the
//! distance-to-zeroing behind it (respecting the clock and repetition), and
//! only the moves sharing the best rank are searched. When one or more DTZ
//! files are missing the ranking falls back to pure WDL, which preserves
//! the game-theoretic outcome but not the fastest conversion. When even a
//! WDL probe fails the filter reports `None` and the search runs
//! unchanged.

// Parses untrusted input: failures are `Err`, never a panic. Tests keep their
// unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::probe::{dtz_before_zeroing, Prober};
use super::{is_checkmate, Wdl};
use janus_core::{Move, Position};

/// Used for the rank magnitude of a proven win, mirroring the conventional ranking
/// scale so cursed and real results never interleave.
const MAX_DTZ_RANK: i32 = 1 << 18;

/// Result of ranking every root move against the tables.
///
/// Carries the outcome-preserving root subset in canonical legal-move
/// order plus the cardinality interior probing should continue with.
pub struct RootFilter {
    /// Used for restricting the root search to outcome-preserving moves.
    pub moves: Vec<Move>,
    /// Used for continuing interior probing: zero when the root ranking
    /// already pins the game course (DTZ present, or not winning).
    pub search_cardinality: usize,
}

impl Prober {
    /// Root ranking only depends on the reversible suffix of the game.
    pub(crate) fn root_history<'a>(root: &Position, history: &'a [u64]) -> &'a [u64] {
        let start = history
            .len()
            .saturating_sub(usize::from(root.halfmove_clock()));
        &history[start..]
    }

    /// Used for ranking and filtering the root moves of an in-table
    /// position.
    ///
    /// Probing is attempted when the position fits the configured
    /// cardinality and has no castling rights. Each move is ranked by DTZ
    /// counted from the root (zeroing moves take the WDL verdict behind
    /// them); if any DTZ probe fails the whole ranking falls back to WDL.
    /// Only the moves sharing the best rank are kept.
    ///
    /// This entry point is for a standalone position without game history.
    ///
    /// # Arguments
    ///
    /// * `root` - root position (cloned internally for probing)
    /// * `legal` - canonical legal root moves, possibly pre-restricted
    ///
    /// # Returns
    ///
    /// The filter when every move was ranked, or `None` when the position
    /// is outside the tables or a fallback probe failed.
    #[must_use]
    pub fn filter_root_moves(&mut self, root: &Position, legal: &[Move]) -> Option<RootFilter> {
        self.filter_root_moves_with_history(root, legal, &[])
    }

    /// Ranks root moves against chronological repetition keys preceding `root`.
    /// Threefold children rank as draws in either probing path. Once a position
    /// has repeated in the reversible segment, DTZ breaks ties between safe wins.
    pub(crate) fn filter_root_moves_with_history(
        &mut self,
        root: &Position,
        legal: &[Move],
        history: &[u64],
    ) -> Option<RootFilter> {
        if legal.is_empty() || !self.can_probe(root) {
            return None;
        }

        let history = Self::root_history(root, history);
        let mut position = root.clone();
        let mut ranks = Vec::with_capacity(legal.len());
        let dtz_available = self
            .rank_with_dtz(&mut position, legal, history, &mut ranks)
            .is_some();
        if !dtz_available {
            // Every attempted move has been undone, including the failing one.
            ranks.clear();
            self.rank_with_wdl(&mut position, legal, history, &mut ranks)?;
        }

        let best = ranks.iter().copied().max()?;
        let moves: Vec<Move> = legal
            .iter()
            .zip(&ranks)
            .filter(|(_, rank)| **rank == best)
            .map(|(mv, _)| *mv)
            .collect();
        // Keep probing inside the search only when the win must still be
        // steered home without DTZ guidance.
        let search_cardinality = if dtz_available || best <= 0 {
            0
        } else {
            self.cardinality()
        };
        Some(RootFilter {
            moves,
            search_cardinality,
        })
    }

    /// Used for ranking every root move by DTZ counted from the root.
    ///
    /// # Arguments
    ///
    /// * `position` - root position, restored on return
    /// * `legal` - legal root moves to rank
    /// * `history` - reversible pre-root keys, oldest first
    /// * `ranks` - receives ranks in move order, possibly incomplete on failure
    ///
    /// # Returns
    ///
    /// `None` when any probe failed.
    pub(super) fn rank_with_dtz(
        &mut self,
        position: &mut Position,
        legal: &[Move],
        history: &[u64],
        ranks: &mut Vec<i32>,
    ) -> Option<()> {
        let cnt50 = i32::from(position.halfmove_clock());
        // At higher clocks the distance already distinguishes positive ranks.
        // This bounds the history scan to the active fifty-move window.
        let repeated = cnt50 < 99 && has_repeated(history, position.key());
        for mv in legal {
            let undo = position.make_move(*mv).ok()?;
            let dtz = self.move_dtz(position, history);
            position.unmake_move(*mv, undo);
            let dtz = dtz?;
            ranks.push(rank_from_dtz(dtz, cnt50, repeated));
        }
        Some(())
    }

    /// Used for computing one root move's DTZ from the root's viewpoint.
    ///
    /// # Arguments
    ///
    /// * `position` - position after the root move; restored by the caller
    /// * `history` - reversible pre-root keys, oldest first
    ///
    /// # Returns
    ///
    /// The signed DTZ, or `None` when a probe failed.
    fn move_dtz(&mut self, position: &mut Position, history: &[u64]) -> Option<i32> {
        let mut dtz = if position.halfmove_clock() == 0 {
            // The move zeroed the clock: its DTZ is decided by the verdict
            // it reached, one of -101/-1/0/1/101.
            let (wdl, _) = self.wdl_search(position, false).ok()?;
            dtz_before_zeroing(wdl.negate())
        } else if let Some(outcome) = rule_boundary_outcome(position, history) {
            dtz_before_zeroing(outcome.negate())
        } else {
            let below = self.dtz_search(position).ok()?;
            let dtz = -below;
            // One ply passed since the root: the distance grows away from zero.
            dtz + dtz.signum()
        };
        // A checkmating move always ranks as distance one.
        if dtz == 2 && is_checkmate(position) {
            dtz = 1;
        }
        Some(dtz)
    }

    /// Used for ranking every root move by pure WDL when DTZ is missing.
    ///
    /// # Arguments
    ///
    /// * `position` - root position, restored on return
    /// * `legal` - legal root moves to rank
    /// * `history` - reversible pre-root keys, oldest first
    /// * `ranks` - receives ranks in move order, possibly incomplete on failure
    ///
    /// # Returns
    ///
    /// `None` when any probe failed.
    pub(super) fn rank_with_wdl(
        &mut self,
        position: &mut Position,
        legal: &[Move],
        history: &[u64],
        ranks: &mut Vec<i32>,
    ) -> Option<()> {
        for mv in legal {
            let undo = position.make_move(*mv).ok()?;
            let wdl = if let Some(outcome) = rule_boundary_outcome(position, history) {
                Some(outcome.negate())
            } else {
                self.wdl_search(position, false)
                    .ok()
                    .map(|(wdl, _)| wdl.negate())
            };
            position.unmake_move(*mv, undo);
            ranks.push(rank_from_wdl(wdl?));
        }
        Some(())
    }
}

/// Detects any same-side recurrence within the current reversible segment.
/// The caller supplies only pre-root keys, so the root key is visited last.
fn has_repeated(history: &[u64], root_key: u64) -> bool {
    history
        .iter()
        .copied()
        .chain(std::iter::once(root_key))
        .enumerate()
        .any(|(index, key)| {
            history[..index]
                .iter()
                .rev()
                .skip(1)
                .step_by(2)
                .any(|&prev| prev == key)
        })
}

/// Detects a third occurrence among the played positions still eligible for repetition.
/// The last pre-root key is two plies before the child. Zeroing moves have no history.
fn is_threefold_child(position: &Position, history: &[u64]) -> bool {
    let plies = usize::from(position.halfmove_clock());
    if history.len() < 3 || plies < 4 {
        return false;
    }
    let child_key = position.key();
    history
        .iter()
        .rev()
        .step_by(2)
        .take(plies / 2)
        .filter(|&&key| key == child_key)
        .nth(1)
        .is_some()
}

/// Adjudicates a child at the clock, material or threefold boundary while
/// preserving checkmate precedence. Returns `None` when the tables must decide.
fn rule_boundary_outcome(position: &Position, history: &[u64]) -> Option<Wdl> {
    if position.halfmove_clock() < 100
        && !position.is_insufficient_material()
        && !is_threefold_child(position, history)
    {
        return None;
    }
    if is_checkmate(position) {
        Some(Wdl::Loss)
    } else {
        Some(Wdl::Draw)
    }
}

/// Used for converting a root move's DTZ into its rank.
///
/// Certain wins rank at the top band; wins that risk the fifty-move rule
/// rank by how much clock margin remains; losses mirror the same scheme
/// below zero and draws rank zero.
///
/// # Arguments
///
/// * `dtz` - move's signed DTZ from the root
/// * `cnt50` - root position's halfmove clock
/// * `repeated` - whether a position has recurred since the last zeroing move
///
/// # Returns
///
/// The move's rank; higher is better.
pub(crate) fn rank_from_dtz(dtz: i32, cnt50: i32, repeated: bool) -> i32 {
    match dtz.cmp(&0) {
        std::cmp::Ordering::Greater => {
            if dtz + cnt50 <= 99 {
                MAX_DTZ_RANK - if repeated { dtz } else { 0 }
            } else {
                MAX_DTZ_RANK / 2 - (dtz + cnt50)
            }
        }
        std::cmp::Ordering::Less => {
            if -dtz * 2 + cnt50 < 100 {
                -MAX_DTZ_RANK
            } else {
                -MAX_DTZ_RANK / 2 + (-dtz + cnt50)
            }
        }
        std::cmp::Ordering::Equal => 0,
    }
}

/// Used for converting a root move's WDL verdict into its rank.
///
/// # Arguments
///
/// * `wdl` - verdict from the root mover's point of view
///
/// # Returns
///
/// The move's rank on the same scale as [`rank_from_dtz`].
pub(crate) fn rank_from_wdl(wdl: Wdl) -> i32 {
    match wdl {
        Wdl::Loss => -MAX_DTZ_RANK,
        Wdl::BlessedLoss => -MAX_DTZ_RANK + 101,
        Wdl::Draw => 0,
        Wdl::CursedWin => MAX_DTZ_RANK - 101,
        Wdl::Win => MAX_DTZ_RANK,
    }
}
