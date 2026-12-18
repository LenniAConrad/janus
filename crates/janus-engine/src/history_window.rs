//! The sliding window of real game positions a neural evaluator encodes along
//! one MCTS descent.
//!
//! The LC0J CNN and the BT4 transformer both feed their encoders the newest
//! [`HISTORY`] positions ending at the position being evaluated. The window
//! starts from the UCI game history ending at the search root, is reset at the
//! root of every simulation, and slides by one position per descendant.
//! [`HistoryWindow`] is the one implementation of that rule, so the two
//! evaluators cannot drift apart on it.
//!
//! Invariants: neither buffer ever holds more than [`HISTORY`] positions, both
//! are reserved by the caller before a model is published so no later `push`
//! or `extend` reaches the allocator, and a root that differs from the final
//! retained game position discards the game history instead of crossing games
//! or `position` commands. Matching also checks double-push history because it
//! can change the predecessor reconstructed by the BT4 encoder.
//!
//! [`HISTORY`]: crate::bt4_encoding::HISTORY
//! [`HistoryWindow`]: crate::history_window::HistoryWindow

#![cfg_attr(not(test), deny(clippy::indexing_slicing))]

use janus_core::Position;

use crate::bt4_encoding::HISTORY;

/// Used for holding the configured root history and the path currently being
/// walked, for one neural evaluator.
///
/// The root history is replaced only by [`HistoryWindow::set_root`]; the active
/// window is rebuilt from it by [`HistoryWindow::begin_path`] and extended by
/// [`HistoryWindow::append`].
#[derive(Debug)]
pub(crate) struct HistoryWindow {
    /// Used for the newest [`HISTORY`] real game positions ending at the
    /// configured MCTS root.
    root: Vec<Position>,
    /// Used for the root history extended by the descendants selected in one
    /// MCTS simulation, newest last.
    active: Vec<Position>,
}

/// Compares the board and any history used to reconstruct earlier planes.
///
/// # Arguments
///
/// * `retained` - newest position in the window, if present
/// * `position` - position to match against the window
fn matches_position(retained: Option<&Position>, position: &Position) -> bool {
    retained.is_some_and(|retained| {
        retained == position
            && retained.double_push_history_square() == position.double_push_history_square()
    })
}

impl HistoryWindow {
    /// Used for wrapping two buffers the caller has already reserved
    /// fallibly, so the window never allocates after admission.
    ///
    /// # Arguments
    ///
    /// * `root` - empty buffer with capacity for [`HISTORY`] positions
    /// * `active` - empty buffer with capacity for [`HISTORY`] positions
    ///
    /// # Returns
    ///
    /// A window with no root history and an empty active path.
    pub(crate) const fn from_reserved(root: Vec<Position>, active: Vec<Position>) -> Self {
        Self { root, active }
    }

    /// Used for retaining the newest [`HISTORY`] game positions ending at an
    /// MCTS root and clearing the active path.
    ///
    /// An empty slice clears temporal context.
    ///
    /// # Arguments
    ///
    /// * `history_oldest_to_newest` - real game positions, oldest first,
    ///   ending at the intended MCTS root
    pub(crate) fn set_root(&mut self, history_oldest_to_newest: &[Position]) {
        self.root.clear();
        let first = history_oldest_to_newest.len().saturating_sub(HISTORY);
        self.root
            .extend(history_oldest_to_newest.iter().skip(first).cloned());
        self.active.clear();
    }

    /// Used for resetting the active path at the start of a simulation.
    ///
    /// When `root` equals the newest retained game position the whole retained
    /// history is copied; otherwise the window restarts from `root` alone,
    /// discarding stale history.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the MCTS path about to be walked
    pub(crate) fn begin_path(&mut self, root: &Position) {
        self.active.clear();
        if matches_position(self.root.last(), root) {
            self.active.extend(self.root.iter().cloned());
        } else {
            self.active.push(root.clone());
        }
    }

    /// Used for appending one descendant while keeping at most [`HISTORY`]
    /// positions.
    ///
    /// A position equal to the newest entry is ignored; otherwise the oldest
    /// entry is dropped once the window is full.
    ///
    /// # Arguments
    ///
    /// * `position` - descendant position selected by the current simulation
    pub(crate) fn append(&mut self, position: &Position) {
        if self.ends_at(position) {
            return;
        }
        if self.active.len() == HISTORY {
            self.active.remove(0);
        }
        self.active.push(position.clone());
    }

    /// Used for the positions an encoder reads for the current path, oldest
    /// first.
    ///
    /// # Returns
    ///
    /// The active window; empty until [`HistoryWindow::begin_path`] runs.
    pub(crate) fn active(&self) -> &[Position] {
        &self.active
    }

    /// Used for checking whether the active path ends at a position, so its
    /// history can be encoded instead of the position alone.
    ///
    /// # Arguments
    ///
    /// * `position` - position about to be evaluated
    ///
    /// # Returns
    ///
    /// `true` when the newest active entry matches the position and its
    /// double-push history.
    pub(crate) fn ends_at(&self, position: &Position) -> bool {
        matches_position(self.active.last(), position)
    }

    /// Used for the retained game history the next path starts from.
    ///
    /// # Returns
    ///
    /// The root history, oldest first; empty when none was configured.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(crate) fn root(&self) -> &[Position] {
        &self.root
    }

    /// Used for the capacity both buffers were admitted with.
    ///
    /// # Returns
    ///
    /// The smaller of the two buffers' capacities.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(crate) fn capacity(&self) -> usize {
        self.root.capacity().min(self.active.capacity())
    }
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Used for building a game of `length` distinct positions from the start.
    ///
    /// # Arguments
    ///
    /// * `length` - number of positions including the start
    ///
    /// # Returns
    ///
    /// The positions, oldest first.
    fn game(length: usize) -> Vec<Position> {
        let mut positions = vec![Position::start()];
        let mut position = Position::start();
        for move_text in [
            "a2a3", "a7a6", "b2b3", "b7b6", "c2c3", "c7c6", "d2d3", "d7d6", "e2e3", "e7e6", "f2f3",
        ] {
            if positions.len() == length {
                break;
            }
            let mv = position.parse_uci_move(move_text).unwrap();
            position.make_move(mv).unwrap();
            positions.push(position.clone());
        }
        positions
    }

    /// Used for building an empty window with the production reservation.
    ///
    /// # Returns
    ///
    /// A window whose buffers hold [`HISTORY`] positions without growing.
    fn window() -> HistoryWindow {
        HistoryWindow::from_reserved(Vec::with_capacity(HISTORY), Vec::with_capacity(HISTORY))
    }

    /// Used for verifying that only the newest [`HISTORY`] positions are kept
    /// and that setting the root clears the active path.
    #[test]
    fn root_keeps_the_newest_window_and_clears_the_path() {
        let positions = game(HISTORY + 3);
        let mut history = window();
        history.set_root(&positions[..2]);
        history.begin_path(&positions[1]);
        assert_eq!(history.active().len(), 2);

        history.set_root(&positions);
        assert_eq!(history.root(), &positions[positions.len() - HISTORY..]);
        assert!(history.active().is_empty());

        history.set_root(&[]);
        assert!(history.root().is_empty());
    }

    /// Used for verifying that a path starts from the whole retained history
    /// at a matching root and from the supplied root alone otherwise.
    #[test]
    fn path_starts_from_history_only_at_the_configured_root() {
        let positions = game(5);
        let mut history = window();
        history.set_root(&positions);

        history.begin_path(positions.last().unwrap());
        assert_eq!(history.active(), positions.as_slice());
        assert!(history.ends_at(positions.last().unwrap()));
        assert!(!history.ends_at(&positions[0]));

        history.begin_path(&Position::start());
        assert_eq!(history.active(), [Position::start()]);
    }

    /// Checks that equal rule positions with different predecessor inputs
    /// do not share a history window.
    #[test]
    fn path_matching_distinguishes_double_push_history() {
        let with_history = Position::from_fen("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1").unwrap();
        let without_history = Position::from_fen(&with_history.to_fen()).unwrap();
        assert_eq!(with_history, without_history);
        assert_ne!(
            with_history.double_push_history_square(),
            without_history.double_push_history_square()
        );

        let mut history = window();
        history.set_root(&[Position::start(), with_history.clone()]);
        history.begin_path(&with_history);
        assert_eq!(history.active().len(), 2);
        assert!(history.ends_at(&with_history));
        assert!(!history.ends_at(&without_history));

        history.begin_path(&without_history);
        assert_eq!(history.active().len(), 1);
        assert!(history.ends_at(&without_history));
    }

    /// Used for verifying that the window slides by one per descendant, never
    /// grows past [`HISTORY`], and ignores a repeat of its newest entry.
    #[test]
    fn append_slides_the_window_and_ignores_a_repeated_tip() {
        let positions = game(HISTORY + 1);
        let mut history = window();
        history.set_root(&positions[..HISTORY]);
        history.begin_path(&positions[HISTORY - 1]);
        assert_eq!(history.active().len(), HISTORY);

        history.append(&positions[HISTORY - 1]);
        assert_eq!(history.active(), &positions[..HISTORY]);

        history.append(&positions[HISTORY]);
        assert_eq!(history.active().len(), HISTORY);
        assert_eq!(history.active(), &positions[1..=HISTORY]);
        assert!(history.capacity() >= HISTORY);
    }
}
