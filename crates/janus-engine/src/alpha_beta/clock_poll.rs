//! When alpha-beta reads the hard clock once the opening every-node window
//! has passed.
//!
//! A fixed node interval makes time between clock reads depend on node cost.
//! [`ClockPoll`] times batches and sizes the next one from the last elapsed
//! duration so reads target [`CLOCK_POLL_TARGET_MICROS`], including time
//! when the operating system takes the core away.
//!
//! The schedule decides only when the clock is read. A search without a hard
//! clock never consults it, so fixed-depth and fixed-node searches are
//! untouched, and a clocked search computes the same tree up to the node at
//! which it notices its deadline.

use super::STOP_CHECK_INTERVAL;
use std::time::Duration;

/// Used for the wall time, in microseconds, that one batch of nodes between
/// two clock reads should take.
///
/// One read is a monotonic clock query of a few tens of nanoseconds, so a
/// millisecond keeps reading below a ten-thousandth of the search while
/// bounding the lateness the schedule adds to a deadline to about that long.
pub(super) const CLOCK_POLL_TARGET_MICROS: u64 = 1_000;

/// Used for the batch, in nodes, before the first scheduled read.
///
/// Small, so that an evaluator too slow for a long batch is not first given a
/// whole [`STOP_CHECK_INTERVAL`]; a fast one doubles back to that interval
/// within four reads.
pub(super) const CLOCK_POLL_FIRST_INTERVAL: u64 = 64;

/// Node schedule of hard-clock reads after the opening every-node window.
///
/// The batch halves, down to one node, after a batch that took longer than
/// [`CLOCK_POLL_TARGET_MICROS`], and doubles, up to [`STOP_CHECK_INTERVAL`],
/// after one that took at most half of it; between the two it holds, so a
/// batch costing about the target does not oscillate. The batch is always a
/// power of two. Owned by one `SearchContext`, so each Lazy-SMP worker times
/// its own nodes.
#[derive(Clone, Copy, Debug)]
pub(super) struct ClockPoll {
    /// Used for the node count at or after which the clock is read next;
    /// `u64::MAX` when the search has no hard clock.
    next: u64,
    /// Used for the current batch length in nodes.
    interval: u64,
    /// Used for the search's elapsed time at the previous scheduled read, or
    /// `None` before the first, which only anchors the timing.
    last: Option<Duration>,
}

impl ClockPoll {
    /// Used for opening the schedule of one search.
    ///
    /// # Arguments
    ///
    /// * `clocked` - whether the search has any hard deadline; without one
    ///   no read is ever due
    ///
    /// # Returns
    ///
    /// A schedule whose first read is due at once when `clocked`.
    pub(super) const fn new(clocked: bool) -> Self {
        Self {
            next: if clocked { 0 } else { u64::MAX },
            interval: CLOCK_POLL_FIRST_INTERVAL,
            last: None,
        }
    }

    /// Used for asking whether the node just entered should read the clock.
    ///
    /// # Arguments
    ///
    /// * `nodes` - nodes entered so far, including this one
    ///
    /// # Returns
    ///
    /// `true` once `nodes` reaches the scheduled read.
    pub(super) const fn due(&self, nodes: u64) -> bool {
        nodes >= self.next
    }

    /// Used for recording one scheduled read and scheduling the next.
    ///
    /// # Arguments
    ///
    /// * `nodes` - nodes entered when the clock was read
    /// * `elapsed` - search time the read returned
    pub(super) fn record(&mut self, nodes: u64, elapsed: Duration) {
        if let Some(last) = self.last {
            let batch = elapsed.saturating_sub(last);
            let target = Duration::from_micros(CLOCK_POLL_TARGET_MICROS);
            if batch > target {
                self.interval = (self.interval / 2).max(1);
            } else if batch.saturating_mul(2) <= target {
                self.interval = self.interval.saturating_mul(2).min(STOP_CHECK_INTERVAL);
            }
        }
        self.last = Some(elapsed);
        self.next = nodes.saturating_add(self.interval);
    }

    /// Used for reading the current batch length in tests.
    ///
    /// # Returns
    ///
    /// Nodes between the last scheduled read and the next.
    #[cfg(test)]
    pub(super) const fn interval(&self) -> u64 {
        self.interval
    }
}
