//! Compile-time selection of coefficient observation during evaluation.

use janus_core::{Color, PieceKind};

/// Accumulates white-relative coefficients before tapering.
pub(super) trait Trace {
    /// Enables observations that require extra work with a tracing sink.
    const ENABLED: bool;

    /// Credit the two phase coefficients of one parameter slot.
    fn add(&mut self, slot: usize, middle: f64, ending: f64);

    /// Credit a phase-independent coefficient.
    #[inline]
    fn flat(&mut self, slot: usize, amount: f64) {
        self.add(slot, amount, amount);
    }

    /// Record how many pieces of one kind reached the opposing king zone.
    fn king_attack(&mut self, color: Color, kind: PieceKind, count: i32);

    /// Return the per-kind king-zone counts during the pressure calculation.
    fn king_attackers(&self, color: Color) -> [i32; 5];

    /// Credit a frozen term in each phase.
    fn constant(&mut self, middle: f64, ending: f64);
}

/// Compile away all coefficient observations in the scoring paths.
pub(super) struct NoTrace;

impl Trace for NoTrace {
    const ENABLED: bool = false;

    #[inline]
    fn add(&mut self, _slot: usize, _middle: f64, _ending: f64) {}

    #[inline]
    fn king_attack(&mut self, _color: Color, _kind: PieceKind, _count: i32) {}

    #[inline]
    fn king_attackers(&self, _color: Color) -> [i32; 5] {
        [0; 5]
    }

    #[inline]
    fn constant(&mut self, _middle: f64, _ending: f64) {}
}
