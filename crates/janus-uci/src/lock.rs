//! The one way this crate locks a `Mutex`.
//!
//! The loaded neural network and the search-resource slots are shared between
//! the coordinator and its search worker. In unwinding builds such as debug
//! and checked builds, a job can report its panic and let the engine keep
//! serving commands. [`lock_unpoisoned`] then recovers a poisoned guard.
//! The shipped release profile aborts on panic, so that recovery path is
//! available only in unwinding builds.
//!
//! [`lock_unpoisoned`]: crate::lock::lock_unpoisoned

use std::sync::{Mutex, MutexGuard};

/// Used for locking a mutex and recovering the guard when a previous holder
/// panicked while holding it.
///
/// Blocks until the lock is free, exactly like [`Mutex::lock`]; only the
/// poisoned case differs, where the inner value is returned as it was left.
///
/// # Arguments
///
/// * `mutex` - the shared network or resource slot to lock
///
/// # Returns
///
/// The guard over the protected value, poisoned or not.
pub(super) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
