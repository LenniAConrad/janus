//! Bounded and fallible transposition-table admission for both table types.

use super::*;
use crate::memory::{hash_memory_cap_mb, write_alpha_beta_admission, MIN_TT_ENTRIES};
use crate::DEFAULT_HASH_MB;
use std::io::Write;

/// Used for verifying that refusal of every hash size disables search without
/// reaching either table type's infallible constructor.
#[test]
fn minimum_hash_allocation_failure_produces_an_empty_pool() {
    let evaluator = JanusEvaluator::Classical;
    let local = alpha_beta_workers_with_allocators(
        &evaluator,
        1,
        DEFAULT_HASH_MB,
        None,
        |_, _| None,
        |_, _| None,
    );
    let shared = alpha_beta_workers_with_allocators(
        &evaluator,
        2,
        DEFAULT_HASH_MB,
        None,
        |_, _| None,
        |_, _| None,
    );
    assert!(local.is_empty());
    assert!(shared.is_empty());
}

/// Used for proving that hash admission is pure with respect to global output
/// and that the coordinator emits one bounded, fallible final diagnostic.
#[test]
fn hash_admission_diagnostics_use_only_the_coordinator_sink() {
    struct RefusingWriter;
    impl Write for RefusingWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected coordinator output refusal",
            ))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let evaluator = JanusEvaluator::Classical;
    let disabled = alpha_beta_workers_with_allocators(
        &evaluator,
        1,
        DEFAULT_HASH_MB,
        None,
        |_, _| None,
        |_, _| None,
    );
    let mut output = Vec::new();
    write_alpha_beta_admission(&disabled, DEFAULT_HASH_MB, None, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "info string hash or alpha-beta worker allocation failed at 32 MiB including the minimum table; search pool disabled\n"
    );

    let reduced = alpha_beta_workers_with_allocators(
        &evaluator,
        1,
        DEFAULT_HASH_MB,
        None,
        |entries, workers| {
            assert_eq!(workers, 1);
            if entries == MIN_TT_ENTRIES {
                TranspositionTable::try_new_with_workers(entries, workers)
            } else {
                None
            }
        },
        |_, _| None,
    );
    assert_eq!(reduced.len(), 1);
    let mut output = Vec::new();
    write_alpha_beta_admission(&reduced, DEFAULT_HASH_MB, None, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "info string hash allocation of 32 MiB failed; using 1 MiB\n"
    );

    let full = alpha_beta_workers(&evaluator, 1, 1, None);
    let mut output = Vec::new();
    write_alpha_beta_admission(&full, 1, None, &mut output).unwrap();
    assert!(output.is_empty());

    let error = write_alpha_beta_admission(&disabled, DEFAULT_HASH_MB, None, &mut RefusingWriter)
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
}

/// Used for proving that a rebuild capped by available memory never asks the
/// allocator for the larger table, for the local and the shared table, and
/// says why the table is smaller than requested.
#[test]
fn a_memory_capped_rebuild_never_requests_the_table_that_does_not_fit() {
    let evaluator = JanusEvaluator::Classical;
    let available = 16 * 1024 * 1024;
    let mut local_requests = Vec::new();
    let local = alpha_beta_workers_with_allocators(
        &evaluator,
        1,
        64,
        Some(available),
        |entries, workers| {
            local_requests.push((entries, workers));
            TranspositionTable::try_new_with_workers(entries, workers)
        },
        |_, _| None,
    );
    let expected_local = 1 << 19;
    assert_eq!(local_requests, vec![(expected_local, 1)]);
    assert!(expected_local * TranspositionTable::ENTRY_BYTES <= 12 * 1024 * 1024);
    assert_eq!(local.len(), 1);
    assert_eq!(local[0].transposition_entries(), expected_local);

    let mut shared_requests = Vec::new();
    let shared = alpha_beta_workers_with_allocators(
        &evaluator,
        2,
        64,
        Some(available),
        |_, _| None,
        |entries, workers| {
            shared_requests.push((entries, workers));
            SharedTranspositionTable::try_new_with_workers(entries, workers)
        },
    );
    let expected_shared = 1 << 18;
    assert_eq!(shared_requests, vec![(expected_shared, 2)]);
    assert!(expected_shared * SharedTranspositionTable::ENTRY_BYTES <= 12 * 1024 * 1024);
    assert_eq!(shared.len(), 2);

    let cap = hash_memory_cap_mb(1, 64, Some(available));
    assert_eq!(cap, Some(16));
    let mut output = Vec::new();
    write_alpha_beta_admission(&local, 64, cap, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "info string hash of 64 MiB exceeds three quarters of the 16 MiB of available memory; using 16 MiB (8 MiB table)\n"
    );

    assert_eq!(hash_memory_cap_mb(1, 64, Some(1 << 30)), None);
    assert_eq!(hash_memory_cap_mb(2, 64, None), None);
    let mut uncapped = Vec::new();
    let full = alpha_beta_workers_with_allocators(
        &evaluator,
        1,
        64,
        Some(1 << 30),
        |entries, workers| {
            uncapped.push(entries);
            TranspositionTable::try_new_with_workers(entries, workers)
        },
        |_, _| None,
    );
    assert_eq!(uncapped, vec![requested_hash_entries(64)]);
    let mut output = Vec::new();
    write_alpha_beta_admission(&full, 64, None, &mut output).unwrap();
    assert!(output.is_empty());
}

/// A reduced local table below the packing threshold can occupy a
/// fractional number of mebibytes. Never report that as a zero-byte table.
#[test]
fn admission_reports_actual_small_table_storage() {
    let workers = alpha_beta_workers_with_allocators(
        &JanusEvaluator::Classical,
        1,
        64,
        Some(1024 * 1024),
        TranspositionTable::try_new_with_workers,
        |_, _| None,
    );
    assert_eq!(workers[0].transposition_entries(), MIN_TT_ENTRIES);
    let mut output = Vec::new();
    write_alpha_beta_admission(&workers, 64, Some(1), &mut output).unwrap();
    assert!(String::from_utf8(output)
        .unwrap()
        .ends_with("using 1 MiB (768 KiB table)\n"));
}
