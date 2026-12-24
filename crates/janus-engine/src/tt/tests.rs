//! Unit tests covering payload packing, replacement policy, telemetry, and
//! the shared table's seqlock consistency protocol.

use super::*;
use crate::threading::take_scoped_spawn_attempts;
use std::sync::{Arc, Barrier};
use std::thread;

/// Used for verifying that packing and unpacking preserve the depth,
/// score, bound, and move fields across representative values.
///
/// Includes depth truncation at the 13-bit boundary, signed score limits,
/// raw move patterns, and both PV settings without disturbing other fields.
#[test]
fn payload_round_trips_all_fields() {
    for (score, bound) in [
        (123_456, Bound::Exact),
        (-876_543, Bound::Lower),
        (i32::MIN, Bound::Upper),
        (i32::MAX, Bound::Exact),
    ] {
        for depth in [0, 1, 0x1fff, 0x2000, u16::MAX] {
            for best_move in [NO_MOVE, 0x1234, u16::MAX] {
                let base = TtPayload::new(depth, score, bound, best_move);
                assert!(!base.was_pv());
                for pv in [false, true] {
                    let payload = base.with_pv(pv);
                    assert_eq!(payload.depth(), depth & 0x1fff);
                    assert_eq!(payload.score(), score);
                    assert_eq!(payload.bound(), bound);
                    assert_eq!(payload.best_move_raw(), best_move);
                    assert_eq!(payload.was_pv(), pv);
                    assert_eq!(payload.with_pv(!pv).raw(), payload.raw() ^ (1 << 31));
                    assert_eq!(payload.with_pv(false), base);
                    assert_eq!(TtPayload::from_raw(payload.raw()), Some(payload));
                    assert!(TtPayload::from_raw(payload.raw() | (3 << 16)).is_none());
                }
            }
        }
    }
}

/// Used for verifying the replacement policy: a shallower same-generation
/// store is ignored, while equal depth or a newer generation replaces.
/// Neither PV setting changes the policy in the local or shared table.
#[test]
fn same_generation_preserves_deeper_entries() {
    let mut table = TranspositionTable::new(4);
    let shared = SharedTranspositionTable::new(4);
    let key = 0x1234_5678_9abc_def0;
    let deep = TtPayload::new(0x1fff, 42, Bound::Exact, 1);
    let shallow = TtPayload::new(4, 99, Bound::Lower, 2);
    for (payload, generation, expected) in [
        (deep, 7, deep),
        (shallow.with_pv(true), 7, deep),
        (deep.with_pv(true), 7, deep.with_pv(true)),
        (shallow, 7, deep.with_pv(true)),
        (shallow, 8, shallow),
    ] {
        table.store(key, payload, generation);
        shared.store(key, payload, generation);
        let hit = table.probe(key).unwrap();
        assert_eq!(hit.payload, expected);
        assert_eq!(hit.generation, generation);
        assert_eq!(shared.probe(key), Some(hit));
    }
}

/// Used for verifying that keys mapping to the same bucket never validate
/// against each other's stored data.
#[test]
fn colliding_keys_do_not_false_hit() {
    let mut table = TranspositionTable::new(1);
    table.store(1, TtPayload::new(1, 10, Bound::Exact, NO_MOVE), 1);
    assert!(table.probe(1).is_some());
    assert!(table.probe(2).is_none());
    table.store(2, TtPayload::new(2, 20, Bound::Upper, NO_MOVE), 1);
    assert!(table.probe(1).is_none());
    assert_eq!(table.probe(2).unwrap().payload.score(), 20);
}

/// Used for verifying that clearing discards stored entries while keeping
/// the bucket allocation size unchanged.
#[test]
fn clear_removes_entries_without_resizing() {
    let mut table = TranspositionTable::new(8);
    table.store(1, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 1);
    table.clear();
    assert_eq!(table.len(), 8);
    assert!(table.probe(1).is_none());
}

/// Verifies that a local table at the parallel threshold prefaults and
/// clears a stored entry on the calling thread.
#[test]
fn clear_at_one_thread_spawns_no_thread() {
    take_scoped_spawn_attempts();
    let mut table = TranspositionTable::try_new_with_workers(PARALLEL_CLEAR_THRESHOLD, 1).unwrap();
    let prefault_attempts = take_scoped_spawn_attempts();

    let key = PARALLEL_CLEAR_THRESHOLD as u64 - 1;
    table.store(key, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 1);
    assert!(table.probe(key).is_some());
    table.clear_with_workers(1);
    let clear_attempts = take_scoped_spawn_attempts();

    assert!(table.probe(key).is_none());
    assert_eq!(table.len(), PARALLEL_CLEAR_THRESHOLD);
    assert_eq!(
        (prefault_attempts, clear_attempts),
        (0, 0),
        "spawn attempts (prefault, dirty clear)"
    );
}

/// Verifies that both the configured cap and host availability bound the
/// worker count, with at least one thread for inline maintenance.
#[test]
fn maintenance_workers_respects_both_limits() {
    for (configured, available, expected) in [
        (0, 0, 1),
        (0, 8, 1),
        (8, 0, 1),
        (1, 8, 1),
        (2, 8, 2),
        (8, 2, 2),
    ] {
        assert_eq!(maintenance_workers(configured, available), expected);
    }
}

/// Verifies that shared-table maintenance uses two workers when available
/// and skips the sweep once the table is empty.
#[test]
fn shared_maintenance_respects_two_worker_cap() {
    let available = thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let expected_attempts = if available >= 2 { 2 } else { 0 };
    take_scoped_spawn_attempts();
    let mut table =
        SharedTranspositionTable::try_new_with_workers(PARALLEL_CLEAR_THRESHOLD, 2).unwrap();
    let prefault_attempts = take_scoped_spawn_attempts();

    let keys = [0, PARALLEL_CLEAR_THRESHOLD as u64 - 1];
    for key in keys {
        table.store(key, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 1);
        assert!(table.probe(key).is_some());
    }
    table.clear_with_workers(2);
    let clear_attempts = take_scoped_spawn_attempts();
    for key in keys {
        assert!(table.probe(key).is_none());
    }

    table.clear_with_workers(2);
    let empty_clear_attempts = take_scoped_spawn_attempts();
    assert_eq!(
        (prefault_attempts, clear_attempts, empty_clear_attempts),
        (expected_attempts, expected_attempts, 0),
        "spawn attempts (prefault, dirty clear, known-empty clear)"
    );
    for key in keys {
        table.store(key, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 1);
    }
    table.clear_exclusive(2);
    assert_eq!(take_scoped_spawn_attempts(), 0);
    assert!(keys.into_iter().all(|key| table.probe(key).is_none()));
    table.clear_exclusive(2);
    assert_eq!(take_scoped_spawn_attempts(), 0);

    // Only the epoch wrap needs the bounded parallel sweep.
    table.epoch = EPOCH_MASK;
    for key in keys {
        table.store(key, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 1);
    }
    table.clear_exclusive(2);
    assert_eq!(take_scoped_spawn_attempts(), expected_attempts);
    assert!(keys.into_iter().all(|key| table.probe(key).is_none()));
}

/// Used for verifying that a stored slot decodes to the entry written and
/// that the zeroed slot a fresh allocation holds is an empty bucket.
#[test]
fn slots_round_trip_entries_and_zero_is_empty() {
    let empty = Entry::from_slot(EMPTY_SLOT);
    assert!(!empty.occupied);
    assert_eq!(
        (empty.key_xor_data, empty.data, empty.generation),
        (0, 0, 0)
    );
    for (key_xor_data, data) in [(0, 0), (u64::MAX, 1), (0x0123_4567_89ab_cdef, u64::MAX)] {
        for generation in [0, 1, 0x7fff, u16::MAX] {
            for occupied in [false, true] {
                let entry = Entry {
                    key_xor_data,
                    data,
                    generation,
                    occupied,
                };
                let decoded = Entry::from_slot(entry.to_slot());
                assert_eq!(
                    (
                        decoded.key_xor_data,
                        decoded.data,
                        decoded.generation,
                        decoded.occupied
                    ),
                    (key_xor_data, data, generation, occupied)
                );
            }
        }
    }
}

/// Used for verifying that a table is known empty from allocation until a
/// store, that clearing it then leaves nothing behind, and that clearing a
/// known-empty table changes nothing.
#[test]
fn clear_sweeps_only_a_table_something_was_stored_in() {
    let mut table = TranspositionTable::new(1 << 12);
    assert!(table.known_empty);
    assert!((0..1 << 12).all(|key| table.probe(key).is_none()));
    table.clear();
    assert!(table.known_empty);

    table.store(5, TtPayload::new(3, 9, Bound::Lower, NO_MOVE), 2);
    assert!(!table.known_empty);
    table.clear();
    assert!(table.known_empty);
    assert!(table.probe(5).is_none());
    assert_eq!(table.hashfull_per_mille(2), 0);

    table.store(5, TtPayload::new(3, 9, Bound::Lower, NO_MOVE), 2);
    table.clear();
    assert!(table.probe(5).is_none());
}

/// Used for verifying that the prefault writes one slot per page and
/// nothing else, on one thread for a small slice and across threads for a
/// large one.
#[test]
fn prefault_writes_one_slot_per_page() {
    let stride = PREFAULT_STRIDE_BYTES / std::mem::size_of::<u64>();
    let mut small = vec![0_u64; 10 * stride + 3];
    prefault_in_parallel(&mut small, 2, || 1);
    let written: Vec<usize> = (0..small.len())
        .filter(|&index| small[index] == 1)
        .collect();
    assert_eq!(
        written,
        (0..small.len()).step_by(stride).collect::<Vec<_>>()
    );

    let mut large = vec![0_u64; PARALLEL_CLEAR_THRESHOLD + 5];
    prefault_in_parallel(&mut large, 2, || 1);
    let written: Vec<usize> = (0..large.len())
        .filter(|&index| large[index] == 1)
        .collect();
    assert_eq!(written.first(), Some(&0));
    assert!(written.windows(2).all(|pair| pair[1] - pair[0] <= stride));
    assert!(large.len() - written[written.len() - 1] <= stride);
    let workers = thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(2);
    assert!(written.len() <= large.len() / stride + workers);
}

/// Used for verifying that occupancy telemetry counts only the requested
/// generation and scales sub-sample tables to the per-mille range.
#[test]
fn hashfull_counts_only_the_requested_generation_and_scales_small_tables() {
    let mut table = TranspositionTable::new(8);
    for index in 0..4 {
        table.store(index, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 7);
    }
    for index in 4..6 {
        table.store(index, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 6);
    }

    assert_eq!(table.hashfull_per_mille(7), 500);
    assert_eq!(table.hashfull_per_mille(6), 250);
    assert_eq!(table.hashfull_per_mille(5), 0);
}

/// Used for verifying that occupancy telemetry inspects only the fixed
/// 1,000-bucket prefix of a larger table.
#[test]
fn hashfull_samples_only_a_fixed_prefix() {
    let mut table = TranspositionTable::new(2_048);
    table.store(1_500, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 9);
    assert_eq!(table.hashfull_per_mille(9), 0);

    table.store(0, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 9);
    assert_eq!(table.hashfull_per_mille(9), 1);
}

/// Used for verifying that constructing a table with a non-power-of-two
/// size panics with the documented message.
#[test]
#[should_panic(expected = "TT size must be a power of two")]
fn table_rejects_non_power_of_two_sizes() {
    let _ = TranspositionTable::new(3);
}

/// Used for verifying that the shared table's single-threaded behavior is
/// operation-for-operation identical to the sequential reference table.
///
/// Drives both tables with the same pseudo-random store/probe stream,
/// including clears within a generation, bucket-colliding keys, 13-bit depths,
/// and both PV settings.
#[test]
fn shared_table_matches_the_sequential_reference_model() {
    let mut reference = TranspositionTable::new(64);
    let shared = SharedTranspositionTable::new(64);
    let mut state = 0x8a5c_27d4_13e9_b601_u64;
    for operation in 0..20_000_u32 {
        if operation % 37 == 0 {
            reference.clear();
            shared.clear();
        }
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let key = state ^ (state.rotate_left(23));
        let generation = u16::try_from(operation / 257 + 1).unwrap();
        let depth = u16::try_from((state >> 17) & 0x1fff).unwrap();
        let score = i32::from_ne_bytes(u32::try_from(state >> 32).unwrap().to_ne_bytes());
        let bound = match state % 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            _ => Bound::Upper,
        };
        let payload = TtPayload::new(depth, score, bound, NO_MOVE).with_pv(state & 1 != 0);
        reference.store(key, payload, generation);
        shared.store(key, payload, generation);

        assert_eq!(shared.probe(key), reference.probe(key));
        let colliding_key = key ^ 64;
        assert_eq!(shared.probe(colliding_key), reference.probe(colliding_key));
    }
}

/// Used for verifying that generation advancement, clearing, and
/// occupancy telemetry stay coordinated on the shared table.
#[test]
fn shared_generation_clear_and_hashfull_are_coordinated() {
    let shared = SharedTranspositionTable::new(8);
    assert_eq!(shared.generation(), 0);
    let first = shared.advance_generation();
    assert_eq!(first, 1);
    assert_eq!(shared.generation(), first);
    for key in 0..4 {
        shared.store(key, TtPayload::new(2, 17, Bound::Exact, NO_MOVE), first);
    }
    assert_eq!(shared.hashfull_per_mille(first), 500);

    let second = shared.advance_generation();
    assert_eq!(second, 2);
    assert_eq!(shared.hashfull_per_mille(second), 0);
    shared.clear();
    assert_eq!(shared.generation(), 0);
    assert_eq!(shared.hashfull_per_mille(first), 0);
    for key in 0..8 {
        assert!(shared.probe(key).is_none());
    }
    // A stale deeper payload must not block reuse in the same generation, even at key zero.
    let payload = TtPayload::new(1, -4, Bound::Lower, NO_MOVE);
    shared.store(0, payload, first);
    assert_eq!(
        shared.probe(0),
        Some(TtHit {
            payload,
            generation: first
        })
    );
}

/// Used for verifying that the shared table skips only a sweep that would
/// change nothing, always resets the generation, and sweeps an entry stored
/// after a clear at the next clear.
#[test]
fn shared_clear_sweeps_only_a_table_something_was_stored_in() {
    let shared = SharedTranspositionTable::new(1 << 12);
    assert!(shared.known_empty.load(Ordering::Acquire));
    assert!((0..1 << 12).all(|key| shared.probe(key).is_none()));
    let first = shared.advance_generation();
    shared.clear();
    assert_eq!(shared.generation(), 0);
    assert!(shared.known_empty.load(Ordering::Acquire));

    shared.store(7, TtPayload::new(4, -3, Bound::Upper, NO_MOVE), first);
    assert!(!shared.known_empty.load(Ordering::Acquire));
    shared.clear();
    assert!(shared.known_empty.load(Ordering::Acquire));
    assert!(shared.probe(7).is_none());

    shared.store(7, TtPayload::new(4, -3, Bound::Upper, NO_MOVE), first);
    shared.clear();
    assert!(shared.probe(7).is_none());
}

/// Used for verifying that the line section keeps an entry after the main
/// bucket it shared a position with is reused, that main stores never reach
/// it, and that it follows the main section's replacement rule
/// (`JAN-UCI-035`).
#[test]
fn a_line_entry_outlives_its_main_bucket_being_reused() {
    assert_eq!(SharedTranspositionTable::new(1 << 4).lines.len(), 1 << 4);
    assert_eq!(SharedTranspositionTable::new(1 << 17).lines.len(), 1 << 16);
    let shared = SharedTranspositionTable::new(1);
    let line = TtPayload::new(6, 15, Bound::Exact, NO_MOVE);
    shared.store(1, line, 1);
    shared.store_line(1, line, &[], 1);
    shared.store(2, TtPayload::new(9, -4, Bound::Upper, NO_MOVE), 1);
    assert!(shared.probe(1).is_none());
    assert_eq!(shared.probe_line(1).unwrap().hit.payload, line);
    assert!(shared.probe_line(2).is_none());

    shared.store_line(2, TtPayload::new(5, 0, Bound::Exact, NO_MOVE), &[], 1);
    assert_eq!(shared.probe_line(1).unwrap().hit.payload, line);
    shared.store_line(2, TtPayload::new(6, 0, Bound::Exact, NO_MOVE), &[], 1);
    assert!(shared.probe_line(1).is_none());
    assert_eq!(shared.probe_line(2).unwrap().hit.payload.depth(), 6);
}

/// Used for verifying that a line entry's continuation is kept, cut at eight
/// moves, replaced only together with its entry, and never outlived by the
/// tail of a longer one it replaced (`JAN-UCI-035B`), and that the line
/// section costs the 3 MiB its bound documents.
#[test]
fn a_line_entry_carries_its_continuation_and_only_its_own() {
    assert_eq!(
        SHARED_LINE_BUCKETS * std::mem::size_of::<SharedLineEntry>(),
        3 << 20
    );
    let moves: Vec<Move> = (0..10_u16)
        .map(|index| Move::from_raw(0x0100 + index * 0x0241).unwrap())
        .collect();
    let shared = SharedTranspositionTable::new(1);
    let exact = |depth| TtPayload::new(depth, 0, Bound::Exact, moves[0].raw());
    shared.store_line(1, exact(4), &moves[1..4], 1);
    let hit = shared.probe_line(1).unwrap();
    assert_eq!(
        hit.hit,
        TtHit {
            payload: exact(4),
            generation: 1
        }
    );
    assert_eq!(hit.continuation, moves[1..4]);

    shared.store_line(1, exact(5), &moves, 1);
    assert_eq!(shared.probe_line(1).unwrap().continuation, moves[..8]);
    shared.store_line(1, exact(6), &moves[2..4], 1);
    assert_eq!(shared.probe_line(1).unwrap().continuation, moves[2..4]);
    shared.store_line(1, exact(6), &[], 1);
    assert!(shared.probe_line(1).unwrap().continuation.is_empty());

    shared.store_line(1, exact(9), &moves[..1], 1);
    shared.store_line(2, exact(3), &moves[5..], 1);
    assert!(shared.probe_line(2).is_none());
    let kept = shared.probe_line(1).unwrap();
    assert_eq!(kept.hit.payload.depth(), 9);
    assert_eq!(kept.continuation, moves[..1]);
    shared.store_line(2, exact(3), &moves[5..], 2);
    assert!(shared.probe_line(1).is_none());
    assert_eq!(shared.probe_line(2).unwrap().continuation, moves[5..]);
}

/// Used for verifying that the line section, including every continuation,
/// behaves operation for operation like a sequential model: the local table
/// for the entries, which the line section shares its replacement rule
/// with, and one remembered continuation per bucket, replaced exactly when
/// the model's entry is. Clears within a generation invalidate both sections.
#[test]
fn the_line_section_matches_the_sequential_reference_model() {
    let mut reference = TranspositionTable::new(64);
    let mut continuations: Vec<Vec<Move>> = vec![Vec::new(); 64];
    let shared = SharedTranspositionTable::new(64);
    assert_eq!(shared.lines.len(), 64);
    let mut state = 0x3c6e_f372_fe94_f82b_u64;
    for operation in 0..20_000_u32 {
        if operation % 37 == 0 {
            reference.clear();
            continuations.iter_mut().for_each(Vec::clear);
            shared.clear();
        }
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let key = state ^ (state.rotate_left(29));
        let generation = u16::try_from(operation / 257 + 1).unwrap();
        let depth = u16::try_from((state >> 17) & 0x1fff).unwrap();
        let length = usize::try_from((state >> 40) % 11).unwrap();
        let continuation: Vec<Move> = (0..length)
            .map(|index| {
                let raw = (state >> (index * 5)) % 0x5000;
                Move::from_raw(u16::try_from(raw).unwrap()).unwrap()
            })
            .collect();
        let own_move = u16::try_from((state >> 48) % 0x5000).unwrap();
        let payload = TtPayload::new(depth, 0, Bound::Exact, own_move);
        reference.store(key, payload, generation);
        if reference.probe(key)
            == Some(TtHit {
                payload,
                generation,
            })
        {
            continuations[bucket_index(key, 63)] = continuation
                .iter()
                .copied()
                .take(LINE_CONTINUATION_MOVES)
                .collect();
        }
        shared.store_line(key, payload, &continuation, generation);

        for probe in [key, key ^ 64] {
            let expected = reference.probe(probe).map(|hit| LineHit {
                hit,
                continuation: continuations[bucket_index(probe, 63)].clone(),
            });
            assert_eq!(shared.probe_line(probe), expected);
        }
    }
}

/// An idle owner can invalidate both sections without acquiring any bucket
/// lock. The old, deeper entry cannot prevent replacement after a reset.
#[test]
fn exclusive_clear_leaves_the_sequence_words_untouched() {
    let mut table = SharedTranspositionTable::new(1 << 8);
    let old = TtPayload::new(100, 31, Bound::Exact, NO_MOVE);
    let new = TtPayload::new(1, -8, Bound::Lower, NO_MOVE);
    let generation = table.advance_generation();
    let continuation = [Move::from_raw(0x0100).unwrap()];
    table.store(7, old, generation);
    table.store_line(7, old, &continuation, generation);
    let sequences = |table: &SharedTranspositionTable| {
        table
            .entries
            .iter()
            .chain(table.lines.iter().map(|line| &line.entry))
            .map(|entry| entry.sequence.load(Ordering::Acquire))
            .collect::<Vec<_>>()
    };
    let before = sequences(&table);
    table.clear_exclusive(1);
    assert_eq!(table.generation(), 0);
    assert!(table.probe(7).is_none());
    assert!(table.probe_line(7).is_none());
    assert_eq!(table.hashfull_per_mille(generation), 0);
    assert!(sequences(&table).iter().eq(&before));
    assert_eq!(table.advance_generation(), generation);
    table.store(7, new, generation);
    table.store_line(7, new, &[], generation);
    assert_eq!(table.probe(7).unwrap().payload, new);
    let line = table.probe_line(7).unwrap();
    assert_eq!(line.hit.payload, new);
    assert!(line.continuation.is_empty());
}

/// Leave the very first slot untouched until the epoch is reused. Cycling
/// only the other slot must never make that old score or line visible.
#[test]
fn exclusive_clear_sweeps_both_sections_before_epoch_reuse() {
    let mut table = SharedTranspositionTable::new(2);
    let deep = TtPayload::new(80, 90, Bound::Exact, NO_MOVE).with_pv(true);
    let shallow = TtPayload::new(1, 0, Bound::Lower, NO_MOVE);
    let continuation = [Move::from_raw(0x0100).unwrap()];
    table.store(0, deep, u16::MAX);
    table.store_line(0, deep, &continuation, u16::MAX);
    for epoch in 1..=u16::MAX {
        assert_eq!(table.epoch, u32::from(epoch) * EPOCH_STEP);
        table.store(1, shallow, 0);
        table.store_line(1, shallow, &[], 0);
        assert_eq!(table.hashfull_per_mille(0), 500);
        assert_eq!(table.probe_line(1).unwrap().hit.generation, 0);
        table.clear_exclusive(1);
        assert_eq!(table.hashfull_per_mille(0), 0);
        assert!(table.probe(0).is_none() && table.probe_line(0).is_none());
        assert!(table.probe(1).is_none() && table.probe_line(1).is_none());
    }
    assert_eq!(table.epoch, EPOCH_STEP);
    table.store(0, shallow, u16::MAX);
    table.store_line(0, shallow, &[], u16::MAX);
    assert_eq!(table.probe(0).unwrap().payload, shallow);
    assert!(table.probe_line(0).unwrap().continuation.is_empty());
}

/// A caller retaining a shared handle takes the locked path. Its physical
/// clear must also work between two exclusive resets.
#[test]
fn shared_and_exclusive_clears_interoperate() {
    let mut table = SharedTranspositionTable::new(2);
    let payload = TtPayload::new(2, 1, Bound::Exact, NO_MOVE);
    table.store_line(0, payload, &[], 0);
    table.clear_exclusive(1);
    let epoch = table.epoch;
    assert_ne!(epoch, EPOCH_STEP);
    table.clear_exclusive(1);
    assert_eq!(table.epoch, epoch);
    assert!(table.probe_line(0).is_none());
    table.store(0, payload, u16::MAX);
    table.store_line(1, payload, &[], u16::MAX);
    assert_eq!(table.hashfull_per_mille(u16::MAX), 500);
    table.clear();
    assert!(table.probe(0).is_none() && table.probe_line(1).is_none());
    table.store(0, payload, 0);
    assert_eq!(table.probe(0).unwrap().generation, 0);
    table.clear_exclusive(1);
    assert!(table.probe(0).is_none());
}

/// Used for verifying that a line store alone makes a clear sweep, and that
/// the sweep empties the line section. A shallower replacement in the same
/// generation must carry only its own continuation.
#[test]
fn shared_clear_sweeps_the_line_section() {
    let shared = SharedTranspositionTable::new(1 << 8);
    let continuation = [Move::from_raw(0x0100).unwrap()];
    shared.store_line(
        7,
        TtPayload::new(4, 3, Bound::Exact, NO_MOVE),
        &continuation,
        1,
    );
    assert!(!shared.known_empty.load(Ordering::Acquire));
    assert!(shared.probe(7).is_none());
    shared.clear();
    assert!(shared.known_empty.load(Ordering::Acquire));
    assert!(shared.probe_line(7).is_none());
    let payload = TtPayload::new(1, -3, Bound::Upper, NO_MOVE);
    shared.store_line(7, payload, &[], 1);
    let line = shared.probe_line(7).unwrap();
    assert_eq!(line.hit.payload, payload);
    assert_eq!(line.hit.generation, 1);
    assert!(line.continuation.is_empty());
}

/// Used for verifying that no store racing a clear leaves an entry behind
/// that the next clear would skip as known empty.
///
/// Each round, writers fill a small table while the main thread clears it
/// back to back until the last writer is done, so the final clears overlap
/// the final stores; one more clear must then leave every bucket unoccupied
/// and the table known empty. A clear that marked the table empty after its
/// sweep rather than before it fails here: a store into a bucket it had
/// already swept is left behind, flagged empty, and every later clear skips
/// it. A store that dropped the flag before taking its bucket's lock has the
/// same defect, but its window is too narrow for a stress test to rely on;
/// the ordering argument is on `SharedTranspositionTable::clear`.
#[test]
fn shared_clear_after_racing_stores_leaves_no_entry() {
    const ROUNDS: usize = 400;
    const WRITERS: u64 = 3;
    const STORES: u64 = 5_000;
    let table = SharedTranspositionTable::new(1 << 4);
    let payload = TtPayload::new(1, 0, Bound::Exact, NO_MOVE);
    for round in 0..ROUNDS {
        let barrier = Barrier::new(usize::try_from(WRITERS).unwrap() + 1);
        let active = AtomicU64::new(WRITERS);
        thread::scope(|scope| {
            for writer in 0..WRITERS {
                let (table, barrier, active) = (&table, &barrier, &active);
                scope.spawn(move || {
                    barrier.wait();
                    for index in 0..STORES {
                        table.store((writer << 32) | index, payload, 1);
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                });
            }
            barrier.wait();
            while active.load(Ordering::Acquire) > 0 {
                table.clear();
            }
        });
        table.clear();
        assert!(table.known_empty.load(Ordering::Acquire), "round {round}");
        assert!(
            table
                .entries
                .iter()
                .all(|entry| entry.metadata.load(Ordering::Acquire) == 0),
            "round {round}"
        );
    }
}

/// Used for verifying that PV changes remain invisible during each protected publication
/// step, then become readable together with the matching key and generation.
#[test]
fn shared_pv_publication_requires_an_unlocked_complete_entry() {
    let table = SharedTranspositionTable::new(1);
    let key = 0x1234_5678_9abc_def0;
    let base = TtPayload::new(0x1fff, i32::MIN, Bound::Upper, 0x1234);
    table.store(key, base, 1);
    for (pv, generation) in [(true, 2_u16), (false, 3_u16)] {
        let payload = base.with_pv(pv);
        let entry = &table.entries[0];
        let sequence = entry.lock();
        assert!(table.probe(key).is_none());
        entry
            .key_xor_data
            .store(key ^ payload.raw(), Ordering::Release);
        assert!(table.probe(key).is_none());
        entry.data.store(payload.raw(), Ordering::Release);
        assert!(table.probe(key).is_none());
        entry
            .metadata
            .store(table.epoch | u32::from(generation), Ordering::Release);
        assert!(table.probe(key).is_none());
        entry.unlock(sequence);
        assert_eq!(
            table.probe(key),
            Some(TtHit {
                payload,
                generation
            })
        );
    }
}

/// Used for deriving the payload the stress test stores for `key` in
/// `generation`, so any accepted hit can be checked against the generation it
/// reports: a bucket read half from one store and half from another fails.
fn stress_payload(key: u64, generation: u16) -> TtPayload {
    let mixed = (key ^ u64::from(generation).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let bound = [Bound::Exact, Bound::Lower, Bound::Upper][usize::try_from(mixed % 3).unwrap()];
    let score = i32::try_from((mixed >> 8) % 20_001).unwrap() - 10_000;
    TtPayload::new(
        u16::try_from((mixed >> 32) % 64).unwrap(),
        score,
        bound,
        NO_MOVE,
    )
    .with_pv(mixed >> 63 == 1)
}

/// Used for deriving the continuation the stress test stores beside
/// [`stress_payload`] in the line section: zero to eight moves, all a pure
/// function of `key` and `generation`, so a continuation read partly from
/// another store, or left over from a longer one, fails the comparison.
fn stress_continuation(key: u64, generation: u16) -> Vec<Move> {
    let mixed = (key.rotate_left(17) ^ u64::from(generation).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        .wrapping_mul(0x94D0_49BB_1331_11EB);
    (0..mixed % 9)
        .map(|index| {
            let raw = (mixed >> (index * 5)) % 0x5000;
            Move::from_raw(u16::try_from(raw).unwrap()).unwrap()
        })
        .collect()
}

/// Used for proving the shared table's publication protocol under every
/// operation a parallel search runs at once (`JAN-TEST-12`): eight threads
/// store, probe, advance the generation and sample `hashfull` on a 1 MiB
/// table, with the keys chosen to share eight buckets so writers collide
/// constantly. Every payload is a pure function of its key and generation, so
/// each accepted hit must equal the payload its own key and reported
/// generation produce; a snapshot mixing two stores (another key's payload, or
/// one store's payload with a later store's generation) fails. With the
/// snapshot's sequence check removed it fails within the first run. Each
/// store also goes to the line section with [`stress_continuation`], and each
/// probe reads both sections, so the line section's continuation words are
/// held to the same standard (`JAN-UCI-035B`).
#[test]
fn eight_threads_storing_probing_and_bumping_generations_never_tear() {
    stress_shared_table(8, 60_000);
}

/// Used for JAN-TEST-009's acceptance on the table side: the same mixed
/// store/probe/generation workload as the eight-thread test with sixteen
/// threads and fifty times the operations, as a `Threads=16` search drives it.
/// Debug builds spend most of that budget in bounds checks and serialise the
/// threads' interleaving less tightly, so it runs in release in the slow gate
/// (`JANUS_SLOW_TESTS=1`).
#[test]
#[ignore = "48M table operations; run in release by the slow gate"]
fn sixteen_threads_storing_probing_and_bumping_generations_never_tear() {
    stress_shared_table(16, 3_000_000);
}

/// Used for running the shared-table stress with `threads` workers, each
/// issuing `operations` seeded store, probe, generation-bump and `hashfull`
/// operations against eight contended buckets of a 1 MiB table, then probing
/// every key once more after the join. The line section is as large as the
/// main one, so the same keys contend for its first eight buckets.
fn stress_shared_table(threads: u64, operations: usize) {
    let table = SharedTranspositionTable::new((1 << 20) / SharedTranspositionTable::ENTRY_BYTES);
    assert_eq!(table.line_mask, table.mask);
    // Eight keys for each of the first eight buckets.
    let mut keys = Vec::new();
    let mut per_bucket = [0_u8; 8];
    let mut candidate = 0x5EED_u64;
    while keys.len() < 64 {
        candidate = candidate
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let bucket = table.index(candidate);
        if bucket < 8 && per_bucket[bucket] < 8 {
            per_bucket[bucket] += 1;
            keys.push(candidate);
        }
    }
    let barrier = Barrier::new(usize::try_from(threads).unwrap());
    thread::scope(|scope| {
        for thread_index in 0..threads {
            let (table, keys, barrier) = (&table, &keys, &barrier);
            scope.spawn(move || {
                let mut state = 0xC0FF_EE00 ^ thread_index;
                barrier.wait();
                for _ in 0..operations {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let key = keys[usize::try_from((state >> 33) % 64).unwrap()];
                    match (state >> 16) % 100 {
                        0..=59 => {
                            let generation = table.generation();
                            let payload = stress_payload(key, generation);
                            table.store(key, payload, generation);
                            let continuation = stress_continuation(key, generation);
                            table.store_line(key, payload, &continuation, generation);
                        }
                        60..=96 => {
                            if let Some(hit) = table.probe(key) {
                                assert_eq!(hit.payload, stress_payload(key, hit.generation));
                            }
                            check_stress_line(table, key);
                        }
                        97..=98 => {
                            let _ = table.advance_generation();
                        }
                        _ => assert!(table.hashfull_per_mille(table.generation()) <= 1_000),
                    }
                }
            });
        }
    });
    for &key in &keys {
        if let Some(hit) = table.probe(key) {
            assert_eq!(hit.payload, stress_payload(key, hit.generation));
        }
        check_stress_line(&table, key);
    }
}

/// Used for checking one line-section probe of the stress test: an accepted
/// entry must carry the payload and the continuation its own key and
/// reported generation produce.
fn check_stress_line(table: &SharedTranspositionTable, key: u64) {
    if let Some(line) = table.probe_line(key) {
        let generation = line.hit.generation;
        assert_eq!(line.hit.payload, stress_payload(key, generation));
        assert_eq!(line.continuation, stress_continuation(key, generation));
    }
}

/// Used for verifying that concurrent writers on one contended bucket
/// never let a reader validate a torn entry.
///
/// Four writers hammer distinct keys mapping to the single bucket in both
/// sections while the main thread clears and probes. Every accepted hit and
/// continuation must be internally consistent with exactly one publication.
#[test]
fn concurrent_shared_probes_never_accept_torn_entries() {
    const WRITERS: usize = 4;
    const ITERATIONS: usize = 20_000;
    let table = Arc::new(SharedTranspositionTable::new(1));
    let barrier = Arc::new(Barrier::new(WRITERS + 1));
    thread::scope(|scope| {
        for writer in 0..WRITERS {
            let table = Arc::clone(&table);
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let key = u64::try_from(writer + 1).unwrap() * 0x0101_0101_0101_0101;
                let generation = u16::try_from(writer + 1).unwrap();
                let payload = TtPayload::new(
                    generation,
                    i32::from(generation) * 10_001,
                    Bound::Exact,
                    NO_MOVE,
                )
                .with_pv(writer % 2 == 0);
                let continuation = stress_continuation(key, generation);
                barrier.wait();
                for _ in 0..ITERATIONS {
                    table.store(key, payload, generation);
                    table.store_line(key, payload, &continuation, generation);
                }
            });
        }

        barrier.wait();
        for operation in 0..ITERATIONS * 2 {
            if operation % 32 == 0 {
                table.clear();
            }
            for writer in 0..WRITERS {
                let key = u64::try_from(writer + 1).unwrap() * 0x0101_0101_0101_0101;
                if let Some(hit) = table.probe(key) {
                    let generation = u16::try_from(writer + 1).unwrap();
                    assert_eq!(hit.generation, generation);
                    assert_eq!(hit.payload.depth(), generation);
                    assert_eq!(hit.payload.score(), i32::from(generation) * 10_001);
                    assert_eq!(hit.payload.bound(), Bound::Exact);
                    assert_eq!(hit.payload.best_move_raw(), NO_MOVE);
                    assert_eq!(hit.payload.was_pv(), writer % 2 == 0);
                }
                if let Some(line) = table.probe_line(key) {
                    let generation = u16::try_from(writer + 1).unwrap();
                    assert_eq!(line.hit.generation, generation);
                    assert_eq!(line.hit.payload.score(), i32::from(generation) * 10_001);
                    assert_eq!(line.continuation, stress_continuation(key, generation));
                }
            }
        }
    });
}

/// Every possible metadata value must preserve full-key validation at
/// the first compact size, including zero and index collisions.
#[test]
fn compact_slots_preserve_keys_across_generations_and_collisions() {
    let mut table = TranspositionTable::try_new_with_workers(1 << 17, 1).unwrap();
    assert!(matches!(table.entries, LocalSlots::Compact(..)));
    assert_eq!(table.len(), 1 << 17);
    assert_eq!(table.probe(0), None);
    let mut key = 0_u64;
    for generation in 0..=u16::MAX {
        let payload = TtPayload::new(
            generation,
            i32::from(generation) - 32000,
            Bound::Upper,
            generation,
        )
        .with_pv(generation & 1 == 1);
        table.store(key, payload, generation);
        let hit = table.probe(key).unwrap();
        assert_eq!(hit.payload, payload);
        assert_eq!(hit.generation, generation);
        for diff in [1 << 17, (1 << 32) | 1, (1 << 48) | (1 << 16), u64::MAX] {
            assert_eq!(table.index(key), table.index(key ^ diff));
            assert!(table.probe(key ^ diff).is_none());
        }
        key = key.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    }
    table.clear_with_workers(2);
    assert!(table.probe(0).is_none());
    assert_eq!(table.hashfull_per_mille(0), 0);
}

/// Holding the low bits of the mixed index fixed must never make different
/// keys interchangeable, including the bits reused for the reset epoch.
#[test]
fn compact_epochs_reject_collisions_and_sweep_before_reuse() {
    let deep = TtPayload::new(90, i32::MIN, Bound::Exact, NO_MOVE).with_pv(true);
    let shallow = TtPayload::new(0, i32::MAX, Bound::Lower, NO_MOVE);
    for bits in 17..=20 {
        let mut table = TranspositionTable::try_new_with_workers(1 << bits, 1).unwrap();
        let last = (1_u64 << (bits - 16)) - 1;
        // Never overwrite the first bucket during the entire cycle.
        table.store(0, deep, u16::MAX);
        for epoch in 1..=last {
            let LocalSlots::Compact(_, layout) = &table.entries else {
                panic!("expected compact table");
            };
            assert_eq!(layout.epoch, epoch << 16);
            let key = 0x9876_5432_9876_5433;
            assert_eq!(table.index(key), 1);
            table.store(key, deep, 0);
            assert_eq!(table.entries.read(1).key_xor_data, key ^ deep.raw());
            assert_eq!(table.probe(key).unwrap().payload, deep);
            assert_eq!(table.hashfull_per_mille(0), 1);
            for bit in 0..bits {
                let collision = key ^ ((1_u64 << 32 | 1) << bit);
                assert_eq!(table.index(collision), 1);
                assert!(table.probe(collision).is_none());
            }
            table.clear_with_workers(1);
            table.clear_with_workers(1);
            assert_eq!(table.hashfull_per_mille(0), 0);
            assert_eq!(table.hashfull_per_mille(u16::MAX), 0);
            assert!(table.probe(key).is_none());
            assert!(table.probe(0).is_none());
            table.store(key, shallow, 0);
            assert_eq!(table.probe(key).unwrap().payload, shallow);
        }
        table.store(0, shallow, u16::MAX);
        assert_eq!(table.probe(0).unwrap().payload, shallow);
    }
}

/// Check the mask for very large tables without allocating their buckets.
#[cfg(target_pointer_width = "64")]
#[test]
fn compact_epochs_keep_the_high_key_word_on_large_tables() {
    for bits in [32, 33, 40] {
        let mut layout = CompactLayout::new(1 << bits);
        assert_eq!(layout.metadata_mask, u64::from(u32::MAX));
        layout.epoch = u64::from(EPOCH_MASK);
        assert_eq!(layout.tag(u64::MAX), !u64::from(u16::MAX));
        assert!(layout.advance_and_check_wrap());
        assert_eq!(layout.tag(u64::MAX), 0xffff_ffff_0001_0000);
    }
}

/// Adjacent table sizes must agree on occupancy, replacement and clearing.
#[test]
fn local_slot_sizes_preserve_occupancy_and_replacement() {
    for bits in [16, 17, 18] {
        let mut table = TranspositionTable::try_new_with_workers(1 << bits, 1).unwrap();
        let expected = if bits < 17 { 24 } else { 16 };
        let allocated = match &table.entries {
            LocalSlots::Compact(slots, _) => std::mem::size_of_val(&**slots),
            LocalSlots::Full(slots) => std::mem::size_of_val(&**slots),
        };
        assert_eq!(allocated, expected * table.len());
        assert_eq!(allocated, TranspositionTable::storage_bytes(table.len()));
        let deep = TtPayload::new(32, i32::MAX, Bound::Exact, NO_MOVE);
        let shallow = TtPayload::new(0, i32::MIN, Bound::Lower, NO_MOVE);
        for key in 0..1000 {
            table.store(key, deep, u16::MAX);
            table.store(key ^ (1 << 23), shallow, u16::MAX);
            assert_eq!(table.probe(key).unwrap().payload, deep);
        }
        assert_eq!(table.hashfull_per_mille(u16::MAX), 1000);
        table.store(0, shallow, 0);
        assert_eq!(table.probe(0).unwrap().payload, shallow);
        table.clear_with_workers(1);
        assert_eq!(table.hashfull_per_mille(u16::MAX), 0);
        assert!(table.probe(0).is_none());
    }
}

/// Cover every possible omitted key suffix. Vary payload bits independently,
/// including invalid raw encodings, so decoding never relies on spare bits.
#[test]
fn compact_slots_preserve_arbitrary_payload_bits_for_every_index() {
    let count = COMPACT_MIN_ENTRIES;
    let mask = (count - 1) as u64;
    let mut table = TranspositionTable::try_new_with_workers(count, 1).unwrap();
    for index in 0..count {
        let high = (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & !mask;
        let key = high | ((index as u64 ^ (high >> 32)) & mask);
        assert_eq!(bucket_index(key, count - 1), index);
        for data in [
            0,
            u64::MAX,
            key,
            !key,
            key.rotate_left(31),
            key.rotate_right(19),
        ] {
            let entry = Entry {
                key_xor_data: key ^ data,
                data,
                generation: u16::try_from(index & 0xffff).unwrap().wrapping_mul(997),
                occupied: true,
            };
            table.entries.write(index, entry);
            assert_eq!(table.entries.read(index).to_slot(), entry.to_slot());
            let expected = TtPayload::from_raw(data).map(|payload| TtHit {
                payload,
                generation: entry.generation,
            });
            assert_eq!(table.probe(key), expected);
            // Change the first retained bit. The bucket stays the same.
            assert_eq!(table.probe(key ^ (1 << 17)), None);

            // Occupancy must reject even a matching key and valid payload.
            table.entries.write(
                index,
                Entry {
                    occupied: false,
                    ..entry
                },
            );
            assert_eq!(table.probe(key), None);
        }
    }
}
