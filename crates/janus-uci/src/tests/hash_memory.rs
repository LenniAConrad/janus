//! Hash admission, cgroup budgets and the memory-capped table rebuild.

use super::{fake_files, root_cgroup_budget};
use crate::commands::{handle_idle_command, handle_idle_command_with_spawner};
use crate::coordinator::coordinator_channel;
use crate::memory::{
    cgroup_ancestors, cgroup_headroom, cgroup_path, memory_budget, memory_capped_entries,
    parse_mem_available, requested_hash_entries, stat_field, MAX_CGROUP_DEPTH, MIN_TT_ENTRIES,
};
use crate::options::handle_set_option;
use crate::protocol::{Command, GoOptions};
use crate::state::EngineState;
use crate::workers::HASH_ALLOCATION_ATTEMPTS;
use crate::{classical_evaluate_position, MAX_HASH_MB};
use janus_core::Position;
use janus_engine::Classical;
use std::io;

#[test]
fn startup_hash_then_threads_allocates_one_table_at_readiness() {
    HASH_ALLOCATION_ATTEMPTS.with(|count| count.set(0));
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(&mut state, "Hash", "2", &mut output).unwrap();
    handle_set_option(&mut state, "Threads", "2", &mut output).unwrap();
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 0);
    let (sender, _receiver) = coordinator_channel();
    handle_idle_command(Command::IsReady, &mut state, &sender, &mut 1, &mut output).unwrap();
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 1);
    assert_eq!(state.alpha_beta.len(), 2);
    assert!(state
        .alpha_beta
        .iter()
        .all(|worker| worker.eval_cache_entries().is_some()));
    handle_idle_command(Command::IsReady, &mut state, &sender, &mut 1, &mut output).unwrap();
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 1);
}

#[test]
fn a_go_without_readiness_builds_the_final_requested_pool() {
    HASH_ALLOCATION_ATTEMPTS.with(|count| count.set(0));
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(&mut state, "Hash", "2", &mut output).unwrap();
    handle_set_option(&mut state, "Threads", "2", &mut output).unwrap();
    let (sender, _receiver) = coordinator_channel();
    let job = handle_idle_command_with_spawner(
        Command::Go(GoOptions {
            nodes: Some(1),
            ..GoOptions::default()
        }),
        &mut state,
        &sender,
        &mut 1,
        &mut output,
        |_, _| {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "test admission refusal",
            ))
        },
    )
    .unwrap();
    assert!(job.is_none());
    assert!(!state.alpha_beta_dirty);
    assert_eq!(state.alpha_beta.len(), 2);
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 1);
}

#[test]
fn repeated_nondefault_resource_options_do_not_allocate_again() {
    HASH_ALLOCATION_ATTEMPTS.with(|count| count.set(0));
    let mut state = EngineState::new();
    let mut output = Vec::new();
    for _ in 0..2 {
        handle_set_option(&mut state, "Hash", "2", &mut output).unwrap();
        handle_set_option(&mut state, "Threads", "2", &mut output).unwrap();
        state.ensure_alpha_beta(&mut output).unwrap();
    }
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 1);
    handle_set_option(&mut state, "Hash", "4", &mut output).unwrap();
    handle_set_option(&mut state, "Threads", "1", &mut output).unwrap();
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 1);
    state.ensure_alpha_beta(&mut output).unwrap();
    assert_eq!(state.alpha_beta.len(), 1);
    assert_eq!(HASH_ALLOCATION_ATTEMPTS.with(std::cell::Cell::get), 2);
}

/// Used for proving that a cgroup v2 limit caps the memory a container may
/// use, and that anything else leaves the system figure alone
/// (JAN-UCI-HASH-CGROUP).
#[test]
fn a_cgroup_limit_caps_the_available_memory() {
    let meminfo = "MemAvailable:   33554432 kB\n";
    let system = 33_554_432 * 1024;
    // A container limited to 4 GiB with 1 GiB in use may take 3 GiB more.
    let limit = (4u64 << 30).to_string();
    let used = (1u64 << 30).to_string();
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some(&limit), Some(&used), None),
        Some(3 << 30)
    );
    // A generous limit leaves the system figure in charge.
    let huge = (1u64 << 50).to_string();
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some(&huge), Some("0\n"), None),
        Some(system)
    );
    // No limit, missing files and garbage all fall back unchanged.
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some("max\n"), Some("4096\n"), None),
        Some(system)
    );
    assert_eq!(
        root_cgroup_budget(Some(meminfo), None, None, None),
        Some(system)
    );
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some(&limit), None, None),
        Some(system)
    );
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some("4 GiB"), Some("0"), None),
        Some(system)
    );
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some("18446744073709551616"), Some("0"), None),
        Some(system)
    );
    // Usage above the limit leaves nothing, rather than wrapping around.
    assert_eq!(cgroup_headroom(100, "200", 0), Some(0));
    // Without /proc/meminfo the cgroup alone answers.
    assert_eq!(
        root_cgroup_budget(None, Some(&limit), Some(&used), None),
        Some(3 << 30)
    );
    assert_eq!(root_cgroup_budget(None, None, None, None), None);
}

/// Used for proving that reclaimable page cache in a cgroup does not shrink
/// the memory budget (JAN-REVIEW-CGROUP-CACHE).
///
/// `memory.current` counts page cache, which the kernel drops before it
/// kills anything. A long-running container that reads Syzygy files fills it
/// towards the limit, and without this a `Hash` that fitted at start would be
/// cut to a fraction of it later.
#[test]
fn reclaimable_cgroup_page_cache_does_not_count_as_used() {
    let meminfo = "MemAvailable:   33554432 kB\n";
    let mib = |n: u64| n << 20;
    // 4 GiB limit, about 3.9 GiB charged, 3.5 GiB of it inactive file cache:
    // about 3.6 GiB remain, not about 0.1 GiB.
    let limit = mib(4096).to_string();
    let used = mib(3994).to_string();
    let stat = format!("anon 1024\nfile 3800000000\ninactive_file {}\n", mib(3584));
    assert_eq!(
        root_cgroup_budget(Some(meminfo), Some(&limit), Some(&used), Some(&stat)),
        Some(mib(3686))
    );
    // A missing or garbled field keeps the figure without the cache.
    for stat in ["anon 1024\n", "inactive_file lots\n", "inactive_file 1 2\n"] {
        assert_eq!(
            root_cgroup_budget(Some(meminfo), Some(&limit), Some(&used), Some(stat)),
            Some(mib(102))
        );
    }
    // `inactive_file_extra` is another field, not this one.
    assert_eq!(stat_field("inactive_file_extra 5\n", "inactive_file"), None);
    // More cache than usage cannot raise the headroom above the limit.
    assert_eq!(cgroup_headroom(100, "40", 60), Some(100));
    assert_eq!(cgroup_headroom(100, "200", 60), Some(0));
}

/// Used for proving that every cgroup from the process's own up to the mount
/// root limits the budget, and that cgroup v1 is read where v2 is absent
/// (JAN-REVIEW-CGROUP-SCOPE).
///
/// A systemd `MemoryMax=` on a slice, or a container's limit seen from the
/// host's hierarchy, sits on an ancestor of the process's cgroup, not at the
/// mount root; RHEL 8, the oldest supported Linux, uses
/// cgroup v1 by default.
#[test]
fn every_limited_ancestor_cgroup_and_cgroup_v1_cap_the_budget() {
    let meminfo = "MemAvailable:   33554432 kB\n";
    let system: u64 = 33_554_432 * 1024;
    let gib = |n: u64| (n << 30).to_string();
    let membership = "0::/system.slice/janus.service\n";
    // The service has no limit; its slice allows 6 GiB and uses 2 GiB.
    let six = gib(6);
    let two = gib(2);
    let files = [
        ("/proc/meminfo", meminfo),
        ("/proc/self/cgroup", membership),
        (
            "/sys/fs/cgroup/system.slice/janus.service/memory.max",
            "max\n",
        ),
        (
            "/sys/fs/cgroup/system.slice/janus.service/memory.current",
            "4096\n",
        ),
        ("/sys/fs/cgroup/system.slice/memory.max", six.as_str()),
        ("/sys/fs/cgroup/system.slice/memory.current", two.as_str()),
    ];
    assert_eq!(memory_budget(&fake_files(&files)), Some(4 << 30));
    // A tighter limit lower down wins over a looser one above.
    let three = gib(3);
    let mut tighter = files.to_vec();
    tighter[2] = (
        "/sys/fs/cgroup/system.slice/janus.service/memory.max",
        three.as_str(),
    );
    assert_eq!(memory_budget(&fake_files(&tighter)), Some((3 << 30) - 4096));

    // cgroup v1: the memory controller's own line names the cgroup.
    let v1_membership = "12:pids:/user.slice\n4:cpu,cpuacct:/\n7:memory:/docker/abc\n";
    let v1 = [
        ("/proc/meminfo", meminfo),
        ("/proc/self/cgroup", v1_membership),
        (
            "/sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes",
            "1073741824\n",
        ),
        (
            "/sys/fs/cgroup/memory/docker/abc/memory.usage_in_bytes",
            "536870912\n",
        ),
        (
            "/sys/fs/cgroup/memory/docker/abc/memory.stat",
            "inactive_file 99\ntotal_inactive_file 268435456\n",
        ),
    ];
    assert_eq!(memory_budget(&fake_files(&v1)), Some(3 << 28));
    // cgroup v1's "no limit" is a number, which must not read as a limit.
    let unlimited = [
        ("/proc/self/cgroup", v1_membership),
        (
            "/sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes",
            "9223372036854771712\n",
        ),
        (
            "/sys/fs/cgroup/memory/docker/abc/memory.usage_in_bytes",
            "536870912\n",
        ),
    ];
    assert_eq!(memory_budget(&fake_files(&unlimited)), None);
    let mut with_system = unlimited.to_vec();
    with_system.push(("/proc/meminfo", meminfo));
    assert_eq!(memory_budget(&fake_files(&with_system)), Some(system));

    // A malformed membership file falls back to the mount root alone.
    for membership in ["", "garbage\n", "0::relative/path\n", "0::/a/../b\n"] {
        let files = [
            ("/proc/meminfo", meminfo),
            ("/proc/self/cgroup", membership),
            ("/sys/fs/cgroup/memory.max", six.as_str()),
            ("/sys/fs/cgroup/memory.current", two.as_str()),
            ("/sys/fs/cgroup/a/memory.max", "1\n"),
            ("/sys/fs/cgroup/a/memory.current", "0\n"),
        ];
        assert_eq!(
            memory_budget(&fake_files(&files)),
            Some(4 << 30),
            "{membership:?}"
        );
    }
    let deep = format!("0::{}\n", "/x".repeat(MAX_CGROUP_DEPTH + 1));
    assert_eq!(cgroup_path(&deep, str::is_empty), None);
    assert_eq!(
        cgroup_ancestors("/sys/fs/cgroup", "/a/b").collect::<Vec<_>>(),
        ["/sys/fs/cgroup/a/b", "/sys/fs/cgroup/a", "/sys/fs/cgroup"]
    );
    for path in ["/", "///"] {
        assert_eq!(
            cgroup_ancestors("/sys/fs/cgroup", path).collect::<Vec<_>>(),
            ["/sys/fs/cgroup"]
        );
    }
    assert_eq!(
        cgroup_ancestors("/sys/fs/cgroup", "/ä//b///").collect::<Vec<_>>(),
        ["/sys/fs/cgroup/ä/b", "/sys/fs/cgroup/ä", "/sys/fs/cgroup"]
    );
}

/// Used for proving that only a well-formed kilobyte `MemAvailable` field is
/// read as available memory.
#[test]
fn mem_available_parses_only_a_well_formed_kilobyte_field() {
    let meminfo = "MemTotal:       65536000 kB\nMemFree:  1 kB\nMemAvailable:   33554432 kB\n";
    assert_eq!(parse_mem_available(meminfo), Some(33_554_432 * 1024));
    assert_eq!(parse_mem_available("MemTotal: 65536000 kB\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: 12 MB\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: twelve kB\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: 12 kB trailing\n"), None);
    assert_eq!(parse_mem_available("MemAvailable:\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: -1 kB\n"), None);
    assert_eq!(
        parse_mem_available("MemAvailable: 18446744073709551615 kB\n"),
        None
    );
}

/// Used for proving that a Linux host reports a nonzero available-memory
/// reading through the bounded `/proc/meminfo` read.
#[cfg(target_os = "linux")]
#[test]
fn linux_reports_available_memory() {
    assert!(crate::memory::available_memory_bytes().is_some_and(|bytes| bytes > 0));
}

/// Used for proving that the first table attempt is the request halved until
/// three quarters of available memory hold it, with the minimum as floor.
#[test]
fn memory_cap_halves_the_first_attempt_to_fit_three_quarters_of_available_memory() {
    let requested = requested_hash_entries(1024);
    assert_eq!(requested, 1 << 25);
    assert_eq!(memory_capped_entries(requested, 32, None), requested);
    // 1 GiB at 32 bytes per bucket does not fit in 768 MiB; 512 MiB does.
    assert_eq!(memory_capped_entries(requested, 32, Some(1 << 30)), 1 << 24);
    assert_eq!(
        memory_capped_entries(requested, 32, Some(2 << 30)),
        requested
    );
    assert_eq!(
        memory_capped_entries(requested, 32, Some(0)),
        MIN_TT_ENTRIES
    );
    // The maximum request at 24 bytes per bucket halves to 768 MiB, exactly
    // three quarters of 1 GiB, which is kept.
    assert_eq!(
        memory_capped_entries(requested_hash_entries(MAX_HASH_MB), 24, Some(1 << 30)),
        1 << 25
    );
}

/// Verifies the default UCI evaluator selects the released classical scorer.
#[test]
fn default_binary_selects_promoted_king_danger() {
    let position =
        Position::from_fen("r2q1rk1/1b3p2/1pn1p3/2b2n2/2B2Q2/PpB1PN2/3N1P2/R3K2R b KQ - 0 1")
            .unwrap();
    assert_eq!(
        classical_evaluate_position(&position),
        Classical::evaluate_position(&position)
    );
}
