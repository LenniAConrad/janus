//! Host memory budget and hash-table admission.
//!
//! What the machine can hand out right now (`/proc/meminfo` and every
//! memory-limited cgroup the process is in), how a `Hash` request is turned
//! into table entries under that budget, and how a smaller-than-requested or
//! refused admission is reported. Nothing here builds the worker pools; the
//! pool builder in `workers.rs` applies this policy.

use super::{AlphaBeta, JanusEvaluator, MAX_HASH_MB, MAX_SEARCH_THREADS};
use janus_engine::{SharedTranspositionTable, TranspositionTable};
use std::io::{self, Read, Write};

/// Used as the smallest transposition allocation the engine will run with.
///
/// Reached only when a requested hash cannot be allocated at a larger size.
/// If even this allocation fails, the UCI pool remains empty and a search
/// fails closed with a null move instead of retrying through an infallible
/// allocator.
pub(super) const MIN_TT_ENTRIES: usize = TT_ENTRIES_PER_MB;

/// Used for bounding the reads of `/proc/meminfo` and the cgroup memory files
/// in [`available_memory_bytes`]; each is a few kilobytes at most.
pub(super) const MEMINFO_READ_LIMIT: u64 = 64 * 1024;

/// Used for bounding how many ancestors [`cgroup_budget`] consults; real
/// hierarchies are a handful of levels deep.
pub(super) const MAX_CGROUP_DEPTH: usize = 32;

/// Used for recognising cgroup v1's "no limit": `memory.limit_in_bytes` then
/// reads 9223372036854771712, the largest page multiple below 2^63. Any
/// limit from 2^62 up is read as none; no machine has that much memory.
pub(super) const CGROUP_V1_UNLIMITED: u64 = 1 << 62;

/// Used for converting a mebibyte hash budget into an approximate number of
/// compact transposition entries.
///
/// [`alpha_beta_workers`](super::workers::alpha_beta_workers) multiplies the configured `Hash` value by this
/// factor before rounding the entry count down to a power of two.
pub(super) const TT_ENTRIES_PER_MB: usize = 1 << 15;

/// Used for reading how much memory the operating system can hand out now.
///
/// A table is filled as soon as it is allocated, and Linux admits any single
/// allocation up to physical memory plus swap, so a `Hash` near the machine's
/// size was admitted and then written page by page into swap or the OOM
/// killer before `readyok`. Linux reports what it can supply without
/// swapping as `MemAvailable` in `/proc/meminfo`; the read is bounded. On
/// other systems the answer is unknown and the allocation fallback in
/// [`shrink_entries`] remains the only limit.
///
/// A cgroup kills the engine at its own limit, which `/proc/meminfo` does not
/// show (JAN-UCI-HASH-CGROUP), so [`memory_budget`] also caps the answer at
/// the headroom of every memory-limited cgroup the process is in.
///
/// # Returns
///
/// Available memory in bytes, or `None` when it cannot be determined.
pub(super) fn available_memory_bytes() -> Option<u64> {
    if cfg!(target_os = "linux") {
        memory_budget(&read_small_file)
    } else {
        None
    }
}

/// Used for combining the system's and the cgroups' view of free memory.
///
/// # Arguments
///
/// * `read` - reads one kernel file by absolute path, `None` when it is
///   missing or unreadable; tests pass a fake file system
///
/// # Returns
///
/// The smaller of `MemAvailable` and [`cgroup_budget`]; either alone when the
/// other is unknown, or `None` when neither is known. Unknown bounds are
/// skipped; a known zero remains an exhausted budget.
pub(super) fn memory_budget(read: &dyn Fn(&str) -> Option<String>) -> Option<u64> {
    let system = read("/proc/meminfo")
        .as_deref()
        .and_then(parse_mem_available);
    system.into_iter().chain(cgroup_budget(read)).min()
}

/// Used for the memory the process's cgroups still allow, the tightest one
/// deciding.
///
/// The process's own cgroup comes from `/proc/self/cgroup`, and every cgroup
/// from there up to the mount root is consulted, because a limit is enforced
/// on each ancestor too: a systemd `MemoryMax=` on a unit or slice, or a
/// container's limit seen from the host's hierarchy (`--cgroupns=host`)
/// (JAN-REVIEW-CGROUP-SCOPE). Limits above the cgroup a container is shown as
/// its root, such as a pod's under a private cgroup namespace, are not visible
/// to the process and are not read. cgroup v2 is read under `/sys/fs/cgroup`, and
/// cgroup v1's memory controller, the default on RHEL 8 and its rebuilds,
/// under `/sys/fs/cgroup/memory`. A cgroup's page cache is charged to it but
/// reclaimed before anything is killed, so its inactive part is not counted
/// as used (JAN-REVIEW-CGROUP-CACHE). Without a readable membership line only
/// the mount root is read, which inside a container with its own cgroup
/// namespace is the container's cgroup.
/// Limits are parsed before usage and optional cache statistics are read.
/// An unlimited or invalid limit, or a missing required file, skips the
/// remaining reads for that directory; ancestors and the other hierarchy
/// are still consulted.
///
/// # Arguments
///
/// * `read` - reads one kernel file by absolute path
///
/// # Returns
///
/// The smallest headroom of any limited cgroup, or `None` when no limit is
/// found. Both hierarchies and every visible ancestor are considered, even
/// when another bound is already known.
pub(super) fn cgroup_budget(read: &dyn Fn(&str) -> Option<String>) -> Option<u64> {
    let membership = read("/proc/self/cgroup").unwrap_or_default();
    let unified = cgroup_path(&membership, str::is_empty);
    let v1 = cgroup_path(&membership, |controllers| {
        controllers.split(',').any(|name| name == "memory")
    });
    let v2_headroom =
        cgroup_ancestors("/sys/fs/cgroup", unified.unwrap_or("/")).filter_map(|dir| {
            let limit = read(&format!("{dir}/memory.max"))?.trim().parse().ok()?;
            cgroup_headroom(
                limit,
                &read(&format!("{dir}/memory.current"))?,
                read(&format!("{dir}/memory.stat"))
                    .and_then(|stat| stat_field(&stat, "inactive_file"))
                    .unwrap_or(0),
            )
        });
    let v1_headroom =
        cgroup_ancestors("/sys/fs/cgroup/memory", v1.unwrap_or("/")).filter_map(|dir| {
            let limit = read(&format!("{dir}/memory.limit_in_bytes"))?
                .trim()
                .parse::<u64>()
                .ok()?;
            if limit >= CGROUP_V1_UNLIMITED {
                return None;
            }
            cgroup_headroom(
                limit,
                &read(&format!("{dir}/memory.usage_in_bytes"))?,
                read(&format!("{dir}/memory.stat"))
                    .and_then(|stat| stat_field(&stat, "total_inactive_file"))
                    .unwrap_or(0),
            )
        });
    v2_headroom.chain(v1_headroom).min()
}

/// Used for finding one hierarchy's cgroup in the text of `/proc/self/cgroup`.
///
/// # Arguments
///
/// * `membership` - file contents, one `id:controllers:path` line per
///   hierarchy; cgroup v2's line is `0::path`
/// * `wanted` - whether a line's comma-separated controller list is the
///   hierarchy sought
///
/// # Returns
///
/// The cgroup path of the first matching line, or `None` when no line
/// matches or its path is not absolute, has a `.` or `..` component, or is
/// deeper than [`MAX_CGROUP_DEPTH`].
pub(super) fn cgroup_path(membership: &str, wanted: impl Fn(&str) -> bool) -> Option<&str> {
    let path = membership.lines().find_map(|line| {
        let mut fields = line.splitn(3, ':');
        let (_, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
        wanted(controllers).then_some(path)
    })?;
    let mut components = path.split('/').filter(|component| !component.is_empty());
    let valid = path.starts_with('/')
        && components
            .clone()
            .all(|component| component != "." && component != "..")
        && components.nth(MAX_CGROUP_DEPTH).is_none();
    valid.then_some(path)
}

/// Used for walking a cgroup's directory up to its mount without retaining the
/// full list.
///
/// Empty path components are ignored, as in [`cgroup_path`]. Each step owns
/// only its directory string; traversal stops at the mount even when its own
/// path has parents. Production passes a path validated by [`cgroup_path`],
/// or `/` when membership is unavailable.
///
/// # Arguments
///
/// * `mount` - where the hierarchy is mounted, such as `/sys/fs/cgroup`
/// * `path` - the cgroup's absolute path inside the hierarchy
///
/// # Returns
///
/// Owned directory strings, with the cgroup first and the mount root last.
pub(super) fn cgroup_ancestors(mount: &str, path: &str) -> impl Iterator<Item = String> {
    let mut directory = mount.to_owned();
    for component in path.split('/').filter(|part| !part.is_empty()) {
        directory.push('/');
        directory.push_str(component);
    }
    let mount_len = mount.len();
    std::iter::successors(Some(directory), move |directory| {
        let (parent, _) = directory.rsplit_once('/')?;
        (parent.len() >= mount_len).then(|| parent.to_owned())
    })
}

/// Used for reading a small kernel file with a bounded read.
///
/// # Arguments
///
/// * `path` - the file to read
///
/// # Returns
///
/// The first [`MEMINFO_READ_LIMIT`] bytes as text, or `None` when the file
/// is missing, unreadable or not UTF-8.
pub(super) fn read_small_file(path: &str) -> Option<String> {
    let mut text = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(MEMINFO_READ_LIMIT)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

/// Used for the memory a cgroup limit still allows.
///
/// # Arguments
///
/// * `limit` - parsed finite limit in bytes; unlimited cgroups are skipped
///   by the caller
/// * `current` - the usage file's contents: the bytes in use, page cache
///   included
/// * `reclaimable` - bytes of `current` the kernel can reclaim instead of
///   killing a process, such as inactive page cache
///
/// # Returns
///
/// `limit` minus the part of `current` that is not reclaimable, zero when
/// that already exceeds the limit, or `None` when `current` is not a single
/// byte count.
pub(super) fn cgroup_headroom(limit: u64, current: &str, reclaimable: u64) -> Option<u64> {
    let used = current.trim().parse::<u64>().ok()?;
    Some(limit.saturating_sub(used.saturating_sub(reclaimable)))
}

/// Used for reading one byte count from a cgroup's `memory.stat`.
///
/// Inactive file pages are what the kernel drops first when a cgroup nears
/// its limit; subtracting them from the usage gives the working set, the
/// figure container tools report as usage. Active file pages are left
/// counted, which errs towards a smaller table. cgroup v2 names them
/// `inactive_file`; cgroup v1 counts its whole subtree as
/// `total_inactive_file`, as its usage does.
///
/// # Arguments
///
/// * `stat` - file contents, one `name value` pair per line
/// * `name` - the field, such as `inactive_file`
///
/// # Returns
///
/// The field's byte count, or `None` when the field is missing or its value
/// is not a single byte count.
pub(super) fn stat_field(stat: &str, name: &str) -> Option<u64> {
    stat.lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(' '))?
        .trim()
        .parse()
        .ok()
}

/// Used for extracting `MemAvailable` from the text of `/proc/meminfo`.
///
/// # Arguments
///
/// * `meminfo` - file contents, one `Name: value kB` field per line
///
/// # Returns
///
/// The available memory in bytes, or `None` when the field is missing, is
/// not in kilobytes, does not parse, or overflows.
pub(super) fn parse_mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let mut fields = line.split_whitespace();
    let kilobytes = fields.next()?.parse::<u64>().ok()?;
    if fields.next() != Some("kB") || fields.next().is_some() {
        return None;
    }
    kilobytes.checked_mul(1024)
}

/// Used for converting a `Hash` value into the bucket count it requests.
///
/// # Arguments
///
/// * `hash_mb` - aggregate table budget in mebibytes, clamped to
///   `1..=MAX_HASH_MB`
///
/// # Returns
///
/// The largest power of two not above the budget's nominal entry count.
pub(super) fn requested_hash_entries(hash_mb: usize) -> usize {
    floor_power_of_two(
        hash_mb
            .clamp(1, MAX_HASH_MB)
            .saturating_mul(TT_ENTRIES_PER_MB),
    )
}

/// Conservative bytes per bucket for memory admission. A single thread
/// budgets for the wider of the two local layouts, multiple threads
/// budget for one shared atomic table.
///
/// # Arguments
///
/// * `threads` - requested worker count, clamped to `1..=MAX_SEARCH_THREADS`
///
/// # Returns
///
/// [`TranspositionTable::ENTRY_BYTES`] or
/// [`SharedTranspositionTable::ENTRY_BYTES`].
pub(super) fn table_entry_bytes(threads: usize) -> usize {
    if threads.clamp(1, MAX_SEARCH_THREADS) == 1 {
        TranspositionTable::ENTRY_BYTES
    } else {
        SharedTranspositionTable::ENTRY_BYTES
    }
}

/// Size of the admitted main-table storage, excluding shared PV lines.
pub(super) fn main_table_bytes(threads: usize, entries: usize) -> usize {
    if threads == 1 {
        TranspositionTable::storage_bytes(entries)
    } else {
        entries.saturating_mul(SharedTranspositionTable::ENTRY_BYTES)
    }
}

/// Used for choosing the first table size to try: the request, halved until
/// it fits in three quarters of the available memory.
///
/// The quarter left over is for the operating system, the GUI and an
/// opponent engine. The floor is [`MIN_TT_ENTRIES`], which is attempted even
/// when it does not fit, so the allocator rather than an estimate has the
/// last word on whether the engine can play at all.
///
/// # Arguments
///
/// * `requested` - power-of-two bucket count from [`requested_hash_entries`]
/// * `entry_bytes` - bytes per bucket, from [`table_entry_bytes`]
/// * `available_bytes` - memory the system can hand out; `None` is no cap
///
/// # Returns
///
/// A power-of-two bucket count no larger than `requested`.
pub(super) fn memory_capped_entries(
    requested: usize,
    entry_bytes: usize,
    available_bytes: Option<u64>,
) -> usize {
    let Some(available) = available_bytes else {
        return requested;
    };
    let budget = available / 4 * 3;
    let entry_bytes = u64::try_from(entry_bytes).unwrap_or(u64::MAX);
    let mut entries = requested;
    while entries > MIN_TT_ENTRIES
        && u64::try_from(entries)
            .unwrap_or(u64::MAX)
            .saturating_mul(entry_bytes)
            > budget
    {
        entries /= 2;
    }
    entries
}

/// Used for recording whether available memory, rather than the request,
/// set the first table size of a rebuild.
///
/// # Arguments
///
/// * `threads` - requested worker count
/// * `hash_mb` - aggregate table budget in mebibytes
/// * `available_bytes` - the reading the rebuild was given
///
/// # Returns
///
/// The available memory in mebibytes when it capped the first attempt, and
/// `None` otherwise.
pub(super) fn hash_memory_cap_mb(
    threads: usize,
    hash_mb: usize,
    available_bytes: Option<u64>,
) -> Option<usize> {
    let requested = requested_hash_entries(hash_mb);
    let first = memory_capped_entries(requested, table_entry_bytes(threads), available_bytes);
    if first >= requested {
        return None;
    }
    let available_mb = available_bytes? / (1024 * 1024);
    Some(usize::try_from(available_mb).unwrap_or(usize::MAX))
}

/// Used for reporting one completed alpha-beta pool admission through the
/// coordinator-owned output sink.
///
/// Full-size admission is silent. A smaller usable table produces one bounded
/// summary, while an empty pool reports that alpha-beta search is disabled.
/// Sizes are nominal `Hash` mebibytes, as the option counts them; a table
/// capped by available memory also names its actual bucket storage.
/// The allocation helpers themselves perform no process-global I/O.
///
/// # Arguments
///
/// * `workers` - admitted worker pool, possibly empty after resource refusal
/// * `hash_mb` - configured aggregate hash request in mebibytes
/// * `memory_cap_mb` - available memory in mebibytes when it capped the first
///   attempt, from [`hash_memory_cap_mb`]
/// * `output` - coordinator sink receiving at most one diagnostic
///
/// # Errors
///
/// Returns the sink's [`io::Error`] without panicking when the diagnostic
/// cannot be written.
pub(super) fn write_alpha_beta_admission<W: Write>(
    workers: &[AlphaBeta<JanusEvaluator>],
    hash_mb: usize,
    memory_cap_mb: Option<usize>,
    output: &mut W,
) -> io::Result<()> {
    let requested = requested_hash_entries(hash_mb);
    let Some(first) = workers.first() else {
        return writeln!(
            output,
            "info string hash or alpha-beta worker allocation failed at {} MiB including the minimum table; search pool disabled",
            requested / TT_ENTRIES_PER_MB
        );
    };
    let admitted = first.transposition_entries();
    if admitted < requested {
        if let Some(available) = memory_cap_mb {
            let kib = main_table_bytes(workers.len(), admitted) / 1024;
            let (storage, unit) = if kib % 1024 == 0 {
                (kib / 1024, "MiB")
            } else {
                (kib, "KiB")
            };
            writeln!(
                output,
                "info string hash of {} MiB exceeds three quarters of the {available} MiB of available memory; using {} MiB ({storage} {unit} table)",
                requested / TT_ENTRIES_PER_MB,
                admitted / TT_ENTRIES_PER_MB
            )?;
        } else {
            writeln!(
                output,
                "info string hash allocation of {} MiB failed; using {} MiB",
                requested / TT_ENTRIES_PER_MB,
                admitted / TT_ENTRIES_PER_MB
            )?;
        }
    }
    Ok(())
}

/// Used for halving a failed transposition request.
///
/// A competition host may configure a hash the machine cannot supply. Halving
/// and retrying keeps the engine playing on a smaller table instead of
/// aborting the process. The coordinator reports the final admission once the
/// pure allocation loop returns.
///
/// # Arguments
///
/// * `entries` - bucket count that just failed to allocate
/// # Returns
///
/// `Some(next)` when a smaller power-of-two attempt remains, `None` at the
/// floor.
pub(super) fn shrink_entries(entries: usize) -> Option<usize> {
    let next = entries / 2;
    if next < MIN_TT_ENTRIES {
        return None;
    }
    Some(next)
}

/// Used for retrieving the greatest power of two no larger than a positive
/// value.
///
/// Zero is treated as one before rounding.
///
/// # Arguments
///
/// * `value` - value to round down
///
/// # Returns
///
/// Largest power of two less than or equal to `max(value, 1)`.
pub(super) fn floor_power_of_two(value: usize) -> usize {
    let shift = usize::BITS - 1 - value.max(1).leading_zeros();
    1_usize << shift
}
