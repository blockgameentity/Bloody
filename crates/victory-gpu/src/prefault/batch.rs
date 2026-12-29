//! Batched/coalesced prefaulting behind default-OFF `VICTORY_IMPORT_BATCH=1`.
//!
//! Addresses four measured bottlenecks from `r200-w4-main2` / `r200-native4k-3200`:
//! 1. **Global `LAST_SLICE` poisoning:** one thread hitting a cold page collapsed
//!    the shared slice to 8-64 KiB for all threads (31,694 `madvise` calls, 7.89 s).
//!    Here each thread keeps its own adaptive slice size for file-backed PTE-only
//!    populates (`FILE_SLICE_TLS`, up to 4 MiB) and uncommitted/private allocations
//!    (`LOCK_SLICE_TLS`, capped at 256 KiB).
//! 2. **Uncommitted `heap-fresh` / `fill` imports:** when `file` is `None`,
//!    `before_import` previously allocated pages inside `MADV_POPULATE_WRITE`
//!    under `mmap_lock` (13.9 GB in `r200-w4-main2`, 65-112 ms lock stalls).
//!    [`walk_batched`] queries `phys_run` and commits contiguous same-fd runs via
//!    `fallocate(FALLOC_FL_KEEP_SIZE)` *before* taking `mmap_lock`.
//! 3. **Fragmented `fallocate` syscalls:** adjacent runs from the same `fd` at
//!    contiguous file offsets are coalesced into one commit call up to [`WINDOW`],
//!    and refused `fd`s are skipped for the rest of the walk.
//! 4. **Redundant retry / rapid-reimport walks:** a bounded 64-slot
//!    [`RecentPrefault`] ring (25 ms TTL, only records fully-populated ranges)
//!    swallows immediate back-to-back prefaults on the same range without walking
//!    PTEs again. Skipping prefault is always safe because `vkAllocateMemory`
//!    faults any missing page itself.
//!
//! Counters: `import.batch.*` (registered on first enable).
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::phys_run::{NextRun, PhysRun, next_run_start, run_at};

/// Maximum committed + populated stretch in one batch pass.
pub(super) const WINDOW: u64 = 4 << 20;
/// Maximum slice when pages must be allocated while holding `mmap_lock`.
pub(super) const UNDER_LOCK: u64 = 256 << 10;
const PAGE: u64 = 4096;
/// Number of recently-populated ranges remembered for short-TTL deduplication.
const RECENT_CAP: usize = 64;
/// How long a fully populated range stays fresh in [`RecentPrefault`].
const RECENT_TTL: Duration = Duration::from_millis(25);

static FILE_BYTES: AtomicU64 = AtomicU64::new(0);
static FILE_US: AtomicU64 = AtomicU64::new(0);
static LOCK_BYTES: AtomicU64 = AtomicU64::new(0);
static LOCK_US: AtomicU64 = AtomicU64::new(0);
static COMMIT_CALLS: AtomicU64 = AtomicU64::new(0);
static COMMIT_COALESCED: AtomicU64 = AtomicU64::new(0);
static REFUSED_COMMITS: AtomicU64 = AtomicU64::new(0);
static POPULATE_CALLS: AtomicU64 = AtomicU64::new(0);
static RECENT_SKIP_CALLS: AtomicU64 = AtomicU64::new(0);
static RECENT_SKIP_BYTES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static FILE_SLICE_TLS: Cell<u64> = const { Cell::new(WINDOW) };
    static LOCK_SLICE_TLS: Cell<u64> = const { Cell::new(UNDER_LOCK) };
}

fn ensure_counters() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        crate::counters::register_provider(fields);
    });
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, val) in [
        ("file_bytes", &FILE_BYTES),
        ("file_us", &FILE_US),
        ("lock_bytes", &LOCK_BYTES),
        ("lock_us", &LOCK_US),
        ("commit_calls", &COMMIT_CALLS),
        ("commit_coalesced", &COMMIT_COALESCED),
        ("refused_commits", &REFUSED_COMMITS),
        ("populate_calls", &POPULATE_CALLS),
        ("recent_skip_calls", &RECENT_SKIP_CALLS),
        ("recent_skip_bytes", &RECENT_SKIP_BYTES),
    ] {
        out.push((format!("import.batch.{name}"), val.load(Relaxed)));
    }
}

#[derive(Clone, Copy)]
struct RecentEntry {
    lo: u64,
    hi: u64,
    at: Instant,
}

pub(super) struct RecentPrefault {
    entries: [Option<RecentEntry>; RECENT_CAP],
    cursor: usize,
    ttl: Duration,
}

impl RecentPrefault {
    pub(super) const fn new(ttl: Duration) -> Self {
        Self {
            entries: [None; RECENT_CAP],
            cursor: 0,
            ttl,
        }
    }

    pub(super) fn covers(&self, lo: u64, hi: u64, now: Instant) -> bool {
        self.entries.iter().any(|slot| {
            slot.is_some_and(|e| now.duration_since(e.at) <= self.ttl && e.lo <= lo && hi <= e.hi)
        })
    }

    pub(super) fn record(&mut self, lo: u64, hi: u64, now: Instant) {
        if hi <= lo {
            return;
        }
        // Refresh an existing covering/matching entry in place when present.
        for slot in &mut self.entries {
            if let Some(e) = slot
                && e.lo <= lo
                && hi <= e.hi
            {
                e.at = now;
                return;
            }
        }
        self.entries[self.cursor] = Some(RecentEntry { lo, hi, at: now });
        self.cursor = (self.cursor + 1) % RECENT_CAP;
    }
}

static RECENT: Mutex<RecentPrefault> = Mutex::new(RecentPrefault::new(RECENT_TTL));

/// Walks `[lo, hi)` committing contiguous same-`fd` file-offset runs up to [`WINDOW`]
/// into a single `commit(fd, offset, len)` call before populating each stretch.
///
/// Returns `(all_ok, coalesced_merges)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn walk_batched(
    lo: u64,
    hi: u64,
    run: impl Fn(u64) -> Option<PhysRun>,
    next: impl Fn(u64) -> NextRun,
    mut commit: impl FnMut(i32, u64, u64) -> bool,
    mut populate: impl FnMut(u64, u64, bool) -> bool,
) -> (bool, u64) {
    let mut at = lo;
    let (mut from, mut whole) = (lo, true);
    let mut pending_commit: Option<(i32, u64, u64)> = None; // (fd, file_off, len)
    let mut refused_fd: Option<i32> = None;
    let mut coalesced = 0u64;

    let flush_commit = |pending: &mut Option<(i32, u64, u64)>,
                        whole: &mut bool,
                        refused_fd: &mut Option<i32>,
                        commit: &mut dyn FnMut(i32, u64, u64) -> bool| {
        if let Some((fd, off, len)) = pending.take() {
            if *refused_fd == Some(fd) {
                *whole = false;
                return;
            }
            if !commit(fd, off, len) {
                *whole = false;
                *refused_fd = Some(fd);
            }
        }
    };

    while at < hi {
        if let Some(r) = run(at).filter(|r| r.fd >= 0 && r.va <= at && at < r.va + r.len) {
            let end = (r.va + r.len).min(hi).min(from + WINDOW);
            let seg_off = r.offset + (at - r.va);
            let seg_len = end - at;
            if let Some((p_fd, p_off, p_len)) = pending_commit.as_mut() {
                if *p_fd == r.fd && p_off.saturating_add(*p_len) == seg_off {
                    *p_len += seg_len;
                    coalesced += 1;
                } else {
                    flush_commit(&mut pending_commit, &mut whole, &mut refused_fd, &mut commit);
                    pending_commit = Some((r.fd, seg_off, seg_len));
                }
            } else {
                pending_commit = Some((r.fd, seg_off, seg_len));
            }
            at = end;
            if at - from == WINDOW {
                flush_commit(&mut pending_commit, &mut whole, &mut refused_fd, &mut commit);
                if !populate(from, WINDOW, whole) {
                    return (false, coalesced);
                }
                (from, whole) = (at, true);
            }
            continue;
        }
        flush_commit(&mut pending_commit, &mut whole, &mut refused_fd, &mut commit);
        if at > from && !populate(from, at - from, whole) {
            return (false, coalesced);
        }
        let end = match next(at) {
            NextRun::At(n) if n > at => n.min(hi),
            _ => hi,
        };
        if !populate(at, end - at, false) {
            return (false, coalesced);
        }
        at = end;
        (from, whole) = (at, true);
    }
    flush_commit(&mut pending_commit, &mut whole, &mut refused_fd, &mut commit);
    let ok = at == from || populate(from, at - from, whole);
    (ok, coalesced)
}

fn commit_real(fd: i32, at: u64, len: u64) -> bool {
    COMMIT_CALLS.fetch_add(1, Relaxed);
    let ok = super::backing::on() && super::backing::commit_batched(fd, at, len);
    if !ok {
        REFUSED_COMMITS.fetch_add(1, Relaxed);
    }
    ok
}

#[cfg(target_os = "linux")]
fn populate_real(ptr: u64, len: u64, committed: bool, slices: &mut u64) -> bool {
    POPULATE_CALLS.fetch_add(1, Relaxed);
    let (cap, sleep_us, tls, bytes, us) = if committed {
        // Committed pages are already allocated in the file: PTE-only populate never sleeps.
        (WINDOW, 0, &FILE_SLICE_TLS, &FILE_BYTES, &FILE_US)
    } else {
        (UNDER_LOCK, super::backoff_us(), &LOCK_SLICE_TLS, &LOCK_BYTES, &LOCK_US)
    };
    let start_slice = tls.get().clamp(super::COOP_MIN_SLICE.min(cap), cap);
    let began = Instant::now();
    let (n, all, end_slice) =
        super::populate_with_start(ptr as usize, len, cap, start_slice, true, true, sleep_us);
    tls.set(end_slice);
    us.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    bytes.fetch_add(len, Relaxed);
    *slices += n;
    all
}

#[cfg(not(target_os = "linux"))]
fn populate_real(_ptr: u64, _len: u64, _committed: bool, _slices: &mut u64) -> bool {
    false
}

/// Page-aligns `[lo, hi)` outward and adjusts an explicit file offset.
pub(super) fn whole_pages(lo: u64, hi: u64, file: Option<(i32, u64)>) -> (u64, u64, Option<(i32, u64)>) {
    let from = lo & !(PAGE - 1);
    let to = hi.next_multiple_of(PAGE);
    (from, to, file.map(|(fd, at)| (fd, at.saturating_sub(lo - from))))
}

/// Batched prefault of `[lo, hi)`. Returns the number of `madvise` slices executed.
pub(super) fn prepare(lo: u64, hi: u64, file: Option<(i32, u64)>) -> u64 {
    ensure_counters();
    let (lo, hi, file) = whole_pages(lo, hi, file);
    if hi <= lo {
        return 0;
    }
    let now = Instant::now();
    if RECENT.lock().covers(lo, hi, now) {
        RECENT_SKIP_CALLS.fetch_add(1, Relaxed);
        RECENT_SKIP_BYTES.fetch_add(hi - lo, Relaxed);
        return 0;
    }
    let mut slices = 0u64;
    let pop = |at, len, committed| populate_real(at, len, committed, &mut slices);
    let (all_ok, coalesced) = match file {
        Some((fd, offset)) => {
            let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
            let run = |_| {
                Some(PhysRun {
                    va: lo,
                    offset,
                    len: hi - lo,
                    backing: 0,
                    fd,
                    size: 0,
                    keep: keep.clone(),
                })
            };
            walk_batched(lo, hi, run, |_| NextRun::Never, commit_real, pop)
        }
        None => walk_batched(lo, hi, run_at, next_run_start, commit_real, pop),
    };
    if coalesced > 0 {
        COMMIT_COALESCED.fetch_add(coalesced, Relaxed);
    }
    if all_ok {
        RECENT.lock().record(lo, hi, Instant::now());
    }
    slices
}

#[cfg(all(test, target_os = "linux"))]
#[path = "batch_tests.rs"]
mod tests;