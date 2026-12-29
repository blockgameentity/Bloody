//! Fault the pages of a host-pointer import in small slices *before* the driver pins them.
//!
//! `vkAllocateMemory` with `VK_EXT_external_memory_host` pins the whole range
//! (`get_user_pages`, long-term). For a 64 MiB window of title memory that has never been
//! touched (or a 256 MiB chunk whose PTEs are not made yet) the pin faults every page in while
//! it holds the process's `mmap_lock` for reading, for as long as the whole range takes
//! (`t.import_vulkan` max 0.7-2.9 s in b15). One writer of that lock (an `mmap`, `munmap`,
//! `mprotect`, the VRAM pool's protect/unprotect, `XMemMapPhysicalPages`) queued behind the
//! reader blocks every *new* reader, so every other thread's page fault stalls too: the
//! "1-1.9 s on every thread at once" of b14.
//!
//! `MADV_POPULATE_WRITE` (Linux 5.14) over [`SLICE`]-sized pieces takes and releases the lock
//! per piece, so a writer gets in between; the pin that follows finds the pages present and is
//! short. Same pages end up resident as the pin would have made. `VICTORY_IMPORT_PREFAULT=0`
//! turns it off (the old single long pin); `=<MiB>` sets the slice (default 2), `VICTORY_IMPORT_PREFAULT_KIB=<KiB>` in KiB.
//!
//! **Adaptive (`VICTORY_PREFAULT_ADAPT`, default on, `=0` = fixed slices):** in w232 the census named a 2 MiB
//! `MADV_POPULATE_WRITE` run of the `heap-publish` thread as the only holder while 6 writers queued behind it
//! (192-738 ms at a time, the thread in `D` inside the populate: page allocation under memory pressure). A slice is
//! a stretch in which the writer at the head of the queue, and with it every page fault, waits, and what it costs
//! grows with its pages. On an idle machine a 2 MiB slice takes ~0.2 ms and a finer one only adds calls (the
//! bench is noisy there), so the slice stays 2 MiB until one takes over 1.5 ms, then halves (down to 128 KiB)
//! and doubles back once slices are fast again: a slow stretch is cut into pieces a waiter can get between.
//!
//! Ranges a live import already covers are left out (`skip`, `VICTORY_PREFAULT_SKIP_LIVE`). A chunk of a title backing is made resident through its
//! file first, without the lock (`backing`, `VICTORY_PREFAULT_BACKING`). `VICTORY_IMPORT_SMOOTH=1` (`smooth`) does so for every import, and warms the low arena.

mod backing;
mod batch;
mod skip;
mod smooth;

pub use smooth::shown;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Slice length in bytes; 0 = off.
fn slice() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| {
        if let Some(k) = std::env::var("VICTORY_IMPORT_PREFAULT_KIB").ok().and_then(|v| v.parse::<u64>().ok()) {
            return k.max(4) << 10;
        }
        match std::env::var("VICTORY_IMPORT_PREFAULT").ok().as_deref() {
            Some("0") => 0,
            Some(v) => v.parse::<u64>().map_or(DEFAULT_SLICE, |m| m.max(1) << 20),
            None => DEFAULT_SLICE,
        }
    })
}

const DEFAULT_SLICE: u64 = 2 << 20;
/// Finest slice the legacy adaptive policy (`VICTORY_PREFAULT_COOP=0`) goes down to.
const MIN_SLICE: u64 = 128 << 10;
/// A slice slower than this halves the next one in legacy adaptive mode (microseconds).
const SLOW_US: u64 = 1500;
/// Finest slice the cooperative policy goes down to (one 4 KiB page under severe stalls).
const COOP_MIN_SLICE: u64 = 4 << 10;
/// Target max single-call `madvise` hold time under the cooperative policy (microseconds).
const COOP_SLOW_US: u64 = 750;
/// Severe stall threshold (4x `COOP_SLOW_US` = 3 ms): quarter slice and briefly back off.
const COOP_SEVERE_US: u64 = COOP_SLOW_US * 4;
const DEFAULT_BACKOFF_US: u64 = 100;
const MAX_BACKOFF_US: u64 = 2000;

fn adaptive() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("VICTORY_PREFAULT_ADAPT").ok().as_deref(), Some("0" | "off")))
}

/// Whether the cooperative `mmap_lock`-friendly adaptive policy is enabled
/// (default ON; `VICTORY_PREFAULT_COOP=0|off|false` rolls back to 128 KiB / 1.5 ms, no yield).
fn coop() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_PREFAULT_COOP").ok().as_deref(),
            Some("0" | "off" | "false")
        )
    })
}

/// Cooperative sleep duration after a severe (`> 3 ms`) slice (`VICTORY_PREFAULT_BACKOFF_US`,
/// default 100 us; `0` = yield only).
fn backoff_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("VICTORY_PREFAULT_BACKOFF_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(DEFAULT_BACKOFF_US, |v| v.min(MAX_BACKOFF_US))
    })
}

/// The slice after one of `cur` bytes took `took_us` under the legacy policy,
/// never above `base` or below [`MIN_SLICE`].
pub(crate) fn next_slice(cur: u64, took_us: u64, base: u64) -> u64 {
    let floor = MIN_SLICE.min(base);
    if took_us > SLOW_US {
        (cur / 2).max(floor)
    } else if took_us < SLOW_US / 5 {
        (cur * 2).min(base)
    } else {
        cur
    }
}

/// Cooperative step: halves above [`COOP_SLOW_US`], quarters above [`COOP_SEVERE_US`]
/// down to [`COOP_MIN_SLICE`] (one page), and doubles back below `COOP_SLOW_US / 5`.
pub(crate) fn next_slice_coop(cur: u64, took_us: u64, base: u64) -> u64 {
    let floor = COOP_MIN_SLICE.min(base);
    if took_us > COOP_SEVERE_US {
        (cur / 4).max(floor)
    } else if took_us > COOP_SLOW_US {
        (cur / 2).max(floor)
    } else if took_us < COOP_SLOW_US / 5 {
        (cur * 2).min(base)
    } else {
        cur
    }
}

static SLICE_US: AtomicU64 = AtomicU64::new(0);
static SLICE_MAX_US: AtomicU64 = AtomicU64::new(0);
static SLICE_OVER_1MS: AtomicU64 = AtomicU64::new(0);
static SLICE_OVER_5MS: AtomicU64 = AtomicU64::new(0);
static YIELDS: AtomicU64 = AtomicU64::new(0);
static BACKOFFS: AtomicU64 = AtomicU64::new(0);
static SLICE_MIN_BYTES: AtomicU64 = AtomicU64::new(u64::MAX);
static SLICE_LAST_BYTES: AtomicU64 = AtomicU64::new(0);
/// Persisted adaptive slice size across `before_import` calls when `coop()` is on.
static LAST_SLICE: AtomicU64 = AtomicU64::new(0);

/// `(name, value)` for the counters dump (`import.prefault_*`): one `madvise` is one hold of the lock (read side,
/// but a queued writer makes every later reader wait for it too), so its time is what a waiter can wait.
pub fn fields() -> [(&'static str, u64); 15] {
    let min = SLICE_MIN_BYTES.load(Relaxed);
    let [skip_calls, skip_whole, skip_bytes] = skip::fields();
    let [b0, b1, b2, b3] = backing::fields();
    [
        b0,
        b1,
        b2,
        b3,
        skip_calls,
        skip_whole,
        skip_bytes,
        ("import.prefault_slice_us", SLICE_US.load(Relaxed)),
        ("import.prefault_slice_max_us", SLICE_MAX_US.load(Relaxed)),
        ("import.prefault_slice_over_1ms", SLICE_OVER_1MS.load(Relaxed)),
        ("import.prefault_slice_over_5ms", SLICE_OVER_5MS.load(Relaxed)),
        ("import.prefault_yields", YIELDS.load(Relaxed)),
        ("import.prefault_backoffs", BACKOFFS.load(Relaxed)),
        ("import.prefault_slice_min_bytes", if min == u64::MAX { 0 } else { min }),
        ("import.prefault_slice_last_bytes", SLICE_LAST_BYTES.load(Relaxed)),
    ]
}

fn note_slice(us: u64, bytes: u64) {
    SLICE_US.fetch_add(us, Relaxed);
    SLICE_MAX_US.fetch_max(us, Relaxed);
    SLICE_MIN_BYTES.fetch_min(bytes, Relaxed);
    SLICE_LAST_BYTES.store(bytes, Relaxed);
    if us >= 1000 {
        SLICE_OVER_1MS.fetch_add(1, Relaxed);
        if us >= 5000 {
            SLICE_OVER_5MS.fetch_add(1, Relaxed);
        }
    }
}

/// Populates `[ptr, ptr + len)` in slices of `slice` bytes. Returns the number of slices that
/// were populated; stops at the first slice the kernel refuses (a `PROT_NONE` hole, no
/// `MADV_POPULATE_*`): the import that follows then behaves as before.
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))] // the fixed-slice form; `before_import` takes the adaptive one
pub(crate) fn populate_sliced(ptr: usize, len: u64, slice: u64) -> u64 {
    populate_with(ptr, len, slice, false)
}

/// [`populate_sliced`], with the slice following [`next_slice`] when `adapt`.
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))]
fn populate_with(ptr: usize, len: u64, slice: u64, adapt: bool) -> u64 {
    populate_with_policy(ptr, len, slice, adapt, false, 0, None).0
}

/// The slices populated, and whether that was all of them (`false`: the kernel refused one).
#[cfg(target_os = "linux")]
fn populate_with_policy(
    ptr: usize,
    len: u64,
    slice: u64,
    adapt: bool,
    use_coop: bool,
    sleep_us: u64,
    persist: Option<&AtomicU64>,
) -> (u64, bool) {
    let base = slice.max(4096) & !(4096 - 1);
    let floor = if use_coop { COOP_MIN_SLICE.min(base) } else { MIN_SLICE.min(base) };
    let initial = if adapt && use_coop {
        match persist.map(|p| p.load(Relaxed)).filter(|&v| v != 0) {
            Some(prev) => prev.clamp(floor, base) & !(4096 - 1),
            None => base,
        }
    } else {
        base
    };
    let (done, all, end_slice) = populate_with_start(ptr, len, slice, initial, adapt, use_coop, sleep_us);
    if adapt && use_coop && let Some(p) = persist {
        p.store(end_slice, Relaxed);
    }
    (done, all)
}

/// As [`populate_with_policy`], taking the caller's starting slice and returning the
/// adapted ending slice (used by `batch` for thread-local adaptive slices with zero
/// cross-thread poisoning).
#[cfg(target_os = "linux")]
pub(super) fn populate_with_start(
    ptr: usize,
    len: u64,
    max_slice: u64,
    start_slice: u64,
    adapt: bool,
    use_coop: bool,
    sleep_us: u64,
) -> (u64, bool, u64) {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::Prefault);
    const PAGE: u64 = 4096;
    if max_slice == 0 || len == 0 {
        return (0, true, start_slice);
    }
    let base = max_slice.max(PAGE) & !(PAGE - 1);
    let floor = if use_coop { COOP_MIN_SLICE.min(base) } else { MIN_SLICE.min(base) };
    let mut slice = start_slice.clamp(floor, base) & !(PAGE - 1);
    let start = ptr as u64 & !(PAGE - 1);
    let end = (ptr as u64 + len + PAGE - 1) & !(PAGE - 1);
    let mut at = start;
    let mut done = 0;
    let mut advice = libc::MADV_POPULATE_WRITE;
    while at < end {
        let n = slice.min(end - at);
        let began = std::time::Instant::now();
        // SAFETY: `madvise` over the caller's mapping; populate never changes contents.
        let r = unsafe { libc::madvise(at as *mut libc::c_void, n as usize, advice) };
        let mut took = began.elapsed().as_micros() as u64;
        note_slice(took, n);
        if r != 0 {
            // A read-only mapping refuses the write form: try the read form once.
            if advice == libc::MADV_POPULATE_WRITE
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT)
            {
                let rbegan = std::time::Instant::now();
                // SAFETY: `madvise` over the caller's mapping; populate never changes contents.
                let rr = unsafe { libc::madvise(at as *mut libc::c_void, n as usize, libc::MADV_POPULATE_READ) };
                let rtook = rbegan.elapsed().as_micros() as u64;
                note_slice(rtook, n);
                took = took.saturating_add(rtook);
                if rr == 0 {
                    advice = libc::MADV_POPULATE_READ;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        done += 1;
        at += n;
        if adapt {
            slice = if use_coop {
                next_slice_coop(slice, took, base)
            } else {
                next_slice(slice, took, base)
            } & !(PAGE - 1);
            if use_coop && at < end {
                if took > COOP_SEVERE_US && sleep_us > 0 {
                    BACKOFFS.fetch_add(1, Relaxed);
                    std::thread::sleep(std::time::Duration::from_micros(sleep_us));
                } else if took > COOP_SLOW_US {
                    YIELDS.fetch_add(1, Relaxed);
                    std::thread::yield_now();
                }
            }
        }
    }
    (done, at >= end, slice)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn populate_sliced(_ptr: usize, _len: u64, _slice: u64) -> u64 {
    0
}

/// Called right before `mirror::import` of `[ptr, ptr + len)`.
pub(crate) fn before_import(ptr: usize, len: u64) {
    prepare(ptr, len, None);
}

/// [`before_import`] for a view of the file `fd` that starts at its byte `at`.
pub(crate) fn before_chunk(fd: i32, at: u64, ptr: usize, len: u64) {
    prepare(ptr, len, Some((fd, at)).filter(|_| backing::on()));
}

fn prepare(ptr: usize, len: u64, file: Option<(i32, u64)>) {
    let s = slice();
    if s == 0 {
        return;
    }
    let first = ptr as u64;
    let use_batch = cfg!(target_os = "linux") && crate::import_dedup::batch_enabled();
    let use_smooth = !use_batch && smooth::on();
    // Ranges a live import covers are pinned already: only the rest is walked (`skip`).
    let mut n = 0;
    if skip::on() {
        let end = first + len;
        let covered = crate::resource::imported_overlaps(first, end);
        if covered.is_empty() {
            n += prepare_one(first, end, first, file, s, use_batch, use_smooth);
        } else {
            let mut parts = Vec::with_capacity(covered.len() + 1);
            skip::gaps_into(first, end, &covered, &mut parts);
            skip::record_skipped(len, &parts);
            for (lo, hi) in parts {
                n += prepare_one(lo, hi, first, file, s, use_batch, use_smooth);
            }
        }
    } else {
        n += prepare_one(first, first + len, first, file, s, use_batch, use_smooth);
    }
    if n > 0 {
        crate::counters::prefault(n);
    }
}

fn prepare_one(
    lo: u64,
    hi: u64,
    first: u64,
    file: Option<(i32, u64)>,
    s: u64,
    use_batch: bool,
    use_smooth: bool,
) -> u64 {
    let rel_file = file.map(|(fd, at)| (fd, at + (lo - first)));
    if use_batch {
        return batch::prepare(lo, hi, rel_file);
    }
    if use_smooth {
        return smooth::prepare(lo, hi, rel_file, s);
    }
    let (ptr, len) = (lo as usize, hi - lo);
    if let Some((fd, at)) = rel_file {
        backing::commit(fd, at, len);
    }
    #[cfg(target_os = "linux")]
    {
        let adapt = adaptive();
        let use_coop = adapt && coop();
        let sleep_us = if use_coop { backoff_us() } else { 0 };
        let persist = use_coop.then_some(&LAST_SLICE);
        populate_with_policy(ptr, len, s, adapt, use_coop, sleep_us, persist).0
    }
    #[cfg(not(target_os = "linux"))]
    {
        populate_sliced(ptr, len, s)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
