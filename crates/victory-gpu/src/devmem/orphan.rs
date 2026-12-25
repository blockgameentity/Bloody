//! Pages we closed (`PROT_NONE` / `PROT_READ`) that nobody owns any more.
//!
//! **The signature (w222, 2026-12-21 01:57:37, `target/loop/w222-depth-export`).** A title write to
//! `0xfaf145c0` died as `0xc0000005` in `game_scarlett_master.exe+0x2bd416e`, inside a 1 MiB range the VRAM
//! shadows (`phys/vram_shadow`) had trapped and sent home several times in the seconds before. The trap's fast
//! path (`victory_devmem::park::Trap::on_fault_meta`) answers "not ours" without parking when the 2 MiB bucket of
//! the address holds no count, and every answer after parking ends in `recent::retry` for a range a shadow gave
//! back in the last 5 s: the unhandled fault therefore means *the bucket count was 0 while the page was still
//! closed*: a page with no holder. The code that could leave one behind is listed in
//! `docs/status/vram-shadow-fault-2026-12-21.md`; the one proved on the CPU is [`open_rw`]'s partial `mprotect`.
//!
//! **What this module does.**
//! 1. [`note_range`]: every call that closes pages (`vram_host::protect`, `protect_read`, `reprotect`,
//!    `devmem::host::protect_none`) marks the 64 KiB granules in a lock-free bitmap (one `u32` per 2 MiB bucket,
//!    never cleared: "this granule was closed by us at least once").
//! 2. [`recover`]: called by the SIGSEGV hook when nothing answered. A fault whose bucket holds no count in a
//!    granule we once closed is a stray protection of ours (nothing can be waiting for it: the count is 0), so the
//!    page is opened (`mprotect` and the guard marker off, `marker.rs`; both async-signal-safe) and the access retried instead of reaching the title's SEH.
//!    Counted (`orphan.recovered`), the first addresses are logged once from the counters thread.
//!    `VICTORY_ORPHAN_RECOVER=0` = old (the access violation).
//! 3. A fault in a bucket that *is* counted but that nobody answered is only counted (`orphan.passed_closed`):
//!    opening a page a live tile may still own would lose the tile's coherence, so that case stays loud.
//! 4. [`open_rw`]: the shared "open these pages" call, safe against a hole in the range and against guard markers (see there).

#[cfg(unix)]
#[path = "marker.rs"]
pub(crate) mod marker;
#[cfg(unix)]
#[path = "uffd_wp.rs"]
pub(crate) mod uffd_wp;

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::OnceLock;

const GRANULE_SHIFT: u32 = 16;
const BUCKET_SHIFT: u32 = 21;
const BUCKETS: usize = 1 << 20;
const PAGE: u64 = 4096;

/// One bit per 64 KiB granule of each 2 MiB bucket, set when we closed a page of it.
static EVER: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
/// 0 = not decided, 1 = recovery on, 2 = off (`VICTORY_ORPHAN_RECOVER=0`).
static MODE: AtomicU8 = AtomicU8::new(0);

static RECOVERED: AtomicU64 = AtomicU64::new(0);
static RECOVER_FAILED: AtomicU64 = AtomicU64::new(0);
static PASSED_CLOSED: AtomicU64 = AtomicU64::new(0);
static PARTIAL_OPENS: AtomicU64 = AtomicU64::new(0);
static SKIPPED_PAGES: AtomicU64 = AtomicU64::new(0);
/// The first addresses recovered or passed (written by the handler, read once by the counters thread).
static FIRST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static FIRST_N: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);

fn slot(addr: u64) -> (usize, u32) {
    (((addr >> BUCKET_SHIFT) as usize) & (BUCKETS - 1), 1 << ((addr >> GRANULE_SHIFT) & 31))
}

fn enabled() -> bool {
    match MODE.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("VICTORY_ORPHAN_RECOVER").is_none_or(|v| v != "0");
            MODE.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
    }
}

/// Marks the granules of `[start, start + len)` as closed by us. Not for a signal handler (it may allocate once).
pub(crate) fn note_range(start: u64, len: u64) {
    if len == 0 || !enabled() {
        return;
    }
    let bits = EVER.get_or_init(|| {
        register();
        (0..BUCKETS).map(|_| AtomicU32::new(0)).collect()
    });
    let g = 1u64 << GRANULE_SHIFT;
    let mut at = start & !(g - 1);
    while at < start.saturating_add(len) {
        let (b, bit) = slot(at);
        // A load first: protecting runs in bursts over the same granules, and a plain read keeps the line shared.
        if bits[b].load(Relaxed) & bit == 0 {
            bits[b].fetch_or(bit, Relaxed);
        }
        at += g;
    }
}

/// Whether we ever closed a page of the granule holding `addr`.
pub(crate) fn ever_closed(addr: u64) -> bool {
    EVER.get().is_some_and(|bits| {
        let (b, bit) = slot(addr);
        bits[b].load(Relaxed) & bit != 0
    })
}

/// What the hook should do with a fault nobody answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Not a page of ours (or recovery is off): the access violation goes on to the title.
    Foreign,
    /// The bucket holds no count in a granule we closed: open the page, retry.
    Open,
    /// The bucket is counted and nobody claimed the address: count it, leave it loud.
    PassedClosed,
}

/// The decision, pure: `on` = recovery enabled, `ever` = [`ever_closed`], `watched` = the trap's bucket count is non-zero.
pub(crate) fn classify(on: bool, ever: bool, watched: bool) -> Verdict {
    match (on, ever, watched) {
        (false, ..) | (_, false, _) => Verdict::Foreign,
        (true, true, false) => Verdict::Open,
        (true, true, true) => Verdict::PassedClosed,
    }
}

/// For the SIGSEGV hook once `on_fault_meta` said "not ours": opens the page of `addr` when that is provably our
/// stray protection. Async-signal-safe (atomics, `mprotect`, `madvise`). `true`: retry the access.
pub(crate) fn recover(addr: u64, watched: bool) -> bool {
    if MODE.load(Relaxed) != 1 {
        return false;
    }
    match classify(true, ever_closed(addr), watched) {
        Verdict::Foreign => false,
        Verdict::PassedClosed => {
            note_first(addr);
            PASSED_CLOSED.fetch_add(1, Relaxed);
            false
        }
        Verdict::Open => {
            note_first(addr);
            if open_page(addr & !(PAGE - 1)) {
                RECOVERED.fetch_add(1, Relaxed);
                true
            } else {
                RECOVER_FAILED.fetch_add(1, Relaxed);
                false
            }
        }
    }
}

fn note_first(addr: u64) {
    let n = FIRST_N.fetch_add(1, Relaxed) as usize;
    if n < FIRST.len() {
        FIRST[n].store(addr, Relaxed);
    }
}

#[cfg(unix)]
fn open_page(page: u64) -> bool {
    // The faulting code may be between a failed call and its look at `errno`.
    // SAFETY: this thread's own `errno`.
    let errno = unsafe { *libc::__errno_location() };
    // SAFETY: a protection change of one page of title memory we closed; a failure is reported by the return value.
    let open = unsafe { libc::mprotect(page as *mut _, PAGE as usize, libc::PROT_READ | libc::PROT_WRITE) == 0 };
    // A guard marker or uffd-wp bit outlives `mprotect`: without this the retried access would fault for ever.
    marker::lift(page, PAGE);
    uffd_wp::clear(page, PAGE);
    // SAFETY: as above.
    unsafe { *libc::__errno_location() = errno };
    open
}

#[cfg(not(unix))]
fn open_page(_page: u64) -> bool {
    false
}

/// `mprotect(READ | WRITE)` over `[a, a + l)` that does not stop at a hole, and the guard markers off (after it: a page lifted is a page open).
///
/// **Why.** Linux applies `mprotect` VMA by VMA and stops at the first gap with `ENOMEM`: the pages *after* the
/// gap keep their old protection. A range we closed whole, whose middle the title then unmapped, was opened
/// only up to the gap while its counts were released (`unprotect` ignored the error), leaving pages that are
/// `PROT_NONE` with no holder: the next title access dies as an access violation. Now the pages are opened one
/// by one past a failure, and an unmapped page (nothing to open) is not an error.
#[cfg(unix)]
pub(crate) fn open_rw(a: u64, l: u64) -> Result<(), String> {
    let r = mprotect_rw(a, l);
    // Whatever it answered: the pages it did open must not stay closed by a marker or uffd-wp bit.
    marker::lift(a, l);
    uffd_wp::clear(a, l);
    r
}

#[cfg(unix)]
fn mprotect_rw(a: u64, l: u64) -> Result<(), String> {
    let rw = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: a protection change of title memory the books say we mapped.
    if unsafe { libc::mprotect(a as *mut _, l as usize, rw) } == 0 {
        return Ok(());
    }
    let first = std::io::Error::last_os_error();
    PARTIAL_OPENS.fetch_add(1, Relaxed);
    let (mut bad, mut skipped) = (None, 0u64);
    let mut p = a & !(PAGE - 1);
    while p < a + l {
        // SAFETY: as above, one page.
        if unsafe { libc::mprotect(p as *mut _, PAGE as usize, rw) } != 0 {
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::ENOMEM) {
                skipped += 1;
            } else {
                bad.get_or_insert(e);
            }
        }
        p += PAGE;
    }
    SKIPPED_PAGES.fetch_add(skipped, Relaxed);
    match bad {
        None => Ok(()),
        Some(e) => Err(format!("mprotect {a:#x}+{l:#x}: {first}; a page: {e}")),
    }
}

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
}

/// Counters, and the one log line about the first stray pages (this runs on the counters thread, never in a handler).
pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("orphan.recovered".into(), RECOVERED.load(Relaxed)));
    out.push(("orphan.recover_failed".into(), RECOVER_FAILED.load(Relaxed)));
    out.push(("orphan.passed_closed".into(), PASSED_CLOSED.load(Relaxed)));
    out.push(("orphan.partial_opens".into(), PARTIAL_OPENS.load(Relaxed)));
    out.push(("orphan.skipped_pages".into(), SKIPPED_PAGES.load(Relaxed)));
    let seen = FIRST_N.load(Relaxed).min(FIRST.len() as u64);
    if seen > LOGGED.load(Relaxed) {
        LOGGED.store(seen, Relaxed);
        let list: Vec<String> = FIRST[..seen as usize].iter().map(|a| format!("{:#x}", a.load(Relaxed))).collect();
        tracing::warn!(
            recovered = RECOVERED.load(Relaxed),
            passed_closed = PASSED_CLOSED.load(Relaxed),
            addresses = list.join(","),
            "a fault in a page we closed that nobody owned: an unwatched one is opened and retried, a counted one is left to the title (devmem/orphan.rs)"
        );
    }
}

#[cfg(all(test, unix))]
#[path = "orphan_tests.rs"]
mod tests;
