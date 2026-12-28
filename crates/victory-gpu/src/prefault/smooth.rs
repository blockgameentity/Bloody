//! `VICTORY_IMPORT_SMOOTH=1` (off; runtime, no warm): the pages of every host import are found off the address-space lock where that is possible.
//!
//! Two stalls of r200-base and r200-rt-all, read from their logs:
//! * **235-335 ms on the submit thread, once a run, at frame 1.** The first heap publish imports `0xf5200000..0x1_0000_0000` (174 MiB of the title's
//!   low arena) in one piece, and nobody had touched most of it: every page was allocated, and zeroed, inside that call. The title shows the arena
//!   about half a second before. [`shown`] hands it to the thread `import-warm` at that moment; the import that follows finds the pages.
//! * **Populate slices of up to 77-110 ms, 800-1,100 over 1 ms, all run long.** `backing` allocates or swaps in the pages of a *chunk* through its file, without
//!   `mmap_lock`; the per-mapping imports (8,000 a run, mostly `heap-fresh`) named no file, so theirs were allocated inside `madvise`, with the lock held.
//!   One page that sleeps in reclaim or swap-in holds it, however short the slice. The books know the file behind a title address: [`walk`] asks them.
//!
//! What no file backs (private memory between two runs) can only be allocated under the lock: there a slice is at most [`UNDER_LOCK`].
//! The pages that end up resident are those of the old path, but at a refused address: up to one [`WINDOW`] behind it may have been committed.
//! Resident pages are not looked for first: asking (`mincore`, `pagemap`) takes the same lock as the populate that finds them present.
//!
//! Counters `import.smooth.*`: `file_{bytes,us}` (populated behind a commit: page-table work only), `lock_{bytes,us}` (allocated under the lock),
//! `refused` (commits), `warm_{ranges,bytes,us}` (of `import-warm`; its bytes are in `file_bytes` too). `import.prefault_slice_{max_us,over_1ms}` should fall.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::phys_run::{NextRun, PhysRun, next_run_start, run_at};

/// Committed, then populated, at a time.
pub(super) const WINDOW: u64 = 2 << 20;
/// The longest populate that may have to allocate its pages.
pub(super) const UNDER_LOCK: u64 = 256 << 10;
const PAGE: u64 = 4096;
/// Shorter pieces of the low arena are left to their import.
const WARM_MIN: u64 = 1 << 20;

static FILE_BYTES: AtomicU64 = AtomicU64::new(0);
static FILE_US: AtomicU64 = AtomicU64::new(0);
static LOCK_BYTES: AtomicU64 = AtomicU64::new(0);
static LOCK_US: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WARM_RANGES: AtomicU64 = AtomicU64::new(0);
static WARM_BYTES: AtomicU64 = AtomicU64::new(0);
static WARM_US: AtomicU64 = AtomicU64::new(0);
/// The slice the last populate of each kind ended with: a slow stretch outlives one import.
static FILE_SLICE: AtomicU64 = AtomicU64::new(0);
static LOCK_SLICE: AtomicU64 = AtomicU64::new(0);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(target_os = "linux") && std::env::var("VICTORY_IMPORT_SMOOTH").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("file_bytes", &FILE_BYTES),
        ("file_us", &FILE_US),
        ("lock_bytes", &LOCK_BYTES),
        ("lock_us", &LOCK_US),
        ("refused", &REFUSED),
        ("warm_ranges", &WARM_RANGES),
        ("warm_bytes", &WARM_BYTES),
        ("warm_us", &WARM_US),
    ] {
        out.push((format!("import.smooth.{n}"), v.load(Relaxed)));
    }
}

/// Goes over `[lo, hi)` in order. Stretches of `run`s are committed through their files, up to [`WINDOW`] at a time, then populated with
/// `committed`; what lies between them is populated without, or passed over with `files_only`. `commit(file, offset, bytes)` and
/// `populate(start, bytes, committed)` say whether it worked: a refused commit leaves the window to an uncommitted populate, a
/// refused populate ends the walk (`false`).
pub(super) fn walk(
    lo: u64,
    hi: u64,
    files_only: bool,
    run: impl Fn(u64) -> Option<PhysRun>,
    next: impl Fn(u64) -> NextRun,
    mut commit: impl FnMut(i32, u64, u64) -> bool,
    mut populate: impl FnMut(u64, u64, bool) -> bool,
) -> bool {
    let mut at = lo;
    // The committed stretch `from..at` waits for its populate; `whole`: every commit of it worked.
    let (mut from, mut whole) = (lo, true);
    while at < hi {
        // `keep` holds the file open while it is used.
        if let Some(r) = run(at).filter(|r| r.fd >= 0 && r.va <= at && at < r.va + r.len) {
            let end = (r.va + r.len).min(hi).min(from + WINDOW);
            whole &= commit(r.fd, r.offset + (at - r.va), end - at);
            at = end;
            if at - from == WINDOW {
                if !populate(from, WINDOW, whole) {
                    return false;
                }
                (from, whole) = (at, true);
            }
            continue;
        }
        if at > from && !populate(from, at - from, whole) {
            return false;
        }
        let end = match next(at) {
            NextRun::At(n) if n > at => n.min(hi),
            _ => hi,
        };
        if !files_only && !populate(at, end - at, false) {
            return false;
        }
        at = end;
        (from, whole) = (at, true);
    }
    at == from || populate(from, at - from, whole)
}

fn commit(fd: i32, at: u64, len: u64) -> bool {
    let done = super::backing::on() && super::backing::commit_in(fd, at, len, true);
    if !done {
        REFUSED.fetch_add(1, Relaxed);
    }
    done
}

/// Populates `[ptr, ptr + len)` in slices of at most `longest`, counting them in `slices`. `false`: the kernel refused one.
#[cfg(target_os = "linux")]
fn populate(ptr: u64, len: u64, committed: bool, longest: u64, slices: &mut u64) -> bool {
    let (cap, last, bytes, us) =
        if committed { (WINDOW, &FILE_SLICE, &FILE_BYTES, &FILE_US) } else { (UNDER_LOCK, &LOCK_SLICE, &LOCK_BYTES, &LOCK_US) };
    let began = std::time::Instant::now();
    let (n, all) = super::populate_with_policy(ptr as usize, len, cap.min(longest), true, true, super::backoff_us(), Some(last));
    us.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    bytes.fetch_add(len, Relaxed);
    *slices += n;
    all
}

#[cfg(not(target_os = "linux"))]
fn populate(_: u64, _: u64, _: bool, _: u64, _: &mut u64) -> bool {
    false
}

/// The pages of `[lo, hi)` before a host import: `file` = the file and the offset `lo` shows (a chunk view of ours), else the books are asked.
/// Slices are at most `longest` bytes. How many there were.
pub(super) fn prepare(lo: u64, hi: u64, file: Option<(i32, u64)>, longest: u64) -> u64 {
    let (lo, hi, file) = whole_pages(lo, hi, file);
    let mut slices = 0;
    let pop = |at, len, committed| populate(at, len, committed, longest, &mut slices);
    match file {
        Some((fd, offset)) => {
            let keep: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
            let run = |_| Some(PhysRun { va: lo, offset, len: hi - lo, backing: 0, fd, size: 0, keep: keep.clone() });
            walk(lo, hi, false, run, |_| NextRun::Never, commit, pop)
        }
        None => walk(lo, hi, false, run_at, next_run_start, commit, pop),
    };
    slices
}

fn whole_pages(lo: u64, hi: u64, file: Option<(i32, u64)>) -> (u64, u64, Option<(i32, u64)>) {
    let from = lo & !(PAGE - 1);
    (from, hi.next_multiple_of(PAGE), file.map(|(fd, at)| (fd, at.saturating_sub(lo - from))))
}

/// What of `[address, address + bytes)` is warmed when it is shown: the low arena, which the first publish imports whole.
pub(super) fn warmed(address: u64, bytes: u64) -> bool {
    bytes >= WARM_MIN && address.checked_add(bytes).is_some_and(|end| end <= 1 << 32)
}

/// The title was just shown physical pages at `address` (`XMemMapPhysicalPages`, after the map). Never waits.
pub fn shown(address: u64, bytes: u64) {
    if !warmed(address, bytes) || !on() {
        return;
    }
    static QUEUE: OnceLock<Option<std::sync::mpsc::Sender<(u64, u64)>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel();
        let work = move || {
            victory_core::topology::pin_background_worker();
            for (lo, len) in jobs {
                warm(lo, lo + len, run_at, next_run_start);
            }
        };
        match std::thread::Builder::new().name("import-warm".into()).spawn(work) {
            Ok(_) => Some(send),
            Err(why) => {
                tracing::warn!(%why, "no import-warm thread: the first import of the low arena allocates its pages");
                None
            }
        }
    });
    if let Some(queue) = queue {
        let _ = queue.send((address, bytes));
    }
}

/// Only what a file shows: memory the title took away meanwhile is not filled. A populate never changes a byte, so an import beside it is served.
fn warm(lo: u64, hi: u64, run: impl Fn(u64) -> Option<PhysRun>, next: impl Fn(u64) -> NextRun) -> bool {
    let began = std::time::Instant::now();
    let (mut slices, mut bytes) = (0, 0);
    let all = walk(lo, hi, true, run, next, commit, |at, len, committed| {
        bytes += len;
        populate(at, len, committed, WINDOW, &mut slices)
    });
    WARM_RANGES.fetch_add(1, Relaxed);
    WARM_BYTES.fetch_add(bytes, Relaxed);
    WARM_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    all
}

#[cfg(all(test, target_os = "linux"))]
#[path = "smooth_tests.rs"]
mod tests;
