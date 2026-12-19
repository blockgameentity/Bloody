//! What the shadow code is waiting for, so a stuck wait names itself.
//!
//! w122 side 2 (`VICTORY_VRAM_SHADOW=1`) ended on the title's 30 s hang watchdog 38 s into the load with the
//! GPU idle, every fault service thread idle and no line in the log: nothing said which thread waited for what.
//! Every wait of the shadow code that can block (the shadow's gate, the GPU, the import table, a tile
//! demotion, the byte copies) is now a [`Mark`] in a small book; a watcher thread logs each mark that has
//! been open for `VICTORY_VRAM_SHADOW_SLOW_MS` (default 1000) with its thread, phase and range, and again each
//! interval it stays open. `vram_shadow.slow_waits` / `vram_shadow.longest_wait_ms` count them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// What an open mark is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// Waiting for the shadow's gate (another thread is moving its bytes).
    GateWait,
    /// Waiting for the GPU to finish the work issued so far.
    GpuWait,
    /// Waiting for the import table (`resource::IMPORTS`).
    ImportsWait,
    /// Demoting the tiles that overlap the range.
    TileDemote,
    /// `PROT_NONE` on the range's pages.
    Protect,
    /// Copying the range's bytes into VRAM.
    Fill,
    /// Reading the shadow back into the backing (the whole operation, between the two steps below).
    Readback,
    /// One piece of a readback: the Vulkan copy from the shadow into a staging buffer (a call that blocks here names the driver).
    ReadbackCopy,
    /// One piece of a readback: the host write into the title's backing (a call that blocks here names the memfd mapping).
    ReadbackWrite,
    /// A demotion after its readback: the pages open again (`mprotect`).
    Unprotect,
    /// A demotion after its readback: off the books (`REG`, the published snapshot).
    Unlist,
    /// A demotion after its readback: the buffer handed to the retirement list.
    Retire,
}

struct Entry {
    id: u64,
    thread: String,
    what: &'static str,
    phase: Phase,
    start: u64,
    len: u64,
    since: Instant,
    /// Milliseconds already reported (the next report is one interval later).
    said_ms: u64,
}

/// One overdue entry, for the log.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Overdue {
    pub thread: String,
    pub what: &'static str,
    pub phase: Phase,
    pub start: u64,
    pub len: u64,
    pub ms: u64,
}

static BOOK: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static NEXT: AtomicU64 = AtomicU64::new(1);
static SLOW_WAITS: AtomicU64 = AtomicU64::new(0);
static LONGEST_MS: AtomicU64 = AtomicU64::new(0);
pub(super) static GATE_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// The mark of one operation: its phase is changed with [`Mark::phase`], and it leaves the book on drop.
pub(super) struct Mark(u64);

/// Opens a mark for `what` over `[start, start + len)`.
pub(super) fn enter(what: &'static str, phase: Phase, start: u64, len: u64) -> Mark {
    let id = NEXT.fetch_add(1, Relaxed);
    let thread = std::thread::current().name().unwrap_or("?").to_owned();
    BOOK.lock().push(Entry { id, thread, what, phase, start, len, since: Instant::now(), said_ms: 0 });
    Mark(id)
}

/// A copy of a mark's id, for the thread that does the work while another waits (`home.rs`).
#[derive(Clone, Copy)]
pub(super) struct MarkRef(u64);

impl MarkRef {
    /// The operation is now in `phase`.
    pub(super) fn phase(self, phase: Phase) {
        if let Some(e) = BOOK.lock().iter_mut().find(|e| e.id == self.0) {
            e.phase = phase;
            e.since = Instant::now();
            e.said_ms = 0;
        }
    }
}

impl Mark {
    pub(super) fn handle(&self) -> MarkRef {
        MarkRef(self.0)
    }

    /// The operation is now in `phase` (the clock restarts: a mark is slow in one phase, not in total).
    pub(super) fn phase(&self, phase: Phase) {
        if let Some(e) = BOOK.lock().iter_mut().find(|e| e.id == self.0) {
            e.phase = phase;
            e.since = Instant::now();
            e.said_ms = 0;
        }
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        let mut book = BOOK.lock();
        if let Some(i) = book.iter().position(|e| e.id == self.0) {
            let ms = book.swap_remove(i).since.elapsed().as_millis() as u64;
            LONGEST_MS.fetch_max(ms, Relaxed);
        }
    }
}

fn slow_ms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_SLOW_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000).max(50))
}

/// The entries open for at least `slow_ms` that have not been reported in the last `slow_ms`; marks them said.
fn overdue(book: &mut [Entry], now: Instant, slow_ms: u64) -> Vec<Overdue> {
    let mut out = Vec::new();
    for e in book {
        let ms = now.saturating_duration_since(e.since).as_millis() as u64;
        if ms >= slow_ms && ms >= e.said_ms + slow_ms {
            e.said_ms = ms;
            out.push(Overdue { thread: e.thread.clone(), what: e.what, phase: e.phase, start: e.start, len: e.len, ms });
        }
    }
    out
}

fn report() {
    let list = overdue(&mut BOOK.lock(), Instant::now(), slow_ms());
    let census_at = super::wchan::after_ms();
    for o in list {
        SLOW_WAITS.fetch_add(1, Relaxed);
        LONGEST_MS.fetch_max(o.ms, Relaxed);
        tracing::warn!(
            thread = o.thread,
            op = o.what,
            phase = ?o.phase,
            start = format_args!("{:#x}", o.start),
            len = o.len,
            ms = o.ms,
            "VICTORY_VRAM_SHADOW: a shadow operation is still waiting"
        );
        if census_at.is_some_and(|at| o.ms >= at) {
            super::wchan::census(&format!("{} {} {:?} {:#x} {} ms", o.thread, o.what, o.phase, o.start, o.ms));
        }
    }
}

/// `m`'s lock: a fault service thread (`service`) waits at most `limit` and gets `None` (the faulting access is
/// retried), any other thread waits for good.
pub(super) fn bounded_lock<T>(m: &Mutex<T>, service: bool, limit: Duration) -> Option<parking_lot::MutexGuard<'_, T>> {
    if service { m.try_lock_for(limit) } else { Some(m.lock()) }
}

/// Starts the watcher once.
pub(super) fn start_watcher() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("vram-shadow-watch".into()).spawn(|| loop {
            std::thread::sleep(Duration::from_millis(250));
            report();
        });
    });
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.slow_waits".into(), SLOW_WAITS.load(Relaxed)));
    out.push(("vram_shadow.longest_wait_ms".into(), LONGEST_MS.load(Relaxed)));
    out.push(("vram_shadow.open_marks".into(), BOOK.lock().len() as u64));
    out.push(("vram_shadow.gate_timeouts".into(), GATE_TIMEOUTS.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(since: Instant, said_ms: u64) -> Entry {
        Entry { id: 1, thread: "t".into(), what: "demote", phase: Phase::GateWait, start: 0x1000, len: 64, since, said_ms }
    }

    #[test]
    fn a_wait_is_reported_when_it_is_slow_and_again_each_interval() {
        let t0 = Instant::now();
        let mut book = vec![entry(t0, 0)];
        assert!(overdue(&mut book, t0 + Duration::from_millis(900), 1000).is_empty(), "fast waits are not reported");
        let first = overdue(&mut book, t0 + Duration::from_millis(1100), 1000);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].phase, first[0].ms, first[0].start), (Phase::GateWait, 1100, 0x1000));
        assert!(overdue(&mut book, t0 + Duration::from_millis(1500), 1000).is_empty(), "not again within the interval");
        assert_eq!(overdue(&mut book, t0 + Duration::from_millis(2200), 1000).len(), 1);
    }

    #[test]
    fn a_mark_leaves_the_book_on_drop_and_a_phase_change_restarts_its_clock() {
        let m = enter("create", Phase::Protect, 0x2000, 8);
        assert!(BOOK.lock().iter().any(|e| e.id == m.0 && e.phase == Phase::Protect));
        m.phase(Phase::GpuWait);
        assert!(BOOK.lock().iter().any(|e| e.id == m.0 && e.phase == Phase::GpuWait && e.said_ms == 0));
        let id = m.0;
        drop(m);
        assert!(!BOOK.lock().iter().any(|e| e.id == id));
    }
}

#[cfg(test)]
mod tests_lock {
    use super::*;

    #[test]
    fn a_service_thread_gives_up_on_a_held_gate_and_another_thread_waits_for_it() {
        let m = Mutex::new(0u8);
        let held = m.lock();
        let began = Instant::now();
        assert!(bounded_lock(&m, true, Duration::from_millis(30)).is_none());
        assert!(began.elapsed() >= Duration::from_millis(25) && began.elapsed() < Duration::from_secs(5));
        std::thread::scope(|s| {
            let waiter = s.spawn(|| bounded_lock(&m, false, Duration::from_millis(30)).is_some());
            std::thread::sleep(Duration::from_millis(100));
            drop(held);
            assert!(waiter.join().unwrap(), "a title thread has no limit: it got the gate once it was free");
        });
        assert!(bounded_lock(&m, true, Duration::from_millis(30)).is_some());
    }
}
