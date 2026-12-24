//! `VICTORY_VRAM_PUNCH=1` (off by default): give back the host pages a snapshot left behind.
//!
//! A CPU read of a VRAM pool view is served by copying the stretch from VRAM into the title's memfd
//! backing and leaving the view `PROT_READ` (`Chunk::snapshot`); once a second the tick puts the
//! view back to `PROT_NONE`. The host pages stay resident: the pool's bytes then live twice
//! (b15: 1,887 snapshots, 2.92 GB cumulative, only 630 re-armed). After the re-arm the GPU copy is
//! the only authoritative one again, so those pages can be punched out of the memfd (they read zero,
//! hold no page). The next read of a view faults and snapshots afresh.
//!
//! The hazard is a punch landing after somebody wrote the pages and before their bytes were used:
//!
//! * **A snapshot of an alias** (another view of the same backing bytes) running while the first
//!   view's snapshot is re-armed: its pages hold fresh bytes under a `PROT_READ` view. Every
//!   snapshot records its chunk range in the chunk's [`Ledger`] (under the chunk's gate) as
//!   `Readable`; the fault handler marks it `Noted` after the book recorded it (under the book's
//!   lock, which the tick also holds, so a `Noted` entry is always in the set the tick re-arms);
//!   the tick turns `Noted` into `Rearmed` after a successful re-arm. A punch takes only `Rearmed`
//!   ranges minus every range of an entry still `Readable` or `Noted` (an alias or a second snapshot).
//! * **A fault starting a snapshot between re-arm and punch**: the punch holds the chunk's gate, which
//!   snapshots, uploads and demotions take; it only *tries* (a gate held across a GPU wait is skipped
//!   until the next tick), so the tick never waits on it.
//! * **DirectStorage (or `write_virtual`) writing the backing** and not yet having told us
//!   (`on_backing_written` comes after the write): writers hold [`write_guard`] (a shared lock) from
//!   before their first host write to after that call; the punch needs the exclusive lock, tried, so
//!   it skips a tick instead of erasing bytes the upload has not read yet.
//! * **A demotion**: `retract` sets `dead` under the gate; the punch checks it under the same gate. Bytes
//!   punched before the demotion read back from VRAM into holes (`blocks_to_write` writes non-zero
//!   blocks, so the backing is complete after it).
//!
//! Not covered (off by default for this): a view of the same backing bytes the book does not protect
//! (an unprotected alias would read the stale host copy today and zeros after the punch: both wrong).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Relaxed, SeqCst}};

use parking_lot::{Mutex, RwLock, RwLockReadGuard};

const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Copied to the backing; the view is `PROT_READ` (not yet known to the book).
    Readable,
    /// The book knows the snapshot: the next tick re-arms it.
    Noted,
    /// The view is `PROT_NONE` again: the host pages are a stale copy.
    Rearmed,
}

#[derive(Default, Debug)]
pub(super) struct Ledger {
    entries: Vec<(u64, u64, State)>,
}

fn overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

impl Ledger {
    /// A snapshot of chunk bytes `off..off+len` wrote the backing and made its view readable.
    pub(super) fn snapshotted(&mut self, off: u64, len: u64) {
        self.entries.push((off, len, State::Readable));
    }

    /// The book recorded that snapshot (its view will be re-armed by the next tick).
    pub(super) fn noted(&mut self, off: u64, len: u64) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.0 == off && e.1 == len && e.2 == State::Readable) {
            e.2 = State::Noted;
        }
    }

    /// The tick re-armed every noted snapshot.
    pub(super) fn rearmed(&mut self) {
        for e in &mut self.entries {
            if e.2 == State::Noted {
                e.2 = State::Rearmed;
            }
        }
    }

    pub(super) fn has_rearmed(&self) -> bool {
        self.entries.iter().any(|e| e.2 == State::Rearmed)
    }

    /// Page-aligned chunk ranges that are safe to punch: re-armed, and covered by no snapshot whose
    /// view is still readable.
    pub(super) fn punchable(&self) -> Vec<(u64, u64)> {
        let mut live: Vec<(u64, u64)> = Vec::new();
        for &(off, len, state) in &self.entries {
            if state != State::Rearmed {
                live.push((off, len));
            }
        }
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut pieces: Vec<(u64, u64)> = Vec::new();
        let mut next: Vec<(u64, u64)> = Vec::new();
        for &(off, len, state) in &self.entries {
            if state != State::Rearmed {
                continue;
            }
            if live.is_empty() {
                // Inward to whole pages: a partial page may hold bytes of someone else.
                let (a, b) = (off.div_ceil(PAGE) * PAGE, (off + len) / PAGE * PAGE);
                if b > a {
                    out.push((a, b - a));
                }
                continue;
            }
            pieces.clear();
            pieces.push((off, off + len));
            for &(lo, n) in &live {
                if pieces.is_empty() {
                    break;
                }
                next.clear();
                for &(a, b) in &pieces {
                    if !overlap((a, b - a), (lo, n)) {
                        next.push((a, b));
                        continue;
                    }
                    if a < lo {
                        next.push((a, lo));
                    }
                    if b > lo + n {
                        next.push((lo + n, b));
                    }
                }
                std::mem::swap(&mut pieces, &mut next);
            }
            // Inward to whole pages: a partial page may hold bytes of someone else.
            for &(a, b) in &pieces {
                let (a, b) = (a.div_ceil(PAGE) * PAGE, b / PAGE * PAGE);
                if b > a {
                    out.push((a, b - a));
                }
            }
        }
        if out.len() <= 1 {
            return out;
        }
        out.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(out.len());
        for (a, n) in out {
            match merged.last_mut() {
                Some(l) if a <= l.0 + l.1 => l.1 = l.1.max(a + n - l.0),
                _ => merged.push((a, n)),
            }
        }
        merged
    }

    /// Every re-armed entry is dealt with (its punchable parts punched; the rest is covered by a
    /// readable entry that will be punched with its own re-arm).
    pub(super) fn punched(&mut self) {
        self.entries.retain(|e| e.2 != State::Rearmed);
    }
}

/// Held shared by every writer of title backing bytes from before its first write to after
/// `backing_written`; the punch takes it exclusively (tried).
pub(super) static WRITERS: RwLock<()> = RwLock::new(());

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_PUNCH").is_ok_and(|v| v == "1") && super::vram_lock::split())
}

/// Phase 3 opt-in host RAM deduplication for `VICTORY_VRAM_TILES=1` (`VICTORY_VRAM_TILES_PUNCH=1`).
pub(crate) fn tiles_punch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VRAM_TILES_PUNCH").is_ok_and(|v| v == "1")
            && victory_vulkan::sparse_window::tiles_requested()
    })
}

/// A writer of title backing bytes holds this across its writes and the `backing_written` call.
pub struct WriteGuard(#[allow(dead_code)] RwLockReadGuard<'static, ()>);

pub(crate) fn write_guard() -> Option<WriteGuard> {
    (enabled() || tiles_punch_enabled()).then(|| WriteGuard(WRITERS.read()))
}

pub(super) fn try_write_lock() -> Option<parking_lot::RwLockWriteGuard<'static, ()>> {
    WRITERS.try_write()
}

pub(super) static PUNCHED: AtomicU64 = AtomicU64::new(0);
pub(super) static PUNCH_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIP_WRITERS: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIP_GATE: AtomicU64 = AtomicU64::new(0);
pub(super) static FAILED: AtomicU64 = AtomicU64::new(0);

/// The punch step with its guards injected (tests drive every interleaving through it). `f` frees
/// chunk bytes `off..off+len` and answers whether it did.
pub(super) fn run(ledger: &Mutex<Ledger>, writers: &RwLock<()>, gate: &Mutex<()>, dead: &AtomicBool, f: &mut dyn FnMut(u64, u64) -> bool) -> u64 {
    let mut l = ledger.lock();
    if !l.has_rearmed() {
        return 0;
    }
    let Some(_w) = writers.try_write() else {
        SKIP_WRITERS.fetch_add(1, Relaxed);
        return 0;
    };
    let Some(_g) = gate.try_lock() else {
        SKIP_GATE.fetch_add(1, Relaxed);
        return 0;
    };
    if dead.load(SeqCst) {
        return 0;
    }
    let mut freed = 0;
    for (off, len) in l.punchable() {
        PUNCH_CALLS.fetch_add(1, Relaxed);
        if f(off, len) {
            freed += len;
        } else {
            FAILED.fetch_add(1, Relaxed);
        }
    }
    l.punched();
    PUNCHED.fetch_add(freed, Relaxed);
    freed
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, a) in [("punched_bytes", &PUNCHED), ("punch_calls", &PUNCH_CALLS), ("punch_skipped_writers", &SKIP_WRITERS), ("punch_skipped_gate", &SKIP_GATE), ("punch_failed", &FAILED)] {
        out.push((format!("vram.{n}"), a.load(Relaxed)));
    }
}

impl super::vram_host::Chunk {
    /// Tick: punch what the last re-arm freed (see the module docs). `key_start`: the chunk's backing offset.
    pub(super) fn punch_rearmed(&self, key_start: u64) {
        let fd = self.backing_fd();
        run(&self.punch, &WRITERS, &self.gate, &self.dead, &mut |off, len| super::os::punch(fd, key_start + off, len));
    }
}

#[cfg(test)]
#[path = "vram_punch_tests.rs"]
mod tests;
