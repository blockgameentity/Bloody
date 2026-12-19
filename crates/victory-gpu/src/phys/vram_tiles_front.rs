//! What a thread remembers of its own promotion requests (`VICTORY_PROMOTE_FRONT`: unset = on, `=0` the 64-entry ring
//! alone, as before).
//!
//! `Queue::push_quiet` says, with every answer, until when asking again for the same bytes is pointless (`quiet`:
//! `RETRY_AFTER` and more), and a thread keeps those answers so that it skips the queue lock until then. w142
//! (0-plain, five stamping threads): 13.0M requests were such skips (`requests_ring_hit`), 1.85M still took the
//! global queue lock only to find everything queued or cooling down (`requests_covered`), and 7.1k added anything.
//! The skips were a FIFO of 64 entries scanned in full, so a thread that cycles over more than 64 pages (a ring of
//! per-draw constant buffers is hundreds of 64 KiB pages) never hit: every request of the cycle took the lock. The
//! skips also were one shared atomic add each, a line five threads wrote 13M times.
//!
//! Now a direct-mapped table of 4096 entries keyed by the request's first page is asked first (the ring behind it, for a
//! request inside an earlier, larger one), nothing reads the clock unless an entry holds the request, and the hits are
//! counted per thread and added to the shared row every 256. An entry means exactly what a ring entry did (these
//! bytes were queued, in flight or cooling at the time and nothing asks again before `until`; a tile map epoch
//! change forgets them), so a skip never changes the queue: `tests::skipped_requests_leave_the_queue_as_the_asks_would`.

use std::sync::OnceLock;
use std::time::Instant;

const RING: usize = 64;
const TABLE_LOG2: u32 = 12;

/// `until` is nanoseconds since the first clock reading of the process, plus one (0: empty).
#[derive(Clone, Copy, Default)]
struct Entry {
    lo: u64,
    hi: u64,
    epoch: u64,
    until: u64,
}

/// `at` as the `until` of an entry.
pub(super) fn ns(at: Instant) -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    at.saturating_duration_since(*BASE.get_or_init(Instant::now)).as_nanos() as u64 + 1
}

pub(super) struct Front {
    ring: [Entry; RING],
    next: usize,
    /// Allocated on the first request that is remembered (`None` while the table is off).
    table: Option<Box<[Entry]>>,
}

impl Front {
    pub(super) const fn new() -> Self {
        Front { ring: [Entry { lo: 0, hi: 0, epoch: 0, until: 0 }; RING], next: 0, table: None }
    }

    fn slot(lo: u64) -> usize {
        ((lo >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - TABLE_LOG2)) as usize
    }

    /// The latest `until` of an entry that holds `lo..hi` under `epoch` (0: none does).
    pub(super) fn until(&self, lo: u64, hi: u64, epoch: u64) -> u64 {
        let holds = |e: &Entry| e.until != 0 && e.epoch == epoch && lo >= e.lo && hi <= e.hi;
        if let Some(t) = &self.table {
            let e = &t[Self::slot(lo)];
            if holds(e) {
                return e.until;
            }
        }
        self.ring.iter().filter(|e| holds(e)).map(|e| e.until).max().unwrap_or(0)
    }

    /// These bytes were asked for and nothing asks again before `until` (an [`ns`] value).
    pub(super) fn remember(&mut self, lo: u64, hi: u64, epoch: u64, until: u64, table: bool) {
        let e = Entry { lo, hi, epoch, until };
        let idx = self.next % RING;
        self.ring[idx] = e;
        self.next = self.next.wrapping_add(1);
        if table {
            self.table.get_or_insert_with(|| vec![Entry::default(); 1 << TABLE_LOG2].into_boxed_slice())[Self::slot(lo)] = e;
        }
    }
}

/// Whether the table is on (`VICTORY_PROMOTE_FRONT`).
pub(super) fn table_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PROMOTE_FRONT").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
#[path = "vram_tiles_front_tests.rs"]
mod tests;
