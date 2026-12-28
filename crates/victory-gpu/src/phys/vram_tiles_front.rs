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
//!
//! `VICTORY_PROMOTE_FRONT_KEEP=1` (off): entries outlive a tile map epoch. Every remap of the title moves that epoch (w406:
//! ~430k in one load) and emptied the whole front of every thread, though the queue does not know the epoch and answers the
//! asks made again as before: 11.4M asks took the global lock for nothing. Only two things end an answer early
//! ([`answers_shortened`]), and only those forget entries then.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::time::Instant;

use victory_core::ab::live::{self, Live};

/// Set in the epochs of `VICTORY_PROMOTE_FRONT_KEEP`, so that no entry of one way is taken for one of the other.
const KEPT: u64 = 1 << 63;
/// How often the queue took back an answer it had given ([`answers_shortened`]).
static SHORTENED: AtomicU64 = AtomicU64::new(0);

/// The queue lifted the backoff of `n` ranges or refused `n` it was given back: what it said about them no longer holds.
/// Returns `n`. Called after the change, so an entry made of an older answer never carries the new epoch.
pub(super) fn answers_shortened(n: u64) -> u64 {
    if n != 0 {
        SHORTENED.fetch_add(1, Release);
    }
    n
}

#[cold]
fn init_keep(cell: &AtomicU8) -> bool {
    let v = std::env::var("VICTORY_PROMOTE_FRONT_KEEP").is_ok_and(|v| matches!(v.trim(), "1" | "on"));
    cell.store(if v { 2 } else { 1 }, Relaxed);
    v
}

/// The epoch under which entries are kept and asked for. Read before the queue is asked.
#[inline]
pub(super) fn epoch() -> u64 {
    static ON: AtomicU8 = AtomicU8::new(0);
    let keep = live::get(Live::PromoteFrontKeep).unwrap_or_else(|| {
        crate::list::table_stamp_v2::enabled()
            || match ON.load(Relaxed) {
                2 => true,
                1 => false,
                _ => init_keep(&ON),
            }
    });
    if keep { KEPT | SHORTENED.load(Acquire) } else { super::super::fast::skip_epoch() }
}

const RING: usize = 64;
const SETS_LOG2: u32 = 12;
const SETS: usize = 1 << SETS_LOG2;
const WAYS: usize = 2;

/// Safety margin for `CLOCK_MONOTONIC_COARSE` lagging behind `CLOCK_MONOTONIC` (covers even `HZ=100`
/// 10 ms ticks). When `coarse_elapsed + 1 + COARSE_MARGIN_NS < held`, exact `Instant::now()` is
/// guaranteed to still be strictly before `held`.
#[cfg(target_os = "linux")]
const COARSE_MARGIN_NS: u64 = 16_000_000;

/// `until` is nanoseconds since the first clock reading of the process, plus one (0: empty).
#[derive(Clone, Copy, Default)]
struct Entry {
    lo: u64,
    hi: u64,
    epoch: u64,
    until: u64,
}

static BASE_INSTANT: OnceLock<Instant> = OnceLock::new();
static BASE_COARSE_NS: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
#[inline]
fn raw_coarse_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer; `CLOCK_MONOTONIC_COARSE` exists on every Linux.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_COARSE, &mut ts) } == 0 {
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    } else {
        0
    }
}

#[cold]
fn init_base() -> Instant {
    // Read coarse before exact so `coarse_elapsed <= exact_elapsed` never drifts past the margin.
    #[cfg(target_os = "linux")]
    let coarse = raw_coarse_ns();
    let instant = Instant::now();
    #[cfg(target_os = "linux")]
    if coarse != 0 {
        BASE_COARSE_NS.store(coarse, Relaxed);
    }
    instant
}

/// `at` as the `until` of an entry.
#[inline]
pub(super) fn ns(at: Instant) -> u64 {
    let base = *BASE_INSTANT.get_or_init(init_base);
    at.saturating_duration_since(base).as_nanos() as u64 + 1
}

/// Fast check: returns `true` only when the current monotonic time is definitely strictly before
/// `held` (avoids full `CLOCK_MONOTONIC` / `Instant::now()` on Linux hits via vDSO
/// `CLOCK_MONOTONIC_COARSE`). Returns `false` when close to expiry or uninitialized so the caller
/// falls back to exact `Instant::now()`.
#[inline]
pub(super) fn definitely_before(held: u64) -> bool {
    #[cfg(target_os = "linux")]
    {
        let base = BASE_COARSE_NS.load(Relaxed);
        if base == 0 {
            return false;
        }
        let now = raw_coarse_ns();
        if now == 0 {
            return false;
        }
        let conservative = now.saturating_sub(base).saturating_add(COARSE_MARGIN_NS + 1);
        conservative < held
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = held;
        false
    }
}

pub(super) struct Front {
    ring: [Entry; RING],
    next: usize,
    ring_len: usize,
    ring_epoch: u64,
    /// Allocated on the first request that is remembered (`None` while the table is off).
    /// Each set is 2 entries (64 bytes = 1 cache line).
    table: Option<Box<[[Entry; WAYS]]>>,
}

impl Front {
    pub(super) const fn new() -> Self {
        Front {
            ring: [Entry { lo: 0, hi: 0, epoch: 0, until: 0 }; RING],
            next: 0,
            ring_len: 0,
            ring_epoch: 0,
            table: None,
        }
    }

    #[inline]
    fn slot(lo: u64) -> usize {
        ((lo >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - SETS_LOG2)) as usize
    }

    /// The latest `until` of an entry that holds `lo..hi` under `epoch` (0: none does).
    #[inline]
    pub(super) fn until(&self, lo: u64, hi: u64, epoch: u64) -> u64 {
        let mut best = 0u64;
        if let Some(t) = &self.table {
            let set = &t[Self::slot(lo)];
            if set[0].epoch == epoch && lo >= set[0].lo && hi <= set[0].hi && set[0].until > best {
                best = set[0].until;
            }
            if set[1].epoch == epoch && lo >= set[1].lo && hi <= set[1].hi && set[1].until > best {
                best = set[1].until;
            }
            if best != 0 {
                return best;
            }
        }
        if self.ring_epoch != epoch {
            return 0;
        }
        for e in &self.ring[..self.ring_len] {
            if e.epoch == epoch && lo >= e.lo && hi <= e.hi && e.until > best {
                best = e.until;
            }
        }
        best
    }

    /// These bytes were asked for and nothing asks again before `until` (an [`ns`] value).
    pub(super) fn remember(&mut self, lo: u64, hi: u64, epoch: u64, until: u64, table: bool) {
        if until == 0 {
            return;
        }
        let e = Entry { lo, hi, epoch, until };
        if self.ring_epoch != epoch {
            self.ring_epoch = epoch;
            self.next = 0;
            self.ring_len = 0;
        }
        let idx = self.next % RING;
        self.ring[idx] = e;
        self.next = self.next.wrapping_add(1);
        if self.ring_len < RING {
            self.ring_len += 1;
        }
        if table {
            let t = self
                .table
                .get_or_insert_with(|| vec![[Entry::default(); WAYS]; SETS].into_boxed_slice());
            let set = &mut t[Self::slot(lo)];
            for s in set.iter_mut() {
                if s.until == 0 || s.epoch != epoch {
                    *s = e;
                    return;
                }
                if lo <= s.lo && hi >= s.hi && (until >= s.until || (lo == s.lo && hi == s.hi)) {
                    *s = e;
                    return;
                }
                if s.lo <= lo && s.hi >= hi && s.until >= until {
                    return;
                }
            }
            if set[0].until <= set[1].until {
                set[0] = e;
            } else {
                set[1] = e;
            }
        }
    }
}

#[cold]
fn init_table_enabled(cell: &AtomicU8) -> bool {
    let v = std::env::var("VICTORY_PROMOTE_FRONT").map_or(true, |v| v.trim() != "0");
    cell.store(if v { 2 } else { 1 }, Relaxed);
    v
}

/// Whether the table is on (`VICTORY_PROMOTE_FRONT`).
#[inline]
pub(super) fn table_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_table_enabled(&ON),
    }
}

#[cfg(test)]
#[path = "vram_tiles_front_tests.rs"]
mod tests;
