//! Promotion off the title's threads (`VICTORY_VRAM_TILES_ASYNC`, on with tiles; `=0` = the old
//! synchronous promotion inside the stamp / import that asked).
//!
//! A stamp or import of an address no tile serves yet is answered from host memory at once, and
//! the address is queued for the `vram-promote` worker, which promotes it (`batch::ensure_span`:
//! uploads, binds, a fence wait). When a drained batch promoted anything, its ranges are retired
//! once (`heap_roots::on_imports_retired`), so the descriptors stamped from host memory are stamped
//! again and pick up the tiles.
//!
//! Why: w38-tiles3 recorded the world's first frame for 30 s (frame 8,880, no present, title
//! watchdog at `+0x23cf683`): every buffer that frame touched for the first time promoted its
//! 8 MiB window on the recording thread, one upload and fence wait at a time.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

/// Queued ranges kept at most (beyond that a new disjoint range is dropped, and a later stamp asks
/// again; a range joining a queued one is still taken).
const QUEUE_MOST: usize = 8192;
/// Bytes processed this recently are not asked again (they were promoted, or cannot be yet:
/// w38-tiles5 never asked twice and its worker sat idle).
const RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(2);
/// Processed ranges remembered at most (older ones are forgotten first, by a sweep).
const DONE_MOST: usize = 1 << 16;

/// What is asked for, in the `GRANULE` pages `ensure_span` would walk. Coverage is by bytes, not
/// by 8 MiB start window, so a longer or shifted request keeps its new pages. Touching ranges are
/// joined (w38-tiles4 queued one request per 64 KiB page and dropped 310k on a full queue).
#[derive(Default)]
struct Queue {
    /// `start -> end` waiting for the worker: disjoint and never touching.
    pending: BTreeMap<u64, u64>,
    /// `start -> (end, processed at)` taken by the worker, disjoint; `None` = in flight.
    held: BTreeMap<u64, (u64, Option<Instant>)>,
}

/// What one request did to the queue.
#[derive(Debug, Default, PartialEq)]
struct Asked {
    added: bool,
    dropped: bool,
}

/// The pages of `[address, address + span)`, capped and rounded as `ensure_span` does it.
fn pages(address: u64, span: u64) -> (u64, u64) {
    let end = address.saturating_add(span.clamp(1, super::MAX_ENSURE_SPAN));
    let mask = !(super::GRANULE - 1);
    (
        address & mask,
        end.saturating_add(super::GRANULE - 1) & mask,
    )
}

/// Whether a held range still answers for its bytes: in flight, or processed within `RETRY_AFTER`.
fn live(processed: Option<Instant>, now: Instant) -> bool {
    processed.is_none_or(|t| now.saturating_duration_since(t) < RETRY_AFTER)
}

impl Queue {
    /// Queues the pages of the request that are not queued, in flight or cooling down.
    fn push(&mut self, address: u64, span: u64, now: Instant) -> Asked {
        let (mut at, end) = pages(address, span);
        let mut asked = Asked::default();
        while at < end {
            if let Some((_, &(held_end, t))) = self.held.range(..=at).next_back()
                && held_end > at
                && live(t, now)
            {
                at = held_end;
                continue;
            }
            let next = self
                .held
                .range(at + 1..end)
                .find(|(_, v)| live(v.1, now))
                .map_or(end, |(&start, _)| start);
            match self.join(at, next) {
                Some(added) => asked.added |= added,
                None => asked.dropped = true,
            }
            at = next;
        }
        asked
    }

    /// Adds `[lo, hi)` to `pending`, joining ranges it overlaps or touches (never across a gap).
    /// `Some(false)`: queued already. `None`: the queue is full and nothing joins it.
    fn join(&mut self, mut lo: u64, mut hi: u64) -> Option<bool> {
        if self
            .pending
            .range(..=lo)
            .next_back()
            .is_some_and(|(_, &end)| end >= hi)
        {
            return Some(false);
        }
        let joined: Vec<u64> = self
            .pending
            .range(..=hi)
            .rev()
            .take_while(|&(_, &end)| end >= lo)
            .map(|(&start, _)| start)
            .collect();
        if joined.is_empty() && self.pending.len() >= QUEUE_MOST {
            return None;
        }
        for start in joined {
            if let Some(end) = self.pending.remove(&start) {
                lo = lo.min(start);
                hi = hi.max(end);
            }
        }
        self.pending.insert(lo, hi);
        Some(true)
    }

    /// Moves everything pending in flight: `(address, span)` in address order, each no longer than
    /// one `ensure_span` walks.
    fn take(&mut self) -> Vec<(u64, u64)> {
        let mut batch = Vec::new();
        for (lo, hi) in std::mem::take(&mut self.pending) {
            self.forget(lo, hi);
            self.held.insert(lo, (hi, None));
            let mut at = lo;
            while at < hi {
                let len = (hi - at).min(super::MAX_ENSURE_SPAN);
                batch.push((at, len));
                at += len;
            }
        }
        batch
    }

    /// Cuts `[lo, hi)` (expired ranges at most) out of `held`.
    fn forget(&mut self, lo: u64, hi: u64) {
        let cut: Vec<_> = self
            .held
            .range(..hi)
            .rev()
            .take_while(|(_, v)| v.0 > lo)
            .map(|(&start, &v)| (start, v))
            .collect();
        for (start, (end, t)) in cut {
            self.held.remove(&start);
            if start < lo {
                self.held.insert(start, (lo, t));
            }
            if end > hi {
                self.held.insert(hi, (end, t));
            }
        }
    }

    /// Starts the cooldown of a processed batch.
    fn finish(&mut self, batch: &[(u64, u64)], now: Instant) {
        for &(address, _) in batch {
            if let Some(v) = self.held.get_mut(&address) {
                v.1 = Some(now);
            }
        }
        if self.held.len() >= DONE_MOST {
            self.held.retain(|_, v| live(v.1, now));
        }
    }
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
static STARTED: OnceLock<()> = OnceLock::new();
pub(super) static REQUESTED: AtomicU64 = AtomicU64::new(0);
pub(super) static DROPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static RETIRES: AtomicU64 = AtomicU64::new(0);

const RECENT_SLOTS: usize = 64;

#[derive(Clone, Copy, Default)]
struct RecentEntry {
    lo: u64,
    hi: u64,
    epoch: u64,
    at: Option<Instant>,
}

struct RecentRing {
    entries: [RecentEntry; RECENT_SLOTS],
    next: usize,
}

impl RecentRing {
    const fn new() -> Self {
        Self {
            entries: [RecentEntry { lo: 0, hi: 0, epoch: 0, at: None }; RECENT_SLOTS],
            next: 0,
        }
    }
}

thread_local! {
    static RECENT: std::cell::RefCell<RecentRing> = const { std::cell::RefCell::new(RecentRing::new()) };
}

/// Whether promotion is asynchronous (default on; `VICTORY_VRAM_TILES_ASYNC=0` = synchronous).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_ASYNC").map_or(true, |v| v != "0"))
}

/// Queues `[address, address + span)` for promotion; never waits.
pub(super) fn request(address: u64, span: u64) {
    let (lo, hi) = pages(address, span);
    let epoch = super::fast::skip_epoch();
    let now = Instant::now();
    let hit = RECENT.with(|r| {
        let r = r.borrow();
        r.entries.iter().any(|e| {
            e.epoch == epoch
                && lo >= e.lo
                && hi <= e.hi
                && e.at.is_some_and(|t| now.saturating_duration_since(t) < RETRY_AFTER)
        })
    });
    if hit {
        return;
    }
    let asked = QUEUE
        .lock()
        .get_or_insert_with(Queue::default)
        .push(address, span, now);
    if asked.dropped {
        DROPPED.fetch_add(1, Relaxed);
    }
    // Remember even already-queued/cooling ranges so this thread skips QUEUE.lock() until RETRY_AFTER.
    if !asked.dropped {
        RECENT.with(|r| {
            let mut r = r.borrow_mut();
            let idx = r.next % RECENT_SLOTS;
            r.entries[idx] = RecentEntry { lo, hi, epoch, at: Some(now) };
            r.next = r.next.wrapping_add(1);
        });
    }
    if !asked.added {
        return;
    }
    REQUESTED.fetch_add(1, Relaxed);
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("vram-promote".into())
            .spawn(worker);
    });
    WAKE.notify_one();
}

fn worker() {
    loop {
        let batch: Vec<(u64, u64)> = {
            let mut q = QUEUE.lock();
            while q.as_ref().is_none_or(|q| q.pending.is_empty()) {
                WAKE.wait(&mut q);
            }
            q.as_mut().map(Queue::take).unwrap_or_default()
        };
        let mut promoted = Vec::new();
        for &(address, span) in &batch {
            let before = super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed);
            super::batch::ensure_span(address, span);
            if super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed) != before {
                promoted.push((address, address.saturating_add(span)));
            }
        }
        QUEUE
            .lock()
            .get_or_insert_with(Queue::default)
            .finish(&batch, Instant::now());
        if !promoted.is_empty() {
            RETIRES.fetch_add(1, Relaxed);
            crate::list::heap_roots::on_imports_retired(&promoted);
        }
    }
}

#[cfg(test)]
#[path = "vram_tiles_async_tests.rs"]
mod tests;
