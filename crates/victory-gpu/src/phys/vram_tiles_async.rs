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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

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
    /// `start -> (end, processed at)` taken by the worker, disjoint; `None` = in flight. A range
    /// that promoted nothing again carries a `processed at` in the future (`backoff`), so
    /// `live` keeps it quiet for longer than `RETRY_AFTER`.
    held: BTreeMap<u64, (u64, Option<Instant>)>,
    /// `start -> (end, strikes)`: ranges whose last walks promoted nothing, disjoint; strikes =
    /// consecutive fruitless walks (see `backoff`).
    strikes: BTreeMap<u64, (u64, u8)>,
}

/// Where a page stands in the promotion queue (`Queue::state_at`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AskState {
    /// Waiting for the worker: the promotion rate.
    Pending,
    /// The worker is walking it now.
    InFlight,
    /// Walked lately (fruitless, or promoted and not a tile now) and quiet until its retry.
    Quiet,
    /// Not queued: never asked, the ask expired, or a negative cache answered the stamp.
    Unasked,
}

/// The queue state of the page at `at`.
pub(crate) fn ask_state(at: u64) -> AskState {
    let now = Instant::now();
    QUEUE.lock().as_ref().map_or(AskState::Unasked, |q| q.state_at(at, now))
}

/// What one request did to the queue.
#[derive(Debug, Default, PartialEq)]
struct Asked {
    added: bool,
    dropped: bool,
}

/// The pages of `[address, address + span)`, capped and rounded as `ensure_span` does it.
#[inline]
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
        self.push_quiet(address, span, now).0
    }

    /// [`Self::push`], and until when asking again for these bytes is pointless: the earliest end
    /// of the cooldowns that answered for them (`now + RETRY_AFTER` for anything queued or in
    /// flight). A caller that skips the queue lock until then loses nothing.
    fn push_quiet(&mut self, address: u64, span: u64, now: Instant) -> (Asked, Instant) {
        let (mut at, end) = pages(address, span);
        let mut asked = Asked::default();
        let base = now + RETRY_AFTER;
        let mut quiet: Option<Instant> = None;
        let mut note = |t: Instant| quiet = Some(quiet.map_or(t, |q| q.min(t)));
        while at < end {
            if let Some((_, &(held_end, t))) = self.held.range(..=at).next_back()
                && held_end > at
                && live(t, now)
            {
                note(t.map_or(base, |t| t + RETRY_AFTER));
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
            note(base);
            at = next;
        }
        (asked, quiet.unwrap_or(base))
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
        let joined: smallvec::SmallVec<[u64; 8]> = self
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
            let mut at = lo;
            while at < hi {
                let len = (hi - at).min(super::MAX_ENSURE_SPAN);
                // One held entry per piece: `finish` keys on the piece's start (a queued range of
                // several pieces used to leave its later pieces in flight for good).
                self.held.insert(at, (at + len, None));
                batch.push((at, len));
                at += len;
            }
        }
        batch
    }

    /// [`Self::take`] for hot-first promotion (`vram_tiles_hot`): the pending ranges cut at promote-window
    /// boundaries go to `pick`, which returns `(taken, kept)` pieces; `taken` (in the order `pick` chose)
    /// is moved in flight, `kept` stays pending, touching pieces joined again.
    fn take_with(&mut self, pick: impl FnOnce(Vec<(u64, u64)>) -> (Vec<(u64, u64)>, Vec<(u64, u64)>)) -> Vec<(u64, u64)> {
        self.take_cut(super::hot::windows, pick)
    }

    /// [`Self::take_with`] with the cut of a pending range into pieces given (tests: a fixed cut, not the configured one).
    fn take_cut(
        &mut self,
        cut: impl Fn(u64, u64) -> Vec<(u64, u64)>,
        pick: impl FnOnce(Vec<(u64, u64)>) -> (Vec<(u64, u64)>, Vec<(u64, u64)>),
    ) -> Vec<(u64, u64)> {
        let pieces: Vec<(u64, u64)> = std::mem::take(&mut self.pending).into_iter().flat_map(|(lo, hi)| cut(lo, hi)).collect();
        let (take, mut keep) = pick(pieces);
        keep.sort_unstable();
        for (lo, hi) in keep {
            match self.pending.iter_mut().next_back() {
                Some((_, end)) if *end >= lo => *end = (*end).max(hi),
                _ => {
                    self.pending.insert(lo, hi);
                }
            }
        }
        let mut batch = Vec::with_capacity(take.len());
        for (lo, hi) in take {
            self.forget(lo, hi);
            self.held.insert(lo, (hi, None));
            batch.push((lo, hi - lo));
        }
        batch
    }

    /// Moves the parts of the pending ranges that `choose` answers in flight, in its order; the rest stays pending as it is.
    fn take_chosen(&mut self, choose: impl FnOnce(&BTreeMap<u64, u64>) -> Vec<super::hot::Piece>) -> Vec<super::hot::Piece> {
        let mut chosen = choose(&self.pending);
        chosen.retain(|p| {
            let Some((&start, &end)) = self.pending.range(..=p.lo).next_back().filter(|&(_, &end)| end >= p.hi) else {
                debug_assert!(false, "{p:x?} is no part of a pending range");
                return false;
            };
            self.pending.remove(&start);
            if start < p.lo {
                self.pending.insert(start, p.lo);
            }
            if end > p.hi {
                self.pending.insert(p.hi, end);
            }
            self.forget(p.lo, p.hi);
            self.held.insert(p.lo, (p.hi, None));
            true
        });
        chosen
    }

    /// Puts ranges a drain took and did not walk back into the queue. Returns how many a full queue refused.
    fn give_back(&mut self, batch: &[(u64, u64)]) -> u64 {
        let mut refused = 0;
        for &(address, span) in batch {
            let hi = address.saturating_add(span);
            self.forget(address, hi);
            refused += u64::from(self.join(address, hi).is_none());
        }
        refused
    }

    /// Where the page at `at` stands in the queue (what the placement census says about a view that is
    /// not promoted yet): waiting for the worker, being walked, answered lately, or never asked.
    fn state_at(&self, at: u64, now: Instant) -> AskState {
        if self.pending.range(..=at).next_back().is_some_and(|(_, &end)| end > at) {
            return AskState::Pending;
        }
        match self.held.range(..=at).next_back() {
            Some((_, &(end, t))) if end > at => match t {
                None => AskState::InFlight,
                Some(t) if live(Some(t), now) => AskState::Quiet,
                Some(_) => AskState::Unasked,
            },
            _ => AskState::Unasked,
        }
    }

    /// Cuts `[lo, hi)` (expired ranges at most) out of `held`.
    fn forget(&mut self, lo: u64, hi: u64) {
        let cut: smallvec::SmallVec<[(u64, (u64, Option<Instant>)); 8]> = self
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
        self.finish_with(batch, &[], now, Duration::ZERO);
    }

    /// [`Self::finish`], with `fruitless[i]` = the walk of `batch[i]` promoted nothing (a missing
    /// entry counts as fruitful). A fruitless piece waits `RETRY_AFTER << strikes` before it is
    /// asked again (`cap` at most), the strikes being its consecutive fruitless walks; a fruitful
    /// one starts over at `RETRY_AFTER`. `cap == 0` = no backoff.
    fn finish_with(&mut self, batch: &[(u64, u64)], fruitless: &[bool], now: Instant, cap: Duration) {
        for (i, &(address, span)) in batch.iter().enumerate() {
            let mut at = now;
            if cap > RETRY_AFTER {
                let hi = address.saturating_add(span);
                let strikes = if fruitless.get(i).copied().unwrap_or(false) {
                    self.strikes_in(address, hi).saturating_add(1)
                } else {
                    0
                };
                self.set_strikes(address, hi, strikes);
                at += backoff(strikes, cap).saturating_sub(RETRY_AFTER);
            }
            if let Some(v) = self.held.get_mut(&address) {
                v.1 = Some(at);
            }
        }
        if self.held.len() >= DONE_MOST {
            self.held.retain(|_, v| live(v.1, now));
        }
        if self.strikes.len() >= DONE_MOST {
            self.strikes.clear();
        }
    }

    /// A cooldown or a hold ended: the pages that made a walk fruitless may be free now, and the backoff would keep them quiet for up to
    /// its cap (8 s). Pulls every range quiet for longer than [`RETRY_AFTER`] from now back to that. The strikes stay, so a range that is
    /// still fruitless backs off as before. Returns how many.
    fn lift_backoff(&mut self, now: Instant) -> u64 {
        let mut lifted = 0;
        for (_, at) in self.held.values_mut() {
            if at.is_some_and(|t| t > now) {
                *at = Some(now);
                lifted += 1;
            }
        }
        lifted
    }

    /// The most consecutive fruitless walks any range overlapping `[lo, hi)` has.
    fn strikes_in(&self, lo: u64, hi: u64) -> u8 {
        let hit = self.strikes.range(..hi).rev().take_while(|(_, v)| v.0 > lo);
        hit.map(|(_, v)| v.1).max().unwrap_or(0)
    }

    /// Records `strikes` for `[lo, hi)` (0 forgets it), cutting what it overlaps.
    fn set_strikes(&mut self, lo: u64, hi: u64, strikes: u8) {
        let cut: smallvec::SmallVec<[(u64, (u64, u8)); 8]> = self
            .strikes
            .range(..hi)
            .rev()
            .take_while(|(_, v)| v.0 > lo)
            .map(|(&start, &v)| (start, v))
            .collect();
        for (start, (end, s)) in cut {
            self.strikes.remove(&start);
            if start < lo {
                self.strikes.insert(start, (lo, s));
            }
            if end > hi {
                self.strikes.insert(hi, (end, s));
            }
        }
        if strikes > 0 {
            self.strikes.insert(lo, (hi, strikes));
        }
    }
}

/// How long a range that promoted nothing `strikes` times in a row stays quiet: `RETRY_AFTER`,
/// doubling per further strike, up to `cap`.
fn backoff(strikes: u8, cap: Duration) -> Duration {
    let shift = u32::from(strikes.saturating_sub(1)).min(16);
    (RETRY_AFTER * (1u32 << shift)).min(cap.max(RETRY_AFTER))
}

#[cold]
fn init_backoff_cap(cell: &AtomicU64) -> Duration {
    let secs = if std::env::var("VICTORY_VRAM_PROMOTE_BACKOFF").is_ok_and(|v| v.trim() == "0") {
        0
    } else {
        std::env::var("VICTORY_VRAM_PROMOTE_BACKOFF_MAX_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(8)
            .max(2)
            .min(u64::MAX - 1)
    };
    cell.store(secs, Relaxed);
    Duration::from_secs(secs)
}

/// Longest quiet time of a range that promotes nothing (`VICTORY_VRAM_PROMOTE_BACKOFF_MAX_S`, default
/// 8; `VICTORY_VRAM_PROMOTE_BACKOFF=0` = `RETRY_AFTER` always, as before). Asking again is a full
/// walk of the range: w92 queued 7,030 ranges and only 69 drains promoted anything.
#[inline]
fn backoff_cap() -> Duration {
    static CAP_SECS: AtomicU64 = AtomicU64::new(u64::MAX);
    match CAP_SECS.load(Relaxed) {
        u64::MAX => init_backoff_cap(&CAP_SECS),
        secs => Duration::from_secs(secs),
    }
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

/// `VICTORY_PROMOTE_COOLED` (default on, `=0` = a backoff runs its time whatever cooled).
fn cooled_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PROMOTE_COOLED").map_or(true, |v| v.trim() != "0"))
}

/// The tick found a cooldown or a hold over ([`Queue::lift_backoff`]). Every promotion still passes the books' own checks.
pub(super) fn cooled() {
    if !cooled_enabled() || !super::smooth::should_lift_backoff() {
        return;
    }
    let lifted = QUEUE.lock().as_mut().map_or(0, |q| q.lift_backoff(Instant::now()));
    stats::LIFTED.fetch_add(front::answers_shortened(lifted), Relaxed);
}
static WAKE: Condvar = Condvar::new();
static STARTED_FAST: AtomicBool = AtomicBool::new(false);
pub(super) static REQUESTED: AtomicU64 = AtomicU64::new(0);
pub(super) static DROPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static RETIRES: AtomicU64 = AtomicU64::new(0);

#[cold]
fn ensure_started() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("vram-promote".into())
            .spawn(worker);
    });
    STARTED_FAST.store(true, Relaxed);
}

thread_local! {
    static RECENT: std::cell::RefCell<front::Front> = const { std::cell::RefCell::new(front::Front::new()) };
    /// Ring skips of this thread not yet added to the shared row (`stats::RING_HITS`).
    static HITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Counts one skipped request, added to the shared row every 256 (it was one atomic add each, on a line every stamping
/// thread writes).
#[inline]
fn ring_hit() {
    let n = HITS.get() + 1;
    if n < 256 {
        HITS.set(n);
    } else {
        HITS.set(0);
        stats::RING_HITS.add(u64::from(n));
    }
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let v = std::env::var("VICTORY_VRAM_TILES_ASYNC").map_or(true, |v| v != "0");
    cell.store(if v { 2 } else { 1 }, Relaxed);
    v
}

/// Whether promotion is asynchronous (default on; `VICTORY_VRAM_TILES_ASYNC=0` = synchronous).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Current epoch for the per-thread promote-request front table.
#[inline]
pub(super) fn front_epoch() -> u64 {
    front::epoch()
}

/// Queues `[address, address + span)` for promotion; never waits.
pub(super) fn request(address: u64, span: u64) {
    let (lo, hi) = pages(address, span);
    let epoch = front::epoch();
    let held = RECENT.with(|r| r.borrow().until(lo, hi, epoch));
    if held != 0 && front::definitely_before(held) {
        ring_hit();
        return;
    }
    let now = Instant::now();
    if held != 0 && front::ns(now) < held {
        ring_hit();
        return;
    }
    let (asked, quiet) = QUEUE
        .lock()
        .get_or_insert_with(Queue::default)
        .push_quiet(address, span, now);
    if asked.dropped {
        DROPPED.fetch_add(1, Relaxed);
    }
    // Remember even already-queued/cooling ranges so this thread skips QUEUE.lock() until `quiet`.
    if !asked.dropped {
        let table = front::table_enabled();
        RECENT.with(|r| r.borrow_mut().remember(lo, hi, epoch, front::ns(quiet), table));
    }
    if !asked.added {
        stats::COVERED.add(1);
        return;
    }
    REQUESTED.fetch_add(1, Relaxed);
    if !STARTED_FAST.load(Relaxed) {
        ensure_started();
    }
    WAKE.notify_one();
}

fn worker() {
    super::kw::mark_worker();
    super::pipe::enable_on_this_thread();
    if super::phase::fence_poll() {
        victory_vulkan::sparse_window::slabs::relax_fence_wait(true);
    }
    loop {
        // Which pieces of the batch are hot (`hot::order`; empty without it).
        let mut heat = Vec::new();
        let ordered = !super::hot::enabled() && super::hot::order::enabled();
        let batch: Vec<(u64, u64)> = {
            let mut q = QUEUE.lock();
            while q.as_ref().is_none_or(|q| q.pending.is_empty()) {
                WAKE.wait(&mut q);
            }
            if super::hot::enabled() {
                q.as_mut().map(|q| q.take_with(super::hot::pick)).unwrap_or_default()
            } else if ordered {
                let taken = q.as_mut().map(|q| q.take_chosen(super::hot::order::pick)).unwrap_or_default();
                heat.extend(taken.iter().map(|p| p.heat > 0));
                taken.iter().map(|p| (p.lo, p.hi - p.lo)).collect()
            } else {
                q.as_mut().map(Queue::take).unwrap_or_default()
            }
        };
        if batch.is_empty() {
            // Only cold pieces the meter holds back are pending: wait for tokens, do not spin.
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        super::texhyg::apply_pending();
        super::hot::quarantine::apply();
        let busy_since = Instant::now();
        let drain = stats::Drain::begin();
        let mut promoted = Vec::new();
        let mut fruitless = Vec::with_capacity(batch.len());
        for (i, &(address, span)) in batch.iter().enumerate() {
            if ordered && i != 0 && super::hot::order::overdue(busy_since.elapsed()) {
                break;
            }
            super::pace::govern::set_hot(heat.get(i).copied().unwrap_or(false));
            let before = super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed) + super::pipe::submitted_tiles();
            let walk = stats::Drain::begin();
            super::batch::ensure_span(address, span);
            walk.end(&stats::ENSURE_WALL_US, &stats::ENSURE_CPU_US);
            let did = super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed) + super::pipe::submitted_tiles() != before;
            if did {
                promoted.push((address, address.saturating_add(span)));
            }
            fruitless.push(!did);
        }
        // What an overdue drain did not begin goes back to the queue (nothing without `ordered`).
        let (batch, unwalked) = batch.split_at(fruitless.len());
        stats::note_drain(batch.len(), promoted.len());
        {
            let mut q = QUEUE.lock();
            let q = q.get_or_insert_with(Queue::default);
            q.finish_with(batch, &fruitless, Instant::now(), backoff_cap());
            DROPPED.fetch_add(front::answers_shortened(q.give_back(unwalked)), Relaxed);
        }
        if ordered {
            super::hot::order::note_drain(busy_since.elapsed(), unwalked);
        }
        if !promoted.is_empty() {
            // The imports of these ranges are retired only once their tiles are bound (pipelined uploads).
            super::pipe::barrier();
            RETIRES.fetch_add(1, Relaxed);
            let retire = stats::Drain::begin();
            crate::list::heap_roots::on_imports_retired(&promoted);
            retire.end(&stats::RETIRE_WALL_US, &stats::RETIRE_CPU_US);
        }
        drain.end(&stats::DRAIN_WALL_US, &stats::DRAIN_CPU_US);
        if promoted.is_empty() {
            super::pace::after_fruitless(busy_since.elapsed());
        } else {
            super::pace::after_fruitful(busy_since.elapsed());
        }
    }
}

/// `vram_tiles.async.*` counters and the worker's own timers (wall and thread CPU, so a spin in
/// a fence wait shows as CPU beside the wall time of the walk).
#[path = "vram_tiles_async_stats.rs"]
mod stats;

/// What this thread remembers of its own requests (`VICTORY_PROMOTE_FRONT`).
#[path = "vram_tiles_front.rs"]
mod front;

pub(super) use stats::push as push_stats;

#[cfg(test)]
#[path = "vram_tiles_async_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "vram_tiles_hot_queue_tests.rs"]
mod hot_tests;

#[cfg(test)]
#[path = "vram_tiles_hot_order_tests.rs"]
mod order_tests;
