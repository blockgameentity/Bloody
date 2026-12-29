//! Hitch-free scheduling for `stamp_late` (`VICTORY_STAMP_HITCH_FREE=1|on|true`, default off).
//!
//! Eliminates three sources of tail-latency spikes seen in live runs:
//! 1. **Head-of-line blocking in `settle_all`:** rings are drained in descending backlog order via
//!    non-blocking `try_lock` with bounded chunks, so one helper stuck in a stall (`keep_whole` /
//!    `mprotect` / `madvise`) never prevents the waiter from draining every other ring first.
//! 2. **100%-CPU `yield_now()` spin starvation:** once the short spin expires, waiters park on a
//!    single condvar notified when any ring advances `done` or releases `claim` (bounded by
//!    `HF_WAIT_PARK_CAP` so no waiter can ever strand).
//! 3. **Idle-helper convoying & single-ring bottlenecks:** idle helpers steal bounded FIFO chunks
//!    from the most-backlogged ring before parking, and `before_first_write` shares one deadline
//!    across all rings while helping uncontended earlier rings directly.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::{MOST, RINGS, MADE, RUNNING, Ring, Why, held};

/// Wake helpers earlier so bursts drain continuously instead of piling up before `join`.
pub(super) const HF_WAKE: u64 = 2;
/// Adaptive idle spin before parking: absorbs tight burst gaps without a futex round-trip.
pub(super) const HF_SPIN: Duration = Duration::from_micros(12);
/// Short spin before yielding briefly and parking on `SETTLE_CV`.
const HF_WAIT_SPIN: Duration = Duration::from_micros(10);
/// Upper bound on a `SETTLE_CV` wait.
const HF_WAIT_PARK_CAP: Duration = Duration::from_micros(250);
/// Bounded tables run per `claim` acquisition when multiple rings remain (amortizes lock/clock, keeps fairness).
pub(super) const HF_CHUNK: usize = 4;
/// Bounded tables stolen from another ring per `claim` acquisition.
pub(super) const HF_STEAL_CHUNK: usize = 4;

static SETTLE_WAITERS: AtomicU32 = AtomicU32::new(0);
static SETTLE_MU: Mutex<()> = Mutex::new(());
static SETTLE_CV: Condvar = Condvar::new();
pub(super) static SETTLE_PARKS: AtomicU64 = AtomicU64::new(0);
pub(super) static STOLEN: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn notify_settle() {
    if SETTLE_WAITERS.load(SeqCst) != 0 {
        let _g = SETTLE_MU.lock();
        SETTLE_CV.notify_all();
    }
}

struct WaiterGuard;
impl WaiterGuard {
    #[inline]
    fn enter() -> Self {
        SETTLE_WAITERS.fetch_add(1, SeqCst);
        fence(SeqCst);
        Self
    }
}
impl Drop for WaiterGuard {
    #[inline]
    fn drop(&mut self) {
        SETTLE_WAITERS.fetch_sub(1, Release);
    }
}

impl Ring {
    /// Runs up to `limit` tables strictly below `upto`. Caller holds `claim`.
    pub(super) fn run_chunk(&self, upto: u64, limit: usize) -> u64 {
        let mut ran = 0u64;
        while (ran as usize) < limit && self.run_one(upto) {
            ran += 1;
        }
        ran
    }

    /// Steals a bounded FIFO chunk from the most-backlogged other ring when this helper's own ring is empty.
    pub(super) fn steal_from_others(&self, my_idx: usize) -> Option<u64> {
        let count = MADE.load(Acquire).min(MOST);
        if count <= 1 {
            return None;
        }
        let mut best: Option<(u64, &'static Ring)> = None;
        for step in 1..count {
            let idx = (my_idx + step) % count;
            if let Some(other) = RINGS[idx].get().copied() {
                let open = other.open();
                if open > best.map_or(0, |(b, _)| b) && !other.claim.0.is_locked() {
                    best = Some((open, other));
                }
            }
        }
        let (_, victim) = best?;
        let claim = victim.claim.0.try_lock()?;
        let started = Instant::now();
        let done = victim.done.0.load(Relaxed);
        let tail = victim.tail.0.load(Acquire);
        if done >= tail {
            return None;
        }
        if tail - done > victim.behind_most.load(Relaxed) {
            victim.behind_most.store(tail - done, Relaxed);
        }
        victim.fetch(done + 1, tail);
        let ran = victim.run_chunk(tail, HF_STEAL_CHUNK);
        drop(claim);
        if ran != 0 {
            STOLEN.fetch_add(ran, Relaxed);
            fence(SeqCst);
            notify_settle();
        }
        Some(started.elapsed().as_nanos() as u64)
    }

    /// Attempts to help run up to `HF_STEAL_CHUNK` tables strictly older than `mine` without blocking.
    /// Returns `None` if helpers are held (tests) or `claim` is busy.
    pub(super) fn try_help_before(&self, mine: u64) -> Option<u64> {
        if held() {
            return None;
        }
        let claim = self.claim.0.try_lock()?;
        let mut ran = 0u64;
        while (ran as usize) < HF_STEAL_CHUNK {
            let done = self.done.0.load(Relaxed);
            let tail = self.tail.0.load(Acquire);
            if done >= tail || self.at(done).time.load(Relaxed) >= mine {
                break;
            }
            if !self.run_one(tail) {
                break;
            }
            ran += 1;
        }
        drop(claim);
        if ran != 0 {
            STOLEN.fetch_add(ran, Relaxed);
            fence(SeqCst);
            notify_settle();
        }
        Some(ran)
    }
}

/// Wakes all parked helpers upfront, drains uncontended rings in descending backlog order
/// (bounded chunk when multiple remain), then parks on `SETTLE_CV` when every remaining ring
/// is held by another thread.
pub(super) fn wait_hitch_free(why: Why, open: &mut smallvec::SmallVec<[(&'static Ring, u64); MOST]>) {
    if RUNNING.get() != 0 {
        return;
    }
    let started = Instant::now();
    for &(ring, _) in open.iter() {
        ring.wake(1);
    }
    let mut ran = 0u64;
    let mut spin_since: Option<Instant> = None;
    let mut yields = 0u32;
    while !open.is_empty() {
        let mut i = 0;
        while i < open.len() {
            let (ring, upto) = open[i];
            if ring.done.0.load(Acquire) >= upto {
                open.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if open.is_empty() {
            break;
        }
        if open.len() > 1 {
            open.sort_unstable_by_key(|&(ring, upto)| {
                std::cmp::Reverse(upto.saturating_sub(ring.done.0.load(Relaxed)))
            });
        }
        let chunk = if open.len() == 1 { usize::MAX } else { HF_CHUNK };
        let mut progressed = false;
        let mut i = 0;
        while i < open.len() {
            let (ring, upto) = open[i];
            if ring.done.0.load(Acquire) >= upto {
                open.swap_remove(i);
                progressed = true;
                continue;
            }
            if let Some(claim) = ring.claim.0.try_lock() {
                ran += ring.run_chunk(upto, chunk);
                let finished = ring.done.0.load(Relaxed) >= upto;
                drop(claim);
                fence(SeqCst);
                notify_settle();
                progressed = true;
                if finished {
                    open.swap_remove(i);
                    continue;
                }
            }
            i += 1;
        }
        if progressed {
            spin_since = None;
            yields = 0;
            continue;
        }
        if spin_since.get_or_insert_with(Instant::now).elapsed() < HF_WAIT_SPIN {
            std::hint::spin_loop();
        } else if yields < 2 {
            yields += 1;
            std::thread::yield_now();
        } else {
            let _w = WaiterGuard::enter();
            let mut g = SETTLE_MU.lock();
            let can_proceed = open
                .iter()
                .any(|&(r, upto)| r.done.0.load(Acquire) >= upto || !r.claim.0.is_locked());
            if !can_proceed {
                SETTLE_PARKS.fetch_add(1, Relaxed);
                SETTLE_CV.wait_for(&mut g, HF_WAIT_PARK_CAP);
            }
        }
    }
    let [calls, us] = &super::super::WAITS[why as usize];
    calls.fetch_add(1, Relaxed);
    us.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    super::super::HELPED.fetch_add(ran, Relaxed);
}

/// Brief condvar wait used by `order::before_first_write` when every earlier ring is actively held.
pub(super) fn wait_settle_briefly(cap: Duration, ready: impl Fn() -> bool) {
    let _w = WaiterGuard::enter();
    let mut g = SETTLE_MU.lock();
    if !ready() {
        SETTLE_PARKS.fetch_add(1, Relaxed);
        SETTLE_CV.wait_for(&mut g, cap);
    }
}

#[cfg(test)]
pub(in crate::list) fn test_try_lock_ring(idx: usize) -> Option<parking_lot::MutexGuard<'static, ()>> {
    RINGS[idx].get().copied().and_then(|r| r.claim.0.try_lock())
}

#[cfg(test)]
pub(in crate::list) fn test_ring_done(idx: usize) -> u64 {
    RINGS[idx].get().copied().map_or(0, |r| r.done.0.load(Acquire))
}

#[cfg(test)]
pub(in crate::list) fn test_ring_tail(idx: usize) -> u64 {
    RINGS[idx].get().copied().map_or(0, |r| r.tail.0.load(Acquire))
}

#[cfg(test)]
pub(in crate::list) fn test_settle_parks() -> u64 {
    SETTLE_PARKS.load(Relaxed)
}

#[cfg(test)]
pub(in crate::list) fn test_stolen() -> u64 {
    STOLEN.load(Relaxed)
}
