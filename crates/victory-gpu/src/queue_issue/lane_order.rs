//! Per-lane FIFO submission turns, and the report of one that is slow to come.
//!
//! When `VICTORY_PRESENT_ASYNC_V2=1` is enabled, [`LaneOrder`] uses a lock-free
//! atomic fast path on uncontended acquire/drop, a bounded `spin_loop` before
//! parking in `__futex_wait`, and striped per-ticket `Condvar`s so waking
//! ticket `k + 1` avoids thundering-herd wakeups of unrelated waiters while
//! preserving strict `k -> k + 1` FIFO ordering across `slot_wait` and submit.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::Thread;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

/// A turn waited for longer than this is reported, once per acquisition.
const SLOW_TURN: Duration = Duration::from_secs(2);
/// Number of `Condvar` stripes used for targeted `ticket % STRIPE_COUNT` wakes under v2.
const STRIPE_COUNT: usize = 16;
/// Bounded spin iterations before parking in `__futex_wait` under v2 (only for ticket `active + 1`).
const V2_SPIN_ITERS: u32 = 64;

/// Snapshot of v2 contention counters for a [`LaneOrder`].
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct V2Stats {
    fast_acquires: u64,
    spin_hits: u64,
    parks: u64,
    targeted_wakes: u64,
}

/// What a slow acquisition saw when its time ran out.
#[derive(Clone, Debug)]
struct Stall {
    lane: &'static str,
    waiter_ticket: u64,
    waiter: Thread,
    waited: Duration,
    holder_ticket: u64,
    /// The holder and how long it has had the turn; `None` while the ticket's
    /// thread has not woken to take it.
    holder: Option<(Thread, Duration)>,
}

impl Stall {
    fn warn(&self) {
        tracing::warn!(
            lane = self.lane,
            waiter_ticket = self.waiter_ticket,
            waiter = ?self.waiter,
            waited_ms = self.waited.as_millis() as u64,
            holder_ticket = self.holder_ticket,
            holder = ?self.holder.as_ref().map(|(who, _)| who),
            held_ms = ?self.holder.as_ref().map(|(_, held)| held.as_millis()),
            "a queue submission is slow to get its lane's turn; it keeps waiting in order"
        );
    }
}

struct State {
    active: u64,
    waiters: usize,
    holder: Option<(Thread, Instant)>,
}

/// Per-lane FIFO submission turn: preserves strict `k -> k+1` order across
/// `slot_wait` and `vkQueueSubmit` without holding `SUBMITTING` during `slot_wait`.
pub(super) struct LaneOrder {
    lane: &'static str,
    next: AtomicU64,
    /// Authoritative active ticket for the v2 lock-free fast path (Dekker-paired with `waiters_atomic`).
    active_atomic: AtomicU64,
    /// Number of threads currently registered as waiting on `waiter_cvs` under v2.
    waiters_atomic: AtomicUsize,
    /// Monotonic timestamp (ns) when the current v2 holder took ownership.
    holder_since_ns: AtomicU64,
    /// Contention counters for v2 (updated on acquire/drop under v2 only).
    v2_fast_acquires: AtomicU64,
    v2_spin_hits: AtomicU64,
    v2_parks: AtomicU64,
    v2_targeted_wakes: AtomicU64,
    state: Mutex<State>,
    cv: Condvar,
    /// Striped condition variables for targeted `ticket % STRIPE_COUNT` wakes under v2.
    waiter_cvs: [Condvar; STRIPE_COUNT],
    /// The critical-path span of a turn that had to wait.
    fam: crate::critspan::Fam,
}

impl LaneOrder {
    pub(super) const fn new(lane: &'static str) -> Self {
        Self {
            lane,
            next: AtomicU64::new(0),
            active_atomic: AtomicU64::new(0),
            waiters_atomic: AtomicUsize::new(0),
            holder_since_ns: AtomicU64::new(0),
            v2_fast_acquires: AtomicU64::new(0),
            v2_spin_hits: AtomicU64::new(0),
            v2_parks: AtomicU64::new(0),
            v2_targeted_wakes: AtomicU64::new(0),
            state: Mutex::new(State {
                active: 0,
                waiters: 0,
                holder: None,
            }),
            cv: Condvar::new(),
            waiter_cvs: [const { Condvar::new() }; STRIPE_COUNT],
            fam: crate::critspan::Fam::prefixed("lane_turn.", lane),
        }
    }

    pub(super) fn acquire(&self) -> TurnGuard<'_> {
        if crate::record::submit2::present_async_v2_enabled() {
            self.acquire_reporting_v2(SLOW_TURN, V2_SPIN_ITERS, Stall::warn)
        } else {
            self.acquire_reporting(SLOW_TURN, Stall::warn)
        }
    }

    /// Lock-free-fast-path FIFO acquire with bounded spin and striped targeted wakes.
    fn acquire_reporting_v2(
        &self,
        slow: Duration,
        spin_iters: u32,
        report: impl FnOnce(&Stall),
    ) -> TurnGuard<'_> {
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        // Fast path: uncontended turn — zero mutex lock, zero `thread::current()`, zero futex.
        if self.active_atomic.load(Ordering::Acquire) == ticket {
            self.holder_since_ns.store(crate::mono::ns(), Ordering::Relaxed);
            self.v2_fast_acquires.fetch_add(1, Ordering::Relaxed);
            return TurnGuard {
                order: self,
                ticket,
                v2: true,
            };
        }
        self.acquire_v2_contended(ticket, slow, spin_iters, report)
    }

    #[cold]
    fn acquire_v2_contended(
        &self,
        ticket: u64,
        slow: Duration,
        spin_iters: u32,
        report: impl FnOnce(&Stall),
    ) -> TurnGuard<'_> {
        let _crit = self.fam.span();
        // Only spin when we are literally the next ticket (`active + 1`); deeper waiters park
        // immediately so they do not burn cache bandwidth competing with the holder.
        if self.active_atomic.load(Ordering::Acquire).wrapping_add(1) == ticket {
            for _ in 0..spin_iters {
                std::hint::spin_loop();
                if self.active_atomic.load(Ordering::Acquire) == ticket {
                    self.holder_since_ns.store(crate::mono::ns(), Ordering::Relaxed);
                    self.v2_spin_hits.fetch_add(1, Ordering::Relaxed);
                    return TurnGuard {
                        order: self,
                        ticket,
                        v2: true,
                    };
                }
            }
        }
        let began = Instant::now();
        let stripe = (ticket as usize) % STRIPE_COUNT;
        let mut report = Some(report);
        let me = std::thread::current();
        self.v2_parks.fetch_add(1, Ordering::Relaxed);
        let mut state = self.state.lock();
        // Dekker pair with `Drop`: `fetch_add(SeqCst)` before `active_atomic.load(SeqCst)`
        // guarantees no lost wakeup against `active_atomic.store(SeqCst)` + `waiters_atomic.load(SeqCst)`.
        self.waiters_atomic.fetch_add(1, Ordering::SeqCst);
        state.waiters += 1;
        while self.active_atomic.load(Ordering::SeqCst) != ticket {
            let cv = &self.waiter_cvs[stripe];
            if report.is_none() {
                cv.wait(&mut state);
            } else if cv.wait_until(&mut state, began + slow).timed_out()
                && self.active_atomic.load(Ordering::Acquire) != ticket
            {
                let holder_ticket = self.active_atomic.load(Ordering::Relaxed);
                let holder = state
                    .holder
                    .as_ref()
                    .map(|(who, since)| (who.clone(), since.elapsed()));
                let stall = Stall {
                    lane: self.lane,
                    waiter_ticket: ticket,
                    waiter: me.clone(),
                    waited: began.elapsed(),
                    holder_ticket,
                    holder,
                };
                if let Some(report) = report.take() {
                    MutexGuard::unlocked(&mut state, || {
                        let _ = catch_unwind(AssertUnwindSafe(|| report(&stall)));
                    });
                }
            }
        }
        state.waiters -= 1;
        self.waiters_atomic.fetch_sub(1, Ordering::Relaxed);
        state.holder = Some((me, Instant::now()));
        self.holder_since_ns.store(crate::mono::ns(), Ordering::Relaxed);
        TurnGuard {
            order: self,
            ticket,
            v2: true,
        }
    }

    #[cfg(test)]
    fn v2_stats(&self) -> V2Stats {
        V2Stats {
            fast_acquires: self.v2_fast_acquires.load(Ordering::Relaxed),
            spin_hits: self.v2_spin_hits.load(Ordering::Relaxed),
            parks: self.v2_parks.load(Ordering::Relaxed),
            targeted_wakes: self.v2_targeted_wakes.load(Ordering::Relaxed),
        }
    }

    /// [`Self::acquire`], with `report` called once if the turn takes `slow`.
    fn acquire_reporting(&self, slow: Duration, report: impl FnOnce(&Stall)) -> TurnGuard<'_> {
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        let me = std::thread::current();
        let mut state = self.state.lock();
        if state.active != ticket {
            let _crit = self.fam.span();
            let began = Instant::now();
            let mut report = Some(report);
            state.waiters += 1;
            while state.active != ticket {
                if report.is_none() {
                    self.cv.wait(&mut state);
                } else if self.cv.wait_until(&mut state, began + slow).timed_out()
                    && state.active != ticket
                {
                    let stall = Stall {
                        lane: self.lane,
                        waiter_ticket: ticket,
                        waiter: me.clone(),
                        waited: began.elapsed(),
                        holder_ticket: state.active,
                        holder: state
                            .holder
                            .as_ref()
                            .map(|(who, since)| (who.clone(), since.elapsed())),
                    };
                    if let Some(report) = report.take() {
                        // Unlocked: a slow log must not delay the holder's release.
                        // A panic in it must not strand this ticket, and the lane with it.
                        MutexGuard::unlocked(&mut state, || {
                            let _ = catch_unwind(AssertUnwindSafe(|| report(&stall)));
                        });
                    }
                }
            }
            state.waiters -= 1;
        }
        state.holder = Some((me, Instant::now()));
        TurnGuard {
            order: self,
            ticket,
            v2: false,
        }
    }
}

pub(super) struct TurnGuard<'a> {
    order: &'a LaneOrder,
    ticket: u64,
    v2: bool,
}

impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        if self.v2 {
            let next = self.ticket + 1;
            debug_assert_eq!(self.order.active_atomic.load(Ordering::Relaxed), self.ticket);
            self.order.holder_since_ns.store(0, Ordering::Relaxed);
            // Dekker pair with `acquire_v2_contended`.
            self.order.active_atomic.store(next, Ordering::SeqCst);
            if self.order.waiters_atomic.load(Ordering::SeqCst) > 0 {
                let mut state = self.order.state.lock();
                state.holder = None;
                let stripe = (next as usize) % STRIPE_COUNT;
                self.order.v2_targeted_wakes.fetch_add(1, Ordering::Relaxed);
                self.order.waiter_cvs[stripe].notify_all();
            }
            return;
        }
        let mut state = self.order.state.lock();
        debug_assert_eq!(state.active, self.ticket);
        state.active = self.ticket + 1;
        state.holder = None;
        if state.waiters > 0 {
            self.order.cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod v2_tests;
