//! Per-lane FIFO submission turns, and the report of one that is slow to come.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::Thread;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

/// A turn waited for longer than this is reported, once per acquisition.
const SLOW_TURN: Duration = Duration::from_secs(2);

/// A thread as a report names it: its handle (name, `ThreadId`) and, where the
/// host has one, the OS id that stack dumps and `/proc` show.
#[derive(Clone, Debug)]
struct Who {
    thread: Thread,
    os_tid: Option<i32>,
}

impl Who {
    fn current() -> Self {
        #[cfg(target_os = "linux")]
        let os_tid = {
            thread_local! {
                // SAFETY: `gettid` takes no arguments and cannot fail.
                static TID: i32 = unsafe { libc::gettid() };
            }
            Some(TID.with(|t| *t))
        };
        #[cfg(not(target_os = "linux"))]
        let os_tid = None;
        Self {
            thread: std::thread::current(),
            os_tid,
        }
    }
}

/// What a slow acquisition saw when its time ran out.
#[derive(Clone, Debug)]
struct Stall {
    lane: &'static str,
    waiter_ticket: u64,
    waiter: Who,
    waited: Duration,
    holder_ticket: u64,
    /// The holder and how long it has had the turn; `None` while the ticket's
    /// thread has not woken to take it.
    holder: Option<(Who, Duration)>,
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
    holder: Option<(Who, Instant)>,
}

/// Per-lane FIFO submission turn: preserves strict `k -> k+1` order across
/// `slot_wait` and `vkQueueSubmit` without holding `SUBMITTING` during `slot_wait`.
pub(super) struct LaneOrder {
    lane: &'static str,
    next: AtomicU64,
    state: Mutex<State>,
    cv: Condvar,
}

impl LaneOrder {
    pub(super) const fn new(lane: &'static str) -> Self {
        Self {
            lane,
            next: AtomicU64::new(0),
            state: Mutex::new(State {
                active: 0,
                holder: None,
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn acquire(&self) -> TurnGuard<'_> {
        self.acquire_reporting(SLOW_TURN, Stall::warn)
    }

    /// [`Self::acquire`], with `report` called once if the turn takes `slow`.
    fn acquire_reporting(&self, slow: Duration, report: impl FnOnce(&Stall)) -> TurnGuard<'_> {
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        let me = Who::current();
        let mut state = self.state.lock();
        if state.active != ticket {
            let began = Instant::now();
            let mut report = Some(report);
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
        }
        state.holder = Some((me, Instant::now()));
        TurnGuard {
            order: self,
            ticket,
        }
    }
}

pub(super) struct TurnGuard<'a> {
    order: &'a LaneOrder,
    ticket: u64,
}

impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.order.state.lock();
        debug_assert_eq!(state.active, self.ticket);
        state.active = self.ticket + 1;
        state.holder = None;
        self.order.cv.notify_all();
    }
}

#[cfg(test)]
mod tests;
