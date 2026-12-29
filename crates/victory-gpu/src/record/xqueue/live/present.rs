//! A title's `Present` against the queue's backlog.
//!
//! The present has to follow everything its queue submitted: the lane order (`order_present`), the
//! shown image's layout as planned at issue, the blit and screenshots read the finished frame. So a
//! present on a busy queue (held behind a title `Wait`, a submission being issued, a backlog) waited
//! for that work to be *issued* (`present`), standing in the title's `Present` call: w195, 210 presents
//! waited 14.4 ms/frame in all, max 381.5 ms.
//!
//! `VICTORY_PRESENT_DEFER` (default on since w207, `=0` = the old wait; needs no `VICTORY_SUBMIT_ASYNC`; w207: present waits 11-18 -> 0 ms/frame, submit hooks on the critical path 43.7 -> 13.5 ms/frame, 12.2 fps, picture unchanged): a present on a busy queue
//! rides the queue instead (`crate::queue_present`, as the async-submit present does): the work that
//! needs the frame issued runs from the release worker in queue order and the title's call returns.
//! The title may then run ahead of the issue, which must not lap the root-parameter ring: only while
//! the unissued backlog is under the async caps (`VICTORY_SUBMIT_ASYNC_MAX_SUBS`, `_MAX_SLICES`; the
//! slices of a queued submission are counted as of this switch) is a present deferred, else it waits
//! as before (`present_defer.refused`). The title's own thread keeps what is the title's (frame
//! count, clock, probes); a capture or dump that reads state at the call turns it off.

use super::*;

/// Why presents waited, by what the queue was busy with when the wait began.
static WAIT_HOLD_N: AtomicU64 = AtomicU64::new(0);
static WAIT_HOLD_US: AtomicU64 = AtomicU64::new(0);
static WAIT_ISSUE_N: AtomicU64 = AtomicU64::new(0);
static WAIT_ISSUE_US: AtomicU64 = AtomicU64::new(0);
static WAIT_BACKLOG_N: AtomicU64 = AtomicU64::new(0);
static WAIT_BACKLOG_US: AtomicU64 = AtomicU64::new(0);
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_PRESENT_DEFER` (default on, `=0` off).
#[inline]
pub(in crate::record) fn defer_wanted() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_defer_wanted(&ON),
    }
}

#[cold]
fn init_defer_wanted(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_PRESENT_DEFER").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether a present may ride the queue now: the switch, and nothing that reads state at the call.
pub fn present_defer_on() -> bool {
    defer_wanted()
        && !crate::framecap::armed()
        && !super::super::dump_gate::blocks_async()
        && !crate::isolator::active()
        && !crate::fence_serial::on()
}

/// `present_defer.*` counters.
pub(super) fn counts() -> Vec<(&'static str, u64)> {
    vec![
        ("present_wait_hold_n", WAIT_HOLD_N.load(Relaxed)),
        ("present_wait_hold_us", WAIT_HOLD_US.load(Relaxed)),
        ("present_wait_issue_n", WAIT_ISSUE_N.load(Relaxed)),
        ("present_wait_issue_us", WAIT_ISSUE_US.load(Relaxed)),
        ("present_wait_backlog_n", WAIT_BACKLOG_N.load(Relaxed)),
        ("present_wait_backlog_us", WAIT_BACKLOG_US.load(Relaxed)),
        ("present_deferred", DEFERRED.load(Relaxed)),
        ("present_defer_refused", REFUSED.load(Relaxed)),
    ]
}

impl<P: Send + 'static> Live<P> {
    /// Before a present on `queue`: waits (bounded) for its backlog, then
    /// answers the compute value the graphics lane must still wait for to
    /// follow the queue (0 = none).
    pub fn present(&self, queue: QueueId) -> u64 {
        let mut st = self.st();
        if st.model.busy(queue) {
            PRESENT_WAITS.fetch_add(1, Relaxed);
            let (held, issuing, backlog) = st.model.busy_kind(queue);
            let (n, us) = if held {
                (&WAIT_HOLD_N, &WAIT_HOLD_US)
            } else if issuing && backlog == 0 {
                (&WAIT_ISSUE_N, &WAIT_ISSUE_US)
            } else {
                (&WAIT_BACKLOG_N, &WAIT_BACKLOG_US)
            };
            let deadline = Instant::now() + present_wait();
            let began = Instant::now();
            st.drained_waiters += 1;
            while st.model.busy(queue) {
                if self.drained.wait_until(&mut st, deadline).timed_out() {
                    PRESENT_TIMEOUTS.fetch_add(1, Relaxed);
                    break;
                }
            }
            st.drained_waiters -= 1;
            let waited = began.elapsed().as_micros() as u64;
            PRESENT_WAIT_US.fetch_add(waited, Relaxed);
            PRESENT_WAIT_MAX_US.fetch_max(waited, Relaxed);
            n.fetch_add(1, Relaxed);
            us.fetch_add(waited, Relaxed);
        }
        let pos = st.model.pos(queue);
        st.model.wait_needed(QueueLane::Graphics, pos)
    }

    /// [`present`](Self::present) for a present that already runs in queue order (the async
    /// present's callback on the release worker): nothing before it is unissued, and the queue is
    /// `issuing` while the callback runs, so waiting for `busy` to clear would wait on itself for
    /// the whole `present_wait` (w104 `1-submit_async-1`: 43 of 44 presents timed out, 2 s each,
    /// 0.5 fps).
    pub fn present_in_order(&self, queue: QueueId) -> u64 {
        let st = self.st();
        let pos = st.model.pos(queue);
        st.model.wait_needed(QueueLane::Graphics, pos)
    }

    /// Whether a present on `queue` may be queued behind its work instead of waiting for it
    /// ([`present_defer_on`]): the queue is busy and the unissued backlog is under the caps.
    pub fn present_deferrable(&self, queue: QueueId) -> bool {
        let st = self.st();
        if !st.model.busy(queue) {
            return false;
        }
        let (max_subs, max_weight) = super::submit::async_caps();
        if st.model.over_cap(1, max_subs, max_weight) {
            REFUSED.fetch_add(1, Relaxed);
            return false;
        }
        DEFERRED.fetch_add(1, Relaxed);
        true
    }
}
