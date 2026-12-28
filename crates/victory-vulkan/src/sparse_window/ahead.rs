//! `VICTORY_SPARSE_AHEAD` (default on, `=0` = old; runtime, no warm): sparse binds leave before a submission asks.
//!
//! Until 2026-12-26 the submitting thread made every `vkQueueBindSparse` itself (w379: ~200 us a call, 19k calls) and, while any
//! unbind waited for the GPU, planned a flush at every submission. Now `sparse-ahead` sends what producers queue, at once,
//! and all unbinds. What stays with the submitter ([`before_submit`]):
//! * binds still queued when it comes: it sends them, so a tile is bound before a submission that may read it is issued;
//! * a send under way that holds binds: it waits for the call to return, then its semaphore value is known;
//! * binds that replace a live page: they wait on the GPU for the newest issued submission, and only the submitter knows
//!   which that is. The worker leaves the queued binds alone while there is one ([`Take::Ahead`]).
//!
//! An unbind may come late: nothing reads the page any more, and its tile slot is reused 512 submissions later at the
//! earliest (`victory_gpu::remap`). If the worker makes no pass for [`OVERDUE`] submissions, the submitter does its work.

use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::order::Mark;
use super::pending::{FlushPlan, PendingQueue};

const OVERDUE: u32 = 64;
/// Fallback threshold under `VICTORY_XQUEUE_FAST=1`: soft overdue wakes `sparse-ahead`
/// without blocking `xqueue-release`, and hard overdue covers a wedged worker.
const HARD_OVERDUE: u32 = OVERDUE * 8;
/// Between two looks at unbinds that wait for the GPU.
const POLL: Duration = Duration::from_millis(2);
/// With nothing queued: a wake-up that got lost costs no more than this.
const IDLE: Duration = Duration::from_millis(100);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_AHEAD").is_none_or(|v| v != "0"))
}

/// Which of the queued work a flush takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Take {
    /// Everything that is ready.
    All,
    /// What a submission needs: the queued binds, and unbinds that must precede them.
    Binds,
    /// Only queued binds (and ordered unbinds for reused memory handles), leaving plain
    /// `queued_unbinds` for `sparse-ahead` (`VICTORY_XQUEUE_FAST=1`).
    BindsOnly,
    /// What needs no order against submissions: ready unbinds, and the queued binds if none replaces a live page.
    Ahead,
}

static COUNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const NAMES: [&str; 8] = [
    "submit.sent", "submit.send_us", "submit.waits", "submit.wait_us", "submit.overdue", "worker.sent", "worker.send_us", "worker.left",
];
const SUBMIT_SENT: usize = 0;
const SUBMIT_SEND_US: usize = 1;
const SUBMIT_WAITS: usize = 2;
const SUBMIT_WAIT_US: usize = 3;
const SUBMIT_OVERDUE: usize = 4;
const WORKER_SENT: usize = 5;
const WORKER_SEND_US: usize = 6;
const WORKER_LEFT: usize = 7;

fn add(at: usize, n: u64) {
    COUNT[at].fetch_add(n, Relaxed);
}

fn us(from: Instant) -> u64 {
    from.elapsed().as_micros() as u64
}

/// `sparse.<name>` of this module.
pub(super) fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    NAMES.into_iter().zip(COUNT.iter().map(|c| c.load(Relaxed)))
}

/// The locks of the window. Order: `queue`, then `inner`.
pub(super) struct Gate<'a> {
    pub(super) queue: &'a Mutex<()>,
    pub(super) inner: &'a Mutex<PendingQueue>,
    pub(super) hint: &'a AtomicBool,
    /// Submissions since the worker's last pass.
    pub(super) since: &'a AtomicU32,
}

impl Gate<'_> {
    /// Plans, sends and books what `take` names. `queue` is held by the caller.
    pub(super) fn flush<T, E>(
        &self,
        take: Take,
        completed: Option<Mark>,
        issued: Option<Mark>,
        send: impl FnOnce(&FlushPlan) -> Result<Option<T>, E>,
        repeat: impl FnOnce(u64),
    ) -> Result<Option<T>, E> {
        let plan = {
            let mut st = self.inner.lock();
            let plan = match take {
                Take::All => st.prepare_flush(completed, issued),
                Take::Binds => st.prepare_flush(None, issued),
                Take::BindsOnly => st.prepare_binds_only(issued),
                Take::Ahead => {
                    let (plan, left) = st.prepare_ahead(completed);
                    add(WORKER_LEFT, u64::from(left));
                    plan
                }
            };
            repeat(plan.repeats);
            if plan.is_empty() {
                if st.is_idle() {
                    if crate::xqueue_fast::enabled() {
                        st.shrink_if_idle();
                    }
                    self.hint.store(false, Release);
                }
                return Ok(None);
            }
            st.sending = !plan.binds.is_empty() || !plan.ordered_unbinds.is_empty();
            plan
        };
        let sent = send(&plan);
        let mut st = self.inner.lock();
        st.sending = false;
        if sent.is_ok() {
            st.commit_flush(&plan);
        }
        let idle = st.is_idle();
        if idle && crate::xqueue_fast::enabled() {
            st.shrink_if_idle();
        }
        self.hint.store(!idle, Release);
        sent
    }

    /// Before a submission is issued: every bind queued so far is with the driver when this returns. `flush` is
    /// [`Self::flush`] with the caller's way to send, called with `queue` held.
    pub(super) fn before_submit<T>(&self, flush: impl FnOnce(Take) -> Option<T>) -> Option<T> {
        self.before_submit_inner(false, flush, || {})
    }

    /// Fast variant (`VICTORY_XQUEUE_FAST=1`): never locks `queue` or flushes plain
    /// `queued_unbinds` on the submitter thread; wakes `sparse-ahead` on soft overdue
    /// and only falls back to `Take::All` after [`HARD_OVERDUE`] submissions without a pass.
    pub(super) fn before_submit_fast<T>(&self, flush: impl FnOnce(Take) -> Option<T>, wake: impl FnOnce()) -> Option<T> {
        self.before_submit_inner(true, flush, wake)
    }

    fn before_submit_inner<T>(&self, fast: bool, flush: impl FnOnce(Take) -> Option<T>, wake: impl FnOnce()) -> Option<T> {
        if !self.hint.load(Acquire) {
            return None;
        }
        let (queued, sending) = {
            let st = self.inner.lock();
            let queued = if fast { st.has_queued_binds() } else { st.has_queued() };
            (queued, st.sending)
        };
        let since = self.since.fetch_add(1, Relaxed);
        let overdue = if fast { since >= HARD_OVERDUE } else { since >= OVERDUE };
        if fast && !overdue && since >= OVERDUE {
            wake();
        }
        if !(queued || sending || overdue) {
            return None;
        }
        let began = Instant::now();
        let _queue = self.queue.lock();
        if sending {
            add(SUBMIT_WAITS, 1);
            add(SUBMIT_WAIT_US, us(began));
        }
        if !(queued || overdue) {
            return None;
        }
        if overdue {
            self.since.store(0, Relaxed);
            add(SUBMIT_OVERDUE, 1);
        }
        let began = Instant::now();
        let take = if overdue { Take::All } else if fast { Take::BindsOnly } else { Take::Binds };
        let sent = flush(take);
        if sent.is_some() {
            add(SUBMIT_SENT, 1);
            add(SUBMIT_SEND_US, us(began));
        }
        sent
    }

    /// One pass of the worker (or of a thread that only wants unbinds applied).
    pub(super) fn pass<T>(&self, flush: impl FnOnce(Take) -> Option<T>) {
        if self.hint.load(Acquire) {
            let _queue = self.queue.lock();
            let began = Instant::now();
            if flush(Take::Ahead).is_some() {
                add(WORKER_SENT, 1);
                add(WORKER_SEND_US, us(began));
            }
        }
        self.since.store(0, Relaxed);
    }
}

/// Sends what needs no order against submissions and frees the edge copies the GPU is done with. Whether anything is left.
pub(super) fn pass(w: &super::Window) -> bool {
    // Read first: a slot is free once its unbind, ready by the same mark, was sent.
    let completed = super::ORDER.get().map(|o| (o.completed)());
    w.gate().pass(|take| w.flush_nonblocking(take).ok().flatten());
    w.edge.drain_deferred(completed);
    w.pending_hint.load(Acquire) || w.edge.has_deferred()
}

static WORKER: OnceLock<std::thread::Thread> = OnceLock::new();
/// The worker found nothing queued and sleeps long.
static ASLEEP: AtomicBool = AtomicBool::new(false);

/// Starts the worker, once. `pass` makes a pass and says whether anything is left to wait for.
pub(super) fn start(pass: impl Fn() -> bool + Send + 'static) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let run = move || {
            loop {
                if pass() {
                    std::thread::park_timeout(POLL);
                } else {
                    ASLEEP.store(true, Release);
                    std::thread::park_timeout(IDLE);
                    ASLEEP.store(false, Release);
                }
            }
        };
        match std::thread::Builder::new().name("sparse-ahead".into()).spawn(run) {
            Ok(worker) => drop(WORKER.set(worker.thread().clone())),
            Err(e) => tracing::warn!(%e, "sparse_window: no sparse-ahead thread; submissions send the binds"),
        }
    });
}

/// Work was queued: a bind goes out now, an unbind has to wait for the GPU anyway.
pub(super) fn queued(bind: bool) {
    if let Some(worker) = WORKER.get()
        && (bind || ASLEEP.swap(false, Relaxed))
    {
        worker.unpark();
    }
}

#[cfg(test)]
#[path = "ahead_tests.rs"]
mod tests;
