//! The process's [`Model`]: the title's queue calls in, a release worker
//! (`xqueue-release`) that issues backlogs once their holds end, and a poll of
//! held fences (a title may move a fence by writing its memory, which no call
//! tells us about).
//!
//! Lock order: the model's lock is a leaf. Nothing else is taken under it; a
//! ticket is issued, and a fence told, with it let go.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use super::model::{Admit, FenceId, Model, Next, Point, QueueId, Stats, Ticket, Told};
use crate::record::submit2::QueueLane;

/// How often held fences are read while a queue is held.
const POLL: Duration = Duration::from_millis(1);

/// A hold older than this is ended without its fence (a fence moved by a path
/// nothing tells, or a title that would deadlock on the console): the run goes
/// on, out of order, and says so (`xqueue.resolved_by_force`).
fn hold_limit() -> Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_QUEUE_HOLD_MAX_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2000)
    }))
}

/// How long a present waits for its queue's backlog (then presents anyway).
fn present_wait() -> Duration {
    // In-list holds keep most of a frame in the backlog; a frame is hundreds of ms of GPU today.
    Duration::from_millis(if crate::list::value_wait_hold() { 2000 } else { 100 })
}

/// Holds open now (read without the lock by the fence hooks).
static HOLDING: AtomicU64 = AtomicU64::new(0);
static COALESCED: AtomicU64 = AtomicU64::new(0);
/// [`Model::gate`] and [`Model::oldest_outstanding`], mirrored for `crate::remap`.
static GATE: AtomicU64 = AtomicU64::new(0);
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);
static MAX_HOLD_US: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAITS: AtomicU64 = AtomicU64::new(0);
static PRESENT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static STATS: Mutex<Stats> = Mutex::new(Stats {
    signals: 0,
    waits: 0,
    wait_before_signal: 0,
    holds: 0,
    held_items: 0,
    resolved_by_signal: 0,
    resolved_by_cpu: 0,
    resolved_by_force: 0,
    unheld_waits: 0,
    cross_waits: 0,
    waits_elided: 0,
    value_waits: 0,
    dropped_items: 0,
});

struct State<P> {
    model: Model<P>,
    since: HashMap<QueueId, Instant>,
}

/// See the module doc. `issue` runs a ticket (and must call [`Live::issued`]);
/// `tell` tells a fence once the GPU passes a point.
pub struct Live<P: Send + 'static> {
    state: Mutex<State<P>>,
    wake: Condvar,
    drained: Condvar,
    holds: bool,
    issue: fn(Ticket<P>),
    tell: fn(FenceId, u64, Point),
    started: std::sync::Once,
}

impl<P: Send + 'static> Live<P> {
    pub fn new(holds: bool, issue: fn(Ticket<P>), tell: fn(FenceId, u64, Point)) -> Self {
        Live {
            state: Mutex::new(State { model: Model::new(), since: HashMap::new() }),
            wake: Condvar::new(),
            drained: Condvar::new(),
            holds,
            issue,
            tell,
            started: std::sync::Once::new(),
        }
    }

    /// Whether `Wait`s may hold.
    pub fn holds(&self) -> bool {
        self.holds
    }

    fn publish(&self, st: &MutexGuard<'_, State<P>>) {
        HOLDING.store(st.model.holds().len() as u64, Relaxed);
        GATE.store(st.model.gate(), Relaxed);
        OLDEST.store(st.model.oldest_outstanding(), Relaxed);
        *STATS.lock() = st.model.stats;
    }

    fn kick(&'static self, st: &MutexGuard<'_, State<P>>) {
        self.publish(st);
        if st.model.any_backlog() {
            self.start();
            self.wake.notify_one();
        }
    }

    fn start(&'static self) {
        self.started.call_once(|| {
            let spawned = std::thread::Builder::new().name("xqueue-release".into()).spawn(move || self.worker());
            if let Err(why) = spawned {
                tracing::error!(%why, "xqueue: no release worker; a held queue stays held until its hold limit");
            }
        });
    }

    /// A submission: `Some` = issue it now (then [`issued`](Self::issued)),
    /// `None` = queued behind a hold.
    pub fn submit(&'static self, queue: QueueId, lane: QueueLane, value_wait: bool, payload: P) -> Option<Ticket<P>> {
        let mut st = self.state.lock();
        let admit = st.model.submit(queue, lane, value_wait, payload);
        self.kick(&st);
        match admit {
            Admit::Now(t) => Some(t),
            Admit::Held => None,
        }
    }

    /// A ticket's submission went out as `value` (`None`: it failed).
    pub fn issued(&'static self, queue: QueueId, lane: QueueLane, epoch: u64, waits: Point, value: Option<u64>) {
        let mut st = self.state.lock();
        st.model.issued(queue, lane, epoch, waits, value);
        self.kick(&st);
    }

    /// `Signal`: `Told::Now` = tell the fence (at once or when the GPU passes the point).
    pub fn signal(&'static self, queue: QueueId, fence: FenceId, value: u64) -> Told {
        let mut st = self.state.lock();
        let told = st.model.signal(queue, fence, value);
        self.kick(&st);
        told
    }

    /// Where `queue` stands (see `Model::position`): `None` while it is held.
    pub fn position(&self, queue: QueueId) -> Option<Point> {
        self.state.lock().model.position(queue)
    }

    /// `Wait`, the fence holding `cpu` now.
    pub fn wait(&'static self, queue: QueueId, fence: FenceId, value: u64, cpu: u64) {
        let mut st = self.state.lock();
        if st.model.wait(queue, fence, value, cpu, self.holds) {
            st.since.entry(queue).or_insert_with(Instant::now);
        }
        self.kick(&st);
    }

    /// A fence reached `value` on the CPU (a set, a told signal, a write).
    pub fn cpu_reached(&'static self, fence: FenceId, value: u64) {
        if HOLDING.load(Relaxed) == 0 {
            return;
        }
        let mut st = self.state.lock();
        if st.model.cpu_reached(fence, value) > 0 {
            self.kick(&st);
        }
    }

    /// Before a present on `queue`: waits (bounded) for its backlog, then
    /// answers the compute value the graphics lane must still wait for to
    /// follow the queue (0 = none).
    pub fn present(&self, queue: QueueId) -> u64 {
        let mut st = self.state.lock();
        if st.model.busy(queue) {
            PRESENT_WAITS.fetch_add(1, Relaxed);
            let deadline = Instant::now() + present_wait();
            while st.model.busy(queue) {
                if self.drained.wait_until(&mut st, deadline).timed_out() {
                    PRESENT_TIMEOUTS.fetch_add(1, Relaxed);
                    break;
                }
            }
        }
        let pos = st.model.pos(queue);
        st.model.wait_needed(QueueLane::Graphics, pos)
    }

    /// The graphics lane waited for compute `value` outside a ticket.
    pub fn note_lane_waited(&self, lane: QueueLane, value: u64) {
        self.state.lock().model.note_lane_waited(lane, value);
    }

    /// The highest value issued on `lane`.
    pub fn lane_issued(&self, lane: QueueLane) -> u64 {
        self.state.lock().model.lane_issued(lane)
    }

    pub fn forget_queue(&self, queue: QueueId) {
        let mut st = self.state.lock();
        let dropped = st.model.forget_queue(queue);
        st.since.remove(&queue);
        if dropped > 0 {
            tracing::warn!(dropped, "xqueue: a queue was released with work held behind a wait; it never runs");
        }
        self.publish(&st);
    }

    pub fn forget_fence(&'static self, fence: FenceId) {
        let mut st = self.state.lock();
        st.model.forget_fence(fence);
        self.kick(&st);
    }

    fn worker(&'static self) {
        loop {
            let next = {
                let mut st = self.state.lock();
                loop {
                    if let Some(n) = st.model.next() {
                        self.publish(&st);
                        break n;
                    }
                    self.drained.notify_all();
                    if st.model.holds().is_empty() {
                        st.since.clear();
                        self.wake.wait(&mut st);
                        continue;
                    }
                    self.wake.wait_for(&mut st, POLL);
                    self.poll(&mut st);
                }
            };
            match next {
                Next::Issue(t) => (self.issue)(t),
                Next::Tell { fence, value, point } => (self.tell)(fence, value, point),
            }
        }
    }

    /// Reads every held fence (outside the lock) and ends the holds it can.
    fn poll(&self, st: &mut MutexGuard<'_, State<P>>) {
        let holds = st.model.holds();
        let read: Vec<(QueueId, FenceId, u64, Option<u64>)> =
            MutexGuard::unlocked(st, || holds.into_iter().map(|(q, f, v)| (q, f, v, crate::list::label_value(f).or_else(|| crate::fence::value_if_live(f)))).collect());
        let now = Instant::now();
        for (q, f, v, cur) in read {
            let since = *st.since.entry(q).or_insert(now);
            let age = now.saturating_duration_since(since);
            MAX_HOLD_US.fetch_max(age.as_micros() as u64, Relaxed);
            match cur {
                Some(c) if c >= v => {
                    st.model.cpu_reached(f, c);
                }
                None => {
                    st.model.force_release(q);
                    tracing::warn!(fence = f, value = v, "xqueue: a held queue's fence was released; the hold ends");
                }
                Some(c) if age > hold_limit() => {
                    st.model.force_release(q);
                    tracing::warn!(fence = f, value = v, now = c, held_ms = age.as_millis() as u64, "xqueue: a hold outlived its limit; the queue runs on out of order");
                }
                Some(_) => {}
            }
        }
        let held: Vec<QueueId> = st.model.holds().iter().map(|h| h.0).collect();
        st.since.retain(|q, _| held.contains(q));
        self.publish(st);
    }
}

/// What a submission retired now must see [`passed`] before it is freed (0 =
/// nothing held).
pub fn gate() -> u64 {
    GATE.load(Relaxed)
}

/// Whether every backlog submission up to `gate` has been issued.
pub fn passed(gate: u64) -> bool {
    gate == 0 || OLDEST.load(Relaxed) > gate
}

/// The counters (`xqueue.*` in `counters-*.json`).
pub fn counts() -> Vec<(&'static str, u64)> {
    let s = *STATS.lock();
    vec![
        ("signals", s.signals),
        ("waits", s.waits),
        ("wait_before_signal", s.wait_before_signal),
        ("holds", s.holds),
        ("held_items", s.held_items),
        ("copy_submits_coalesced", COALESCED.load(Relaxed)),
        ("resolved_by_signal", s.resolved_by_signal),
        ("resolved_by_cpu", s.resolved_by_cpu),
        ("resolved_by_force", s.resolved_by_force),
        ("unheld_waits", s.unheld_waits),
        ("cross_waits", s.cross_waits),
        ("waits_elided", s.waits_elided),
        ("value_waits", s.value_waits),
        ("dropped_items", s.dropped_items),
        ("holding_now", HOLDING.load(Relaxed)),
        ("max_hold_us", MAX_HOLD_US.load(Relaxed)),
        ("present_waits", PRESENT_WAITS.load(Relaxed)),
        ("present_timeouts", PRESENT_TIMEOUTS.load(Relaxed)),
    ]
}

impl Live<crate::queue_issue::Pending> {
    pub(crate) fn submit_pending(
        &'static self,
        queue: QueueId,
        lane: QueueLane,
        value_wait: bool,
        payload: crate::queue_issue::Pending,
    ) -> Option<Ticket<crate::queue_issue::Pending>> {
        if !super::batch::enabled() || value_wait || !super::batch::eligible(&payload) {
            return self.submit(queue, lane, value_wait, payload);
        }
        let mut st = self.state.lock();
        if let Some(prev) = st.model.merge_tail(queue, lane, value_wait)
            && super::batch::eligible(prev)
            && prev.queue_kind == payload.queue_kind
        {
            // Already queued and kicked. No new epoch is needed: the old one
            // remains outstanding until the single combined ticket issues.
            super::batch::append(prev, payload);
            COALESCED.fetch_add(1, Relaxed);
            return None;
        }
        let admit = st.model.submit(queue, lane, value_wait, payload);
        self.kick(&st);
        match admit {
            Admit::Now(t) => Some(t),
            Admit::Held => None,
        }
    }
}
