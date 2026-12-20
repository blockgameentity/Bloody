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

use super::model::{Admit, Callback, FenceId, Model, Next, Point, QueueId, Stats, Ticket, Told};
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
static MERGED: AtomicU64 = AtomicU64::new(0);
static MERGED_LISTS: AtomicU64 = AtomicU64::new(0);
/// [`Model::gate`] and [`Model::oldest_outstanding`], mirrored for `crate::remap`.
static GATE: AtomicU64 = AtomicU64::new(0);
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);
static MAX_HOLD_US: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAITS: AtomicU64 = AtomicU64::new(0);
static PRESENT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static ASYNC_SUBMITS: AtomicU64 = AtomicU64::new(0);
static ASYNC_BLOCKS: AtomicU64 = AtomicU64::new(0);
static ASYNC_BLOCK_US: AtomicU64 = AtomicU64::new(0);
static ASYNC_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static ASYNC_MAX_UNISSUED: AtomicU64 = AtomicU64::new(0);
static ASYNC_MAX_WEIGHT: AtomicU64 = AtomicU64::new(0);
static ASYNC_RUNS: AtomicU64 = AtomicU64::new(0);
static LABEL_POINTS: AtomicU64 = AtomicU64::new(0);
static LABEL_RELEASED: AtomicU64 = AtomicU64::new(0);
static LABEL_JOINED: AtomicU64 = AtomicU64::new(0);
/// Holds the 1 ms poll ended (the fence moved with no call or label write telling us), and their age.
static POLL_RESOLVED: AtomicU64 = AtomicU64::new(0);
static POLL_AGE_US: AtomicU64 = AtomicU64::new(0);
/// A hold ended at this `mono::ns` and no worker has picked the released work up yet (0 = none); the
/// worker's pick-up delay is the lag between a hold ending and the held submission being issued.
static RELEASE_AT: AtomicU64 = AtomicU64::new(0);
static RELEASE_N: AtomicU64 = AtomicU64::new(0);
static RELEASE_LAG_US: AtomicU64 = AtomicU64::new(0);
static RELEASE_LAG_MAX_US: AtomicU64 = AtomicU64::new(0);
/// Time a present spent waiting for its queue's backlog (`present`).
static PRESENT_WAIT_US: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);

/// A hold ended just now: the release worker's pick-up delay starts.
fn released_now() {
    let _ = RELEASE_AT.compare_exchange(0, crate::mono::ns(), Relaxed, Relaxed);
}

/// The release worker picked work up: the delay since a hold ended, once per ending.
fn picked_up() {
    let at = RELEASE_AT.swap(0, Relaxed);
    if at != 0 {
        let us = crate::mono::ns().saturating_sub(at) / 1000;
        RELEASE_N.fetch_add(1, Relaxed);
        RELEASE_LAG_US.fetch_add(us, Relaxed);
        RELEASE_LAG_MAX_US.fetch_max(us, Relaxed);
    }
}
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
    /// Signalled when a submission was issued: an async admission waits on it.
    space: Condvar,
    holds: bool,
    /// `VICTORY_LABEL_POINTS` (see `model::labels`).
    precise: bool,
    issue: fn(Ticket<P>),
    tell: fn(FenceId, u64, Point),
    started: std::sync::Once,
}

impl<P: Send + 'static> Live<P> {
    pub fn new(holds: bool, issue: fn(Ticket<P>), tell: fn(FenceId, u64, Point)) -> Self {
        Live {
            state: Mutex::new(State { model: { let mut m = Model::new(); m.set_precise(label_points_on()); m }, since: HashMap::new() }),
            wake: Condvar::new(),
            drained: Condvar::new(),
            space: Condvar::new(),
            holds,
            precise: label_points_on(),
            issue,
            tell,
            started: std::sync::Once::new(),
        }
    }

    /// Whether `Wait`s may hold.
    pub fn holds(&self) -> bool {
        self.holds
    }

    /// Whether value waits follow label points (`VICTORY_LABEL_POINTS=1`).
    pub fn precise(&self) -> bool {
        self.precise
    }

    /// The submission that wrote label `fence := value` was issued at `point` (`VICTORY_LABEL_POINTS`):
    /// holds the write meets end carrying it, later waits on the label join it.
    pub fn label_issued(&'static self, fence: FenceId, value: u64, point: Point) {
        if !self.precise {
            return;
        }
        let mut st = self.state.lock();
        let released = st.model.label_issued(fence, value, point);
        LABEL_POINTS.fetch_add(1, Relaxed);
        LABEL_RELEASED.fetch_add(released, Relaxed);
        if released > 0 {
            released_now();
            self.kick(&st);
        }
    }


    fn publish(&self, st: &MutexGuard<'_, State<P>>) {
        HOLDING.store(st.model.holds().len() as u64, Relaxed);
        GATE.store(st.model.gate(), Relaxed);
        OLDEST.store(st.model.oldest_outstanding(), Relaxed);
        *STATS.lock() = st.model.stats;
    }

    fn kick(&'static self, st: &MutexGuard<'_, State<P>>) {
        self.publish(st);
        self.space.notify_all();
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

    /// Runs `f` in order with `queue`'s submissions (`VICTORY_SUBMIT_ASYNC`): at once, on this thread,
    /// with the queue's position when nothing is in front of it, else from the release worker once
    /// everything before it was issued. The point is where the queue stands then.
    pub fn run_after(&'static self, queue: QueueId, f: impl FnOnce(Point) + Send + 'static) {
        let mut st = self.state.lock();
        match st.model.run_after(queue, Callback::new(f)) {
            Some(callback) => {
                let point = st.model.pos(queue);
                drop(st);
                callback.call(point);
            }
            None => self.kick(&st),
        }
    }

    /// Waits (bounded) until an async submission of `weight` slices fits under the caps, so the
    /// title cannot run so far ahead of the issue that it laps the root-parameter ring.
    fn admit(&self, st: &mut MutexGuard<'_, State<P>>, weight: u64) {
        let (max_subs, max_weight) = async_caps();
        let (n, w) = st.model.unissued();
        ASYNC_MAX_UNISSUED.fetch_max(n + 1, Relaxed);
        ASYNC_MAX_WEIGHT.fetch_max(w.saturating_add(weight), Relaxed);
        if !st.model.over_cap(weight, max_subs, max_weight) {
            return;
        }
        ASYNC_BLOCKS.fetch_add(1, Relaxed);
        let began = Instant::now();
        // A held queue's backlog is what is in the way when a *later* submission of this very thread
        // would lift the hold (a label it writes): wait only briefly then, and go over the cap.
        let limit = if st.model.holds().is_empty() { Duration::from_millis(2000) } else { Duration::from_millis(20) };
        let deadline = began + limit;
        while st.model.over_cap(weight, max_subs, max_weight) {
            if self.space.wait_until(st, deadline).timed_out() {
                ASYNC_TIMEOUTS.fetch_add(1, Relaxed);
                break;
            }
        }
        ASYNC_BLOCK_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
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
            released_now();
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
            let began = Instant::now();
            while st.model.busy(queue) {
                if self.drained.wait_until(&mut st, deadline).timed_out() {
                    PRESENT_TIMEOUTS.fetch_add(1, Relaxed);
                    break;
                }
            }
            let us = began.elapsed().as_micros() as u64;
            PRESENT_WAIT_US.fetch_add(us, Relaxed);
            PRESENT_WAIT_MAX_US.fetch_max(us, Relaxed);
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
        let st = self.state.lock();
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
        self.space.notify_all();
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
                        picked_up();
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
                Next::Run(callback, point) => {
                    ASYNC_RUNS.fetch_add(1, Relaxed);
                    callback.call(point);
                }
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
                    if st.model.cpu_reached(f, c) > 0 {
                        POLL_RESOLVED.fetch_add(1, Relaxed);
                        POLL_AGE_US.fetch_add(age.as_micros() as u64, Relaxed);
                        released_now();
                    }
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

/// The oldest backlog epoch not yet issued (`u64::MAX` = none): it moves up as the backlog is issued, so a
/// waiter for [`passed`] can tell a backlog that drains from one that stands still behind a hold.
pub fn oldest() -> u64 {
    OLDEST.load(Relaxed)
}

/// Title-queue holds open now (a queue held behind a `Wait` whose fence has not moved).
pub fn holding() -> u64 {
    HOLDING.load(Relaxed)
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
        ("submits_merged", MERGED.load(Relaxed)),
        ("submit_lists_merged", MERGED_LISTS.load(Relaxed)),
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
        ("async_submits", ASYNC_SUBMITS.load(Relaxed)),
        ("async_admit_blocks", ASYNC_BLOCKS.load(Relaxed)),
        ("async_admit_block_us", ASYNC_BLOCK_US.load(Relaxed)),
        ("async_admit_timeouts", ASYNC_TIMEOUTS.load(Relaxed)),
        ("async_max_unissued", ASYNC_MAX_UNISSUED.load(Relaxed)),
        ("async_max_unissued_slices", ASYNC_MAX_WEIGHT.load(Relaxed)),
        ("async_runs", ASYNC_RUNS.load(Relaxed)),
        ("label_points", LABEL_POINTS.load(Relaxed)),
        ("label_released", LABEL_RELEASED.load(Relaxed)),
        ("label_joined", LABEL_JOINED.load(Relaxed)),
        ("poll_resolved", POLL_RESOLVED.load(Relaxed)),
        ("poll_resolved_age_us", POLL_AGE_US.load(Relaxed)),
        ("release_n", RELEASE_N.load(Relaxed)),
        ("release_lag_us", RELEASE_LAG_US.load(Relaxed)),
        ("release_lag_max_us", RELEASE_LAG_MAX_US.load(Relaxed)),
        ("present_wait_us", PRESENT_WAIT_US.load(Relaxed)),
        ("present_wait_max_us", PRESENT_WAIT_MAX_US.load(Relaxed)),
    ]
}

/// `VICTORY_SUBMIT_ASYNC=1` (off): the title's `ExecuteCommandLists` queues the submission and
/// returns; the release worker issues it, in order, so the title's own work overlaps the slot wait
/// instead of standing in it. Off whenever a diagnostic reads state at the call (frame capture and
/// dump, the isolator, serial fences).
pub fn async_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SUBMIT_ASYNC").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true")))
        && !crate::framecap::armed()
        && !crate::frame_dump::enabled()
        && !crate::isolator::active()
        && !crate::fence_serial::on()
}

/// `VICTORY_SUBMIT_ASYNC_PRESENT=0` keeps a present synchronous with `VICTORY_SUBMIT_ASYNC=1`: it then
/// waits for its queue's backlog to be issued (at the GPU's pace), which puts the presenting thread back
/// in the wait the async submit removed. Default on with the async submit.
pub fn async_present_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    async_on() && *ON.get_or_init(|| std::env::var("VICTORY_SUBMIT_ASYNC_PRESENT").map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false")))
}

/// Caps on what the title may run ahead by: `(unissued submissions, their root-parameter slices)`.
/// Slices are a quarter of the 65,536-slice ring by default; submissions stay under the
/// `remap` margin for unbinds (`MARGIN / 2`).
fn async_caps() -> (u64, u64) {
    static CAPS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *CAPS.get_or_init(|| {
        let var = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v > 0).unwrap_or(default);
        (var("VICTORY_SUBMIT_ASYNC_MAX_SUBS", 64).min(100), var("VICTORY_SUBMIT_ASYNC_MAX_SLICES", 16384))
    })
}

/// What `submit_pending` may do with a new submission besides issuing it: the process's switches,
/// or a test's.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mode {
    /// `VICTORY_SUBMIT_ASYNC`: queue every submission for the release worker.
    pub asynchronous: bool,
    /// `VICTORY_SUBMIT_COALESCE`: pair adjacent copy-only submissions.
    pub copy_coalesce: bool,
    /// `VICTORY_SUBMIT_MERGE`: join adjacent unissued submissions of a queue.
    pub merge: bool,
    /// The most lists a merged submission holds.
    pub max_lists: usize,
}

impl Mode {
    fn process() -> Mode {
        Mode {
            asynchronous: async_on(),
            copy_coalesce: super::batch::enabled(),
            merge: super::batch::merge_enabled(),
            max_lists: super::batch::merge_max_lists(),
        }
    }
}

impl Live<crate::queue_issue::Pending> {
    /// `Some` = issue it now on this thread; `None` = queued (behind a hold, a backlog, merged into
    /// the tail's ticket, or, with [`async_on`], always).
    pub(crate) fn submit_pending(
        &'static self,
        queue: QueueId,
        lane: QueueLane,
        value_wait: bool,
        payload: crate::queue_issue::Pending,
    ) -> Option<Ticket<crate::queue_issue::Pending>> {
        self.submit_pending_in(Mode::process(), queue, lane, value_wait, payload)
    }

    /// [`submit_pending`](Self::submit_pending) under an explicit `mode` (the process's, or a test's).
    pub(super) fn submit_pending_in(
        &'static self,
        mode: Mode,
        queue: QueueId,
        lane: QueueLane,
        value_wait: bool,
        payload: crate::queue_issue::Pending,
    ) -> Option<Ticket<crate::queue_issue::Pending>> {
        let Mode { asynchronous, copy_coalesce, merge, max_lists } = mode;
        let copies = copy_coalesce && !value_wait && super::batch::eligible(&payload);
        let merging = merge && !value_wait;
        let mergeable = copies || merging;
        if !asynchronous && !mergeable {
            return self.submit(queue, lane, value_wait, payload);
        }
        let weight = payload.slices.len() as u64 + 1;
        let mut st = self.state.lock();
        if asynchronous {
            self.admit(&mut st, weight);
        }
        if mergeable
            && let Some(prev) = st.model.merge_tail(queue, lane, value_wait)
        {
            // Already queued and kicked. No new epoch is needed: the old one
            // remains outstanding until the single combined ticket issues.
            if copies && super::batch::eligible(prev) && prev.queue_kind == payload.queue_kind {
                super::batch::append(prev, payload);
                COALESCED.fetch_add(1, Relaxed);
                return None;
            }
            if merging && super::batch::mergeable(prev, &payload, max_lists) {
                MERGED.fetch_add(1, Relaxed);
                MERGED_LISTS.fetch_add(payload.streams.len() as u64, Relaxed);
                super::batch::append_merged(prev, payload);
                return None;
            }
        }
        if asynchronous {
            ASYNC_SUBMITS.fetch_add(1, Relaxed);
            st.model.submit_deferred(queue, lane, value_wait, payload, weight);
            self.kick(&st);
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

#[cfg(test)]
impl<P: Send + 'static> Live<P> {
    /// The tail submission of `queue`'s backlog, read through `f` (tests).
    pub(super) fn with_tail<R>(&self, queue: QueueId, lane: QueueLane, f: impl FnOnce(&mut P) -> R) -> Option<R> {
        let mut st = self.state.lock();
        st.model.merge_tail(queue, lane, false).map(f)
    }
}

/// `VICTORY_LABEL_POINTS=1` (off): a title value wait follows the point of the write that meets it, not
/// everything the other lane issued (`model::labels`). Only changes anything with two lanes
/// (`VICTORY_ASYNC_COMPUTE=1`); a single lane is in order anyway.
pub fn label_points_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_LABEL_POINTS").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        if on {
            tracing::info!("VICTORY_LABEL_POINTS=1: value waits follow the point of the label write that meets them");
        }
        on
    })
}

/// A wait already met on the CPU was joined to its label's point instead of being skipped.
pub(crate) fn note_label_joined() {
    LABEL_JOINED.fetch_add(1, Relaxed);
}
