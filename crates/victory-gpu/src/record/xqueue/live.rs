//! The process's [`Model`]: the title's queue calls in, a release worker
//! (`xqueue-release`) that issues backlogs once their holds end, and a poll of
//! held fences (a title may move a fence by writing its memory, which no call
//! tells us about).
//!
//! Lock order: the model's lock is a leaf. Nothing else is taken under it; a
//! ticket is issued, and a fence told, with it let go.

use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use super::model::{Admit, Callback, FenceId, Model, Next, Point, QueueId, Stats, Ticket, Told};
use crate::record::submit2::QueueLane;

mod hold_clock;
mod labels;
mod poll;
mod present;
mod release;
mod submit;

pub use submit::{async_on, async_present_on};
#[cfg(test)]
pub(super) use submit::Mode;

/// How often held fences are read while a queue is held.
const POLL: Duration = Duration::from_millis(1);

/// One hold (not a queue's run of holds: `hold_clock`) older than this is
/// ended without its fence (a fence moved by a path nothing tells, or a title that would deadlock on the console): the run goes
/// on, out of order, and says so (`xqueue.resolved_by_force`).
#[inline]
fn hold_limit() -> Duration {
    static MS: AtomicU64 = AtomicU64::new(u64::MAX);
    let ms = MS.load(Relaxed);
    Duration::from_millis(if ms != u64::MAX { ms } else { init_hold_limit(&MS) })
}

#[cold]
fn init_hold_limit(slot: &AtomicU64) -> u64 {
    let ms = std::env::var("VICTORY_QUEUE_HOLD_MAX_MS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(2000u64)
        .min(u64::MAX - 1);
    slot.store(ms, Relaxed);
    ms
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
/// Time a present spent waiting for its queue's backlog (`present`).
static PRESENT_WAIT_US: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);

struct AtomicStats {
    signals: AtomicU64,
    waits: AtomicU64,
    wait_before_signal: AtomicU64,
    holds: AtomicU64,
    held_items: AtomicU64,
    resolved_by_signal: AtomicU64,
    resolved_by_cpu: AtomicU64,
    resolved_by_force: AtomicU64,
    unheld_waits: AtomicU64,
    cross_waits: AtomicU64,
    waits_elided: AtomicU64,
    value_waits: AtomicU64,
    dropped_items: AtomicU64,
}

impl AtomicStats {
    const fn new() -> Self {
        Self {
            signals: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_before_signal: AtomicU64::new(0),
            holds: AtomicU64::new(0),
            held_items: AtomicU64::new(0),
            resolved_by_signal: AtomicU64::new(0),
            resolved_by_cpu: AtomicU64::new(0),
            resolved_by_force: AtomicU64::new(0),
            unheld_waits: AtomicU64::new(0),
            cross_waits: AtomicU64::new(0),
            waits_elided: AtomicU64::new(0),
            value_waits: AtomicU64::new(0),
            dropped_items: AtomicU64::new(0),
        }
    }

    fn store(&self, s: Stats) {
        self.signals.store(s.signals, Relaxed);
        self.waits.store(s.waits, Relaxed);
        self.wait_before_signal.store(s.wait_before_signal, Relaxed);
        self.holds.store(s.holds, Relaxed);
        self.held_items.store(s.held_items, Relaxed);
        self.resolved_by_signal.store(s.resolved_by_signal, Relaxed);
        self.resolved_by_cpu.store(s.resolved_by_cpu, Relaxed);
        self.resolved_by_force.store(s.resolved_by_force, Relaxed);
        self.unheld_waits.store(s.unheld_waits, Relaxed);
        self.cross_waits.store(s.cross_waits, Relaxed);
        self.waits_elided.store(s.waits_elided, Relaxed);
        self.value_waits.store(s.value_waits, Relaxed);
        self.dropped_items.store(s.dropped_items, Relaxed);
    }

    fn load(&self) -> Stats {
        Stats {
            signals: self.signals.load(Relaxed),
            waits: self.waits.load(Relaxed),
            wait_before_signal: self.wait_before_signal.load(Relaxed),
            holds: self.holds.load(Relaxed),
            held_items: self.held_items.load(Relaxed),
            resolved_by_signal: self.resolved_by_signal.load(Relaxed),
            resolved_by_cpu: self.resolved_by_cpu.load(Relaxed),
            resolved_by_force: self.resolved_by_force.load(Relaxed),
            unheld_waits: self.unheld_waits.load(Relaxed),
            cross_waits: self.cross_waits.load(Relaxed),
            waits_elided: self.waits_elided.load(Relaxed),
            value_waits: self.value_waits.load(Relaxed),
            dropped_items: self.dropped_items.load(Relaxed),
        }
    }
}

static STATS: AtomicStats = AtomicStats::new();

/// `VICTORY_XQUEUE_FAST_WAKE` (default ON, `=0` reverts): skip spurious `Condvar::notify_one()`
/// syscalls when no waiter is parked on `wake`/`poll_wake`, and wake the release worker whenever
/// `has_ready()` is true after polling.
#[inline]
pub(super) fn fast_wake_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_default_on(&ON, "VICTORY_XQUEUE_FAST_WAKE"),
    }
}

/// `VICTORY_XQUEUE_SHRINK` (default ON, `=0` reverts): shrink idle/evicted `xqueue` containers
/// (`backlog`, `ready`, `fences`, `clocks`) back from high-water spikes.
#[inline]
pub(super) fn shrink_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_default_on(&ON, "VICTORY_XQUEUE_SHRINK"),
    }
}

/// `VICTORY_XQUEUE_TRIM` (default ON, `=0` reverts): run rate-limited
/// `victory_core::arena::trim_thread_soon()` when `xqueue-release` drains to idle so its
/// thread-local mimalloc heap does not retain peak burst segments.
#[inline]
pub(super) fn xqueue_trim_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_default_on(&ON, "VICTORY_XQUEUE_TRIM"),
    }
}

#[cold]
fn init_default_on(slot: &std::sync::atomic::AtomicU8, name: &str) -> bool {
    let on = !std::env::var(name).is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

struct State<P> {
    model: Model<P>,
    clocks: hold_clock::Clocks,
    space_waiters: usize,
    drained_waiters: usize,
    wake_waiters: usize,
    poll_waiters: usize,
    published_stats: Option<Stats>,
    published_lstats: Option<super::model::LabelStats>,
}

impl<P> State<P> {
    fn new(model: Model<P>) -> Self {
        State {
            model,
            clocks: Default::default(),
            space_waiters: 0,
            drained_waiters: 0,
            wake_waiters: 0,
            poll_waiters: 0,
            published_stats: None,
            published_lstats: None,
        }
    }
}

/// Looks at what is queued behind the submission of a queue that the worker is about to issue, under the
/// model's lock (so it only marks), and answers what to do about it once the lock is let go (`crate::ahead`).
pub(crate) type Look<P> = fn(&mut Model<P>, &mut Ticket<P>) -> Option<Box<dyn FnOnce()>>;

/// See the module doc. `issue` runs a ticket (and must call [`Live::issued`]);
/// `tell` tells a fence once the GPU passes a point.
pub struct Live<P: Send + 'static> {
    state: Mutex<State<P>>,
    wake: Condvar,
    /// Wakes the poll thread when a queue is held ([`poll`]).
    poll_wake: Condvar,
    poller_started: std::sync::Once,
    drained: Condvar,
    /// Signalled when a submission was issued: an async admission waits on it.
    space: Condvar,
    holds: bool,
    /// `VICTORY_LABEL_POINTS` (see `model::labels`).
    precise: bool,
    issue: fn(Ticket<P>),
    tell: fn(FenceId, u64, Point),
    started: std::sync::Once,
    look: std::sync::OnceLock<Look<P>>,
}

/// Waits for the model's lock are counted (`lock.xqueue.*`) and traced (`VICTORY_CRIT_PATH`).
static STATE_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("xqueue");

impl<P: Send + 'static> Live<P> {
    /// The model, locked.
    fn st(&self) -> MutexGuard<'_, State<P>> {
        STATE_LOCK.lock(&self.state)
    }

    pub fn new(holds: bool, issue: fn(Ticket<P>), tell: fn(FenceId, u64, Point)) -> Self {
        let mut m = Model::new();
        m.set_precise(label_points_on());
        m.set_label_wait(label_wait_on());
        m.set_shrink(shrink_on());
        Live {
            state: Mutex::new(State::new(m)),
            wake: Condvar::new(),
            poll_wake: Condvar::new(),
            poller_started: std::sync::Once::new(),
            drained: Condvar::new(),
            space: Condvar::new(),
            holds,
            precise: label_points_on(),
            issue,
            tell,
            started: std::sync::Once::new(),
            look: std::sync::OnceLock::new(),
        }
    }

    /// The worker calls `look` with every submission it is about to issue.
    pub(crate) fn look_ahead_with(&self, look: Look<P>) {
        let _ = self.look.set(look);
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
        let mut st = self.st();
        let released = st.model.label_issued(fence, value, point);
        LABEL_POINTS.fetch_add(1, Relaxed);
        LABEL_RELEASED.fetch_add(released, Relaxed);
        if released > 0 {
            released_now();
            self.kick(&mut st);
        }
    }

    fn publish(&self, st: &mut MutexGuard<'_, State<P>>) -> (u64, u64) {
        let prev_holding = HOLDING.load(Relaxed);
        let holding = st.model.hold_count() as u64;
        if holding != prev_holding {
            HOLDING.store(holding, Relaxed);
        }
        let gate = st.model.gate();
        if GATE.load(Relaxed) != gate {
            GATE.store(gate, Relaxed);
        }
        let oldest = st.model.oldest_outstanding();
        if OLDEST.load(Relaxed) != oldest {
            OLDEST.store(oldest, Relaxed);
        }
        let fast = fast_wake_on();
        let stats = st.model.stats;
        if !fast || st.published_stats != Some(stats) {
            STATS.store(stats);
            st.published_stats = Some(stats);
        }
        let lstats = st.model.labels;
        if !fast || st.published_lstats != Some(lstats) {
            labels::LSTATS.store(lstats);
            st.published_lstats = Some(lstats);
        }
        (prev_holding, holding)
    }

    fn kick(&'static self, st: &mut MutexGuard<'_, State<P>>) {
        let (prev_holding, holding) = self.publish(st);
        let fast = fast_wake_on();
        if holding > 0 && poll::thread_on() && (prev_holding == 0 || holding > prev_holding) {
            // Started with the first hold, not at the worker's next idle: the worker may be inside a submission.
            self.start_poller();
            if !fast || st.poll_waiters > 0 {
                self.poll_wake.notify_one();
            }
        }
        if st.model.has_ready() || (!poll::thread_on() && holding > 0) {
            self.start();
            if !fast || st.wake_waiters > 0 {
                self.wake.notify_one();
            }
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
        let mut st = self.st();
        let admit = st.model.submit(queue, lane, value_wait, payload);
        self.kick(&mut st);
        match admit {
            Admit::Now(t) => Some(t),
            Admit::Held => None,
        }
    }

    /// Runs `f` in order with `queue`'s submissions (`VICTORY_SUBMIT_ASYNC`): at once, on this thread,
    /// with the queue's position when nothing is in front of it, else from the release worker once
    /// everything before it was issued. The point is where the queue stands then.
    pub fn run_after(&'static self, queue: QueueId, f: impl FnOnce(Point) + Send + 'static) {
        let mut st = self.st();
        match st.model.run_after(queue, Callback::new(f)) {
            Some(callback) => {
                let point = st.model.pos(queue);
                drop(st);
                callback.call(point);
            }
            None => self.kick(&mut st),
        }
    }

    /// A ticket's submission went out as `value` (`None`: it failed).
    pub fn issued(&'static self, queue: QueueId, lane: QueueLane, epoch: u64, waits: Point, value: Option<u64>) {
        let mut st = self.st();
        st.model.issued(queue, lane, epoch, waits, value);
        if st.space_waiters > 0 {
            self.space.notify_all();
        }
        self.kick(&mut st);
    }

    /// `Signal`: `Told::Now` = tell the fence (at once or when the GPU passes the point).
    pub fn signal(&'static self, queue: QueueId, fence: FenceId, value: u64) -> Told {
        let mut st = self.st();
        let told = st.model.signal(queue, fence, value);
        self.kick(&mut st);
        told
    }

    /// Where `queue` stands (see `Model::position`): `None` while it is held.
    pub fn position(&self, queue: QueueId) -> Option<Point> {
        self.st().model.position(queue)
    }

    /// `Wait`, the fence holding `cpu` now.
    pub fn wait(&'static self, queue: QueueId, fence: FenceId, value: u64, cpu: u64) {
        let mut st = self.st();
        // A label's writer that is not recorded yet: hold, `label_written` or the next poll ends it.
        let cpu = if self.precise && self.holds && labels::unattributed(fence) { 0 } else { cpu };
        if st.model.wait(queue, fence, value, cpu, self.holds) {
            let hold = st.model.hold_id(queue);
            st.clocks.see(queue, hold, Instant::now());
        }
        self.kick(&mut st);
    }

    /// A fence reached `value` on the CPU (a set, a told signal, a write).
    pub fn cpu_reached(&'static self, fence: FenceId, value: u64) {
        if HOLDING.load(Relaxed) == 0 {
            return;
        }
        let mut st = self.st();
        if st.model.cpu_reached(fence, value) > 0 {
            released_now();
            self.kick(&mut st);
        }
    }

    /// The graphics lane waited for compute `value` outside a ticket.
    pub fn note_lane_waited(&self, lane: QueueLane, value: u64) {
        self.st().model.note_lane_waited(lane, value);
    }

    /// The highest value issued on `lane`.
    pub fn lane_issued(&self, lane: QueueLane) -> u64 {
        self.st().model.lane_issued(lane)
    }

    pub fn forget_queue(&self, queue: QueueId) {
        let mut st = self.st();
        let dropped = st.model.forget_queue(queue);
        st.clocks.forget(queue);
        if dropped > 0 {
            tracing::warn!(dropped, "xqueue: a queue was released with work held behind a wait; it never runs");
        }
        self.publish(&mut st);
        if st.space_waiters > 0 {
            self.space.notify_all();
        }
    }

    pub fn forget_fence(&'static self, fence: FenceId) {
        let mut st = self.st();
        st.model.forget_fence(fence);
        self.kick(&mut st);
    }

    fn worker(&'static self) {
        loop {
            let mut ahead = None;
            let next = {
                let mut st = self.st();
                let mut trimmed = false;
                loop {
                    if let Some(mut n) = st.model.next() {
                        if let (Some(look), Next::Issue(t)) = (self.look.get(), &mut n) {
                            ahead = look(&mut st.model, t);
                        }
                        self.publish(&mut st);
                        picked_up();
                        break n;
                    }
                    if st.drained_waiters > 0 {
                        self.drained.notify_all();
                    }
                    if !st.model.has_holds() {
                        let shrink = st.model.shrink_enabled();
                        st.clocks.idle(shrink);
                        st.model.shrink_idle();
                    }
                    if !trimmed && xqueue_trim_on() && victory_core::arena::trim_thread_due() {
                        trimmed = true;
                        MutexGuard::unlocked(&mut st, victory_core::arena::trim_thread_soon);
                        // Re-check queue state after dropping the lock for mimalloc purge.
                        continue;
                    }
                    if !st.model.has_holds() {
                        st.wake_waiters += 1;
                        self.wake.wait(&mut st);
                        st.wake_waiters -= 1;
                        continue;
                    }
                    if poll::thread_on() {
                        // The poll thread reads the holds and wakes this one when one ends.
                        self.start_poller();
                        if !fast_wake_on() || st.poll_waiters > 0 {
                            self.poll_wake.notify_one();
                        }
                        // Bounded: a state change nobody kicked is seen within 20 ms.
                        st.wake_waiters += 1;
                        self.wake.wait_for(&mut st, Duration::from_millis(20));
                        st.wake_waiters -= 1;
                    } else {
                        st.wake_waiters += 1;
                        self.wake.wait_for(&mut st, POLL);
                        st.wake_waiters -= 1;
                        if self.poll(&mut st) && st.space_waiters > 0 {
                            self.space.notify_all();
                        }
                    }
                }
            };
            release::WORKER_BUSY.store(true, Relaxed);
            if let Some(begin) = ahead {
                begin();
            }
            match next {
                Next::Issue(t) => (self.issue)(t),
                Next::Tell { fence, value, point } => (self.tell)(fence, value, point),
                Next::Run(callback, point) => {
                    ASYNC_RUNS.fetch_add(1, Relaxed);
                    callback.call(point);
                }
            }
            release::WORKER_BUSY.store(false, Relaxed);
        }
    }

}

use release::{picked_up, released_now};
pub use labels::{Publishing, batch_labels_on, label_join_on, label_wait_on};
pub use present::present_defer_on;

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
    let s = STATS.load();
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
        ("present_wait_us", PRESENT_WAIT_US.load(Relaxed)),
        ("present_wait_max_us", PRESENT_WAIT_MAX_US.load(Relaxed)),
    ]
    .into_iter()
    .chain(present::counts())
    .chain(labels::counts())
    .chain(release::counts())
    .chain(hold_clock::counts())
    .collect()
}

/// Whether label points are on (`VICTORY_LABEL_JOIN`, default on; see `model::labels`): a title value wait
/// follows the point of the write that meets it, not everything the other lane issued.
pub fn label_points_on() -> bool {
    labels::label_join_on()
}

/// A wait already met on the CPU was joined to its label's point instead of being skipped.
pub(crate) fn note_label_joined() {
    LABEL_JOINED.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod atomic_stats_tests {
    use super::*;

    #[test]
    fn atomic_stats_roundtrip_all_fields() {
        let s = Stats {
            signals: 1,
            waits: 2,
            wait_before_signal: 3,
            holds: 4,
            held_items: 5,
            resolved_by_signal: 6,
            resolved_by_cpu: 7,
            resolved_by_force: 8,
            unheld_waits: 9,
            cross_waits: 10,
            waits_elided: 11,
            value_waits: 12,
            dropped_items: 13,
        };
        let a = AtomicStats::new();
        a.store(s);
        assert_eq!(a.load(), s);
    }

    #[test]
    fn atomic_label_stats_roundtrip_all_fields() {
        let s = super::super::model::LabelStats {
            gpu_waits: 1,
            holds_wide: 2,
            holds_fence: 3,
            holds_off: 4,
            holds_no_writer: 5,
            holds_value_pending: 6,
            resolved_at_wait: 7,
            evicted: 8,
        };
        let a = labels::AtomicLabelStats::new();
        a.store(s);
        let got = a.load();
        assert_eq!(got.gpu_waits, 1);
        assert_eq!(got.holds_wide, 2);
        assert_eq!(got.holds_fence, 3);
        assert_eq!(got.holds_off, 4);
        assert_eq!(got.holds_no_writer, 5);
        assert_eq!(got.holds_value_pending, 6);
        assert_eq!(got.resolved_at_wait, 7);
        assert_eq!(got.evicted, 8);
    }

    #[test]
    fn model_hold_and_ready_helpers_match_holds_vec() {
        let mut m: Model<u8> = Model::new();
        assert!(!m.has_holds());
        assert_eq!(m.hold_count(), 0);
        assert!(!m.is_held(1));
        assert!(!m.has_ready());

        assert!(m.wait(1, 100, 5, 0, true));
        assert!(m.has_holds());
        assert_eq!(m.hold_count(), 1);
        assert!(m.is_held(1));
        assert!(!m.is_held(2));
        assert_eq!(m.holds().len(), 1);

        assert!(matches!(m.submit(1, QueueLane::Graphics, false, 7), Admit::Held));
        assert!(!m.has_ready());
        assert_eq!(m.cpu_reached(100, 5), 1);
        assert!(!m.has_holds());
        assert_eq!(m.hold_count(), 0);
        assert!(!m.is_held(1));
        assert!(m.has_ready());
    }
}
