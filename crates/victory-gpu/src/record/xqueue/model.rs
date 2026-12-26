//! The cross-queue model: the title's queues and fences, and the two Vulkan
//! lanes, as one state machine with no device in it.
//!
//! Every position is a [`Point`]: one timeline value per lane (graphics,
//! compute). A title queue's `pos` is the point its next work must follow: its
//! own submissions on either lane, and every fence point it has waited for.
//! A `Signal(fence, v)` records `fence: v -> pos`; a `Wait(fence, v)` joins
//! the recorded point into `pos`. A submission on lane `L` waits on the other
//! lane only for `pos[other]`, and only when an earlier submission of `L` has
//! not already waited that far (the lane runs in order, so that wait covers
//! it). A point only ever holds values that were *issued*, so every GPU wait
//! names work already submitted: the wait graph is acyclic and the GPU always
//! makes progress.
//!
//! **Wait before Signal.** A `Wait` on a value no recorded `Signal` reaches
//! and the fence's CPU value has not reached either *holds* the queue: what it
//! is given next (submissions, signals, waits) goes into its backlog, in
//! order, and nothing blocks. The hold ends when a `Signal` of that fence to a
//! value at least as high is recorded on another queue (its point is joined),
//! or when the fence reaches the value on the CPU ([`Model::cpu_reached`]: a
//! CPU `Signal`, a bottom-of-pipe write, a poll); then the backlog is handed
//! out by [`Model::next`] in order (a later `Wait` in it may hold again). A
//! held queue holds no other queue: its pending `Signal`s are simply not
//! recorded yet, as on the console, where they have not executed yet.
//!
//! Backlog submissions get an *epoch*; [`Model::gate`] and [`Model::passed`]
//! say when everything queued up to a moment has been issued (what
//! `crate::remap` needs before it frees a buffer a held list names).

use std::collections::{BTreeMap, VecDeque};

use rustc_hash::FxHashMap;

use super::super::submit2::QueueLane;

/// Every hold, `(queue, fence, value)`: inline, the poll thread reads it every 250 us.
pub type Holds = smallvec::SmallVec<[(QueueId, FenceId, u64); 8]>;

/// One timeline value per lane: `[graphics, compute]`.
pub type Point = [u64; 2];
/// A title queue (its object address).
pub type QueueId = usize;
/// A title fence (its object address).
pub type FenceId = usize;

/// Signal points kept per fence; older ones fold into the fence's floor.
const POINTS_PER_FENCE: usize = 64;

/// The later of two points, lane by lane.
pub fn join(a: Point, b: Point) -> Point {
    [a[0].max(b[0]), a[1].max(b[1])]
}

/// What a title queue was given while it was held.
#[derive(Debug)]
pub enum Item<P> {
    Submit { lane: QueueLane, value_wait: bool, payload: P, epoch: u64 },
    /// Runs in order with the submissions around it (`VICTORY_SUBMIT_ASYNC': a present, a held write).
    Run(Callback),
    Signal { fence: FenceId, value: u64 },
    Wait { fence: FenceId, value: u64 },
}

/// A submission to issue now: on `lane`, after `waits` (0 = none for a lane).
#[derive(Debug)]
pub struct Ticket<P> {
    pub queue: QueueId,
    pub lane: QueueLane,
    pub waits: Point,
    pub payload: P,
    /// 0 for a submission issued at its call, else its backlog epoch.
    pub epoch: u64,
}

/// The answer to a submission.
#[derive(Debug)]
pub enum Admit<P> {
    /// Issue it now, then call [`Model::issued`].
    Now(Ticket<P>),
    /// The queue is held: it went into the backlog.
    Held,
}

/// The answer to a `Signal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Told {
    /// The queue is held: the fence is told when the backlog reaches it.
    Held,
    /// Recorded: the fence may be told once the GPU has passed `point`.
    Now { point: Point },
}

/// What the release worker does next.
#[derive(Debug)]
pub enum Next<P> {
    Issue(Ticket<P>),
    /// An ordered callback reached the front of its queue; `Point` is where the queue stands.
    Run(Callback, Point),
    /// A held `Signal` was recorded: tell the fence once the GPU passes `point`.
    Tell { fence: FenceId, value: u64, point: Point },
}

/// What happened so far, for the counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub signals: u64,
    pub waits: u64,
    /// Waits on a value nothing had signalled yet (held, or skipped when holds are off).
    pub wait_before_signal: u64,
    pub holds: u64,
    pub held_items: u64,
    pub resolved_by_signal: u64,
    pub resolved_by_cpu: u64,
    pub resolved_by_force: u64,
    /// Waits that were not held because holds are off (single-lane default).
    pub unheld_waits: u64,
    pub cross_waits: u64,
    pub waits_elided: u64,
    pub value_waits: u64,
    pub dropped_items: u64,
}

#[derive(Default)]
struct Lane {
    issued: u64,
    /// The other lane's value this lane has already waited for.
    after: u64,
    /// Its own value a submission of this lane waited for (a joined label, see `labels`).
    own_after: u64,
}

struct Queue<P> {
    pos: Point,
    hold: Option<(FenceId, u64)>,
    /// The number of the hold in `hold` (`Model::hold_id`).
    hold_id: u64,
    backlog: VecDeque<Item<P>>,
    issuing: bool,
    ready: bool,
    /// The part of `pos` that came from label writes (`labels`): what the next submission waits on the GPU.
    lbl: Point,
}

impl<P> Default for Queue<P> {
    fn default() -> Self {
        Queue { pos: [0, 0], hold: None, hold_id: 0, backlog: VecDeque::new(), issuing: false, ready: false, lbl: [0, 0] }
    }
}

impl<P> Queue<P> {
    fn busy(&self) -> bool {
        self.hold.is_some() || self.issuing || !self.backlog.is_empty()
    }
}

#[derive(Default)]
struct Fence {
    points: BTreeMap<u64, Point>,
    floor: Point,
    cpu: u64,
}

/// High-water-mark shrink thresholds for `xqueue` containers (`VICTORY_XQUEUE_SHRINK`).
const BACKLOG_SHRINK_CAP: usize = 64;
const BACKLOG_KEEP: usize = 16;
const READY_SHRINK_CAP: usize = 64;
const READY_KEEP: usize = 16;
const FENCE_SHRINK_CAP: usize = 4096;
const FENCE_KEEP_MIN: usize = 1024;

/// See the module doc.
pub struct Model<P> {
    lanes: [Lane; 2],
    queues: FxHashMap<QueueId, Queue<P>>,
    fences: FxHashMap<FenceId, Fence>,
    ready: VecDeque<QueueId>,
    /// One ordered index for retirement gates and admission. None denotes an unweighted epoch.
    outstanding: BTreeMap<u64, Option<u64>>,
    next_epoch: u64,
    pub stats: Stats,
    /// Count and total weight of charged epochs (`async_issue`).
    unissued: (u64, u64),
    /// `VICTORY_LABEL_POINTS`: a value wait follows the points of the labels it waits for (see `labels`).
    precise: bool,
    /// `VICTORY_LABEL_JOIN_WAIT`: a joined label's point is also a GPU wait on its own lane.
    label_wait: bool,
    /// `VICTORY_XQUEUE_SHRINK`: shrink idle/evicted containers past high-water marks.
    shrink: bool,
    /// Number of queues with `hold.is_some()` (kept in sync at every hold transition).
    held_count: usize,
    /// What the label path did (`labels`).
    pub labels: labels::LabelStats,
}

impl<P> Default for Model<P> {
    fn default() -> Self {
        Model {
            lanes: [Lane::default(), Lane::default()],
            queues: FxHashMap::default(),
            fences: FxHashMap::default(),
            ready: VecDeque::new(),
            outstanding: BTreeMap::new(),
            next_epoch: 0,
            stats: Stats::default(),
            unissued: (0, 0),
            precise: false,
            label_wait: false,
            shrink: true,
            held_count: 0,
            labels: Default::default(),
        }
    }
}

impl<P> Model<P> {
    /// Enables or disables high-water-mark shrink-back for model containers.
    pub fn set_shrink(&mut self, on: bool) {
        self.shrink = on;
    }

    /// Whether high-water-mark shrink-back is enabled.
    pub fn shrink_enabled(&self) -> bool {
        self.shrink
    }

    fn shrink_fences_if_sparse(&mut self) {
        if !self.shrink {
            return;
        }
        let cap = self.fences.capacity();
        let len = self.fences.len();
        if cap > FENCE_SHRINK_CAP && len.saturating_mul(4) < cap {
            self.fences.shrink_to(len.max(FENCE_KEEP_MIN));
        }
    }

    /// Shrinks empty `backlog` / `ready` buffers that spiked above their high-water marks.
    pub(super) fn shrink_idle(&mut self) {
        if !self.shrink {
            return;
        }
        if self.ready.is_empty() && self.ready.capacity() > READY_SHRINK_CAP {
            self.ready.shrink_to(READY_KEEP);
        }
        for q in self.queues.values_mut() {
            if q.backlog.is_empty() && q.backlog.capacity() > BACKLOG_SHRINK_CAP {
                q.backlog.shrink_to(BACKLOG_KEEP);
            }
        }
    }

    /// Only the immediate tail can share its existing retirement epoch.
    /// When `self.precise` (`VICTORY_LABEL_JOIN`) is on, `value_wait` adds no wait
    /// in [`Model::ticket`], so `allow_value_wait` lets adjacent submits merge
    /// without crossing any `Wait`, `Signal`, or `Run` item.
    pub(super) fn merge_tail(&mut self, queue: QueueId, lane: QueueLane, value_wait: bool, allow_value_wait: bool) -> Option<(&mut P, &mut bool, u64)> {
        let ignore_vw = self.precise && allow_value_wait;
        if value_wait && !ignore_vw {
            return None;
        }
        match self.queues.get_mut(&queue)?.backlog.back_mut()? {
            Item::Submit { lane: prev, value_wait: prev_vw, payload, epoch }
                if *prev == lane && (ignore_vw || !*prev_vw) =>
            {
                Some((payload, prev_vw, *epoch))
            }
            _ => None,
        }
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// A submission of `queue` for `lane`. `value_wait`: the lists carry a
    /// console `WaitOnValue`, which orders after everything the other lane issued.
    pub fn submit(&mut self, queue: QueueId, lane: QueueLane, value_wait: bool, payload: P) -> Admit<P> {
        self.submit_weighted(queue, lane, value_wait, payload, 0)
    }

    /// [`Model::submit`] that counts a submission it has to queue as `weight` unissued slices (0 = not
    /// counted), so a present may be deferred behind it only while the backlog is small (`present_defer`).
    pub fn submit_weighted(&mut self, queue: QueueId, lane: QueueLane, value_wait: bool, payload: P, weight: u64) -> Admit<P> {
        let q = self.queues.entry(queue).or_default();
        if q.busy() {
            self.next_epoch += 1;
            let epoch = self.next_epoch;
            self.outstanding.insert(epoch, (weight > 0).then_some(weight));
            if weight > 0 {
                self.unissued.0 += 1;
                self.unissued.1 += weight;
            }
            q.backlog.push_back(Item::Submit { lane, value_wait, payload, epoch });
            self.stats.held_items += 1;
            return Admit::Held;
        }
        q.issuing = true;
        Admit::Now(self.ticket(queue, lane, value_wait, payload, 0))
    }

    fn ticket(&mut self, queue: QueueId, lane: QueueLane, value_wait: bool, payload: P, epoch: u64) -> Ticket<P> {
        let pos = self.queues.get(&queue).map_or([0, 0], |q| q.pos);
        let o = lane.other().index();
        let mut need = pos[o];
        if value_wait {
            self.stats.value_waits += 1;
            // Without label points the labels it waited for are unknown: follow all the other lane issued.
            if !self.precise {
                need = need.max(self.lanes[o].issued);
            }
        }
        let mut waits = [0, 0];
        if need > self.lanes[lane.index()].after {
            waits[o] = need;
            self.stats.cross_waits += 1;
        } else if need > 0 {
            self.stats.waits_elided += 1;
        }
        self.label_own_wait(queue, lane, &mut waits);
        Ticket { queue, lane, waits, payload, epoch }
    }

    /// The ticket's submission went to `lane` as `value` (`None`: it failed and
    /// nothing will run, so the queue's position stays).
    pub fn issued(&mut self, queue: QueueId, lane: QueueLane, epoch: u64, waits: Point, value: Option<u64>) {
        let (l, o) = (lane.index(), lane.other().index());
        if let Some(v) = value {
            self.lanes[l].issued = self.lanes[l].issued.max(v);
            self.lanes[l].after = self.lanes[l].after.max(waits[o]);
            self.label_note_issued(lane, waits);
        }
        if epoch != 0 {
            self.settle_epoch(epoch);
        }
        let q = self.queues.entry(queue).or_default();
        if let Some(v) = value {
            q.pos[l] = q.pos[l].max(v);
        }
        q.issuing = false;
        self.requeue(queue);
    }

    /// `Signal(fence, value)` on `queue`.
    pub fn signal(&mut self, queue: QueueId, fence: FenceId, value: u64) -> Told {
        self.stats.signals += 1;
        let q = self.queues.entry(queue).or_default();
        if q.busy() {
            q.backlog.push_back(Item::Signal { fence, value });
            self.stats.held_items += 1;
            return Told::Held;
        }
        let point = q.pos;
        self.record_point(fence, value, point);
        Told::Now { point }
    }

    /// `Wait(fence, value)` on `queue`, `cpu` being the fence's value now.
    /// `may_hold` false (holds off): an unresolved wait is counted and skipped.
    /// Answers whether the queue is held (or was already).
    pub fn wait(&mut self, queue: QueueId, fence: FenceId, value: u64, cpu: u64, may_hold: bool) -> bool {
        self.stats.waits += 1;
        if let Some(f) = self.fences.get_mut(&fence) {
            f.cpu = f.cpu.max(cpu);
        } else if cpu > 0 {
            self.fences.entry(fence).or_default().cpu = cpu;
        }
        if self.queues.get(&queue).is_some_and(Queue::busy) {
            let q = self.queues.get_mut(&queue).expect("busy queue exists");
            q.backlog.push_back(Item::Wait { fence, value });
            self.stats.held_items += 1;
            return true;
        }
        match self.resolve(fence, value) {
            Some(point) => {
                self.note_resolved(fence);
                let precise = self.precise;
                labels::follow(self.queues.entry(queue).or_default(), fence, point, precise);
                false
            }
            None => {
                self.stats.wait_before_signal += 1;
                if !may_hold {
                    self.stats.unheld_waits += 1;
                    return false;
                }
                self.stats.holds += 1;
                self.note_hold(fence);
                let q = self.queues.entry(queue).or_default();
                q.hold = Some((fence, value));
                q.hold_id = self.stats.holds;
                self.held_count += 1;
                true
            }
        }
    }

    /// The point a wait for `fence >= value` must follow, or `None` when
    /// nothing has reached it yet.
    fn resolve(&self, fence: FenceId, value: u64) -> Option<Point> {
        let f = self.fences.get(&fence)?;
        if let Some((_, p)) = f.points.range(value..).next() {
            return Some(*p);
        }
        // Reached on the CPU with no signal point kept: a CPU set needs no GPU
        // wait, a signal whose point was folded away is under the floor.
        (f.cpu >= value).then_some(f.floor)
    }

    fn record_point(&mut self, fence: FenceId, value: u64, point: Point) {
        let f = self.fences.entry(fence).or_default();
        let at = f.points.entry(value).or_insert([0, 0]);
        *at = join(*at, point);
        while f.points.len() > POINTS_PER_FENCE {
            if let Some((_, p)) = f.points.pop_first() {
                f.floor = join(f.floor, p);
            }
        }
        let released = self.release_where(|h| h.0 == fence && h.1 <= value, Some(point));
        self.stats.resolved_by_signal += released;
    }

    /// The fence reached `value` on the CPU (a CPU signal, a bottom-of-pipe
    /// write, a told fence, a poll). Answers how many holds it ended.
    pub fn cpu_reached(&mut self, fence: FenceId, value: u64) -> u64 {
        let f = self.fences.entry(fence).or_default();
        f.cpu = f.cpu.max(value);
        let released = if self.precise {
            self.release_resolved(fence, value)
        } else {
            self.release_where(|h| h.0 == fence && h.1 <= value, None)
        };
        self.stats.resolved_by_cpu += released;
        released
    }

    /// Ends `queue`'s hold without a point (the fence is gone, or a hold
    /// outlived its limit). Answers whether there was one.
    pub fn force_release(&mut self, queue: QueueId) -> bool {
        let released = self.release_where_queue(queue);
        self.stats.resolved_by_force += u64::from(released);
        released
    }

    fn release_where_queue(&mut self, queue: QueueId) -> bool {
        let Some(q) = self.queues.get_mut(&queue) else { return false };
        if q.hold.take().is_none() {
            return false;
        }
        self.held_count -= 1;
        self.requeue(queue);
        true
    }

    fn release_where(&mut self, held: impl Fn((FenceId, u64)) -> bool, point: Option<Point>) -> u64 {
        if self.held_count == 0 {
            return 0;
        }
        let ids: smallvec::SmallVec<[QueueId; 8]> = self.queues.iter().filter(|(_, q)| q.hold.is_some_and(&held)).map(|(id, _)| *id).collect();
        self.held_count -= ids.len();
        for &id in &ids {
            let q = self.queues.get_mut(&id).expect("listed queue");
            let fence = q.hold.take().map_or(0, |h| h.0);
            if let Some(p) = point {
                labels::follow(q, fence, p, self.precise);
            }
            self.requeue(id);
        }
        ids.len() as u64
    }

    fn requeue(&mut self, id: QueueId) {
        let Some(q) = self.queues.get_mut(&id) else { return };
        if !q.ready && q.hold.is_none() && !q.issuing && !q.backlog.is_empty() {
            q.ready = true;
            self.ready.push_back(id);
        }
    }

    /// The next thing a released backlog asks for. Waits are settled here (a
    /// wait that cannot be met holds its queue again); `None` = nothing ready.
    pub fn next(&mut self) -> Option<Next<P>> {
        while let Some(&id) = self.ready.front() {
            let Some(q) = self.queues.get_mut(&id) else {
                self.ready.pop_front();
                continue;
            };
            if q.hold.is_some() || q.issuing {
                q.ready = false;
                self.ready.pop_front();
                continue;
            }
            let Some(item) = q.backlog.pop_front() else {
                q.ready = false;
                self.ready.pop_front();
                continue;
            };
            match item {
                Item::Wait { fence, value } => match self.resolve(fence, value) {
                    Some(p) => {
                        let q = self.queues.get_mut(&id).expect("ready queue");
                        labels::follow(q, fence, p, self.precise);
                    }
                    None => {
                        self.stats.wait_before_signal += 1;
                        self.stats.holds += 1;
                        self.note_hold(fence);
                        let q = self.queues.get_mut(&id).expect("ready queue");
                        q.hold = Some((fence, value));
                        q.hold_id = self.stats.holds;
                        self.held_count += 1;
                        q.ready = false;
                        self.ready.pop_front();
                    }
                },
                Item::Signal { fence, value } => {
                    let point = q.pos;
                    self.record_point(fence, value, point);
                    return Some(Next::Tell { fence, value, point });
                }
                Item::Run(callback) => return Some(Next::Run(callback, q.pos)),
                Item::Submit { lane, value_wait, payload, epoch } => {
                    q.issuing = true;
                    q.ready = false;
                    self.ready.pop_front();
                    return Some(Next::Issue(self.ticket(id, lane, value_wait, payload, epoch)));
                }
            }
        }
        None
    }

    /// Shows `f` the submissions [`Model::next`] is expected to hand out after the one of `own` that is
    /// being issued, in that order, until it answers `false`: the payload, its lane, and whether it is the
    /// last item of its queue (a later submission may still join that one, [`Model::merge_tail`]). A guess:
    /// a hold that ends meanwhile, or a new call, can put others in between.
    pub(crate) fn look_ahead(&mut self, own: QueueId, mut f: impl FnMut(&mut P, QueueLane, bool) -> bool) {
        let mut turns: VecDeque<(QueueId, usize)> = self.ready.iter().map(|&id| (id, 0)).collect();
        turns.push_back((own, 0));
        let mut signalled = smallvec::SmallVec::<[(FenceId, u64); 8]>::new();
        while let Some((id, mut at)) = turns.pop_front() {
            loop {
                let Some(q) = self.queues.get(&id).filter(|q| q.hold.is_none()) else { break };
                match q.backlog.get(at) {
                    None => break,
                    Some(Item::Submit { .. }) => {
                        let backlog = &mut self.queues.get_mut(&id).expect("just seen").backlog;
                        let last = at + 1 == backlog.len();
                        if let Some(Item::Submit { lane, payload, .. }) = backlog.get_mut(at)
                            && !f(payload, *lane, last)
                        {
                            return;
                        }
                        turns.push_back((id, at + 1));
                        break;
                    }
                    Some(Item::Run(_)) => {}
                    Some(&Item::Signal { fence, value }) => signalled.push((fence, value)),
                    Some(&Item::Wait { fence, value }) => {
                        if self.resolve(fence, value).is_none() && !signalled.iter().any(|&(f, v)| f == fence && v >= value) {
                            break;
                        }
                    }
                }
                at += 1;
            }
        }
    }

    /// Whether `queue` has a hold, a backlog or a submission being issued.
    pub fn busy(&self, queue: QueueId) -> bool {
        self.queues.get(&queue).is_some_and(Queue::busy)
    }

    /// What makes `queue` busy: `(a hold, a submission being issued, backlog items)`.
    pub fn busy_kind(&self, queue: QueueId) -> (bool, bool, usize) {
        self.queues.get(&queue).map_or((false, false, 0), |q| (q.hold.is_some(), q.issuing, q.backlog.len()))
    }

    /// Where `queue` stands on each lane (what a `Signal` made now would
    /// follow), or `None` while a submission, a hold or a backlog makes it
    /// unknown.
    pub fn position(&self, queue: QueueId) -> Option<Point> {
        match self.queues.get(&queue) {
            None => Some([0, 0]),
            Some(q) if q.busy() => None,
            Some(q) => Some(q.pos),
        }
    }

    /// Whether any queue holds or has a backlog.
    pub fn any_backlog(&self) -> bool {
        self.queues.values().any(|q| q.hold.is_some() || !q.backlog.is_empty())
    }

    /// Whether any queue is ready for [`Model::next`] (zero allocation).
    pub fn has_ready(&self) -> bool {
        !self.ready.is_empty()
    }

    /// Number of queues currently held (O(1), zero allocation).
    pub fn hold_count(&self) -> usize {
        debug_assert_eq!(self.held_count, self.queues.values().filter(|q| q.hold.is_some()).count());
        self.held_count
    }

    /// Whether any queue is currently held (O(1), zero allocation).
    pub fn has_holds(&self) -> bool {
        self.held_count > 0
    }

    /// Whether `queue` is currently held (zero allocation).
    pub fn is_held(&self, queue: QueueId) -> bool {
        self.queues.get(&queue).is_some_and(|q| q.hold.is_some())
    }

    /// The number of the hold `queue` is in (each hold has its own), `None` when it is not held.
    pub fn hold_id(&self, queue: QueueId) -> Option<u64> {
        self.queues.get(&queue).filter(|q| q.hold.is_some()).map(|q| q.hold_id)
    }

    /// The point `queue`'s next work follows.
    pub fn pos(&self, queue: QueueId) -> Point {
        self.queues.get(&queue).map_or([0, 0], |q| q.pos)
    }

    /// Every hold: `(queue, fence, value)`.
    pub fn holds(&self) -> Holds {
        self.queues.iter().filter_map(|(id, q)| q.hold.map(|(f, v)| (*id, f, v))).collect()
    }

    /// The highest value issued on `lane`.
    pub fn lane_issued(&self, lane: QueueLane) -> u64 {
        self.lanes[lane.index()].issued
    }

    /// A wait of `lane` on the other lane up to `value` was submitted outside a
    /// ticket (the present's).
    pub fn note_lane_waited(&mut self, lane: QueueLane, value: u64) {
        let l = &mut self.lanes[lane.index()];
        l.after = l.after.max(value);
    }

    /// The value `lane` would still have to wait on the other lane for, to
    /// follow `point` (0 = nothing).
    pub fn wait_needed(&self, lane: QueueLane, point: Point) -> u64 {
        let need = point[lane.other().index()];
        if need > self.lanes[lane.index()].after { need } else { 0 }
    }

    /// The newest backlog epoch, 0 when nothing is queued: what something
    /// retired now must see [`passed`](Self::passed) before it is freed.
    pub fn gate(&self) -> u64 {
        if self.outstanding.is_empty() { 0 } else { self.next_epoch }
    }

    /// Whether every backlog submission up to `gate` has been issued.
    pub fn passed(&self, gate: u64) -> bool {
        self.outstanding.first_key_value().is_none_or(|(&e, _)| e > gate)
    }

    /// The oldest backlog epoch not yet issued (`u64::MAX` = none).
    pub fn oldest_outstanding(&self) -> u64 {
        self.outstanding.first_key_value().map_or(u64::MAX, |(&e, _)| e)
    }

    /// A title queue is gone: its backlog is dropped (nothing of it will run).
    /// Answers how many items went.
    pub fn forget_queue(&mut self, queue: QueueId) -> usize {
        let Some(q) = self.queues.remove(&queue) else { return 0 };
        if q.hold.is_some() {
            self.held_count -= 1;
        }
        for item in &q.backlog {
            if let Item::Submit { epoch, .. } = item {
                self.settle_epoch(*epoch);
            }
        }
        self.ready.retain(|id| *id != queue);
        self.stats.dropped_items += q.backlog.len() as u64;
        q.backlog.len()
    }

    /// A title fence is gone: holds on it are ended without a point.
    pub fn forget_fence(&mut self, fence: FenceId) {
        self.fences.remove(&fence);
        self.shrink_fences_if_sparse();
        let released = self.release_where(|h| h.0 == fence, None);
        self.stats.resolved_by_force += released;
    }
}

mod async_issue;
mod labels;
pub use labels::LabelStats;
pub use async_issue::Callback;

#[cfg(test)]
mod merge_tests;

#[cfg(test)]
mod shrink_tests {
    use super::*;

    #[test]
    fn shrink_idle_trims_spiked_backlog_and_ready_when_enabled() {
        let mut m: Model<u64> = Model::new();
        for i in 0..200u64 {
            m.submit_deferred(1, QueueLane::Graphics, false, i, 1);
        }
        assert!(m.queues[&1].backlog.capacity() > BACKLOG_SHRINK_CAP);
        m.ready.reserve(200);
        assert!(m.ready.capacity() > READY_SHRINK_CAP);

        m.queues.get_mut(&1).unwrap().backlog.clear();
        m.ready.clear();

        m.set_shrink(false);
        m.shrink_idle();
        assert!(m.queues[&1].backlog.capacity() > BACKLOG_SHRINK_CAP);
        assert!(m.ready.capacity() > READY_SHRINK_CAP);

        m.set_shrink(true);
        m.shrink_idle();
        assert!(m.queues[&1].backlog.capacity() <= BACKLOG_SHRINK_CAP);
        assert!(m.ready.capacity() <= READY_SHRINK_CAP);
    }

    #[test]
    fn shrink_fences_trims_sparse_table_after_eviction_or_forget() {
        let mut m: Model<u8> = Model::new();
        m.set_precise(true);
        m.fences.reserve(8192);
        let spiked_cap = m.fences.capacity();
        assert!(spiked_cap > FENCE_SHRINK_CAP);
        m.fences.insert(1, Fence::default());
        m.forget_fence(1);
        assert!(m.fences.capacity() < spiked_cap, "expected shrink from {spiked_cap}");
    }
}
