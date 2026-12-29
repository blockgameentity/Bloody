//! The worker behind `fence_async`: tells each due (a fence value or a set of label writes) as soon
//! as the points it names are complete on the GPU, and only held back by an earlier due that touches
//! the same fence or the same bytes.
//!
//! w195 (`VICTORY_FENCE_ASYNC`, 52,186 dues): the title was told 4.2 ms late on average (max 99 ms);
//! 31,418 of the dues were already complete when the worker picked them up, 4.2 ms after they were
//! pushed. The old worker was a FIFO: it took the oldest due and blocked on the GPU timeline of each
//! lane for *its* points, so a due on the compute lane (or an earlier submission of another queue)
//! that finished first sat behind one that had not. Now (`VICTORY_FENCE_ASYNC_OOO`, default on, `=0`
//! = the FIFO order again) one waiter sleeps on the graphics timeline, the compute timeline and a
//! private wake timeline at once (`vkWaitSemaphores`, `ANY`), the smallest unmet point of each lane
//! being what it waits for; a push wakes it through the wake timeline, a GPU step wakes it directly.
//! Every wake scans all pending dues and tells every one whose points are done.
//!
//! Order rules kept: dues of one fence, and dues writing the same bytes, are told in the order they
//! were pushed (a value never goes backwards, a label never ends on an older write). Dues of
//! different fences or addresses are independent: on the console they complete on different queues
//! with nothing ordering them but their own points, which is what a due waits for.
//!
//! The GPU side is the [`Gpu`] trait, so the logic runs on simulated timelines in tests and in the
//! latency bench.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashSet;
use smallvec::SmallVec;

use super::wake_v2;
use crate::queue::Written;

/// `(address, what, bytes)`: one label write of a submission.
pub(super) type Write = (u64, Written, usize);

/// A fence to set (or labels to write) once the graphics and compute timelines reach their values.
#[derive(Clone, Debug)]
pub(super) struct Due {
    pub fence: usize,
    pub value: u64,
    pub graphics: u64,
    pub compute: u64,
    /// Bottom-of-pipe writes of a submission (`fence` is 0 then): done in order with the fences once
    /// the GPU has passed it.
    pub writes: Vec<Write>,
    /// `crate::mono::ns` when it was queued (0 until pushed).
    pub pushed_ns: u64,
}

/// What a due touches: a fence, and the byte ranges of its writes.
#[derive(Clone, Debug, Default)]
pub(super) struct Keys {
    fence: usize,
    ranges: SmallVec<[(u64, u64); 2]>,
}

impl Keys {
    pub(super) fn new(fence: usize, writes: &[Write]) -> Keys {
        let mut ranges = SmallVec::with_capacity(writes.len());
        for &(at, _, bytes) in writes {
            ranges.push((at, at.saturating_add(bytes.max(1) as u64)));
        }
        Keys { fence, ranges }
    }

    /// Whether the two must be told in the order they were pushed.
    #[inline]
    pub(super) fn meets(&self, other: &Keys) -> bool {
        (self.fence != 0 && self.fence == other.fence)
            || (!self.ranges.is_empty()
                && !other.ranges.is_empty()
                && self
                    .ranges
                    .iter()
                    .any(|&(a, b)| other.ranges.iter().any(|&(c, d)| a < d && c < b)))
    }
}

/// The GPU as the worker sees it.
pub(super) trait Gpu: Send + Sync {
    /// Completed value of each lane (graphics, compute); `u64::MAX` for an absent lane or a lost device.
    fn completed(&self) -> [u64; 2];
    /// Blocks until a lane reaches its `need` (0 = not waited on), or [`Gpu::wake`] reached `wake_target`,
    /// or `limit` passes. `Err` = the device is lost.
    fn wait_any(&self, need: [u64; 2], wake_target: u64, limit: Duration) -> Result<(), ()>;
    /// Raises the wake counter to `value` (strictly increasing between calls).
    fn wake(&self, value: u64);
}

/// How the worker told what it held (`fence_async.*` in `counters-*.json`): `queue_us` = pushed to
/// found complete, `late_n`/`late_us` = dues that were complete at the first scan after their push
/// (no GPU wait left), `wait_us` = the worker blocked on the GPU (not a latency), `told_us` = set the
/// fence / wrote the labels, `scans`/`scan_us` = scans and the time from the worker waking to the
/// last due of its batch told, `blocked_n` = dues complete but held behind an earlier due of the same
/// fence or bytes, `ooo_n` = dues told ahead of an earlier due still waiting for the GPU (what the
/// FIFO would have delayed).
#[derive(Default)]
pub(super) struct Timing {
    pub told_n: AtomicU64,
    pub queue_us: AtomicU64,
    pub queue_max_us: AtomicU64,
    pub late_n: AtomicU64,
    pub late_us: AtomicU64,
    pub wait_us: AtomicU64,
    pub told_us: AtomicU64,
    pub told_max_us: AtomicU64,
    pub scans: AtomicU64,
    pub scan_us: AtomicU64,
    pub scan_max_us: AtomicU64,
    pub blocked_n: AtomicU64,
    pub ooo_n: AtomicU64,
    pub wakes_gpu: AtomicU64,
    pub wakes_push: AtomicU64,
    pub wakes_skipped: AtomicU64,
}

impl Timing {
    pub(super) fn counters(&self) -> Vec<(&'static str, u64)> {
        let t = |a: &AtomicU64| a.load(Relaxed);
        vec![
            ("told_n", t(&self.told_n)),
            ("queue_us", t(&self.queue_us)),
            ("queue_max_us", t(&self.queue_max_us)),
            ("late_n", t(&self.late_n)),
            ("late_us", t(&self.late_us)),
            ("wait_us", t(&self.wait_us)),
            ("told_us", t(&self.told_us)),
            ("told_max_us", t(&self.told_max_us)),
            ("scans", t(&self.scans)),
            ("scan_us", t(&self.scan_us)),
            ("scan_max_us", t(&self.scan_max_us)),
            ("blocked_n", t(&self.blocked_n)),
            ("ooo_n", t(&self.ooo_n)),
            ("wakes_gpu", t(&self.wakes_gpu)),
            ("wakes_push", t(&self.wakes_push)),
            ("wakes_skipped", t(&self.wakes_skipped)),
        ]
    }
}

struct Entry {
    due: Due,
    keys: Keys,
    /// Seen incomplete by a scan already (not "late" then).
    scanned: bool,
}

#[derive(Default)]
struct State {
    pending: Vec<Entry>,
    /// Reusable buffer swapped with `pending` during `scan` (avoids per-scan heap allocation).
    scratch: Vec<Entry>,
    /// Reusable batch buffer drained by `step` (avoids per-scan heap allocation under `wake_v2`).
    batch_buf: Vec<Due>,
    /// Reusable conflict sets for O(1) fence blocking checks under `wake_v2`.
    blocked_fences: FxHashSet<usize>,
    blocked_ranges: Vec<(u64, u64)>,
    /// Reusable two-lane unmet pair buffer for hitting-set `need` computation under `wake_v2`.
    both_buf: Vec<(u64, u64)>,
    /// Preferred lane for covering two-lane unmet dues (`0` = graphics, `1` = compute).
    bias_lane: usize,
    /// Keys of the batch the worker is telling now.
    telling: Vec<Keys>,
    /// The wake counter's value (raised only while the worker waits on the GPU).
    signals: u64,
    waiting: bool,
    /// Timeline thresholds passed to `wait_any` while `waiting` is true.
    waiting_need: [u64; 2],
    /// True only while the worker is parked on `idle` waiting for `pending` to become non-empty.
    idle_waiting: bool,
    lost: bool,
}

/// Whether pushing `due` while the worker is blocked in `wait_any(waiting_need, ..)` requires
/// waking it early (`VICTORY_FENCE_ASYNC_SMART_WAKE`).
///
/// In FIFO mode the head of `pending` is already waited on, so a new tail can never be told first.
/// In OOO mode, if any waited-on lane (`waiting_need[i] != 0`) is already below `due`'s requirement
/// on that lane, `due` cannot complete before that lane hits `waiting_need[i]` and wakes `wait_any`.
#[inline]
pub(super) fn should_wake_push(ooo: bool, waiting_need: [u64; 2], due: &Due) -> bool {
    if !ooo {
        return false;
    }
    let blocked_gfx = waiting_need[0] != 0 && due.graphics >= waiting_need[0];
    let blocked_cmp = waiting_need[1] != 0 && due.compute >= waiting_need[1];
    !(blocked_gfx || blocked_cmp)
}

/// What the worker does with a due that is complete and unblocked.
pub(super) type Tell = Box<dyn Fn(Due) + Send + Sync>;
/// What the worker does with a whole ready batch under `wake_v2` (optional coalescing).
pub(super) type TellBatch = Box<dyn Fn(Vec<Due>) + Send + Sync>;

pub(super) struct Engine<G: Gpu> {
    st: Mutex<State>,
    idle: Condvar,
    gpu: G,
    ooo: bool,
    smart_wake: bool,
    wake_v2: bool,
    tell: Tell,
    tell_batch: Option<TellBatch>,
    pub timing: Timing,
}

/// The longest one GPU wait runs before the worker looks again (a stuck GPU is somebody else's report).
const SAMPLE: Duration = Duration::from_secs(1);

impl<G: Gpu> Engine<G> {
    #[cfg(test)]
    pub(super) fn new(gpu: G, ooo: bool, tell: Tell) -> Self {
        Self::with_options(gpu, ooo, false, false, tell, None)
    }

    #[cfg(test)]
    pub(super) fn with_smart_wake(gpu: G, ooo: bool, smart_wake: bool, tell: Tell) -> Self {
        Self::with_options(gpu, ooo, smart_wake, false, tell, None)
    }

    #[cfg(test)]
    pub(super) fn with_wake_v2(gpu: G, ooo: bool, smart_wake: bool, wake_v2: bool, tell: Tell) -> Self {
        Self::with_options(gpu, ooo, smart_wake, wake_v2, tell, None)
    }

    pub(super) fn with_options(
        gpu: G,
        ooo: bool,
        smart_wake: bool,
        wake_v2: bool,
        tell: Tell,
        tell_batch: Option<TellBatch>,
    ) -> Self {
        Engine {
            st: Mutex::new(State::default()),
            idle: Condvar::new(),
            gpu,
            ooo,
            smart_wake,
            wake_v2,
            tell,
            tell_batch,
            timing: Timing::default(),
        }
    }

    /// Whether work on `fence` / `writes` whose points are complete may be told by the caller now:
    /// nothing earlier is waiting that must be told first.
    pub(super) fn at_once_ok(&self, fence: usize, writes: &[Write]) -> bool {
        let st = self.st.lock();
        if st.pending.is_empty() && st.telling.is_empty() {
            return true;
        }
        if !self.ooo {
            return false;
        }
        let keys = Keys::new(fence, writes);
        !st.pending.iter().any(|e| e.keys.meets(&keys)) && !st.telling.iter().any(|k| k.meets(&keys))
    }

    pub(super) fn push(&self, mut due: Due) {
        due.pushed_ns = crate::mono::ns();
        let keys = Keys::new(due.fence, &due.writes);
        let mut st = self.st.lock();
        let need_wake = st.waiting && (!self.smart_wake || should_wake_push(self.ooo, st.waiting_need, &due));
        let skip_wake = st.waiting && !need_wake;
        st.pending.push(Entry { due, keys, scanned: false });
        if need_wake {
            // Signalled under the lock so the values stay increasing; the worker reads `signals`
            // under it before it waits.
            st.signals += 1;
            self.gpu.wake(st.signals);
            self.timing.wakes_push.fetch_add(1, Relaxed);
        } else if skip_wake {
            self.timing.wakes_skipped.fetch_add(1, Relaxed);
        }
        let notify_idle = st.idle_waiting;
        drop(st);
        if notify_idle {
            self.idle.notify_one();
        }
    }

    /// Dues pushed and not told yet.
    #[cfg(test)]
    pub(super) fn outstanding(&self) -> usize {
        let st = self.st.lock();
        st.pending.len() + st.telling.len()
    }

    /// Whether the worker is currently blocked inside `wait_any`.
    #[cfg(test)]
    pub(super) fn is_waiting(&self) -> bool {
        self.st.lock().waiting
    }

    /// Blocks until at least one due is complete and unblocked; returns every such due in push order
    /// (the batch is marked as being told) along with the `mono::ns()` wake timestamp.
    /// When `clear_telling` is true, clears `st.telling` under the same lock acquisition (saving one
    /// lock/unlock pair per batch under `wake_v2`).
    fn next_batch(&self, clear_telling: bool) -> (Vec<Due>, u64) {
        let mut st = self.st.lock();
        if clear_telling {
            st.telling.clear();
        }
        let mut last_ns = 0u64;
        loop {
            while st.pending.is_empty() {
                st.idle_waiting = true;
                self.idle.wait(&mut st);
                st.idle_waiting = false;
                last_ns = 0;
            }
            let completed = if st.lost { [u64::MAX; 2] } else { self.gpu.completed() };
            let (batch, need, scan_ns) = self.scan(&mut st, completed);
            if !batch.is_empty() {
                let woke = if scan_ns != 0 {
                    scan_ns
                } else if last_ns != 0 {
                    last_ns
                } else {
                    crate::mono::ns()
                };
                return (batch, woke);
            }
            if need == [0, 0] {
                // Nothing to wait for and nothing ready: cannot happen; do not spin on it.
                parking_lot::MutexGuard::unlocked(&mut st, || std::thread::sleep(Duration::from_micros(100)));
                last_ns = 0;
                continue;
            }
            st.waiting = true;
            st.waiting_need = need;
            let target = st.signals + 1;
            let began = crate::mono::ns();
            let waited = parking_lot::MutexGuard::unlocked(&mut st, || self.gpu.wait_any(need, target, SAMPLE));
            let ended = crate::mono::ns();
            last_ns = ended;
            self.timing.wait_us.fetch_add(ended.saturating_sub(began) / 1000, Relaxed);
            st.waiting = false;
            st.waiting_need = [0, 0];
            if waited.is_err() {
                // A lost device advances every fence: tell what is waiting.
                st.lost = true;
            } else if st.signals < target {
                self.timing.wakes_gpu.fetch_add(1, Relaxed);
                if self.wake_v2 {
                    // Track empty GPU wakes on two-lane waits and bias toward the lagging lane.
                    let cur = if st.lost { [u64::MAX; 2] } else { self.gpu.completed() };
                    let gfx_hit = need[0] != 0 && cur[0] >= need[0];
                    let cmp_hit = need[1] != 0 && cur[1] >= need[1];
                    if gfx_hit && !cmp_hit && need[1] == 0 {
                        st.bias_lane = 1;
                        wake_v2::STATS.empty_gpu_wakes.fetch_add(1, Relaxed);
                    } else if cmp_hit && !gfx_hit && need[0] == 0 {
                        st.bias_lane = 0;
                        wake_v2::STATS.empty_gpu_wakes.fetch_add(1, Relaxed);
                    }
                }
            }
        }
    }

    /// Splits the pending dues: the ready ones (complete, nothing unfinished before them that they
    /// must follow) come out in push order; `need` is the smallest unmet point of each lane (or a
    /// minimal hitting-set when `wake_v2` is enabled).
    /// Returns the lazily read `mono::ns()` if a late due was seen (0 otherwise).
    fn scan(&self, st: &mut State, completed: [u64; 2]) -> (Vec<Due>, [u64; 2], u64) {
        self.timing.scans.fetch_add(1, Relaxed);
        let mut entries = std::mem::take(&mut st.pending);
        let mut keep = std::mem::take(&mut st.scratch);
        keep.clear();
        let mut batch = if self.wake_v2 {
            let mut b = std::mem::take(&mut st.batch_buf);
            b.clear();
            b
        } else {
            Vec::new()
        };
        let mut blocked_fences = std::mem::take(&mut st.blocked_fences);
        let mut blocked_ranges = std::mem::take(&mut st.blocked_ranges);
        let mut both = std::mem::take(&mut st.both_buf);
        blocked_fences.clear();
        blocked_ranges.clear();
        both.clear();
        let mut need = [0u64; 2];
        let mut late_now = 0u64;
        let mut iter = entries.drain(..);
        let unmet = |due: &Due| [due.graphics != 0 && completed[0] < due.graphics, due.compute != 0 && completed[1] < due.compute];
        while let Some(mut e) = iter.next() {
            let [g, c] = unmet(&e.due);
            let held_by_earlier = if !g && !c {
                if self.wake_v2 {
                    (e.keys.fence != 0 && blocked_fences.contains(&e.keys.fence))
                        || (!e.keys.ranges.is_empty()
                            && !blocked_ranges.is_empty()
                            && e.keys.ranges.iter().any(|&(a, b)| blocked_ranges.iter().any(|&(c, d)| a < d && c < b)))
                } else {
                    keep.iter().any(|b| b.keys.meets(&e.keys))
                }
            } else {
                false
            };
            if !g && !c && !held_by_earlier {
                if !e.scanned {
                    if late_now == 0 {
                        late_now = crate::mono::ns();
                    }
                    self.timing.late_n.fetch_add(1, Relaxed);
                    self.timing.late_us.fetch_add(late_now.saturating_sub(e.due.pushed_ns) / 1000, Relaxed);
                }
                if !keep.is_empty() {
                    self.timing.ooo_n.fetch_add(1, Relaxed);
                }
                st.telling.push(e.keys);
                batch.push(e.due);
                continue;
            }
            e.scanned = true;
            if !g && !c {
                self.timing.blocked_n.fetch_add(1, Relaxed);
            }
            if self.wake_v2 {
                if g && c {
                    both.push((e.due.graphics, e.due.compute));
                } else if g && (need[0] == 0 || e.due.graphics < need[0]) {
                    need[0] = e.due.graphics;
                } else if c && (need[1] == 0 || e.due.compute < need[1]) {
                    need[1] = e.due.compute;
                }
                if e.keys.fence != 0 {
                    blocked_fences.insert(e.keys.fence);
                }
                if !e.keys.ranges.is_empty() {
                    blocked_ranges.extend_from_slice(&e.keys.ranges);
                }
            } else {
                if g && (need[0] == 0 || e.due.graphics < need[0]) {
                    need[0] = e.due.graphics;
                }
                if c && (need[1] == 0 || e.due.compute < need[1]) {
                    need[1] = e.due.compute;
                }
            }
            keep.push(e);
            if !self.ooo {
                // The FIFO: nothing after the oldest unfinished due is told before it.
                keep.extend(&mut iter);
                break;
            }
        }
        drop(iter);
        if self.wake_v2 && !both.is_empty() {
            let (hs_need, saved) = wake_v2::compute_need_hitting_set(need, &both, st.bias_lane);
            need = hs_need;
            if saved > 0 {
                wake_v2::STATS.dual_lane_saved.fetch_add(saved, Relaxed);
            }
        }
        st.pending = keep;
        st.scratch = entries;
        st.blocked_fences = blocked_fences;
        st.blocked_ranges = blocked_ranges;
        st.both_buf = both;
        (batch, need, late_now)
    }

    /// The worker: scan, tell, wait.
    pub(super) fn run(&self) -> ! {
        if self.wake_v2 {
            // Clear `st.telling` inside the next iteration's `next_batch` lock to save one lock/unlock per batch.
            let mut clear = false;
            loop {
                self.step_inner(clear);
                clear = true;
            }
        }
        loop {
            self.step();
        }
    }

    /// One batch: waits for it, tells it.
    pub(super) fn step(&self) {
        self.step_inner(false);
        if self.wake_v2 {
            self.st.lock().telling.clear();
        }
    }

    fn step_inner(&self, clear_telling: bool) {
        let (mut batch, woke) = self.next_batch(clear_telling);
        if self.wake_v2 {
            wake_v2::STATS.batches.fetch_add(1, Relaxed);
            let mut prev = woke;
            let count = batch.len() as u64;
            for due in &batch {
                let queued_us = woke.saturating_sub(due.pushed_ns) / 1000;
                self.timing.queue_us.fetch_add(queued_us, Relaxed);
                self.timing.queue_max_us.fetch_max(queued_us, Relaxed);
            }
            if let Some(tell_batch) = &self.tell_batch {
                let taken = std::mem::take(&mut batch);
                tell_batch(taken);
                let end = crate::mono::ns();
                prev = end;
                let told_us = end.saturating_sub(woke) / 1000;
                self.timing.told_n.fetch_add(count, Relaxed);
                self.timing.told_us.fetch_add(told_us, Relaxed);
                self.timing.told_max_us.fetch_max(told_us, Relaxed);
            } else {
                for due in batch.drain(..) {
                    let began = prev;
                    (self.tell)(due);
                    let end = crate::mono::ns();
                    prev = end;
                    let told_us = end.saturating_sub(began) / 1000;
                    self.timing.told_n.fetch_add(1, Relaxed);
                    self.timing.told_us.fetch_add(told_us, Relaxed);
                    self.timing.told_max_us.fetch_max(told_us, Relaxed);
                }
                self.st.lock().batch_buf = batch;
            }
            let scan_us = prev.saturating_sub(woke) / 1000;
            self.timing.scan_us.fetch_add(scan_us, Relaxed);
            self.timing.scan_max_us.fetch_max(scan_us, Relaxed);
            return;
        }
        let mut prev = woke;
        for due in batch {
            let queued_us = woke.saturating_sub(due.pushed_ns) / 1000;
            self.timing.queue_us.fetch_add(queued_us, Relaxed);
            self.timing.queue_max_us.fetch_max(queued_us, Relaxed);
            let began = prev;
            (self.tell)(due);
            let end = crate::mono::ns();
            prev = end;
            let told_us = end.saturating_sub(began) / 1000;
            self.timing.told_n.fetch_add(1, Relaxed);
            self.timing.told_us.fetch_add(told_us, Relaxed);
            self.timing.told_max_us.fetch_max(told_us, Relaxed);
        }
        let scan_us = prev.saturating_sub(woke) / 1000;
        self.timing.scan_us.fetch_add(scan_us, Relaxed);
        self.timing.scan_max_us.fetch_max(scan_us, Relaxed);
        self.st.lock().telling.clear();
    }
}

