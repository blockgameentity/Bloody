//! The ordering policy of one compile lane's queue.
//!
//! Order of service, all of it deterministic (no clocks, only counts):
//!
//! 1. `front` jobs (post-process / present composites), last pushed first.
//! 2. **Aged** jobs: one that was passed over [`AGING_POPS`] times by pops of
//!    its lane is served before the scored jobs, oldest first, but only on
//!    every [`AGED_EVERY`]th pop. This bounds how long a giant can wait behind a
//!    stream of small ones without turning a deep queue into FIFO: with ~1000
//!    compute pipelines primed at boot, every one aged after 64 pops and a
//!    critical job requeued after its translation sat behind all of them
//!    (`InstanceCulling:CS_Prop_BatchNoCull` started 121 s into the run).
//! 3. Scored jobs by `(tier, size / (1 + urgency), arrival)`. The tier is the
//!    caller's class (`priority >> 24`: lighting, G-buffer, secondary, ...),
//!    the size its SPIR-V/container bytes, and the urgency is what the frame
//!    is blocked on: the shared counter the binds of its pipeline keep
//!    ([`note_blocked`]: one per dropped draw/dispatch, [`PRESENTED_WEIGHT`]
//!    for one bound in a pass that reaches the presented frame), capped at
//!    [`MAX_URGENCY`]. Small, wanted-now jobs therefore go first; a job nobody
//!    asks for sorts by size alone.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) type Job = Box<dyn FnOnce() + Send>;

/// Pops by which a queued job is "aged" and jumps the scored order.
pub(crate) const AGING_POPS: u64 = 64;
/// An aged job is served on pops numbered a multiple of this; the others take
/// the best scored job.
pub(crate) const AGED_EVERY: u64 = 4;
/// Cap on the urgency divisor: 64 dropped draws is as urgent as 640.
pub(crate) const MAX_URGENCY: u64 = 64;
/// What one bind in a pass that reaches the presented frame adds.
pub(crate) const PRESENTED_WEIGHT: u64 = 4;

/// Records that a bind found its pipeline not made: a draw/dispatch dropped.
pub(crate) fn note_blocked(counter: &AtomicU64, presented: bool) {
    counter.fetch_add(if presented { PRESENTED_WEIGHT } else { 1 }, Ordering::Relaxed);
}

struct QueuedJob {
    priority: usize,
    seq: u64,
    born: u64,
    urgency: Option<Arc<AtomicU64>>,
    job: Job,
}

impl QueuedJob {
    fn aged(&self, pops: u64) -> bool {
        pops.saturating_sub(self.born) >= AGING_POPS
    }

    /// Whether nothing has asked for it yet (primed, never bound).
    fn unwanted(&self) -> bool {
        self.urgency.as_ref().is_none_or(|b| b.load(Ordering::Relaxed) == 0)
    }

    fn score(&self, bound_first: bool) -> (bool, usize, usize, u64) {
        let tier = self.priority >> 24;
        let size = self.priority & ((1 << 24) - 1);
        let urgency = self
            .urgency
            .as_ref()
            .map_or(0, |b| b.load(Ordering::Relaxed).min(MAX_URGENCY) as usize);
        (bound_first && self.unwanted(), tier, size / (1 + urgency), self.seq)
    }
}

#[derive(Default)]
pub(super) struct Queue {
    front: VecDeque<Job>,
    jobs: Vec<QueuedJob>,
    next_seq: u64,
    pops: u64,
    /// Jobs a bind is waiting for go before any job nobody asked for yet
    /// (compute lanes: the boot warmer primes ~1000 pipelines by name tier,
    /// and a primed giant must not hold a permit queue a frame is blocked on).
    bound_first: bool,
}

impl Queue {
    /// A queue that serves wanted jobs (a bind counted on their counter) first.
    pub(super) fn bound_first() -> Self {
        Self { bound_first: true, ..Self::default() }
    }

    pub(super) fn len(&self) -> usize {
        self.front.len() + self.jobs.len()
    }

    pub(super) fn push_front(&mut self, job: Job) {
        self.front.push_front(job);
    }

    pub(super) fn push(&mut self, priority: usize, urgency: Option<Arc<AtomicU64>>, job: Job) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.jobs.push(QueuedJob { priority, seq, born: self.pops, urgency, job });
    }

    pub(super) fn pop(&mut self) -> Option<Job> {
        if let Some(job) = self.front.pop_front() {
            return Some(job);
        }
        let pops = self.pops;
        // With `bound_first`, aging only lifts a job nobody asked for while no
        // asked-for job waits: a primed giant must not take every 4th permit.
        let any_wanted = self.bound_first && self.jobs.iter().any(|e| !e.unwanted());
        let oldest_aged = (pops % AGED_EVERY == 0)
            .then(|| {
                self.jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.aged(pops) && !(any_wanted && e.unwanted()))
                    .min_by_key(|(_, e)| e.seq)
                    .map(|(idx, _)| idx)
            })
            .flatten();
        let best = match oldest_aged {
            Some(idx) => idx,
            None => self
                .jobs
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.score(self.bound_first))
                .map(|(idx, _)| idx)?,
        };
        self.pops += 1;
        // `remove`, not `swap_remove`: equal scores never tie (seq is unique),
        // so order in the vec does not matter, but keep it stable to read.
        Some(self.jobs.remove(best).job)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;

    fn drain(q: &mut Queue) {
        while let Some(job) = q.pop() {
            job();
        }
    }

    fn pusher(order: &Arc<Mutex<Vec<String>>>) -> impl Fn(&mut Queue, usize, Option<Arc<AtomicU64>>, &str) {
        let order = Arc::clone(order);
        move |q, priority, urgency, tag| {
            let (order, tag) = (Arc::clone(&order), tag.to_owned());
            q.push(priority, urgency, Box::new(move || order.lock().push(tag)));
        }
    }

    #[test]
    fn the_most_blocked_small_job_goes_first_and_presented_binds_weigh_more() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let push = pusher(&order);
        let mut q = Queue::default();
        let (dropped, presented, idle) = (
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
        );
        for _ in 0..3 {
            note_blocked(&dropped, false);
        }
        for _ in 0..3 {
            note_blocked(&presented, true);
        }
        push(&mut q, 12_000, Some(idle), "small-idle");
        push(&mut q, 40_000, Some(dropped), "mid-3-dropped");
        push(&mut q, 40_000, Some(presented), "mid-3-presented");
        push(&mut q, 90_000, None, "big");
        drain(&mut q);
        // 40000/13 = 3076 < 40000/4 = 10000 < idle small 12000 < 90000.
        assert_eq!(
            *order.lock(),
            ["mid-3-presented", "mid-3-dropped", "small-idle", "big"]
        );
    }

    #[test]
    fn tier_beats_urgency_and_ties_keep_arrival_order() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let push = pusher(&order);
        let mut q = Queue::default();
        let hot = Arc::new(AtomicU64::new(64));
        push(&mut q, (1 << 24) + 100, Some(hot), "tier1-hot");
        push(&mut q, 5_000_000, None, "tier0-a");
        push(&mut q, 5_000_000, None, "tier0-b");
        drain(&mut q);
        assert_eq!(*order.lock(), ["tier0-a", "tier0-b", "tier1-hot"]);
    }

    #[test]
    fn a_giant_is_served_after_aging_pops_even_under_a_stream_of_small_jobs() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let push = pusher(&order);
        let mut q = Queue::default();
        push(&mut q, 900_000, None, "giant");
        let mut served_giant_at = None;
        for n in 0..(AGING_POPS as usize + 8) {
            push(&mut q, 10, None, &format!("small-{n}"));
            q.pop().expect("a job")();
            if order.lock().last().is_some_and(|t| t == "giant") {
                served_giant_at = Some(n);
                break;
            }
        }
        // One pop per push; the giant waits AGING_POPS pops, then jumps.
        assert_eq!(served_giant_at, Some(AGING_POPS as usize));
    }

    #[test]
    fn a_deep_aged_queue_still_serves_a_new_critical_job_first() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let push = pusher(&order);
        let mut q = Queue::default();
        // The boot warmer primes hundreds of pipelines at once.
        for n in 0..300usize {
            push(&mut q, (1 << 24) + 100 + n, None, &format!("primed-{n}"));
        }
        // Pops 0..70: every primed job is now aged (waited >= AGING_POPS).
        for _ in 0..70 {
            q.pop().expect("a job")();
        }
        assert_eq!(q.pops, 70);
        // A critical job arrives after its translation. Pops 70, 71, 73 are
        // not aged slots, so it goes first on the next one.
        push(&mut q, 400_000, None, "critical");
        q.pop().expect("a job")();
        assert_eq!(order.lock().last().map(String::as_str), Some("critical"));
        // ...and an aged job is still served on every AGED_EVERY-th pop.
        let before = order.lock().len();
        for _ in 0..AGED_EVERY {
            q.pop().expect("a job")();
        }
        assert_eq!(order.lock().len(), before + AGED_EVERY as usize);
    }

    #[test]
    fn a_bound_first_queue_serves_asked_for_jobs_before_primed_ones() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let push = pusher(&order);
        let mut q = Queue::bound_first();
        let (asked, later) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        // Primed by the boot warmer in name-tier order: a tier-0 giant nobody
        // binds, then a ray-tracing giant (tier 64) the frame is blocked on.
        push(&mut q, 1_500_000, Some(Arc::new(AtomicU64::new(0))), "primed-critical");
        push(&mut q, (64 << 24) + 1_200_000, Some(Arc::clone(&asked)), "bound-rt");
        push(&mut q, (1 << 24) + 1_100_000, Some(Arc::clone(&later)), "bound-later");
        push(&mut q, 900_000, None, "no-counter");
        note_blocked(&asked, true);
        // Every primed job is aged; aging must not lift them over a wanted one.
        q.pops = AGING_POPS * AGED_EVERY;
        q.pop().expect("a job")();
        note_blocked(&later, false);
        drain(&mut q);
        assert_eq!(*order.lock(), ["bound-rt", "bound-later", "no-counter", "primed-critical"]);
        // The default queue keeps tier order for the same pushes.
        let order = Arc::new(Mutex::new(Vec::new()));
        let push = pusher(&order);
        let mut q = Queue::default();
        push(&mut q, 1_500_000, Some(Arc::new(AtomicU64::new(0))), "primed-critical");
        push(&mut q, (64 << 24) + 1_200_000, Some(Arc::new(AtomicU64::new(4))), "bound-rt");
        drain(&mut q);
        assert_eq!(*order.lock(), ["primed-critical", "bound-rt"]);
    }

    #[test]
    fn the_same_pushes_always_pop_in_the_same_order() {
        let _serial = crate::test_serial::lock();
        let run = || {
            let order = Arc::new(Mutex::new(Vec::new()));
            let push = pusher(&order);
            let mut q = Queue::default();
            for i in 0..50usize {
                let u = Arc::new(AtomicU64::new((i * 7 % 5) as u64));
                push(&mut q, (i * 37 % 11) * 1000 + (i % 3 << 24), Some(u), &i.to_string());
            }
            drain(&mut q);
            let v = order.lock().clone();
            v
        };
        assert_eq!(run(), run());
    }
}
