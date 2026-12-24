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
/// Tier (`priority >> 24`) from which a job is deferred work: `compute`'s
/// `RAYTRACING_PENALTY` (1 << 30) puts ray-tracing resolves, screen probes and
/// GPU particles here, behind every lit-world pass by design.
pub(crate) const DEFERRED_TIER: usize = 64;

/// Records that a bind found its pipeline not made: a draw/dispatch dropped.
pub(crate) fn note_blocked(counter: &AtomicU64, presented: bool) {
    counter.fetch_add(if presented { PRESENTED_WEIGHT } else { 1 }, Ordering::Relaxed);
}

struct QueuedJob {
    priority: usize,
    seq: u64,
    born: u64,
    urgency: Option<Arc<AtomicU64>>,
    /// Runs only under a giant-compile permit (`giant_permit`): skipped while
    /// none is free, so it never holds a worker the smaller jobs could use.
    needs_permit: bool,
    /// A cache-hit graphics build (`super::known_hot`): an idle worker of
    /// another lane may take it while this lane's are stuck (`super::lane_borrow`).
    cheap: bool,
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

    fn deferred(&self) -> bool {
        self.priority >> 24 >= DEFERRED_TIER
    }

    fn score(&self, bound_first: bool, deferred_last: bool, cheap_first: bool) -> (bool, bool, bool, usize, usize, u64) {
        let tier = self.priority >> 24;
        let size = self.priority & ((1 << 24) - 1);
        let urgency = self
            .urgency
            .as_ref()
            .map_or(0, |b| b.load(Ordering::Relaxed).min(MAX_URGENCY) as usize);
        (cheap_first && !self.cheap, deferred_last && self.deferred(), bound_first && self.unwanted(), tier, size / (1 + urgency), self.seq)
    }
}

/// `VICTORY_DEFERRED_LAST=1` (off by default): deferred-tier jobs (ray tracing,
/// screen probes, GPU particles) wait while any other job is queued, primed
/// ones included. Default: a deferred job a bind asked for goes before every
/// primed lit-world kernel nobody has bound yet (dl1: 195 bound
/// `CS_RaytracingResolve` translations held the 3 `BigCompute` workers while
/// the primed hot set waited for the title to bind it), and aging lifts it.
#[inline]
pub(super) fn deferred_last() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_deferred_last(&ON),
    }
}

#[cold]
fn init_deferred_last(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_DEFERRED_LAST").is_some_and(|v| v == "1");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Two-level priority inside a lane: cache-hit builds (`cheap`: in the book and
/// not on the slow list) before cold ones, whatever their tier. `b14`: 901
/// waited pipelines summed 4342 s of queue vs 405 s of work, ms-long hits behind
/// 4-18 s cold compiles. `VICTORY_CHEAP_FIRST=0` = scored order only.
#[inline]
pub(super) fn cheap_first() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_cheap_first(&ON),
    }
}

#[cold]
fn init_cheap_first(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_CHEAP_FIRST").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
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
    /// [`deferred_last`].
    deferred_last: bool,
}

impl Queue {
    /// A queue that serves wanted jobs (a bind counted on their counter) first.
    pub(super) fn bound_first() -> Self {
        Self { bound_first: true, ..Self::default() }
    }

    /// [`Self::bound_first`], with deferred-tier jobs after all others when `deferred_last`.
    pub(super) fn compute(deferred_last: bool) -> Self {
        Self { bound_first: true, deferred_last, ..Self::default() }
    }

    pub(super) fn len(&self) -> usize {
        self.front.len() + self.jobs.len()
    }

    /// `(wanted, deferred)`: queued jobs a bind is waiting for (front jobs and
    /// any with a blocked bind counted), and jobs in the deferred tier
    /// ([`DEFERRED_TIER`]: ray tracing, screen probes, GPU particles).
    pub(super) fn split(&self) -> (usize, usize) {
        let wanted = self.front.len() + self.jobs.iter().filter(|e| !e.unwanted()).count();
        let deferred = self.jobs.iter().filter(|e| e.priority >> 24 >= DEFERRED_TIER).count();
        (wanted, deferred)
    }

    pub(super) fn push_front(&mut self, job: Job) {
        self.front.push_front(job);
    }

    pub(super) fn push(&mut self, priority: usize, urgency: Option<Arc<AtomicU64>>, job: Job) {
        self.push_job(priority, urgency, false, job);
    }

    /// [`Self::push`]; `needs_permit` = the job runs under a giant-compile permit.
    pub(super) fn push_job(&mut self, priority: usize, urgency: Option<Arc<AtomicU64>>, needs_permit: bool, job: Job) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.jobs.push(QueuedJob { priority, seq, born: self.pops, urgency, needs_permit, cheap: false, job });
    }

    /// [`Self::push`] for a graphics build; `cheap` = a cache hit another lane may borrow.
    pub(super) fn push_graphics(&mut self, priority: usize, urgency: Option<Arc<AtomicU64>>, cheap: bool, job: Job) {
        self.push_job(priority, urgency, false, job);
        if let Some(last) = self.jobs.last_mut() {
            last.cheap = cheap;
        }
    }

    /// Cheap jobs (no permit job) waiting: what an idle worker of another lane could take.
    pub(super) fn cheap_len(&self) -> usize {
        self.jobs.iter().filter(|e| e.cheap && !e.needs_permit).count()
    }

    /// The best-scored cheap job (no permit job), for a worker of another lane.
    pub(super) fn pop_cheap(&mut self) -> Option<Job> {
        let cheap = cheap_first();
        let best = self
            .jobs
            .iter()
            .enumerate()
            .filter(|(_, e)| e.cheap && !e.needs_permit)
            .min_by_key(|(_, e)| e.score(self.bound_first, self.deferred_last, cheap))
            .map(|(idx, _)| idx)?;
        // Not counted in `pops`: aging measures this lane's own service.
        // `swap_remove` is O(1); equal scores never tie because `seq` is unique.
        Some(self.jobs.swap_remove(best).job)
    }

    pub(super) fn pop(&mut self) -> Option<Job> {
        self.pop_where(true).map(|(job, _)| job)
    }

    /// The next job, reserving a permit for it when it needs one: `try_reserve`
    /// is asked only while a permit job is queued, and permit jobs are passed
    /// over while it answers `None`, so a worker never sits in a permit wait
    /// while a smaller job is queued behind it. `None` with jobs left = every
    /// one needs a permit and none is free: wait and ask again. `try_reserve`
    /// gets the size (`priority`'s low 24 bits: the SPIR-V bytes of a requeued
    /// compute job) of the permit job that would be served.
    pub(super) fn pop_reserving<P>(&mut self, try_reserve: impl FnOnce(usize) -> Option<P>) -> Option<(Job, Option<P>)> {
        if let Some(job) = self.front.pop_front() {
            return Some((job, None));
        }
        // The job served with a permit free; ask for one only if it needs one.
        let best = self.select(true)?;
        if !self.jobs[best].needs_permit {
            return self.take(best).map(|(job, _)| (job, None));
        }
        let size = self.jobs[best].priority & ((1 << 24) - 1);
        match try_reserve(size) {
            Some(permit) => self.take(best).map(|(job, _)| (job, Some(permit))),
            None => self.pop_where(false).map(|(job, _)| (job, None)),
        }
    }

    /// The next job and whether it needs a permit; permit jobs are eligible
    /// only when `permit_free`.
    fn pop_where(&mut self, permit_free: bool) -> Option<(Job, bool)> {
        if let Some(job) = self.front.pop_front() {
            return Some((job, false));
        }
        let best = self.select(permit_free)?;
        self.take(best)
    }

    fn take(&mut self, best: usize) -> Option<(Job, bool)> {
        self.pops += 1;
        // `swap_remove` is O(1): equal scores never tie (`seq` is unique),
        // so position in `self.jobs` has no effect on service order.
        let e = self.jobs.swap_remove(best);
        Some((e.job, e.needs_permit))
    }

    /// The index [`Self::pop_where`] would serve (front jobs aside).
    ///
    /// Evaluates `any_plain`, `any_wanted`, aged candidates, and the best
    /// scored candidate in a single pass with one urgency load per job.
    fn select(&self, permit_free: bool) -> Option<usize> {
        let pops = self.pops;
        let check_aged = pops % AGED_EVERY == 0;
        let cheap = cheap_first();
        let bound_first = self.bound_first;
        let deferred_last = self.deferred_last;

        let mut any_plain = false;
        let mut any_plain_wanted = false;
        let mut any_def_wanted = false;

        // Track oldest aged entry per (deferred, unwanted) bucket so exact
        // eligibility rules resolve after the single scan.
        let mut aged_pw: Option<(u64, usize)> = None;
        let mut aged_pu: Option<(u64, usize)> = None;
        let mut aged_dw: Option<(u64, usize)> = None;
        let mut aged_du: Option<(u64, usize)> = None;

        let mut best_scored: Option<((bool, bool, bool, usize, usize, u64), usize)> = None;

        let update_min = |slot: &mut Option<(u64, usize)>, seq: u64, idx: usize| {
            if slot.is_none_or(|(best_seq, _)| seq < best_seq) {
                *slot = Some((seq, idx));
            }
        };

        for (idx, e) in self.jobs.iter().enumerate() {
            if !permit_free && e.needs_permit {
                continue;
            }
            let raw_urgency = e.urgency.as_ref().map_or(0, |b| b.load(Ordering::Relaxed));
            let unwanted = raw_urgency == 0;
            let deferred = e.deferred();
            if !deferred {
                any_plain = true;
                if !unwanted {
                    any_plain_wanted = true;
                }
            } else if !unwanted {
                any_def_wanted = true;
            }
            if check_aged && e.aged(pops) {
                match (deferred, unwanted) {
                    (false, false) => update_min(&mut aged_pw, e.seq, idx),
                    (false, true) => update_min(&mut aged_pu, e.seq, idx),
                    (true, false) => update_min(&mut aged_dw, e.seq, idx),
                    (true, true) => update_min(&mut aged_du, e.seq, idx),
                }
            }
            let tier = e.priority >> 24;
            let size = e.priority & ((1 << 24) - 1);
            let urgency = raw_urgency.min(MAX_URGENCY) as usize;
            let score = (
                cheap && !e.cheap,
                deferred_last && deferred,
                bound_first && unwanted,
                tier,
                size / (1 + urgency),
                e.seq,
            );
            if best_scored.is_none_or(|(best_score, _)| score < best_score) {
                best_scored = Some((score, idx));
            }
        }

        if check_aged {
            let exclude_deferred = deferred_last && any_plain;
            let exclude_unwanted = bound_first && (any_plain_wanted || (!exclude_deferred && any_def_wanted));
            let mut oldest: Option<(u64, usize)> = aged_pw;
            if !exclude_unwanted && let Some(c) = aged_pu && oldest.is_none_or(|(s, _)| c.0 < s) {
                oldest = Some(c);
            }
            if !exclude_deferred {
                if let Some(c) = aged_dw && oldest.is_none_or(|(s, _)| c.0 < s) {
                    oldest = Some(c);
                }
                if !exclude_unwanted && let Some(c) = aged_du && oldest.is_none_or(|(s, _)| c.0 < s) {
                    oldest = Some(c);
                }
            }
            if let Some((_, idx)) = oldest {
                return Some(idx);
            }
        }

        best_scored.map(|(_, idx)| idx)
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
    fn deferred_last_serves_primed_lit_world_jobs_before_asked_for_ray_tracing() {
        let _serial = crate::test_serial::lock();
        let run = |deferred_last: bool| {
            let order = Arc::new(Mutex::new(Vec::new()));
            let push = pusher(&order);
            let mut q = Queue::compute(deferred_last);
            let asked = Arc::new(AtomicU64::new(8));
            push(&mut q, (64 << 24) + 300_000, Some(Arc::clone(&asked)), "rt-resolve-bound");
            push(&mut q, 9_000, Some(Arc::new(AtomicU64::new(0))), "lighting-primed");
            push(&mut q, (1 << 24) + 40_000, Some(Arc::clone(&asked)), "normal-bound");
            push(&mut q, (64 << 24) + 100_000, Some(Arc::new(AtomicU64::new(0))), "rt-primed");
            // Every job aged: aging must not lift a deferred one under the switch.
            q.pops = AGING_POPS * AGED_EVERY;
            drain(&mut q);
            let v = order.lock().clone();
            v
        };
        assert_eq!(run(true), ["normal-bound", "lighting-primed", "rt-resolve-bound", "rt-primed"]);
        // The default keeps bound-first over tier for asked-for deferred jobs.
        let default = run(false);
        assert!(default.iter().position(|t| *t == "rt-resolve-bound") < default.iter().position(|t| *t == "lighting-primed"));
    }

    #[test]
    fn cheap_hits_are_served_before_cold_builds_of_a_better_tier() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut q = Queue::default();
        let push = |q: &mut Queue, priority: usize, cheap: bool, tag: &str| {
            let (order, tag) = (Arc::clone(&order), tag.to_owned());
            q.push_graphics(priority, None, cheap, Box::new(move || order.lock().push(tag)));
        };
        push(&mut q, 100, false, "cold-small");
        push(&mut q, 3_000_000, true, "hit-gbuffer");
        push(&mut q, 20_000_000, true, "hit-secondary");
        drain(&mut q);
        let got = order.lock().clone();
        if cheap_first() {
            assert_eq!(got, ["hit-gbuffer", "hit-secondary", "cold-small"]);
        } else {
            assert_eq!(got, ["cold-small", "hit-gbuffer", "hit-secondary"]);
        }
    }

    #[test]
    fn the_split_counts_wanted_and_deferred_jobs() {
        let _serial = crate::test_serial::lock();
        let mut q = Queue::bound_first();
        let asked = Arc::new(AtomicU64::new(3));
        q.push((64 << 24) + 1_200_000, Some(Arc::clone(&asked)), Box::new(|| {}));
        q.push((64 << 24) + 900_000, Some(Arc::new(AtomicU64::new(0))), Box::new(|| {}));
        q.push(40_000, Some(asked), Box::new(|| {}));
        q.push(50_000, None, Box::new(|| {}));
        q.push_front(Box::new(|| {}));
        assert_eq!(q.split(), (3, 2), "front + two asked-for; two ray-tracing tier");
    }

    #[test]
    fn permit_jobs_are_passed_over_while_no_permit_is_free() {
        let _serial = crate::test_serial::lock();
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut q = Queue::bound_first();
        let push = |q: &mut Queue, priority: usize, permit: bool, tag: &str| {
            let (order, tag) = (Arc::clone(&order), tag.to_owned());
            let wanted = Arc::new(AtomicU64::new(1));
            q.push_job(priority, Some(wanted), permit, Box::new(move || order.lock().push(tag)));
        };
        // Two cold >1 MiB giants ahead of a 700 KiB one by score.
        push(&mut q, 1_500_000, true, "giant-a");
        push(&mut q, 1_600_000, true, "giant-b");
        push(&mut q, 700_000, false, "mid");
        // No permit: the mid job is served, the giants are not taken.
        let (job, permit) = q.pop_reserving(|_| None::<u8>).expect("the mid job");
        job();
        assert_eq!(permit, None);
        assert!(q.pop_reserving(|_| None::<u8>).is_none(), "only permit jobs left and none free");
        assert_eq!(q.len(), 2);
        // A permit frees: the best giant gets it, the reservation travels with it.
        let (job, permit) = q.pop_reserving(|size| (size == 1_500_000).then_some(7u8)).expect("a giant");
        job();
        assert_eq!(permit, Some(7));
        // A job that needs none never keeps a reservation.
        push(&mut q, 10, false, "small");
        let (job, permit) = q.pop_reserving(|_| Some(9u8)).expect("the small job");
        job();
        assert_eq!(permit, None);
        assert_eq!(*order.lock(), ["mid", "giant-a", "small"]);
        // Without a permit asked for (no permit job queued) `try_reserve` is not called.
        let mut q = Queue::default();
        q.push(5, None, Box::new(|| {}));
        assert!(q.pop_reserving(|_| -> Option<u8> { panic!("asked for a permit") }).is_some());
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

    #[test]
    fn select_single_pass_matches_reference() {
        let _serial = crate::test_serial::lock();
        let ref_select = |q: &Queue, permit_free: bool| -> Option<usize> {
            let cheap = cheap_first();
            let eligible = |e: &QueuedJob| permit_free || !e.needs_permit;
            let any_plain = q.jobs.iter().any(|e| eligible(e) && !e.deferred());
            let any_wanted = q
                .jobs
                .iter()
                .any(|e| eligible(e) && (!q.deferred_last || !any_plain || !e.deferred()) && !e.unwanted());
            let aged = (q.pops % AGED_EVERY == 0)
                .then(|| {
                    q.jobs
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| {
                            eligible(e)
                                && e.aged(q.pops)
                                && (!q.deferred_last || !any_plain || !e.deferred())
                                && (!q.bound_first || !any_wanted || !e.unwanted())
                        })
                        .min_by_key(|(_, e)| e.seq)
                        .map(|(i, _)| i)
                })
                .flatten();
            aged.or_else(|| {
                q.jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| eligible(e))
                    .min_by_key(|(_, e)| e.score(q.bound_first, q.deferred_last, cheap))
                    .map(|(i, _)| i)
            })
        };

        for bound_first in [false, true] {
            for deferred_last in [false, true] {
                for permit_free in [false, true] {
                    for pops in [AGING_POPS * AGED_EVERY, AGING_POPS * AGED_EVERY + 1] {
                        let mut q = Queue { bound_first, deferred_last, ..Queue::default() };
                        // Mix plain/deferred, wanted/unwanted, cheap/cold, permit/non-permit, aged/fresh.
                        for i in 0..24usize {
                            let deferred = i % 3 == 0;
                            let wanted = i % 2 == 0;
                            let cheap = i % 4 == 0;
                            let permit = i % 5 == 0;
                            let born = if i % 2 == 0 { 0 } else { pops };
                            let priority = (if deferred { DEFERRED_TIER + (i % 2) } else { i % 3 } << 24)
                                + (i * 97 + 13);
                            let urgency = wanted.then(|| Arc::new(AtomicU64::new(((i % 7) + 1) as u64)));
                            q.jobs.push(QueuedJob {
                                priority,
                                seq: (23 - i) as u64,
                                born,
                                urgency,
                                needs_permit: permit,
                                cheap,
                                job: Box::new(|| {}),
                            });
                        }
                        q.pops = pops;
                        assert_eq!(
                            q.select(permit_free),
                            ref_select(&q, permit_free),
                            "bound_first={bound_first} deferred_last={deferred_last} permit_free={permit_free} pops={pops}"
                        );
                    }
                }
            }
        }
    }
}
