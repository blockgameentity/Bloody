//! `VICTORY_PUBLISH_SMOOTH=1` (off; runtime, no warm): one slow descriptor holds back itself, not the publish.
//!
//! **The defect (`r200-base`, `r200-rt-all`).** A publish ended when its *last* slot was stamped, and one stamp can take a second: it may
//! import memory, detile a texture, wait for a tile or for another thread. The 1,817 ms publish of `heap-publish` had 194 slots and
//! one stamp of 1,814 ms in it; the 869 ms one had 22. Nothing it had stamped was recorded meanwhile, no later write was taken, and a
//! submission with a bake (`list::bake`) waits for the publish to *end*: 504 of the 617 ms of the worst frame. Under 256 slots the
//! stamps also ran one after the other, on the title's submitting thread for the first publish of the run: 96 slots, 557-613 ms.
//!
//! **The rule.** A publish gathers as before, hands its slots to the `heap-late-N` threads, which take them one at a time, and
//! waits [`BUDGET`] at most. What is not stamped by then stays with those threads; the next publish goes on. A slot has one entry here,
//! so no two of them stamp it at once: written again while it is being stamped, it is stamped again afterwards.
//!
//! **What may read a slot before its stamp: nothing new.** The worker has always stamped behind the title (`heap_light`); a slot keeps
//! the title's own record until then, never a stand-in. Whoever has to know asks: a bake waits for the slots it names ([`Late::holds`]) and
//! the first publish, which the title waits for, for every slot written before it ([`Late::finish`]), with the calling thread stamping too.
//! So that little is left to that one, the worker stamps from `SetDescriptorHeaps` on, without showing the heap's address.
//!
//! Counters `publish_smooth.*`: `left_over` slots not stamped when their publish went on, `late_max_us` the longest from its hand-over to its
//! stamp, `stamp_max_us` one stamp, `first_us` / `first_slots` what the title waited for in the first publish and how many slots were left to
//! it, `active` the slots not stamped now (0 at the end), `panicked` must be 0.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use parking_lot::Condvar;
use rustc_hash::FxHashMap;

use super::heap_stamp::{Stamped, commit_locked, stamp_one};
use super::*;

/// The longest a publish of the worker waits for its slots.
pub(super) const BUDGET: Duration = Duration::from_millis(8);
const THREADS: usize = 8;
/// Threads that take part whatever the backlog, and slots of backlog that bring in one more.
const FEW: usize = 3;
const MORE: usize = 32;
/// Stamps recorded together.
const COMMIT: usize = 32;

#[cfg(test)]
pub(super) static TEST_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn parse_enabled(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1" | "on" | "true"))
}

/// Whether publishes hand their slots over. Off by default: bindless shaders
/// read `ResourceDescriptorHeap` directly without waiting on `heap-late`, so
/// deferring ready slots left 122k+ slots unstamped for up to 1.59 s (`s60-v2-main`).
/// Needs the worker and the light path.
pub(super) fn on() -> bool {
    #[cfg(test)]
    match TEST_ON.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("VICTORY_PUBLISH_SMOOTH").ok().as_deref())
            && fast_scan()
            && async_publish()
            && light::enabled();
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        pub(super) mod tally { $(pub(in super::super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("publish_smooth.", stringify!($name)).to_owned(), tally::$name.load(Ordering::Relaxed)));)*
            out.push(("publish_smooth.active".to_owned(), LATE.inner.lock().active.len() as u64));
        }
    };
}
tallies!(publishes, slots, left_over, again, gone, late_max_us, stamp_max_us, prewarmed, first_us, first_slots, panicked, bake_owed, bake_named);

/// The heap a slot was gathered from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Of {
    pub start: u64,
    pub count: u32,
    pub step: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    Queued,
    Running,
    /// Stamped; its result waits in `done`.
    Stamped,
}

struct Entry {
    of: Of,
    i: usize,
    words: [u32; 3],
    /// Order of hand-over; names the stamp a result belongs to.
    seq: u64,
    at: At,
    /// Handed over again while `Running`.
    again: Option<(Of, [u32; 3])>,
    since: Instant,
}

#[derive(Default)]
struct Inner {
    /// By slot address.
    entries: FxHashMap<u64, Entry>,
    queue: VecDeque<u64>,
    /// Slots not stamped yet, by order of hand-over.
    active: BTreeMap<u64, u64>,
    done: Vec<(u64, u64, Of, Stamped)>,
    seq: u64,
}

pub(super) struct Late {
    inner: Mutex<Inner>,
    /// Slots were queued.
    work: Condvar,
    /// Slots were stamped.
    stamped: Condvar,
}

pub(super) static LATE: std::sync::LazyLock<Late> =
    std::sync::LazyLock::new(|| Late { inner: Mutex::new(Inner::default()), work: Condvar::new(), stamped: Condvar::new() });

/// Tests: called with the slot before it is stamped, no lock held.
#[cfg(test)]
pub(super) static TEST_STAMP: Mutex<Option<std::sync::Arc<dyn Fn(u64) + Send + Sync>>> = Mutex::new(None);

struct Taken {
    slot: u64,
    seq: u64,
    of: Of,
    job: Job,
    since: Instant,
}

impl Inner {
    fn put(&mut self, slot: u64, of: Of, i: usize, words: [u32; 3]) {
        if let Some(e) = self.entries.get_mut(&slot) {
            match e.at {
                // Its place in the order stays: whoever waits for the older write waits for this one.
                At::Queued => {
                    (e.of, e.i, e.words) = (of, i, words);
                    return;
                }
                At::Running => {
                    e.again = Some((of, words));
                    return;
                }
                At::Stamped => {}
            }
        }
        self.seq += 1;
        let seq = self.seq;
        self.entries.insert(slot, Entry { of, i, words, seq, at: At::Queued, again: None, since: Instant::now() });
        self.active.insert(seq, slot);
        self.queue.push_back(slot);
    }

    /// The next slot to stamp. One whose heap is gone is dropped: its memory may be, too.
    fn take(&mut self) -> Option<Taken> {
        while let Some(slot) = self.queue.pop_front() {
            let Some(e) = self.entries.get_mut(&slot).filter(|e| e.at == At::Queued) else { continue };
            if !in_heap(slot) {
                self.active.remove(&e.seq);
                self.entries.remove(&slot);
                tally::gone.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            e.at = At::Running;
            return Some(Taken { slot, seq: e.seq, of: e.of, job: Job { i: e.i, words: e.words }, since: e.since });
        }
        None
    }

    /// Whether the slot has to be stamped again.
    fn finish(&mut self, t: &Taken, result: Stamped) -> bool {
        let Some(e) = self.entries.get_mut(&t.slot) else { return false };
        let Some((of, words)) = e.again.take() else {
            e.at = At::Stamped;
            self.active.remove(&t.seq);
            self.done.push((t.slot, t.seq, t.of, result));
            return false;
        };
        tally::again.fetch_add(1, Ordering::Relaxed);
        // Its place in the order stays: a publish that handed it over again waits for this stamp, not for the one that ended.
        (e.at, e.of, e.i, e.words) = (At::Queued, of, ((t.slot - of.start) / of.step.max(1)) as usize, words);
        self.queue.push_front(t.slot);
        true
    }

    fn first_active(&self) -> u64 {
        self.active.first_key_value().map_or(u64::MAX, |(&seq, _)| seq)
    }
}

impl Late {
    /// Takes `jobs`, whose slots `heap` marks as deferred. The caller holds `HEAP`, so a result of an older stamp is recorded either before
    /// the slot was read again or not at all. Returns the sequence range newly queued by this call.
    pub(super) fn submit(&self, heap: &mut Heap, jobs: &[Job]) -> Option<(u64, u64)> {
        if jobs.is_empty() {
            return None;
        }
        let of = Of { start: heap.start, count: heap.count, step: heap.step };
        let mut inner = self.inner.lock();
        let from = inner.seq + 1;
        for job in jobs {
            heap.seen[job.i] = Seen(job.words, State::Deferred);
            inner.put(of.start + job.i as u64 * of.step, of, job.i, job.words);
        }
        let to = inner.seq;
        drop(inner);
        tally::slots.fetch_add(jobs.len() as u64, Ordering::Relaxed);
        let _ = start_threads();
        self.work.notify_all();
        (from <= to).then_some((from, to))
    }

    /// Everything handed over so far, for [`Self::finish`].
    pub(super) fn mark(&self) -> u64 {
        self.inner.lock().seq
    }

    /// Waits until slots queued in `from..=to` are stamped, `limit` at most.
    /// Does not sleep behind an unrelated slow slot left over from an earlier publish.
    pub(super) fn wait_range(&self, from: u64, to: u64, limit: Duration) -> usize {
        let until = Instant::now() + limit;
        let mut inner = self.inner.lock();
        while inner.active.range(from..=to).next().is_some() {
            if self.stamped.wait_until(&mut inner, until).timed_out() {
                break;
            }
        }
        inner.active.range(from..=to).count()
    }

    /// Stamps on this thread too until what was handed over before `mark` is stamped.
    pub(super) fn finish(&self, mark: u64) {
        loop {
            let taken = {
                let mut inner = self.inner.lock();
                if inner.first_active() > mark {
                    break;
                }
                let taken = inner.take();
                if taken.is_none() && inner.first_active() <= mark {
                    // Not without end: a slot whose heap went is dropped without a word.
                    self.stamped.wait_for(&mut inner, Duration::from_millis(2));
                }
                taken
            };
            if let Some(t) = taken {
                self.stamp(&t);
            }
        }
        self.commit();
    }

    fn stamp(&self, t: &Taken) {
        let began = Instant::now();
        let result = std::panic::catch_unwind(|| {
            #[cfg(test)]
            {
                let f = TEST_STAMP.lock().clone();
                if let Some(f) = f {
                    f(t.slot);
                }
            }
            let _scan = crate::list::stamp_cbv::ScanGuard::enter();
            stamp_one(t.of.start, t.of.step, &t.job)
        })
        .unwrap_or_else(|_| {
            tally::panicked.fetch_add(1, Ordering::Relaxed);
            (t.job.i, t.job.words, State::Open, false)
        });
        tally::stamp_max_us.fetch_max(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        tally::late_max_us.fetch_max(t.since.elapsed().as_micros() as u64, Ordering::Relaxed);
        let (again, full) = {
            let mut inner = self.inner.lock();
            (inner.finish(t, result), inner.done.len() >= COMMIT || inner.queue.is_empty())
        };
        if again {
            self.work.notify_all();
        }
        self.stamped.notify_all();
        crate::list::bake::wake();
        if full {
            self.commit();
        }
    }

    /// Records what has been stamped. A slot handed over again since is left to its newer stamp.
    pub(super) fn commit(&self) {
        if self.inner.lock().done.is_empty() {
            return;
        }
        let mut heap = HEAP.lock();
        let mut inner = self.inner.lock();
        let now = Of { start: heap.start, count: heap.count, step: heap.step };
        let mut results = Vec::new();
        for (slot, seq, of, result) in std::mem::take(&mut inner.done) {
            if inner.entries.get(&slot).is_some_and(|e| e.seq == seq) {
                inner.entries.remove(&slot);
                if of == now {
                    results.push(result);
                }
            }
        }
        drop(inner);
        commit_locked(&mut heap, &results, true);
    }

    /// The slots not stamped yet.
    pub(super) fn active(&self) -> Vec<u64> {
        self.inner.lock().active.values().copied().collect()
    }

    /// Stamps `slots` before the others.
    pub(super) fn hurry(&self, slots: &[u64]) {
        let mut inner = self.inner.lock();
        let first: Vec<u64> =
            slots.iter().copied().filter(|s| inner.entries.get(s).is_some_and(|e| e.at == At::Queued)).collect();
        // Their old places are passed over: by then the entry is not `Queued`, or it is a newer write, stamped earlier.
        first.into_iter().for_each(|s| inner.queue.push_front(s));
    }

    fn run(&self, k: usize) {
        loop {
            let taken = {
                let mut inner = self.inner.lock();
                loop {
                    if (k < FEW || inner.queue.len() > (k - FEW + 1) * MORE)
                        && let Some(t) = inner.take()
                    {
                        break t;
                    }
                    self.work.wait(&mut inner);
                }
            };
            self.stamp(&taken);
        }
    }
}

/// Whether there are threads to hand slots to; without, the publish stamps all of them itself.
fn start_threads() -> bool {
    static ANY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ANY.get_or_init(|| {
        let made: Vec<usize> = (0..THREADS).filter(|&k| std::thread::Builder::new().name(format!("heap-late-{k}")).spawn(move || LATE.run(k)).is_ok()).collect();
        if made.len() < THREADS {
            tracing::warn!(?made, "not all heap-late threads");
        }
        made.iter().any(|&k| k < FEW)
    })
}

/// The end of a publish whose slots were handed over. `title`: the title waits for it, so all must be stamped.
pub(super) fn end(serial: &mut Option<parking_lot::MutexGuard<'static, ()>>, range: Option<(u64, u64)>, title: bool) -> usize {
    tally::publishes.fetch_add(1, Ordering::Relaxed);
    if title {
        let began = Instant::now();
        let left = LATE.active().len();
        LATE.finish(LATE.mark());
        if !light::active() {
            tally::first_slots.fetch_max(left as u64, Ordering::Relaxed);
            tally::first_us.fetch_max(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        return 0;
    }
    // Nothing below needs it, and the title may be waiting for it.
    *serial = None;
    if !start_threads() {
        LATE.finish(LATE.mark());
    }
    let left = range.map_or(0, |(from, to)| LATE.wait_range(from, to, BUDGET));
    LATE.commit();
    tally::left_over.fetch_add(left as u64, Ordering::Relaxed);
    left
}

/// A publish of the worker before the title's first one: it stamps, but the heap's address stays unknown to the title.
pub(super) fn prewarm(title: bool) -> bool {
    let pre = !title && on() && !light::active();
    if pre {
        tally::prewarmed.fetch_add(1, Ordering::Relaxed);
    }
    pre
}

/// The slots not stamped yet, for a bake.
pub(in crate::list) fn active_slots() -> Vec<u64> {
    LATE.active()
}

/// Stamps `slots` before the others.
pub(in crate::list) fn hurry(slots: &[u64]) {
    LATE.hurry(slots);
}

/// A bake met `owed` slots not stamped and waits for `named` of them.
pub(in crate::list) fn note_bake(owed: usize, named: usize) {
    tally::bake_owed.fetch_add(owed as u64, Ordering::Relaxed);
    tally::bake_named.fetch_add(named as u64, Ordering::Relaxed);
}

#[cfg(test)]
#[path = "heap_late_tests.rs"]
mod tests;
