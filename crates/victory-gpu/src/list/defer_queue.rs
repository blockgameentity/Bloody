//! Lock-free SPSC chunked queue for [`super::defer`].
//!
//! One producer (D3D12: a list is recorded by one thread at a time) writes into
//! cache-line-separated chunks with no mutex lock per record. One consumer at a
//! time (`running: AtomicBool`) executes ops in exact call order.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*, fence};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::pool::{CALLER_RUN, DRAINS_WAITED, DRAIN_US, SUBMIT_PARALLEL_LISTS, SUBMIT_WAITS, pool, record_reason};
use super::{Op, REPLAYING};
use super::super::This;

/// Ops per queue chunk: large enough that allocations are rare, small enough
/// that short lists stay compact.
const CHUNK_CAP: usize = 64;
/// Ops queued on a list before waking a sleeping worker; `Close` wakes at once.
const WAKE_BATCH: u64 = 4;
/// Maximum ops a worker runs on one list before checking other queued lists
/// (keeps going past this when a waiter or `Close` is pending).
const WORKER_BATCH: usize = 64;
/// How long a draining caller spins on `running` before parking on the condvar.
const WAIT_SPIN: Duration = Duration::from_micros(20);

/// Why a caller waited for or helped drain a deferred queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(in crate::list) enum DrainReason {
    Reset = 0,
    Release = 1,
    VulkanRead = 2,
    Submit = 3,
    Test = 4,
}

impl DrainReason {
    pub(super) const COUNT: usize = 5;
    pub(super) const NAMES: [&'static str; Self::COUNT] = ["reset", "release", "vulkan_read", "submit", "test"];
}

struct Chunk {
    next: AtomicPtr<Chunk>,
    /// Initialized slots published (Release) by the producer (`0..=CHUNK_CAP`).
    /// When `CHUNK_CAP`, `next` is already written before this store.
    tail: AtomicUsize,
    slots: [UnsafeCell<MaybeUninit<Op>>; CHUNK_CAP],
}

impl Chunk {
    fn new_boxed() -> *mut Chunk {
        let slots = std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit()));
        Box::into_raw(Box::new(Chunk {
            next: AtomicPtr::new(std::ptr::null_mut()),
            tail: AtomicUsize::new(0),
            slots,
        }))
    }
}

#[repr(align(64))]
struct Aligned<T>(T);

/// The calls of one list that have not run.
pub(in crate::list) struct Queue {
    list: This,
    // Producer cache line (written only by the single recording thread).
    prod_chunk: Aligned<AtomicPtr<Chunk>>,
    prod_idx: AtomicUsize,
    last_woken: AtomicU64,
    pushed: AtomicU64,
    // Consumer cache line (written only while holding `running`).
    cons_chunk: Aligned<AtomicPtr<Chunk>>,
    cons_idx: AtomicUsize,
    done: AtomicU64,
    // Coordination state.
    spare: AtomicPtr<Chunk>,
    running: AtomicBool,
    scheduled: AtomicBool,
    closed: AtomicBool,
    dead: AtomicBool,
    waiters: AtomicUsize,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
}

// SAFETY: `list` is only dereferenced by ops while the list is alive (`Queue::close_for_good`
// sets `dead = true` and waits for `running == false` before `List` is freed).
unsafe impl Send for Queue {}
// SAFETY: producer fields are accessed solely by the single D3D12 recording thread; consumer
// fields solely by the unique holder of `running`; all other fields are atomics or `parking_lot`.
unsafe impl Sync for Queue {}

struct RunGuard<'a> {
    queue: &'a Queue,
    was_replaying: bool,
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        REPLAYING.set(self.was_replaying);
        self.queue.running.store(false, Release);
        fence(SeqCst);
        if self.queue.waiters.load(Relaxed) > 0 {
            let _g = self.queue.wait_mu.lock();
            self.queue.wait_cv.notify_all();
        }
    }
}

impl Queue {
    pub(in crate::list) fn new(list: This) -> Arc<Queue> {
        let initial = Chunk::new_boxed();
        Arc::new(Queue {
            list,
            prod_chunk: Aligned(AtomicPtr::new(initial)),
            prod_idx: AtomicUsize::new(0),
            last_woken: AtomicU64::new(0),
            pushed: AtomicU64::new(0),
            cons_chunk: Aligned(AtomicPtr::new(initial)),
            cons_idx: AtomicUsize::new(0),
            done: AtomicU64::new(0),
            spare: AtomicPtr::new(std::ptr::null_mut()),
            running: AtomicBool::new(false),
            scheduled: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            waiters: AtomicUsize::new(0),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
        })
    }

    #[inline]
    pub(super) fn list(&self) -> This {
        self.list
    }

    #[inline]
    pub(super) fn is_dead(&self) -> bool {
        self.dead.load(Acquire)
    }

    #[inline]
    pub(super) fn clear_scheduled(&self) {
        self.scheduled.store(false, Release);
    }

    #[inline]
    pub(super) fn try_mark_scheduled(&self) -> bool {
        !self.scheduled.swap(true, AcqRel)
    }

    #[inline]
    pub(super) fn has_pending(&self) -> bool {
        self.pushed.load(Acquire) != self.done.load(Acquire)
    }

    #[inline]
    pub(super) fn is_running(&self) -> bool {
        self.running.load(Acquire)
    }

    #[inline]
    pub(in crate::list) fn is_busy(&self) -> bool {
        self.has_pending() || self.is_running()
    }

    #[inline]
    fn take_or_alloc_chunk(&self) -> *mut Chunk {
        let spare = self.spare.swap(std::ptr::null_mut(), AcqRel);
        if !spare.is_null() {
            // SAFETY: sole owner after swap; reset before publishing via `next`/`tail`.
            unsafe {
                (*spare).next.store(std::ptr::null_mut(), Relaxed);
                (*spare).tail.store(0, Relaxed);
            }
            spare
        } else {
            Chunk::new_boxed()
        }
    }

    #[inline]
    fn recycle_chunk(&self, chunk: *mut Chunk) {
        if self
            .spare
            .compare_exchange(std::ptr::null_mut(), chunk, AcqRel, Relaxed)
            .is_err()
        {
            // SAFETY: consumer already read every slot and `next` from `chunk`.
            unsafe { drop(Box::from_raw(chunk)) };
        }
    }

    pub(super) fn push(self: &Arc<Self>, op: Op, force_wake: bool) {
        let chunk = self.prod_chunk.0.load(Relaxed);
        let idx = self.prod_idx.load(Relaxed);
        debug_assert!(!chunk.is_null() && idx < CHUNK_CAP);
        // SAFETY: sole producer writes an uninitialized slot below `CHUNK_CAP`.
        unsafe { (*(*chunk).slots[idx].get()).write(op) };
        if idx + 1 == CHUNK_CAP {
            let next = self.take_or_alloc_chunk();
            // SAFETY: `chunk` is live until consumer observes `tail == CHUNK_CAP` below.
            unsafe {
                (*chunk).next.store(next, Relaxed);
                (*chunk).tail.store(CHUNK_CAP, Release);
            }
            self.prod_chunk.0.store(next, Relaxed);
            self.prod_idx.store(0, Relaxed);
        } else {
            // SAFETY: `chunk` is live; `Release` publishes the written slot.
            unsafe { (*chunk).tail.store(idx + 1, Release) };
            self.prod_idx.store(idx + 1, Relaxed);
        }
        let new_p = self.pushed.load(Relaxed) + 1;
        if force_wake {
            self.closed.store(true, Release);
        }
        self.pushed.store(new_p, Release);
        #[cfg(test)]
        if super::NO_WAKE.get() {
            return;
        }
        if force_wake || new_p.wrapping_sub(self.last_woken.load(Relaxed)) >= WAKE_BATCH {
            self.last_woken.store(new_p, Relaxed);
            self.ensure_scheduled();
        }
    }

    fn ensure_scheduled(self: &Arc<Self>) {
        fence(SeqCst);
        if !self.scheduled.load(Relaxed) && !self.scheduled.swap(true, AcqRel) {
            if !self.dead.load(Acquire) {
                pool().enqueue(Arc::clone(self));
            } else {
                self.scheduled.store(false, Release);
            }
        }
    }

    /// Tries to become the sole consumer and run queued ops.
    /// Returns `(ops_ran, acquired_consumer)`.
    pub(super) fn run_pending(&self, run_to_empty: bool) -> (usize, bool) {
        if self.running.compare_exchange(false, true, SeqCst, Relaxed).is_err() {
            return (0, false);
        }
        let _guard = RunGuard { queue: self, was_replaying: REPLAYING.replace(true) };
        if self.dead.load(Acquire) {
            return (0, true);
        }
        let mut chunk = self.cons_chunk.0.load(Relaxed);
        let mut idx = self.cons_idx.load(Relaxed);
        let mut done = self.done.load(Relaxed);
        let mut ran = 0usize;
        loop {
            if chunk.is_null() {
                break;
            }
            // SAFETY: consumer holds `running == true`, and `dead` was false.
            let avail = unsafe { (*chunk).tail.load(Acquire) };
            while idx < avail {
                // SAFETY: slot `idx < avail` was published with `Release`.
                let op = unsafe { (*(*chunk).slots[idx].get()).assume_init_read() };
                idx += 1;
                op.run(self.list);
                ran += 1;
                done += 1;
                if idx == CHUNK_CAP {
                    break;
                }
                if !run_to_empty
                    && ran >= WORKER_BATCH
                    && self.waiters.load(Relaxed) == 0
                    && !self.closed.load(Relaxed)
                {
                    self.cons_chunk.0.store(chunk, Relaxed);
                    self.cons_idx.store(idx, Relaxed);
                    self.done.store(done, Release);
                    return (ran, true);
                }
            }
            if idx == CHUNK_CAP {
                // SAFETY: `next` was stored before `tail == CHUNK_CAP` with `Release`.
                let next = unsafe { (*chunk).next.load(Acquire) };
                debug_assert!(!next.is_null());
                self.cons_chunk.0.store(next, Relaxed);
                self.cons_idx.store(0, Relaxed);
                self.done.store(done, Release);
                self.recycle_chunk(chunk);
                chunk = next;
                idx = 0;
                continue;
            }
            self.cons_chunk.0.store(chunk, Relaxed);
            self.cons_idx.store(idx, Relaxed);
            self.done.store(done, Release);
            // SAFETY: `chunk` is live and still current.
            if unsafe { (*chunk).tail.load(Acquire) } == idx {
                break;
            }
        }
        if !self.has_pending() {
            self.closed.store(false, Release);
        }
        (ran, true)
    }

    fn wait_for_finish(&self) {
        let spin_start = Instant::now();
        while self.running.load(Acquire) && spin_start.elapsed() < WAIT_SPIN {
            std::hint::spin_loop();
        }
        if !self.running.load(Acquire) {
            return;
        }
        self.waiters.fetch_add(1, Relaxed);
        fence(SeqCst);
        if self.running.load(Acquire) {
            let mut g = self.wait_mu.lock();
            while self.running.load(Acquire) {
                self.wait_cv.wait(&mut g);
            }
        }
        self.waiters.fetch_sub(1, Relaxed);
    }

    /// Every call made so far has run when this returns (helps with this list only).
    pub(in crate::list) fn drain(&self, reason: DrainReason) {
        if !self.is_busy() || REPLAYING.get() {
            return;
        }
        let _span = crate::critspan::WAIT_DEFER.span();
        let started = Instant::now();
        let mut ran_total = 0usize;
        loop {
            if self.has_pending() {
                let (ran, acquired) = self.run_pending(true);
                if acquired {
                    ran_total += ran;
                    if !self.is_busy() {
                        break;
                    }
                    continue;
                }
            }
            if self.is_running() {
                self.wait_for_finish();
            }
            if !self.is_busy() {
                break;
            }
        }
        if reason == DrainReason::Reset {
            self.closed.store(false, Release);
        }
        let elapsed_us = started.elapsed().as_micros() as u64;
        CALLER_RUN.fetch_add(ran_total as u64, Relaxed);
        DRAINS_WAITED.fetch_add(1, Relaxed);
        DRAIN_US.fetch_add(elapsed_us, Relaxed);
        record_reason(reason, ran_total, elapsed_us);
    }

    /// The list is going away: marks dead, waits for any active worker, drops queued ops.
    pub(in crate::list) fn close_for_good(&self) {
        self.dead.store(true, SeqCst);
        fence(SeqCst);
        while self.running.load(Acquire) {
            self.wait_for_finish();
        }
        // SAFETY: `dead == true` and `running == false`; no other thread touches chunks.
        unsafe { self.drop_chunks() };
    }

    unsafe fn drop_chunks(&self) {
        let mut chunk = self.cons_chunk.0.swap(std::ptr::null_mut(), Relaxed);
        let mut idx = self.cons_idx.swap(0, Relaxed);
        self.prod_chunk.0.store(std::ptr::null_mut(), Relaxed);
        self.prod_idx.store(0, Relaxed);
        while !chunk.is_null() {
            // SAFETY: sole owner during `close_for_good` or `Drop`.
            let tail = unsafe { (*chunk).tail.load(Relaxed) };
            let next = unsafe { (*chunk).next.load(Relaxed) };
            while idx < tail {
                // SAFETY: slot in `[idx..tail)` is initialized.
                unsafe { (*(*chunk).slots[idx].get()).assume_init_drop() };
                idx += 1;
            }
            unsafe { drop(Box::from_raw(chunk)) };
            chunk = next;
            idx = 0;
        }
        let spare = self.spare.swap(std::ptr::null_mut(), Relaxed);
        if !spare.is_null() {
            unsafe { drop(Box::from_raw(spare)) };
        }
        self.pushed.store(0, Relaxed);
        self.done.store(0, Relaxed);
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: exclusive `&mut self`.
        unsafe { self.drop_chunks() };
    }
}

/// Finishes all lists of a submission in parallel: wakes workers for every
/// unfinished list first, helps run unclaimed lists of this submission only,
/// and waits only for lists actively running on a worker.
pub(in crate::list) fn finish_lists(lists: &[This]) {
    if !super::enabled() || REPLAYING.get() {
        return;
    }
    let mut pending: smallvec::SmallVec<[&'static Arc<Queue>; 8]> = smallvec::SmallVec::new();
    for &this in lists {
        if let Some(q) = super::super::queue_if_any(this)
            && q.is_busy()
        {
            pending.push(q);
        }
    }
    if pending.is_empty() {
        return;
    }
    let _span = crate::critspan::WAIT_DEFER.span();
    let started = Instant::now();
    SUBMIT_WAITS.fetch_add(1, Relaxed);
    if pending.len() > 1 {
        SUBMIT_PARALLEL_LISTS.fetch_add(pending.len() as u64, Relaxed);
    }
    #[cfg(test)]
    let no_wake = super::NO_WAKE.get();
    #[cfg(not(test))]
    let no_wake = false;
    if !no_wake {
        for q in &pending {
            if q.has_pending() {
                q.ensure_scheduled();
            }
        }
    }
    let mut ran_total = 0usize;
    loop {
        let mut still_running: Option<&Queue> = None;
        let mut progressed = false;
        let mut any_left = false;
        for q in &pending {
            if !q.is_busy() {
                continue;
            }
            any_left = true;
            if q.has_pending() {
                let (ran, acquired) = q.run_pending(true);
                if acquired {
                    ran_total += ran;
                    progressed = true;
                    continue;
                }
            }
            if still_running.is_none() && q.is_running() {
                still_running = Some(q);
            }
        }
        if !any_left {
            break;
        }
        if !progressed
            && let Some(q) = still_running
        {
            q.wait_for_finish();
        }
    }
    let elapsed_us = started.elapsed().as_micros() as u64;
    CALLER_RUN.fetch_add(ran_total as u64, Relaxed);
    DRAINS_WAITED.fetch_add(1, Relaxed);
    DRAIN_US.fetch_add(elapsed_us, Relaxed);
    record_reason(DrainReason::Submit, ran_total, elapsed_us);
}
