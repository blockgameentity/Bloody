//! The queue of heap slots whose import was retired, and the flush every draw runs before it is recorded
//! ([`super::flush_urgent`]): a slot retired before the call is stamped again (or handed to the publish) before it
//! returns.
//!
//! The flush used to hold one mutex from the first slot to the last. A slot whose view straddles a tile seam waits for the
//! tile gate and the GPU inside `stamp_device_address` (w238: `exec_phase.pre_urgent` max 145 ms, two `__futex_wait`
//! stalls of 116 ms), and the other four recording threads stood behind it with the rest of the slots undone.
//!
//! Now the slots taken from the queue are a [`Batch`] that every thread in the flush works on: slots are claimed a few at a
//! time from an atomic index, so one slow slot holds up its own claimer and nobody else's work. A thread leaves once every
//! batch it found is *finished* (all claimed slots stamped, the refused ones handed over), which is the old rule: nobody
//! records a draw over a slot that is still owed. A slot can be in two batches at once (retired again meanwhile), and a stamp
//! resolved earlier must not land after one resolved later, so a slot's resolve and write run under a lock of its own stripe.
//! Only slots that a stamp itself retired are ever left to the publish (after [`ROUNDS`]): what another thread retired
//! meanwhile stays queued, because that thread's own flush has to find it. The rounds after the first therefore take and
//! wait for only the batches that hold such stamp-retired slots: what others retired after this call began is not owed by it
//! (w250: the submitting thread stood 3.0 s of the run in these waits, the longest 273 ms).
//!
//! `VICTORY_URGENT_HELP=0` = the old single flusher. Counters: `urgent.*`.
//!
//! **Recording does not wait** (`VICTORY_URGENT_READY`, default on, `=0` = it does). w240: 6,938 waits for another thread's
//! slot, 5.7 s, the longest 100 ms, most of them recording threads (`list_record.dispatch.roots in __futex_wait`, 93 ms): one
//! view over a tile that goes home held up all five. The GPU reads the heap when the list *runs*, and `Shared::execute` runs the
//! full flush after recording and before `vkQueueSubmit` for every submission, so a slot retired before a draw is recorded
//! is stamped before the draw can run whoever is late here. A recording thread now takes the slots whose address the tables
//! hold already ([`Work::ready`]) and leaves the rest, and the slots others are on, to the publish worker and that flush.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use parking_lot::{Condvar, Mutex};

/// Slots a thread claims at once. Neighbours are often views of one buffer, which share this thread's import runs.
const CLAIM: usize = 4;
/// Slots a stamp itself retires (a tile that goes home) are taken in further rounds, then left to the publish.
const ROUNDS: usize = 4;
/// Checks of a batch another thread is finishing before this one sleeps (~2 us; a buffer slot is stamped in under 1).
const SPINS: u32 = 64;
const STRIPES: usize = 1024;

#[repr(align(64))]
struct Stripe(Mutex<()>);

/// One lock per slot stripe, held from a slot's resolve to its write.
static STRIPE: [Stripe; STRIPES] = [const { Stripe(Mutex::new(())) }; STRIPES];

static BATCHES: AtomicU64 = AtomicU64::new(0);
static STAMPED: AtomicU64 = AtomicU64::new(0);
static HELPED: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
static NESTED: AtomicU64 = AtomicU64::new(0);
static LEFT_OVER: AtomicU64 = AtomicU64::new(0);
/// Calls of a recording thread that left slots or batches unfinished: each was a wait or a slow stamp before.
static PASSED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("batches", &BATCHES),
        ("slots", &STAMPED),
        ("helped_slots", &HELPED),
        ("waits", &WAITS),
        ("wait_us", &WAIT_US),
        ("wait_max_us", &WAIT_MAX_US),
        ("nested", &NESTED),
        ("left_over", &LEFT_OVER),
        ("passed", &PASSED),
    ] {
        out.push((format!("urgent.{name}"), v.load(Ordering::Relaxed)));
    }
}

#[cold]
fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

/// `VICTORY_URGENT_HELP` (default on; `=0` = one flusher, the others wait for it).
pub(super) fn help_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_URGENT_HELP").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// `VICTORY_URGENT_READY` (default on; `=0` = a recording thread waits until every owed slot is stamped). It needs the shared
/// batches (`VICTORY_URGENT_HELP`).
pub(super) fn ready_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = help_enabled() && std::env::var_os("VICTORY_URGENT_READY").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// What a flush does with a slot, and with those it could not stamp.
pub(super) trait Work: Sync {
    /// Stamping the slot waits for nothing (no import to make, no tile to send home).
    fn ready(&self, _slot: u64) -> bool {
        true
    }
    /// Stamps the slot; `false` leaves it to [`Work::hand_over`].
    fn stamp(&self, slot: u64) -> bool;
    fn hand_over(&self, slots: &[u64]);
}

struct Batch {
    slots: Box<[u64]>,
    /// First slot nobody has claimed.
    next: AtomicUsize,
    /// Slots not done yet; whoever takes it to 0 finishes the batch.
    left: AtomicUsize,
    refused: Mutex<Vec<u64>>,
    finished: AtomicBool,
    gate: Mutex<()>,
    woken: Condvar,
    /// Holds (or hands over) slots a stamp itself retired: the later rounds of a flush wait for these only.
    nested: AtomicBool,
}

/// The claimed slots `at..end`: accounted for when dropped, so a stamp that panics does not leave the others waiting.
struct Claim<'a, W: Work> {
    urgent: &'a Urgent,
    batch: &'a Arc<Batch>,
    work: &'a W,
    at: usize,
    end: usize,
    n: usize,
}

impl<W: Work> Drop for Claim<'_, W> {
    fn drop(&mut self) {
        if self.at < self.end {
            self.batch.refused.lock().extend_from_slice(&self.batch.slots[self.at..self.end]);
        }
        if self.batch.left.fetch_sub(self.n, Ordering::AcqRel) == self.n {
            self.urgent.finish(self.batch, self.work);
        }
    }
}

impl Batch {
    fn new(mut slots: Vec<u64>) -> Arc<Self> {
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        Self::from(slots, Vec::new())
    }

    /// Nothing to stamp, `slots` to hand over: whoever comes meanwhile waits for that as for any batch.
    fn hand_over_only(slots: Vec<u64>) -> Arc<Self> {
        Self::from(Vec::new(), slots)
    }

    fn from(slots: Vec<u64>, refused: Vec<u64>) -> Arc<Self> {
        Arc::new(Self {
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(slots.len()),
            slots: slots.into_boxed_slice(),
            refused: Mutex::new(refused),
            finished: AtomicBool::new(false),
            gate: Mutex::new(()),
            woken: Condvar::new(),
            nested: AtomicBool::new(false),
        })
    }

    fn wait(&self) {
        for _ in 0..SPINS {
            if self.finished.load(Ordering::Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        let began = std::time::Instant::now();
        let bounded = crate::target::gpu_detile::lows_v4::enabled();
        let mut gate = self.gate.lock();
        while !self.finished.load(Ordering::Acquire) {
            if bounded {
                // Bounded wake slice prevents lost-wakeup hangs under heavy contention.
                self.woken.wait_for(&mut gate, crate::target::gpu_detile::lows_v4::PENDING_WAIT_SLICE);
            } else {
                self.woken.wait(&mut gate);
            }
        }
        drop(gate);
        let us = began.elapsed().as_micros() as u64;
        WAITS.fetch_add(1, Ordering::Relaxed);
        WAIT_US.fetch_add(us, Ordering::Relaxed);
        WAIT_MAX_US.fetch_max(us, Ordering::Relaxed);
    }
}

struct Queue {
    slots: Vec<u64>,
    /// Those of `slots` that a flush's own stamps retired.
    nested: Vec<u64>,
    /// Batches with a slot still owed.
    active: Vec<Arc<Batch>>,
}

pub(super) struct Urgent {
    /// A slot is queued or a batch unfinished. Written under `queue`; read alone on every draw.
    pending: AtomicBool,
    queue: Mutex<Queue>,
    /// `VICTORY_URGENT_HELP=0`: the one flusher.
    serial: Mutex<()>,
}

thread_local! {
    /// This thread is stamping a batch's slots: a flush inside that would wait for itself.
    static FLUSHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct Flushing;

impl Drop for Flushing {
    fn drop(&mut self) {
        FLUSHING.set(false);
    }
}

fn stripe(slot: u64) -> &'static Mutex<()> {
    &STRIPE[(slot >> 5) as usize & (STRIPES - 1)].0
}

impl Urgent {
    pub(super) const fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            queue: Mutex::new(Queue { slots: Vec::new(), nested: Vec::new(), active: Vec::new() }),
            serial: Mutex::new(()),
        }
    }

    #[inline]
    pub(super) fn pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    pub(super) fn enqueue(&self, slots: impl Iterator<Item = u64>) {
        let nested = FLUSHING.get();
        let mut q = self.queue.lock();
        let from = q.slots.len();
        q.slots.extend(slots);
        if nested {
            let Queue { slots, nested, .. } = &mut *q;
            nested.extend_from_slice(&slots[from..]);
        }
        self.pending.store(true, Ordering::Release);
    }

    /// Forgets the queued slots (their heap is gone). A batch being stamped is still waited for.
    pub(super) fn clear(&self) {
        let mut q = self.queue.lock();
        q.slots.clear();
        q.nested.clear();
        self.pending.store(!q.active.is_empty(), Ordering::Release);
    }

    /// Every slot queued before this call is stamped, or handed over, when it returns.
    #[inline]
    pub(super) fn flush<W: Work>(&self, help: bool, work: impl FnOnce() -> W) {
        let fast = victory_vulkan::xqueue_fast::enabled()
            || crate::target::gpu_detile::lows_v4::enabled();
        self.flush_with(help, fast, work);
    }

    #[inline]
    pub(super) fn flush_with<W: Work>(&self, help: bool, fast: bool, work: impl FnOnce() -> W) {
        if self.pending() {
            self.flush_pending(help, fast, &work());
        }
    }

    #[cold]
    fn flush_pending<W: Work>(&self, help: bool, fast: bool, work: &W) {
        if FLUSHING.replace(true) {
            NESTED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let _flushing = Flushing;
        register();
        // Batches made by a thread that flushes alone are finished before it lets the next one in.
        let _serial = (!help).then(|| self.serial.lock());
        for round in 0..ROUNDS {
            let (batches, own) = self.take(round > 0);
            if batches.is_empty() {
                return;
            }
            // Under `VICTORY_XQUEUE_FAST=1`, claim ready, uncontended slots first so fast
            // descriptors finish before any thread blocks on a slow tile-seam slot.
            if fast {
                for (i, batch) in batches.iter().rev().enumerate() {
                    let n = self.stamp_ready_claims(batch, work);
                    if !(own && i == 0) {
                        HELPED.fetch_add(n, Ordering::Relaxed);
                    }
                }
            }
            // The newest first: nobody is on it yet. The others only have what their threads left unclaimed.
            for (i, batch) in batches.iter().rev().enumerate() {
                let n = self.stamp_claims(batch, work, fast);
                if !(own && i == 0) {
                    HELPED.fetch_add(n, Ordering::Relaxed);
                }
            }
            for batch in &batches {
                batch.wait();
            }
            if !self.pending() {
                return;
            }
        }
        self.leave_nested(work);
    }

    /// A recording thread's part of the flush: stamps queued slots that need no wait and waits for nobody. `true` when slots
    /// are still owed at the end (the publish worker should be awake; the submission's own flush waits for them).
    #[inline]
    pub(super) fn flush_ready<W: Work>(&self, work: impl FnOnce() -> W) -> bool {
        self.pending() && self.take_ready(&work())
    }

    #[cold]
    fn take_ready<W: Work>(&self, work: &W) -> bool {
        if FLUSHING.replace(true) {
            return true;
        }
        let _flushing = Flushing;
        register();
        let (batches, own) = self.take(false);
        for (i, batch) in batches.iter().rev().enumerate() {
            let n = self.stamp_ready_claims(batch, work);
            if !(own && i == 0) {
                HELPED.fetch_add(n, Ordering::Relaxed);
            }
        }
        let left = self.pending();
        PASSED.fetch_add(u64::from(left), Ordering::Relaxed);
        left
    }

    /// [`Self::stamp_claims`] up to the first claim with a slot that is not ready, or whose stripe another thread is on.
    fn stamp_ready_claims<W: Work>(&self, batch: &Arc<Batch>, work: &W) -> u64 {
        let len = batch.slots.len();
        let mut done = 0;
        loop {
            let at = batch.next.load(Ordering::Relaxed);
            if at >= len {
                break;
            }
            let end = (at + CLAIM).min(len);
            if !batch.slots[at..end].iter().all(|&slot| !stripe(slot).is_locked() && work.ready(slot)) {
                break;
            }
            if batch.next.compare_exchange(at, end, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                self.stamp_claim(batch, work, at, end, false);
                done += (end - at) as u64;
            }
        }
        STAMPED.fetch_add(done, Ordering::Relaxed);
        done
    }

    /// Stamps still retire slots as fast as they are stamped: the publish takes those, and only those.
    fn leave_nested<W: Work>(&self, work: &W) {
        let batch = {
            let mut q = self.queue.lock();
            let mut rest = std::mem::take(&mut q.nested);
            if rest.is_empty() {
                return;
            }
            rest.sort_unstable();
            rest.dedup();
            q.slots.retain(|slot| rest.binary_search(slot).is_err());
            LEFT_OVER.fetch_add(rest.len() as u64, Ordering::Relaxed);
            let batch = Batch::hand_over_only(rest);
            batch.nested.store(true, Ordering::Relaxed);
            q.active.push(batch.clone());
            batch
        };
        self.finish(&batch, work);
    }

    /// The unfinished batches, the queued slots among them as a new one at the end (`true` then). `nested_only`: only the
    /// batches that hold slots a stamp retired; queued slots without any such stay queued.
    fn take(&self, nested_only: bool) -> (smallvec::SmallVec<[Arc<Batch>; 4]>, bool) {
        let mut q = self.queue.lock();
        let own = !q.slots.is_empty() && !(nested_only && q.nested.is_empty());
        if own {
            let nested = !q.nested.is_empty();
            q.nested.clear();
            let batch = Batch::new(std::mem::take(&mut q.slots));
            batch.nested.store(nested, Ordering::Relaxed);
            BATCHES.fetch_add(1, Ordering::Relaxed);
            q.active.push(batch);
        }
        if q.active.is_empty() && q.slots.is_empty() {
            self.pending.store(false, Ordering::Release);
        }
        let batches = q.active.iter().filter(|b| !nested_only || b.nested.load(Ordering::Relaxed)).cloned().collect();
        (batches, own)
    }

    /// Stamps slots of `batch` until all are claimed; answers how many this thread did.
    fn stamp_claims<W: Work>(&self, batch: &Arc<Batch>, work: &W, fast: bool) -> u64 {
        let len = batch.slots.len();
        let mut done = 0;
        while batch.next.load(Ordering::Relaxed) < len {
            let at = batch.next.fetch_add(CLAIM, Ordering::Relaxed);
            if at >= len {
                break;
            }
            let end = (at + CLAIM).min(len);
            self.stamp_claim(batch, work, at, end, fast);
            done += (end - at) as u64;
        }
        STAMPED.fetch_add(done, Ordering::Relaxed);
        done
    }

    /// Stamps the claimed slots `at..end`. Under `VICTORY_XQUEUE_FAST=1`, slots whose
    /// stripe is currently held are deferred to the end of the same claim so uncontended
    /// slots finish first (all slots in the claim are still stamped before returning).
    fn stamp_claim<W: Work>(&self, batch: &Arc<Batch>, work: &W, at: usize, end: usize, fast: bool) {
        let mut claim = Claim { urgent: self, batch, work, at, end, n: end - at };
        if !fast || end - at <= 1 {
            while claim.at < end {
                let slot = batch.slots[claim.at];
                let ok = {
                    let _one = stripe(slot).lock();
                    work.stamp(slot)
                };
                claim.at += 1;
                if !ok {
                    batch.refused.lock().push(slot);
                }
            }
            return;
        }
        let mut deferred = smallvec::SmallVec::<[u64; CLAIM]>::new();
        while claim.at < end {
            let slot = batch.slots[claim.at];
            if let Some(_one) = stripe(slot).try_lock() {
                let ok = work.stamp(slot);
                drop(_one);
                claim.at += 1;
                if !ok {
                    batch.refused.lock().push(slot);
                }
            } else {
                deferred.push(slot);
                claim.at += 1;
            }
        }
        // Keep un-stamped deferred slots covered if `work.stamp` panics.
        struct Deferred<'a> {
            batch: &'a Arc<Batch>,
            slots: smallvec::SmallVec<[u64; CLAIM]>,
            at: usize,
        }
        impl Drop for Deferred<'_> {
            fn drop(&mut self) {
                if self.at < self.slots.len() {
                    self.batch.refused.lock().extend_from_slice(&self.slots[self.at..]);
                }
            }
        }
        let mut rest = Deferred { batch, slots: deferred, at: 0 };
        while rest.at < rest.slots.len() {
            let slot = rest.slots[rest.at];
            let ok = {
                let _one = stripe(slot).lock();
                work.stamp(slot)
            };
            rest.at += 1;
            if !ok {
                batch.refused.lock().push(slot);
            }
        }
    }

    /// The batch's last slot is done: hands over the refused ones, then lets the waiting threads go.
    fn finish<W: Work>(&self, batch: &Arc<Batch>, work: &W) {
        let refused = std::mem::take(&mut *batch.refused.lock());
        if !refused.is_empty() {
            work.hand_over(&refused);
        }
        {
            let mut q = self.queue.lock();
            q.active.retain(|b| !Arc::ptr_eq(b, batch));
            self.pending.store(!q.active.is_empty() || !q.slots.is_empty(), Ordering::Release);
        }
        let _gate = batch.gate.lock();
        batch.finished.store(true, Ordering::Release);
        batch.woken.notify_all();
    }
}

#[cfg(test)]
#[path = "heap_urgent_tests.rs"]
mod tests;
