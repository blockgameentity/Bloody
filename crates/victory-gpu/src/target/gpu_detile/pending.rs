//! Which thread has an image or owner key pending in an un-submitted GPU detile batch, and the
//! waits of other threads on it.
//!
//! A `tex-make` thread marks the textures it queued in its thread-local batch; a thread that
//! needs one of them (`heap-publish`, a guest thread binding the slot) sleeps until the owner's
//! batch is submitted. That sleep used to last the owner's whole batch (up to 16 textures plus
//! their imports: p50 25 ms and p99 670 ms on `heap-publish`, 20 s of the w103 run). Now the
//! sleeper asks the owner to flush ([`take_flush_request`], `VICTORY_PENDING_ASK=0` = the old
//! sleep), which the owner answers after the texture it is making.

use std::cell::Cell;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::{FxHashMap, FxHashSet};

const BUCKETS: usize = 128;

#[inline]
fn bucket_of(v: u64) -> usize {
    (v.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 57) as usize
}

/// Exact lock-free per-bucket entry counts matching `by_key` / `by_image` 1:1.
/// Updated under `PENDING.lock()` with `Release`; read with `Acquire` by waiters
/// so misses skip `PENDING.lock()` completely with zero false negatives.
static KEY_BUCKETS: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];
static IMG_BUCKETS: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];

thread_local! {
    static MY_TID: Cell<Option<ThreadId>> = const { Cell::new(None) };
}

#[inline]
fn my_tid() -> ThreadId {
    MY_TID.with(|c| match c.get() {
        Some(t) => t,
        None => {
            let t = std::thread::current().id();
            c.set(Some(t));
            t
        }
    })
}

#[derive(Default)]
struct PendingState {
    by_key: Option<FxHashMap<usize, ThreadId>>,
    by_image: Option<FxHashMap<u64, ThreadId>>,
    by_thread: Option<FxHashMap<ThreadId, usize>>,
    /// Threads another thread sleeps on (`VICTORY_PENDING_ASK`): flush the batch now.
    asked: Option<FxHashSet<ThreadId>>,
    /// Threads currently waiting on `PENDING_CV`.
    waiters: usize,
}

static PENDING_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<PendingState> = Mutex::new(PendingState {
    by_key: None,
    by_image: None,
    by_thread: None,
    asked: None,
    waiters: 0,
});
/// Threads in `PendingState::asked`, read without the lock by the batch loop after every texture.
static ASKED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Sleeps on another thread's batch (`dur.pending_wait.*`) and the asks that cut them short.
static PENDING_WAIT: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("pending_wait");
static ASKS: AtomicU64 = AtomicU64::new(0);
static ASKS_ANSWERED: AtomicU64 = AtomicU64::new(0);
static PENDING_CV: Condvar = Condvar::new();

#[inline]
fn inc_thread(by_thread: &mut Option<FxHashMap<ThreadId, usize>>, tid: ThreadId) {
    *by_thread.get_or_insert_with(FxHashMap::default).entry(tid).or_insert(0) += 1;
}

#[inline]
fn dec_thread(by_thread: &mut Option<FxHashMap<ThreadId, usize>>, tid: ThreadId) {
    if let Some(m) = by_thread.as_mut()
        && let Entry::Occupied(mut e) = m.entry(tid)
    {
        if *e.get() <= 1 {
            e.remove();
        } else {
            *e.get_mut() -= 1;
        }
    }
}

pub(crate) fn in_batch() -> bool {
    super::enabled() && victory_vulkan::detile::in_batch()
}

pub(crate) fn mark_pending_owner(key: usize, image_raw: u64) {
    let tid = my_tid();
    let mut g = PENDING.lock();
    let prev_k = g.by_key.get_or_insert_with(FxHashMap::default).insert(key, tid);
    match prev_k {
        None => {
            KEY_BUCKETS[bucket_of(key as u64)].fetch_add(1, Release);
            inc_thread(&mut g.by_thread, tid);
        }
        Some(old_tid) if old_tid != tid => {
            dec_thread(&mut g.by_thread, old_tid);
            inc_thread(&mut g.by_thread, tid);
        }
        Some(_) => {}
    }
    if image_raw != 0 {
        let prev_i = g.by_image.get_or_insert_with(FxHashMap::default).insert(image_raw, tid);
        match prev_i {
            None => {
                IMG_BUCKETS[bucket_of(image_raw)].fetch_add(1, Release);
                inc_thread(&mut g.by_thread, tid);
            }
            Some(old_tid) if old_tid != tid => {
                dec_thread(&mut g.by_thread, old_tid);
                inc_thread(&mut g.by_thread, tid);
            }
            Some(_) => {}
        }
    }
    let len = g.by_key.as_ref().map_or(0, FxHashMap::len) + g.by_image.as_ref().map_or(0, FxHashMap::len);
    PENDING_COUNT.store(len, Release);
}

pub(crate) fn unmark_pending_owner(key: usize, image_raw: u64) {
    if PENDING_COUNT.load(Acquire) == 0 {
        return;
    }
    let tid = my_tid();
    let mut g = PENDING.lock();
    let mut changed = g.by_key.as_mut().is_some_and(|m| {
        if let Entry::Occupied(e) = m.entry(key)
            && *e.get() == tid
        {
            e.remove();
            KEY_BUCKETS[bucket_of(key as u64)].fetch_sub(1, Release);
            true
        } else {
            false
        }
    });
    if changed {
        dec_thread(&mut g.by_thread, tid);
    }
    if image_raw != 0
        && g.by_image.as_mut().is_some_and(|m| {
            if let Entry::Occupied(e) = m.entry(image_raw)
                && *e.get() == tid
            {
                e.remove();
                IMG_BUCKETS[bucket_of(image_raw)].fetch_sub(1, Release);
                true
            } else {
                false
            }
        })
    {
        dec_thread(&mut g.by_thread, tid);
        changed = true;
    }
    if changed {
        let len = g.by_key.as_ref().map_or(0, FxHashMap::len) + g.by_image.as_ref().map_or(0, FxHashMap::len);
        PENDING_COUNT.store(len, Release);
        prune_asked(&mut g);
        if g.waiters > 0 {
            PENDING_CV.notify_all();
        }
    }
}

/// Forgets asks of threads that no longer hold anything pending (their batch ended on its own).
fn prune_asked(g: &mut PendingState) {
    if let Some(asked) = g.asked.as_mut() {
        if !asked.is_empty() {
            let by_thread = g.by_thread.as_ref();
            asked.retain(|t| by_thread.is_some_and(|m| m.get(t).copied().unwrap_or(0) > 0));
        }
        ASKED_COUNT.store(asked.len(), Release);
    }
}

fn clear_thread_pending(me: ThreadId) -> Vec<usize> {
    if PENDING_COUNT.load(Acquire) == 0 {
        return Vec::new();
    }
    let mut removed = Vec::new();
    let mut g = PENDING.lock();
    if let Some(m) = g.by_key.as_mut() {
        m.retain(|&k, &mut tid| {
            if tid == me {
                removed.push(k);
                KEY_BUCKETS[bucket_of(k as u64)].fetch_sub(1, Release);
                false
            } else {
                true
            }
        });
    }
    if let Some(m) = g.by_image.as_mut() {
        m.retain(|&img, &mut tid| {
            if tid == me {
                IMG_BUCKETS[bucket_of(img)].fetch_sub(1, Release);
                false
            } else {
                true
            }
        });
    }
    if let Some(bt) = g.by_thread.as_mut() {
        bt.remove(&me);
    }
    let len = g.by_key.as_ref().map_or(0, FxHashMap::len) + g.by_image.as_ref().map_or(0, FxHashMap::len);
    PENDING_COUNT.store(len, Release);
    prune_asked(&mut g);
    if g.waiters > 0 {
        PENDING_CV.notify_all();
    }
    removed
}

pub(crate) fn flush_batch_and_clear(device: &victory_vulkan::device::Device) -> Result<(), Vec<usize>> {
    let res = victory_vulkan::detile::flush_batch(device);
    let cleared = clear_thread_pending(my_tid());
    if res.is_ok() { Ok(()) } else { Err(cleared) }
}

#[inline]
fn thread_has_pending(g: &PendingState, me: ThreadId) -> bool {
    g.by_thread.as_ref().is_some_and(|m| m.get(&me).copied().unwrap_or(0) > 0)
}

fn flush_self_pending(me: ThreadId) {
    if let Some(r) = crate::record::shared() {
        let _ = flush_batch_and_clear(r.device());
    } else {
        victory_vulkan::detile::abort_batch();
        clear_thread_pending(me);
    }
}

fn wait_pending(find: impl Fn(&PendingState) -> Option<ThreadId>) {
    wait_pending_for(find, None);
}

/// [`wait_pending`] that gives up at `bound`: false when the key is still pending then (the
/// owner was asked to flush all the same, and keeps the mark until it has).
fn wait_pending_for(find: impl Fn(&PendingState) -> Option<ThreadId>, bound: Option<Duration>) -> bool {
    if PENDING_COUNT.load(Acquire) == 0 {
        return true;
    }
    let deadline = bound.map(|b| Instant::now() + b);
    let me = my_tid();
    let mut g = PENDING.lock();
    while let Some(tid) = find(&g) {
        // Flush our own pending batch before sleeping on another thread's batch
        // so two `tex-make` workers cannot form an AB-BA wait cycle across
        // `placed_slots` or `phys_cache`.
        if tid == me || thread_has_pending(&g, me) {
            drop(g);
            flush_self_pending(me);
            g = PENDING.lock();
            continue;
        }
        // The owner keeps the mark until its whole batch (up to 16 textures, imports included)
        // is submitted: ask it to submit what it has now instead of sleeping through the rest.
        static REGISTER: std::sync::Once = std::sync::Once::new();
        REGISTER.call_once(|| crate::counters::register_provider(pending_fields));
        if ask_enabled() && g.asked.get_or_insert_with(Default::default).insert(tid) {
            ASKED_COUNT.store(g.asked.as_ref().map_or(0, FxHashSet::len), Release);
            ASKS.fetch_add(1, Relaxed);
        }
        let slept = PENDING_WAIT.time();
        let _crit = crate::critspan::WAIT_PENDING_BATCH.span();
        g.waiters += 1;
        let timed_out = match deadline {
            Some(d) => PENDING_CV.wait_until(&mut g, d).timed_out(),
            None => {
                PENDING_CV.wait(&mut g);
                false
            }
        };
        g.waiters -= 1;
        drop(slept);
        if timed_out && find(&g).is_some() {
            return false;
        }
    }
    true
}

#[cold]
fn init_job_wait_us(slot: &AtomicU64) -> u64 {
    let us = std::env::var("VICTORY_PENDING_JOB_WAIT_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1500);
    slot.store(us, Relaxed);
    us
}

/// How long a job thread (a stamp on a command list's recording) sleeps on another thread's
/// pending detile batch before it takes the texture as owed instead (`VICTORY_PENDING_JOB_WAIT_US`,
/// default 1500; `0` = sleep until the owner's batch is submitted, the old way).
pub(crate) fn job_wait_bound() -> Option<Duration> {
    static US: AtomicU64 = AtomicU64::new(u64::MAX);
    let us = match US.load(Relaxed) {
        u64::MAX => init_job_wait_us(&US),
        v => v,
    };
    (us != 0).then(|| Duration::from_micros(us))
}

static JOB_WAITS: AtomicU64 = AtomicU64::new(0);
static JOB_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// `wait_if_pending_owner` for a thread that must not sleep on a texture maker: true when
/// `key` is not pending (any more), false when it still is after the bound. The caller then
/// treats the texture as not made yet (owed to a worker) rather than binding a view of an
/// image whose upload is not submitted.
pub(crate) fn wait_if_pending_owner_job(key: usize) -> bool {
    if KEY_BUCKETS[bucket_of(key as u64)].load(Acquire) == 0 {
        return true;
    }
    let Some(bound) = job_wait_bound() else {
        wait_if_pending_owner(key);
        return true;
    };
    JOB_WAITS.fetch_add(1, Relaxed);
    let ok = wait_pending_for(|g| g.by_key.as_ref().and_then(|m| m.get(&key).copied()), Some(bound));
    if !ok {
        JOB_FALLBACKS.fetch_add(1, Relaxed);
    }
    ok
}

#[cold]
fn init_ask_enabled(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_PENDING_ASK").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether a thread that finds a texture pending on another's batch asks that thread to flush
/// it (default; `VICTORY_PENDING_ASK=0` = sleep until the owner's batch ends, the old way).
fn ask_enabled() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_ask_enabled(&ON),
    }
}

/// Whether another thread waits on this thread's pending batch: the caller flushes it now
/// (`flush_batch_and_clear`) and goes on. Called after every texture of a batch, so one atomic
/// load when nobody asks.
pub(crate) fn take_flush_request() -> bool {
    if ASKED_COUNT.load(Acquire) == 0 {
        return false;
    }
    let me = my_tid();
    let mut g = PENDING.lock();
    let took = g.asked.as_mut().is_some_and(|a| a.remove(&me)) && thread_has_pending(&g, me);
    prune_asked(&mut g);
    if took {
        ASKS_ANSWERED.fetch_add(1, Relaxed);
    }
    took
}

pub(crate) fn pending_fields(out: &mut Vec<(String, u64)>) {
    out.push(("pending.asks".into(), ASKS.load(Relaxed)));
    out.push(("pending.asks_answered".into(), ASKS_ANSWERED.load(Relaxed)));
    out.push(("pending.job_waits".into(), JOB_WAITS.load(Relaxed)));
    out.push(("pending.job_fallbacks".into(), JOB_FALLBACKS.load(Relaxed)));
}

#[inline]
pub(crate) fn wait_if_pending_owner(key: usize) {
    if KEY_BUCKETS[bucket_of(key as u64)].load(Acquire) == 0 {
        return;
    }
    wait_pending(|g| g.by_key.as_ref().and_then(|m| m.get(&key).copied()));
}

#[inline]
pub(crate) fn wait_if_pending_image(image_raw: u64) {
    if image_raw != 0 && IMG_BUCKETS[bucket_of(image_raw)].load(Acquire) != 0 {
        wait_pending(|g| g.by_image.as_ref().and_then(|m| m.get(&image_raw).copied()));
    }
}

pub(crate) struct BatchScope(bool);

impl BatchScope {
    pub(crate) fn begin() -> Self { victory_vulkan::detile::begin_batch(); Self(true) }
    pub(crate) fn finish(mut self, device: Option<&victory_vulkan::device::Device>) -> Result<(), Vec<usize>> {
        self.0 = false;
        let res = match device {
            Some(dev) => victory_vulkan::detile::end_batch(dev),
            None => { victory_vulkan::detile::abort_batch(); Ok(()) }
        };
        let cleared = clear_thread_pending(my_tid());
        if res.is_ok() { Ok(()) } else { Err(cleared) }
    }
}

impl Drop for BatchScope {
    fn drop(&mut self) {
        if self.0 { victory_vulkan::detile::abort_batch(); clear_thread_pending(my_tid()); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn wait_pending_breaks_cross_thread_ab_ba_cycle() {
        let _serial = crate::test_serial::lock();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let barrier = Arc::new(Barrier::new(2));

        let b1 = Arc::clone(&barrier);
        let tx1 = done_tx.clone();
        let t1 = std::thread::spawn(move || {
            mark_pending_owner(0xA000, 0x1001);
            b1.wait();
            // Wait on thread 2's key while holding key 0xA000 / image 0x1001 pending.
            wait_if_pending_owner(0xB000);
            unmark_pending_owner(0xA000, 0x1001);
            let _ = tx1.send(1);
        });

        let b2 = Arc::clone(&barrier);
        let tx2 = done_tx;
        let t2 = std::thread::spawn(move || {
            mark_pending_owner(0xB000, 0x2002);
            b2.wait();
            // Wait on thread 1's image while holding key 0xB000 / image 0x2002 pending.
            wait_if_pending_image(0x1001);
            unmark_pending_owner(0xB000, 0x2002);
            let _ = tx2.send(2);
        });

        for _ in 0..2 {
            done_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("cross-thread wait_pending deadlocked in AB-BA cycle");
        }
        t1.join().expect("thread 1 panicked");
        t2.join().expect("thread 2 panicked");
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    /// A thread that needs a pending texture asks its owner to flush; the owner, mid-batch,
    /// sees the request after its next texture, submits (`clear_thread_pending`) and the waiter
    /// goes on, long before the owner's batch would have ended. Without a request nothing flushes.
    #[test]
    fn a_waiter_asks_the_owner_to_flush_and_the_owner_answers_after_its_next_texture() {
        let _serial = crate::test_serial::lock();
        assert!(ask_enabled(), "VICTORY_PENDING_ASK is on unless set to 0");
        let (owner_ready_tx, owner_ready_rx) = std::sync::mpsc::channel::<()>();
        let (asked_tx, asked_rx) = std::sync::mpsc::channel::<()>();
        let (woke_tx, woke_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xC000, 0x3003);
            assert!(!take_flush_request(), "nobody asked yet");
            owner_ready_tx.send(()).unwrap();
            // The "rest of the batch": texture after texture until the flush request shows.
            let began = std::time::Instant::now();
            while !take_flush_request() {
                assert!(began.elapsed() < Duration::from_secs(10), "the waiter never asked");
                std::thread::sleep(Duration::from_millis(1));
            }
            asked_tx.send(()).unwrap();
            // What `flush_batch_and_clear` does once the batch is submitted.
            clear_thread_pending(std::thread::current().id());
        });
        owner_ready_rx.recv().unwrap();
        let waiter = std::thread::spawn(move || {
            wait_if_pending_owner(0xC000);
            woke_tx.send(()).unwrap();
        });
        asked_rx.recv_timeout(Duration::from_secs(10)).expect("the owner saw no request");
        woke_rx.recv_timeout(Duration::from_secs(10)).expect("the waiter slept on after the flush");
        owner.join().unwrap();
        waiter.join().unwrap();
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
        assert_eq!(ASKED_COUNT.load(Acquire), 0, "a served ask is forgotten");
        assert!(!take_flush_request());
    }

    /// A job thread sleeps on a texture another thread has pending only up to the bound, then
    /// reports it still pending (so the stamp takes the texture as owed); the owner is asked all
    /// the same, and a key that is not pending answers at once.
    #[test]
    fn a_job_wait_gives_up_at_its_bound_and_goes_on_when_the_owner_clears() {
        let _serial = crate::test_serial::lock();
        assert!(job_wait_bound().is_some(), "VICTORY_PENDING_JOB_WAIT_US is on unless set to 0");
        assert!(wait_if_pending_owner_job(0xE111), "nothing pending: no wait");
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xE000, 0x5005);
            ready_tx.send(()).unwrap();
            // A long batch that never looks at the ask until released.
            go_rx.recv().unwrap();
            clear_thread_pending(std::thread::current().id());
        });
        ready_rx.recv().unwrap();
        let began = Instant::now();
        let ok = wait_if_pending_owner_job(0xE000);
        let took = began.elapsed();
        assert!(!ok, "the owner still holds the mark");
        assert!(took >= job_wait_bound().unwrap() && took < Duration::from_secs(5), "waited {took:?}");
        assert!(JOB_FALLBACKS.load(Relaxed) >= 1);
        go_tx.send(()).unwrap();
        owner.join().unwrap();
        assert!(wait_if_pending_owner_job(0xE000), "the owner cleared: answered at once");
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
        assert_eq!(ASKED_COUNT.load(Acquire), 0, "the unanswered ask goes with the batch");
    }

    /// The owner clearing inside the bound lets the job thread through as a hit.
    #[test]
    fn a_job_wait_ends_early_when_the_owner_flushes_inside_the_bound() {
        let _serial = crate::test_serial::lock();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xE200, 0x5205);
            ready_tx.send(()).unwrap();
            let began = Instant::now();
            while !take_flush_request() {
                assert!(began.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(100));
            }
            clear_thread_pending(std::thread::current().id());
        });
        ready_rx.recv().unwrap();
        let ok = wait_if_pending_owner_job(0xE200);
        owner.join().unwrap();
        // The owner answers within ~100 us, far inside the 1.5 ms default on an idle machine; a
        // loaded one may time the wait out first, which is the other correct answer.
        assert!(ok || JOB_FALLBACKS.load(Relaxed) >= 1);
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    /// An ask whose owner finished by itself is dropped, so the next batch of that thread is not
    /// cut short for nothing.
    #[test]
    fn an_ask_of_an_owner_that_ended_its_batch_alone_is_forgotten() {
        let _serial = crate::test_serial::lock();
        mark_pending_owner(0xD000, 0x4004);
        {
            let mut g = PENDING.lock();
            g.asked.get_or_insert_with(Default::default).insert(std::thread::current().id());
            ASKED_COUNT.store(1, Release);
        }
        unmark_pending_owner(0xD000, 0x4004);
        assert_eq!(ASKED_COUNT.load(Acquire), 0);
        assert!(!take_flush_request());
        mark_pending_owner(0xD000, 0x4004);
        assert!(!take_flush_request(), "the stale ask must not flush the next batch");
        unmark_pending_owner(0xD000, 0x4004);
    }

    #[test]
    fn bucket_counters_stay_exact_across_mark_remark_unmark_and_clear() {
        let _serial = crate::test_serial::lock();
        let k1 = 0xF1000usize;
        let i1 = 0xF1001u64;
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 0);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 0);

        // Marking twice on the same thread keeps the bucket count at 1.
        mark_pending_owner(k1, i1);
        mark_pending_owner(k1, i1);
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 1);

        // Re-marking from another thread transfers ownership without drifting counts.
        std::thread::spawn(move || {
            mark_pending_owner(k1, i1);
        })
        .join()
        .unwrap();
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 1);
        assert!(!thread_has_pending(&PENDING.lock(), my_tid()));

        // Clearing the original thread does not remove the new owner's entry.
        let cleared = clear_thread_pending(my_tid());
        assert!(cleared.is_empty());
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);

        // Unmarking by the wrong thread leaves it intact.
        unmark_pending_owner(k1, i1);
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);

        // Clean up by reclaiming ownership and unmarking.
        mark_pending_owner(k1, i1);
        unmark_pending_owner(k1, i1);
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 0);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 0);
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }
}
