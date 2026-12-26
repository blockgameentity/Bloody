//! A made pipeline's bookkeeping: its slot in `super::MADE`, the optimised
//! relink of a linked one, and the counters and frame-dump entry every made
//! pipeline gets.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use arc_swap::ArcSwapOption;
use parking_lot::{Condvar, Mutex};
use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use super::super::Shader;
use super::super::cold_evict::{STATE_EMPTY, STATE_EVICTING, STATE_READY, STATE_REFUSED};
use super::{COUNTS, MADE_US, layout_with_sets};

/// A pipeline's place in [`MADE`]: what it came to, and whether a worker has
/// been started for it (`super::async_make`).
#[derive(Default)]
pub(super) struct Slot {
    pub(super) ready: Mutex<Option<Box<super::prelink::Ready>>>,
    state: AtomicU8,
    live: ArcSwapOption<Pipeline>,
    /// Sync-mode (`VICTORY_ASYNC_PIPELINES=0`) serialization lock.
    init_lock: OnceLock<Mutex<()>>,
    /// Last frame (and monotonic ms) this pipeline was bound or created.
    last_used_frame: AtomicU64,
    last_used_ms: AtomicU64,
    /// `true` when created from the binary pipeline store (fast reloadable).
    store_backed: AtomicBool,
    /// `true` after cold eviction until reloaded (`pipeline.cold_reloaded`).
    evicted: AtomicBool,
    /// Number of times this slot has been reloaded after cold eviction (exponential backoff, pins at `MAX_RELOADS_BEFORE_PIN`).
    reload_count: AtomicU8,
    /// `true` once this slot has been actually bound since creation or eviction.
    ever_bound: AtomicBool,
    pub(super) started: AtomicBool,
    /// Weighted count of binds that found this pipeline not made
    /// (`async_queue::note_blocked`): what its compile job is scored by.
    pub(super) blocked: Arc<AtomicU64>,
    done: Mutex<bool>,
    finished: Condvar,
    /// A submission already waited [`wait_limit`] for this compile and it
    /// was not done: later submissions do not wait for it again.
    gave_up: AtomicBool,
    /// A bind of a draw made once outlived its wait (`super::super::bind_wait`).
    pub(super) bind_waited: AtomicBool,
    /// A fast-linked pipeline's optimised relink (`super::super::linked::relinks`),
    /// bound instead once it is made. The fast one stays in `live`: lists
    /// already recorded name it.
    better: OnceLock<Arc<Pipeline>>,
    /// Builds refused with `VK_ERROR_UNKNOWN` and asked again
    /// (`super::super::driver_retry`).
    attempts: AtomicU32,
    /// No new build before this ([`now_ms`]); 0 = none waiting.
    retry_at_ms: AtomicU64,
    /// A worker is on this compile now (not merely queued behind others).
    running: AtomicBool,
    /// A submission found it queued and did not wait ([`Slot::wait_for_mode`]).
    skipped_queued: AtomicBool,
}

/// Milliseconds since the first call, plus one (0 stays "never").
fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

impl Slot {
    #[inline]
    pub(super) fn is_finished(&self) -> bool {
        matches!(self.state.load(Ordering::Acquire), STATE_READY | STATE_REFUSED)
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        !self.is_finished()
    }

    #[inline]
    pub(super) fn is_ready(&self) -> bool {
        self.better.get().is_some() || self.state.load(Ordering::Acquire) == STATE_READY
    }

    #[inline]
    pub(super) fn is_refused(&self) -> bool {
        self.state.load(Ordering::Acquire) == STATE_REFUSED
    }

    #[inline]
    fn touch_frame(&self) {
        // A load first (as `compute_slot::Slot`): the flag shares a line with what every binding thread reads.
        if !self.ever_bound.load(Ordering::Relaxed) {
            self.ever_bound.store(true, Ordering::Relaxed);
        }
        let now = crate::frame::current();
        if self.last_used_frame.load(Ordering::Relaxed) != now {
            self.last_used_frame.store(now, Ordering::Relaxed);
            self.last_used_ms.store(super::super::cold_evict::now_ms(), Ordering::Relaxed);
            super::super::cold_evict::maybe_sweep(now);
        }
    }

    /// The bind command if the slot is finished (`Some(None)` = refused), or `None`
    /// while unbuilt or racing with cold eviction.
    #[inline]
    pub(super) fn ready_command(&self) -> Option<Option<Command>> {
        if let Some(better) = self.better.get() {
            self.touch_frame();
            return Some(Some(better.bind_command()));
        }
        match self.state.load(Ordering::Acquire) {
            STATE_READY => self.bind_command().map(Some),
            STATE_REFUSED => Some(None),
            _ => None,
        }
    }

    /// The bind command for the current live pipeline (preferring an optimised relink).
    #[inline]
    pub(super) fn bind_command(&self) -> Option<Command> {
        if let Some(better) = self.better.get() {
            self.touch_frame();
            return Some(better.bind_command());
        }
        if self.state.load(Ordering::Acquire) != STATE_READY {
            return None;
        }
        let guard = self.live.load();
        let pipeline = guard.as_ref()?;
        self.touch_frame();
        Some(pipeline.bind_command())
    }

    /// Publishes a finished build result into the slot.
    pub(super) fn set_result(&self, made: Option<Arc<Pipeline>>, store_backed: bool) {
        match made {
            Some(pipeline) => {
                self.store_backed.store(store_backed, Ordering::Release);
                self.last_used_frame.store(crate::frame::current(), Ordering::Release);
                self.last_used_ms.store(super::super::cold_evict::now_ms(), Ordering::Release);
                self.live.store(Some(pipeline));
                self.state.store(STATE_READY, Ordering::Release);
                if self.evicted.swap(false, Ordering::AcqRel) {
                    super::super::cold_evict::note_slot_reloaded(&self.reload_count);
                }
            }
            None => {
                self.store_backed.store(false, Ordering::Release);
                self.live.store(None);
                self.state.store(STATE_REFUSED, Ordering::Release);
            }
        }
    }

    /// Records a refusal only if the slot is not already finished (unwind guard).
    pub(super) fn set_refused_if_empty(&self) -> bool {
        let ok = self
            .state
            .compare_exchange(STATE_EMPTY, STATE_REFUSED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if ok {
            self.store_backed.store(false, Ordering::Release);
            self.live.store(None);
        }
        ok
    }

    /// Sync-mode (`VICTORY_ASYNC_PIPELINES=0`) initializer.
    pub(super) fn get_or_init_command(
        &self,
        init: impl FnOnce() -> (Option<Arc<Pipeline>>, bool),
    ) -> Option<Command> {
        if self.is_finished() {
            return self.bind_command();
        }
        let _guard = self.init_lock.get_or_init(|| Mutex::new(())).lock();
        if self.is_finished() {
            return self.bind_command();
        }
        let (made, store_backed) = init();
        self.set_result(made, store_backed);
        self.bind_command()
    }

    /// Cold-evicts this graphics pipeline if it is binary-store-backed, has no
    /// optimised relink, and meets `policy`. Also evicts cold never-bound
    /// prelinked pipelines waiting in `self.ready`. One that a draw has used stays (`cold_evict::keep_used`).
    /// Returns `(pipeline, was_never_bound)`.
    pub(super) fn evict_if_cold(
        &self,
        policy: super::super::cold_evict::Policy,
    ) -> Option<(Arc<Pipeline>, bool)> {
        if self.state.load(Ordering::Acquire) == STATE_EMPTY
            && !self.started.load(Ordering::Acquire)
        {
            return super::prelink::take_if_cold(self, policy).map(|p| (p, true));
        }
        if !self.store_backed.load(Ordering::Acquire) || self.better.get().is_some() {
            return None;
        }
        let reload_count = self.reload_count.load(Ordering::Acquire);
        let last_frame = self.last_used_frame.load(Ordering::Acquire);
        let last_ms = self.last_used_ms.load(Ordering::Acquire);
        let ever_bound = self.ever_bound.load(Ordering::Acquire);
        if ever_bound && super::super::cold_evict::keep_used() {
            return None;
        }
        if !policy.is_cold_with_backoff(last_frame, last_ms, ever_bound, reload_count) {
            return None;
        }
        self.state
            .compare_exchange(STATE_READY, STATE_EVICTING, Ordering::AcqRel, Ordering::Relaxed)
            .ok()?;
        let reload_count = self.reload_count.load(Ordering::Acquire);
        let last_frame = self.last_used_frame.load(Ordering::Acquire);
        let last_ms = self.last_used_ms.load(Ordering::Acquire);
        let ever_bound = self.ever_bound.load(Ordering::Acquire);
        // Asked again: a bind may have used it since.
        if (ever_bound && super::super::cold_evict::keep_used()) || !policy.is_cold_with_backoff(last_frame, last_ms, ever_bound, reload_count) {
            self.state.store(STATE_READY, Ordering::Release);
            return None;
        }
        let Some(old) = self.live.swap(None) else {
            self.state.store(STATE_EMPTY, Ordering::Release);
            return None;
        };
        self.ever_bound.store(false, Ordering::Release);
        self.gave_up.store(false, Ordering::Release);
        self.running.store(false, Ordering::Release);
        self.skipped_queued.store(false, Ordering::Release);
        *self.done.lock() = false;
        self.evicted.store(true, Ordering::Release);
        self.started.store(false, Ordering::Release);
        self.state.store(STATE_EMPTY, Ordering::Release);
        Some((old, !ever_bound))
    }

    /// Claims the compile for the caller: `true` once per build, and never
    /// while a retry waits out its backoff ([`Self::retry_later`]). A restart
    /// makes submissions wait for the new build again.
    pub(super) fn begin(&self) -> bool {
        if self.retry_at_ms.load(Ordering::Acquire) > now_ms() || self.started.swap(true, Ordering::AcqRel) {
            return false;
        }
        if self.retry_at_ms.load(Ordering::Acquire) > now_ms() {
            // `retry_later` ran between the two looks: not yet.
            self.started.store(false, Ordering::Release);
            return false;
        }
        self.running.store(false, Ordering::Release);
        self.skipped_queued.store(false, Ordering::Release);
        if self.attempts.load(Ordering::Acquire) > 0 {
            *self.done.lock() = false;
        }
        true
    }

    /// Back to "asked for, not started" until `wait` has passed: the next bind
    /// after it starts the build again. The caller has released the waiters.
    pub(super) fn retry_later(&self, wait: std::time::Duration) {
        self.attempts.fetch_add(1, Ordering::AcqRel);
        self.retry_at_ms.store(now_ms() + wait.as_millis() as u64, Ordering::Release);
        self.started.store(false, Ordering::Release);
    }

    /// Retries so far.
    pub(super) fn attempts(&self) -> u32 {
        self.attempts.load(Ordering::Acquire)
    }

    /// Waits only for a compile that was actually started, and at most
    /// [`wait_limit`]; a compile that outlived that once is not waited for
    /// again (its binds are null until it lands, as on a recording thread).
    ///
    /// Submission runs on the title's own thread (`ExecuteCommandLists`). An
    /// unbounded wait there sat behind a 10-17 s compute compile on the shared
    /// worker pool, the title's frame heartbeat stopped, and its hang watchdog
    /// wrote to null 30 s later (`+0x23cf683`, `target/loop/mips-3`: the
    /// submitting thread in this wait at both `--stacks-at 42,52`, `pipeline-0`
    /// inside `create_compute_pipelines`).
    pub(super) fn wait(&self) {
        self.wait_for_mode(wait_limit(), queued_wait());
    }

    /// A worker takes the compile up (`true`), or it goes back to a queue
    /// (`false`, a re-queue onto another lane). Wakes a waiting submission.
    pub(super) fn set_running(&self, running: bool) {
        let _done = self.done.lock();
        self.running.store(running, Ordering::Release);
        self.finished.notify_all();
    }

    /// Waits for a started compile up to `limit`.
    pub(super) fn wait_for(&self, limit: std::time::Duration) {
        self.wait_for_mode(limit, true)
    }

    /// [`Self::wait_for`] with the policy named. A compile still *queued*
    /// behind other jobs is not waited for (`queued_ok == false`) beyond
    /// [`QUEUED_GRACE`]: b15 measured bind->made p50 1.06 s of which queue
    /// 1.00 s and work 0.03 s, so a 20 ms (submission) or 500 ms (post pass)
    /// wait on the title's thread for a job no worker had taken up only held
    /// the card idle (`pipe_wait` p50 18.9 ms, 424 waits, 14 s). A compile a
    /// worker is on is waited for as before.
    pub(super) fn wait_for_mode(&self, limit: std::time::Duration, queued_ok: bool) {
        if !self.started.load(Ordering::Acquire) || self.gave_up.load(Ordering::Acquire) {
            return;
        }
        if !queued_ok && self.skipped_queued.load(Ordering::Acquire) && !self.running.load(Ordering::Acquire) {
            return;
        }
        let _budget = crate::counters::time(crate::counters::Stage::PipeWait);
        let began = std::time::Instant::now();
        let deadline = began + limit;
        let grace = began + QUEUED_GRACE.min(limit);
        let mut done = self.done.lock();
        while !*done {
            let until = if queued_ok || self.running.load(Ordering::Acquire) { deadline } else { grace };
            if self.finished.wait_until(&mut done, until).timed_out() && !*done {
                if until != deadline {
                    if self.running.load(Ordering::Acquire) {
                        continue;
                    }
                    self.skipped_queued.store(true, Ordering::Release);
                    let n = QUEUED_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 4 || n.is_power_of_two() {
                        tracing::info!(
                            queued_skips = n,
                            "a submission did not wait for a pipeline compile no worker had started: its draws are dropped until it lands"
                        );
                    }
                    return;
                }
                self.gave_up.store(true, Ordering::Release);
                let n = GAVE_UP.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    tracing::info!(
                        gave_up = n,
                        limit_ms = limit.as_millis() as u64,
                        "a submission stopped waiting for a pipeline compile: its draws are dropped until it lands"
                    );
                }
                return;
            }
        }
    }

    /// Completes a started compile on both normal return and unwind. The
    /// worker catches the panic after this guard has released the waiters.
    pub(super) fn completion(self: &Arc<Self>) -> Complete {
        Complete(Arc::clone(self))
    }
}

/// Drop guard that releases [`Slot::wait`] callers when a compile finishes or unwinds.
pub(super) struct Complete(Arc<Slot>);

impl Drop for Complete {
    fn drop(&mut self) {
        let mut done = self.0.done.lock();
        *done = true;
        self.0.finished.notify_all();
    }
}

/// After a build of `slot` made nothing: when the refusal was transient
/// (`VK_ERROR_UNKNOWN`, `super::super::driver_retry`) and attempts are left,
/// releases the waiters (`release` drops the build's [`Complete`]), puts the
/// slot back to "not started" for the backoff and answers `true`: the caller
/// sets nothing. `false` = the refusal is final (the caller records it).
pub(super) fn retry_after_refusal(slot: &Slot, shaders: &[Arc<Shader>], release: impl FnOnce()) -> bool {
    use super::super::driver_retry as retry;
    let transient = retry::take();
    let attempts = slot.attempts();
    let Some(wait) = retry::decide(transient, attempts, retry::max_attempts()) else {
        if transient {
            retry::exhausted();
            tracing::warn!(stages = ?shaders, attempts, "a pipeline refused with VK_ERROR_UNKNOWN on every attempt: refused for the run");
        }
        return false;
    };
    release();
    slot.retry_later(wait);
    // `refused` counted this build; the key is not refused yet.
    let _ = COUNTS[1].try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    retry::scheduled();
    let n = retry::SCHEDULED.load(Ordering::Relaxed);
    if n <= 16 || n.is_power_of_two() {
        tracing::warn!(
            stages = ?shaders,
            attempt = attempts + 1,
            wait_ms = wait.as_millis() as u64,
            retries = n,
            "a pipeline refused with VK_ERROR_UNKNOWN is asked again after a backoff"
        );
    }
    true
}


/// Submission-time waits that gave up on a compile ([`Slot::wait`]).
pub(crate) static GAVE_UP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Waits skipped because the compile was still queued ([`Slot::wait_for_mode`]).
pub(crate) static QUEUED_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How long a wait lets a queued compile get taken up by a worker.
const QUEUED_GRACE: std::time::Duration = std::time::Duration::from_micros(500);

/// `VICTORY_PIPE_WAIT_QUEUED=1`: the old policy, waiting the full limit for a
/// compile that is only queued. Default: wait only for one a worker is on.
fn queued_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PIPE_WAIT_QUEUED").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// How long one submission waits for a started compile:
/// `VICTORY_SUBMIT_PIPELINE_WAIT_MS` (default 20, `0` = never wait).
fn wait_limit() -> std::time::Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_SUBMIT_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(20)
    });
    std::time::Duration::from_millis(ms)
}

/// `made`'s pipeline, with its optimised relink started on a worker when it
/// was linked from libraries and relinks are on.
pub(super) fn settle(slot: &Arc<Slot>, topology: u32, made: Option<Built>) -> (Option<Arc<Pipeline>>, bool) {
    let Some((pipeline, linked, store_backed)) = made else {
        return (None, false);
    };
    if let Some(mut linked) = linked.filter(|_| super::super::linked::relinks()) {
        let slot = Arc::clone(slot);
        let fast = Arc::clone(&pipeline);
        super::super::async_make::submit_to(super::super::async_make::Lane::Background, Box::new(move || {
            let Some(queue) = crate::record::shared() else { return };
            let device = queue.device();
            let Some(layout) = layout_with_sets(device, &[]) else { return };
            let _gate = super::super::driver_gate::enter(false);
            match linked.optimized(device, layout) {
                Ok(better) => {
                    crate::frame_dump::register_pipeline(
                        victory_vulkan::stream::handles::pipeline_raw(better.handle()),
                        topology,
                        "state=dynamic link=optimized".to_owned(),
                        std::mem::take(&mut linked.stages),
                    );
                    victory_vulkan::repeat_probe::draws::same_program(fast.handle(), better.handle());
                    if crate::draw_stats::enabled() {
                        let raw = victory_vulkan::stream::handles::pipeline_raw;
                        crate::draw_stats::same_program(raw(fast.handle()), raw(better.handle()));
                    }
                    let better = Arc::new(better);
                    let _ = slot.better.set(Arc::clone(&better));
                    super::superseded::fast_link_replaced(&fast, &better);
                    super::super::vk_cache::save_soon();
                    super::super::counters::publish();
                }
                Err(e) => tracing::warn!(%e, "an optimised relink was refused; the fast link stays"),
            }
        }));
    }
    (Some(pipeline), store_backed)
}

/// What [`make`] made: the pipeline, the parts it was linked from when it was,
/// and whether its backing binary came from the binary store.
pub(super) type Built = (Arc<Pipeline>, Option<super::super::linked::Linked>, bool);

#[cfg(test)]
mod tests {
    use super::*;

    /// w289: 905 used graphics pipelines were dropped while idle; the draws of their next use were lost.
    #[test]
    fn a_pipeline_a_draw_used_is_never_evicted() {
        let _serial = crate::test_serial::lock();
        let policy = super::super::super::cold_evict::Policy::build(1_000_000, 600, 10_000_000, true, 0, 0, 1, 1);
        // No pipeline object in either slot: an eviction shows as "empty again".
        let slot = |bound: bool| {
            let s = Slot::default();
            s.store_backed.store(true, Ordering::Release);
            s.started.store(true, Ordering::Release);
            s.last_used_frame.store(1, Ordering::Release);
            s.last_used_ms.store(1, Ordering::Release);
            s.ever_bound.store(bound, Ordering::Release);
            s.state.store(STATE_READY, Ordering::Release);
            assert!(s.evict_if_cold(policy).is_none());
            s
        };
        assert!(slot(true).is_finished(), "used once: kept");
        assert!(slot(false).is_empty(), "never used: goes");
    }

    #[test]
    fn an_unstarted_slot_never_waits() {
        let _serial = crate::test_serial::lock();
        Slot::default().wait();
    }

    /// A compile that never finishes costs one submission the limit, and
    /// later ones nothing: the title's thread is never parked behind it.
    #[test]
    fn a_slow_compile_is_waited_for_once_and_boundedly() {
        let _serial = crate::test_serial::lock();
        let slot = Slot::default();
        slot.started.store(true, Ordering::Release);
        slot.set_running(true);
        let first = std::time::Instant::now();
        slot.wait();
        let took = first.elapsed();
        assert!(took >= wait_limit(), "waited {took:?}");
        assert!(took < wait_limit() + std::time::Duration::from_secs(2), "waited {took:?}");
        let again = std::time::Instant::now();
        slot.wait();
        assert!(again.elapsed() < std::time::Duration::from_millis(5), "a given-up slot is not waited for");
    }

    /// A compile no worker has taken up costs a submission the grace, once;
    /// `queued_ok` (VICTORY_PIPE_WAIT_QUEUED=1) restores the full wait.
    #[test]
    fn a_queued_compile_is_not_waited_for() {
        let _serial = crate::test_serial::lock();
        let limit = std::time::Duration::from_millis(200);
        let slot = Slot::default();
        slot.started.store(true, Ordering::Release);
        let at = std::time::Instant::now();
        slot.wait_for_mode(limit, false);
        assert!(at.elapsed() < limit / 2, "queued: only the grace, took {:?}", at.elapsed());
        assert!(!slot.gave_up.load(Ordering::Acquire), "not a give-up: a worker may still take it up");
        let again = std::time::Instant::now();
        slot.wait_for_mode(limit, false);
        assert!(again.elapsed() < std::time::Duration::from_micros(300), "the skip is remembered");
        let old = std::time::Instant::now();
        slot.wait_for_mode(std::time::Duration::from_millis(40), true);
        assert!(old.elapsed() >= std::time::Duration::from_millis(40), "the old policy waits for a queued job");
    }

    /// A queued compile a worker takes up inside the grace is waited for.
    #[test]
    fn a_compile_that_starts_during_the_grace_is_waited_for_to_its_end() {
        let _serial = crate::test_serial::lock();
        let slot = Arc::new(Slot::default());
        slot.started.store(true, Ordering::Release);
        let worker_slot = Arc::clone(&slot);
        let (started, starts) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let complete = worker_slot.completion();
            worker_slot.set_running(true);
            started.send(std::time::Instant::now()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(60));
            drop(complete);
        });
        // Wait for the worker's start: a loaded machine may schedule it after the grace is over.
        let at: std::time::Instant = starts.recv().unwrap();
        slot.wait_for_mode(std::time::Duration::from_millis(500), false);
        assert!(at.elapsed() >= std::time::Duration::from_millis(60), "waited to the end: {:?}", at.elapsed());
        assert!(*slot.done.lock());
        worker.join().unwrap();
    }

    /// A job put back in a queue (a re-queue onto another lane) is queued again.
    #[test]
    fn a_requeued_compile_stops_counting_as_running() {
        let slot = Slot::default();
        slot.set_running(true);
        slot.set_running(false);
        assert!(!slot.running.load(Ordering::Acquire));
        assert!(slot.begin(), "restart");
        assert!(!slot.running.load(Ordering::Acquire));
    }

    #[test]
    fn completion_releases_a_waiter_even_when_the_build_unwinds() {
        let _serial = crate::test_serial::lock();
        let slot = Arc::new(Slot::default());
        slot.started.store(true, Ordering::Release);
        let waiting = Arc::clone(&slot);
        let waiter = std::thread::spawn(move || waiting.wait());
        std::thread::yield_now();
        let worker_slot = Arc::clone(&slot);
        let worker = std::thread::spawn(move || {
            let _complete = worker_slot.completion();
            panic!("synthetic pipeline build panic");
        });
        assert!(worker.join().is_err());
        waiter.join().expect("panic completion releases the submission");
    }

    const UNKNOWN: &str =
        "vkCreateGraphicsPipelines: An unknown error has occurred, due to an implementation or application bug";

    /// A transient refusal puts the slot back to "not started" for the
    /// backoff: no bind restarts it before, the first one after does, and the
    /// restart makes a submission wait for the new build.
    #[test]
    fn a_transient_refusal_is_restarted_by_the_first_bind_after_its_backoff() {
        let _serial = crate::test_serial::lock();
        if super::super::super::driver_retry::max_attempts() == 0 {
            return;
        }
        let slot = Arc::new(Slot::default());
        assert!(slot.begin(), "the first bind starts the build");
        assert!(!slot.begin(), "and only the first");
        let complete = slot.completion();
        super::super::super::driver_retry::clear();
        assert!(super::super::super::driver_retry::note(UNKNOWN));
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
        let refused_before = COUNTS[1].load(Ordering::Relaxed);
        let mut released = false;
        assert!(retry_after_refusal(&slot, &[], || {
            drop(complete);
            released = true;
        }));
        assert!(released, "waiters are released before the slot reopens");
        assert_eq!(COUNTS[1].load(Ordering::Relaxed), refused_before - 1, "a retried key is not refused");
        assert_eq!(slot.attempts(), 1);
        assert!(!slot.started.load(Ordering::Acquire));
        assert!(!slot.begin(), "no restart inside the 1 s backoff");
        slot.retry_at_ms.store(1, Ordering::Release);
        assert!(slot.begin(), "the first bind after the backoff restarts it");
        assert!(!*slot.done.lock(), "a submission waits for the restarted build");
        super::super::super::driver_gate::reset_for_tests();
    }

    #[test]
    fn a_refusal_that_is_not_transient_is_final() {
        let _serial = crate::test_serial::lock();
        let slot = Slot::default();
        assert!(slot.begin());
        super::super::super::driver_retry::clear();
        assert!(!super::super::super::driver_retry::note("pixel 0123 is not a module: bad"));
        assert!(!retry_after_refusal(&slot, &[], || panic!("not released here")));
        assert!(slot.started.load(Ordering::Acquire), "stays started: the caller records the refusal");
        assert_eq!(slot.attempts(), 0);
    }

    #[test]
    fn the_last_attempt_is_final() {
        let _serial = crate::test_serial::lock();
        let max = super::super::super::driver_retry::max_attempts();
        let slot = Slot::default();
        slot.attempts.store(max, Ordering::Release);
        assert!(slot.begin());
        super::super::super::driver_retry::clear();
        super::super::super::driver_retry::note(UNKNOWN);
        assert!(!retry_after_refusal(&slot, &[], || panic!("no retry left")));
        assert!(!super::super::super::driver_retry::pending(), "the flag is consumed");
        super::super::super::driver_gate::reset_for_tests();
    }
}

/// A pipeline that was made: counted, timed, registered for the frame dump.
pub(super) fn made_ok(
    pipeline: Pipeline,
    topology: u32,
    dump_stages: super::whole::Stages,
    shaders: &[Arc<Shader>],
    spirv_bytes: usize,
    began: std::time::Instant,
) -> Arc<Pipeline> {
    let us = began.elapsed().as_micros() as u64;
    MADE_US[0].fetch_add(us, Ordering::Relaxed);
    MADE_US[1].fetch_max(us, Ordering::Relaxed);
    super::super::vk_cache::save_soon();
    crate::frame_dump::register_pipeline(
        victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
        topology,
        "state=dynamic".to_owned(),
        dump_stages,
    );
    if victory_vulkan::repeat_probe::draws::enabled() {
        let keeps = shaders.iter().all(|s| victory_shader::effects::keeps_memory(s.container()));
        victory_vulkan::repeat_probe::draws::program(pipeline.handle(), keeps);
    }
    if crate::draw_stats::enabled() {
        let threads = shaders.iter().find(|s| s.stage == "mesh").and_then(|s| victory_shader::effects::mesh_threads(s.container()));
        crate::draw_stats::pipeline(victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()), threads);
    }
    if let Some(queue) = crate::record::shared() {
        let label: Vec<String> = shaders.iter().map(|s| crate::pipeline::compute::labelled(s)).collect();
        victory_vulkan::shader_stats::log(queue.device(), pipeline.handle(), &label.join("+"));
    }
    let n = COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let ms = us as f64 / 1e3;
    if ms > 500.0 {
        let named: Vec<String> = shaders
            .iter()
            .map(|s| {
                let hash = s.hash();
                match victory_shaders::names::name_of(hash) {
                    Some(name) => format!("{}:{hash}({name})", s.stage),
                    None => format!("{}:{hash}", s.stage),
                }
            })
            .collect();
        tracing::warn!(
            pipelines = n,
            shaders = ?named,
            spirv_bytes,
            ms,
            "slow graphics pipeline compile (> 500 ms)"
        );
    } else if n <= 8 || n.is_power_of_two() {
        tracing::info!(
            pipelines = n,
            stages = ?shaders,
            spirv_bytes,
            ms,
            "a title pipeline is now a Vulkan pipeline"
        );
    }
    Arc::new(pipeline)
}

/// Graphics slots whose compile was started and that hold no pipeline yet:
/// `(running, finished without a pipeline)` -- the second must stay 0 (a job
/// that completed its guard without `cell.set`), the first is work in flight.
pub(crate) fn stranded() -> (usize, usize) {
    let Some(map) = super::MADE.get() else { return (0, 0) };
    let slots: Vec<Arc<Slot>> = map.lock().values().cloned().collect();
    let open = slots.iter().filter(|s| s.started.load(Ordering::Acquire) && s.is_empty());
    open.fold((0, 0), |(run, fin), s| {
        if *s.done.lock() { (run, fin + 1) } else { (run + 1, fin) }
    })
}

/// `VICTORY_SYNC_ONLY=<hash>[,...]` (off by default): a bind of a pipeline that holds one of
/// these programs waits up to 10 s for its compile (`bind_in_inner`), so a probed program
/// (`VICTORY_FRAGMENT_PROBE`, whose module is never cached) is in the frame a capture takes.
/// Every other pipeline stays asynchronous: a global `VICTORY_ASYNC_PIPELINES=0` on a cold
/// cache keeps the title's thread past its 30 s watchdog.
pub(crate) fn sync_only(shaders: &[Arc<Shader>]) -> Option<std::time::Duration> {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_SYNC_ONLY")
            .map(|v| v.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect())
            .unwrap_or_default()
    });
    (!list.is_empty() && shaders.iter().any(|s| list.iter().any(|h| s.hash().starts_with(h.as_str()))))
        .then(|| std::time::Duration::from_secs(10))
}
