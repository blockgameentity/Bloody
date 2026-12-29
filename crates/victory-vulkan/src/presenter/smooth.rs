//! Smooth non-blocking present pacing (`VICTORY_PACING_SMOOTH=1`, default OFF).
//!
//! When enabled on non-blocking swapchain modes (`MAILBOX` / `IMMEDIATE`), the
//! presenting thread (`xqueue-release`) never blocks in:
//! - `vkWaitForFences(in_flight, u64::MAX)`
//! - `vkAcquireNextImageKHR` / `acquire_fence` (`blocked_max 63 ms` in r200-base)
//! - `vkWaitForFences(present_fence, 2s)`
//! - `vkQueuePresentKHR` (`call_max 77 ms` in r200-base)
//!
//! Instead, `in_flight`, `acquire_next_image(timeout=0)`, `acquire_fence`, and
//! `present_fence` are polled non-blockingly, and `vkQueuePresentKHR` runs in
//! strict FIFO order on a dedicated `present-worker` thread. If an image or
//! fence is still busy, the redundant frame is dropped immediately so
//! `xqueue-release` keeps feeding the GPU without hitching.
//!
//! Lifetime invariant: `drain()` waits for all queued presents to finish before
//! any swapchain rebuild, semaphore destruction, or `Presenter::drop()`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::thread::JoinHandle;
use std::time::Duration;

use ash::vk;
use parking_lot::{Condvar, Mutex};

use crate::device::Device;
use crate::swapchain::Status;
use crate::swapchain::maintenance::PresentExtras;
use crate::swapchain::object::PresentHandle;

/// Maximum time `drain()` waits for an in-flight `vkQueuePresentKHR` before giving up.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// Maximum queued (not-yet-started) presents allowed under `VICTORY_SMOOTH_PACING_V2=1`.
const MAX_QUEUED_PRESENTS: usize = 1;

/// Whether `VICTORY_SMOOTH_PACING_V2` is enabled (default OFF; `1|on|true` enables).
#[inline]
pub fn smooth_pacing_v2_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) { 2 => true, 1 => false, _ => init_smooth_pacing_v2(&ON) }
}
#[cold]
fn init_smooth_pacing_v2(slot: &AtomicU8) -> bool {
    let on = smooth_pacing_v2_setting(std::env::var("VICTORY_SMOOTH_PACING_V2").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    if on { tracing::info!("VICTORY_SMOOTH_PACING_V2=1: lock-free pacing, wake-outside-lock, and backlog cap enabled"); }
    on
}
pub(crate) fn smooth_pacing_v2_setting(value: Option<&str>) -> bool {
    value.is_some_and(|v| { let v = v.trim(); v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") })
}
/// Whether `VICTORY_PACING_SMOOTH` is enabled (default ON; `0|off|false` disables).
#[inline]
pub fn pacing_smooth_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) { 2 => true, 1 => false, _ => init_pacing_smooth(&ON) }
}
#[cold]
fn init_pacing_smooth(slot: &AtomicU8) -> bool {
    let on = pacing_smooth_setting(std::env::var("VICTORY_PACING_SMOOTH").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    if on { tracing::info!("VICTORY_PACING_SMOOTH=1: non-blocking acquire/present pacing enabled"); }
    on
}

pub(crate) fn pacing_smooth_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false"))
}

/// Only non-VSync modes may drop redundant frames instead of pacing on the display.
#[inline]
pub(super) fn nonblocking_mode(mode: vk::PresentModeKHR) -> bool {
    matches!(mode, vk::PresentModeKHR::MAILBOX | vk::PresentModeKHR::IMMEDIATE)
}

/// One queued `vkQueuePresentKHR` for the dedicated worker thread.
pub(super) struct PresentJob {
    pub device: Arc<Device>,
    pub handle: PresentHandle,
    pub index: u32,
    pub wait: vk::Semaphore,
    pub extras: PresentExtras,
    pub reflex_swapchain: vk::SwapchainKHR,
    pub reflex_pid: u64,
}

impl PresentJob {
    fn index(&self) -> usize {
        self.index as usize
    }

    fn execute(self) -> Result<Status, String> {
        let _queue = self.device.queue_access();
        super::reflex::mark_present(&self.device, self.reflex_swapchain, self.reflex_pid, super::reflex::Marker::PresentStart);
        let res = self.handle
            .present_with(self.device.queue(), self.index, self.wait, self.extras);
        super::reflex::mark_present(&self.device, self.reflex_swapchain, self.reflex_pid, super::reflex::Marker::PresentEnd);
        res
    }
}

struct QueueState<J> {
    queue: VecDeque<(usize, J)>,
    pending_indices: Vec<u32>,
    in_flight: u64,
    last_status: Option<Status>,
    last_error: Option<String>,
    stopping: bool,
    enqueued: u64,
    completed: u64,
}

impl<J> Default for QueueState<J> {
    fn default() -> Self {
        Self { queue: VecDeque::new(), pending_indices: Vec::new(), in_flight: 0, last_status: None, last_error: None, stopping: false, enqueued: 0, completed: 0 }
    }
}
impl<J> QueueState<J> {
    fn idle(&self) -> bool { self.queue.is_empty() && self.in_flight == 0 }
    fn bump_pending(&mut self, index: usize) {
        if self.pending_indices.len() <= index { self.pending_indices.resize(index + 1, 0); }
        self.pending_indices[index] += 1;
    }
    /// Decrements `pending_indices[index]` and returns `true` when it reaches zero.
    fn clear_pending(&mut self, index: usize) -> bool {
        match self.pending_indices.get_mut(index) {
            Some(count) => { *count = count.saturating_sub(1); *count == 0 }
            None => true,
        }
    }
}
struct Inner<J> {
    state: Mutex<QueueState<J>>,
    wake: Condvar,
    drained: Condvar,
    queued_depth: AtomicUsize,
    pending_mask: AtomicU64,
    has_feedback: AtomicBool,
    dropped_in_flight: AtomicU64,
    dropped_acquire: AtomicU64,
    dropped_fence: AtomicU64,
    dropped_backlog: AtomicU64,
}
impl<J> Default for Inner<J> {
    fn default() -> Self {
        Self {
            state: Mutex::new(QueueState::default()), wake: Condvar::new(), drained: Condvar::new(),
            queued_depth: AtomicUsize::new(0), pending_mask: AtomicU64::new(0), has_feedback: AtomicBool::new(false),
            dropped_in_flight: AtomicU64::new(0), dropped_acquire: AtomicU64::new(0), dropped_fence: AtomicU64::new(0), dropped_backlog: AtomicU64::new(0),
        }
    }
}

/// Generic FIFO background present worker (unit-testable without a Vulkan driver).
struct Worker<J: Send + 'static> {
    inner: Arc<Inner<J>>,
    thread: Option<JoinHandle<()>>,
}

impl<J: Send + 'static> Default for Worker<J> {
    fn default() -> Self {
        Self { inner: Arc::new(Inner::default()), thread: None }
    }
}

impl<J: Send + 'static> Worker<J> {
    fn ensure_started(&mut self, run: fn(J) -> Result<Status, String>) {
        if self.thread.is_some() {
            return;
        }
        let inner = Arc::clone(&self.inner);
        match std::thread::Builder::new()
            .name("present-worker".into())
            .spawn(move || loop {
                let (index, job) = {
                    let mut st = inner.state.lock();
                    loop {
                        if let Some(next) = st.queue.pop_front() {
                            st.in_flight += 1;
                            inner.queued_depth.store(st.queue.len(), Release);
                            break next;
                        }
                        if st.idle() {
                            inner.drained.notify_all();
                        }
                        if st.stopping {
                            return;
                        }
                        inner.wake.wait(&mut st);
                    }
                };
                let result = run(job);
                let mut st = inner.state.lock();
                st.in_flight = st.in_flight.saturating_sub(1);
                if st.clear_pending(index) && index < 64 {
                    inner.pending_mask.fetch_and(!(1u64 << index), Release);
                }
                st.completed += 1;
                match result {
                    Ok(Status::Ok) | Ok(Status::NotReady) => {}
                    Ok(status) => {
                        st.last_status = Some(status);
                        inner.has_feedback.store(true, Release);
                    }
                    Err(err) => {
                        st.last_error = Some(err);
                        inner.has_feedback.store(true, Release);
                    }
                }
                let idle = st.idle();
                if smooth_pacing_v2_on() {
                    drop(st);
                    if idle { inner.drained.notify_all(); }
                } else if idle {
                    inner.drained.notify_all();
                }
            }) {
            Ok(handle) => self.thread = Some(handle),
            Err(why) => tracing::error!(%why, "present-worker: failed to spawn thread"),
        }
    }

    fn enqueue(&mut self, index: usize, job: J, run: fn(J) -> Result<Status, String>) -> bool {
        self.enqueue_mode(index, job, run, smooth_pacing_v2_on())
    }

    fn enqueue_mode(&mut self, index: usize, job: J, run: fn(J) -> Result<Status, String>, unlock_notify: bool) -> bool {
        self.ensure_started(run);
        if self.thread.is_none() {
            return false;
        }
        let mut st = self.inner.state.lock();
        st.bump_pending(index);
        if index < 64 {
            self.inner.pending_mask.fetch_or(1u64 << index, Release);
        }
        st.enqueued += 1;
        st.queue.push_back((index, job));
        self.inner.queued_depth.store(st.queue.len(), Release);
        if unlock_notify {
            drop(st);
        }
        self.inner.wake.notify_one();
        true
    }

    fn has_queued_backlog(&self, max_queued: usize) -> bool {
        self.inner.queued_depth.load(Acquire) >= max_queued
    }

    fn is_index_pending(&self, index: usize) -> bool {
        if smooth_pacing_v2_on() && index < 64 {
            return (self.inner.pending_mask.load(Acquire) & (1u64 << index)) != 0;
        }
        self.inner.state.lock().pending_indices.get(index).copied().unwrap_or(0) > 0
    }

    fn take_feedback(&self) -> (Option<Status>, Option<String>) {
        if smooth_pacing_v2_on() && !self.inner.has_feedback.load(Acquire) {
            return (None, None);
        }
        let mut st = self.inner.state.lock();
        self.inner.has_feedback.store(false, Release);
        (st.last_status.take(), st.last_error.take())
    }

    fn drain(&self, timeout: Duration) -> bool {
        let mut st = self.inner.state.lock();
        if st.idle() {
            return true;
        }
        let deadline = std::time::Instant::now() + timeout;
        while !st.idle() {
            if self.inner.drained.wait_until(&mut st, deadline).timed_out() {
                tracing::warn!(
                    queued = st.queue.len(),
                    in_flight = st.in_flight,
                    "present-worker: drain timed out"
                );
                return false;
            }
        }
        true
    }

    fn shutdown(&mut self, timeout: Duration) {
        self.drain(timeout);
        if let Some(handle) = self.thread.take() {
            {
                let mut st = self.inner.state.lock();
                st.stopping = true;
            }
            self.inner.wake.notify_all();
            let _ = handle.join();
        }
    }
}

impl<J: Send + 'static> Drop for Worker<J> {
    fn drop(&mut self) {
        self.shutdown(DRAIN_TIMEOUT);
    }
}

/// Presenter-owned state for `VICTORY_PACING_SMOOTH=1`.
#[derive(Default)]
pub(super) struct SmoothPresent {
    worker: Worker<PresentJob>,
}

impl SmoothPresent {
    pub(super) fn enqueue(&mut self, job: PresentJob) -> bool { self.worker.enqueue(job.index(), job, PresentJob::execute) }
    pub(super) fn is_index_pending(&self, index: usize) -> bool { self.worker.is_index_pending(index) }
    pub(super) fn take_feedback(&self) -> (Option<Status>, Option<String>) { self.worker.take_feedback() }
    pub(super) fn drain(&self) { self.worker.drain(DRAIN_TIMEOUT); }
    pub(super) fn note_dropped_in_flight(&self) { self.worker.inner.dropped_in_flight.fetch_add(1, Relaxed); }
    pub(super) fn note_dropped_acquire(&self) { self.worker.inner.dropped_acquire.fetch_add(1, Relaxed); }
    pub(super) fn note_dropped_fence(&self) { self.worker.inner.dropped_fence.fetch_add(1, Relaxed); }
    pub(super) fn note_dropped_backlog(&self) { self.worker.inner.dropped_backlog.fetch_add(1, Relaxed); }
    pub(super) fn has_queued_backlog(&self, max_queued: usize) -> bool { self.worker.has_queued_backlog(max_queued) }
    #[cfg(test)]
    #[allow(dead_code)]
    pub(super) fn counts(&self) -> (u64, u64, u64, u64, u64) {
        let st = self.worker.inner.state.lock();
        let i = &self.worker.inner;
        (st.enqueued, st.completed, i.dropped_in_flight.load(Relaxed), i.dropped_acquire.load(Relaxed), i.dropped_fence.load(Relaxed))
    }
}

impl super::Presenter {
    /// Non-blocking pre-blit check: drains worker feedback, polls `in_flight`,
    /// acquires with timeout 0, and verifies the image's semaphore is free.
    pub(super) fn smooth_begin_frame(
        &mut self,
        device: &ash::Device,
        window: (u32, u32),
    ) -> Result<Option<(Duration, usize, Status)>, String> {
        let (fb_status, fb_err) = self.smooth.take_feedback();
        if let Some(status) = fb_status {
            self.last = status;
            match status {
                Status::OutOfDate => {
                    self.stats.out_of_date += 1;
                    self.rebuild(window.0, window.1)?;
                }
                Status::Suboptimal => self.stats.suboptimal += 1,
                _ => {}
            }
        }
        if let Some(err) = fb_err {
            return Err(err);
        }
        let v3 = super::pacing_v3::present_144_v3_on();
        let cap = if v3 { super::pacing_v3::backlog_cap(self.swapchain.present_mode(), self.swapchain.images().len()) } else { MAX_QUEUED_PRESENTS };
        if (smooth_pacing_v2_on() || v3) && self.smooth.has_queued_backlog(cap) {
            self.smooth.note_dropped_backlog();
            self.stats.dropped += 1;
            self.stats.publish(self.size);
            return Ok(None);
        }
        // SAFETY: the fence is ours and valid.
        if !unsafe { device.get_fence_status(self.in_flight) }
            .map_err(|e| format!("vkGetFenceStatus (in_flight): {e}"))?
        {
            self.smooth.note_dropped_in_flight();
            self.stats.dropped += 1;
            self.stats.publish(self.size);
            return Ok(None);
        }
        let waiting = std::time::Instant::now();
        let acquired = self.acquire_for_blit_smooth(device)?;
        let blocked = waiting.elapsed();
        let Some((index, acquire_status)) = acquired else {
            self.smooth.note_dropped_acquire();
            self.stats.dropped += 1;
            self.stats.publish(self.size);
            return Ok(None);
        };
        if self.smooth.is_index_pending(index) || !self.try_settle_present_fence(index)? {
            self.pending_acquire = Some((index, acquire_status));
            self.smooth.note_dropped_fence();
            self.stats.dropped += 1;
            self.stats.publish(self.size);
            return Ok(None);
        }
        Ok(Some((blocked, index, acquire_status)))
    }

    /// Hands `vkQueuePresentKHR` to `present-worker` (after `queue_access` is released).
    pub(super) fn smooth_finish_frame(
        &mut self,
        index: usize,
        extras: PresentExtras,
        acquire_status: Status,
        began: std::time::Instant,
        blocked: Duration,
        reflex_pid: u64,
    ) -> Result<Status, String> {
        // Mark the fence busy before queueing so `try_settle_present_fence` never races the worker.
        self.present_queued(index);
        let job = PresentJob {
            device: Arc::clone(&self.device),
            handle: self.swapchain.present_handle(),
            index: index as u32,
            wait: self.rendered[index],
            extras,
            reflex_swapchain: self.swapchain.handle(),
            reflex_pid,
        };
        let enqueued = self.smooth.enqueue(job);
        if !enqueued {
            let _queue = self.device.queue_access();
            let mut status = self.swapchain.present_with(
                self.device.queue(),
                index as u32,
                self.rendered[index],
                extras,
            )?;
            if status == Status::Ok && acquire_status == Status::Suboptimal {
                status = Status::Suboptimal;
            }
            self.last = status;
            self.stats.frame(began, blocked);
            self.stats.publish(self.size);
            return Ok(status);
        }
        let status = if acquire_status == Status::Suboptimal {
            self.stats.suboptimal += 1;
            Status::Suboptimal
        } else {
            Status::Ok
        };
        self.last = status;
        self.stats.frame(began, blocked);
        self.stats.publish(self.size);
        Ok(status)
    }

    /// Non-blocking acquire for `VICTORY_PACING_SMOOTH=1` on `MAILBOX`/`IMMEDIATE`.
    fn acquire_for_blit_smooth(
        &mut self,
        device: &ash::Device,
    ) -> Result<Option<(usize, Status)>, String> {
        for _ in 0..3 {
            if self.pending_acquire.is_none() {
                // SAFETY: ours, and not in use (it was signalled or never submitted).
                unsafe { device.reset_fences(&[self.acquire_fence]) }
                    .map_err(|e| format!("vkResetFences (acquire): {e}"))?;
                let (index, status) =
                    self.swapchain
                        .acquire_within(vk::Semaphore::null(), self.acquire_fence, 0)?;
                match status {
                    Status::OutOfDate => {
                        self.stats.out_of_date += 1;
                        let (width, height) = self.size;
                        self.rebuild(width, height)?;
                        continue;
                    }
                    Status::NotReady => return Ok(None),
                    _ => self.pending_acquire = Some((index as usize, status)),
                }
            }
            // SAFETY: the fence is ours and was given to the acquire.
            match unsafe { device.get_fence_status(self.acquire_fence) } {
                Ok(true) => return Ok(self.pending_acquire.take()),
                Ok(false) => return Ok(None),
                Err(e) => return Err(format!("vkGetFenceStatus (acquire): {e}")),
            }
        }
        Err("the swapchain stayed out of date through three rebuilds".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[test]
    fn pacing_smooth_defaults_on_and_accepts_opt_out_values() {
        assert!(pacing_smooth_setting(None));
        assert!(!pacing_smooth_setting(Some("0")));
        assert!(!pacing_smooth_setting(Some("false")));
        assert!(!pacing_smooth_setting(Some("off")));
        assert!(pacing_smooth_setting(Some("1")));
        assert!(pacing_smooth_setting(Some(" 1 ")));
        assert!(pacing_smooth_setting(Some("on")));
        assert!(pacing_smooth_setting(Some("true")));
    }

    #[test]
    fn only_non_vsync_modes_drop_frames() {
        assert!(nonblocking_mode(vk::PresentModeKHR::MAILBOX));
        assert!(nonblocking_mode(vk::PresentModeKHR::IMMEDIATE));
        assert!(!nonblocking_mode(vk::PresentModeKHR::FIFO));
        assert!(!nonblocking_mode(vk::PresentModeKHR::FIFO_RELAXED));
    }

    #[test]
    fn worker_preserves_strict_fifo_order_and_drains_cleanly() {
        static ORDER: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        ORDER.lock().clear();
        struct Job(u64);
        fn run(j: Job) -> Result<Status, String> {
            ORDER.lock().push(j.0);
            Ok(Status::Ok)
        }
        let mut w = Worker::default();
        for seq in 0..64u64 {
            let idx = (seq % 3) as usize;
            assert!(w.enqueue(idx, Job(seq), run));
        }
        assert!(w.drain(Duration::from_secs(2)));
        let got = ORDER.lock().clone();
        assert_eq!(got, (0..64u64).collect::<Vec<_>>());
        assert!(!w.is_index_pending(0));
        assert!(!w.is_index_pending(1));
        assert!(!w.is_index_pending(2));
        let st = w.inner.state.lock();
        assert_eq!((st.enqueued, st.completed), (64, 64));
    }

    #[test]
    fn pending_index_prevents_reuse_while_worker_is_blocked_without_deadlock() {
        static GATE: AtomicBool = AtomicBool::new(false);
        static ENTERED: AtomicUsize = AtomicUsize::new(0);
        GATE.store(false, SeqCst);
        ENTERED.store(0, SeqCst);
        fn run(block: bool) -> Result<Status, String> {
            if block {
                ENTERED.fetch_add(1, SeqCst);
                while !GATE.load(SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Ok(Status::Suboptimal)
        }
        let mut w = Worker::default();
        assert!(w.enqueue(0, true, run));
        while ENTERED.load(SeqCst) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        // Index 0 is actively being presented; index 1 is free.
        assert!(w.is_index_pending(0));
        assert!(!w.is_index_pending(1));
        // Enqueueing on index 1 does not block the caller even though index 0 is stalled.
        assert!(w.enqueue(1, false, run));
        assert!(w.is_index_pending(1));
        // Short drain times out cleanly instead of deadlocking.
        assert!(!w.drain(Duration::from_millis(10)));
        GATE.store(true, SeqCst);
        assert!(w.drain(Duration::from_secs(2)));
        assert!(!w.is_index_pending(0));
        assert!(!w.is_index_pending(1));
        let (status, err) = w.take_feedback();
        assert_eq!(status, Some(Status::Suboptimal));
        assert!(err.is_none());
    }

    #[test]
    fn smooth_pacing_v2_defaults_off_and_accepts_truthy_values() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false")] { assert!(!smooth_pacing_v2_setting(off)); }
        for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some("True")] { assert!(smooth_pacing_v2_setting(on)); }
    }

    #[test]
    fn lockfree_pending_mask_and_backlog_cap_track_worker_depth() {
        static GATE2: AtomicBool = AtomicBool::new(false);
        static IN2: AtomicUsize = AtomicUsize::new(0);
        GATE2.store(false, SeqCst);
        IN2.store(0, SeqCst);
        fn run(block: bool) -> Result<Status, String> {
            if block {
                IN2.fetch_add(1, SeqCst);
                while !GATE2.load(SeqCst) { std::thread::sleep(Duration::from_millis(1)); }
            }
            Ok(Status::Ok)
        }
        let mut w = Worker::default();
        assert!(!w.has_queued_backlog(MAX_QUEUED_PRESENTS));
        assert!(w.enqueue_mode(2, true, run, true));
        while IN2.load(SeqCst) == 0 { std::thread::sleep(Duration::from_millis(1)); }
        assert!(!w.has_queued_backlog(MAX_QUEUED_PRESENTS));
        assert!(w.enqueue_mode(3, false, run, true));
        assert!(w.has_queued_backlog(MAX_QUEUED_PRESENTS));
        assert_eq!(w.inner.pending_mask.load(Acquire) & ((1 << 2) | (1 << 3)), (1 << 2) | (1 << 3));
        GATE2.store(true, SeqCst);
        assert!(w.drain(Duration::from_secs(2)));
        assert_eq!(w.inner.pending_mask.load(Acquire), 0);
        assert!(!w.has_queued_backlog(MAX_QUEUED_PRESENTS));
    }
}
