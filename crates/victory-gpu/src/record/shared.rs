//! The process's queue lock, and the waits that must not happen under it.
//!
//! Every thread that touches the device takes this lock: a submission, a
//! pipeline build, a texture upload, a screenshot. A submission used to wait
//! for the GPU *inside* it -- a ring slot is only re-recorded once its last
//! submission has been reached -- so one slow frame on the card held every
//! one of those threads, and a stalled run showed a single driver thread
//! busy and the title's threads all parked behind one lock.
//!
//! So the GPU wait is taken out of the lock: [`Recorder::slot_wait`] says
//! what a submission of `n` lists would wait for, [`SlotWait::wait`] waits
//! for it holding only the timeline, and submissions are kept in order by a
//! mutex of their own ([`SUBMITTING`]) so the slots cannot change between the
//! wait and the submit. [`Shared::lock`] counts what is left: the time a
//! thread spends blocked on the queue lock, reported by
//! [`contention_line`].
//!
//! And the lock is taken by submissions only. The other threads asked it for
//! the *device* (a pipeline build, a texture's image, a mirror, a screenshot)
//! and held it, translation and `vkCreateGraphicsPipelines` included, for
//! nothing: [`Shared::device`] answers without it. What the device does own
//! that needs a host lock, the `VkQueue`, has its own
//! (`Device::queue_access`), taken inside each call that submits, waits or
//! presents.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use victory_vulkan::command::Sem;
use victory_vulkan::device::Device;
use victory_vulkan::sync::Timeline;

use super::Recorder;
use super::submit2::{QueueLane, async_compute_enabled};
use super::xqueue::Live;

/// The cross-queue model for the title's submissions (`super::xqueue`).
pub(crate) type Xq = Live<crate::queue_issue::Pending>;

/// How long one sample of a timeline wait runs before the counter is looked
/// at again.
pub(super) const SAMPLE: Duration = Duration::from_secs(2);

/// Direct (graphics) queue submissions, one at a time, across unlocked wait
/// and submit.
pub static SUBMITTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// Async compute queue submissions, one at a time, completely independent of
/// [`SUBMITTING`] so compute recording and submission never block on graphics.
pub static COMPUTE_SUBMITTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

static SUBMITTING_STAT: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("submitting");
static COMPUTE_SUBMITTING_STAT: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("compute_submitting");
static COMPUTE_RECORDER_STAT: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("recorder_compute");

/// [`SUBMITTING`], locked: a wait is counted (`lock.submitting.*`) and, with `VICTORY_CRIT_PATH`, a span.
pub fn lock_submitting() -> parking_lot::MutexGuard<'static, ()> {
    SUBMITTING_STAT.lock(&SUBMITTING)
}

/// [`COMPUTE_SUBMITTING`], locked, counted the same way.
pub fn lock_compute_submitting() -> parking_lot::MutexGuard<'static, ()> {
    COMPUTE_SUBMITTING_STAT.lock(&COMPUTE_SUBMITTING)
}

/// The process's Vulkan submission state: primary graphics [`Recorder`],
/// optional async compute [`Recorder`] on `Device::compute_family()`, lock-free
/// timeline handles, and the cross-queue model (`super::xqueue`).
pub struct Shared {
    recorder: parking_lot::Mutex<Recorder>,
    compute: Option<parking_lot::Mutex<Recorder>>,
    graphics_timeline: Arc<Timeline>,
    compute_timeline: Option<Arc<Timeline>>,
    xq: Xq,
    device: Arc<Device>,
}

/// Blocked acquisitions of the queue lock: count, total and longest, in ns.
static BLOCKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Shared {
    pub(super) fn new(recorder: Recorder) -> Shared {
        let device = recorder.ring.shared_device();
        victory_shader::rt_sites::cut::listed::set_position_fetch(device.extensions.ray_tracing.position_fetch);
        let graphics_timeline = recorder.timeline_arc();
        let (compute, compute_timeline) =
            if async_compute_enabled() && device.has_async_compute() {
                match Recorder::new_compute(Arc::clone(&device), recorder.slots() as u32) {
                    Ok(comp) => {
                        let tl = comp.timeline_arc();
                        tracing::info!(
                            graphics_family = device.graphics_family(),
                            compute_family = device.compute_family(),
                            dedicated_family = device.has_dedicated_compute_family(),
                            slots = comp.slots(),
                            "async compute recorder ring initialized"
                        );
                        (Some(parking_lot::Mutex::new(comp)), Some(tl))
                    }
                    Err(e) => {
                        tracing::warn!(
                            %e,
                            "async compute recorder ring unavailable; falling back to graphics queue"
                        );
                        (None, None)
                    }
                }
            } else {
                (None, None)
            };
        if let Some(tl) = &compute_timeline {
            victory_vulkan::stats::watch_compute(Arc::clone(tl));
        }
        let has_compute = compute.is_some();
        let holds = super::xqueue::holds_wanted(has_compute);
        if holds {
            tracing::info!(compute_lane = has_compute, "xqueue: a queue Wait before its Signal holds the queue's later work");
        }
        Shared {
            recorder: parking_lot::Mutex::new(recorder),
            compute,
            graphics_timeline,
            compute_timeline,
            xq: {
                let xq = Live::new(holds, crate::queue_issue::issue_released, crate::queue_issue::tell_fence);
                if super::xqueue::fuse_wanted() {
                    xq.drain_coalesce_with(super::xqueue::fuse_coalesce);
                } else if super::xqueue::drain_coalesce_wanted() {
                    xq.drain_coalesce_with(super::xqueue::drain_coalesce);
                }
                if crate::ahead::wanted() {
                    xq.look_ahead_with(crate::ahead::look);
                }
                if has_compute && super::submit2::async_compute_fast_enabled() {
                    xq.enable_dual_workers();
                    tracing::info!("xqueue: dual graphics+compute workers enabled (VICTORY_ASYNC_COMPUTE_FAST=1)");
                }
                xq
            },
            device,
        }
    }

    /// Whether a dedicated async compute [`Recorder`] ring is active.
    pub fn has_async_compute(&self) -> bool {
        self.compute.is_some()
    }

    /// The cross-queue model of the title's queues (`super::xqueue`).
    pub(crate) fn xq(&self) -> &Xq {
        &self.xq
    }

    /// Builds a [`Sem`] waiting on `lane`'s timeline at `value` without taking
    /// either recorder lock.
    pub fn wait_sem(&self, lane: QueueLane, value: u64) -> Option<Sem> {
        if value == 0 {
            return None;
        }
        let tl = match lane {
            QueueLane::Graphics => Some(&self.graphics_timeline),
            QueueLane::Compute => self.compute_timeline.as_ref(),
        }?;
        Some(Sem::timeline(tl.handle(), value))
    }

    /// Raw `VkSemaphore` of `lane`'s timeline (0 = no such lane): the sparse window's bind queue
    /// waits on it ([`victory_vulkan::sparse_window::order`]).
    pub fn lane_semaphore_raw(&self, lane: QueueLane) -> u64 {
        use ash::vk::Handle;
        match lane {
            QueueLane::Graphics => Some(&self.graphics_timeline),
            QueueLane::Compute => self.compute_timeline.as_ref(),
        }
        .map_or(0, |t| t.handle().as_raw())
    }

    /// Queries the GPU-completed timeline counter of `lane` without taking
    /// either recorder lock.
    pub fn completed_for(&self, lane: QueueLane) -> Option<u64> {
        let tl = match lane {
            QueueLane::Graphics => Some(&self.graphics_timeline),
            QueueLane::Compute => self.compute_timeline.as_ref(),
        }?;
        tl.value().ok()
    }

    /// [`Self::wait_lane_value`] for at most `limit`: whether the lane reached `value` (a service thread
    /// must not wait on the GPU for good).
    pub fn wait_lane_value_for(&self, lane: QueueLane, value: u64, limit: Duration) -> bool {
        if value == 0 {
            return true;
        }
        let tl = match lane {
            QueueLane::Graphics => Some(&self.graphics_timeline),
            QueueLane::Compute => self.compute_timeline.as_ref(),
        };
        tl.is_none_or(|tl| tl.wait_up_to(value, limit).unwrap_or(true))
    }

    /// Blocks until `lane`'s timeline reaches `value` (0 = nothing to wait for), holding no
    /// recorder lock and not the queue lock. A lost device or an absent lane returns at once.
    pub fn wait_lane_value(&self, lane: QueueLane, value: u64) {
        if value == 0 {
            return;
        }
        let tl = match lane {
            QueueLane::Graphics => Some(&self.graphics_timeline),
            QueueLane::Compute => self.compute_timeline.as_ref(),
        };
        if let Some(tl) = tl {
            let _ = wait_on(tl, value, None);
        }
    }

    /// Blocks until `lane`'s timeline reaches its `need` (0 = that lane is not waited on), or the
    /// `wake` timeline reaches `wake_value`, or `limit` passes (`fence_async`: one waiter on both
    /// lanes, so a point that is done is never behind another lane's unfinished one). `Err` = the
    /// device is lost; an absent lane is never waited on.
    pub fn wait_lanes_any(&self, need: [u64; 2], wake: &Timeline, wake_value: u64, limit: Duration) -> Result<bool, String> {
        let mut items = [(wake, wake_value); 3];
        let mut n = 0;
        if need[0] != 0 {
            items[n] = (&self.graphics_timeline, need[0]);
            n += 1;
        }
        if need[1] != 0
            && let Some(tl) = self.compute_timeline.as_ref()
        {
            items[n] = (tl, need[1]);
            n += 1;
        }
        items[n] = (wake, wake_value);
        n += 1;
        Timeline::wait_any(&items[..n], limit)
    }

    /// Locks the async compute [`Recorder`] (independent of [`Self::lock`]).
    pub fn lock_compute(&self) -> Option<parking_lot::MutexGuard<'_, Recorder>> {
        self.compute.as_ref().map(|m| COMPUTE_RECORDER_STAT.lock(m))
    }

    /// Before a present on `queue_id`: waits (bounded) for a backlog held
    /// behind a `Wait`, then orders the graphics queue after the compute work
    /// the queue follows, without blocking the CPU on the GPU.
    pub fn sync_present_compute(&self, queue_id: usize) {
        self.order_present(self.xq.present(queue_id));
    }

    /// [`sync_present_compute`](Self::sync_present_compute) from a callback that already runs in
    /// queue order (the async present): no backlog wait, which would wait on the callback itself.
    pub fn sync_present_compute_in_order(&self, queue_id: usize) {
        self.order_present(self.xq.present_in_order(queue_id));
    }

    fn order_present(&self, val: u64) {
        let Some(compute_tl) = self.compute_timeline.as_ref() else {
            return;
        };
        if val == 0 {
            return;
        }
        if let Err(e) = compute_tl.queue_wait_on_graphics(&self.device, val) {
            tracing::warn!(%e, val, "present async compute sync wait failed");
        } else {
            self.xq.note_lane_waited(QueueLane::Graphics, val);
        }
    }

    /// The device, without the queue lock.
    ///
    /// Almost everything that wants "the queue" wants this: a pipeline
    /// build, an image, a mirror, a mapped-texture refresh. A `Device` is
    /// immutable after creation and `ash`'s calls on it are thread-safe;
    /// the one thing it owns that is not, the `VkQueue`, is guarded by
    /// [`Device::queue_access`] inside every call that uses it. So reaching
    /// the device never needs the recorder (the ring, the slot values, the
    /// timeline), which is what [`lock`](Self::lock) is for.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The device as a shared handle, for a window's presenter that has to
    /// keep the instance alive as long as its swapchain.
    pub fn device_arc(&self) -> Arc<Device> {
        Arc::clone(&self.device)
    }

    /// The recorder, locked: the ring, the slot values and the timeline,
    /// which a submission changes. A lock that is free is taken at once and
    /// costs nothing to count; one that is held is timed.
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, Recorder> {
        if let Some(guard) = self.recorder.try_lock() {
            return guard;
        }
        let _crit = crate::critspan::LOCK_RECORDER.span();
        let started = Instant::now();
        let guard = self.recorder.lock();
        let ns = started.elapsed().as_nanos() as u64;
        BLOCKED[0].fetch_add(1, Relaxed);
        BLOCKED[1].fetch_add(ns, Relaxed);
        BLOCKED[2].fetch_max(ns, Relaxed);
        guard
    }
}

/// `(blocked acquisitions, total ms, longest ms)` of the queue lock so far.
pub fn contention() -> (u64, f64, f64) {
    let ms = |at: usize| BLOCKED[at].load(Relaxed) as f64 / 1e6;
    (BLOCKED[0].load(Relaxed), ms(1), ms(2))
}

/// One log line of [`contention`], at most every few seconds (the caller is
/// the submission path, which runs every frame).
pub fn contention_line() {
    static LAST: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
    let mut last = LAST.lock();
    if last.is_some_and(|at| at.elapsed() < Duration::from_secs(5)) {
        return;
    }
    *last = Some(Instant::now());
    let (blocked, total_ms, longest_ms) = contention();
    tracing::info!(blocked, total_ms, longest_ms, "the queue lock so far");}

/// What a submission has to wait for before it may re-record its slots.
pub struct SlotWait {
    timeline: Arc<Timeline>,
    value: u64,
    submission: Option<(u64, Arc<super::hang_list::Stuck>)>,
}

impl SlotWait {
    /// The timeline value this wait targets.
    #[inline]
    pub fn value(&self) -> u64 {
        self.value
    }

    /// Blocks until the GPU reaches the value, holding nothing but the
    /// timeline.
    pub fn wait(&self) -> Result<(), String> {
        wait_on(&self.timeline, self.value, self.submission.as_ref())
    }

    /// Blocks until the GPU reaches the value, skipping the redundant initial
    /// `vkGetSemaphoreCounterValue` call since `slot_wait` just observed
    /// `current < value`. Rolls back to [`Self::wait`] with
    /// `VICTORY_SLOT_WAIT_DIRECT=0`.
    pub fn wait_direct(&self, device: &Device) -> Result<(), String> {
        if !slot_wait_direct_on() {
            return self.wait();
        }
        wait_on_direct(device, &self.timeline, self.value, self.submission.as_ref())
    }
}

/// Thread-local proof that `slot_wait` (or `wait_direct`) already observed the
/// recorder's timeline at or above `value` for up to `lists` streams while `next`
/// remained unchanged, so `execute_streams_with_waits` skips a duplicate
/// `vkGetSemaphoreCounterValue` call under `VICTORY_SUBMIT_FAST_V2=1`.
#[derive(Clone, Copy)]
struct VerifiedSlot {
    recorder: usize,
    next: u64,
    lists: usize,
    value: u64,
}

thread_local! {
    static VERIFIED_SLOT: std::cell::Cell<Option<VerifiedSlot>> = const { std::cell::Cell::new(None) };
}

/// RAII guard clearing [`VERIFIED_SLOT`] on scope exit or panic.
pub(crate) struct VerifiedSlotGuard;

impl Drop for VerifiedSlotGuard {
    #[inline]
    fn drop(&mut self) {
        VERIFIED_SLOT.set(None);
    }
}

#[inline]
fn take_verified_raw(recorder: usize, next: u64, lists: usize, max_used: u64) -> bool {
    let Some(v) = VERIFIED_SLOT.replace(None) else {
        return false;
    };
    v.recorder == recorder && v.next == next && lists <= v.lists && max_used <= v.value
}

/// Consumes the thread-local verified-slot proof for `recorder`.
#[inline]
pub(super) fn take_verified_slot(recorder: &Recorder, lists: usize, max_used: u64) -> bool {
    take_verified_raw(recorder as *const Recorder as usize, recorder.next, lists, max_used)
}

/// `VICTORY_SLOT_WAIT_DIRECT=0` restores the duplicate `timeline.value()` poll before `vkWaitSemaphores`.
#[inline]
pub(super) fn slot_wait_direct_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_slot_wait_direct(&ON),
    }
}

#[cold]
fn init_slot_wait_direct(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = slot_wait_direct_with(std::env::var("VICTORY_SLOT_WAIT_DIRECT").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

pub(super) fn slot_wait_direct_with(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off" | "false"))
}

impl Recorder {
    /// What a submission of `lists` streams would wait for before recording,
    /// or `None` when its slots are free (or the device is gone).
    pub fn slot_wait(&self, lists: usize) -> Option<SlotWait> {
        self.slot_wait_verified(lists).err()
    }

    /// Like [`Self::slot_wait`], returning the verified timeline value when no
    /// wait is needed (`Ok(value)` with `value == 0` when nothing needs waiting)
    /// so `VICTORY_SUBMIT_FAST_V2=1` can skip a duplicate counter query in
    /// `execute_streams_with_waits`.
    pub fn slot_wait_verified(&self, lists: usize) -> Result<u64, SlotWait> {
        if self.lost {
            return Ok(0);
        }
        let value = self.next_wait_value(lists);
        if value == 0 {
            return Ok(0);
        }
        if self.timeline.value().is_ok_and(|at| at >= value) {
            return Ok(value);
        }
        Err(SlotWait {
            timeline: Arc::clone(&self.timeline),
            value,
            submission: self.last_submit.clone(),
        })
    }

    /// Records a thread-local proof that `self`'s timeline has already reached
    /// `value` for submissions of up to `lists` streams at the current `self.next`.
    #[inline]
    pub(crate) fn guard_verified_slot(&self, lists: usize, value: u64) -> VerifiedSlotGuard {
        VERIFIED_SLOT.set(Some(VerifiedSlot {
            recorder: self as *const Recorder as usize,
            next: self.next,
            lists,
            value,
        }));
        VerifiedSlotGuard
    }
}

/// Blocks until `timeline` reaches `value`, sampled so a wait that never ends
/// says where the counter is and which submission it is inside.
pub(super) fn wait_on(
    timeline: &Timeline,
    value: u64,
    last_submit: Option<&(u64, Arc<super::hang_list::Stuck>)>,
) -> Result<(), String> {
    wait_on_loop(value, last_submit, timeline, || timeline.wait_up_to(value, SAMPLE))
}

/// Same as [`wait_on`], but calls `vkWaitSemaphores` directly on the first
/// iteration without re-querying `vkGetSemaphoreCounterValue`.
fn wait_on_direct(
    device: &Device,
    timeline: &Timeline,
    value: u64,
    last_submit: Option<&(u64, Arc<super::hang_list::Stuck>)>,
) -> Result<(), String> {
    let sem = timeline.handle();
    let nanos = u64::try_from(SAMPLE.as_nanos()).unwrap_or(u64::MAX);
    wait_on_loop(value, last_submit, timeline, || {
        let info = ash::vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&sem))
            .values(std::slice::from_ref(&value));
        // SAFETY: `sem` belongs to `timeline` (live for the wait) and `info`
        // borrows locals that outlive the call.
        match unsafe { device.device().wait_semaphores(&info, nanos) } {
            Ok(()) => Ok(true),
            Err(ash::vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(format!("vkWaitSemaphores: {e}")),
        }
    })
}

fn wait_on_loop(
    value: u64,
    last_submit: Option<&(u64, Arc<super::hang_list::Stuck>)>,
    timeline: &Timeline,
    mut wait_step: impl FnMut() -> Result<bool, String>,
) -> Result<(), String> {
    let _budget = crate::counters::time(crate::counters::Stage::TimelineWait);
    let started = Instant::now();
    let mut said = false;
    loop {
        if wait_step()? {
            let waited = started.elapsed();
            if waited > SAMPLE {
                tracing::warn!(
                    wanted = value,
                    after_ms = waited.as_millis() as u64,
                    "the queue reached the value it was waiting for"
                );
            }
            return Ok(());
        }
        // The value is reached in order, so the submission it names is the
        // one the GPU is inside: said once.
        let stuck = match last_submit {
            Some((v, what)) if *v == value && !said => {
                said = true;
                what.report(value)
            }
            _ => String::new(),
        };
        tracing::warn!(
            wanted = value,
            at = timeline.value().unwrap_or(u64::MAX),
            waited_ms = started.elapsed().as_millis() as u64,
            submission = stuck.as_str(),
            "still waiting for a timeline value"
        );
    }
}

#[cfg(test)]
mod slot_wait_tests {
    use super::{VERIFIED_SLOT, VerifiedSlot, VerifiedSlotGuard, slot_wait_direct_with, take_verified_raw};

    #[test]
    fn slot_wait_direct_defaults_on_with_zero_rollback() {
        assert!(slot_wait_direct_with(None));
        assert!(slot_wait_direct_with(Some("1")));
        assert!(!slot_wait_direct_with(Some("0")));
        assert!(!slot_wait_direct_with(Some(" off ")));
        assert!(!slot_wait_direct_with(Some("false")));
    }

    #[test]
    fn verified_slot_requires_exact_recorder_next_and_bounds() {
        VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        assert!(take_verified_raw(0x100, 7, 4, 42));
        // Consumed after one take.
        assert!(!take_verified_raw(0x100, 7, 1, 0));

        // Smaller list count and lower max_used are covered by the proof.
        VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        assert!(take_verified_raw(0x100, 7, 2, 40));

        // Mismatched recorder, next, lists, or max_used must refuse and clear.
        VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        assert!(!take_verified_raw(0x200, 7, 2, 40));
        VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        assert!(!take_verified_raw(0x100, 8, 2, 40));
        VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        assert!(!take_verified_raw(0x100, 7, 5, 40));
        VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        assert!(!take_verified_raw(0x100, 7, 4, 43));

        // Guard drop clears even if never consumed.
        {
            let _g = VerifiedSlotGuard;
            VERIFIED_SLOT.set(Some(VerifiedSlot { recorder: 0x100, next: 7, lists: 4, value: 42 }));
        }
        assert!(!take_verified_raw(0x100, 7, 4, 42));
    }
}
