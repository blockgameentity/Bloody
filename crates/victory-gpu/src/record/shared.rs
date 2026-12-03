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

use victory_vulkan::device::Device;
use victory_vulkan::sync::Timeline;

use super::Recorder;

/// How long one sample of a timeline wait runs before the counter is looked
/// at again.
pub(super) const SAMPLE: Duration = Duration::from_secs(2);

/// Submissions, one at a time, across their unlocked wait and their submit.
pub static SUBMITTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// The queue: a [`Recorder`] behind a lock that measures its own contention.
pub struct Shared {
    recorder: parking_lot::Mutex<Recorder>,
    device: Arc<Device>,
}

/// Blocked acquisitions of the queue lock: count, total and longest, in ns.
static BLOCKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Shared {
    pub(super) fn new(recorder: Recorder) -> Shared {
        let device = recorder.ring.shared_device();
        Shared { recorder: parking_lot::Mutex::new(recorder), device }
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
    submission: Option<(u64, String)>,
}

impl SlotWait {
    /// Blocks until the GPU reaches the value, holding nothing but the
    /// timeline.
    pub fn wait(&self) -> Result<(), String> {
        wait_on(&self.timeline, self.value, self.submission.as_ref())
    }
}

impl Recorder {
    /// What a submission of `lists` streams would wait for before recording,
    /// or `None` when its slots are free (or the device is gone).
    pub fn slot_wait(&self, lists: usize) -> Option<SlotWait> {
        if self.lost {
            return None;
        }
        let value = self.slot_values.iter().take(lists).copied().max().filter(|&v| v != 0)?;
        if self.timeline.value().is_ok_and(|at| at >= value) {
            return None;
        }
        Some(SlotWait {
            timeline: Arc::clone(&self.timeline),
            value,
            submission: self.last_submit.clone(),
        })
    }
}

/// Blocks until `timeline` reaches `value`, sampled so a wait that never ends
/// says where the counter is and which submission it is inside.
pub(super) fn wait_on(
    timeline: &Timeline,
    value: u64,
    last_submit: Option<&(u64, String)>,
) -> Result<(), String> {
    let started = Instant::now();
    let mut said = false;
    loop {
        if timeline.wait_up_to(value, SAMPLE)? {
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
                what.as_str()
            }
            _ => "",
        };
        tracing::warn!(
            wanted = value,
            at = timeline.value().unwrap_or(u64::MAX),
            waited_ms = started.elapsed().as_millis() as u64,
            submission = stuck,
            "still waiting for a timeline value"
        );
    }
}
