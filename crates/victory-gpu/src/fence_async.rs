//! `VICTORY_FENCE_ASYNC=1` (off by default on one lane, on by default with the
//! async compute lane; `=0` forces it off): a queue's `Signal` is told to the
//! title when the GPU has passed the work before it, without blocking the call.
//! "The work before it" is the signal's point (`crate::record::xqueue`): the
//! queue's own submissions and what it waited for, on each lane.
//!
//! Without a host D3D12 a queue `Signal` sets the fence when the title calls it
//! (`queue::signal`), before the GPU has run what was submitted. The title paces
//! itself and reuses transient memory by its fences, so the only thing that has
//! kept it from overwriting data still in flight is the ring's slot wait: the
//! submitting thread cannot record a submission until the previous one has
//! finished on the GPU (one in flight). That is also why deeper rings
//! (`VICTORY_RING_DEPTH`, the rotating-slot experiment of 2026-12-11) are unsafe
//! on their own: with more in flight, an early fence lets the title rewrite
//! what an in-flight submission still reads.
//!
//! `VICTORY_FENCE_SERIALIZE=1` already told fences late, by blocking the
//! `Signal` until both lanes drained (slow by design). Here the `Signal`
//! returns at once; `(fence, value)` is queued with the timeline values both
//! lanes have issued, and a thread (`fence-async`) waits for the GPU to reach
//! them and then sets the fence (events, waiters, `GetCompletedValue`), in
//! order. A signal whose work is already done is set at once, as before. List
//! bottom-of-pipe writes (`list::defer_write`) are still told early.
//!
//! Meant to be measured together with `VICTORY_RING_DEPTH=2`: the title then
//! waits on its own fences, as on the console, and the ring may run ahead.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::{Condvar, Mutex};

use crate::record::QueueLane;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_FENCE_ASYNC").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::warn!("VICTORY_FENCE_ASYNC=1: queue Signals are told when the GPU has passed them");
        }
        on
    })
}

/// A fence to set once the graphics and compute timelines reach their values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Due {
    fence: usize,
    value: u64,
    graphics: u64,
    compute: u64,
}

static QUEUE: Mutex<VecDeque<Due>> = Mutex::new(VecDeque::new());
static READY: Condvar = Condvar::new();
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static AT_ONCE: AtomicU64 = AtomicU64::new(0);

/// Whether queue `Signal`s are told late: `VICTORY_FENCE_ASYNC=1`, or, unless
/// it is `0`, whenever the async compute lane is running (two lanes in flight:
/// the one-in-flight slot wait no longer keeps the title off memory the other
/// lane still reads).
pub(crate) fn wanted() -> bool {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    let env = *ENV.get_or_init(|| match std::env::var("VICTORY_FENCE_ASYNC").ok().as_deref().map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    });
    if env == Some(true) {
        let _ = on();
    }
    env.unwrap_or_else(|| crate::record::shared_if_open().is_some_and(|s| s.has_async_compute()))
}

/// Queues `fence := value` until the GPU has passed `point` (the signal's work
/// on each lane, `crate::record::xqueue`); `false` when that is already
/// complete (the caller sets the fence now).
pub(crate) fn defer_point(fence: usize, value: u64, point: [u64; 2]) -> bool {
    let Some(shared) = crate::record::shared_if_open() else { return false };
    let [graphics, compute] = point;
    let done = |lane, v: u64| v == 0 || shared.completed_for(lane).is_none_or(|c| c >= v);
    if done(QueueLane::Graphics, graphics) && done(QueueLane::Compute, compute) {
        AT_ONCE.fetch_add(1, Relaxed);
        return false;
    }
    start_worker();
    QUEUE.lock().push_back(Due { fence, value, graphics, compute });
    READY.notify_one();
    let n = DEFERRED.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        tracing::info!(deferred = n, at_once = AT_ONCE.load(Relaxed), "fence async: signals told after the GPU so far");
    }
    true
}

fn start_worker() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("fence-async".into()).spawn(worker);
        if let Err(why) = spawned {
            tracing::error!(%why, "fence async: no worker thread; fences queued from now on are never told");
        }
    });
}

fn worker() {
    loop {
        let due = {
            let mut q = QUEUE.lock();
            while q.is_empty() {
                READY.wait(&mut q);
            }
            q.pop_front()
        };
        let Some(due) = due else { continue };
        if let Some(shared) = crate::record::shared_if_open() {
            // A lost device or an absent lane returns at once (the value is
            // then told anyway, as a lost device advances every fence).
            shared.wait_lane_value(QueueLane::Graphics, due.graphics);
            shared.wait_lane_value(QueueLane::Compute, due.compute);
        }
        crate::fence::set_if_live(due.fence, due.value);
    }
}

/// `(deferred, at once)` so far, for the counters.
pub(crate) fn counts() -> (u64, u64) {
    (DEFERRED.load(Relaxed), AT_ONCE.load(Relaxed))
}
