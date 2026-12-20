//! `VICTORY_FENCE_ASYNC` (on by default with `VICTORY_VALUE_WAIT_HOLD`, itself on by default, and
//! with the async compute lane; `=0` forces it off): a queue's `Signal` is told to the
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

use crate::queue::Written;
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
#[derive(Clone, Debug)]
struct Due {
    fence: usize,
    value: u64,
    graphics: u64,
    compute: u64,
    /// Bottom-of-pipe writes of a submission (`fence` is 0 then): done in
    /// order with the fences once the GPU has passed it.
    writes: Vec<(u64, Written, usize)>,
    /// `crate::mono::ns` when it was queued (0 until [`push`]).
    pushed_ns: u64,
}

/// How the worker told what it held (`fence_async.*` in `counters-*.json`): `queue_us` = pushed to
/// picked up (the FIFO, and the GPU waits of the dues ahead), `late_n`/`late_us` = dues whose GPU work
/// was already done when the worker got to them (their wait is the FIFO's alone: an upper bound of how
/// late the title was told), `wait_us` = the worker blocked on the GPU timeline (not a latency),
/// `told_us` = set the fence / wrote the labels (events set, held queues kicked), `told_max_us`.
static TIMING: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const T_QUEUE_US: usize = 0;
const T_QUEUE_MAX: usize = 1;
const T_LATE_N: usize = 2;
const T_LATE_US: usize = 3;
const T_WAIT_US: usize = 4;
const T_TOLD_US: usize = 5;
const T_TOLD_MAX: usize = 6;
const T_TOLD_N: usize = 7;

/// `(name, value)` of the timing counters (`fence_async.*`).
pub(crate) fn timing() -> Vec<(&'static str, u64)> {
    let t = |i: usize| TIMING[i].load(Relaxed);
    vec![
        ("told_n", t(T_TOLD_N)),
        ("queue_us", t(T_QUEUE_US)),
        ("queue_max_us", t(T_QUEUE_MAX)),
        ("late_n", t(T_LATE_N)),
        ("late_us", t(T_LATE_US)),
        ("wait_us", t(T_WAIT_US)),
        ("told_us", t(T_TOLD_US)),
        ("told_max_us", t(T_TOLD_MAX)),
    ]
}

static QUEUE: Mutex<VecDeque<Due>> = Mutex::new(VecDeque::new());
static READY: Condvar = Condvar::new();
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static AT_ONCE: AtomicU64 = AtomicU64::new(0);
/// Dues pushed and not yet told by the worker (queued or in its hands). While it is above zero
/// nothing is told "at once": a later value of the same fence, or a later write to the same
/// address, would land first and the worker's older one after it (a value going backwards).
static OUTSTANDING: AtomicU64 = AtomicU64::new(0);

/// Whether work whose points are already complete (`complete`) may be told at the call: only with
/// nothing of an earlier call still waiting in the worker's FIFO (see [`OUTSTANDING`]).
pub(crate) fn tell_at_once(complete: bool, outstanding: u64) -> bool {
    complete && outstanding == 0
}

fn push(mut due: Due) {
    due.pushed_ns = crate::mono::ns();
    let mut q = QUEUE.lock();
    OUTSTANDING.fetch_add(1, Relaxed);
    q.push_back(due);
    drop(q);
    READY.notify_one();
}

/// Whether queue `Signal`s are told late: `VICTORY_FENCE_ASYNC=1`, or, unless
/// it is `0`, whenever submissions are held for in-list waits (`crate::value_hold`: the title counts
/// on its labels and fences to recycle the skinning output and other rings) or the async compute lane is running (two lanes in flight:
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
    // More than one submission in flight (`crate::overlap`): never early.
    if crate::overlap::policy().fence_async {
        return true;
    }
    env.unwrap_or_else(|| crate::list::value_wait_hold() || crate::record::shared_if_open().is_some_and(|s| s.has_async_compute()))
}

/// Queues `fence := value` until the GPU has passed `point` (the signal's work
/// on each lane, `crate::record::xqueue`); `false` when that is already
/// complete (the caller sets the fence now).
pub(crate) fn defer_point(fence: usize, value: u64, point: [u64; 2]) -> bool {
    let Some(shared) = crate::record::shared_if_open() else { return false };
    let [graphics, compute] = point;
    let done = |lane, v: u64| v == 0 || shared.completed_for(lane).is_none_or(|c| c >= v);
    let complete = done(QueueLane::Graphics, graphics) && done(QueueLane::Compute, compute);
    if tell_at_once(complete, OUTSTANDING.load(Relaxed)) {
        AT_ONCE.fetch_add(1, Relaxed);
        return false;
    }
    start_worker();
    push(Due { fence, value, graphics, compute, writes: Vec::new(), pushed_ns: 0 });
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
        let picked = crate::mono::ns();
        let queued_us = picked.saturating_sub(due.pushed_ns) / 1000;
        TIMING[T_QUEUE_US].fetch_add(queued_us, Relaxed);
        TIMING[T_QUEUE_MAX].fetch_max(queued_us, Relaxed);
        if let Some(shared) = crate::record::shared_if_open() {
            let done = |lane, v: u64| v == 0 || shared.completed_for(lane).is_none_or(|c| c >= v);
            if done(QueueLane::Graphics, due.graphics) && done(QueueLane::Compute, due.compute) {
                TIMING[T_LATE_N].fetch_add(1, Relaxed);
                TIMING[T_LATE_US].fetch_add(queued_us, Relaxed);
            }
            // A lost device or an absent lane returns at once (the value is
            // then told anyway, as a lost device advances every fence).
            shared.wait_lane_value(QueueLane::Graphics, due.graphics);
            shared.wait_lane_value(QueueLane::Compute, due.compute);
        }
        let waited = crate::mono::ns();
        TIMING[T_WAIT_US].fetch_add(waited.saturating_sub(picked) / 1000, Relaxed);
        if due.writes.is_empty() {
            crate::fence::set_if_live(due.fence, due.value);
        }
        write_now(due.writes);
        let told_us = crate::mono::ns().saturating_sub(waited) / 1000;
        TIMING[T_TOLD_N].fetch_add(1, Relaxed);
        TIMING[T_TOLD_US].fetch_add(told_us, Relaxed);
        TIMING[T_TOLD_MAX].fetch_max(told_us, Relaxed);
        OUTSTANDING.fetch_sub(1, Relaxed);
    }
}

/// `(deferred, at once)` so far, for the counters.
pub(crate) fn counts() -> (u64, u64) {
    (DEFERRED.load(Relaxed), AT_ONCE.load(Relaxed))
}

/// After the title's `ExecuteCommandLists(lists)` returned: the lists' held
/// bottom-of-pipe writes (`list::defer_write` under `crate::overlap`) are done
/// once the GPU has passed the queue's work so far, in order with the fences
/// (one worker, one FIFO). A queue held behind a `Wait` has no point yet: its
/// writes are done at once, as without the switch.
pub(crate) fn submitted(queue: usize, lists: &[crate::object::This]) {
    let writes = crate::fence_serial::take(lists);
    if writes.is_empty() {
        return;
    }
    if crate::record::xqueue::async_on()
        && let Some(shared) = crate::record::shared_if_open()
    {
        // Submissions of this queue may still be waiting to be issued (`VICTORY_SUBMIT_ASYNC`): the
        // writes follow them, from the release worker, in the queue's own order. `position` would say
        // "busy" and the writes would be done now, before the GPU had anything to do with them.
        shared.xq().run_after(queue, move |point| write_after(point, writes));
        return;
    }
    let point = crate::record::shared_if_open().and_then(|s| s.xq().position(queue));
    match point {
        Some(point) => write_after(point, writes),
        None => write_now(writes),
    }
}

/// Does `writes` once the GPU has passed `point` (a value per lane), in order with the fences.
pub(crate) fn write_after([graphics, compute]: [u64; 2], writes: Vec<(u64, Written, usize)>) {
    let done = |lane, v: u64| {
        v == 0 || crate::record::shared_if_open().is_none_or(|s| s.completed_for(lane).is_none_or(|c| c >= v))
    };
    let complete = done(QueueLane::Graphics, graphics) && done(QueueLane::Compute, compute);
    if tell_at_once(complete, OUTSTANDING.load(Relaxed)) {
        write_now(writes);
        return;
    }
    start_worker();
    push(Due { fence: 0, value: 0, graphics, compute, writes, pushed_ns: 0 });
}

/// Label values the lane was given a write of and the title is not told yet, by address: the GPU's
/// side of a label, for in-list waits (`crate::list::ValueWait`).
static IN_FLIGHT: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

pub(crate) fn note_in_flight(writes: &[(u64, Written, usize)]) {
    let mut m = IN_FLIGHT.lock();
    for &(at, what, _) in writes {
        if let Written::Value(v) = what {
            m.insert(at, v);
        }
    }
}

/// The newest value on its way to `at`, if one is.
pub(crate) fn in_flight(at: u64) -> Option<u64> {
    IN_FLIGHT.lock().get(&at).copied()
}

/// `v` is in memory at `at` now (a newer value on its way stays).
fn landed(at: u64, v: u64) {
    let mut m = IN_FLIGHT.lock();
    if m.get(&at) == Some(&v) {
        m.remove(&at);
    }
}

fn write_now(writes: Vec<(u64, Written, usize)>) {
    for (at, what, bytes) in writes {
        what.write(at as *mut u8, bytes);
        if let Written::Value(v) = what {
            landed(at, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_told_at_once_past_an_earlier_call_still_in_the_fifo() {
        assert!(tell_at_once(true, 0));
        assert!(!tell_at_once(true, 1), "a later value would land before the older one the worker still holds");
        assert!(!tell_at_once(false, 0));
    }

    /// The race the counter closes: two writes to one address, the older still queued, the newer's
    /// points already complete. Without the rule the final word is the older value.
    #[test]
    fn a_complete_later_write_does_not_overtake_an_earlier_queued_one() {
        let mut word = [0u32; 1];
        let at = word.as_mut_ptr() as u64;
        let mut fifo: Vec<Vec<(u64, Written, usize)>> = vec![vec![(at, Written::Value(1), 4)]];
        let newer = vec![(at, Written::Value(2), 4)];
        if tell_at_once(true, fifo.len() as u64) {
            write_now(newer);
        } else {
            fifo.push(newer);
        }
        for w in fifo {
            write_now(w);
        }
        assert_eq!(word[0], 2);
    }

    #[test]
    fn a_label_on_its_way_is_seen_until_its_value_lands() {
        let mut word = [0u32; 1];
        let at = word.as_mut_ptr() as u64;
        note_in_flight(&[(at, Written::Value(7), 4)]);
        note_in_flight(&[(at, Written::Value(8), 4)]);
        assert_eq!(in_flight(at), Some(8));
        write_now(vec![(at, Written::Value(7), 4)]);
        assert_eq!((word[0], in_flight(at)), (7, Some(8)));
        write_now(vec![(at, Written::Value(8), 4)]);
        assert_eq!((word[0], in_flight(at)), (8, None));
    }

    #[test]
    fn a_write_due_carries_its_writes_and_no_fence() {
        let d = Due { fence: 0, value: 0, graphics: 3, compute: 0, writes: vec![(8, Written::Value(1), 4)], pushed_ns: 0 };
        assert!(d.fence == 0 && !d.writes.is_empty());
    }

    #[test]
    fn writes_are_stored_in_order_and_only_when_called() {
        let mut word = [0u32; 1];
        write_now(vec![(word.as_mut_ptr() as u64, Written::Value(5), 4), (word.as_mut_ptr() as u64, Written::Value(9), 4)]);
        assert_eq!(word[0], 9);
    }
}
