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
//! lanes have issued, and a thread (`fence-async`, [`engine`]) waits for the GPU to reach
//! them and then sets the fence (events, waiters, `GetCompletedValue`). A signal whose work is
//! already done is set at once, as before. List bottom-of-pipe writes (`list::defer_write`) are
//! still told early.
//!
//! **Told as soon as its own point passes (`VICTORY_FENCE_ASYNC_OOO`, default on; `=0` = the old
//! FIFO order).** The worker used to take dues in push order and block on each one's points, so a due
//! whose GPU work had finished waited behind an earlier one that had not (w195: mean 4.2 ms late,
//! 31,418 of 52,186 already complete when picked up). It now tells every due whose points are done at
//! each wake, holding back only a due behind an earlier one of the same fence or the same bytes
//! ([`engine::Keys`]): a fence's values and a label's writes stay in order.
//!
//! Meant to be measured together with `VICTORY_RING_DEPTH=2`: the title then
//! waits on its own fences, as on the console, and the ring may run ahead.

mod engine;
#[cfg(test)]
mod engine_tests;
pub(crate) mod wake_v2;
#[cfg(test)]
mod wake_v2_tests;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use parking_lot::Mutex;
use victory_vulkan::sync::Timeline;

use crate::queue::Written;
use crate::record::QueueLane;
use engine::{Due, Engine, Gpu, Write};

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

/// `VICTORY_FENCE_ASYNC_OOO` (default on, `=0` = told in push order, each behind the GPU's point of the
/// one before it).
fn ooo() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_FENCE_ASYNC_OOO").is_ok_and(|v| v.trim() == "0"))
}

/// `VICTORY_FENCE_ASYNC_SMART_WAKE` (default on; `=0|off|false` disables): skip waking the worker
/// out of `vkWaitSemaphores(ANY)` when a newly pushed due cannot complete before `waiting_need`.
fn smart_wake() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VICTORY_FENCE_ASYNC_SMART_WAKE")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// The real GPU: the graphics and compute timelines of [`crate::record::shared_if_open`] and a
/// private wake timeline.
struct RealGpu {
    /// `None` when it could not be made: the worker then polls (200 us).
    wake: Option<Timeline>,
}

impl RealGpu {
    fn new(shared: &crate::record::Shared) -> RealGpu {
        let wake = match Timeline::new(shared.device()) {
            Ok(t) => Some(t),
            Err(why) => {
                tracing::warn!(%why, "fence async: no wake timeline; the worker polls every 200 us");
                None
            }
        };
        RealGpu { wake }
    }
}

impl Gpu for RealGpu {
    fn completed(&self) -> [u64; 2] {
        let Some(shared) = crate::record::shared_if_open() else { return [u64::MAX; 2] };
        // An absent lane or a lost device counts as complete (the value is then told anyway).
        let of = |lane| shared.completed_for(lane).unwrap_or(u64::MAX);
        [of(QueueLane::Graphics), of(QueueLane::Compute)]
    }

    fn wait_any(&self, need: [u64; 2], wake_target: u64, limit: Duration) -> Result<(), ()> {
        let Some(shared) = crate::record::shared_if_open() else { return Err(()) };
        match &self.wake {
            Some(wake) => shared.wait_lanes_any(need, wake, wake_target, limit).map(|_| ()).map_err(|_| ()),
            None => {
                let lane = if need[0] != 0 { QueueLane::Graphics } else { QueueLane::Compute };
                let v = if need[0] != 0 { need[0] } else { need[1] };
                shared.wait_lane_value_for(lane, v, Duration::from_micros(200));
                Ok(())
            }
        }
    }

    fn wake(&self, value: u64) {
        if let Some(wake) = &self.wake {
            let _ = wake.signal_host(value);
        }
    }
}

static ENGINE: OnceLock<Engine<RealGpu>> = OnceLock::new();
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static AT_ONCE: AtomicU64 = AtomicU64::new(0);

/// What the worker does with a due: the fence's value (or the label writes), in the order given.
fn tell(due: Due) {
    // The GPU has passed this work: what a thread waiting on the value learns here is a fence publication.
    victory_core::critpath::fence_publication(|| {
        if due.writes.is_empty() {
            crate::fence::set_if_live(due.fence, due.value);
        }
        write_now(due.writes);
    });
}

/// `VICTORY_FENCE_WAKE_V2`: coalesces redundant pure-fence dues targeting the same fence within one
/// batch, publishes inside a single `fence_publication` scope, and wakes address-keyed waiters.
fn tell_batch_v2(batch: Vec<Due>) {
    let (batch, coalesced) = wake_v2::coalesce_fence_dues(batch);
    if coalesced > 0 {
        wake_v2::STATS.coalesced_fences.fetch_add(coalesced, Relaxed);
    }
    let hub = wake_v2::hub();
    victory_core::critpath::fence_publication(|| {
        for due in batch {
            if due.writes.is_empty() {
                if crate::fence::set_if_live(due.fence, due.value) {
                    hub.notify_fence(due.fence);
                }
            } else {
                write_now(due.writes);
            }
        }
    });
}

/// Whether `VICTORY_FENCE_WAKE_V2` is enabled (cached `AtomicU8`, default OFF).
#[inline]
pub(crate) fn wake_v2_on() -> bool {
    wake_v2::enabled()
}

/// Blocks until `pred()` returns `true` or `timeout` elapses, waking immediately when a label
/// write lands at `addr` (under `VICTORY_FENCE_WAKE_V2=1`). Returns `true` if `pred()` is met.
#[inline]
pub(crate) fn wait_for_value(addr: u64, timeout: Duration, pred: impl FnMut() -> bool) -> bool {
    wake_v2::hub().wait_until_met(addr, timeout, pred) == wake_v2::WaitOutcome::Met
}

/// The engine, made (and its worker started) once the queues exist; `None` before.
fn engine() -> Option<&'static Engine<RealGpu>> {
    let shared = crate::record::shared_if_open()?;
    let engine = ENGINE.get_or_init(|| {
        let v2 = wake_v2::enabled();
        let batch_fn = v2.then(|| Box::new(tell_batch_v2) as engine::TellBatch);
        Engine::with_options(RealGpu::new(shared), ooo(), smart_wake(), v2, Box::new(tell), batch_fn)
    });
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("fence-async".into()).spawn(|| {
            if let Some(engine) = ENGINE.get() {
                engine.run();
            }
        });
        if let Err(why) = spawned {
            tracing::error!(%why, "fence async: no worker thread; fences queued from now on are never told");
        }
    });
    Some(engine)
}

/// `(name, value)` of the timing counters (`fence_async.*`).
pub(crate) fn timing() -> Vec<(&'static str, u64)> {
    let mut out = ENGINE.get().map_or_else(|| engine::Timing::default().counters(), |e| e.timing.counters());
    out.extend(wake_v2::STATS.counters());
    out
}

/// Whether work on `fence` / `writes` whose points are complete (`complete`) may be told at the call:
/// only with nothing of an earlier call that it must follow still waiting for the worker (a later
/// value of the same fence, or a later write to the same address, would land first and the worker's
/// older one after it: a value going backwards).
fn told_at_once(complete: bool, fence: usize, writes: &[Write]) -> bool {
    tell_at_once(complete, if complete && !ENGINE.get().is_none_or(|e| e.at_once_ok(fence, writes)) { 1 } else { 0 })
}

/// Whether work whose points are already complete (`complete`) may be told at the call: only with
/// nothing it must follow still waiting in the worker (`outstanding`).
pub(crate) fn tell_at_once(complete: bool, outstanding: u64) -> bool {
    complete && outstanding == 0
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

/// Whether the GPU has passed `point` (a value per lane).
fn complete(point: [u64; 2]) -> bool {
    let Some(shared) = crate::record::shared_if_open() else { return true };
    let done = |lane, v: u64| v == 0 || shared.completed_for(lane).is_none_or(|c| c >= v);
    done(QueueLane::Graphics, point[0]) && done(QueueLane::Compute, point[1])
}

/// Queues `fence := value` until the GPU has passed `point` (the signal's work
/// on each lane, `crate::record::xqueue`); `false` when that is already
/// complete (the caller sets the fence now).
pub(crate) fn defer_point(fence: usize, value: u64, point: [u64; 2]) -> bool {
    if crate::record::shared_if_open().is_none() {
        return false;
    }
    if told_at_once(complete(point), fence, &[]) {
        AT_ONCE.fetch_add(1, Relaxed);
        return false;
    }
    let Some(engine) = engine() else { return false };
    engine.push(Due { fence, value, graphics: point[0], compute: point[1], writes: Vec::new(), pushed_ns: 0 });
    let n = DEFERRED.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        tracing::info!(deferred = n, at_once = AT_ONCE.load(Relaxed), "fence async: signals told after the GPU so far");
    }
    true
}

/// `(deferred, at once)` so far, for the counters.
pub(crate) fn counts() -> (u64, u64) {
    (DEFERRED.load(Relaxed), AT_ONCE.load(Relaxed))
}

/// After the title's `ExecuteCommandLists(lists)` returned: the lists' held
/// bottom-of-pipe writes (`list::defer_write` under `crate::overlap`) are done
/// once the GPU has passed the queue's work so far, in order with the fences
/// that name the same bytes. A queue held behind a `Wait` has no point yet: its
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

/// Does `writes` once the GPU has passed `point` (a value per lane), in order with earlier writes of the same bytes.
pub(crate) fn write_after(point: [u64; 2], writes: Vec<Write>) {
    if told_at_once(complete(point), 0, &writes) {
        write_now(writes);
        return;
    }
    let Some(engine) = engine() else {
        write_now(writes);
        return;
    };
    engine.push(Due { fence: 0, value: 0, graphics: point[0], compute: point[1], writes, pushed_ns: 0 });
}

/// Label values the lane was given a write of and the title is not told yet, by address: the GPU's
/// side of a label, for in-list waits (`crate::list::ValueWait`). Stored as a per-address FIFO of
/// `(value, wide)` so repeated values do not drop a newer pending write and a 32-bit write keeps
/// memory's high half for a 64-bit reader.
type InFlightQueue = std::collections::VecDeque<(u64, bool)>;
static IN_FLIGHT: Mutex<std::collections::BTreeMap<u64, InFlightQueue>> = Mutex::new(std::collections::BTreeMap::new());
static IN_FLIGHT_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static IN_FLIGHT_V2: OnceLock<wake_v2::ShardedInFlight> = OnceLock::new();

#[inline]
fn in_flight_v2() -> &'static wake_v2::ShardedInFlight {
    IN_FLIGHT_V2.get_or_init(wake_v2::ShardedInFlight::new)
}

pub(crate) fn note_in_flight(writes: &[Write]) {
    if wake_v2::enabled() {
        in_flight_v2().note(writes);
        return;
    }
    if !writes.iter().any(|&(_, what, _)| matches!(what, Written::Value(_))) {
        return;
    }
    let mut m = IN_FLIGHT.lock();
    for &(at, what, bytes) in writes {
        if let Written::Value(v) = what {
            let wide = bytes == 8;
            let val = if wide { v } else { v & 0xFFFF_FFFF };
            m.entry(at).or_default().push_back((val, wide));
        }
    }
    IN_FLIGHT_LEN.store(m.len(), std::sync::atomic::Ordering::Release);
}

/// The newest value on its way to `at`, if one is.
#[cfg(test)]
#[inline]
pub(crate) fn in_flight(at: u64) -> Option<u64> {
    in_flight_for(at, true)
}

/// The newest value on its way to `at` as seen by a reader of width `ask_wide` (8 bytes if true,
/// 4 bytes if false). A 32-bit in-flight write preserves memory's high 32 bits for a 64-bit read.
#[inline]
pub(crate) fn in_flight_for(at: u64, ask_wide: bool) -> Option<u64> {
    let (v, written_wide) = if wake_v2::enabled() {
        IN_FLIGHT_V2.get()?.get_raw(at)?
    } else {
        if IN_FLIGHT_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return None;
        }
        IN_FLIGHT.lock().get(&at)?.back().copied()?
    };
    if !ask_wide {
        Some(v & 0xFFFF_FFFF)
    } else if written_wide {
        Some(v)
    } else {
        let mut hi = [0u8; 4];
        let upper = if crate::host_read::read_value(at.wrapping_add(4), &mut hi) {
            u64::from(u32::from_le_bytes(hi)) << 32
        } else {
            0
        };
        Some(upper | (v & 0xFFFF_FFFF))
    }
}

fn write_now(writes: Vec<Write>) {
    let v2 = wake_v2::enabled();
    let mut landed_vals: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
    for (at, what, bytes) in writes {
        what.write(at as *mut u8, bytes);
        if let Written::Value(v) = what {
            let val = if bytes == 8 { v } else { v & 0xFFFF_FFFF };
            landed_vals.push((at, val));
        }
    }
    if !landed_vals.is_empty() {
        if v2 {
            if let Some(sharded) = IN_FLIGHT_V2.get() {
                sharded.pop_landed(&landed_vals);
            }
            let hub = wake_v2::hub();
            for &(at, _) in &landed_vals {
                hub.notify_addr(at);
            }
        } else if IN_FLIGHT_LEN.load(std::sync::atomic::Ordering::Acquire) != 0 {
            let mut m = IN_FLIGHT.lock();
            for (at, v) in landed_vals {
                if let Some(q) = m.get_mut(&at)
                    && q.front().is_some_and(|&(fv, _)| fv == v)
                {
                    q.pop_front();
                    if q.is_empty() {
                        m.remove(&at);
                    }
                }
            }
            IN_FLIGHT_LEN.store(m.len(), std::sync::atomic::Ordering::Release);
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
        let mut fifo: Vec<Vec<Write>> = vec![vec![(at, Written::Value(1), 4)]];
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
        let mut word = [0u32; 2];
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
    fn duplicate_in_flight_writes_stay_visible_until_the_last_lands() {
        let mut word = [0u32; 2];
        let at = word.as_mut_ptr() as u64;
        note_in_flight(&[(at, Written::Value(5), 4)]);
        note_in_flight(&[(at, Written::Value(5), 4)]);
        write_now(vec![(at, Written::Value(5), 4)]);
        assert_eq!(in_flight_for(at, false), Some(5), "second pending write of 5 must remain visible");
        write_now(vec![(at, Written::Value(5), 4)]);
        assert_eq!(in_flight_for(at, false), None);
    }

    #[test]
    fn a_32_bit_in_flight_write_keeps_memory_high_half_for_a_64_bit_reader() {
        let mut words = [0x1111_2222u32, 0xAAAA_BBBBu32];
        let at = words.as_mut_ptr() as u64;
        note_in_flight(&[(at, Written::Value(0x0000_0042), 4)]);
        assert_eq!(in_flight_for(at, false), Some(0x0000_0042));
        assert_eq!(in_flight_for(at, true), Some(0xAAAA_BBBB_0000_0042));
        write_now(vec![(at, Written::Value(0x0000_0042), 4)]);
        assert_eq!(in_flight_for(at, true), None);
        assert_eq!(words, [0x0000_0042, 0xAAAA_BBBB]);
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
