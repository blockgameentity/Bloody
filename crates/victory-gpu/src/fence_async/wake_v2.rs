//! `VICTORY_FENCE_WAKE_V2` (default OFF; accepts `1|on|true`):
//! - Portable, sharded address-keyed [`WakeHub`] (`parking_lot` only, zero busy-spin) so value-waiters
//!   wake immediately when a label write or fence publication lands without missed wakes.
//! - [`ShardedInFlight`]: 16-shard `FxHashMap` replacing the single global `IN_FLIGHT` `BTreeMap`
//!   mutex on `ValueWait::current()` and `write_now()`.
//! - [`coalesce_fence_dues`]: collapses multiple complete pure-fence dues targeting the same fence
//!   within one batch into a single monotonic `set_if_live` call (preserving all write dues in order).
//! - [`compute_need_hitting_set`]: computes a minimal hitting-set `need: [u64; 2]` across unmet
//!   two-lane dues so `vkWaitSemaphores(ANY)` avoids waking on a lane that cannot complete any due.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::engine::{Due, Write};
use crate::queue::Written;

/// Cached switch state: 0 uninitialized, 1 off, 2 on.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Whether `VICTORY_FENCE_WAKE_V2` is enabled (default OFF; accepts `1|on|true`, case-insensitive).
#[inline]
pub(crate) fn enabled() -> bool {
    match MODE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_mode(),
    }
}

#[cold]
fn init_mode() -> bool {
    let on = std::env::var("VICTORY_FENCE_WAKE_V2")
        .ok()
        .is_some_and(|v| parse_flag(&v));
    if on {
        tracing::info!("VICTORY_FENCE_WAKE_V2=1: wake hub, sharded in-flight map, hitting-set waits, and fence batch coalescing enabled");
    }
    MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Parses a `VICTORY_FENCE_WAKE_V2` value (`1`, `on`, `true`, case-insensitive, trimmed).
#[inline]
pub(crate) fn parse_flag(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

/// Counters exported under `fence_async.wake_v2_*`.
#[derive(Default)]
pub(crate) struct WakeStats {
    pub notifies: AtomicU64,
    pub notifies_skipped: AtomicU64,
    pub waits: AtomicU64,
    pub woken: AtomicU64,
    pub timeouts: AtomicU64,
    pub coalesced_fences: AtomicU64,
    pub batches: AtomicU64,
    pub dual_lane_saved: AtomicU64,
    pub empty_gpu_wakes: AtomicU64,
    pub single_read_saved: AtomicU64,
}

impl WakeStats {
    pub(crate) fn counters(&self) -> Vec<(&'static str, u64)> {
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        vec![
            ("wake_v2_notifies", l(&self.notifies)),
            ("wake_v2_notifies_skipped", l(&self.notifies_skipped)),
            ("wake_v2_waits", l(&self.waits)),
            ("wake_v2_woken", l(&self.woken)),
            ("wake_v2_timeouts", l(&self.timeouts)),
            ("wake_v2_coalesced_fences", l(&self.coalesced_fences)),
            ("wake_v2_batches", l(&self.batches)),
            ("wake_v2_dual_lane_saved", l(&self.dual_lane_saved)),
            ("wake_v2_empty_gpu_wakes", l(&self.empty_gpu_wakes)),
            ("wake_v2_single_read_saved", l(&self.single_read_saved)),
        ]
    }
}

pub(crate) static STATS: WakeStats = WakeStats {
    notifies: AtomicU64::new(0),
    notifies_skipped: AtomicU64::new(0),
    waits: AtomicU64::new(0),
    woken: AtomicU64::new(0),
    timeouts: AtomicU64::new(0),
    coalesced_fences: AtomicU64::new(0),
    batches: AtomicU64::new(0),
    dual_lane_saved: AtomicU64::new(0),
    empty_gpu_wakes: AtomicU64::new(0),
    single_read_saved: AtomicU64::new(0),
};

const HUB_SHARDS: usize = 64;

#[repr(align(64))]
struct HubShard {
    epoch: AtomicU64,
    waiters: AtomicU32,
    lock: Mutex<()>,
    cv: Condvar,
}

impl HubShard {
    const fn new() -> Self {
        HubShard {
            epoch: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

/// Result of one [`WakeHub::wait_until_met`] wait step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    Met,
    TimedOut,
}

/// Portable, sharded address-keyed wait/notify hub (`parking_lot` only, Linux + Windows).
///
/// Zero-missed-wake ordering (SeqCst Dekker pair):
/// - Notifier stores the new memory value (`Release`), bumps `shard.epoch` (`SeqCst`), then reads
///   `shard.waiters` (`SeqCst`); if non-zero, acquires `shard.lock` and calls `notify_all()`.
/// - Waiter reads `shard.epoch` (`SeqCst`) before evaluating `pred()`, increments `shard.waiters`
///   (`SeqCst`), acquires `shard.lock`, re-checks `pred()` and `shard.epoch`, and only sleeps on
///   `shard.cv` if both are still unchanged.
pub(crate) struct WakeHub {
    shards: [HubShard; HUB_SHARDS],
}

impl WakeHub {
    pub(crate) const fn new() -> Self {
        WakeHub {
            shards: [const { HubShard::new() }; HUB_SHARDS],
        }
    }

    #[inline]
    fn shard_index(addr: u64) -> usize {
        // Mix cache-line-aligned addresses (most labels are 8/16/64-byte aligned) across all 64 shards.
        let mut h = addr.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 32;
        (h as usize) & (HUB_SHARDS - 1)
    }

    #[inline]
    fn shard(&self, addr: u64) -> &HubShard {
        &self.shards[Self::shard_index(addr)]
    }

    /// Wakes any waiters parked on `addr`. Fast path when idle is one `SeqCst` increment and load
    /// (zero mutex locks).
    #[inline]
    pub(crate) fn notify_addr(&self, addr: u64) {
        let shard = self.shard(addr);
        shard.epoch.fetch_add(1, Ordering::SeqCst);
        if shard.waiters.load(Ordering::SeqCst) > 0 {
            let _g = shard.lock.lock();
            shard.cv.notify_all();
            STATS.notifies.fetch_add(1, Ordering::Relaxed);
        } else {
            STATS.notifies_skipped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Wakes waiters parked on a fence object pointer (`due.fence`).
    #[inline]
    pub(crate) fn notify_fence(&self, fence_ptr: usize) {
        if fence_ptr != 0 {
            // Domain-separate fence pointers from label addresses via bit 63.
            self.notify_addr((fence_ptr as u64) | (1u64 << 63));
        }
    }

    /// Blocks until `pred()` returns `true` or `timeout` elapses, waking immediately on
    /// [`notify_addr`](Self::notify_addr) for `addr`.
    pub(crate) fn wait_until_met(
        &self,
        addr: u64,
        timeout: Duration,
        mut pred: impl FnMut() -> bool,
    ) -> WaitOutcome {
        let shard = self.shard(addr);
        let mut seen = shard.epoch.load(Ordering::SeqCst);
        if pred() {
            return WaitOutcome::Met;
        }
        let deadline = Instant::now() + timeout;
        STATS.waits.fetch_add(1, Ordering::Relaxed);
        shard.waiters.fetch_add(1, Ordering::SeqCst);
        let outcome = loop {
            let mut g = shard.lock.lock();
            if pred() {
                break WaitOutcome::Met;
            }
            let cur = shard.epoch.load(Ordering::SeqCst);
            if cur != seen {
                seen = cur;
                continue;
            }
            if Instant::now() >= deadline {
                STATS.timeouts.fetch_add(1, Ordering::Relaxed);
                break WaitOutcome::TimedOut;
            }
            let wait_res = shard.cv.wait_until(&mut g, deadline);
            drop(g);
            if pred() {
                STATS.woken.fetch_add(1, Ordering::Relaxed);
                break WaitOutcome::Met;
            }
            let after = shard.epoch.load(Ordering::SeqCst);
            if after != seen {
                seen = after;
                continue;
            }
            if wait_res.timed_out() {
                STATS.timeouts.fetch_add(1, Ordering::Relaxed);
                break WaitOutcome::TimedOut;
            }
        };
        shard.waiters.fetch_sub(1, Ordering::SeqCst);
        outcome
    }
}

static HUB: WakeHub = WakeHub::new();

/// Process-wide address-keyed wake hub.
#[inline]
pub(crate) fn hub() -> &'static WakeHub {
    &HUB
}

/// Number of shards for [`ShardedInFlight`].
const IN_FLIGHT_SHARDS: usize = 16;

type InFlightQueue = VecDeque<(u64, bool)>;

/// 16-shard `FxHashMap` tracking in-flight label writes per address (replaces the single global
/// `Mutex<BTreeMap<..>>` when `VICTORY_FENCE_WAKE_V2=1`).
pub(crate) struct ShardedInFlight {
    shards: [Mutex<FxHashMap<u64, InFlightQueue>>; IN_FLIGHT_SHARDS],
    keys_len: AtomicUsize,
}

impl ShardedInFlight {
    pub(crate) fn new() -> Self {
        ShardedInFlight {
            shards: std::array::from_fn(|_| Mutex::new(FxHashMap::default())),
            keys_len: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn shard_index(at: u64) -> usize {
        ((at >> 2) ^ (at >> 11) ^ (at >> 20)) as usize & (IN_FLIGHT_SHARDS - 1)
    }

    pub(crate) fn note(&self, writes: &[Write]) {
        if !writes.iter().any(|&(_, what, _)| matches!(what, Written::Value(_))) {
            return;
        }
        // Group writes by shard to avoid relocking the same shard repeatedly.
        let mut by_shard: SmallVec<[(usize, SmallVec<[(u64, u64, bool); 4]>); 4]> = SmallVec::new();
        for &(at, what, bytes) in writes {
            if let Written::Value(v) = what {
                let wide = bytes == 8;
                let val = if wide { v } else { v & 0xFFFF_FFFF };
                let idx = Self::shard_index(at);
                if let Some((_, list)) = by_shard.iter_mut().find(|(i, _)| *i == idx) {
                    list.push((at, val, wide));
                } else {
                    let mut list = SmallVec::new();
                    list.push((at, val, wide));
                    by_shard.push((idx, list));
                }
            }
        }
        for (idx, list) in by_shard {
            let mut m = self.shards[idx].lock();
            for (at, val, wide) in list {
                let entry = m.entry(at).or_insert_with(|| {
                    self.keys_len.fetch_add(1, Ordering::Release);
                    VecDeque::new()
                });
                entry.push_back((val, wide));
            }
        }
    }

    #[inline]
    pub(crate) fn get_raw(&self, at: u64) -> Option<(u64, bool)> {
        if self.keys_len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let idx = Self::shard_index(at);
        self.shards[idx].lock().get(&at)?.back().copied()
    }

    pub(crate) fn pop_landed(&self, landed: &[(u64, u64)]) {
        if landed.is_empty() || self.keys_len.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut by_shard: SmallVec<[(usize, SmallVec<[(u64, u64); 4]>); 4]> = SmallVec::new();
        for &(at, val) in landed {
            let idx = Self::shard_index(at);
            if let Some((_, list)) = by_shard.iter_mut().find(|(i, _)| *i == idx) {
                list.push((at, val));
            } else {
                let mut list = SmallVec::new();
                list.push((at, val));
                by_shard.push((idx, list));
            }
        }
        let mut removed_keys = 0usize;
        for (idx, list) in by_shard {
            let mut m = self.shards[idx].lock();
            for (at, v) in list {
                if let Some(q) = m.get_mut(&at)
                    && q.front().is_some_and(|&(fv, _)| fv == v)
                {
                    q.pop_front();
                    if q.is_empty() {
                        m.remove(&at);
                        removed_keys += 1;
                    }
                }
            }
        }
        if removed_keys > 0 {
            self.keys_len.fetch_sub(removed_keys, Ordering::Release);
        }
    }
}

/// Coalesces multiple ready pure-fence dues targeting the same fence within one batch into a
/// single due carrying `max(value)`, while preserving every due with writes in exact push order.
/// Returns `(coalesced_batch, coalesced_count)`.
pub(crate) fn coalesce_fence_dues(batch: Vec<Due>) -> (Vec<Due>, u64) {
    if batch.len() <= 1 {
        return (batch, 0);
    }
    let mut out: Vec<Due> = Vec::with_capacity(batch.len());
    let mut fence_slot: FxHashMap<usize, usize> = FxHashMap::default();
    let mut coalesced = 0u64;
    for due in batch {
        if due.writes.is_empty() && due.fence != 0 {
            if let Some(&idx) = fence_slot.get(&due.fence) {
                let slot = &mut out[idx];
                if due.value > slot.value {
                    slot.value = due.value;
                }
                slot.graphics = slot.graphics.max(due.graphics);
                slot.compute = slot.compute.max(due.compute);
                coalesced += 1;
                continue;
            }
            fence_slot.insert(due.fence, out.len());
        }
        out.push(due);
    }
    (out, coalesced)
}

/// Computes a minimal hitting-set `need: [u64; 2]` for unmet dues so `wait_any(need)` does not
/// wake on a lane that cannot complete any pending due.
///
/// - `single_need`: `[min_g, min_c]` across dues unmet on ONLY one lane (those lanes MUST be in `need`).
/// - `both`: `(g, c)` pairs for dues unmet on BOTH lanes simultaneously.
/// - `bias_lane`: preferred lane (`0` or `1`) when neither lane covers remaining two-lane dues
///   (updated when a wake finds the other lane still behind).
///
/// Returns `(need, avoided_lane_arms)`.
#[inline]
pub(crate) fn compute_need_hitting_set(
    single_need: [u64; 2],
    both: &[(u64, u64)],
    bias_lane: usize,
) -> ([u64; 2], u64) {
    if both.is_empty() {
        return (single_need, 0);
    }
    let mut need = single_need;
    let mut uncovered_min = [0u64; 2];
    let mut uncovered_count = 0u64;
    let mut saved = 0u64;
    for &(g, c) in both {
        let cov_g = need[0] != 0 && need[0] <= g;
        let cov_c = need[1] != 0 && need[1] <= c;
        if cov_g || cov_c {
            // Already guaranteed to wake when the covering single-lane value completes.
            saved += 1;
            continue;
        }
        uncovered_count += 1;
        if uncovered_min[0] == 0 || g < uncovered_min[0] {
            uncovered_min[0] = g;
        }
        if uncovered_min[1] == 0 || c < uncovered_min[1] {
            uncovered_min[1] = c;
        }
    }
    if uncovered_count > 0 {
        let pick = bias_lane & 1;
        // Setting `need[pick] = min` covers 100% of remaining two-lane dues with ONE lane arm
        // instead of arming both lanes and waking prematurely on the faster lane.
        let val = uncovered_min[pick];
        if need[pick] == 0 || val < need[pick] {
            need[pick] = val;
        }
        saved += 1;
    }
    (need, saved)
}
