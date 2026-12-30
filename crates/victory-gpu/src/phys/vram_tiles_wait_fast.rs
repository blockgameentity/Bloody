//! Fast-path helpers for `vram_tiles_wait`:
//! - [`WaitHub`]: `parking_lot::Condvar`-backed timeline completion hub that coalesces concurrent
//!   lane waiters behind a single driver wait and wakes all waiters immediately on advance
//!   (no `std::thread::sleep` / `nanosleep` polling).
//! - [`PrunedRing`]: bounded history of recently-pruned non-empty `Writes::Ranges` batches so
//!   `Ledger::written_since` does not falsely treat every completed submission as a write to every
//!   tile (eliminating pruned-batch amnesia behind `stale_forced`).
//! - [`LastWait`]: thread-local record of the most recent `wait_tiles` call (`issued`, `vas`),
//!   allowing `vram_tiles_fault::stale_accept` to soundly prove `snapshot_batch` tiles are not
//!   stale under `VICTORY_FAULT_FAST_V2=1`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::{Lanes, Tile, Writes};

/// Most pruned non-empty range batches retained for `written_since` soundness after `prune`.
pub(super) const PRUNED_MOST: usize = 128;
/// Most granules captured in the thread-local `LastWait` record (larger batches stay conservative).
pub(super) const LAST_WAIT_MAX_VAS: usize = 512;

pub(super) static WAIT_CV_WAKEUPS: AtomicU64 = AtomicU64::new(0);
pub(super) static WAIT_CV_COALESCED: AtomicU64 = AtomicU64::new(0);
pub(super) static WAIT_CV_FAST_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITTEN_SINCE_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITTEN_SINCE_CLEAN: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITTEN_SINCE_VIEWED: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITTEN_SINCE_PRUNED_FLOOR: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITTEN_SINCE_BATCH_HIT: AtomicU64 = AtomicU64::new(0);
pub(super) static VIEWS_OVERFLOWED: AtomicU64 = AtomicU64::new(0);
pub(super) static FAULT_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct HubState {
    completed: Lanes,
    /// `0` = no active leader on this lane; `> 0` = timeline value the leader is waiting for.
    leader_target: [u64; 2],
}

/// Coalesced timeline waiter hub backed by `parking_lot::Condvar`.
pub(super) struct WaitHub {
    state: Mutex<HubState>,
    cv: Condvar,
}

impl WaitHub {
    pub(super) const fn new() -> Self {
        Self {
            state: Mutex::new(HubState { completed: [0, 0], leader_target: [0, 0] }),
            cv: Condvar::new(),
        }
    }

    /// Publishes an observed GPU completion value for `lane` and wakes all waiting threads immediately.
    pub(super) fn notify_completed(&self, lane: usize, value: u64) {
        if lane >= 2 || value == 0 {
            return;
        }
        let mut g = self.state.lock();
        if value > g.completed[lane] {
            g.completed[lane] = value;
            WAIT_CV_WAKEUPS.fetch_add(1, Relaxed);
            self.cv.notify_all();
        }
    }

    /// Current cached completion value for `lane`.
    #[cfg(test)]
    pub(super) fn cached(&self, lane: usize) -> u64 {
        self.state.lock().completed[lane]
    }

    /// Waits until `lane` reaches `target`, or `limit` elapses.
    ///
    /// Coalesces concurrent waiters only when the active leader is waiting for `<= target`,
    /// preventing priority inversion where an urgent earlier-target wait (e.g. a fault handler)
    /// would stall behind a far-future submission.
    pub(super) fn wait_lane(
        &self,
        lane: usize,
        target: u64,
        limit: Option<Duration>,
        mut poll_completed: impl FnMut() -> u64,
        mut driver_wait: impl FnMut(Option<Duration>) -> bool,
    ) -> bool {
        if lane >= 2 || target == 0 {
            return true;
        }
        let began = Instant::now();
        let mut g = self.state.lock();
        if g.completed[lane] >= target {
            WAIT_CV_FAST_HITS.fetch_add(1, Relaxed);
            return true;
        }
        loop {
            if g.completed[lane] >= target {
                return true;
            }
            let leader = g.leader_target[lane];
            if leader == 0 || leader > target {
                drop(g);
                let live = poll_completed();
                if live > 0 {
                    self.notify_completed(lane, live);
                }
                if live >= target {
                    return true;
                }
                let remaining = match limit {
                    Some(max) => {
                        let rem = max.saturating_sub(began.elapsed());
                        if rem.is_zero() {
                            return false;
                        }
                        Some(rem)
                    }
                    None => None,
                };
                g = self.state.lock();
                if g.completed[lane] >= target {
                    return true;
                }
                let leader_now = g.leader_target[lane];
                if leader_now > 0 && leader_now <= target {
                    continue;
                }
                // Only claim leadership if no leader is active; if a later-target leader is active,
                // wait directly for our earlier target without blocking behind it.
                let claim_leader = leader_now == 0;
                if claim_leader {
                    g.leader_target[lane] = target;
                }
                drop(g);

                let mut guard = claim_leader.then(|| LeaderGuard { hub: self, lane, reached: None });
                let reached = driver_wait(remaining);
                if reached {
                    if let Some(ref mut gd) = guard {
                        gd.reached = Some(target);
                    } else {
                        self.notify_completed(lane, target);
                    }
                    drop(guard);
                    return true;
                }
                let live_after = poll_completed();
                if live_after > 0 {
                    if let Some(ref mut gd) = guard {
                        gd.reached = Some(live_after);
                    } else {
                        self.notify_completed(lane, live_after);
                    }
                }
                drop(guard);
                if live_after >= target {
                    return true;
                }
                if limit.is_some_and(|max| began.elapsed() >= max) {
                    return false;
                }
                g = self.state.lock();
                continue;
            }

            WAIT_CV_COALESCED.fetch_add(1, Relaxed);
            match limit {
                Some(max) => {
                    let rem = max.saturating_sub(began.elapsed());
                    if rem.is_zero() {
                        return g.completed[lane] >= target;
                    }
                    let _ = self.cv.wait_for(&mut g, rem);
                    if g.completed[lane] >= target {
                        return true;
                    }
                    if began.elapsed() >= max {
                        return false;
                    }
                }
                None => {
                    self.cv.wait(&mut g);
                }
            }
        }
    }
}

struct LeaderGuard<'a> {
    hub: &'a WaitHub,
    lane: usize,
    reached: Option<u64>,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.hub.state.lock();
        if let Some(value) = self.reached
            && value > g.completed[self.lane]
        {
            g.completed[self.lane] = value;
            WAIT_CV_WAKEUPS.fetch_add(1, Relaxed);
        }
        g.leader_target[self.lane] = 0;
        self.hub.cv.notify_all();
    }
}

pub(super) static HUB: WaitHub = WaitHub::new();

pub(super) fn notify_completed(lane: usize, value: u64) {
    HUB.notify_completed(lane, value);
}

pub(super) fn completed_now() -> Lanes {
    use crate::record::QueueLane;
    let at = |lane| {
        let v = crate::record::shared().and_then(|q| q.completed_for(lane)).unwrap_or(u64::MAX);
        if v < u64::MAX {
            notify_completed(usize::from(matches!(lane, QueueLane::Compute)), v);
        }
        v
    };
    [at(QueueLane::Graphics), at(QueueLane::Compute)]
}

#[inline]
fn fault_wait_limit() -> Duration {
    static MS: AtomicU64 = AtomicU64::new(u64::MAX);
    let ms = MS.load(Relaxed);
    let ms = if ms != u64::MAX { ms } else { init_fault_wait_ms(&MS) };
    Duration::from_millis(ms)
}

#[cold]
fn init_fault_wait_ms(slot: &AtomicU64) -> u64 {
    let ms = std::env::var("VICTORY_VRAM_TILES_FAULT_WAIT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000);
    slot.store(ms, Relaxed);
    ms
}

pub(super) fn wait_lanes(t: Lanes) {
    if t == [0, 0] {
        return;
    }
    use crate::record::QueueLane;
    let Some(q) = crate::record::shared() else { return };
    let use_hub = super::fast_v2_enabled();
    let poll = |lane| q.completed_for(lane).unwrap_or(u64::MAX);
    if !crate::devmem::svc::in_service() {
        for (idx, (lane, v)) in [(QueueLane::Graphics, t[0]), (QueueLane::Compute, t[1])].into_iter().enumerate() {
            if !use_hub {
                q.wait_lane_value(lane, v);
                continue;
            }
            HUB.wait_lane(idx, v, None, || poll(lane), |_| {
                q.wait_lane_value(lane, v);
                true
            });
        }
        return;
    }
    // A fault-service thread waits for the GPU only so long (`VICTORY_VRAM_TILES_FAULT_WAIT_MS`, default
    // 4000): a submission that cannot finish until the parked title thread does something would otherwise
    // hold the service, and the title behind it, for good.
    crate::devmem::svc::phase(crate::devmem::svc::Phase::GpuWait);
    let began = Instant::now();
    let limit = fault_wait_limit();
    for (idx, (lane, v)) in [(QueueLane::Graphics, t[0]), (QueueLane::Compute, t[1])].into_iter().enumerate() {
        let rem = limit.saturating_sub(began.elapsed());
        let ok = if !use_hub {
            q.wait_lane_value_for(lane, v, rem)
        } else {
            HUB.wait_lane(idx, v, Some(rem), || poll(lane), |d| {
                q.wait_lane_value_for(lane, v, d.unwrap_or(rem))
            })
        };
        if !ok {
            let n = FAULT_WAIT_TIMEOUTS.fetch_add(1, Relaxed);
            if n.is_power_of_two() {
                tracing::warn!(?lane, wanted = v, completed = ?completed_now(), n = n + 1, "a fault's GPU wait ran out: reading the tile back without it");
            }
            break;
        }
    }
    crate::devmem::svc::phase(crate::devmem::svc::Phase::Answer);
}

/// Bounded ring of recently-pruned non-empty `Writes::Ranges` batches.
#[derive(Default)]
pub(super) struct PrunedRing {
    batches: VecDeque<(usize, u64, Writes)>,
    /// Highest value per lane whose writes were forgotten (either `Opaque` or evicted from `batches`).
    floor: Lanes,
    /// Highest `completed` per lane passed into `prune`.
    pruned_to: Lanes,
}

impl PrunedRing {
    pub(super) fn mark_pruned(&mut self, completed: Lanes) {
        for l in 0..2 {
            if completed[l] > self.pruned_to[l] {
                self.pruned_to[l] = completed[l];
            }
        }
    }

    pub(super) fn push(&mut self, lane: usize, value: u64, writes: Writes) {
        match writes {
            Writes::Opaque => {
                if value > self.floor[lane] {
                    self.floor[lane] = value;
                }
            }
            Writes::Ranges(ref r) if r.is_empty() => {}
            Writes::Ranges(_) => {
                while self.batches.len() >= PRUNED_MOST {
                    if let Some((ol, ov, _)) = self.batches.pop_front()
                        && ov > self.floor[ol]
                    {
                        self.floor[ol] = ov;
                    }
                }
                self.batches.push_back((lane, value, writes));
            }
        }
    }

    /// Returns `true` if a pruned batch (or an unpruned jump past `since_issued`) may have written `vas`.
    pub(super) fn may_have_written(&self, vas: &[u64], since_issued: Lanes, completed: Lanes) -> bool {
        if (0..2).any(|l| {
            self.floor[l] > since_issued[l]
                || (completed[l] > since_issued[l] && completed[l] > self.pruned_to[l])
        }) {
            WRITTEN_SINCE_PRUNED_FLOOR.fetch_add(1, Relaxed);
            return true;
        }
        if self.batches.iter().any(|(l, v, w)| *v > since_issued[*l] && w.hits_any(vas)) {
            WRITTEN_SINCE_BATCH_HIT.fetch_add(1, Relaxed);
            return true;
        }
        false
    }
}

struct LastWait {
    issued_at: Lanes,
    vas: Vec<u64>,
}

thread_local! {
    static LAST_WAIT: RefCell<Option<LastWait>> = const { RefCell::new(None) };
}

pub(super) fn clear_last_wait() {
    LAST_WAIT.with(|c| *c.borrow_mut() = None);
}

pub(super) fn record_last_wait(issued_at: Lanes, tracked: bool, tiles: &[Tile<'_>]) {
    if !tracked {
        clear_last_wait();
        return;
    }
    let total: usize = tiles.iter().map(|t| t.vas.len()).sum();
    if total == 0 || total > LAST_WAIT_MAX_VAS {
        clear_last_wait();
        return;
    }
    let mut vas = Vec::with_capacity(total);
    for t in tiles {
        vas.extend_from_slice(t.vas);
    }
    LAST_WAIT.with(|c| *c.borrow_mut() = Some(LastWait { issued_at, vas }));
}

pub(super) fn take_last_wait_snapshot() -> Option<(Lanes, Vec<u64>)> {
    LAST_WAIT.with(|c| c.borrow().as_ref().map(|lw| (lw.issued_at, lw.vas.clone())))
}

/// Normalizes `[start, start + len)` to granule boundaries so sub-granule UAV views in the same
/// 64 KiB page coalesce into one entry in `Ledger::views`.
#[inline]
pub(super) fn align_view_range(start: u64, len: u64, granule: u64) -> (u64, u64) {
    let s = start & !(granule - 1);
    let end = start.saturating_add(len);
    let e = end.saturating_add(granule - 1) & !(granule - 1);
    (s, e)
}

pub(super) fn push_counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("cv_wakeups", &WAIT_CV_WAKEUPS),
        ("cv_coalesced", &WAIT_CV_COALESCED),
        ("cv_fast_hits", &WAIT_CV_FAST_HITS),
        ("written_since_calls", &WRITTEN_SINCE_CALLS),
        ("written_since_clean", &WRITTEN_SINCE_CLEAN),
        ("written_since_viewed", &WRITTEN_SINCE_VIEWED),
        ("written_since_pruned_floor", &WRITTEN_SINCE_PRUNED_FLOOR),
        ("written_since_batch_hit", &WRITTEN_SINCE_BATCH_HIT),
        ("views_overflowed", &VIEWS_OVERFLOWED),
    ] {
        out.push((format!("tiles_wait.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use std::thread;

    use super::*;
    use victory_devmem::GRANULE;

    fn va(i: u64) -> u64 {
        0x7000_0000_0000 + i * GRANULE
    }

    #[test]
    fn align_view_range_coalesces_sub_granule_views() {
        let (s1, e1) = align_view_range(va(3) + 16, 64, GRANULE);
        let (s2, e2) = align_view_range(va(3) + 4096, 128, GRANULE);
        assert_eq!((s1, e1), (va(3), va(4)));
        assert_eq!((s2, e2), (va(3), va(4)));
        let (s3, e3) = align_view_range(va(3) + GRANULE - 4, 8, GRANULE);
        assert_eq!((s3, e3), (va(3), va(5)));
        let (s4, e4) = align_view_range(u64::MAX - 10, 100, GRANULE);
        assert!(s4 <= e4);
    }

    #[test]
    fn pruned_ring_preserves_range_precision_and_respects_floor() {
        let mut r = PrunedRing::default();
        // Pruned unrelated batch: after mark_pruned, va(1) is NOT written.
        r.push(0, 11, Writes::of(vec![(va(2), 64)]));
        r.mark_pruned([11, 0]);
        assert!(!r.may_have_written(&[va(1)], [10, 0], [11, 0]));
        assert!(r.may_have_written(&[va(2)], [10, 0], [11, 0]));

        // Empty range batch never dirties anything.
        r.push(0, 12, Writes::Ranges(Vec::new()));
        r.mark_pruned([12, 0]);
        assert!(!r.may_have_written(&[va(1)], [11, 0], [12, 0]));

        // Unpruned jump past since_issued stays conservatively true.
        assert!(r.may_have_written(&[va(1)], [12, 0], [13, 0]));

        // Opaque pruned batch raises floor conservatively.
        r.push(0, 13, Writes::Opaque);
        r.mark_pruned([13, 0]);
        assert!(r.may_have_written(&[va(1)], [12, 0], [13, 0]));
        assert!(!r.may_have_written(&[va(1)], [13, 0], [13, 0]));

        // Eviction past PRUNED_MOST raises floor past the evicted batch.
        for i in 0..(PRUNED_MOST as u64 + 4) {
            r.push(1, 10 + i, Writes::of(vec![(va(50), 16)]));
        }
        r.mark_pruned([13, 10 + PRUNED_MOST as u64 + 4]);
        assert!(r.may_have_written(&[va(1)], [13, 10], [13, 10 + PRUNED_MOST as u64 + 4]));
        assert!(!r.may_have_written(&[va(1)], [13, 14], [13, 10 + PRUNED_MOST as u64 + 4]));
    }

    #[test]
    fn wait_hub_wakes_instantly_on_notify_without_driver_wait() {
        let hub = Arc::new(WaitHub::new());
        let entered_driver = Arc::new(AtomicBool::new(false));
        let release_driver = Arc::new(AtomicBool::new(false));
        let driver_calls = Arc::new(AtomicUsize::new(0));
        let waiter_ready = Arc::new(AtomicBool::new(false));

        let hub_leader = hub.clone();
        let entered_l = entered_driver.clone();
        let rel_l = release_driver.clone();
        let calls_l = driver_calls.clone();
        let h_leader = thread::spawn(move || {
            hub_leader.wait_lane(
                0,
                10,
                None,
                || 0,
                |_| {
                    calls_l.fetch_add(1, SeqCst);
                    entered_l.store(true, SeqCst);
                    while !rel_l.load(SeqCst) {
                        std::hint::spin_loop();
                    }
                    true
                },
            )
        });

        while !entered_driver.load(SeqCst) {
            std::hint::spin_loop();
        }

        // Equal-target follower coalesces onto the Condvar without calling driver_wait;
        // an earlier-target waiter (`8 < 10`) completes directly without priority inversion!
        let hub_earlier = hub.clone();
        assert!(hub_earlier.wait_lane(0, 8, None, || 0, |_| {
            driver_calls.fetch_add(1, SeqCst);
            true
        }));
        assert_eq!(hub.cached(0), 8);

        let hub_follower = hub.clone();
        let calls_f = driver_calls.clone();
        let ready_f = waiter_ready.clone();
        let h_follower = thread::spawn(move || {
            ready_f.store(true, SeqCst);
            hub_follower.wait_lane(
                0,
                10,
                None,
                || 0,
                |_| {
                    calls_f.fetch_add(1, SeqCst);
                    true
                },
            )
        });
        while !waiter_ready.load(SeqCst) {
            std::hint::spin_loop();
        }

        // Release leader: both wake immediately via Condvar; driver_wait ran once for 10 + once for 8.
        release_driver.store(true, SeqCst);
        assert!(h_leader.join().unwrap());
        assert!(h_follower.join().unwrap());
        assert_eq!(driver_calls.load(SeqCst), 2);
        assert_eq!(hub.cached(0), 10);

        // Subsequent wait <= cached completes immediately with zero driver calls.
        assert!(hub.wait_lane(0, 9, None, || 0, |_| panic!("must not call driver_wait")));
    }

    #[test]
    fn wait_hub_leader_timeout_wakes_follower_and_clears_leader() {
        let hub = WaitHub::new();
        let got = hub.wait_lane(
            1,
            5,
            Some(Duration::from_millis(5)),
            || 0,
            |_| false,
        );
        assert!(!got);
        // After leader timed out, a new caller can become leader and succeed immediately.
        let got2 = hub.wait_lane(1, 5, Some(Duration::from_secs(1)), || 5, |_| panic!("poll already reached"));
        assert!(got2);
    }
}
