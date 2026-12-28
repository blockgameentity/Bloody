//! Expiry-triggered backoff lifting and bounded `Quiet` re-ask helpers for `vram_tiles_async`.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use super::{QUEUE, Queue, RETRY_AFTER, REQUESTED, WAKE, cooled_enabled, front, live, pages, stats};

impl Queue {
    /// Legacy wrapper kept for tests calling `q.lift_backoff(now)`.
    #[cfg(test)]
    pub(super) fn lift_backoff(&mut self, now: Instant) -> u64 {
        self.lift_backoff_to(now, false)
    }

    /// A cooldown or a hold ended: pulls every range quiet for longer than [`RETRY_AFTER`] back to
    /// `now` (legacy) or `now - RETRY_AFTER` (`expire_now`, under `VICTORY_PCIE_SLIM_V3=1`).
    /// Leaves `strikes` intact so truly fruitless ranges back off again immediately.
    pub(super) fn lift_backoff_to(&mut self, now: Instant, expire_now: bool) -> u64 {
        let target = if expire_now { now.checked_sub(RETRY_AFTER).unwrap_or(now) } else { now };
        let mut lifted = 0;
        for (_, at) in self.held.values_mut() {
            if at.is_some_and(|t| t > now) {
                *at = Some(target);
                lifted += 1;
            }
        }
        lifted
    }

    /// Expires a `Quiet` `held` entry covering `page` (keeps `strikes` intact) and queues `[lo, hi)`.
    pub(super) fn reask_if_quiet(&mut self, page: u64, len: u64, now: Instant) -> bool {
        let Some((&start, &(end, Some(t)))) = self.held.range(..=page).next_back() else { return false };
        if end <= page || !live(Some(t), now) {
            return false;
        }
        let target = now.checked_sub(RETRY_AFTER).unwrap_or(now);
        if let Some(v) = self.held.get_mut(&start) {
            v.1 = Some(target);
        }
        let (lo, hi) = pages(page, len.max(1));
        self.join(lo, hi).is_some_and(|added| added)
    }
}

/// Shortens a `Quiet` `held` entry for `page` and re-queues it; leaves `strikes` intact.
pub(in crate::phys) fn reask_quiet(page: u64, len: u64) -> bool {
    let added = QUEUE.lock().as_mut().is_some_and(|q| q.reask_if_quiet(page, len, Instant::now()));
    if added {
        front::answers_shortened(1);
        REQUESTED.fetch_add(1, Relaxed);
        WAKE.notify_one();
    }
    added
}

/// The tick found a cooldown or a hold over ([`Queue::lift_backoff_to`]).
/// Every promotion still passes the books' own checks.
pub(in crate::phys::vram_tiles) fn cooled() {
    let v3 = crate::phys::pcie_slim_v3::enabled();
    if !cooled_enabled() || (!v3 && !super::super::smooth::should_lift_backoff()) {
        return;
    }
    let lifted = QUEUE.lock().as_mut().map_or(0, |q| q.lift_backoff_to(Instant::now(), v3));
    if v3 {
        crate::phys::pcie_slim_v3::note_quiet_lifted(lifted);
    }
    stats::LIFTED.fetch_add(front::answers_shortened(lifted), Relaxed);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::phys::vram_tiles::hot::AskState;

    const BASE: u64 = 0x73_2000_0000;
    const P: u64 = crate::phys::vram_tiles::GRANULE;

    #[test]
    fn lift_backoff_expire_now_clears_quiet_while_keeping_strikes() {
        let mut q = Queue::default();
        let t0 = Instant::now();
        let batch = q.take_from_test(BASE, P);
        // 3 fruitless walks -> backed off to 8 s (t0 + 6 s stored in `held`).
        q.finish_with(&batch, &[true], t0, Duration::from_secs(8));
        q.strikes.insert(BASE, (BASE + P, 3));
        if let Some(v) = q.held.get_mut(&BASE) {
            v.1 = Some(t0 + Duration::from_secs(6));
        }
        assert_eq!(q.state_at(BASE, t0 + Duration::from_secs(1)), AskState::Quiet);
        // Legacy (expire_now=false): still Quiet for another RETRY_AFTER (2 s).
        let now = t0 + Duration::from_secs(3);
        assert_eq!(q.lift_backoff_to(now, false), 1);
        assert_eq!(q.state_at(BASE, now), AskState::Quiet);
        // V3 (expire_now=true): immediately Unasked, strikes preserved.
        if let Some(v) = q.held.get_mut(&BASE) {
            v.1 = Some(now + Duration::from_secs(4));
        }
        assert_eq!(q.lift_backoff_to(now, true), 1);
        assert_eq!(q.state_at(BASE, now), AskState::Unasked);
        assert_eq!(q.strikes_in(BASE, BASE + P), 3);
    }

    #[test]
    fn reask_if_quiet_expires_and_requeues_only_when_quiet() {
        let mut q = Queue::default();
        let t0 = Instant::now();
        q.held.insert(BASE, (BASE + 4 * P, Some(t0 + Duration::from_secs(4))));
        assert_eq!(q.state_at(BASE + P, t0), AskState::Quiet);
        assert!(q.reask_if_quiet(BASE + P, P, t0));
        assert_eq!(q.state_at(BASE + P, t0), AskState::Pending);
        // Not quiet while Pending.
        assert!(!q.reask_if_quiet(BASE + P, P, t0));
        // Not quiet once InFlight.
        q.pending.clear();
        q.held.insert(BASE, (BASE + P, None));
        assert!(!q.reask_if_quiet(BASE, P, t0));
    }
}

#[cfg(test)]
impl Queue {
    fn take_from_test(&mut self, addr: u64, span: u64) -> Vec<(u64, u64)> {
        self.push(addr, span, Instant::now());
        self.take()
    }
}
