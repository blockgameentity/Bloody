//! Pure queue state for lazy placed textures (`Wants` + rotating `Watch` ring).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;

use crate::resource::ResourceDesc;

pub(super) const RETRY_AFTER: Duration = Duration::from_millis(100);
pub(super) const ADDR_SCAN_LIMIT: usize = 64;

/// What a descriptor slot wants: the texture at `addr` matching `words`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::list) struct Want {
    pub addr: u64,
    pub desc: ResourceDesc,
    pub words: [u32; 3],
    pub first: u32,
    pub plane: crate::target::Plane,
    pub view_dxgi: u32,
    pub shape: victory_vulkan::view_shape::ViewShape,
    /// False when CPU-readable memory suffices even with `dev_addr == 0`.
    pub expect_dev_addr: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Phase {
    Queued,
    Making,
    Failed(Instant),
}

pub(super) struct Entry {
    pub want: Want,
    pub phase: Phase,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::list) enum Owe {
    Pending,
    Cooldown,
    Queued,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::list) enum OweOutcome {
    Owed,
    Retry,
    Refused,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::list) enum Finish {
    Write,
    Superseded,
    Failed,
}

/// Rotating watch ring for overflowed, unmapped, or failed wants so early
/// stalls never starve later streamed textures.
#[derive(Default)]
pub(super) struct Watch {
    entries: FxHashMap<u64, (Want, Instant)>,
    ring: VecDeque<u64>,
    cap: usize,
}

impl Watch {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            entries: FxHashMap::default(),
            ring: VecDeque::new(),
            cap,
        }
    }

    fn push(&mut self, slot: u64, want: Want, due: Instant) {
        if self.cap == 0 {
            return;
        }
        if let Some(entry) = self.entries.get_mut(&slot) {
            *entry = (want, due);
            return;
        }
        while self.entries.len() >= self.cap {
            let Some(evict) = self.ring.pop_front() else {
                break;
            };
            self.entries.remove(&evict);
        }
        self.entries.insert(slot, (want, due));
        self.ring.push_back(slot);
    }

    #[inline]
    fn remove(&mut self, slot: u64) {
        if !self.entries.is_empty() {
            self.entries.remove(&slot);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn retire_range(&mut self, start: u64, end: u64) {
        if self.entries.is_empty() {
            return;
        }
        self.entries.retain(|&slot, _| slot < start || slot >= end);
        if self.entries.is_empty() {
            self.ring.clear();
        }
    }

    fn shrink_idle(&mut self) -> bool {
        if !self.entries.is_empty() {
            return false;
        }
        let shrank = self.entries.capacity() > 64 || self.ring.capacity() > 64;
        if shrank {
            self.entries = FxHashMap::default();
            self.ring = VecDeque::new();
        }
        shrank
    }

    fn pop_ready(
        &mut self,
        now: Instant,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) -> Option<(u64, Want)> {
        for _ in 0..max_scan.min(self.ring.len()) {
            let slot = self.ring.pop_front()?;
            let Some(&(want, due)) = self.entries.get(&slot) else {
                continue;
            };
            if !slot_live(slot, &want.words) {
                self.entries.remove(&slot);
                continue;
            }
            if now >= due && addr_ready(want.addr) {
                self.entries.remove(&slot);
                return Some((slot, want));
            }
            self.ring.push_back(slot);
        }
        None
    }
}

/// The queue: pure data, unit-tested without a device.
#[derive(Default)]
pub(in crate::list) struct Wants {
    pub(super) entries: FxHashMap<u64, Entry>,
    pub(super) order: VecDeque<u64>,
    queued: usize,
    cap: usize,
    pub(super) watch: Watch,
    /// Active `want.addr` counts currently in `Phase::Making` so two workers
    /// never race to create the same GPU texture simultaneously.
    pub(super) making_addrs: FxHashMap<u64, u32>,
    /// True when at least one worker skipped a queued item because its `addr`
    /// was already in `making_addrs`, so `finish` wakes waiters once released.
    deferred_waiting: bool,
    /// Whether in-flight `addr` deduplication is enabled for this queue.
    dedup_addrs: bool,
}

impl Wants {
    pub(super) fn new(cap: usize) -> Wants {
        Wants {
            cap,
            watch: Watch::new(cap.saturating_mul(2).max(64)),
            dedup_addrs: true,
            ..Wants::default()
        }
    }

    pub(super) fn with_dedup(cap: usize, dedup_addrs: bool) -> Wants {
        Wants {
            dedup_addrs,
            ..Wants::new(cap)
        }
    }

    #[inline]
    fn mark_making(&mut self, addr: u64) {
        if self.dedup_addrs {
            *self.making_addrs.entry(addr).or_insert(0) += 1;
        }
    }

    #[inline]
    fn unmark_making(&mut self, addr: u64) -> bool {
        if !self.dedup_addrs {
            return false;
        }
        let Some(cnt) = self.making_addrs.get_mut(&addr) else {
            return false;
        };
        if *cnt <= 1 {
            self.making_addrs.remove(&addr);
            true
        } else {
            *cnt -= 1;
            false
        }
    }

    #[inline]
    fn addr_busy(&self, addr: u64) -> bool {
        self.dedup_addrs && self.making_addrs.contains_key(&addr)
    }

    #[cfg(test)]
    pub(super) fn owe(&mut self, slot: u64, want: Want, now: Instant, dropped: &mut Vec<u64>) -> Owe {
        let (out, _) = self.owe_inner(slot, want, now, Some(dropped));
        out
    }

    pub(super) fn owe_count(&mut self, slot: u64, want: Want, now: Instant) -> (Owe, usize) {
        self.owe_inner(slot, want, now, None)
    }

    fn owe_inner(
        &mut self,
        slot: u64,
        want: Want,
        now: Instant,
        mut dropped: Option<&mut Vec<u64>>,
    ) -> (Owe, usize) {
        self.watch.remove(slot);
        let mut unmark = None;
        let out = match self.entries.get_mut(&slot) {
            Some(e) if e.want == want => match e.phase {
                Phase::Queued | Phase::Making => return (Owe::Pending, 0),
                Phase::Failed(at) if now.saturating_duration_since(at) < RETRY_AFTER => {
                    return (Owe::Cooldown, 0);
                }
                Phase::Failed(_) => {
                    e.phase = Phase::Queued;
                    self.queued += 1;
                    self.order.push_back(slot);
                    Owe::Queued
                }
            },
            Some(e) => {
                if e.phase == Phase::Making {
                    unmark = Some(e.want.addr);
                }
                if e.phase != Phase::Queued {
                    self.queued += 1;
                    self.order.push_back(slot);
                }
                e.want = want;
                e.phase = Phase::Queued;
                Owe::Queued
            }
            None => {
                self.entries.insert(slot, Entry { want, phase: Phase::Queued });
                self.queued += 1;
                self.order.push_back(slot);
                Owe::Queued
            }
        };
        if let Some(addr) = unmark {
            self.unmark_making(addr);
        }
        let mut dropped_n = 0usize;
        while self.queued > self.cap || self.order.len() > 2 * self.cap + 16 {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&old).is_some_and(|e| e.phase == Phase::Queued) {
                if let Some(evicted) = self.entries.remove(&old) {
                    self.watch.push(old, evicted.want, now);
                }
                self.queued -= 1;
                dropped_n += 1;
                if let Some(d) = dropped.as_deref_mut() {
                    d.push(old);
                }
            }
        }
        (out, dropped_n)
    }

    pub(super) fn take(&mut self) -> Option<(u64, Want)> {
        let mut deferred_n = 0u64;
        let out = self.take_inner(&mut deferred_n);
        if deferred_n > 0 {
            super::note_addr_deferred(deferred_n);
        }
        out
    }

    fn take_inner(&mut self, deferred_n: &mut u64) -> Option<(u64, Want)> {
        let mut deferred: smallvec::SmallVec<[u64; 16]> = smallvec::SmallVec::new();
        let mut scanned = 0usize;
        let mut picked = None;
        while let Some(slot) = self.order.pop_back() {
            let Some(e) = self.entries.get_mut(&slot) else {
                continue;
            };
            if e.phase != Phase::Queued {
                continue;
            }
            let addr = e.want.addr;
            if self.dedup_addrs && self.making_addrs.contains_key(&addr) {
                *deferred_n += 1;
                deferred.push(slot);
                scanned += 1;
                if scanned >= ADDR_SCAN_LIMIT {
                    break;
                }
                continue;
            }
            let want = e.want;
            e.phase = Phase::Making;
            self.queued -= 1;
            self.mark_making(addr);
            picked = Some((slot, want));
            break;
        }
        if !deferred.is_empty() {
            for slot in deferred.into_iter().rev() {
                self.order.push_back(slot);
            }
            if picked.is_none() {
                self.deferred_waiting = true;
            }
        }
        picked
    }

    pub(super) fn take_watch(
        &mut self,
        now: Instant,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) -> Option<(u64, Want)> {
        let mut deferred_n = 0u64;
        for _ in 0..max_scan {
            let Some((slot, want)) = self.watch.pop_ready(now, max_scan, &slot_live, &addr_ready)
            else {
                break;
            };
            if self.addr_busy(want.addr) {
                self.watch.push(slot, want, now);
                self.deferred_waiting = true;
                deferred_n += 1;
                continue;
            }
            match self.entries.get_mut(&slot) {
                Some(e) if matches!(e.phase, Phase::Queued | Phase::Making) => continue,
                Some(e) => {
                    e.want = want;
                    e.phase = Phase::Making;
                }
                None => {
                    self.entries.insert(slot, Entry { want, phase: Phase::Making });
                }
            }
            self.mark_making(want.addr);
            if deferred_n > 0 {
                super::note_addr_deferred(deferred_n);
            }
            return Some((slot, want));
        }
        if deferred_n > 0 {
            super::note_addr_deferred(deferred_n);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_batch_into(
        &mut self,
        out: &mut Vec<(u64, Want)>,
        max: usize,
        now: Instant,
        watch_turn: bool,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) {
        out.clear();
        let mut deferred_n = 0u64;
        if watch_turn {
            while out.len() < max {
                let Some(job) = self.take_watch(now, max_scan, &slot_live, &addr_ready) else {
                    break;
                };
                out.push(job);
            }
        }
        while out.len() < max {
            let Some(job) = self.take_inner(&mut deferred_n) else {
                break;
            };
            out.push(job);
        }
        if !watch_turn {
            while out.len() < max {
                let Some(job) = self.take_watch(now, max_scan, &slot_live, &addr_ready) else {
                    break;
                };
                out.push(job);
            }
        }
        if deferred_n > 0 {
            super::note_addr_deferred(deferred_n);
        }
    }

    pub(super) fn finish(&mut self, slot: u64, want: &Want, made: bool, now: Instant) -> Finish {
        let Some(e) = self.entries.get_mut(&slot) else {
            return Finish::Superseded;
        };
        if e.want != *want || e.phase != Phase::Making {
            return Finish::Superseded;
        }
        let out = if made {
            self.entries.remove(&slot);
            self.watch.remove(slot);
            Finish::Write
        } else {
            e.phase = Phase::Failed(now);
            self.watch.push(slot, *want, now + RETRY_AFTER);
            Finish::Failed
        };
        self.unmark_making(want.addr);
        out
    }

    #[inline]
    pub(super) fn take_wake_deferred(&mut self) -> bool {
        if self.deferred_waiting && (self.queued > 0 || !self.watch.is_empty()) {
            self.deferred_waiting = false;
            true
        } else {
            false
        }
    }

    pub(super) fn queued(&self) -> usize {
        self.queued
    }

    /// Releases overgrown hash-table / ring capacity once the queue is completely idle.
    pub(super) fn shrink_idle(&mut self) -> bool {
        let mut shrank = self.watch.shrink_idle();
        if self.entries.is_empty() && self.making_addrs.is_empty() {
            if self.entries.capacity() > 64 {
                self.entries = FxHashMap::default();
                shrank = true;
            }
            if self.order.capacity() > 64 {
                self.order = VecDeque::new();
                shrank = true;
            }
            if self.making_addrs.capacity() > 64 {
                self.making_addrs = FxHashMap::default();
                shrank = true;
            }
        }
        shrank
    }

    pub(super) fn retire_range(&mut self, start: u64, end: u64) {
        if !self.entries.is_empty() {
            let mut released_addrs: smallvec::SmallVec<[u64; 16]> = smallvec::SmallVec::new();
            self.entries.retain(|&slot, e| {
                let keep = slot < start || slot >= end;
                if !keep {
                    match e.phase {
                        Phase::Queued => self.queued = self.queued.saturating_sub(1),
                        Phase::Making => released_addrs.push(e.want.addr),
                        Phase::Failed(_) => {}
                    }
                }
                keep
            });
            for addr in released_addrs {
                self.unmark_making(addr);
            }
        }
        self.watch.retire_range(start, end);
        if self.entries.is_empty() {
            self.order.clear();
            self.queued = 0;
            self.making_addrs.clear();
            self.deferred_waiting = false;
        }
    }
}

#[cfg(test)]
mod watch_tests {
    use super::*;

    fn mk_want(addr: u64) -> Want {
        Want {
            addr,
            desc: ResourceDesc::from_words([0; 14]),
            words: [1, addr as u32, 0],
            first: 0,
            plane: crate::target::Plane::Default,
            view_dxgi: 0,
            shape: victory_vulkan::view_shape::ViewShape::PLAIN,
            expect_dev_addr: true,
        }
    }

    #[test]
    fn watch_rotates_past_unmapped_early_wants_without_starving_later_textures() {
        let mut w = Wants::new(2);
        let t0 = Instant::now();
        let mut dropped = vec![];
        for i in 1..=4u64 {
            w.owe(i * 32, mk_want(i), t0, &mut dropped);
        }
        assert_eq!(dropped, [32, 64]);
        assert_eq!(w.take().unwrap().0, 128);
        assert_eq!(w.take().unwrap().0, 96);
        assert!(w.take().is_none());

        let (s, _) = w
            .take_watch(t0, 8, |_, _| true, |addr| addr == 2)
            .expect("ready watched slot 64 must not be starved by unmapped slot 32");
        assert_eq!(s, 64);
        assert_eq!(w.finish(s, &mk_want(2), true, t0), Finish::Write);

        assert!(w.take_watch(t0, 8, |_, _| true, |addr| addr == 2).is_none());
        let (s2, want1) = w.take_watch(t0, 8, |_, _| true, |addr| addr == 1).unwrap();
        assert_eq!(s2, 32);
        assert_eq!(w.finish(s2, &want1, false, t0), Finish::Failed);
        assert!(w.take_watch(t0, 8, |_, _| true, |_| true).is_none());
        let (s3, _) = w.take_watch(t0 + RETRY_AFTER, 8, |_, _| true, |_| true).unwrap();
        assert_eq!(s3, 32);
    }

    #[test]
    fn take_batch_into_reuses_buffer_and_shrink_idle_releases_oversized_maps() {
        let mut w = Wants::new(128);
        let t0 = Instant::now();
        let mut dropped = vec![];
        for i in 1..=80u64 {
            w.owe(i * 32, mk_want(i), t0, &mut dropped);
        }
        let mut buf = Vec::with_capacity(4);
        let cap = buf.capacity();
        w.take_batch_into(&mut buf, 2, t0, false, 8, |_, _| true, |_| true);
        assert_eq!(buf.iter().map(|&(s, _)| s).collect::<Vec<_>>(), [80 * 32, 79 * 32]);
        assert_eq!(buf.capacity(), cap);
        // Drain completely and verify shrink_idle releases bloated map capacity.
        while let Some((s, wt)) = w.take() {
            w.finish(s, &wt, true, t0);
        }
        for (s, wt) in buf.drain(..) {
            w.finish(s, &wt, true, t0);
        }
        assert!(w.entries.capacity() > 64);
        assert!(w.shrink_idle());
        assert_eq!(w.entries.capacity(), 0);
        assert!(!w.shrink_idle());
    }
}
