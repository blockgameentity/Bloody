//! Device-free pending queue for non-blocking `vkQueueBindSparse` batching.
//!
//! Producers (`enqueue_bind`, `enqueue_unbind_after`) only touch the pending lists under `Window::inner`,
//! never touching Vulkan or `Books`. Consumers (`flush_for_submit`, `drain`, `release`) hold `queue_lock`,
//! snapshot a [`FlushPlan`] under `inner`, drop `inner` before submitting `vkQueueBindSparse`, and commit
//! [`Books`] updates only after submission succeeds.

use std::collections::BTreeSet;
use std::ops::Range;

use super::books::Books;
use super::order::{self, Mark, Unbinds};
use super::plan::{self, Bind};

/// One queued window binding request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingBind {
    pub off: u64,
    pub len: u64,
    pub owner: u64,
    pub memory_offset: u64,
    /// `true` for typed device memory: repeating an already-live page binding is a no-op.
    pub typed: bool,
}

/// [`DeferredRange::owner`] of a range to unbind whoever holds it: a queued bind there was dropped, and it had cancelled the
/// unbind of what lay below. A later bind of the range takes it out of the list, so nothing newer is ever unbound.
const ANY: u64 = 0;

/// One queued range unbind waiting for GPU timeline `mark` to complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeferredRange {
    pub off: u64,
    pub len: u64,
    pub owner: u64,
    pub mark: Mark,
}

/// One unbind step that must wait on `mark` before subsequent binds in the same batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderedUnbind {
    pub owner: u64,
    pub mark: Mark,
    pub ranges: Vec<Range<u64>>,
}

/// Snapshot of sparse work ready to be submitted without holding `inner`.
#[derive(Default, Debug)]
pub struct FlushPlan {
    pub ordered_unbinds: Vec<OrderedUnbind>,
    pub unbind_ranges: Vec<Range<u64>>,
    pub binds: Vec<PendingBind>,
    pub repeats: u64,
    pub hazard: bool,
    pub mark: Option<Mark>,
}

impl FlushPlan {
    pub fn is_empty(&self) -> bool {
        self.ordered_unbinds.is_empty() && self.unbind_ranges.is_empty() && self.binds.is_empty()
    }
}

/// Pure pending-queue + book state guarded by `Window::inner`.
#[derive(Default)]
pub struct PendingQueue {
    pub books: Books,
    pub(super) overlay: super::overlay::Overlay,
    pub deferred_mem: Unbinds,
    pub deferred_ranges: Vec<DeferredRange>,
    pub queued_binds: Vec<PendingBind>,
    pub queued_unbinds: Vec<(u64, u64, u64)>,
    /// A flush that holds binds is with the driver and not booked yet.
    pub sending: bool,
}

impl PendingQueue {
    pub fn is_idle(&self) -> bool {
        self.queued_binds.is_empty()
            && self.queued_unbinds.is_empty()
            && self.deferred_mem.is_empty()
            && self.deferred_ranges.is_empty()
    }

    /// Whether work is queued that a submission must not pass.
    pub fn has_queued(&self) -> bool {
        !self.queued_binds.is_empty() || !self.queued_unbinds.is_empty()
    }

    /// Whether binds are queued that a submission must see before issuing.
    /// Plain `queued_unbinds` are always disjoint from `queued_binds` (`push_bind`
    /// strips overlaps) and may be applied asynchronously by `sparse-ahead`.
    #[inline]
    pub fn has_queued_binds(&self) -> bool {
        !self.queued_binds.is_empty()
    }

    /// Shrinks empty spike-grown queue vectors so burst allocations are returned to the OS.
    pub(super) fn shrink_if_idle(&mut self) {
        const MAX_CAP: usize = 4096;
        const KEEP_CAP: usize = 1024;
        if self.queued_binds.is_empty() && self.queued_binds.capacity() > MAX_CAP {
            self.queued_binds.shrink_to(KEEP_CAP);
        }
        if self.queued_unbinds.is_empty() && self.queued_unbinds.capacity() > MAX_CAP {
            self.queued_unbinds.shrink_to(KEEP_CAP);
        }
        if self.deferred_ranges.is_empty() && self.deferred_ranges.capacity() > MAX_CAP {
            self.deferred_ranges.shrink_to(KEEP_CAP);
        }
    }

    /// Prepares only `queued_binds` (plus any `ordered_unbinds` for memory handles
    /// reused by those binds), leaving `queued_unbinds` and `deferred_ranges` for
    /// `sparse-ahead`.
    pub fn prepare_binds_only(&mut self, cur_mark: Option<Mark>) -> FlushPlan {
        let mut plan = FlushPlan::default();
        if self.queued_binds.is_empty() {
            return plan;
        }
        let reqs = std::mem::take(&mut self.queued_binds);
        Self::fill_binds(&self.books, &mut self.deferred_mem, reqs, &[], &[], cur_mark, &mut plan);
        plan
    }

    /// [`Self::prepare_flush`] for a thread that submits nothing: the plan holds no bind that needs an order. If a queued bind
    /// replaces a live page, or its memory has a release pending, all queued binds stay (`true`).
    pub fn prepare_ahead(&mut self, completed: Option<Mark>) -> (FlushPlan, bool) {
        let (books, deferred) = (&self.books, &self.deferred_mem);
        let ordered = self.queued_binds.iter().any(|b| deferred.holds(b.owner) || books.would_replace(b.off, b.len, b.owner, b.memory_offset));
        if !ordered {
            return (self.prepare_flush(completed, None), false);
        }
        let queued = std::mem::take(&mut self.queued_binds);
        let plan = self.prepare_flush(completed, None);
        self.queued_binds = queued;
        (plan, true)
    }

    pub fn has_ready_work(&self, completed: Option<Mark>) -> bool {
        if !self.queued_binds.is_empty() || !self.queued_unbinds.is_empty() {
            return true;
        }
        if let Some(c) = completed {
            return self.deferred_mem.has_ready(c)
                || self.deferred_ranges.iter().any(|d| order::reached(d.mark, c));
        }
        false
    }

    /// Queues a bind, cancelling or splitting any overlapping queued unbinds, deferred range
    /// unbinds, or earlier queued binds for the same window range so queued binds stay disjoint.
    pub fn push_bind(&mut self, req: PendingBind) {
        let (lo, hi) = (req.off, req.off + req.len);
        split_ranges_out(&mut self.deferred_ranges, lo, hi, |d| (d.off, d.off + d.len), |d, s, e| {
            DeferredRange { off: s, len: e - s, ..d }
        });
        split_ranges_out(&mut self.queued_unbinds, lo, hi, |u| (u.0, u.0 + u.1), |u, s, e| {
            (s, e - s, u.2)
        });
        split_ranges_out(&mut self.queued_binds, lo, hi, |b| (b.off, b.off + b.len), |b, s, e| {
            let shift = s - b.off;
            PendingBind { off: s, len: e - s, memory_offset: b.memory_offset + shift, ..b }
        });
        if let Some(last) = self.queued_binds.last_mut()
            && last.owner == req.owner
            && last.typed == req.typed
            && last.off + last.len == req.off
            && last.memory_offset + last.len == req.memory_offset
        {
            last.len += req.len;
        } else {
            self.queued_binds.push(req);
        }
    }

    /// Answers the ranges whose bind was dropped.
    pub(super) fn cancel_bind_range(&mut self, off: u64, len: u64, owner: u64) -> Vec<Range<u64>> {
        let (lo, hi) = (off, off + len);
        // Remove matching-owner slices from unsubmitted `queued_binds`.
        let mut next_binds = Vec::with_capacity(self.queued_binds.len());
        let mut dropped = Vec::new();
        for b in self.queued_binds.drain(..) {
            let (bs, be) = (b.off, b.off + b.len);
            if b.owner != owner || be <= lo || bs >= hi {
                next_binds.push(b);
                continue;
            }
            dropped.push(bs.max(lo)..be.min(hi));
            if bs < lo {
                next_binds.push(PendingBind { len: lo - bs, ..b });
            }
            if be > hi {
                let shift = hi - bs;
                next_binds.push(PendingBind {
                    off: hi,
                    len: be - hi,
                    memory_offset: b.memory_offset + shift,
                    ..b
                });
            }
        }
        self.queued_binds = next_binds;
        dropped
    }

    /// Drops every queued bind of `owner`. What lay below goes after `mark`; a host import the window
    /// still keeps there comes back.
    pub(super) fn drop_binds_of(&mut self, owner: u64, mark: Option<Mark>) {
        let dropped: Vec<Range<u64>> = self.queued_binds.iter().filter(|b| b.owner == owner).map(|b| b.off..b.off + b.len).collect();
        self.queued_binds.retain(|b| b.owner != owner);
        let Some(mark) = mark else { return };
        for range in dropped {
            for gap in self.overlay.hosts.gaps(range.clone()) {
                self.defer(gap, ANY, mark);
            }
            for (span, host, memory_offset) in self.overlay.hosts.bindings(range) {
                self.push_bind(PendingBind { off: span.start, len: span.end - span.start, owner: host, memory_offset, typed: true });
            }
        }
    }

    /// Replaces what `owner` has pending there. Another owner's entry stays: its page may be the one that is mapped.
    fn defer(&mut self, range: Range<u64>, owner: u64, mark: Mark) {
        let (mut mine, others): (Vec<_>, Vec<_>) = self.deferred_ranges.drain(..).partition(|d| d.owner == owner);
        self.deferred_ranges = others;
        split_ranges_out(&mut mine, range.start, range.end, |d| (d.off, d.off + d.len), |d, s, e| DeferredRange { off: s, len: e - s, ..d });
        self.deferred_ranges.append(&mut mine);
        self.deferred_ranges.push(DeferredRange { off: range.start, len: range.end - range.start, owner, mark });
    }

    /// Queues a range unbind for `(off, len, owner)` after `mark` completes.
    /// Any still-unsubmitted queued bind for the same `(owner)` overlapping `off..off+len`
    /// is cancelled directly instead of binding and immediately unbinding it.
    pub fn push_unbind_after(&mut self, off: u64, len: u64, owner: u64, mark: Mark) {
        if len == 0 {
            return;
        }
        let dropped = self.cancel_bind_range(off, len, owner);
        self.defer(off..off + len, owner, mark);
        for range in dropped {
            self.defer(range, ANY, mark);
        }
    }

    /// Builds a [`FlushPlan`] by draining queued work and ready deferred unbinds without mutating `self.books`.
    pub fn prepare_flush(&mut self, completed: Option<Mark>, cur_mark: Option<Mark>) -> FlushPlan {
        let mut plan = FlushPlan::default();
        let mut unbound_ranges: Vec<Range<u64>> = Vec::new();
        let mut removed_mem_owners: Vec<u64> = Vec::new();

        if let Some(c) = completed {
            let ready_owners = self.deferred_mem.ready_owners(c);
            for &owner in &ready_owners {
                for r in peek_owner_ranges(&self.books, owner) {
                    unbound_ranges.push(r);
                }
            }
            self.deferred_mem.remove_owners(&ready_owners);
            removed_mem_owners.extend(ready_owners);

            let mut keep = Vec::with_capacity(self.deferred_ranges.len());
            for d in self.deferred_ranges.drain(..) {
                if order::reached(d.mark, c) {
                    for r in peek_slice_ranges(&self.books, d.off, d.len, d.owner) {
                        unbound_ranges.push(r);
                    }
                } else {
                    keep.push(d);
                }
            }
            self.deferred_ranges = keep;
        }

        for (off, len, owner) in self.queued_unbinds.drain(..) {
            for r in peek_slice_ranges(&self.books, off, len, owner) {
                unbound_ranges.push(r);
            }
        }

        let reqs = std::mem::take(&mut self.queued_binds);
        Self::fill_binds(
            &self.books,
            &mut self.deferred_mem,
            reqs,
            &unbound_ranges,
            &removed_mem_owners,
            cur_mark,
            &mut plan,
        );
        plan.unbind_ranges = merge_ranges(unbound_ranges);
        plan
    }

    fn fill_binds(
        books: &Books,
        deferred_mem: &mut Unbinds,
        reqs: Vec<PendingBind>,
        unbound_ranges: &[Range<u64>],
        removed_mem_owners: &[u64],
        cur_mark: Option<Mark>,
        plan: &mut FlushPlan,
    ) {
        // If any queued bind reuses a memory handle with a pending deferred release, unbind its old
        // pages first after its retract mark so the deferred release won't later wipe new pages.
        let owners: BTreeSet<u64> = reqs.iter().map(|r| r.owner).collect();
        for owner in owners {
            if let Some(mark) = deferred_mem.take(owner) {
                let ranges = peek_owner_ranges(books, owner);
                if !ranges.is_empty() {
                    plan.ordered_unbinds.push(OrderedUnbind { owner, mark, ranges });
                }
            }
        }

        let ordered_removed_owners: BTreeSet<u64> = plan
            .ordered_unbinds
            .iter()
            .map(|o| o.owner)
            .chain(removed_mem_owners.iter().copied())
            .collect();

        for r in reqs {
            let cleared = overlaps_any(unbound_ranges, r.off, r.off + r.len)
                || ordered_removed_owners.contains(&r.owner);
            if r.typed && !cleared && books.is_bound(r.off, r.len, r.owner, r.memory_offset) {
                plan.repeats += 1;
                continue;
            }
            if !cleared && books.would_replace(r.off, r.len, r.owner, r.memory_offset) {
                plan.hazard = true;
            }
            plan.binds.push(r);
        }

        if plan.hazard {
            plan.mark = cur_mark;
        }
    }

    /// Commits a succeeded [`FlushPlan`] to `self.books`.
    pub fn commit_flush(&mut self, plan: &FlushPlan) {
        for o in &plan.ordered_unbinds {
            let _ = self.books.release_all(o.owner);
        }
        for r in &plan.unbind_ranges {
            self.books.remove_range(r.clone());
        }
        for b in &plan.binds {
            self.books.bind(b.off, b.len, b.owner, b.memory_offset);
        }
    }
}

/// Helper converting `PendingBind` slice into merged `plan::Bind` entries (already disjoint).
pub fn merged_binds(binds: &[PendingBind]) -> Vec<Bind> {
    let raw: Vec<Bind> = binds
        .iter()
        .map(|b| Bind { off: b.off, len: b.len, memory: b.owner, memory_offset: b.memory_offset })
        .collect();
    if plan::disjoint(&raw) {
        plan::merge_in_order(&raw)
    } else {
        raw
    }
}

fn peek_owner_ranges(books: &Books, owner: u64) -> Vec<Range<u64>> {
    books.ranges_of(owner)
}

fn peek_slice_ranges(books: &Books, off: u64, len: u64, owner: u64) -> Vec<Range<u64>> {
    if owner == ANY {
        return books.bindings(off..off + len).into_iter().map(|(r, ..)| r).collect();
    }
    books.ranges_in(off, len, owner)
}

fn overlaps_any(ranges: &[Range<u64>], lo: u64, hi: u64) -> bool {
    ranges.iter().any(|r| r.start < hi && r.end > lo)
}

fn merge_ranges(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_by_key(|r| r.start);
    let mut out: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if r.start >= r.end {
            continue;
        }
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

fn split_ranges_out<T: Copy>(
    list: &mut Vec<T>,
    lo: u64,
    hi: u64,
    bounds: impl Fn(T) -> (u64, u64),
    slice: impl Fn(T, u64, u64) -> T,
) {
    if !list.iter().any(|&item| {
        let (s, e) = bounds(item);
        s < hi && e > lo
    }) {
        return;
    }
    let mut out = Vec::with_capacity(list.len() + 2);
    for item in list.drain(..) {
        let (s, e) = bounds(item);
        if e <= lo || s >= hi {
            out.push(item);
            continue;
        }
        if s < lo {
            out.push(slice(item, s, lo));
        }
        if e > hi {
            out.push(slice(item, hi, e));
        }
    }
    *list = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = 0x1_0000;

    fn pb(off_p: u64, len_p: u64, owner: u64, mem_p: u64) -> PendingBind {
        PendingBind { off: off_p * P, len: len_p * P, owner, memory_offset: mem_p * P, typed: true }
    }

    #[test]
    fn queued_binds_coalesce_and_split_overlaps() {
        let mut q = PendingQueue::default();
        q.push_bind(pb(0, 4, 1, 10));
        // Overwrite middle two pages with owner 2 -> splits into [0..1), [3..4), [1..3).
        q.push_bind(pb(1, 2, 2, 0));
        assert_eq!(q.queued_binds.len(), 3);
        assert_eq!((q.queued_binds[0].off, q.queued_binds[0].len, q.queued_binds[0].owner), (0, P, 1));
        assert_eq!((q.queued_binds[1].off, q.queued_binds[1].len, q.queued_binds[1].owner, q.queued_binds[1].memory_offset), (3 * P, P, 1, 13 * P));
        assert_eq!((q.queued_binds[2].off, q.queued_binds[2].len, q.queued_binds[2].owner), (P, 2 * P, 2));
    }

    #[test]
    fn rebind_cancels_deferred_range_unbind_and_detects_hazard() {
        let mut q = PendingQueue::default();
        q.push_bind(pb(0, 1, 1, 0));
        let p1 = q.prepare_flush(Some([0, 0]), Some([1, 0]));
        assert!(!p1.hazard);
        q.commit_flush(&p1);

        // Demote page 0 after mark [2, 0]; mark not reached yet.
        q.push_unbind_after(0, P, 1, [2, 0]);
        let p_empty = q.prepare_flush(Some([1, 0]), Some([2, 0]));
        assert!(p_empty.is_empty());

        // Re-promote page 0 to owner 2 BEFORE mark [2, 0] completes.
        q.push_bind(pb(0, 1, 2, 5));
        assert!(q.deferred_ranges.is_empty(), "stale deferred unbind must be cancelled");
        let p2 = q.prepare_flush(Some([1, 0]), Some([3, 0]));
        assert!(p2.hazard, "books still shows owner 1, so rebind carries ORDER wait");
        assert_eq!(p2.mark, Some([3, 0]));
        q.commit_flush(&p2);
        assert!(q.books.is_bound(0, P, 2, 5 * P));

        // Even after mark [2, 0] completes, owner 2 remains bound.
        let p3 = q.prepare_flush(Some([10, 0]), Some([10, 0]));
        assert!(p3.is_empty());
        assert!(q.books.is_bound(0, P, 2, 5 * P));
    }

    #[test]
    fn unbind_after_on_unsubmitted_bind_cancels_instead_of_submitting() {
        let mut q = PendingQueue::default();
        q.push_bind(pb(0, 2, 9, 4));
        q.push_unbind_after(P, P, 9, [5, 0]);
        let plan = q.prepare_flush(Some([0, 0]), Some([1, 0]));
        assert_eq!(plan.binds.len(), 1);
        assert_eq!((plan.binds[0].off, plan.binds[0].len), (0, P));
    }

    #[test]
    fn ready_deferred_range_unbinds_only_still_owned_range() {
        let mut q = PendingQueue::default();
        q.push_bind(pb(0, 2, 1, 0));
        let p1 = q.prepare_flush(None, None);
        q.commit_flush(&p1);

        q.push_unbind_after(0, 2 * P, 1, [4, 0]);
        let p2 = q.prepare_flush(Some([3, 0]), None);
        assert!(p2.is_empty());

        let p3 = q.prepare_flush(Some([4, 0]), None);
        assert_eq!(p3.unbind_ranges, vec![0..2 * P]);
        q.commit_flush(&p3);
        assert_eq!(q.books.bound_bytes(), 0);
    }

    #[test]
    fn push_bind_coalesces_contiguous_same_owner_runs() {
        let mut q = PendingQueue::default();
        q.push_bind(pb(0, 1, 7, 10));
        q.push_bind(pb(1, 1, 7, 11));
        q.push_bind(pb(2, 1, 7, 12));
        // Disjoint memory_offset stays separate.
        q.push_bind(pb(3, 1, 7, 20));
        // Different owner stays separate.
        q.push_bind(pb(4, 1, 8, 21));
        assert_eq!(q.queued_binds.len(), 3);
        assert_eq!((q.queued_binds[0].off, q.queued_binds[0].len, q.queued_binds[0].memory_offset), (0, 3 * P, 10 * P));
        assert_eq!((q.queued_binds[1].off, q.queued_binds[1].len, q.queued_binds[1].memory_offset), (3 * P, P, 20 * P));
        assert_eq!((q.queued_binds[2].off, q.queued_binds[2].len, q.queued_binds[2].owner), (4 * P, P, 8));
    }
}
