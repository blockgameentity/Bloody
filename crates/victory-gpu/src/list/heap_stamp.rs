//! Stamping the descriptors a heap publish gathered, and recording the result ([`super::word`]).

use super::*;
use crate::list::stamp::{Stamp, stamp_slot_with};

/// Only mirror the resolved device range. The record header contains a view
/// index and generation, and shaders using the fallback still need the stamp.
pub(in crate::list) fn mirror_buffer(i: usize, address: u64, size: u32) -> bool {
    use victory_vulkan::desc_heap::{self, Want};
    if i >= desc_heap::sets::SET1_BASE as usize || address == 0 || size == 0 {
        return true;
    }
    let index = i as u32;
    let bytes = u64::from(size);
    desc_heap::with(|mirror| {
        !mirror.is_stale(index, Want::buffer(address, bytes))
            || mirror.write_storage_buffer(index, address, bytes).is_ok()
    }).unwrap_or(true)
}

/// What stamping one job left: index, the words stamped for, the state, whether to retry later.
pub(super) type Stamped = (usize, [u32; 3], State, bool);

/// Stamps `jobs` (in parallel past a threshold): no lock held.
pub(super) fn stamp_jobs(start: u64, step: u64, jobs: &[Job]) -> Vec<Stamped> {
    heap_scan::map_jobs(jobs, |job| {
        let slot = start + job.i as u64 * step;
        let stamp = if victory_vulkan::desc_heap::ready() {
            crate::list::stamp::stamp_heap(slot, job.words, job.i)
        } else {
            stamp_slot_with(slot, Some(job.words))
        };
        let (state, retry) = match stamp {
            Stamp::Nothing => (State::Open, false),
            Stamp::Done => (State::Done, false),
            Stamp::Owed => (State::Deferred, false),
            Stamp::Retry => (State::Open, true),
        };
        (job.i, job.words, state, retry)
    })
}

/// Records what [`stamp_jobs`] left in `seen`. `deferred_only`: the results of the `heap-sweep`
/// thread, which write a slot only while it is still marked `Deferred` for the words stamped (a
/// publish that found newer words owns the slot since).
pub(super) fn commit(start: u64, count: u32, step: u64, results: Vec<Stamped>, deferred_only: bool) {
    if results.is_empty() {
        return;
    }
    let mut heap = HEAP.lock();
    if heap.start != start || heap.count != count || heap.seen.len() != count as usize {
        return;
    }
    let readable = crate::resource::readable_end(start)
        .map_or(0, |end| (end.saturating_sub(start) / step.max(1)) as usize)
        .min(count as usize);
    let now = std::time::Instant::now();
    for (i, words, state, retry) in results {
        if deferred_only && heap.seen[i] != (words, State::Deferred) {
            continue;
        }
        // Only commit `Done`/`Deferred` if the slot still carries the
        // exact words we stamped; otherwise keep it `Open` for re-scan.
        if state == State::Open || (i < readable && heap.read(i) == words) {
            heap.seen[i] = (words, state);
        } else {
            heap.seen[i] = (words, State::Open);
        }
        if retry {
            heap.record_retry(i, words, now);
        } else {
            heap.clear_retry(i);
        }
    }
    if deferred_only {
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
}
