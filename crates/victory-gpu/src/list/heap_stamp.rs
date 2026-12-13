//! Stamping the descriptors a heap publish gathered, and recording the result ([`super::word`]).

use super::*;
use crate::list::stamp::{Stamp, stamp_slot_with};

/// Writes the descriptor at `at` (heap offset `offset` from `start`) into the
/// P1 mirror, when one is open and the record names something a buffer
/// descriptor can express. Answers whether it did.
///
/// The heap descriptor a translated shader reads is a *buffer* descriptor: a
/// device address and a size, no `VkBuffer`. A texture-only record has no
/// address here and stays for the stamp path, which knows how to place a
/// texture in Set 1.
pub(super) fn mirror_index(start: u64, offset: u64, step: u64, words: &[u32; 3]) -> bool {
    let index = match u32::try_from(offset / step.max(1)) {
        Ok(index) => index,
        Err(_) => return false,
    };
    // Indices from SET1_BASE up belong to the Set 1 / Set 2 mirror region.
    if index >= victory_vulkan::desc_heap::sets::SET1_BASE {
        return false;
    }
    let address = u64::from(words[1]) | (u64::from(words[2]) << 32);
    // A record with no address is not a buffer descriptor; leave it to the
    // stamp, which handles the texture case. `words[0]` is the view tag.
    if address < 0x10000 || words[0] != 0x4549_5676 {
        return false;
    }
    let _ = start;
    // A megabyte is the bound the title's own descriptors use for a buffer
    // root; the heap descriptor carries the address, and a shader's own
    // offsets stay inside what the title placed.
    victory_vulkan::desc_heap::with(|mirror| mirror.write_storage_buffer(index, address, 1 << 20).is_ok())
        .unwrap_or(false)
}

/// What stamping one job left: index, the words stamped for, the state, whether to retry later.
pub(super) type Stamped = (usize, [u32; 3], State, bool);

/// Stamps `jobs` (in parallel past a threshold): no lock held.
pub(super) fn stamp_jobs(start: u64, step: u64, jobs: &[Job]) -> Vec<Stamped> {
    heap_scan::map_jobs(jobs, |job| {
        // P1 (`VICTORY_DESC_HEAP=1`): a heap descriptor goes into *our* heap at
        // the title's own index, and the title's bytes are left alone. That is
        // the whole point of the mirror -- a shader indexes the heap directly,
        // so nothing has to be stamped into the title's memory for it. Falls
        // through to the stamp when the mirror is not open (the default).
        if mirror_index(start, job.i as u64 * step, step, &job.words) {
            return (job.i, job.words, State::Done, false);
        }
        let (state, retry) = match stamp_slot_with(start + job.i as u64 * step, Some(job.words)) {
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

