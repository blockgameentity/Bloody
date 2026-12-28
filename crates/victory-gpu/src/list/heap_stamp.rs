//! Stamping the descriptors a heap publish gathered, and recording the result ([`super::word`]).

use super::*;
use crate::list::heap_transient;
use crate::list::stamp::{Stamp, stamp_slot_with};

#[path = "heap_urgent.rs"]
mod urgent;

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

/// Descriptor record magic tag (`descriptor::VIEW_TAG`).
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

#[cold]
fn init_skip_non_view(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_HEAP_EMPTY_SKIP").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether `publish_once` skips empty/non-record slots instead of sending them
/// through `stamp_jobs` and re-locking `HEAP` in `commit` (`VICTORY_HEAP_EMPTY_SKIP=0` = off).
#[inline]
pub(super) fn skip_non_view() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_skip_non_view(&ON),
    }
}

/// What stamping one job left: index, the words stamped for, the state, whether to retry later.
pub(super) type Stamped = (usize, [u32; 3], State, bool);

/// Settles transient/empty/non-record slots (`words[0] != VIEW_TAG`) directly in
/// `seen` in a single pass and splits `later` into immediate vs deferred sweep jobs.
pub(super) fn prepare_jobs(
    heap: &mut Heap,
    jobs: &mut Vec<Job>,
    later: Vec<Job>,
    skip_empty: bool,
) -> (Vec<Job>, usize) {
    let transient = heap_transient::enabled();
    let (start, step) = (heap.start, heap.step.max(1));
    let direct_transient = transient && step == 32;
    let mut dropped = 0usize;
    let mut settled = 0usize;
    if transient || skip_empty {
        jobs.retain(|job| {
            let is_trans = if direct_transient {
                heap_transient::is_index(job.i)
            } else {
                transient && heap_transient::is(start + job.i as u64 * step)
            };
            if is_trans {
                heap.seen[job.i] = Seen(job.words, State::Done);
                heap.clear_retry(job.i);
                dropped += 1;
                settled += 1;
                return false;
            }
            if skip_empty && job.words[0] != VIEW_TAG {
                heap.seen[job.i] = Seen(job.words, State::Done);
                heap.clear_retry(job.i);
                settled += 1;
                return false;
            }
            true
        });
    }
    let mut deferred = if !later.is_empty() && heap_sweep::enabled() {
        Vec::with_capacity(later.len())
    } else {
        Vec::new()
    };
    for job in later {
        let is_trans = if direct_transient {
            heap_transient::is_index(job.i)
        } else {
            transient && heap_transient::is(start + job.i as u64 * step)
        };
        if is_trans {
            heap.seen[job.i] = Seen(job.words, State::Done);
            heap.clear_retry(job.i);
            dropped += 1;
            settled += 1;
        } else if skip_empty && job.words[0] != VIEW_TAG {
            heap.seen[job.i] = Seen(job.words, State::Done);
            heap.clear_retry(job.i);
            settled += 1;
        } else if heap_sweep::deferrable(job.words) {
            heap.seen[job.i] = Seen(job.words, State::Deferred);
            deferred.push(job);
        } else {
            jobs.push(job);
        }
    }
    if dropped != 0 {
        heap_transient::jobs_dropped(dropped);
    }
    (deferred, settled)
}

/// Stamps `jobs` (in parallel past a threshold): no lock held.
/// Tests: hold it to keep every stamp phase (a worker publish between its address and its commit) from ending.
#[cfg(test)]
pub(super) static STAMP_GATE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[inline]
pub(super) fn stamp_one(start: u64, step: u64, job: &Job) -> Stamped {
    let slot = start + job.i as u64 * step;
    let _watch = crate::list::stamp_stall::enter(crate::list::stamp_stall::Kind::Stamp, slot);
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
}

/// Stamps `jobs` into `out`, reusing `out`'s allocation on both the serial and
/// parallel paths and hoisting `(stamp_index::epoch(), Keys::now())` via
/// [`crate::list::stamp_cbv::ScanGuard`].
pub(super) fn stamp_jobs_into(start: u64, step: u64, jobs: &[Job], out: &mut Vec<Stamped>) {
    if jobs.is_empty() {
        out.clear();
        return;
    }
    #[cfg(test)]
    drop(STAMP_GATE.lock());
    let _scan = crate::list::stamp_cbv::ScanGuard::enter();
    heap_scan::map_jobs_into(jobs, out, |job| stamp_one(start, step, job));
}

#[cfg(test)]
pub(super) fn stamp_jobs(start: u64, step: u64, jobs: &[Job]) -> Vec<Stamped> {
    let mut out = Vec::new();
    stamp_jobs_into(start, step, jobs, &mut out);
    out
}

/// Records what [`stamp_jobs`] left in `seen`. `deferred_only`: the results of the `heap-sweep`
/// thread, which write a slot only while it is still marked `Deferred` for the words stamped (a
/// publish that found newer words owns the slot since).
#[cfg(test)]
pub(super) fn commit(start: u64, count: u32, step: u64, results: Vec<Stamped>, deferred_only: bool) {
    commit_slice(start, count, step, &results, deferred_only);
}

pub(super) fn commit_slice(start: u64, count: u32, step: u64, results: &[Stamped], deferred_only: bool) {
    if results.is_empty() {
        return;
    }
    let mut heap = HEAP.lock();
    if heap.start != start || heap.count != count {
        return;
    }
    debug_assert_eq!(heap.step, step);
    commit_locked(&mut heap, results, deferred_only);
    if deferred_only {
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
}

/// [`commit_slice`] of results that belong to `heap`.
pub(super) fn commit_locked(heap: &mut Heap, results: &[Stamped], deferred_only: bool) {
    let (start, count, step) = (heap.start, heap.count, heap.step);
    if heap.seen.len() != count as usize {
        return;
    }
    let mut readable: Option<usize> = None;
    let mut now: Option<std::time::Instant> = None;
    let mut has_retries = heap.retries.as_ref().is_some_and(|m| !m.is_empty());
    let step_safe = step.max(1);
    for &(i, words, state, retry) in results {
        if deferred_only && heap.seen[i] != Seen(words, State::Deferred) {
            continue;
        }
        // Only commit `Done`/`Deferred` if the slot still carries the
        // exact words we stamped; otherwise keep it `Open` for re-scan.
        let keep = if state == State::Open {
            true
        } else {
            let r = *readable.get_or_insert_with(|| {
                crate::resource::readable_end(start)
                    .map_or(0, |end| (end.saturating_sub(start) / step_safe) as usize)
                    .min(count as usize)
            });
            i < r && heap.read(i) == words
        };
        heap.seen[i] = Seen(words, if keep { state } else { State::Open });
        if retry {
            let t = *now.get_or_insert_with(std::time::Instant::now);
            heap.record_retry(i, words, t);
            has_retries = true;
        } else if has_retries {
            heap.clear_retry(i);
            has_retries = heap.retry_bounds.is_some();
        }
    }
}

/// The buffer a heap record views: its view, title address, bytes and stride. `Err(true)`: the slot holds no view (nothing to
/// stamp), `Err(false)`: one that is no buffer, or whose buffer is not known here (the publish's).
fn buffer_of_slot(slot_addr: u64) -> Result<([u32; 3], crate::descriptor::View, u64, u32, u32), bool> {
    use crate::descriptor::View;
    let words = crate::descriptor::record_at(slot_addr).ok_or(true)?;
    let (view, [buffer, _]) = crate::descriptor::live::view_and_buffers_of_record(words).ok_or(true)?;
    let (target, bytes, stride) = match view {
        View::Constant(buf, size) => (buf, size, crate::list::stamp_view::cbv_stride()),
        View::Placed(unordered, res_words, desc) if res_words[0] == 1 => {
            let buf = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            if buf == 0 {
                return Err(false);
            }
            let total_sz = u64::from(crate::resource::ResourceDesc::from_words(res_words).buffer_byte_size());
            if desc[1] == 1 {
                let (off, sz, stride) = crate::list::stamp_view::buffer_view_window(unordered, &desc, total_sz);
                (buf.wrapping_add(off), sz, stride)
            } else {
                (buf, total_sz as u32, 0)
            }
        }
        View::Shader(_, desc) => resource_window(buffer, desc.as_ref(), false).ok_or(false)?,
        View::Unordered(_, _, desc) => resource_window(buffer, desc.as_ref(), true).ok_or(false)?,
        _ => return Err(false),
    };
    if target < 0x10000 {
        return Err(false);
    }
    Ok((words, view, target, bytes, stride))
}

/// The title memory of the buffer that the descriptor at `slot_addr` views.
pub(in crate::list) fn buffer_range(slot_addr: u64) -> Option<(u64, u32)> {
    buffer_of_slot(slot_addr).ok().map(|(_, _, at, len, _)| (at, len))
}

/// The buffer ranges a write through the descriptor at `slot_addr` can reach: the view's window, and its append counter's
/// buffer. Nothing for a slot that holds no unordered buffer view: an image is no title memory.
pub(crate) fn uav_ranges(slot_addr: u64) -> smallvec::SmallVec<[(u64, u64); 2]> {
    use crate::descriptor::View;
    let mut out = smallvec::SmallVec::new();
    if let Ok((_, view, at, len, _)) = buffer_of_slot(slot_addr)
        && matches!(view, View::Unordered(..) | View::Placed(true, ..))
    {
        if len != 0 {
            out.push((at, u64::from(len)));
        }
        if let View::Unordered(_, counter, _) = view
            && counter != 0
            && let Some((at, len)) = crate::resource::buffer_bytes(counter as crate::object::This)
        {
            out.push((at as u64, len));
        }
    }
    out
}

/// The window of a resource's `buffer` that `desc` views (all of it without one).
fn resource_window(buffer: Option<(u64, u64)>, desc: Option<&[u32; 10]>, unordered: bool) -> Option<(u64, u32, u32)> {
    let (ptr, sz) = buffer?;
    Some(match desc {
        Some(d) => {
            let (off, vsz, stride) = crate::list::stamp_view::buffer_view_window(unordered, d, sz);
            (ptr.wrapping_add(off), vsz, stride)
        }
        None => (ptr, sz.min(u64::from(u32::MAX)) as u32, 0),
    })
}

/// Whether [`restamp_buffer_slot`] would find the address in the tables as they are: no import to make, no tile to send home.
fn restamp_is_ready(slot_addr: u64) -> bool {
    match buffer_of_slot(slot_addr) {
        Ok((_, _, target, bytes, _)) => {
            crate::resource::covered_device_address(target, u64::from(bytes).max(1)).is_some_and(|dev| dev != target)
        }
        Err(_) => true,
    }
}

/// Fast-path re-stamp for a retired/demoted buffer descriptor in the bindless heap.
/// Returns `true` when the slot was handled (re-stamped or already overwritten/empty), or `false`
/// when it is non-buffer (e.g. a placed texture) or needs full `heap-publish` retry.
/// Never touches `PUBLISH`, `HEAP`, texture creation, detiling, or GPU waits.
pub(super) fn restamp_buffer_slot(slot_addr: u64, heap_index: Option<usize>) -> bool {
    use crate::descriptor::View;
    let (words, view, target_host, mut byte_size, buf_stride) = match buffer_of_slot(slot_addr) {
        Ok(found) => found,
        Err(done) => return done,
    };
    if matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
        crate::phys::vram_tiles_wait::note_view(target_host, u64::from(byte_size).max(1));
        crate::phys::vram_tiles::written::note_range(target_host, u64::from(byte_size).max(1));
    }
    let since = crate::list::stamp_index::epoch();
    let orig_size = byte_size;
    let dev_addr = crate::resource::stamp_device_address(target_host, u64::from(byte_size));
    if dev_addr == 0 || dev_addr == target_host {
        return false;
    }
    byte_size = crate::list::stamp_room::stamped_len(Some(target_host), dev_addr, byte_size);
    if orig_size > 0 && byte_size == 0 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    let dev_addr = match crate::dxr_view::slot_value(&view) {
        Some(top) => {
            byte_size = crate::dxr_view::slot_size(top, byte_size);
            top
        }
        None => dev_addr,
    };
    if crate::descriptor::record_at(slot_addr) != Some(words) {
        return true;
    }
    if !crate::list::stamp::write_words(slot_addr, dev_addr, byte_size, buf_stride) {
        return true;
    }
    crate::list::stamp::note_stamped(slot_addr, dev_addr, byte_size, Some(target_host), since);
    if victory_vulkan::desc_heap::ready()
        && let Some(i) = heap_index
        && target_host != dev_addr
        && !mirror_buffer(i, dev_addr, byte_size)
    {
        return false;
    }
    true
}

/// Queues retired/demoted buffer heap slots for re-stamping by the next draw/dispatch
/// ([`flush_urgent_ready`]) and at the latest before the next submit ([`flush_urgent`]), without forcing guest threads onto `PUBLISH`.
pub(crate) fn retry_retired(slots: &[u64]) {
    let (lo, hi) = (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed));
    let mut inside = slots.iter().copied().filter(|&at| at >= lo && at < hi).peekable();
    if inside.peek().is_some() {
        enqueue_urgent(inside);
        if fast_scan() && async_publish() && FAST_DEV_ADDR.load(Ordering::Relaxed) != 0 && should_wake_worker() {
            worker_wake();
        }
    }
}

static URGENT: urgent::Urgent = urgent::Urgent::new();

#[inline]
pub(super) fn urgent_pending() -> bool {
    URGENT.pending()
}

pub(super) fn enqueue_urgent(slots: impl Iterator<Item = u64>) {
    URGENT.enqueue(slots);
}

pub(super) fn clear_urgent() {
    URGENT.clear();
}

/// A flush over the bound heap: its `(start, count, step)`.
struct Restamp(Option<(u64, u32, u64)>);

impl urgent::Work for Restamp {
    fn ready(&self, at: u64) -> bool {
        restamp_is_ready(at)
    }

    fn stamp(&self, at: u64) -> bool {
        let idx = self.0.and_then(|(start, count, step)| {
            (at >= start && step > 0)
                .then(|| ((at - start) / step) as usize)
                .filter(|&i| i < count as usize)
        });
        restamp_buffer_slot(at, idx)
    }

    fn hand_over(&self, slots: &[u64]) {
        retry_many(slots);
    }
}

/// Re-stamps every retired buffer descriptor before a submit or a publish, together with the other
/// threads that ask meanwhile (`heap_urgent`). Holds neither `PUBLISH` nor `HEAP` and never makes a texture.
#[inline]
pub(super) fn flush_urgent() {
    URGENT.flush(urgent::help_enabled(), || Restamp(geometry()));
}

/// [`flush_urgent`] for a thread that records: slots that need a wait stay owed until the submission's own flush
/// (`VICTORY_URGENT_READY`, `heap_urgent`).
#[inline]
pub(super) fn flush_urgent_ready() {
    if !urgent_pending() {
        return;
    }
    if !urgent::ready_enabled() {
        flush_urgent();
    } else if URGENT.flush_ready(|| Restamp(geometry())) && async_publish() && should_wake_worker() {
        worker_wake();
    }
}

#[cfg(test)]
#[path = "heap_ready_tests.rs"]
mod ready_tests;

#[cfg(test)]
mod tests {
    use super::*;

    struct HeapGuard {
        start: u64,
        count: u32,
    }

    impl HeapGuard {
        fn install(mem: &[[u32; 8]], rescan: bool) -> Self {
            let start = mem.as_ptr() as u64;
            let count = mem.len() as u32;
            RETRY.lock().clear();
            {
                let mut heap = HEAP.lock();
                *heap = Heap::empty(start, count, 32, rescan);
                heap.seen = vec![Seen([0; 3], State::Open); mem.len()];
                RANGE.0.store(start, Ordering::Relaxed);
                RANGE.1.store(start + u64::from(count) * 32, Ordering::Release);
            }
            Self { start, count }
        }
    }

    impl Drop for HeapGuard {
        fn drop(&mut self) {
            retire(self.start, self.count);
            RETRY.lock().clear();
            test_published(0);
            FAST_NEEDS_WORK.store(false, Ordering::Release);
        }
    }

    #[test]
    fn prepare_jobs_settles_non_view_and_preserves_view_jobs() {
        let _serial = crate::test_serial::lock();
        crate::counters::reset_heap_marks_for_test();
        let mut mem = vec![[0u32; 8]; 6];
        mem[1][0..3].copy_from_slice(&[0x1234_5678, 1, 2]);
        mem[2][0..3].copy_from_slice(&[VIEW_TAG, 10, 1]);
        mem[4][0..3].copy_from_slice(&[0xDEAD_BEEF, 3, 4]);
        mem[5][0..3].copy_from_slice(&[VIEW_TAG, 20, 2]);
        let start = mem.as_ptr() as u64;
        let mut heap = Heap::empty(start, 6, 32, false);
        let t0 = std::time::Instant::now();
        heap.dirty = vec![(start, 3)];
        heap.cursor = 3;
        let (mut jobs, later, _) = heap.gather_inner(t0, true, true);
        assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(later.iter().map(|j| j.i).collect::<Vec<_>>(), [4, 5]);
        heap.record_retry(1, [VIEW_TAG, 99, 1], t0);

        let (deferred, settled) = prepare_jobs(&mut heap, &mut jobs, later, true);
        assert!(deferred.is_empty());
        assert_eq!(settled, 2);
        assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [2, 5]);
        assert_eq!(heap.seen[1], Seen([0x1234_5678, 1, 2], State::Done));
        assert_eq!(heap.seen[4], Seen([0xDEAD_BEEF, 3, 4], State::Done));
        assert!(heap.retries.as_ref().is_none_or(|m| !m.contains_key(&1)));

        // Writing a VIEW_TAG descriptor into a previously empty slot wakes it up.
        for j in &jobs {
            heap.seen[j.i] = Seen(j.words, State::Done);
        }
        mem[0][0..3].copy_from_slice(&[VIEW_TAG, 30, 3]);
        heap.dirty = vec![(start, 1)];
        let (reopened, _, _) = heap.gather_inner(t0 + SWEEP_INTERVAL, false, true);
        assert_eq!(reopened.iter().map(|j| j.i).collect::<Vec<_>>(), [0]);

        // Fallback mode keeps non-view jobs in the stamp batch untouched.
        let mut fallback_jobs = vec![Job { i: 1, words: [0x1234_5678, 1, 2] }];
        let (fb_deferred, fb_settled) = prepare_jobs(&mut heap, &mut fallback_jobs, Vec::new(), false);
        assert!(fb_deferred.is_empty());
        assert_eq!(fb_settled, 0);
        assert_eq!(fallback_jobs.len(), 1);
    }

    #[test]
    fn the_heap_scan_drops_jobs_of_transient_slots_and_keeps_the_rest() {
        let _serial = crate::test_serial::lock();
        heap_transient::TEST_ON.with(|t| t.set(Some(true)));
        heap_transient::reset();
        let mem = vec![[0u32; 8]; 8];
        let start = mem.as_ptr() as u64;
        test_range(start, start + 8 * 32);
        heap_transient::mark(start + 2 * 32, 2);
        let mut heap = Heap::empty(start, 8, 32, false);
        heap.seen = vec![Seen([0; 3], State::Open); 8];
        let mut jobs: Vec<Job> = (0..6).map(|i| Job { i, words: [VIEW_TAG, i as u32 + 1, 1] }).collect();
        let later = vec![Job { i: 3, words: [VIEW_TAG, 40, 1] }, Job { i: 6, words: [VIEW_TAG, 60, 1] }];
        let (_deferred, settled) = prepare_jobs(&mut heap, &mut jobs, later, true);
        let kept: Vec<usize> = jobs.iter().map(|j| j.i).collect();
        assert!(!kept.contains(&2) && !kept.contains(&3), "slots 2 and 3 are table slots: {kept:?}");
        assert!([0, 1, 4, 5].iter().all(|i| kept.contains(i)), "the others are stamped: {kept:?}");
        assert!(settled >= 3, "two jobs and the later one of slot 3 settled: {settled}");
        assert_eq!((heap.seen[2].1, heap.seen[3].1), (State::Done, State::Done));
        heap_transient::TEST_ON.with(|t| t.set(None));
        heap_transient::reset();
        test_range(0, 0);
    }

    #[test]
    fn commit_handles_open_retries_and_concurrent_word_changes() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![[0u32; 8]; 4];
        let w0 = [VIEW_TAG, 1, 1];
        let w1 = [VIEW_TAG, 2, 1];
        let w2 = [VIEW_TAG, 3, 1];
        let w3 = [VIEW_TAG, 4, 1];
        mem[0][0..3].copy_from_slice(&w0);
        mem[1][0..3].copy_from_slice(&w1);
        mem[2][0..3].copy_from_slice(&w2);
        mem[3][0..3].copy_from_slice(&w3);
        let _guard = HeapGuard::install(&mem, false);
        let start = mem.as_ptr() as u64;
        HEAP.lock().record_retry(0, w0, std::time::Instant::now());

        commit(start, 4, 32, vec![(0, w0, State::Open, false), (1, w1, State::Open, true)], false);
        mem[3][1] = 99;
        commit(start, 4, 32, vec![(2, w2, State::Done, false), (3, w3, State::Done, false)], false);

        let heap = HEAP.lock();
        assert_eq!(heap.seen[0], Seen(w0, State::Open));
        assert_eq!(heap.seen[1], Seen(w1, State::Open));
        assert_eq!(heap.seen[2], Seen(w2, State::Done));
        assert_eq!(heap.seen[3], Seen(w3, State::Open));
        let retries = heap.retries.as_ref().expect("slot 1 retry recorded");
        assert!(!retries.contains_key(&0));
        assert_eq!(retries.get(&1).map(|r| (r.0, r.1)), Some((w1, 1)));
    }

    #[test]
    fn wrote_coalesces_adjacent_dirty_and_skips_when_rescan_set() {
        let _serial = crate::test_serial::lock();
        let start = 0x1000_0000u64;
        let mut heap = Heap::empty(start, 16, 32, false);

        assert_eq!(heap.note_wrote(start, 2), (2, 32));
        assert_eq!(heap.note_wrote(start + 2 * 32, 3), (5, 32));
        assert_eq!(heap.note_wrote(start + 32, 1), (2, 32));
        assert_eq!(heap.note_wrote(start + 8 * 32, 2), (10, 32));
        assert_eq!(heap.dirty, vec![(start, 5), (start + 8 * 32, 2)]);
        assert_eq!(heap.high_written, 10);

        heap.rescan = true;
        assert_eq!(heap.note_wrote(start + 12 * 32, 1), (13, 32));
        assert_eq!(heap.dirty.len(), 2);
        assert_eq!(heap.high_written, 13);
    }

    #[test]
    fn should_wake_worker_skips_when_already_woken() {
        let _serial = crate::test_serial::lock();
        FAST_NEEDS_WORK.store(false, Ordering::Release);
        FAST_NEXT_SWEEP_MS.store(0, Ordering::Relaxed);
        WORKER_WOKEN.store(false, Ordering::Release);
        assert!(should_wake_worker());
        WORKER_WOKEN.store(true, Ordering::Release);
        assert!(!should_wake_worker());
        WORKER_WOKEN.store(false, Ordering::Release);
    }

    #[test]
    fn restamp_buffer_slot_falls_back_when_unimported() {
        let _serial = crate::test_serial::lock();
        let mut slot = [0u64; 4];
        let base = slot.as_mut_ptr() as u64;
        // Inline View::Constant pointing at an unimported title address (0x0010_0000, 4 KiB).
        let hdr = [VIEW_TAG, 0x0010_0000, 0x4001_0000];
        // SAFETY: `slot` is 32 bytes, 8-byte aligned.
        unsafe {
            (base as *mut [u32; 3]).write_unaligned(hdr);
            ((base + 16) as *mut u64).write_unaligned(0xDEAD_BEEF);
        }
        crate::list::stamp::seal(base);
        assert!(
            matches!(crate::descriptor::view_of_record(hdr), Some(crate::descriptor::View::Constant(0x0010_0000, _))),
            "test fixture must decode as View::Constant"
        );
        assert!(
            !restamp_buffer_slot(base, Some(0)),
            "unimported buffer (dev_addr == target_host) must fall back to retry_many"
        );
        // SAFETY: reading back the 8-byte slot word at +16.
        let after16 = unsafe { ((base + 16) as *const u64).read_unaligned() };
        assert_eq!(after16, 0xDEAD_BEEF, "must not clobber +16 with raw host pointer");
    }
}
