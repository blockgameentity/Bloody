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

/// Descriptor record magic tag (`descriptor::VIEW_TAG`).
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// Whether `publish_once` skips empty/non-record slots instead of sending them
/// through `stamp_jobs` and re-locking `HEAP` in `commit` (`VICTORY_HEAP_EMPTY_SKIP=0` = off).
pub(super) fn skip_non_view() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HEAP_EMPTY_SKIP").is_some_and(|v| v == "0"))
}

/// What stamping one job left: index, the words stamped for, the state, whether to retry later.
pub(super) type Stamped = (usize, [u32; 3], State, bool);

/// Settles empty/non-record slots (`words[0] != VIEW_TAG`) directly in `seen`
/// and splits `later` into immediate vs deferred sweep jobs.
pub(super) fn prepare_jobs(
    heap: &mut Heap,
    jobs: &mut Vec<Job>,
    later: Vec<Job>,
    skip_empty: bool,
) -> (Vec<Job>, usize) {
    let mut settled = 0usize;
    if skip_empty {
        jobs.retain(|job| {
            if job.words[0] != VIEW_TAG {
                heap.seen[job.i] = (job.words, State::Done);
                heap.clear_retry(job.i);
                settled += 1;
                false
            } else {
                true
            }
        });
    }
    let mut deferred = Vec::new();
    for job in later {
        if heap_sweep::deferrable(job.words) {
            heap.seen[job.i] = (job.words, State::Deferred);
            deferred.push(job);
        } else if skip_empty && job.words[0] != VIEW_TAG {
            heap.seen[job.i] = (job.words, State::Done);
            heap.clear_retry(job.i);
            settled += 1;
        } else {
            jobs.push(job);
        }
    }
    (deferred, settled)
}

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
    let mut readable: Option<usize> = None;
    let mut now: Option<std::time::Instant> = None;
    let step_safe = step.max(1);
    for (i, words, state, retry) in results {
        if deferred_only && heap.seen[i] != (words, State::Deferred) {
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
        heap.seen[i] = (words, if keep { state } else { State::Open });
        if retry {
            let t = *now.get_or_insert_with(std::time::Instant::now);
            heap.record_retry(i, words, t);
        } else {
            heap.clear_retry(i);
        }
    }
    if deferred_only {
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
}

/// Fast-path re-stamp for a retired/demoted buffer descriptor in the bindless heap.
/// Returns `true` when the slot was handled (re-stamped or already overwritten/empty), or `false`
/// when it is non-buffer (e.g. a placed texture) or needs full `heap-publish` retry.
/// Never touches `PUBLISH`, `HEAP`, texture creation, detiling, or GPU waits.
pub(super) fn restamp_buffer_slot(slot_addr: u64, heap_index: Option<usize>) -> bool {
    use crate::descriptor::View;
    let Some(words) = crate::descriptor::record_at(slot_addr) else {
        return true;
    };
    let Some(view) = crate::descriptor::view_of_record(words) else {
        return true;
    };
    let (target_host, mut byte_size, buf_stride) = match view {
        View::Constant(buf, size) => (buf, size, crate::list::stamp_view::cbv_stride()),
        View::Placed(unordered, res_words, desc) if res_words[0] == 1 => {
            let buf = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            if buf == 0 {
                return false;
            }
            let total_sz = u64::from(crate::resource::ResourceDesc::from_words(res_words).buffer_byte_size());
            if desc[1] == 1 {
                let (off, sz, stride) = crate::list::stamp_view::buffer_view_window(unordered, &desc, total_sz);
                (buf.wrapping_add(off), sz, stride)
            } else {
                (buf, total_sz as u32, 0)
            }
        }
        View::Shader(res, desc) => match crate::resource::buffer_bytes(res as crate::list::This) {
            Some((ptr, sz)) => match desc {
                Some(d) => {
                    let (off, vsz, stride) = crate::list::stamp_view::buffer_view_window(false, &d, sz);
                    ((ptr as u64).wrapping_add(off), vsz, stride)
                }
                None => (ptr as u64, sz.min(u64::from(u32::MAX)) as u32, 0),
            },
            None => return false,
        },
        View::Unordered(res, _, desc) => match crate::resource::buffer_bytes(res as crate::list::This) {
            Some((ptr, sz)) => match desc {
                Some(d) => {
                    let (off, vsz, stride) = crate::list::stamp_view::buffer_view_window(true, &d, sz);
                    ((ptr as u64).wrapping_add(off), vsz, stride)
                }
                None => (ptr as u64, sz.min(u64::from(u32::MAX)) as u32, 0),
            },
            None => return false,
        },
        _ => return false,
    };
    if target_host < 0x10000 {
        return false;
    }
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
    let dev_addr = match crate::dxr_view::slot_value(slot_addr, &view) {
        Some(top) => top,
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

static URGENT_PENDING: AtomicBool = AtomicBool::new(false);
static URGENT_RETRY: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static URGENT_FLUSH: Mutex<()> = Mutex::new(());

#[inline]
pub(super) fn urgent_pending() -> bool {
    URGENT_PENDING.load(Ordering::Acquire)
}

pub(super) fn enqueue_urgent(slots: impl Iterator<Item = u64>) {
    URGENT_RETRY.lock().extend(slots);
    URGENT_PENDING.store(true, Ordering::Release);
}

pub(super) fn clear_urgent() {
    URGENT_RETRY.lock().clear();
    URGENT_PENDING.store(false, Ordering::Release);
}

/// Synchronously re-stamps retired buffer descriptors before the next draw/dispatch,
/// holding neither `PUBLISH` nor `HEAP` and never running texture creation or GPU waits.
pub(super) fn flush_urgent() {
    if !URGENT_PENDING.load(Ordering::Acquire) {
        return;
    }
    let _serial = URGENT_FLUSH.lock();
    let mut fallback = Vec::new();
    let geom = geometry();
    for _round in 0..4 {
        let mut slots = {
            let mut q = URGENT_RETRY.lock();
            if q.is_empty() {
                URGENT_PENDING.store(false, Ordering::Release);
                break;
            }
            std::mem::take(&mut *q)
        };
        slots.sort_unstable();
        slots.dedup();
        for at in slots {
            let idx = geom.and_then(|(start, count, step)| {
                (at >= start && step > 0)
                    .then(|| ((at - start) / step) as usize)
                    .filter(|&i| i < count as usize)
            });
            if !restamp_buffer_slot(at, idx) {
                fallback.push(at);
            }
        }
    }
    {
        let mut q = URGENT_RETRY.lock();
        if !q.is_empty() {
            fallback.extend(std::mem::take(&mut *q));
        }
        URGENT_PENDING.store(false, Ordering::Release);
    }
    if !fallback.is_empty() {
        retry_many(&fallback);
    }
}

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
                heap.seen = vec![([0; 3], State::Open); mem.len()];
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
        assert_eq!(heap.seen[1], ([0x1234_5678, 1, 2], State::Done));
        assert_eq!(heap.seen[4], ([0xDEAD_BEEF, 3, 4], State::Done));
        assert!(heap.retries.as_ref().is_none_or(|m| !m.contains_key(&1)));

        // Writing a VIEW_TAG descriptor into a previously empty slot wakes it up.
        for j in &jobs {
            heap.seen[j.i] = (j.words, State::Done);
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
        assert_eq!(heap.seen[0], (w0, State::Open));
        assert_eq!(heap.seen[1], (w1, State::Open));
        assert_eq!(heap.seen[2], (w2, State::Done));
        assert_eq!(heap.seen[3], (w3, State::Open));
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
