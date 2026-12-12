//! The resource-heap root argument: the base a bindless shader indexes.
//!
//! A shader with dynamic resources (SM 6.6) loads a descriptor from
//! `ResourceDescriptorHeap[index]` with `s_load` through the heap's address in
//! a user SGPR, which the console's runtime sets from `SetDescriptorHeaps`.
//! The layout names no root-signature slot for it (it reads `0`), so the
//! translated shader read the block's slot 0, the title's *table* pointer,
//! and added `index << 5` to it: an address up to 64 MiB past the table, often
//! past the imported window, which the GPU faults on (Xid 31, then the
//! timeline freezes with Xid 109). The heap has a slot of its own now
//! ([`RESOURCE_HEAP_SLOT`]), written by [`word`], and the descriptors in it are
//! stamped with their device addresses like a table's.
//!
//! The heap is about a million descriptors, so a publish cannot look at all of
//! them: the create and copy calls name what they wrote ([`wrote`]), and a
//! round-robin window covers writes nobody announced.
//!
//! Stamping a texture descriptor used to make a Vulkan image (a tiled read of
//! mip 0 and an upload: 1 ms in a debug build, 5 ms or more in release for the
//! big ones, 20k+ of them while the title streams), and the render thread's
//! `SetDescriptorHeaps` takes the same lock as the publish. So a publish only
//! *collects* under the lock ([`Heap::gather`]) and stamps outside it, and
//! [`super::stamp::stamp_slot`] leaves the images to the `tex-make-N` threads
//! of [`super::tex_lazy`] (the buffer address at once, texture slot `0`, the
//! stand-in, until the image exists). A want those threads drop or fail is
//! given back through [`retry`].

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[path = "heap_scan.rs"]
mod heap_scan;

use super::stamp::{Stamp, stamp_slot_with};
pub(crate) use victory_shader::emit::RESOURCE_HEAP_SLOT;

/// Most descriptors looked at: a heap is a million or so.
const MOST: u32 = 1 << 21;

/// Descriptors the round-robin looks at per sweep when O17 fast scan is on
/// (every ~4 ms, bounded to `high_written + MARGIN`), vs the legacy per-publish
/// window when `VICTORY_HEAP_SCAN_FAST=0`.
const WINDOW: usize = 8192;
const FAST_WINDOW: usize = 1024;
const FAST_MARGIN: usize = 4096;
const SWEEP_INTERVAL: std::time::Duration = std::time::Duration::from_millis(4);
/// Delay between fast retries of a placed texture whose host pages are not yet
/// mapped/committed (or whose lazy worker is in retry cooldown).
const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(100);
/// Maximum fast retries per unchanged slot before falling back to background sweep.
const MAX_RETRIES: u8 = 10;
/// Cap on simultaneously tracked retry slots to bound memory.
const RETRY_MOST: usize = 8192;

fn fast_scan() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HEAP_SCAN_FAST").is_some_and(|v| v == "0"))
}

/// Dirty ranges kept before the next publish rescans the whole heap instead.
const DIRTY_MOST: usize = 1 << 15;

/// What a descriptor's last look left.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum State {
    /// Never stamped, or nothing stampable in it (tried again each window).
    #[default]
    Open,
    /// Stamped with a device address and, for a texture, its slot.
    Done,
    /// Stamped with the stand-in texture; a worker owes the image.
    Deferred,
}

struct Heap {
    start: u64,
    count: u32,
    step: u64,
    /// Per descriptor: the record's words when last looked at, and the result.
    seen: Vec<([u32; 3], State)>,
    /// Where the round-robin goes on from.
    cursor: usize,
    /// Highest descriptor index announced by `wrote` or observed non-zero.
    high_written: usize,
    /// Last time the background round-robin sweep ran (O17 throttle).
    last_sweep: Option<std::time::Instant>,
    /// Descriptor ranges written since the last publish, `(address, count)`.
    dirty: Vec<(u64, u32)>,
    /// Bounded delayed retries for placed textures not yet mapped or in cooldown:
    /// `slot_index -> (words, attempts, due_at)`.
    retries: Option<rustc_hash::FxHashMap<usize, ([u32; 3], u8, std::time::Instant)>>,
    /// Too many writes to list: everything is looked at.
    rescan: bool,
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    start: 0,
    count: 0,
    step: 32,
    seen: Vec::new(),
    cursor: 0,
    high_written: 0,
    last_sweep: None,
    dirty: Vec::new(),
    retries: None,
    rescan: false,
});

/// The heap's address range, for the cheap test in [`wrote`].
static RANGE: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
/// Serializes [`word`] publishes so two recording threads never race on the
/// same descriptor slots or commit stale `seen` entries.
static PUBLISH: Mutex<()> = Mutex::new(());
/// Lock-free fast-path state for [`word`]: avoids taking `PUBLISH`/`HEAP` locks
/// and re-calling `import_at` on the 99%+ of calls where no descriptors changed
/// since the last publish and the background sweep is not yet due.
static FAST_DEV_ADDR: AtomicU64 = AtomicU64::new(0);
static FAST_NEEDS_WORK: AtomicBool = AtomicBool::new(true);
static FAST_NEXT_SWEEP_MS: AtomicU64 = AtomicU64::new(0);

fn fast_now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// The bound view heap as `(start, count, step)`, or `None` before one is set.
pub(crate) fn geometry() -> Option<(u64, u32, u64)> {
    let heap = HEAP.lock();
    (heap.start != 0).then_some((heap.start, heap.count, heap.step))
}

/// Returns the guest virtual base address of the active resource descriptor heap, or `0`.
pub(crate) fn start_addr() -> u64 {
    HEAP.lock().start
}

/// The import covering title addresses `start..end` was retired or replaced:
/// drops the cached heap device address when the heap is in it, and reopens
/// every heap or table slot stamped with an address from it
/// ([`super::stamp_index::retired`]). Callers pass the whole range whose device
/// mapping changed (every removed import's own range, not only the remap).
pub(crate) fn on_import_retired(start: u64, end: u64) {
    let lo = RANGE.0.load(Ordering::Relaxed);
    let hi = RANGE.1.load(Ordering::Relaxed);
    if hi > lo && start < hi && end > lo {
        FAST_DEV_ADDR.store(0, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
    super::stamp_index::retired(start, end);
}

/// Title addresses `start..end`, which no import covered, are imported now:
/// every slot stamped from them holds the title's own pointer
/// (`device_address_of`'s answer while nothing covered them) and is stamped
/// again ([`super::stamp_index::covered`]).
pub(crate) fn on_import_covered(start: u64, end: u64) {
    super::stamp_index::covered(start, end);
}

/// `SetDescriptorHeaps`: remembers the view heap among `heaps`.
pub(crate) fn set(heaps: &[crate::object::This]) {
    let Some((start, count, step)) = heaps.iter().find_map(|h| crate::descriptor::view_heap_of(*h)) else {
        return;
    };
    let mut heap = HEAP.lock();
    if heap.start == start && heap.count == count.min(MOST) {
        return;
    }
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        step,
        "the resource heap a bindless shader indexes"
    );
    let count = count.min(MOST);
    crate::counters::heap_set(start, count);
    *heap = Heap {
        start,
        count,
        step,
        seen: Vec::new(),
        cursor: 0,
        high_written: 0,
        last_sweep: None,
        dirty: Vec::new(),
        retries: None,
        rescan: true,
    };
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(start + u64::from(count) * step, Ordering::Relaxed);
    FAST_DEV_ADDR.store(0, Ordering::Release);
    FAST_NEEDS_WORK.store(true, Ordering::Release);
}

/// Drops the tracked heap when its `ID3D12DescriptorHeap` is released.
pub(crate) fn retire(start: u64, count: u32) {
    super::table_cache::bump_generation();
    super::stamp_index::forget_slots(start, start.saturating_add(u64::from(count) * 32));
    let mut heap = HEAP.lock();
    if heap.start == start && heap.count == count.min(MOST) {
        *heap = Heap {
            start: 0,
            count: 0,
            step: 32,
            seen: Vec::new(),
            cursor: 0,
            high_written: 0,
            last_sweep: None,
            dirty: Vec::new(),
            retries: None,
            rescan: false,
        };
        RANGE.0.store(0, Ordering::Relaxed);
        RANGE.1.store(0, Ordering::Relaxed);
        FAST_DEV_ADDR.store(0, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
}

/// Whether `at` lies in the published resource heap (lock-free).
#[inline]
pub(super) fn in_heap(at: u64) -> bool {
    at >= RANGE.0.load(Ordering::Relaxed) && at < RANGE.1.load(Ordering::Relaxed)
}

/// The title wrote `count` descriptors at `at` (a create call or a copy).
pub(crate) fn wrote(at: u64, count: u32) {
    // Only tables over this range go stale; 128 is the largest increment (`descriptor::increment`).
    super::table_cache::bump_range(at, at.saturating_add(u64::from(count.max(1)) * 128));
    if at < RANGE.0.load(Ordering::Relaxed) || at >= RANGE.1.load(Ordering::Relaxed) {
        return;
    }
    let mut heap = HEAP.lock();
    let end = (at - heap.start) / heap.step.max(1) + u64::from(count);
    crate::counters::heap_written(end);
    heap.high_written = heap.high_written.max(end as usize);
    if heap.dirty.len() >= DIRTY_MOST {
        heap.rescan = true;
    } else {
        heap.dirty.push((at, count));
    }
    FAST_NEEDS_WORK.store(true, Ordering::Release);
    let step = heap.step;
    drop(heap);
    // Stamped at the next publish: its committed texture can be made now.
    crate::target::prep::wrote(at, count, step);
}

/// Descriptor slots whose texture the `tex-make-N` threads dropped or could
/// not make: looked at again by the next [`Heap::gather`].
static RETRY: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The texture wanted by the descriptor slot at `at` was not made (dropped,
/// failed, or the record changed under it): its descriptor is looked at again
/// at the next publish instead of staying marked as owed.
pub(crate) fn retry(at: u64) {
    retry_many(&[at]);
}

/// [`retry`] of each of `slots` under one lock (slots outside the heap are
/// ignored: a table's are restamped through `table_cache`).
pub(crate) fn retry_many(slots: &[u64]) {
    let (lo, hi) = (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed));
    let mut inside = slots.iter().copied().filter(|&at| at >= lo && at < hi).peekable();
    if inside.peek().is_some() {
        RETRY.lock().extend(inside);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
}

/// Writes the descriptor at `at` (heap offset `offset` from `start`) into the
/// P1 mirror, when one is open and the record names something a buffer
/// descriptor can express. Answers whether it did.
///
/// The heap descriptor a translated shader reads is a *buffer* descriptor: a
/// device address and a size, no `VkBuffer`. A texture-only record has no
/// address here and stays for the stamp path, which knows how to place a
/// texture in Set 1.
fn mirror_index(start: u64, offset: u64, step: u64, words: &[u32; 3]) -> bool {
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

/// One descriptor to stamp: its index and the words read.
struct Job {
    i: usize,
    words: [u32; 3],
}

impl Heap {
    /// The descriptors needing a stamp, found without making any image: it
    /// compares 12 bytes per descriptor, cheap enough for the lock.
    fn gather(&mut self) -> (Vec<Job>, usize) {
        self.gather_at(std::time::Instant::now())
    }

    fn gather_at(&mut self, now: std::time::Instant) -> (Vec<Job>, usize) {
        let _gather = crate::counters::time(crate::counters::Stage::Gather);
        let count = self.count as usize;
        if count == 0 || self.start == 0 {
            return (Vec::new(), 0);
        }
        let readable = crate::resource::readable_end(self.start)
            .map_or(0, |end| (end.saturating_sub(self.start) / self.step.max(1)) as usize)
            .min(count);
        if readable == 0 {
            return (Vec::new(), 0);
        }
        if self.seen.len() != count {
            self.seen = vec![([0; 3], State::Open); count];
        }
        let reopened = self.reopen(std::mem::take(&mut *RETRY.lock()), readable);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        if std::mem::take(&mut self.rescan) {
            self.dirty.clear();
            ranges.push((0, readable));
        } else {
            for (at, len) in std::mem::take(&mut self.dirty) {
                let first = (at.saturating_sub(self.start) / self.step.max(1)) as usize;
                let end = first.saturating_add(len as usize).min(readable);
                if first < end {
                    ranges.push((first, end));
                }
            }
            for i in reopened {
                ranges.push((i, i + 1));
            }
            if let Some(retries) = self.retries.as_ref() {
                for (&i, &(_, _, due)) in retries {
                    if i < readable && due <= now {
                        self.seen[i].1 = State::Open;
                        ranges.push((i, i + 1));
                    }
                }
            }
            if fast_scan() {
                let due = self
                    .last_sweep
                    .is_none_or(|t| now.saturating_duration_since(t) >= SWEEP_INTERVAL);
                if due {
                    self.last_sweep = Some(now);
                    let span = (self.high_written + FAST_MARGIN).min(readable).max(1);
                    push_wrapped_window(&mut ranges, &mut self.cursor, span, FAST_WINDOW);
                }
            } else {
                push_wrapped_window(&mut ranges, &mut self.cursor, readable, WINDOW);
            }
        }
        let ranges = heap_scan::merge_ranges(ranges);
        let (jobs, high, looked) = heap_scan::scan_ranges(
            &self.seen,
            self.start,
            self.step,
            &ranges,
            |i, words| Job { i, words },
        );
        self.high_written = self.high_written.max(high);
        crate::counters::heap_nonzero(high as u64);
        crate::counters::memory::read_many(crate::counters::memory::Reader::HeapScan, self.start, looked as u64, 12);
        (jobs, looked)
    }

    /// Marks the descriptors at `slots` (addresses) as not stamped and returns
    /// their in-bounds indices so the next scan visits them immediately instead
    /// of waiting for the round-robin cursor to wrap.
    fn reopen(&mut self, slots: Vec<u64>, readable: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for at in slots {
            let i = (at.saturating_sub(self.start) / self.step) as usize;
            if at >= self.start && i < readable && let Some(seen) = self.seen.get_mut(i) {
                seen.1 = State::Open;
                out.push(i);
            }
        }
        out
    }

    /// Schedules a bounded delayed retry for slot `i` carrying `words`.
    /// Stops retrying after [`MAX_RETRIES`] consecutive attempts for the same
    /// words so permanently unmapped slots do not spin forever.
    fn record_retry(&mut self, i: usize, words: [u32; 3], now: std::time::Instant) {
        let map = self.retries.get_or_insert_with(Default::default);
        match map.get(&i).copied() {
            Some((prev_words, attempts, _)) if prev_words == words => {
                if attempts >= MAX_RETRIES {
                    map.remove(&i);
                } else {
                    map.insert(i, (words, attempts + 1, now + RETRY_DELAY));
                }
            }
            _ => {
                if map.len() < RETRY_MOST {
                    map.insert(i, (words, 1, now + RETRY_DELAY));
                }
            }
        }
    }

    fn clear_retry(&mut self, i: usize) {
        if let Some(map) = self.retries.as_mut() {
            map.remove(&i);
        }
    }

    fn read(&self, i: usize) -> [u32; 3] {
        heap_scan::read_descriptor(self.start, self.step, i)
    }
}

fn push_wrapped_window(
    ranges: &mut Vec<(usize, usize)>,
    cursor: &mut usize,
    span: usize,
    window: usize,
) {
    let from = *cursor % span;
    let win = window.min(span);
    let tail = (from + win).min(span);
    ranges.push((from, tail));
    let wrapped = (from + win).saturating_sub(span);
    if wrapped > 0 {
        ranges.push((0, wrapped));
    }
    *cursor = (from + win) % span;
}

/// Lock-free check for whether `word()` needs to run before a draw/dispatch
/// whose last published bindless heap address was `last_dev_addr`.
#[inline]
pub(crate) fn needs_publish(last_dev_addr: u64) -> bool {
    if !fast_scan() {
        return true;
    }
    if FAST_NEEDS_WORK.load(Ordering::Acquire) {
        return true;
    }
    let dev = FAST_DEV_ADDR.load(Ordering::Acquire);
    if dev != last_dev_addr {
        return true;
    }
    dev != 0 && fast_now_ms() >= FAST_NEXT_SWEEP_MS.load(Ordering::Relaxed)
}

/// The block word for the resource heap, after stamping the descriptors the
/// title wrote since the last call. `None` before the title set a heap.
pub(crate) fn word() -> Option<(u32, u64)> {
    if fast_scan() {
        let dev = FAST_DEV_ADDR.load(Ordering::Acquire);
        if dev != 0
            && !FAST_NEEDS_WORK.load(Ordering::Acquire)
            && fast_now_ms() < FAST_NEXT_SWEEP_MS.load(Ordering::Relaxed)
        {
            return Some((RESOURCE_HEAP_SLOT, dev));
        }
    }
    let _serial = PUBLISH.lock();
    let began = std::time::Instant::now();
    let _publish = crate::counters::time(crate::counters::Stage::Publish);
    let (start, count, step, jobs, looked, imported) = {
        let mut heap = HEAP.lock();
        if heap.start == 0 || heap.count == 0 {
            FAST_NEEDS_WORK.store(false, Ordering::Release);
            return None;
        }
        FAST_NEEDS_WORK.store(false, Ordering::SeqCst);
        let imported =
            crate::resource::import_span(heap.start, u64::from(heap.count).saturating_mul(heap.step));
        let (jobs, looked) = heap.gather();
        (heap.start, heap.count, heap.step, jobs, looked, imported)
    };
    let gather_us = began.elapsed().as_micros() as u64;
    // `HEAP` is free from here: `SetDescriptorHeaps` and `wrote` go on, while
    // `PUBLISH` keeps a second publish thread from racing on the same slots.
    let results = heap_scan::map_jobs(&jobs, |job| {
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
    });
    let owed = results.iter().filter(|r| r.2 == State::Deferred).count();
    let stamped = results.iter().filter(|r| r.2 != State::Open).count();
    if !results.is_empty() {
        let mut heap = HEAP.lock();
        if heap.start == start && heap.count == count && heap.seen.len() == count as usize {
            let readable = crate::resource::readable_end(start)
                .map_or(0, |end| (end.saturating_sub(start) / step.max(1)) as usize)
                .min(count as usize);
            let now = std::time::Instant::now();
            for (i, words, state, retry) in results {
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
        }
    }
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() || began.elapsed().as_millis() >= 20 {
            tracing::info!(
                n,
                count,
                looked,
                stamped,
                jobs = jobs.len(),
                owed,
                us = began.elapsed().as_micros() as u64,
                gather_us,
                imported = imported.is_some(),
                "the resource heap's descriptors stamped"
            );
        }
    }
    let dev_addr = crate::resource::device_address_of(start);
    if dev_addr != 0 && fast_scan() {
        FAST_NEXT_SWEEP_MS.store(
            fast_now_ms().saturating_add(SWEEP_INTERVAL.as_millis() as u64),
            Ordering::Relaxed,
        );
        FAST_DEV_ADDR.store(dev_addr, Ordering::Release);
    }
    Some((RESOURCE_HEAP_SLOT, dev_addr))
}

/// Tests and benches: the steady state of a run whose heap was published at device address
/// `dev` (0: back to "nothing published"), so [`word`] answers from the fast path.
#[cfg(test)]
pub(crate) fn test_published(dev: u64) {
    FAST_DEV_ADDR.store(dev, Ordering::Release);
    FAST_NEEDS_WORK.store(dev == 0, Ordering::Release);
    FAST_NEXT_SWEEP_MS.store(if dev == 0 { 0 } else { u64::MAX }, Ordering::Relaxed);
}

#[cfg(test)]
#[path = "heap_roots_tests.rs"]
mod tests;
