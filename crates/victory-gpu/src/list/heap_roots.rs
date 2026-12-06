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

fn fast_scan() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HEAP_SCAN_FAST").is_some_and(|v| v == "0"))
}

/// Dirty ranges kept before the next publish rescans the whole heap instead.
const DIRTY_MOST: usize = 1 << 15;

/// What a descriptor's last look left.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum State {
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
        rescan: true,
    };
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(start + u64::from(count) * step, Ordering::Relaxed);
    FAST_DEV_ADDR.store(0, Ordering::Release);
    FAST_NEEDS_WORK.store(true, Ordering::Release);
}

/// Drops the tracked heap when its `ID3D12DescriptorHeap` is released.
pub(crate) fn retire(start: u64, count: u32) {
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
            rescan: false,
        };
        RANGE.0.store(0, Ordering::Relaxed);
        RANGE.1.store(0, Ordering::Relaxed);
        FAST_DEV_ADDR.store(0, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
}

/// The title wrote `count` descriptors at `at` (a create call or a copy).
pub(crate) fn wrote(at: u64, count: u32) {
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
}

/// Descriptor slots whose texture the `tex-make-N` threads dropped or could
/// not make: looked at again by the next [`Heap::gather`].
static RETRY: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The texture wanted by the descriptor slot at `at` was not made (dropped,
/// failed, or the record changed under it): its descriptor is looked at again
/// at the next publish instead of staying marked as owed.
pub(crate) fn retry(at: u64) {
    if at >= RANGE.0.load(Ordering::Relaxed) && at < RANGE.1.load(Ordering::Relaxed) {
        RETRY.lock().push(at);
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
        self.reopen(std::mem::take(&mut *RETRY.lock()));
        let mut jobs = Vec::new();
        let mut high = 0usize;
        let looked;
        if std::mem::take(&mut self.rescan) {
            self.dirty.clear();
            for i in 0..readable {
                self.check(i, &mut jobs, &mut high);
            }
            looked = readable;
        } else {
            let mut n = 0usize;
            for (at, len) in std::mem::take(&mut self.dirty) {
                let first = (at - self.start) / self.step;
                for i in first..(first + u64::from(len)).min(readable as u64) {
                    self.check(i as usize, &mut jobs, &mut high);
                    n += 1;
                }
            }
            let mut swept = 0usize;
            if fast_scan() {
                let now = std::time::Instant::now();
                let due = self
                    .last_sweep
                    .is_none_or(|t| now.duration_since(t) >= SWEEP_INTERVAL);
                if due {
                    self.last_sweep = Some(now);
                    let span = (self.high_written + FAST_MARGIN).min(readable).max(1);
                    let from = self.cursor % span;
                    let win = FAST_WINDOW.min(span);
                    for k in 0..win {
                        self.check((from + k) % span, &mut jobs, &mut high);
                    }
                    self.cursor = (from + win) % span;
                    swept = win;
                }
            } else {
                let from = self.cursor % readable;
                let win = WINDOW.min(readable);
                for k in 0..win {
                    self.check((from + k) % readable, &mut jobs, &mut high);
                }
                self.cursor = (from + win) % readable;
                swept = win;
            }
            looked = n + swept;
        }
        self.high_written = self.high_written.max(high);
        crate::counters::heap_nonzero(high as u64);
        crate::counters::memory::read_many(crate::counters::memory::Reader::HeapScan, self.start, looked as u64, 12);
        // A dirty range and the window can name the same descriptor.
        jobs.sort_unstable_by_key(|j| j.i);
        jobs.dedup_by_key(|j| j.i);
        (jobs, looked)
    }

    /// Marks the descriptors at `slots` (addresses) as not stamped, so the
    /// next look queues them again.
    fn reopen(&mut self, slots: Vec<u64>) {
        for at in slots {
            let i = (at.saturating_sub(self.start) / self.step) as usize;
            if at >= self.start && let Some(seen) = self.seen.get_mut(i) {
                seen.1 = State::Open;
            }
        }
    }

    /// Queues descriptor `i` if its record changed or has no address yet.
    fn check(&self, i: usize, jobs: &mut Vec<Job>, high: &mut usize) {
        let words = self.read(i);
        if words != [0; 3] {
            *high = (*high).max(i + 1);
        }
        let (then, state) = self.seen[i];
        if then != words || state == State::Open {
            jobs.push(Job { i, words });
        }
    }

    fn read(&self, i: usize) -> [u32; 3] {
        // SAFETY: a descriptor slot of the title's heap, 12 bytes are read.
        unsafe { ((self.start + i as u64 * self.step) as *const [u32; 3]).read_unaligned() }
    }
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
            return None;
        }
        FAST_NEEDS_WORK.store(false, Ordering::SeqCst);
        let imported = crate::resource::import_at(heap.start);
        let (jobs, looked) = heap.gather();
        (heap.start, heap.count, heap.step, jobs, looked, imported)
    };
    let gather_us = began.elapsed().as_micros() as u64;
    // `HEAP` is free from here: `SetDescriptorHeaps` and `wrote` go on, while
    // `PUBLISH` keeps a second publish thread from racing on the same slots.
    let mut results = Vec::with_capacity(jobs.len());
    let mut owed = 0usize;
    for job in &jobs {
        // P1 (`VICTORY_DESC_HEAP=1`): a heap descriptor goes into *our* heap at
        // the title's own index, and the title's bytes are left alone. That is
        // the whole point of the mirror -- a shader indexes the heap directly,
        // so nothing has to be stamped into the title's memory for it. Falls
        // through to the stamp when the mirror is not open (the default).
        if mirror_index(start, job.i as u64 * step, step, &job.words) {
            results.push((job.i, job.words, State::Done));
            continue;
        }
        let state = match stamp_slot_with(start + job.i as u64 * step, Some(job.words)) {
            Stamp::Nothing => State::Open,
            Stamp::Done => State::Done,
            Stamp::Owed => {
                owed += 1;
                State::Deferred
            }
        };
        results.push((job.i, job.words, state));
    }
    let stamped = results.iter().filter(|r| r.2 != State::Open).count();
    if !results.is_empty() {
        let mut heap = HEAP.lock();
        if heap.start == start && heap.count == count && heap.seen.len() == count as usize {
            let readable = crate::resource::readable_end(start)
                .map_or(0, |end| (end.saturating_sub(start) / step.max(1)) as usize)
                .min(count as usize);
            for (i, words, state) in results {
                // Only commit `Done`/`Deferred` if the slot still carries the
                // exact words we stamped; otherwise keep it `Open` for re-scan.
                if state == State::Open || (i < readable && heap.read(i) == words) {
                    heap.seen[i] = (words, state);
                } else {
                    heap.seen[i] = (words, State::Open);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn heap_over(mem: &[[u32; 8]]) -> Heap {
        Heap {
            start: mem.as_ptr() as u64,
            count: mem.len() as u32,
            step: 32,
            seen: Vec::new(),
            cursor: 0,
            high_written: 0,
            last_sweep: None,
            dirty: Vec::new(),
            rescan: true,
        }
    }

    #[test]
    fn gather_queues_new_and_changed_descriptors_only() {
        let mem = vec![[0u32; 8]; 8];
        let mut heap = heap_over(&mem);
        let (jobs, looked) = heap.gather();
        assert_eq!((looked, jobs.len()), (8, 8), "a first scan queues every slot");
        // 2 was stamped, 5 got the stand-in and is owed an image, the rest hold nothing.
        for j in &jobs {
            let state = match j.i {
                2 => State::Done,
                5 => State::Deferred,
                _ => State::Open,
            };
            heap.seen[j.i] = (j.words, state);
        }
        heap.dirty.push((heap.start, 8));
        let (jobs, _) = heap.gather();
        let again: Vec<usize> = jobs.iter().map(|j| j.i).collect();
        assert!(!again.contains(&2) && !again.contains(&5), "stamped and owed ones are left alone: {again:?}");
        assert_eq!(again.len(), 6, "the empty slots are tried again");
    }

    #[test]
    fn a_scan_reports_the_highest_descriptor_that_holds_anything() {
        let mut mem = vec![[0u32; 8]; 16];
        mem[9][1] = 7;
        mem[3][0] = 1;
        let mut heap = heap_over(&mem);
        let _ = heap.gather();
        let fields = crate::counters::fields();
        let high = fields.iter().find(|(n, _)| n == "heap.nonzero_high").map(|(_, v)| *v);
        assert_eq!(high, Some(10), "index 9 is the last one set, so ten descriptors reach it");
    }

    #[test]
    fn a_rewritten_descriptor_is_queued_again() {
        let mut mem = vec![[0u32; 8]; 4];
        let mut heap = heap_over(&mem);
        let (jobs, _) = heap.gather();
        for j in &jobs {
            heap.seen[j.i] = (j.words, State::Deferred);
        }
        mem[1][1] = 9;
        heap.dirty.push((heap.start, 4));
        let (jobs, _) = heap.gather();
        assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn a_descriptor_whose_texture_was_not_made_is_looked_at_again() {
        let mem = vec![[0u32; 8]; 4];
        let mut heap = heap_over(&mem);
        let (jobs, _) = heap.gather();
        for j in &jobs {
            heap.seen[j.i] = (j.words, State::Deferred);
        }
        heap.dirty.clear();
        let slot2 = heap.start + 2 * heap.step;
        heap.reopen(vec![slot2, heap.start - 32, heap.start + 99 * heap.step]);
        let (jobs, _) = heap.gather();
        assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [2], "only the slot given back, others outside the heap ignored");
    }

    #[test]
    fn retiring_matching_heap_clears_range_and_resets_state() {
        let mem = vec![[0u32; 8]; 4];
        let start = mem.as_ptr() as u64;
        {
            let mut heap = HEAP.lock();
            *heap = heap_over(&mem);
            RANGE.0.store(start, Ordering::Relaxed);
            RANGE.1.store(start + 4 * 32, Ordering::Relaxed);
        }
        retire(start, 99);
        assert_eq!(RANGE.0.load(Ordering::Relaxed), start, "mismatched count stays");
        retire(start, 4);
        assert_eq!(RANGE.0.load(Ordering::Relaxed), 0);
        assert_eq!(RANGE.1.load(Ordering::Relaxed), 0);
        assert_eq!(HEAP.lock().start, 0);
    }
}
