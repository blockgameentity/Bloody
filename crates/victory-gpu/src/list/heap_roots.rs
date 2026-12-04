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
//! Stamping a texture descriptor makes a Vulkan image (a tiled read of mip 0
//! and an upload: 1 ms in a debug build, 5 ms or more in release for the big
//! ones, 20k+ of them while the title streams), and the render thread's
//! `SetDescriptorHeaps` takes the same lock as the publish. So a publish only
//! *collects* under the lock ([`Heap::gather`]) and stamps outside it with
//! `textures: false` (the buffer address and texture slot `0`, the stand-in,
//! both always valid for the GPU to read); the images are made by a few
//! background threads ([`queue`]) that write the texture slot when it exists.

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use super::roots::{Stamp, stamp_slot};
pub(crate) use victory_shader::emit::RESOURCE_HEAP_SLOT;

/// Most descriptors looked at: a heap is a million or so.
const MOST: u32 = 1 << 21;

/// Descriptors the round-robin looks at per publish, for writes that no
/// descriptor call announced (a title that copies records as bytes).
const WINDOW: usize = 8192;

/// Dirty ranges kept before the next publish rescans the whole heap instead.
const DIRTY_MOST: usize = 1 << 15;

/// Threads making images for descriptors that own a texture.
const WORKERS: usize = 3;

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
    dirty: Vec::new(),
    rescan: false,
});

/// The heap's address range, for the cheap test in [`wrote`].
static RANGE: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// `SetDescriptorHeaps`: remembers the view heap among `heaps`.
pub(crate) fn set(heaps: &[crate::object::This]) {
    let Some((start, count, step)) = heaps.iter().find_map(|h| crate::descriptor::view_heap_of(*h)) else {
        return;
    };
    let mut heap = HEAP.lock();
    if heap.start == start && heap.count == count {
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
    *heap = Heap { start, count, step, seen: Vec::new(), cursor: 0, dirty: Vec::new(), rescan: true };
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(start + u64::from(count) * step, Ordering::Relaxed);
}

/// The title wrote `count` descriptors at `at` (a create call or a copy).
pub(crate) fn wrote(at: u64, count: u32) {
    if at < RANGE.0.load(Ordering::Relaxed) || at >= RANGE.1.load(Ordering::Relaxed) {
        return;
    }
    let mut heap = HEAP.lock();
    crate::counters::heap_written((at - heap.start) / heap.step.max(1) + u64::from(count));
    if heap.dirty.len() >= DIRTY_MOST {
        heap.rescan = true;
    } else {
        heap.dirty.push((at, count));
    }
}

/// Whether a publish leaves placed texture images to the workers
/// (`VICTORY_HEAP_DEFER=1`, off by default: it did not raise the frame count
/// and 2 of 10 deferring runs froze or crashed the GPU, see AGENTS.md). Off,
/// the images are made inline, still outside the heap lock.
fn defer_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_DEFER").is_some_and(|v| v == "1"))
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
        if self.seen.len() != count {
            self.seen = vec![([0; 3], State::Open); count];
        }
        let mut jobs = Vec::new();
        let mut high = 0usize;
        let looked;
        if std::mem::take(&mut self.rescan) {
            self.dirty.clear();
            for i in 0..count {
                self.check(i, &mut jobs, &mut high);
            }
            looked = count;
        } else {
            let mut n = 0usize;
            for (at, len) in std::mem::take(&mut self.dirty) {
                let first = (at - self.start) / self.step;
                for i in first..(first + u64::from(len)).min(count as u64) {
                    self.check(i as usize, &mut jobs, &mut high);
                    n += 1;
                }
            }
            let from = self.cursor;
            for k in 0..WINDOW.min(count) {
                self.check((from + k) % count, &mut jobs, &mut high);
            }
            self.cursor = (from + WINDOW) % count;
            looked = n + WINDOW.min(count);
        }
        crate::counters::heap_nonzero(high as u64);
        crate::counters::memory::read_many(crate::counters::memory::Reader::HeapScan, self.start, looked as u64, 12);
        // A dirty range and the window can name the same descriptor.
        jobs.sort_unstable_by_key(|j| j.i);
        jobs.dedup_by_key(|j| j.i);
        (jobs, looked)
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
    let began = std::time::Instant::now();
    let _publish = crate::counters::time(crate::counters::Stage::Publish);
    let (start, count, step, jobs, looked, imported) = {
        let mut heap = HEAP.lock();
        if heap.start == 0 {
            return None;
        }
        let imported = crate::resource::import_at(heap.start);
        let (jobs, looked) = heap.gather();
        (heap.start, heap.count, heap.step, jobs, looked, imported)
    };
    let gather_us = began.elapsed().as_micros() as u64;
    // The lock is free from here: `SetDescriptorHeaps` and `wrote` go on.
    let mut results = Vec::with_capacity(jobs.len());
    let mut owed = Vec::new();
    for job in &jobs {
        let state = match stamp_slot(start + job.i as u64 * step, !defer_textures()) {
            Stamp::Nothing => State::Open,
            Stamp::Done => State::Done,
            Stamp::Owed => {
                owed.push((job.i, job.words));
                State::Deferred
            }
        };
        results.push((job.i, job.words, state));
    }
    let stamped = results.iter().filter(|r| r.2 != State::Open).count();
    if !results.is_empty() {
        let mut heap = HEAP.lock();
        if heap.start == start && heap.count == count {
            for (i, words, state) in results {
                heap.seen[i] = (words, state);
            }
        }
    }
    let waiting = if owed.is_empty() { 0 } else { queue::push(start, count, step, owed) };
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
                waiting,
                us = began.elapsed().as_micros() as u64,
                gather_us,
                imported = imported.is_some(),
                "the resource heap's descriptors stamped"
            );
        }
    }
    Some((RESOURCE_HEAP_SLOT, crate::resource::device_address_of(start)))
}

/// Descriptors waiting for an image, and the threads that make them.
mod queue {
    use super::*;

    struct Work {
        start: u64,
        count: u32,
        step: u64,
        i: usize,
        words: [u32; 3],
    }

    static WORK: Mutex<VecDeque<Work>> = Mutex::new(VecDeque::new());
    static WAKE: Condvar = Condvar::new();
    static STARTED: std::sync::Once = std::sync::Once::new();

    /// Queues the descriptors of heap `start` owed an image; the queue length.
    pub(super) fn push(start: u64, count: u32, step: u64, owed: Vec<(usize, [u32; 3])>) -> usize {
        STARTED.call_once(|| {
            for n in 0..WORKERS {
                let spawned = std::thread::Builder::new().name(format!("heap-stamp-{n}")).spawn(run);
                if let Err(why) = spawned {
                    tracing::warn!(%why, "a heap stamping thread did not start");
                }
            }
        });
        let mut work = WORK.lock();
        work.extend(owed.into_iter().map(|(i, words)| Work { start, count, step, i, words }));
        let len = work.len();
        drop(work);
        WAKE.notify_all();
        len
    }

    fn run() {
        loop {
            let job = {
                let mut work = WORK.lock();
                while work.is_empty() {
                    WAKE.wait(&mut work);
                }
                work.pop_front()
            };
            if let Some(job) = job {
                make(&job);
            }
        }
    }

    /// Makes the image of one descriptor and, if the title left it alone
    /// meanwhile, marks it done.
    fn make(job: &Work) {
        {
            // The heap this was queued for is still the heap, and the record
            // still the one seen (else a later publish has it as a new job).
            let heap = HEAP.lock();
            let current = heap.start == job.start
                && heap.count == job.count
                && heap.seen.get(job.i).map(|s| s.1) == Some(State::Deferred);
            if !current || heap.read(job.i) != job.words {
                return;
            }
        }
        let at = job.start + job.i as u64 * job.step;
        if stamp_slot(at, true) == Stamp::Nothing {
            return;
        }
        let mut heap = HEAP.lock();
        if heap.start == job.start && heap.count == job.count && heap.seen[job.i] == (job.words, State::Deferred) {
            heap.seen[job.i].1 = State::Done;
        }
    }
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
}
