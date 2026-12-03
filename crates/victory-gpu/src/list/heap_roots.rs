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

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) use victory_shader::emit::RESOURCE_HEAP_SLOT;

/// Most descriptors looked at: a heap is a million or so.
const MOST: u32 = 1 << 21;

/// Descriptors the round-robin looks at per publish, for writes that no
/// descriptor call announced (a title that copies records as bytes).
const WINDOW: usize = 8192;

/// Dirty ranges kept before the next publish rescans the whole heap instead.
const DIRTY_MOST: usize = 1 << 15;

struct Heap {
    start: u64,
    count: u32,
    step: u64,
    /// Per descriptor: the record's words when last stamped, and whether a
    /// device address was found (a slot without one is tried again).
    seen: Vec<([u32; 3], bool)>,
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
    if heap.dirty.len() >= DIRTY_MOST {
        heap.rescan = true;
    } else {
        heap.dirty.push((at, count));
    }
}

impl Heap {
    /// Stamps descriptor `i` if its record changed or had no address yet.
    fn look(&mut self, i: usize) -> bool {
        let at = self.start + i as u64 * self.step;
        // SAFETY: a descriptor slot of the title's heap, 12 bytes are read.
        let words = unsafe { (at as *const [u32; 3]).read_unaligned() };
        let seen = &mut self.seen[i];
        if seen.1 && seen.0 == words {
            return false;
        }
        let found = super::roots::stamp_slot(at);
        *seen = (words, found);
        found
    }
}

/// The block word for the resource heap, after stamping the descriptors the
/// title wrote since the last call. `None` before the title set a heap.
pub(crate) fn word() -> Option<(u32, u64)> {
    let mut heap = HEAP.lock();
    if heap.start == 0 {
        return None;
    }
    let imported = crate::resource::import_at(heap.start);
    let count = heap.count as usize;
    if heap.seen.len() != count {
        heap.seen = vec![([0; 3], false); count];
    }
    let began = std::time::Instant::now();
    let mut stamped = 0u32;
    let mut looked = 0usize;
    let mut dirty_us = 0u64;
    if std::mem::take(&mut heap.rescan) {
        heap.dirty.clear();
        for i in 0..count {
            stamped += u32::from(heap.look(i));
        }
        looked = count;
    } else {
        let dirty = std::mem::take(&mut heap.dirty);
        for (at, n) in dirty {
            let first = (at - heap.start) / heap.step;
            for i in first..(first + u64::from(n)).min(count as u64) {
                stamped += u32::from(heap.look(i as usize));
                looked += 1;
            }
        }
        dirty_us = began.elapsed().as_micros() as u64;
        let from = heap.cursor;
        for k in 0..WINDOW.min(count) {
            stamped += u32::from(heap.look((from + k) % count));
        }
        heap.cursor = (from + WINDOW) % count;
        looked += WINDOW.min(count);
    }
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() || began.elapsed().as_millis() >= 100 {
            tracing::info!(
                n,
                count,
                looked,
                stamped,
                us = began.elapsed().as_micros() as u64,
                dirty_us,
                imported = imported.is_some(),
                "the resource heap's descriptors stamped"
            );
        }
    }
    Some((RESOURCE_HEAP_SLOT, crate::resource::device_address_of(heap.start)))
}
