//! `VICTORY_SAMPLER_HEAP` (default on; keyed, with `=0` the shader does not read the slot): the sampler heap a list
//! named with `SetDescriptorHeaps`, in a parameter slot of its own.
//!
//! A program that indexes samplers takes the heap's address in a user SGPR (`RootType::SamplerHeap`),
//! which its layout gives root slot 0, the title's first table: `s_load_dwordx4 [heap + 0x400]` read a
//! texture record of that table as an S#. The heap is state of the list, like its root arguments, but
//! outlives a root signature change; `Reset` forgets it. A heap of ours is one mirror allocation, in
//! the pointer guard's table from its creation. One the title placed in its own memory is imported when
//! it is set, and its device address looked up at each publish, as a root argument's is. The address a
//! slice holds is kept per bind point: a flush of otherwise clean roots writes a new slice when the
//! import has appeared, moved or gone since ([`Published::moved`]). Either way its raw S# words need no
//! stamp. A slice that belongs to no list (`super::last_words`) names no heap.
//!
//! Slot 55 stays 0 (samplers read zero words) for a list with no sampler heap and for one that has no
//! device address (`sampler_heap.{none,no_device}`); it is never given another address instead. The guard is
//! what makes a read through 0 a zero, so without it the switch is off (`emit::sampler_heap`).

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use smallvec::SmallVec;
use victory_shader::emit::SAMPLER_HEAP_SLOT;

use super::store::ListMeta;
use super::with_list;
use crate::descriptor::SamplerHeap;
use crate::list::This;
use crate::sharded::Sharded;

/// Bit of a heap word: the rest is the title address of a placed heap, not a device address.
const PLACED: u64 = 1 << 63;

static PUBLISHED: Sharded = Sharded::new();
/// Slices of a list that has set no sampler heap: a program that samples through it there reads a zero S#,
/// with which a comparison sample answers 0.
static NONE: Sharded = Sharded::new();
static NO_DEVICE: Sharded = Sharded::new();
static SLOT_TAKEN: Sharded = Sharded::new();

/// Whether the host publishes the heap (read once; the shader side reads the same variable).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = victory_shader::emit::sampler_heap();
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

/// `sampler_heap.*` counters.
fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("sampler_heap.published".into(), PUBLISHED.get()));
    out.push(("sampler_heap.none".into(), NONE.get()));
    out.push(("sampler_heap.no_device".into(), NO_DEVICE.get()));
    out.push(("sampler_heap.slot_taken".into(), SLOT_TAKEN.get()));
}

/// The heap word of the sampler heap among `heaps`: its device address, or its title address and
/// [`PLACED`] (imported here, whole); 0 for none.
pub(in crate::list) fn named(heaps: &[This]) -> u64 {
    match heaps.iter().find_map(|h| crate::descriptor::sampler_heap_of(*h)) {
        None => 0,
        Some(SamplerHeap::Ours(device)) => device,
        Some(SamplerHeap::Unmirrored) => {
            NO_DEVICE.add(1);
            0
        }
        Some(SamplerHeap::Placed { start, bytes }) => {
            // A refusal is counted at the publish, which asks again.
            let _ = crate::resource::import_span(start, bytes);
            start | PLACED
        }
    }
}

/// The device address behind a heap word, 0 when it has none.
fn device_of(heap: u64) -> u64 {
    if heap & PLACED == 0 {
        return heap;
    }
    let start = heap & !PLACED;
    // Imports the range when none covers it; the address itself comes back when that was refused.
    let (_, device) = crate::resource::root_device_address(start);
    if device != start {
        return device;
    }
    NO_DEVICE.add(1);
    0
}

/// A list's heap word and the device address its slice at one bind point holds for it.
#[derive(Clone, Copy, Default)]
pub(super) struct Published {
    heap: u64,
    device: u64,
}

impl Published {
    #[inline]
    pub(super) fn of(meta: &ListMeta, w: usize) -> Self {
        Self { heap: meta.samplers(), device: meta.sampler_dev[w].load(Ordering::Relaxed) }
    }

    /// Whether the slice names an address the heap no longer has. A heap of ours never moves: one bit test.
    #[inline]
    pub(super) fn moved(self) -> bool {
        self.heap & PLACED != 0 && placed_moved(self.heap & !PLACED, self.device)
    }
}

fn placed_moved(start: u64, published: u64) -> bool {
    if published == 0 {
        // Refused at the publish: look only, or every draw would try the import again.
        return crate::resource::device_address_of(start) != start;
    }
    // From the thread's own ranges while the import holds; imports again after it was retired.
    crate::resource::root_device_address(start).1 != published
}

/// The slice just written for `meta` at `w` holds `device` ([`add`]'s answer).
#[inline]
pub(super) fn note(meta: &ListMeta, w: usize, device: u64) {
    meta.sampler_dev[w].store(device, Ordering::Relaxed);
}

/// `list` reads its samplers from `heap` (a word of [`named`], 0: none) from its next draw or dispatch on.
pub(in crate::list) fn set(list: This, heap: u64) {
    let id = list as usize;
    with_list(id, |lists| {
        if heap == 0 && !lists.contains_key(&id) {
            return;
        }
        let entry = lists.entry(id).or_default();
        if entry.meta.samplers() == heap {
            return;
        }
        entry.pristine = false;
        entry.meta.set_samplers(heap);
        for w in 0..2 {
            entry.meta.clean[w].store(false, Ordering::Release);
            entry.dirty[w] = true;
        }
    });
}

/// The sampler heap word of `id`, from this thread's last list when it is that one.
pub(super) fn of(id: usize) -> u64 {
    super::LAST_LIST
        .with(|last| last.borrow().as_ref().filter(|(k, _)| *k == id).map(|(_, m)| m.samplers()))
        .unwrap_or_else(|| with_list(id, |lists| lists.get(&id).map_or(0, |e| e.meta.samplers())))
}

/// Adds the heap's word to a slice, unless a root argument of the title has the slot. Answers the heap's
/// device address, 0 for none.
#[inline]
pub(super) fn add(words: &mut SmallVec<[(u32, u64); 16]>, samplers: u64) -> u64 {
    if samplers == 0 {
        if enabled() {
            NONE.add(1);
        }
        return 0;
    }
    let device = device_of(samplers);
    if device == 0 {
        return 0;
    }
    if words.iter().any(|&(slot, _)| slot == SAMPLER_HEAP_SLOT) {
        SLOT_TAKEN.add(1);
    } else {
        PUBLISHED.add(1);
        words.push((SAMPLER_HEAP_SLOT, device));
    }
    device
}

#[cfg(test)]
#[path = "sampler_heap_tests.rs"]
mod tests;
