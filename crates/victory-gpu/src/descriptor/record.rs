//! The record written into a title's descriptor slot, and reading it back.

use super::*;

impl View {
    /// The resource objects the view names.
    pub(super) fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

}

// Slot eviction (`VICTORY_SLOT_EVICT=1`, `crate::resource::slot_evict`): memory stack by
// skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0), patch 06 and its base.

#[inline]
pub(super) fn placed_words_for(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> Option<[u32; 2]> {
    let (shape, address) = shape_of(unordered, resource, desc);
    if address >> PLACED_ADDRESS_BITS != 0 {
        return None;
    }
    shape_id(shape).map(|id| {
        NAMED_WHOLE[1].add(1);
        placed_words(id, address)
    })
}

#[inline]
pub(super) fn write_record_slot(handle: u64, name: &'static str, words: [u32; 2], resource_slot: bool) {
    let [i, generation] = words;
    if crate::desc_trace::enabled() {
        crate::desc_trace::note_create(handle, name, [i, generation]);
    }
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    if resource_slot {
        // SAFETY: a CBV/SRV/UAV slot is 32 bytes; the title just handed all of
        // it to this view, so the stamp words past `+12` are ours to claim.
        unsafe {
            if crate::resource::title_stamp::fast_enabled() {
                // Clear `+16..+24` before sealing so a reused slot never keeps a stale `TITLE_ADDR_TAG`.
                ((handle + 16) as *mut u64).write_unaligned(0);
            }
            ((handle + 28) as *mut u32).write_unaligned(crate::list::seal_of(i, generation));
        }
    }
    let may_be_table = (generation >> KIND_SHIFT) == 0;
    if crate::pipeline::hook_switch::BIND_DESC_FAST.on() {
        crate::list::heap_roots::wrote_kind(handle, 1, may_be_table);
    } else {
        crate::list::heap_roots::wrote(handle, 1);
    }
}

#[inline]
pub(super) fn record_non_uav(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let resource_slot = !matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    let name = match &view {
        View::Shader(..) => "srv",
        View::Placed(false, ..) => "placed_srv",
        View::Constant(..) => "cbv",
        _ => "other",
    };
    let words = words_for(view);
    write_record_slot(handle, name, words, resource_slot);
}

pub(super) fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    crate::uav_memory::note(&view);
    // A sampler slot is 16 bytes (`increment`): `+28` is the next sampler's.
    let resource_slot = !matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    let name = match &view {
        View::Shader(..) => "srv",
        View::Unordered(..) => "uav",
        View::Placed(false, ..) => "placed_srv",
        View::Placed(true, ..) => "placed_uav",
        View::Constant(..) => "cbv",
        _ => "other",
    };
    let words = words_for(view);
    write_record_slot(handle, name, words, resource_slot);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    // (Freed once the lock is gone.)
    let entries = views_write().drop_resource(resource);
    drop(entries);
}

impl Views {
    /// Frees the entries that name `resource`; the list of them, for the caller to drop.
    pub(super) fn drop_resource(&mut self, resource: usize) -> Option<Vec<u32>> {
        let entries = self.by_resource.remove(&resource)?;
        let Views { list, index, free, .. } = self;
        for &i in &entries {
            let (view, generation) = &mut list[i as usize];
            // Entries freed through a view's other resource may hold another
            // view by now.
            if !view.resources().contains(&resource) || !index.remove(view, i) {
                continue;
            }
            // (Below the bits that say a record is no table entry.)
            *generation = ((*generation + 1) & GENERATIONS).max(1);
            note_freed(i);
            // The view's other resource (a counter) keeps a stale entry, which
            // `forget` of that resource skips.
            free.push(i);
        }
        Some(entries)
    }
}

/// Times each table entry (folded by `i`) was freed: a stamp remembered for a
/// record of entry `i` (`list::stamp_memo`) holds while this is unchanged, so
/// the memo needs no lock of [`VIEWS`] to know the entry still names the view
/// (a fold only makes it look again).
pub(super) static FREES: [std::sync::atomic::AtomicU32; 1 << 18] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 18];

pub(crate) fn note_freed(i: u32) {
    FREES[i as usize & ((1 << 18) - 1)].fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// How often table entry `i` (or one folded onto it) was freed; read before
/// the view of a record of kind 0 is looked up.
pub(crate) fn entry_frees(i: u32) -> u32 {
    FREES[i as usize & ((1 << 18) - 1)].load(std::sync::atomic::Ordering::Acquire)
}

/// Raw pointer to the `FREES` table (`1 << 18` `u32`s) for read-only Blood SIMD checks.
#[inline]
pub(crate) fn frees_ptr() -> *const u32 {
    FREES.as_ptr().cast::<u32>()
}

/// Pulls in the free count of table entry `i` (a table scan's prefetch of what a kind-0 hit reads).
#[inline]
pub(crate) fn prefetch_frees(i: u32) {
    crate::list::prefetch_line(&FREES[i as usize & ((1 << 18) - 1)]);
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
pub(super) fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    crate::counters::memory::read_sampled(crate::counters::memory::Reader::Descriptor, handle, 12);
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded by `words` (`[tag, i, generation]`), if valid and alive.
pub(crate) fn view_of_record(words: [u32; 3]) -> Option<View> {
    if words[0] != VIEW_TAG {
        return None;
    }
    view_at(words[1], words[2])
}

/// Records `view` at `handle` for unit tests in sibling modules.
#[cfg(test)]
pub(crate) fn test_record(handle: u64, view: View) {
    record(handle, view);
}

/// Whether `handle` holds a record of a live view, without taking the table of views for the kinds
/// that name their view whole (constant, placed): the table scan asks up to four slots per table, on
/// every recording thread (`VICTORY_RECORD_PROBE=view` = look the view up as before).
#[inline]
pub(crate) fn is_view(handle: u64) -> bool {
    static LOOKUP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let Some(words) = record_at(handle) else { return false };
    let lookup = match LOOKUP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("VICTORY_RECORD_PROBE").is_ok_and(|v| v == "view");
            LOOKUP.store(if v { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            v
        }
    };
    if !lookup && inline() {
        let kind = words[2] >> KIND_SHIFT;
        if kind == CONSTANT || kind == PLACED {
            return true;
        }
    }
    view_of_record(words).is_some()
}

/// Whether the slot at `handle` holds the record of a table entry (kind 0): the only records that can name
/// a resource's texture (`view` gives `View::Shader` for nothing else). Plain reads of 12 bytes, no sampling.
pub(crate) fn names_table_entry(handle: u64) -> bool {
    // SAFETY: the handle is a descriptor slot of the shader-visible heap, at least 16 bytes.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    words[0] == VIEW_TAG && words[2] >> KIND_SHIFT == 0
}

/// The view recorded at `handle`, if one is (and its resource is alive). The resource may be freed as soon as
/// this returns: to read its buffer ask [`live::view_and_buffers`].
pub(crate) fn view(handle: u64) -> Option<View> {
    record_at(handle).and_then(view_of_record)
}

/// A description of `N` words, if the title passes one.
#[inline]
pub(super) fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}
