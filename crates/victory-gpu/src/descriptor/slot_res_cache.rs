//! Per-thread cache for `descriptor::live::slot_res_of_record`
//! (`VICTORY_RECORD_SLIM_V2=1`, default OFF).
//!
//! Eliminates the contended global `VIEWS.read()` lock for kind-0 entries
//! (guarded by `entry_frees(entry)` read *before* `views_read()` on miss,
//! matching `batch_memo.rs`'s exact protocol) and reuses `placed_shape_cache`
//! for `PLACED` descriptors (zero locks, zero atomics).

use std::cell::UnsafeCell;

use super::SlotRes;

const SLOTS: usize = 1024;

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    frees: u32,
    res: [SlotRes; 2],
}

type Table = [Option<Entry>; SLOTS];

thread_local! {
    // Only touched inside `get` / `put` with pure POD reads/writes and an atomic load.
    static CACHE: UnsafeCell<Option<Box<Table>>> = const { UnsafeCell::new(None) };
}

#[cold]
fn alloc_table() -> Box<Table> {
    Box::new([None; SLOTS])
}

#[inline]
fn slot_of(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize & (SLOTS - 1)
}

#[inline]
pub(super) fn get(i: u32, generation: u32) -> Option<[SlotRes; 2]> {
    let key = (u64::from(i) << 32) | u64::from(generation);
    let frees = super::super::entry_frees(i);
    CACHE.with(|c| {
        // SAFETY: thread-local, non-reentrant pure POD lookup.
        let table = unsafe { (*c.get()).as_deref() }?;
        let e = table[slot_of(key)]?;
        (e.key == key && e.frees == frees).then_some(e.res)
    })
}

#[inline]
pub(super) fn put(i: u32, generation: u32, frees: u32, res: [SlotRes; 2]) {
    let key = (u64::from(i) << 32) | u64::from(generation);
    let idx = slot_of(key);
    CACHE.with(|c| {
        // SAFETY: thread-local, non-reentrant write; `alloc_table` finishes before mutation.
        let slot = unsafe { &mut *c.get() };
        let table = slot.get_or_insert_with(alloc_table);
        table[idx] = Some(Entry { key, frees, res });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_and_invalidates_on_entry_free() {
        let idx = 777u32;
        let generation = 5u32;
        let frees = super::super::super::entry_frees(idx);
        let val = [SlotRes::Range { range: (0x10000, 256), tex_uav: false }, SlotRes::None];
        put(idx, generation, frees, val);
        assert!(matches!(get(idx, generation), Some([SlotRes::Range { range: (0x10000, 256), .. }, SlotRes::None])));
        assert!(get(idx, generation + 1).is_none());
        super::super::super::note_freed(idx);
        assert!(get(idx, generation).is_none(), "entry_frees bump must invalidate cached SlotRes");
    }
}
