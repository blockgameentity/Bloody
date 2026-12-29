//! Per-thread lock-free cache of immutable placed-view shapes
//! (`VICTORY_RECORD_SLIM_V2=1`, default OFF).
//!
//! `Views::shapes` is strictly append-only and never modified or freed
//! (`table.rs::placed_shape`). Caching `shape_id -> (unordered, resource, desc)`
//! per thread removes the contended global `VIEWS.read()` lock from
//! `stamp_cbv_placed` (`table_stamp`, the #1 CPU hotspot in `report.txt`) and
//! from `descriptor::live::slot_res_of_record` for `PLACED` descriptors.

use std::cell::UnsafeCell;

pub(super) type PlacedShapeData = (bool, [u32; 14], [u32; 16]);

const SLOTS: usize = 512;

#[derive(Clone, Copy)]
struct Entry {
    shape: u32,
    data: PlacedShapeData,
}

type Table = [Option<Entry>; SLOTS];

thread_local! {
    // Only touched inside `get` / `put` with pure POD reads/writes and no callbacks.
    static CACHE: UnsafeCell<Option<Box<Table>>> = const { UnsafeCell::new(None) };
}

#[cold]
fn alloc_table() -> Box<Table> {
    Box::new([None; SLOTS])
}

#[inline]
fn slot_of(shape: u32) -> usize {
    (shape.wrapping_mul(0x9e37_79b1) >> 23) as usize & (SLOTS - 1)
}

#[inline]
pub(super) fn get(shape: u32) -> Option<PlacedShapeData> {
    CACHE.with(|c| {
        // SAFETY: thread-local, non-reentrant pure POD lookup.
        let table = unsafe { (*c.get()).as_deref() }?;
        let e = table[slot_of(shape)]?;
        (e.shape == shape).then_some(e.data)
    })
}

#[inline]
pub(super) fn put(shape: u32, data: PlacedShapeData) {
    let idx = slot_of(shape);
    CACHE.with(|c| {
        // SAFETY: thread-local, non-reentrant write; `alloc_table` finishes before mutation.
        let slot = unsafe { &mut *c.get() };
        let table = slot.get_or_insert_with(alloc_table);
        table[idx] = Some(Entry { shape, data });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_and_distinguishes_placed_shapes() {
        let a: PlacedShapeData = (false, [1; 14], [2; 16]);
        let b: PlacedShapeData = (true, [3; 14], [4; 16]);
        put(11, a);
        put(12, b);
        assert_eq!(get(11), Some(a));
        assert_eq!(get(12), Some(b));
        assert_eq!(get(13), None);
    }
}
