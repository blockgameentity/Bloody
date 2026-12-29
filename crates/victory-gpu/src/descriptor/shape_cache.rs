//! A per-thread memo of placed-view shape numbers (`VICTORY_SHAPE_CACHE`, default on, `=0` = the table
//! lookup every time).
//!
//! Every placed view the title writes is looked up by its shape (116 bytes) in a `BTreeMap` behind the
//! `VIEWS` read lock, from five job threads at once. Shapes are only ever appended and never change or
//! move (`Views::shape`), so a thread may keep any answer for good: a direct-mapped table of the last
//! shapes it met answers a repeat with one hash and one compare, no lock and no tree walk.

use super::Shape;
use std::cell::UnsafeCell;

const SLOTS: usize = 256;
const SLOTS_V2: usize = 2048;

/// Whether the memo is used.
#[inline]
pub(super) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(on_cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_SHAPE_CACHE").is_none_or(|v| v != "0");
    on_cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

struct Slot {
    tag: u64,
    shape: Shape,
    id: u32,
}

type Table = [Option<Slot>; SLOTS];
type TableV2 = [Option<Slot>; SLOTS_V2];

thread_local! {
    // Only accessed inside `get` and `put`, which perform pure POD reads/writes with no callbacks
    // or re-entrancy.
    static MEMO: UnsafeCell<Option<Box<Table>>> = const { UnsafeCell::new(None) };
    static MEMO_V2: UnsafeCell<Option<Box<TableV2>>> = const { UnsafeCell::new(None) };
}

#[cold]
fn alloc_table() -> Box<Table> {
    Box::new([const { None }; SLOTS])
}

#[cold]
fn alloc_table_v2() -> Box<TableV2> {
    Box::new([const { None }; SLOTS_V2])
}

#[inline]
fn hash_of_raw(shape: &Shape) -> u64 {
    if victory_blood::hooks_fast::enabled() {
        victory_blood::hooks_fast::shape_hash(shape.0, &shape.1, &shape.2)
    } else {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = u64::from(shape.0).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = 0;
        while i < 14 {
            let a = u64::from(shape.1[i]) | (u64::from(shape.1[i + 1]) << 32);
            let b = u64::from(shape.2[i]) | (u64::from(shape.2[i + 1]) << 32);
            h = (h ^ a).rotate_left(5).wrapping_mul(K);
            h = (h ^ b).rotate_left(5).wrapping_mul(K);
            i += 2;
        }
        h
    }
}

#[inline]
fn hash_of(shape: &Shape) -> (usize, u64) {
    let h = hash_of_raw(shape);
    let idx = ((h ^ (h >> 29)) as usize) & (SLOTS - 1);
    (idx, h)
}

#[inline]
fn hash_of_v2(shape: &Shape) -> (usize, u64) {
    let h = hash_of_raw(shape);
    let idx = ((h ^ (h >> 29)) as usize) & (SLOTS_V2 - 1);
    (idx, h)
}

#[inline]
fn shapes_eq(a: &Shape, b: &Shape) -> bool {
    if victory_blood::hooks_fast::enabled() {
        victory_blood::hooks_fast::shape_eq(a.0, &a.1, &a.2, b.0, &b.1, &b.2)
    } else {
        *a == *b
    }
}

/// The number of `shape` if this thread has met it.
#[inline]
pub(super) fn get(shape: &Shape) -> Option<u32> {
    if victory_vulkan::command::record_slim_v2::enabled() {
        return MEMO_V2.with(|m| {
            // SAFETY: thread-local, non-reentrant pure POD comparison.
            let table = unsafe { (*m.get()).as_deref() }?;
            let (idx, tag) = hash_of_v2(shape);
            let s = table[idx].as_ref()?;
            (s.tag == tag && shapes_eq(&s.shape, shape)).then_some(s.id)
        });
    }
    MEMO.with(|m| {
        // SAFETY: thread-local, non-reentrant pure POD comparison.
        let table = unsafe { (*m.get()).as_deref() }?;
        let (idx, tag) = hash_of(shape);
        let s = table[idx].as_ref()?;
        (s.tag == tag && shapes_eq(&s.shape, shape)).then_some(s.id)
    })
}

/// Remember `shape` as number `n`.
#[inline]
pub(super) fn put(shape: &Shape, n: u32) {
    if victory_vulkan::command::record_slim_v2::enabled() {
        let (idx, tag) = hash_of_v2(shape);
        MEMO_V2.with(|m| {
            // SAFETY: thread-local, non-reentrant write; `alloc_table_v2` completes before mutating the slot.
            let slot = unsafe { &mut *m.get() };
            let table = slot.get_or_insert_with(alloc_table_v2);
            table[idx] = Some(Slot { tag, shape: *shape, id: n });
        });
        return;
    }
    let (idx, tag) = hash_of(shape);
    MEMO.with(|m| {
        // SAFETY: thread-local, non-reentrant write; `alloc_table` completes before mutating the slot.
        let slot = unsafe { &mut *m.get() };
        let table = slot.get_or_insert_with(alloc_table);
        table[idx] = Some(Slot { tag, shape: *shape, id: n });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remembered_shape_answers_and_a_neighbour_does_not() {
        let a: Shape = (false, [1; 14], [2; 14]);
        let mut b = a;
        b.2[13] = 3;
        assert_eq!(get(&a), None);
        put(&a, 7);
        assert_eq!(get(&a), Some(7));
        assert_eq!(get(&b), None, "one word apart is another shape");
        put(&b, 8);
        assert_eq!(get(&b), Some(8));
    }
}
