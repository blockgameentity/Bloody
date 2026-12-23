//! A per-thread memo of placed-view shape numbers (`VICTORY_SHAPE_CACHE`, default on, `=0` = the table
//! lookup every time).
//!
//! Every placed view the title writes is looked up by its shape (116 bytes) in a `BTreeMap` behind the
//! `VIEWS` read lock, from five job threads at once. Shapes are only ever appended and never change or
//! move (`Views::shape`), so a thread may keep any answer for good: a direct-mapped table of the last
//! shapes it met answers a repeat with one hash and one compare, no lock and no tree walk.

use super::Shape;
use std::cell::RefCell;

const SLOTS: usize = 256;

/// Whether the memo is used.
#[inline]
pub(super) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_SHAPE_CACHE").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

type Table = [Option<(Shape, u32)>; SLOTS];

struct Memo {
    slots: Option<Box<Table>>,
}

thread_local! {
    static MEMO: RefCell<Memo> = const { RefCell::new(Memo { slots: None }) };
}

#[inline]
fn slot_of(shape: &Shape) -> usize {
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
    ((h ^ (h >> 29)) as usize) & (SLOTS - 1)
}

/// The number of `shape` if this thread has met it.
#[inline]
pub(super) fn get(shape: &Shape) -> Option<u32> {
    let idx = slot_of(shape);
    MEMO.with(|m| {
        let m = m.borrow();
        let table = m.slots.as_deref()?;
        match &table[idx] {
            Some((s, n)) if s == shape => Some(*n),
            _ => None,
        }
    })
}

/// Remember `shape` as number `n`.
#[inline]
pub(super) fn put(shape: &Shape, n: u32) {
    let idx = slot_of(shape);
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let table = m.slots.get_or_insert_with(|| Box::new([const { None }; SLOTS]));
        table[idx] = Some((*shape, n));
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
