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
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHAPE_CACHE").is_none_or(|v| v != "0"))
}

struct Memo {
    slots: Vec<Option<(Shape, u32)>>,
}

thread_local! {
    static MEMO: RefCell<Memo> = const { RefCell::new(Memo { slots: Vec::new() }) };
}

fn slot_of(shape: &Shape) -> usize {
    let mut h = u64::from(shape.0).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &w in shape.1.iter().chain(shape.2.iter()) {
        h = (h ^ u64::from(w)).wrapping_mul(0x0100_0000_01b3_u64 | 1).rotate_left(23);
    }
    (h ^ h >> 29) as usize % SLOTS
}

/// The number of `shape` if this thread has met it.
pub(super) fn get(shape: &Shape) -> Option<u32> {
    MEMO.with(|m| {
        let m = m.borrow();
        match m.slots.get(slot_of(shape)) {
            Some(Some((s, n))) if s == shape => Some(*n),
            _ => None,
        }
    })
}

/// Remember `shape` as number `n`.
pub(super) fn put(shape: &Shape, n: u32) {
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.slots.is_empty() {
            m.slots.resize(SLOTS, None);
        }
        m.slots[slot_of(shape)] = Some((*shape, n));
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
