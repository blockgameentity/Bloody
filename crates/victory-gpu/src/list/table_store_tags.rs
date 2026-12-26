//! The tag probe of the root-table store ([`super`]): `VICTORY_TABLE_STORE_TAGS=1` (runtime, off by default).
//!
//! A miss reads the `table` word of all four ways, four cache lines 192 B apart. The first line of way 0 has
//! room for a 16-bit tag of each way (it was padding, so the store does not grow): a miss reads that one line,
//! and another way only when its tag matches.
//!
//! A tag is a hint, never an answer: a match still reads the slot whole under its sequence. Tag `way` is stored
//! only by the holder of that way's sequence, together with the slot's `table`, so the last holder leaves the two
//! in agreement; a reader beside it sees either tag and at worst misses (a restamp).
//! The switch is read once: a store that was filled without tags has none.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Tag of a way that holds no table.
pub(super) const EMPTY: u16 = 0;

/// Never [`EMPTY`]. Another multiplier than `set_index`'s, so the tables of one set differ in it.
#[inline]
pub(super) fn of(table: u64) -> u16 {
    (((table >> 5).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 48) as u16).max(1)
}

#[inline]
pub(super) fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        0 => init(&STATE),
        s => s == 2,
    }
}

#[cold]
fn init(state: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_TABLE_STORE_TAGS").is_ok_and(|v| v.trim() == "1");
    state.store(1 + u8::from(on), Relaxed);
    on
}

/// `VICTORY_TABLE_STORE_AHEAD=1` (runtime, off by default; turns the tag probe on too): a look-up that misses asks
/// for the way the put after its stamp will take, and that put finds the oldest way in way 0's line ([`super::Slot::ages`]).
/// Without it an evicting put reads the first lines of all four ways, cold unless the look-up just read them.
///
/// Neither changes a stamped byte: the prefetch is a hint, and which entry a put replaces only decides whether a
/// later look-up is a hit (checked as before) or a miss (stamped again).
#[inline]
pub(super) fn ahead() -> bool {
    #[cfg(test)]
    if let Some(on) = super::tags_tests::TEST_AHEAD.with(std::cell::Cell::get) {
        return on;
    }
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        0 => init_ahead(&STATE),
        s => s == 2,
    }
}

#[cold]
fn init_ahead(state: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_TABLE_STORE_AHEAD").is_ok_and(|v| v.trim() == "1");
    state.store(1 + u8::from(on), Relaxed);
    on
}

#[inline]
pub(super) fn tagged() -> bool {
    ahead() || enabled()
}
