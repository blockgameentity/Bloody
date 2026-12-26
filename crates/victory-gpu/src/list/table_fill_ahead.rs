//! The set of the *next* table is fetched while the title fills this one (`VICTORY_TABLE_FILL_AHEAD`; a hint, no result
//! depends on it).
//!
//! Nearly all of the fill hook's time is the locked exchange on a set that was last written frames ago, often by another
//! core. The title's allocator (`+0x4d9d9a0`) hands tables out downwards: `next = (cursor - size) & !31`, a cursor a
//! context. So the next table lies `32 * its slots` below this one, and how many slots it has follows from the layout
//! before it: the stages of a pipeline are filled in one order, draw after draw. A wrong guess, the first table of a
//! new chunk or another context on the same thread cost one needless fetch. `table_fill.ahead_{hit,miss}` count.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_core::ab::live::{self, Live};

const LAYOUTS: usize = 128;

struct Seen {
    /// Slots of the table that followed one of this layout, last time (0 = never seen).
    after: [Cell<u16>; LAYOUTS],
    /// The layout of the last table.
    last: Cell<u8>,
    /// Where the next table was expected (0 = no guess).
    expected: Cell<u64>,
}

thread_local! {
    static SEEN: Seen = const { Seen { after: [const { Cell::new(0) }; LAYOUTS], last: Cell::new(0), expected: Cell::new(0) } };
}

#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var("VICTORY_TABLE_FILL_AHEAD").is_ok_and(|v| matches!(v.trim(), "0" | "off"));
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    live::get(Live::FillAhead).unwrap_or_else(|| match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    })
}

/// A table of `count` slots laid out by `layout` is filled at `table`. Answers where the next one is expected, and
/// whether this one was where it was expected (`None` = there was no guess).
#[inline]
pub(super) fn step(layout: u64, table: u64, count: u64) -> (Option<u64>, Option<bool>) {
    SEEN.with(|s| {
        let guessed = s.expected.get();
        let hit = (guessed != 0).then_some(guessed == table);
        let key = (layout.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize;
        s.after[usize::from(s.last.get()) % LAYOUTS].set(count as u16);
        s.last.set(key as u8);
        let slots = u64::from(s.after[key].get());
        let next = if slots == 0 { 0 } else { table.saturating_sub(slots * 32) };
        s.expected.set(next);
        ((next != 0).then_some(next), hit)
    })
}

/// Asks for the line at `at` to write to it.
#[inline]
pub(super) fn fetch_to_write<T>(at: &T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch reads and writes nothing; a processor without the instruction takes it as a no-op.
    unsafe {
        std::arch::asm!("prefetchw [{}]", in(reg) std::ptr::from_ref(at), options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = at;
}

#[cfg(test)]
#[path = "table_fill_ahead_tests.rs"]
mod tests;
