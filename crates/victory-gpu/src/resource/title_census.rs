//! `VICTORY_TITLE_ADDR_CENSUS=1` (off; runtime, no warm): why a buffer stamp could not be tagged with its title
//! address, for about 1 stamp in 64 of each thread. Nothing is tagged or published, and `VICTORY_TITLE_ADDR` need
//! not be on.
//!
//! Counters `title_addr.why.<reason>.<constants|buffers>` ([`Why`]) are samples: times 64 for stamps. Asked are the
//! stamps from a run and those that go to the tables. **Not** asked: the memo's hits and the batch scan's
//! (`cbv_fast.{memo_hit,placed_memo_hit}`, `stamp_memo.*`), which is where a tile's recurring views and resource
//! objects are mostly answered. Read those beside this before a share is called a share of all slots.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::{IMPORTS, Why, refusal};
use crate::sharded::Sharded;

/// Mean stamps from one sample to the next.
const EVERY: u32 = 64;

/// What the stamped view is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    Constants = 0,
    Buffers = 1,
}

const CLASSES: [&str; 2] = ["constants", "buffers"];

static COUNTS: [[Sharded; CLASSES.len()]; Why::ALL.len()] =
    [const { [const { Sharded::new() }; CLASSES.len()] }; Why::ALL.len()];

thread_local! {
    /// Stamps left until this thread's next sample, and the state its gaps are drawn from.
    static GAP: Cell<(u32, u32)> = const { Cell::new((1, 0x9e37_79b9)) };
    #[cfg(test)]
    static TEST_ON: Cell<bool> = const { Cell::new(false) };
}

/// Tests: the census on this thread, whatever the environment says.
#[cfg(test)]
pub(crate) fn set_test_on(on: bool) {
    TEST_ON.with(|t| t.set(on));
}

/// Tests: the samples of a class so far, over every reason.
#[cfg(test)]
pub(crate) fn samples(class: Class) -> u64 {
    COUNTS.iter().map(|c| c[class as usize].get()).sum()
}

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ON.with(Cell::get) {
        return true;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(&ON),
    }
}

#[cold]
fn init(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_TITLE_ADDR_CENSUS").is_some_and(|v| v == "1");
    if on {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(fields));
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (why, counts) in Why::ALL.iter().zip(&COUNTS) {
        for (class, n) in CLASSES.iter().zip(counts) {
            out.push((format!("title_addr.why.{}.{class}", why.name()), n.get()));
        }
    }
}

/// Whether this stamp is a sample. The gaps are 1..=127 at random: tables have fixed shapes, and every 64th stamp
/// would keep meeting the same slot of them.
fn sampled() -> bool {
    GAP.with(|g| {
        let (left, mut x) = g.get();
        if left > 1 {
            g.set((left - 1, x));
            return false;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        g.set((1 + (x >> 8) % (2 * EVERY - 1), x));
        true
    })
}

/// A buffer view `title .. title + len` was given the device address `device` (0 = none). `len` is the view's own
/// length, before the stamp cut it to the room there is.
#[inline]
pub(crate) fn note(class: Class, title: u64, device: u64, len: u64) {
    if enabled() {
        note_sampled(class, title, device, len);
    }
}

#[cold]
fn note_sampled(class: Class, title: u64, device: u64, len: u64) {
    if sampled() {
        COUNTS[why(title, device, len) as usize][class as usize].add(1);
    }
}

fn why(title: u64, device: u64, len: u64) -> Why {
    let on_tile = crate::phys::vram_tiles::is_window_bda(device);
    refusal(&IMPORTS.read(), title, device, len, on_tile).err().unwrap_or(Why::Ok)
}

#[cfg(test)]
#[path = "title_census_tests.rs"]
mod tests;
