//! "This exact list of ranges was already noted, and noting it again changes nothing" (`VICTORY_NOTE_REPEAT`, default on,
//! `=0` = every call walks its ranges).
//!
//! Every compute dispatch of the title's job threads reports the buffers it writes twice over: `vram_tiles::written::note`
//! (the tile promoter must not take them) and `vram_shadow::note_ranges` (shadow candidates). A dispatch repeats its views
//! frame after frame and a pass issues the same dispatch many times, so nearly every call finds each range already known
//! and does a hash probe or two per range (~30 ns each, 4 lists a dispatch, w219: 2.5 us a hook call on all of `compute_hooks`).
//!
//! A caller that finds its call a *pure repeat* (every range already seen, nothing to mark, demote or count) remembers
//! `(hash of the ranges, epoch)` here; the next call with the same ranges under the same epoch returns at once. The epoch is whatever
//! else the call's answer depends on (the tile generation for `written`, the frame and the thread's `SEEN` clears for
//! `vram_shadow`): a different epoch is a different key. The hash covers every range and the length; a 64-bit collision would
//! skip one note of a repeated list, and the memo is per thread and 64 entries wide.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_NOTE_REPEAT` (default on, `=0` = off).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NOTE_REPEAT").is_none_or(|v| v != "0"))
}

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(crate) static FORCE: AtomicU64 = AtomicU64::new(0);

const WAYS: usize = 64;

/// A thread's remembered lists: `(key | 1, epoch)`, 0 = empty.
pub(crate) struct Repeat {
    slots: [Cell<(u64, u64)>; WAYS],
    skipped: Cell<u32>,
}

impl Repeat {
    pub(crate) const fn new() -> Self {
        Self { slots: [const { Cell::new((0, 0)) }; WAYS], skipped: Cell::new(0) }
    }

    /// The key of `ranges` (order and length count).
    pub(crate) fn key(ranges: &[(u64, u64)]) -> u64 {
        let mut h = ranges.len() as u64;
        for &(a, l) in ranges {
            h = (h.rotate_left(29) ^ a).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h = (h.rotate_left(31) ^ l).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        }
        h | 1
    }

    /// Whether `key` was remembered under `epoch`.
    pub(crate) fn seen(&self, key: u64, epoch: u64) -> bool {
        let hit = self.slots[(key >> 8) as usize % WAYS].get() == (key, epoch);
        if hit {
            let n = self.skipped.get() + 1;
            if n >= 256 {
                SKIPPED.fetch_add(u64::from(n), Relaxed);
                self.skipped.set(0);
            } else {
                self.skipped.set(n);
            }
        }
        hit
    }

    pub(crate) fn remember(&self, key: u64, epoch: u64) {
        self.slots[(key >> 8) as usize % WAYS].set((key, epoch));
    }
}

static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// `note_repeat.skipped`: calls answered from the memo.
pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("note_repeat.skipped".to_owned(), SKIPPED.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_remembered_by_its_ranges_in_order_and_its_epoch() {
        let r = Repeat::new();
        let a = [(0x10000u64, 64u64), (0x20000, 128)];
        let b = [(0x20000u64, 128u64), (0x10000, 64)];
        let k = Repeat::key(&a);
        assert!(!r.seen(k, 4));
        r.remember(k, 4);
        assert!(r.seen(k, 4));
        assert!(!r.seen(k, 6), "another epoch is another key");
        assert_ne!(Repeat::key(&a), Repeat::key(&b), "order counts");
        assert_ne!(Repeat::key(&a), Repeat::key(&a[..1]), "length counts");
        assert_ne!(Repeat::key(&[]), 0);
    }
}

#[cfg(test)]
impl Repeat {
    /// Test hook: skips counted in this thread and not yet added to the shared total.
    pub(crate) fn pending(&self) -> u32 {
        self.skipped.get()
    }
}
