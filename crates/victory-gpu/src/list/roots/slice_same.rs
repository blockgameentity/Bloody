//! `VICTORY_SLICE_SAME=1` (off, runtime, no warm): a flush whose words are those this list's recording last wrote at
//! that bind point keeps that slice. No ring turn is claimed and no 1 KiB copy goes into write-combined memory.
//!
//! A bind point is dirtied by a change since the last flush, not by a difference from what that flush wrote (a value
//! set and set back, another root signature and its arguments again, tiles demoted and the addresses unchanged), so
//! equal words are possible. How often the title does it is not measured: read `roots.slice_same.{hit,miss}`.
//!
//! The kept slice is used only while
//! * the list is in the same recording (`carry::History::recording`, renewed by `Reset`), so the submission that
//!   carries the list already stamps it;
//! * nobody has written the slot since (its ring lap is the one noted);
//! * the words and the pointer guard's table address are equal. Heap and sampler words are part of the words.
//!
//! Off with everything that makes a slice more than its words: slice stamping, the mesh probe (both
//! `victory_vulkan::pipeline::slice_reusable`), the descriptor heap, frame dumps and job dumps, and the table mirror.

use std::cell::RefCell;
use std::sync::OnceLock;

use smallvec::SmallVec;

use crate::sharded::Sharded;

static HIT: Sharded = Sharded::new();
static MISS: Sharded = Sharded::new();

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("roots.slice_same.hit".to_owned(), HIT.get()));
    out.push(("roots.slice_same.miss".to_owned(), MISS.get()));
}

thread_local! {
    /// What this thread last wrote: graphics, compute.
    static LAST: RefCell<[Last; 2]> = RefCell::new([Last::empty(), Last::empty()]);
}

/// The list and its recording.
pub(super) type Key = (usize, u64);

struct Last {
    key: Key,
    table: u64,
    words: SmallVec<[(u32, u64); 16]>,
    at: u32,
    /// `(slice index, lap)` as written.
    slice: (u32, u64),
}

impl Last {
    /// No list is at address 0.
    fn empty() -> Self {
        Self { key: (0, 0), table: 0, words: SmallVec::new(), at: 0, slice: (0, 0) }
    }

    /// The offset to keep, when `words` are what was written for `key` and the slot still holds it.
    fn find(&self, key: Key, table: u64, words: &[(u32, u64)], lap_of: impl Fn(u32) -> u64) -> Option<u32> {
        let eq = if cfg!(target_endian = "little")
            && self.words.len() == words.len()
            && words.len() >= 16
            && std::mem::size_of::<(u32, u64)>() == 16
            && std::mem::align_of::<(u32, u64)>() == 8
            && (victory_blood::root_args_v2::enabled()
                || victory_blood::roots_flush_v2::enabled())
        {
            let slot_off = std::mem::offset_of!((u32, u64), 0);
            let val_off = std::mem::offset_of!((u32, u64), 1);
            let slot_first = slot_off == 0 && val_off == 8;
            if slot_first || (val_off == 0 && slot_off == 8) {
                // SAFETY: layout of `(u32, u64)` is checked above (16 B, align 8, offsets (0,8) or
                // (8,0)), both slices have equal length `words.len()`, and Blood masks padding bytes.
                unsafe {
                    if victory_blood::root_args_v2::enabled() {
                        victory_blood::root_args_v2::pairs_eq_raw(
                            self.words.as_ptr().cast::<u64>(),
                            words.as_ptr().cast::<u64>(),
                            words.len(),
                            slot_first,
                        )
                    } else {
                        victory_blood::roots_flush_v2::pairs_eq_raw(
                            self.words.as_ptr().cast::<u64>(),
                            words.as_ptr().cast::<u64>(),
                            words.len(),
                            slot_first,
                        )
                    }
                }
            } else {
                self.words[..] == *words
            }
        } else {
            self.words[..] == *words
        };
        (self.key == key && self.table == table && eq && lap_of(self.slice.0) == self.slice.1)
            .then_some(self.at)
    }

    fn set(&mut self, key: Key, table: u64, words: &[(u32, u64)], at: u32, slice: (u32, u64)) {
        self.key = key;
        self.table = table;
        self.words.clear();
        self.words.extend_from_slice(words);
        self.at = at;
        self.slice = slice;
    }
}

fn switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SLICE_SAME").is_some_and(|v| v == "1");
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

/// Whether a flush may keep a slice.
#[inline]
pub(super) fn enabled() -> bool {
    switch()
        && victory_vulkan::pipeline::slice_reusable()
        && !victory_vulkan::desc_heap::asked_once()
        && !crate::frame_dump::active()
        && !crate::frame_dump::jobs::enabled()
        && !super::super::table_mirror::active()
}

fn table() -> u64 {
    victory_vulkan::sanitize::table_address().unwrap_or(0)
}

/// The offset of the slice that already holds `words` for this recording.
pub(super) fn find(w: usize, key: Key, words: &[(u32, u64)]) -> Option<u32> {
    let found = LAST.with_borrow(|last| {
        last[w].find(key, table(), words, |idx| victory_vulkan::slice_carry::lap_of(idx as usize))
    });
    match found {
        Some(_) => HIT.add(1),
        None => MISS.add(1),
    }
    found
}

/// `words` were written at ring offset `at` for this recording.
pub(super) fn wrote(w: usize, key: Key, words: &[(u32, u64)], at: u32) {
    let slice = super::carry::slice_at(at);
    LAST.with_borrow_mut(|last| last[w].set(key, table(), words, at, slice));
}

#[cfg(test)]
#[path = "slice_same_tests.rs"]
mod tests;
