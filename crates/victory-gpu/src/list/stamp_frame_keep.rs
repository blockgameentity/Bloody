//! The first stamp of a frame for a texture of a resource object, without the whole stamp
//! (`VICTORY_STAMP_FRAME_KEEP`, on by default since w370, `=0` = the whole stamp, runtime, no warm).
//!
//! The stamp memo holds a kind-0 texture record (a view of a resource object) for one frame: the next frame's first
//! stamp goes the whole way (`stamp_memo.miss_frame`: 5.98M in w359, ~950 a frame, 16 % of `table_stamp`). What that whole
//! stamp does once the texture is bound is small: it decodes the view, finds the same slot in the bind map, touches the
//! image and refreshes a mapped texture. The stamp itself cannot have changed:
//! - such a record has no device address (`target_host` is `None`), so no import, tile or shadow is in it;
//! - a resource's memory and description never change while it lives, and its release frees the table entry
//!   ([`crate::descriptor::entry_frees`]);
//! - its slot is dropped only with its image, which steps the key's retire count ([`super::table_shared::key_epoch`]);
//! - rewritten memory marks the key dirty; a dirty one goes the whole way, which takes the mark.
//!
//! So this keeps the answer of a whole stamp per thread, with no frame, and gives it again after asking those three and doing
//! what the bind does on its way out: the touch (which also says the image is still there), the mapped refresh, the
//! note that the slot was named. The answer then goes to the stamp memo through its own [`Fill`], as a whole stamp's
//! does, under all of its rules: the rest of the frame hits there, and other threads adopt it.
//!
//! Counters `stamp_frame_keep.{hit,absent,changed,no_image,learned}`. A hit also counts in `stamp_memo.whole_entry` and
//! `stamp_memo.fill` (they are `Fill`'s), not in the `t.stamp` timer.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use victory_core::ab::live::{self, Live};

use super::stamp::{Stamp, note_stamped, write_words};
use super::stamp_memo::Fill;

/// Entries a thread (direct-mapped, 40 bytes each).
const ENTRIES: usize = 1 << 13;

/// The texture part of a whole stamp: what [`learn`] keeps.
#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub(super) res: usize,
    /// The Set 1 (sampled) or Set 2 (storage) slot, not 0.
    pub(super) slot: u32,
    pub(super) storage: bool,
    /// [`epoch_before`] of `res`, asked before the slot was looked up.
    pub(super) epoch: u32,
}

#[derive(Clone, Copy)]
struct Entry {
    res: usize,
    /// The record's `i` and generation.
    words: [u32; 2],
    frees: u32,
    epoch: u32,
    /// What the stamp wrote at `+12` and `+24`.
    size: u32,
    word6: u32,
    slot: u32,
    storage: bool,
}

const EMPTY: Entry = Entry { res: 0, words: [0; 2], frees: 0, epoch: 0, size: 0, word6: 0, slot: 0, storage: false };

/// The state a stamp's answer is good for, read before the view is looked up.
#[derive(Clone, Copy)]
pub(super) struct Before {
    on: bool,
    frees: u32,
}

#[derive(Clone, Copy)]
enum C {
    Hit,
    Absent,
    Changed,
    NoImage,
    Learned,
}

const NAMES: [&str; 5] = ["hit", "absent", "changed", "no_image", "learned"];
static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

thread_local! {
    static KEPT: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
    static TALLY: [Cell<u32>; NAMES.len()] = const { [const { Cell::new(0) }; NAMES.len()] };
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests make no images: this stands for `target::touch`.
    pub(super) static TEST_TOUCH: Cell<Option<fn(usize) -> bool>> = const { Cell::new(None) };
    /// Tests: hits of this thread.
    pub(super) static TEST_HITS: Cell<u64> = const { Cell::new(0) };
}

/// Batches of 64 a thread: the counters are shared by every stamping thread.
#[inline]
fn count(c: C) {
    TALLY.with(|t| {
        let cell = &t[c as usize];
        let n = cell.get() + 1;
        if n >= 64 {
            cell.set(0);
            COUNTS[c as usize].fetch_add(u64::from(n), Relaxed);
        } else {
            cell.set(n);
        }
    });
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in NAMES.iter().zip(&COUNTS) {
        out.push((format!("stamp_frame_keep.{n}"), v.load(Relaxed)));
    }
}

#[cold]
fn init(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_FRAME_KEEP").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    if let Some(on) = live::get(Live::StampFrameKeep) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(&ON),
    }
}

#[inline]
fn index(words: [u32; 2]) -> usize {
    let h = (u64::from(words[0]) | u64::from(words[1]) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 40) as usize & (ENTRIES - 1)
}

#[inline]
fn touch(key: usize) -> bool {
    #[cfg(test)]
    if let Some(answer) = TEST_TOUCH.with(Cell::get) {
        return answer(key);
    }
    crate::target::touch(key)
}

/// Whether nothing the kept answer rests on has changed.
#[inline]
fn current(e: &Entry) -> bool {
    crate::descriptor::entry_frees(e.words[0]) == e.frees
        && super::table_shared::key_epoch(e.res) == e.epoch
        && !crate::target::is_dirty(e.res)
}

/// The stamp of kind-0 record `words` into `slot_addr` from an earlier whole stamp of this thread, whatever its frame.
/// `None`: not known or no longer sure; nothing was written, the caller stamps the whole way.
#[inline]
pub(super) fn stamp(slot_addr: u64, words: [u32; 3]) -> Option<Stamp> {
    if words[2] >> 30 != 0 || !enabled() {
        return None;
    }
    stamp_kept(slot_addr, words)
}

fn stamp_kept(slot_addr: u64, words: [u32; 3]) -> Option<Stamp> {
    let key = [words[1], words[2]];
    let found = KEPT.with_borrow(|k| k.get(index(key)).copied()).filter(|e| e.res != 0 && e.words == key);
    let Some(e) = found else {
        count(C::Absent);
        return None;
    };
    if !current(&e) {
        count(C::Changed);
        return None;
    }
    // From here as a whole stamp: the generations its answer is checked against are read before the image is asked for.
    let mut memo = Fill::begin(words);
    if !touch(e.res) {
        count(C::NoImage);
        return None;
    }
    // The image touched is the kept one's: none was retired, no entry freed up to here (an address used again by another
    // resource has both counts moved before its own image can exist).
    if !current(&e) {
        count(C::Changed);
        return None;
    }
    super::table_shared::note_texture(e.res, true);
    if e.storage {
        memo.storage_texture(e.res, e.slot);
    } else {
        // As `bind_sampled_texture`: what the CPU wrote since goes into the same image.
        if let Some(recorder) = crate::record::shared() {
            crate::target::refresh_mapped(recorder.device(), e.res);
        }
        victory_vulkan::stats::slot_named(e.slot);
        memo.resource_texture(e.res, e.slot);
    }
    super::stamp_cbv::invalidate_scan_keys();
    let since = super::stamp_index::epoch();
    memo.buffer(None, e.size, 0);
    // The title may have rewritten the slot meanwhile (as the whole stamp checks).
    if crate::descriptor::record_at(slot_addr) != Some(words) {
        return Some(Stamp::Nothing);
    }
    if !write_words(slot_addr, 0, e.size, e.word6) {
        super::stamp::REFUSED_UNSEALED.fetch_add(1, Relaxed);
        return Some(Stamp::Nothing);
    }
    memo.keep(e.word6, e.word6, None);
    note_stamped(slot_addr, 0, e.size, None, since);
    count(C::Hit);
    #[cfg(test)]
    TEST_HITS.with(|h| h.set(h.get() + 1));
    Some(Stamp::Done)
}

/// Before a whole stamp looks its view up.
#[inline]
pub(super) fn before(words: [u32; 3]) -> Before {
    let on = words[2] >> 30 == 0 && enabled();
    Before {
        on,
        frees: if on { crate::descriptor::entry_frees(words[1]) } else { 0 },
    }
}

/// The retire count of texture `res`, for [`Bound::epoch`]. Before the slot is looked up: a retire drops the slot and then
/// steps the count, so a slot found after this read is of this count or of a later one, which no later look accepts.
/// (Read afterwards, the new count could be kept beside the old slot; comparing `keys_generation` does not show
/// it, as `bump_key` steps that last.)
#[inline]
pub(super) fn epoch_before(res: usize) -> u32 {
    super::table_shared::key_epoch(res)
}

/// A whole stamp bound `b` and wrote `size` and `word6` with no device address: kept.
pub(super) fn learn(before: Before, words: [u32; 3], b: Bound, size: u32, word6: u32) {
    if !before.on || b.slot == 0 || b.res == 0 {
        return;
    }
    let key = [words[1], words[2]];
    let e = Entry { res: b.res, words: key, frees: before.frees, epoch: b.epoch, size, word6, slot: b.slot, storage: b.storage };
    KEPT.with_borrow_mut(|k| {
        if k.is_empty() {
            k.resize(ENTRIES, EMPTY);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(fields));
        }
        k[index(key)] = e;
    });
    count(C::Learned);
}

#[cfg(test)]
pub(super) fn clear() {
    KEPT.with_borrow_mut(Vec::clear);
}

#[cfg(test)]
#[path = "stamp_frame_keep_tests.rs"]
mod tests;
#[cfg(all(test, target_os = "linux"))]
#[path = "stamp_frame_keep_bench.rs"]
mod bench;
