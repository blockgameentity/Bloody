//! What a memo hit may skip: the frame refresh of a texture record, the heap scan's use of the memo, and
//! the residency touch (split from `stamp_memo`).

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use super::Memo;
#[cfg(test)]
use super::{TEST_HEAP, TEST_REFRESH, TEST_TOUCH, TOUCHED};

/// Whether the first stamp of a frame may be answered by touching the texture's image, as
/// `table_shared` does for a cached table, instead of going the whole way
/// (`VICTORY_STAMP_MEMO_REFRESH`, on; `=0` = the whole stamp). The owner's image must still exist;
/// a texture the CPU may rewrite in place (`volatile`, kind 0 included) and one with a remake
/// pending are the whole stamp's.
pub(super) fn refresh_frame(m: &Memo) -> bool {
    refresh_keys(m.volatile, m.keys)
}

#[cold]
fn init_refresh(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_MEMO_REFRESH").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// [`refresh_frame`] for a record whose texture keys are known (the memo entry, or a slot witness of an earlier frame):
/// whether touching the texture answers the first stamp of the frame.
pub(in crate::list) fn refresh_keys(volatile: bool, keys: [usize; 2]) -> bool {
    #[cfg(test)]
    if TEST_REFRESH.with(Cell::get) == Some(false) {
        return false;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    let on = match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_refresh(&ON),
    };
    if !on {
        return false;
    }
    if volatile || keys.iter().any(|&k| k != 0 && crate::target::is_remake_pending(k)) {
        return false;
    }
    let owner = if keys[1] != 0 { keys[1] } else { keys[0] };
    if keys[1] != 0 {
        touch(keys[0]);
    }
    touch(owner)
}

#[cold]
fn init_heap(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_MEMO_HEAP").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether the heap scan's stamps (`stamp_heap`) may be answered from the memo too (`VICTORY_STAMP_MEMO_HEAP=1`, off).
/// A heap slot a copy of an earlier record, or stamped again after a retire, then skips the whole stamp.
#[inline]
pub(in crate::list) fn heap_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HEAP.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_heap(&ON),
    }
}

/// `target::touch`; tests answer for it (no image is made there): `Some(answer)`, touches counted.
pub(super) fn touch(key: usize) -> bool {
    #[cfg(test)]
    if let Some(answer) = TEST_TOUCH.with(Cell::get) {
        TOUCHED.with(|t| t.set(t.get() + 1));
        return answer;
    }
    crate::target::touch(key)
}

/// What a slot witness (`stamp_witness`) keeps of a record's memo entry.
pub(in crate::list) struct Peek {
    pub(in crate::list) keys: [usize; 2],
    pub(in crate::list) epochs: [u32; 2],
    pub(in crate::list) volatile: bool,
    pub(in crate::list) frees: u32,
    pub(in crate::list) dev: u64,
    pub(in crate::list) size: u32,
    pub(in crate::list) word6: u32,
}

/// Why [`peek`] made no [`Peek`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::list) enum NoPeek {
    /// Not a record the memo holds (a run-stamped view, an entry the thread's memo evicted or never saw).
    NoMemo,
    /// The memo has it, but not in a state a later copy may rely on (why: [`Stale`]).
    Stale(Stale),
}

/// What made a memo entry unusable for a slot witness (w219: `refused_stale` 5.47M of 25.06M refusals).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::list) enum Stale {
    /// The entry is of another frame (a texture record: the first stamp of a frame touches the texture).
    Frame,
    /// The device address is not a fixed one (`gens == u64::MAX`: a tile-window or uncovered address, asked again on
    /// every hit or proved under the tile map's generation only, `stamp_memo_address`).
    Unfixed,
    /// A fixed address asked at an older generation (a mirror or import retired or moved since).
    World,
    /// A texture key was retired, a table entry freed, or the buffer is missing.
    Other,
}

/// This thread's memo entry of record `words`, if it is one a later copy of the stamped slot may be left alone for:
/// made or found in `frame`, its device address a fixed one asked at generation `world`, no buffer missing, the
/// table entry of a kind-0 record not freed since. No state changes.
pub(in crate::list) fn peek(words: [u32; 3], frame: u64, world: u64) -> Result<Peek, NoPeek> {
    if !super::memoable(words) {
        return Err(NoPeek::NoMemo);
    }
    if super::blood::enabled() {
        return super::blood::peek_raw(words, frame, world);
    }
    let key = [words[1], words[2]];
    let s = super::set(words);
    let m = super::MEMO
        .with(|t| t.borrow().as_ref().and_then(|t| t[s].iter().find(|m| m.words == key).copied()))
        .ok_or(NoPeek::NoMemo)?;
    // (A record with no texture key has no frame rule: the memo's hit checks none.)
    if m.keys[0] != 0 && m.frame != frame {
        return Err(NoPeek::Stale(Stale::Frame));
    }
    if m.target >= 0x10000 && m.gens != world {
        return Err(NoPeek::Stale(if m.gens == u64::MAX { Stale::Unfixed } else { Stale::World }));
    }
    if m.keys.iter().zip(m.epochs).any(|(&k, e)| k != 0 && super::super::table_shared::key_epoch(k) != e) {
        return Err(NoPeek::Stale(Stale::Other));
    }
    if words[2] >> 30 == 0 && crate::descriptor::entry_frees(words[1]) != m.frees {
        return Err(NoPeek::Stale(Stale::Other));
    }
    let dev = if m.target < 0x10000 { 0 } else { m.dev };
    if super::super::stamp::missing_buffer(m.target, dev, m.size, m.tex) {
        return Err(NoPeek::Stale(Stale::Other));
    }
    Ok(Peek { keys: m.keys, epochs: m.epochs, volatile: m.volatile, frees: m.frees, dev, size: m.size, word6: m.word6 })
}

#[cold]
fn init_l1_mask(slot: &AtomicUsize) -> usize {
    let log2 = std::env::var("VICTORY_STAMP_MEMO_L1_LOG2")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(13, |n| n.clamp(6, 18));
    let mask = (1usize << log2) - 1;
    slot.store(mask, Ordering::Relaxed);
    mask
}

/// The mask of a thread's memo set index: the table has `mask + 1` sets of two (`VICTORY_STAMP_MEMO_L1_LOG2`, default 13 =
/// 8192 sets, 16k records, 2 MiB a thread). w123: `miss_absent` 2.47M of 26M lookups against a shared level of 131k records
/// (`VICTORY_STAMP_MEMO_SHARED_LOG2`): a world frame names more records than a thread's table holds, so a record meets the
/// next one's eviction before its own next copy. Each step up doubles the memory of every thread that stamps.
#[inline]
pub(super) fn l1_mask() -> usize {
    static MASK: AtomicUsize = AtomicUsize::new(0);
    let m = MASK.load(Ordering::Relaxed);
    if m != 0 {
        return m;
    }
    init_l1_mask(&MASK)
}
