//! Software prefetch for a root table's slots (`VICTORY_STAMP_PREFETCH`, on; `=0` = none).
//!
//! w103 (side 4): five Subrender job threads spent 27 ms/frame each in `table_stamp` (130 ms/frame summed, 5.4k
//! tables a frame), 17.7M memo hits in 28 s = 1.5 us a hit, where `bench_table_frames` says 75-110 ns. Every
//! other timer of the same run is 3-15x its bench too (a whole stamp of a committed buffer view: 0.56 us in the
//! bench, p50 2 us and mean 5.5 us live), on a machine at load 45: the records of a world frame are cold. A hit
//! is a chain of dependent loads from different arrays (the memo set, the entry's free count, the dirty filter
//! and the retire count of each texture key, then the shared level when the thread has never met the record),
//! each a miss to L3 or memory; the CPU cannot run ahead because the next load's address comes from the last.
//!
//! The slots of one table are independent, though, and their words are in the table already. So the scan runs two
//! stages ahead of its stamp: stage A pulls the memo set of the slot `A` ahead, stage B (slot `B` ahead, whose set
//! has arrived by then) looks at the entry and pulls what its hit will read, or the shared set when the thread has
//! no entry. A prefetch is a hint (no fault, no state change): the stamp is the same bytes as without it.
//!
//! The thread's own table of entries is indexed by [`super::set`]; an entry is `repr(C, align(64))`, two lines
//! (the checks, then the stamp words), a set four.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};

use super::{EMPTY, MEMO, Memo, memoable, set};

/// Stage A runs this many slots ahead of the stamp, stage B half of it.
pub(in crate::list) const AHEAD: usize = 4;

const HANDOFF_LEN: usize = 8;
const HANDOFF_MASK: usize = HANDOFF_LEN - 1;
const IS_BLOOD: u32 = 1 << 31;

#[inline(always)]
pub(super) const fn pack_key(key: [u32; 2]) -> u64 {
    (key[0] as u64) | ((key[1] as u64) << 32)
}

#[derive(Clone, Copy)]
struct HandoffMeta {
    /// Rust path: set index (`< 2^31`). Blood path: `IS_BLOOD`.
    set_or_flag: u32,
    /// Rust path: way (`0` or `1`). Blood path: `BloodStampMemo` slot index.
    way: u32,
}

/// Compact 8-slot SoA ring carrying `(key, location, memo)` from Stage B
/// `prefetch::deps(words)` to `stamp_memo::hit(words)`.
///
/// Checking `HANDOFF_VALID == 0` takes one TLS byte load; scanning `keys`
/// touches a single 64-byte cache line. Entries are consumed by `take_handoff`
/// and invalidated/cleared on every `put`/`update_*`/`clear` so stale data
/// can never survive an intervening mutation.
struct PrefetchHandoff {
    cursor: u8,
    keys: [u64; HANDOFF_LEN],
    meta: [HandoffMeta; HANDOFF_LEN],
    memos: [Memo; HANDOFF_LEN],
}

impl PrefetchHandoff {
    const fn new() -> Self {
        Self {
            cursor: 0,
            keys: [0; HANDOFF_LEN],
            meta: [HandoffMeta { set_or_flag: 0, way: 0 }; HANDOFF_LEN],
            memos: [EMPTY; HANDOFF_LEN],
        }
    }
}

thread_local! {
    static HANDOFF_VALID: Cell<u8> = const { Cell::new(0) };
    static HANDOFF: RefCell<PrefetchHandoff> = const { RefCell::new(PrefetchHandoff::new()) };
}

#[inline]
fn push_handoff(packed: u64, set_idx: usize, way: usize, is_blood: bool, memo: Memo) {
    debug_assert!(is_blood || set_idx < (IS_BLOOD as usize));
    let set_or_flag = if is_blood { IS_BLOOD } else { set_idx as u32 };
    let meta = HandoffMeta { set_or_flag, way: way as u32 };
    HANDOFF.with(|cell| {
        let mut h = cell.borrow_mut();
        let mut valid = HANDOFF_VALID.with(Cell::get);
        let mut rem = valid;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            if h.keys[i] == packed {
                h.meta[i] = meta;
                h.memos[i] = memo;
                return;
            }
            rem &= rem - 1;
        }
        let slot = (h.cursor as usize) & HANDOFF_MASK;
        h.cursor = h.cursor.wrapping_add(1);
        h.keys[slot] = packed;
        h.meta[slot] = meta;
        h.memos[slot] = memo;
        valid |= 1u8 << slot;
        HANDOFF_VALID.with(|v| v.set(valid));
    });
}

/// Consumes a prefetched entry matching `(key, use_blood)` if present.
#[inline]
pub(super) fn take_handoff(key: [u32; 2], use_blood: bool) -> Option<(usize, usize, Memo)> {
    let valid = HANDOFF_VALID.with(Cell::get);
    if valid == 0 {
        return None;
    }
    let packed = pack_key(key);
    HANDOFF.with(|cell| {
        let h = cell.borrow();
        let mut rem = valid;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            if h.keys[i] == packed {
                let meta = h.meta[i];
                let entry_blood = (meta.set_or_flag & IS_BLOOD) != 0;
                if entry_blood == use_blood {
                    HANDOFF_VALID.with(|v| v.set(valid & !(1u8 << i)));
                    let set_idx = if entry_blood { 0 } else { meta.set_or_flag as usize };
                    return Some((set_idx, meta.way as usize, h.memos[i]));
                }
            }
            rem &= rem - 1;
        }
        None
    })
}

/// Removes any prefetched entry for `packed` after an insert or in-place update.
#[inline]
pub(super) fn invalidate_handoff_key(packed: u64) {
    invalidate_matching(|h, i| h.keys[i] == packed);
}

/// Both ways may move. Blood stores IS_BLOOD instead of a set number.
#[inline]
pub(super) fn invalidate_rust_set(s: usize) {
    debug_assert!(s < IS_BLOOD as usize);
    invalidate_matching(|h, i| h.meta[i].set_or_flag == s as u32);
}

#[inline]
fn invalidate_matching(matches: impl Fn(&PrefetchHandoff, usize) -> bool) {
    let valid = HANDOFF_VALID.with(Cell::get);
    if valid == 0 {
        return;
    }
    HANDOFF.with(|cell| {
        let h = cell.borrow();
        let mut next = valid;
        let mut rem = valid;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            if matches(&h, i) {
                next &= !(1u8 << i);
            }
            rem &= rem - 1;
        }
        if next != valid {
            HANDOFF_VALID.with(|v| v.set(next));
        }
    });
}

/// Clears all prefetched handoff entries (memo clear, grow, or reset).
#[inline]
pub(super) fn clear_handoff() {
    if HANDOFF_VALID.with(Cell::get) != 0 {
        HANDOFF_VALID.with(|v| v.set(0));
        HANDOFF.with(|cell| {
            cell.borrow_mut().cursor = 0;
        });
    }
}

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides the switch on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether tables are scanned with prefetching (`VICTORY_STAMP_PREFETCH`, on; `=0` off).
#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::StampPrefetch) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_PREFETCH").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// A prefetch of the line holding `p` into every cache level (a hint: any address is fine).
#[inline(always)]
pub(crate) fn line<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    #[allow(unused_unsafe)]
    // SAFETY: a prefetch never faults and changes no state, whatever the address.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast::<i8>());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// Stage A: the set of this thread's memo that holds the record `words` (its tag line, its check line and the
/// other way's tag line).
#[inline]
pub(in crate::list) fn sets(words: [u32; 3]) {
    if !memoable(words) {
        return;
    }
    if super::blood::enabled() {
        super::blood::prefetch_key([words[1], words[2]]);
        return;
    }
    let s = set(words);
    MEMO.with(|m| {
        if let Some(t) = m.borrow().as_ref() {
            let p = std::ptr::from_ref(&t[s]).cast::<u8>();
            line(p);
            line(p.wrapping_add(64));
            line(p.wrapping_add(size_of::<Memo>()));
        }
    });
}

/// Stage B: what the hit of record `words` reads next (the entry says which keys and entry it asks), or the
/// shared level's set when this thread has no entry. Also hands the found entry to `stamp_memo::hit` so the
/// stamp skips a second hash/L0/FFI lookup.
#[inline]
pub(in crate::list) fn deps(words: [u32; 3]) {
    if !memoable(words) {
        return;
    }
    let key = [words[1], words[2]];
    let packed = pack_key(key);
    let seen = if super::blood::enabled() {
        super::blood::lookup(key).map(|(slot, e)| {
            let keys = e.keys;
            push_handoff(packed, 0, slot, true, e);
            keys
        })
    } else {
        let s = set(words);
        MEMO.with(|m| {
            let m = m.borrow();
            let t = m.as_ref()?;
            let (way, e) = t[s].iter().enumerate().find(|(_, e)| e.words == key)?;
            let keys = e.keys;
            push_handoff(packed, s, way, false, *e);
            Some(keys)
        })
    };
    match seen {
        Some(keys) => {
            if words[2] >> 30 == 0 {
                crate::descriptor::prefetch_frees(words[1]);
            }
            if keys[0] != 0 {
                crate::target::prefetch_dirty(keys[0]);
                super::super::table_shared::prefetch_epoch(keys[0]);
            }
            if keys[1] != 0 {
                crate::target::prefetch_dirty(keys[1]);
                super::super::table_shared::prefetch_epoch(keys[1]);
            }
        }
        None => {
            if super::shared::enabled() {
                super::shared::prefetch(key);
            }
        }
    }
}

/// The shared words every hit of the table reads (the import generations, the retire epoch, the frame, the retired
/// texture keys): read together, once, as independent loads the CPU overlaps, so the first slot does not wait for
/// them one after the other.
#[inline]
pub(in crate::list) fn globals() {
    let g = super::gens_now()
        ^ super::super::stamp_index::epoch()
        ^ crate::frame::current()
        ^ super::super::table_shared::keys_generation();
    std::hint::black_box(g);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_memo(w1: u32, w2: u32, word6: u32) -> Memo {
        Memo { words: [w1, w2], word6, size: 64, dev: 0x1000, has_target: true, ..EMPTY }
    }

    #[test]
    fn rust_insert_invalidates_both_ways_only_in_the_changed_set() {
        let _serial = crate::test_serial::lock();
        super::super::blood::TEST_ON.with(|t| t.set(Some(false)));
        super::super::clear();
        for (key, set, way, blood) in [(1, 0, 0, false), (2, 0, 1, false), (3, 1, 0, false), (4, 0, 0, true)] {
            let m = sample_memo(key, 1, 7);
            push_handoff(pack_key(m.words), set, way, blood, m);
        }
        super::super::l1_put(0, sample_memo(5, 1, 7));
        assert!(take_handoff([1, 1], false).is_none());
        assert!(take_handoff([2, 1], false).is_none());
        assert!(take_handoff([3, 1], false).is_some());
        assert!(take_handoff([4, 1], true).is_some());
        super::super::blood::TEST_ON.with(|t| t.set(None));
        super::super::clear();
    }

    #[test]
    fn handoff_round_trip_and_invalidation_on_rust_and_blood_paths() {
        let _serial = crate::test_serial::lock();
        super::super::clear();

        for use_blood in [false, true] {
            super::super::blood::TEST_ON.with(|t| t.set(Some(use_blood)));
            super::super::clear();

            let words = [0x4549_5676, 42, (1u32 << 30) | 7];
            let key = [words[1], words[2]];
            let s = set(words);

            // Seed v1, prefetch via deps, then verify take_handoff returns v1 once.
            super::super::l1_put(s, sample_memo(key[0], key[1], 111));
            deps(words);
            let (_, _, got) = take_handoff(key, use_blood).expect("handoff hit");
            assert_eq!(got.word6, 111);
            assert!(take_handoff(key, use_blood).is_none(), "single-use consumption");

            // Backend mismatch must never return an entry from the other backend.
            deps(words);
            assert!(take_handoff(key, !use_blood).is_none());
            assert!(take_handoff(key, use_blood).is_some());

            // Intervening insert/put between deps and hit must invalidate stale handoff.
            deps(words);
            super::super::l1_put(s, sample_memo(key[0], key[1], 222));
            assert!(take_handoff(key, use_blood).is_none(), "put invalidates stale handoff");

            // Intervening clear between deps and hit must invalidate stale handoff.
            deps(words);
            super::super::clear();
            assert!(take_handoff(key, use_blood).is_none(), "clear invalidates stale handoff");

            // Blood in-place updates must also invalidate stale handoff.
            if use_blood {
                super::super::l1_put(s, sample_memo(key[0], key[1], 333));
                deps(words);
                let (slot, _) = super::super::blood::lookup(key).unwrap();
                super::super::blood::update_frame(slot, key, 99);
                assert!(take_handoff(key, true).is_none(), "update_frame invalidates handoff");

                deps(words);
                super::super::blood::update_at(slot, &sample_memo(key[0], key[1], 444));
                assert!(take_handoff(key, true).is_none(), "update_at invalidates handoff");

                deps(words);
                super::super::blood::update_tile(slot, key, super::super::address::Tile::for_test());
                assert!(take_handoff(key, true).is_none(), "update_tile invalidates handoff");
            }
        }
        super::super::blood::TEST_ON.with(|t| t.set(None));
        super::super::clear();
    }
}
