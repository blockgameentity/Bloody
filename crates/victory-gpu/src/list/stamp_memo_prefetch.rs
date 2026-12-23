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

use std::sync::OnceLock;

use super::{MEMO, Memo, memoable, set};

/// Stage A runs this many slots ahead of the stamp, stage B half of it.
pub(in crate::list) const AHEAD: usize = 4;

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides the switch on this thread.
    pub(in crate::list) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether tables are scanned with prefetching (`VICTORY_STAMP_PREFETCH`, on; `=0` off).
#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::StampPrefetch) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_STAMP_PREFETCH").is_some_and(|v| v == "0"))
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
/// shared level's set when this thread has no entry.
#[inline]
pub(in crate::list) fn deps(words: [u32; 3]) {
    if !memoable(words) {
        return;
    }
    let key = [words[1], words[2]];
    let seen = if super::blood::enabled() {
        super::blood::lookup(key).map(|(_, e)| e.keys)
    } else {
        MEMO.with(|m| {
            let m = m.borrow();
            let t = m.as_ref()?;
            let e = t[set(words)].iter().find(|e| e.words == key)?;
            Some(e.keys)
        })
    };
    match seen {
        Some(keys) => {
            if words[2] >> 30 == 0 {
                crate::descriptor::prefetch_frees(words[1]);
            }
            for k in keys {
                if k != 0 {
                    crate::target::prefetch_dirty(k);
                    super::super::table_shared::prefetch_epoch(k);
                }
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
