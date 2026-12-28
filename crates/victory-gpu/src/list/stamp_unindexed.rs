//! The coarse index of title pages named by root-table slots left out of `stamp_index`
//! (split from `stamp_memo`).

use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Release, SeqCst},
};

/// 4 KiB pages of title address space modulo prime 65521 (`1024 * 64` bits) that a root-table
/// slot left out of `stamp_index` names: a retire over one makes every cached table stale.
pub(in crate::list) static UNINDEXED: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];
pub(super) const GRANULE: u32 = 12;
pub(super) const GRANULES: u64 = 65521;

/// Raw pointer to `UNINDEXED` (`1024` `u64`s) for read-only Blood SIMD checks.
#[inline]
pub(super) fn unindexed_bits_ptr() -> *const u64 {
    UNINDEXED.as_ptr().cast::<u64>()
}

/// Raw mutable pointer to `UNINDEXED` (`1024` `AtomicU64`s) for Blood `low_stamp::walk`.
#[inline]
pub(in crate::list) fn unindexed_bits_mut_ptr() -> *mut u64 {
    UNINDEXED.as_ptr().cast::<u64>().cast_mut()
}

pub(in crate::list) fn note_unindexed(target: u64) {
    let g = (target >> GRANULE) % GRANULES;
    let (word, bit) = (&UNINDEXED[(g >> 6) as usize], 1u64 << (g & 63));
    if word.load(Acquire) & bit == 0 {
        word.fetch_or(bit, SeqCst);
    }
}

/// Marks `target`, plus every 64 KiB tile spanned by `[target, target + byte_size)` when `dev`
/// lies in the `vram_tiles` sparse window so an interior tile demotion invalidates cached tables.
pub(in crate::list) fn note_unindexed_range(target: u64, byte_size: u32, dev: u64) {
    note_unindexed(target);
    if byte_size > 1 && crate::phys::vram_tiles::is_window_bda(dev) {
        let lo = target >> 16;
        let hi = (target.saturating_add(u64::from(byte_size) - 1) >> 16).min(lo.saturating_add(4095));
        for tile in (lo + 1)..=hi {
            note_unindexed(tile << 16);
        }
    }
}

fn any_unindexed_range(f: u64, l: u64) -> bool {
    let (w0, w1) = ((f >> 6) as usize, (l >> 6) as usize);
    let (lo, hi) = (!0u64 << (f & 63), !0u64 >> (63 - (l & 63)));
    if w0 == w1 {
        return UNINDEXED[w0].load(Acquire) & (lo & hi) != 0;
    }
    (UNINDEXED[w0].load(Acquire) & lo != 0)
        || UNINDEXED[w0 + 1..w1].iter().any(|w| w.load(Acquire) != 0)
        || (UNINDEXED[w1].load(Acquire) & hi != 0)
}

/// Whether a table slot left out of `stamp_index` may name an address in `start..end`; if so
/// every mark is cleared (the caller then makes every cached table stale, so each is stamped
/// again at its next bind and marks again). Cleared before the caller's bump: a stamp after the
/// clear keeps its mark, one before it belongs to a table the bump makes stale.
pub(in crate::list) fn take_unindexed(start: u64, end: u64) -> bool {
    if end <= start {
        return false;
    }
    let (first, last) = (start >> GRANULE, (end - 1) >> GRANULE);
    let any = if last - first >= GRANULES - 1 {
        UNINDEXED.iter().any(|w| w.load(Acquire) != 0)
    } else {
        let (f, l) = (first % GRANULES, last % GRANULES);
        if f <= l { any_unindexed_range(f, l) } else { any_unindexed_range(f, GRANULES - 1) || any_unindexed_range(0, l) }
    };
    if any {
        for w in &UNINDEXED {
            w.store(0, Release);
        }
    }
    any
}
