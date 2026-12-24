//! Direct-mapped L0 cache in front of the Blood SwissMap for `taint::walk_memo`.
//!
//! Keyed by table host address with exact word + kind-0 `entry_frees` validation.
//! `VICTORY_WALK_MEMO_OPT` (default on; `=0` = old L0 behavior: realloc on store, no Blood-hit backfill).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Number of direct-mapped L0 slots (heap-boxed lazily inside `Memo` to keep TLS tiny).
pub(super) const L0_SLOTS: usize = 256;

/// Test hook: 0 = env decides, 1 = on, 2 = off.
#[cfg(test)]
pub(in crate::taint) static OPT_FORCE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_WALK_MEMO_OPT` (default on; `=0` = old L0 behavior).
#[inline]
pub(super) fn opt_enabled() -> bool {
    #[cfg(test)]
    match OPT_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_WALK_MEMO_OPT").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

pub(super) struct L0Slot {
    pub(super) addr: u64,
    pub(super) words_len: u8,
    pub(super) frees_len: u8,
    pub(super) uav_len: u16,
    pub(super) tables_len: u16,
    pub(super) placed_len: u16,
    pub(super) uav_other: usize,
    pub(super) words: [[u32; 3]; 16],
    pub(super) frees: [(u32, u32); 16],
    pub(super) ranges: Vec<(u64, u64)>,
}

impl L0Slot {
    pub(super) fn empty() -> Self {
        Self {
            addr: 0,
            words_len: 0,
            frees_len: 0,
            uav_len: 0,
            tables_len: 0,
            placed_len: 0,
            uav_other: 0,
            words: [[0; 3]; 16],
            frees: [(0, 0); 16],
            ranges: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill(
        &mut self,
        addr: u64,
        words: &[[u32; 3]],
        uav: &[(u64, u64)],
        tables: &[(u64, u64)],
        placed: &[(u64, u64)],
        uav_other: usize,
        reuse: bool,
    ) {
        let (Ok(ul), Ok(tl), Ok(pl)) = (
            u16::try_from(uav.len()),
            u16::try_from(tables.len()),
            u16::try_from(placed.len()),
        ) else {
            return;
        };
        self.addr = addr;
        self.words_len = words.len() as u8;
        self.uav_len = ul;
        self.tables_len = tl;
        self.placed_len = pl;
        self.uav_other = uav_other;
        self.words[..words.len()].copy_from_slice(words);
        let total = uav.len() + tables.len() + placed.len();
        if reuse {
            self.ranges.clear();
            self.ranges.reserve(total);
        } else {
            self.ranges = Vec::with_capacity(total);
        }
        self.ranges.extend_from_slice(uav);
        self.ranges.extend_from_slice(tables);
        self.ranges.extend_from_slice(placed);
    }
}

#[inline]
pub(super) fn l0_idx(addr: u64) -> usize {
    ((addr >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
}
