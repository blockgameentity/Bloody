//! Per-thread compact hot/cold 16-way AVX2 SwissMap stamp memo backed by
//! `blood/kernels/stamp_memo.blood`.

pub const VIEW_TAG: u32 = 0x4549_5676;
pub const FREES_LEN: usize = 1 << 18;
pub const EPOCH_LEN: usize = 1 << 16;
pub const DIRTY_WORDS: usize = 1 << 14;
pub const UNINDEXED_WORDS: usize = 1024;

pub const FLAG_HAS_TARGET: u32 = 1;
pub const FLAG_VOLATILE: u32 = 2;
pub const FLAG_HAS_KEYS: u32 = 4;
pub const FLAG_HAS_TILE: u32 = 8;
pub const FLAG_TEX_NZ: u32 = 16;
pub const FLAG_HAS_OWNER: u32 = 32;
pub const FLAG_HAS_KEY1: u32 = 64;
pub const FLAG_KIND0: u32 = 128;

pub const CFG_DIRTY_ANY: u32 = 1;
pub const CFG_DIRTY_FILTER: u32 = 2;
pub const CFG_KIND0_ON: u32 = 4;
pub const CFG_LIVE_VULKAN: u32 = 8;
pub const CFG_RECORDING: u32 = 16;
pub const CFG_TABLE_ALIGNED: u32 = 32;
pub const CFG_TRACK_UNINDEXED: u32 = 64;
pub const CFG_TRANS_ON: u32 = 128;
pub const CFG_TITLE_FAST: u32 = 256;

const CTRL_EMPTY: u8 = 0xff;

/// 64-byte single-cache-line hot validation and stamp record.
/// Layout shared with `kernels::StampHot` in `blood/kernels/stamp_memo.blood`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct StampHot {
    pub key: u64,
    pub dev: u64,
    pub target: u64,
    pub gens: u64,
    pub frame: u64,
    pub size: u32,
    pub word6: u32,
    pub frees: u32,
    pub flags: u32,
    pub epoch0: u32,
    pub epoch1: u32,
}

/// 48-byte cold fields touched only for texture hits, refills, or slow paths.
/// Layout shared with `kernels::StampCold` in `blood/kernels/stamp_memo.blood`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct StampCold {
    pub key0: u64,
    pub key1: u64,
    pub owner_note: u64,
    pub tile_gen: u64,
    pub tile_mirrors: u64,
    pub full: u32,
    pub tex: u32,
}

/// Parameters for [`BloodStampMemo::scan_batch`].
/// Layout shared with `kernels::ScanParams` in `blood/kernels/stamp_memo.blood`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ScanParams {
    pub cur_gens: u64,
    pub cur_frame: u64,
    pub win_base: u64,
    pub win_size: u64,
    pub table_addr: u64,
    pub heap_start: u64,
    pub heap_end: u64,
    pub heap_stride: u64,
    pub cfg_flags: u32,
    pub pad: u32,
    /// Even tile publication and mirror generation, checked again by the caller.
    pub tile_gen: u64,
    pub tile_mirrors: u64,
}

/// Validated texture dependency emitted by [`BloodStampMemo::scan_batch_record`].
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RecordedTex {
    pub key: u64,
    pub epoch: u32,
    pub volatile: u32,
}

/// Action bits packed in the high bits of `out_renew_ptr` entries returned by
/// [`BloodStampMemo::scan_batch_record_fast_raw`].
pub const RENEW_SLOT_MASK: u32 = (1 << 28) - 1;
pub const RENEW_GENS: u32 = 1 << 28;
pub const RENEW_FRAME_SHARED: u32 = 1 << 29;
pub const RENEW_TILE: u32 = 1 << 30;
pub const RENEW_FRAME_REFRESH: u32 = 1 << 31;

/// Outcome of an inline frame-renewal check inside [`BloodStampMemo::scan_batch_record_fast_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRenewal {
    /// Cannot renew inline; fall back to the per-slot slow path.
    None,
    /// Texture residency touch succeeded; caller should update `hot[slot].frame` and publish shared.
    Refresh,
    /// Another thread already stamped an identical record this frame; caller updates `hot[slot].frame`.
    Shared,
}

/// Summary returned by [`BloodStampMemo::scan_batch`] and [`BloodStampMemo::scan_batch_record`].
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ScanStats {
    pub scanned_len: usize,
    pub slow_count: usize,
    pub hits: u64,
    pub kind0_hits: u64,
    pub zeros: u64,
    pub stopped_foreign: bool,
    pub tex_count: usize,
    pub renew_count: usize,
    pub tile_revalidated: u64,
    pub retire_scoped: u64,
    pub frame_refreshed: u64,
    pub frame_shared: u64,
}

/// Compact single-pointer argument + output block for `victory_blood_stamp_scan_record_compact`.
/// Passed as 1 pointer (`%rdi`, zero stack spills). Layout shared with `kernels::RecordScanArgs`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RecordScanArgs {
    pub ctrl_ptr: u64,
    pub hot_ptr: u64,
    pub cold_ptr: u64,
    pub frees_ptr: u64,
    pub key_epochs_ptr: u64,
    pub dirty_bits_ptr: u64,
    pub unindexed_bits_ptr: u64,
    pub trans_bits_ptr: u64,
    pub table_words_ptr: u64,
    pub out_slow_ptr: u64,
    pub out_tex_ptr: u64,
    pub mask: u64,
    pub n_slots: u64,
    pub out_tex_cap: u64,
    pub cur_gens: u64,
    pub cur_frame: u64,
    pub win_base: u64,
    pub win_size: u64,
    pub table_addr: u64,
    pub heap_start: u64,
    pub heap_end: u64,
    pub heap_stride: u64,
    pub tile_gen: u64,
    pub tile_mirrors: u64,
    pub trans_bits_len: u64,
    pub cfg_flags: u32,
    pub pad: u32,
    pub out_scanned_len: u64,
    pub out_slow_count: u64,
    pub out_hits: u64,
    pub out_kind0_hits: u64,
    pub out_zeros: u64,
    pub out_stopped_foreign: u64,
    pub out_tex_count: u64,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<StampHot>() == 64);
    assert!(offset_of!(StampHot, key) == 0);
    assert!(offset_of!(StampHot, dev) == 8);
    assert!(offset_of!(StampHot, target) == 16);
    assert!(offset_of!(StampHot, gens) == 24);
    assert!(offset_of!(StampHot, frame) == 32);
    assert!(offset_of!(StampHot, size) == 40);
    assert!(offset_of!(StampHot, word6) == 44);
    assert!(offset_of!(StampHot, frees) == 48);
    assert!(offset_of!(StampHot, flags) == 52);
    assert!(offset_of!(StampHot, epoch0) == 56);
    assert!(offset_of!(StampHot, epoch1) == 60);

    assert!(size_of::<StampCold>() == 48);
    assert!(offset_of!(StampCold, key0) == 0);
    assert!(offset_of!(StampCold, key1) == 8);
    assert!(offset_of!(StampCold, owner_note) == 16);
    assert!(offset_of!(StampCold, tile_gen) == 24);
    assert!(offset_of!(StampCold, tile_mirrors) == 32);
    assert!(offset_of!(StampCold, full) == 40);
    assert!(offset_of!(StampCold, tex) == 44);

    assert!(size_of::<RecordedTex>() == 16);
    assert!(size_of::<ScanParams>() == 88);
    assert!(size_of::<RecordScanArgs>() == 264);
    assert!(offset_of!(RecordScanArgs, mask) == 88);
    assert!(offset_of!(RecordScanArgs, cfg_flags) == 200);
    assert!(offset_of!(RecordScanArgs, out_scanned_len) == 208);
};

unsafe extern "C" {
    fn victory_blood_stamp_memo_put(
        ctrl: *mut u8,
        ctrl_len: usize,
        hot: *mut StampHot,
        hot_len: usize,
        cold: *mut StampCold,
        cold_len: usize,
        mask: u64,
        hot_entry: *const StampHot,
        cold_entry: *const StampCold,
    ) -> u32;

    fn victory_blood_stamp_memo_find(
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        mask: u64,
        key: u64,
    ) -> u32;

    #[cfg(test)]
    fn victory_blood_stamp_memo_lookup(
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
        mask: u64,
        key: u64,
        out_hot: *mut StampHot,
        out_hot_len: usize,
        out_cold: *mut StampCold,
        out_cold_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_stamp_memo_rehash(
        old_ctrl: *const u8,
        old_ctrl_len: usize,
        old_hot: *const StampHot,
        old_hot_len: usize,
        old_cold: *const StampCold,
        old_cold_len: usize,
        old_cap: u64,
        new_ctrl: *mut u8,
        new_ctrl_len: usize,
        new_hot: *mut StampHot,
        new_hot_len: usize,
        new_cold: *mut StampCold,
        new_cold_len: usize,
        new_mask: u64,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_stamp_scan_batch(
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
        mask: u64,
        frees: *const u32,
        frees_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
        dirty_bits: *const u64,
        dirty_bits_len: usize,
        unindexed_bits: *const u64,
        unindexed_bits_len: usize,
        trans_bits: *const u64,
        trans_bits_len: usize,
        table_words: *const u32,
        table_words_len: usize,
        params: *const ScanParams,
        out_slow: *mut u32,
        out_slow_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_stamp_scan_record_batch(
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
        mask: u64,
        frees: *const u32,
        frees_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
        dirty_bits: *const u64,
        dirty_bits_len: usize,
        unindexed_bits: *const u64,
        unindexed_bits_len: usize,
        trans_bits: *const u64,
        trans_bits_len: usize,
        table_words: *const u32,
        table_words_len: usize,
        params: *const ScanParams,
        out_slow: *mut u32,
        out_slow_len: usize,
        out_tex: *mut RecordedTex,
        out_tex_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;

    fn victory_blood_stamp_scan_record_compact(args: *mut RecordScanArgs) -> u32;
}

/// Key for a descriptor record `[w0, w1, w2]`.
#[inline]
pub const fn record_key(w1: u32, w2: u32) -> u64 {
    (w1 as u64) | ((w2 as u64) << 32)
}

const L0_LEN: usize = 16;
const L0_MASK: usize = L0_LEN - 1;

#[derive(Clone, Copy, Default)]
struct L0Entry {
    key: u64,
    slot1: u32,
}

#[inline(always)]
fn l0_index(key: u64) -> usize {
    // Mix low and high words so sequential `w1` or distinct `w2` spread across all 16 slots.
    ((key ^ (key >> 32) ^ (key >> 16)) as usize) & L0_MASK
}

/// Per-thread compact hot/cold 16-way SwissMap owned by Rust, probed and updated by Blood AVX2.
pub struct BloodStampMemo {
    ctrl: Box<[u8]>,
    hot: Box<[StampHot]>,
    cold: Box<[StampCold]>,
    mask: u64,
    len: usize,
    max_cap: usize,
    /// Tiny 16-slot direct-mapped L0 cache (256 B) absorbing repeated lookups of the same
    /// key within one table scan (`prefetch::deps` -> `stamp_memo::hit` -> `stamp_witness::peek`).
    l0: [std::cell::Cell<L0Entry>; L0_LEN],
}

impl BloodStampMemo {
    /// Creates a new memo with initial capacity `1 << init_log2` (clamped to `5..=18`),
    /// growing dynamically up to `1 << max_log2` (clamped to `init_log2..=18`).
    pub fn new(init_log2: u32, max_log2: u32) -> Self {
        let init_log2 = init_log2.clamp(5, 18);
        let max_log2 = max_log2.clamp(init_log2, 18);
        let cap = 1usize << init_log2;
        Self {
            ctrl: vec![CTRL_EMPTY; cap + 16].into_boxed_slice(),
            hot: vec![StampHot::default(); cap].into_boxed_slice(),
            cold: vec![StampCold::default(); cap].into_boxed_slice(),
            mask: (cap - 1) as u64,
            len: 0,
            max_cap: 1usize << max_log2,
            l0: [const { std::cell::Cell::new(L0Entry { key: 0, slot1: 0 }) }; L0_LEN],
        }
    }

    #[inline(always)]
    fn clear_l0(&self) {
        for e in &self.l0 {
            e.set(L0Entry { key: 0, slot1: 0 });
        }
    }

    pub fn capacity(&self) -> usize {
        self.hot.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw slice references for sibling Blood kernels (e.g. [`crate::stamp_hot`]).
    #[inline]
    pub(crate) fn raw_parts(&self) -> (&[u8], &[StampHot], &[StampCold], u64) {
        (&self.ctrl, &self.hot, &self.cold, self.mask)
    }

    pub fn raw_parts_mut(
        &mut self,
    ) -> (*const u8, usize, *mut StampHot, usize, *mut StampCold, usize, u64) {
        (
            self.ctrl.as_ptr(),
            self.ctrl.len(),
            self.hot.as_mut_ptr(),
            self.hot.len(),
            self.cold.as_mut_ptr(),
            self.cold.len(),
            self.mask,
        )
    }

    /// Bytes allocated for `ctrl + hot + cold`.
    pub fn allocated_bytes(&self) -> usize {
        self.ctrl.len()
            + self.hot.len() * std::mem::size_of::<StampHot>()
            + self.cold.len() * std::mem::size_of::<StampCold>()
    }

    /// Bytes for the hot lookup structures (`ctrl + hot`).
    pub fn hot_bytes(&self) -> usize {
        self.ctrl.len() + self.hot.len() * std::mem::size_of::<StampHot>()
    }

    pub fn clear(&mut self) {
        self.ctrl.fill(CTRL_EMPTY);
        self.len = 0;
        self.clear_l0();
    }

    #[inline]
    fn ensure_room(&mut self) {
        let cap = self.hot.len();
        if self.len * 8 < cap * 7 {
            return;
        }
        if cap < self.max_cap {
            self.grow(cap * 2);
        } else {
            self.clear();
        }
    }

    #[cold]
    fn grow(&mut self, new_cap: usize) {
        let mut new_ctrl = vec![CTRL_EMPTY; new_cap + 16].into_boxed_slice();
        let mut new_hot = vec![StampHot::default(); new_cap].into_boxed_slice();
        let mut new_cold = vec![StampCold::default(); new_cap].into_boxed_slice();
        let new_mask = (new_cap - 1) as u64;
        // SAFETY: all slices have valid pointers and exact matching lengths.
        let ok = unsafe {
            victory_blood_stamp_memo_rehash(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.hot.as_ptr(),
                self.hot.len(),
                self.cold.as_ptr(),
                self.cold.len(),
                self.hot.len() as u64,
                new_ctrl.as_mut_ptr(),
                new_ctrl.len(),
                new_hot.as_mut_ptr(),
                new_hot.len(),
                new_cold.as_mut_ptr(),
                new_cold.len(),
                new_mask,
            )
        };
        debug_assert_eq!(ok, 1);
        self.ctrl = new_ctrl;
        self.hot = new_hot;
        self.cold = new_cold;
        self.mask = new_mask;
        self.clear_l0();
    }

    /// Inserts or updates a record in the SwissMap.
    #[inline]
    pub fn put(&mut self, hot: &StampHot, cold: &StampCold) {
        self.ensure_room();
        // SAFETY: `self.ctrl` has length `cap + 16`, `self.hot` and `self.cold` have length `cap`.
        let added = unsafe {
            victory_blood_stamp_memo_put(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.hot.as_mut_ptr(),
                self.hot.len(),
                self.cold.as_mut_ptr(),
                self.cold.len(),
                self.mask,
                hot as *const StampHot,
                cold as *const StampCold,
            )
        };
        if added == 1 {
            self.len += 1;
        }
    }

    /// Single-slot 16-way AVX2 lookup with a 16-slot direct-mapped L0 cache.
    /// Returns `Some((slot, hot, cold))` on hit.
    #[inline]
    pub fn lookup(&self, key: u64) -> Option<(usize, StampHot, StampCold)> {
        self.lookup_with(key, |slot, h, c| (slot, *h, *c))
    }

    /// Single-slot 16-way AVX2 lookup passing references to the stored `(hot, cold)`
    /// entries so decoders avoid copying all 112 bytes through the stack.
    #[inline]
    pub fn lookup_with<R>(&self, key: u64, f: impl FnOnce(usize, &StampHot, &StampCold) -> R) -> Option<R> {
        let (slot, h, c) = self.find_ref(key)?;
        Some(f(slot, h, c))
    }

    /// Zero-closure single-slot 16-way AVX2 lookup returning references to the stored
    /// `(slot, hot, cold)`. Uses the 16-slot L0 cache before calling the Blood SIMD probe.
    #[inline]
    pub fn find_ref(&self, key: u64) -> Option<(usize, &StampHot, &StampCold)> {
        let slot = self.find_slot(key)?;
        // SAFETY: `find_slot` only returns indices `< self.hot.len() == self.cold.len()`.
        unsafe { Some((slot, self.hot.get_unchecked(slot), self.cold.get_unchecked(slot))) }
    }

    /// Zero-closure single-slot 16-way AVX2 lookup returning only `(slot, hot)` without
    /// touching `cold`.
    #[inline]
    pub fn find_hot(&self, key: u64) -> Option<(usize, &StampHot)> {
        let slot = self.find_slot(key)?;
        // SAFETY: `find_slot` only returns indices `< self.hot.len()`.
        unsafe { Some((slot, self.hot.get_unchecked(slot))) }
    }

    #[inline]
    fn find_slot(&self, key: u64) -> Option<usize> {
        let idx = l0_index(key);
        let cached = self.l0[idx].get();
        if cached.slot1 != 0 && cached.key == key {
            let slot = (cached.slot1 - 1) as usize;
            if let Some(h) = self.hot.get(slot)
                && h.key == key
            {
                return Some(slot);
            }
        }
        // SAFETY: valid slice pointers and lengths; `victory_blood_stamp_memo_find` returns 0 or `1..=cap`.
        let slot1 = unsafe {
            victory_blood_stamp_memo_find(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.hot.as_ptr(),
                self.hot.len(),
                self.mask,
                key,
            )
        };
        if slot1 != 0 {
            let slot = (slot1 - 1) as usize;
            self.l0[idx].set(L0Entry { key, slot1 });
            Some(slot)
        } else {
            None
        }
    }

    /// Direct Blood `victory_blood_stamp_memo_lookup` (bypasses L0 cache; used for parity checks).
    #[cfg(test)]
    fn lookup_uncached(&self, key: u64) -> Option<(usize, StampHot, StampCold)> {
        let mut out_hot = StampHot::default();
        let mut out_cold = StampCold::default();
        // SAFETY: valid slice pointers and lengths; `out_hot` and `out_cold` hold 1 element each.
        let slot1 = unsafe {
            victory_blood_stamp_memo_lookup(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.hot.as_ptr(),
                self.hot.len(),
                self.cold.as_ptr(),
                self.cold.len(),
                self.mask,
                key,
                &mut out_hot,
                1,
                &mut out_cold,
                1,
            )
        };
        if slot1 != 0 {
            Some(((slot1 - 1) as usize, out_hot, out_cold))
        } else {
            None
        }
    }

    /// Updates `frame` at `slot` if it still holds `key`. Returns whether it matched.
    #[inline]
    pub fn update_frame(&mut self, slot: usize, key: u64, frame: u64) -> bool {
        if let Some(h) = self.hot.get_mut(slot)
            && h.key == key
        {
            h.frame = frame;
            return true;
        }
        false
    }

    /// Sets the generation `dev` was resolved at, if `slot` still holds `key` (one hot line; `cold` untouched).
    #[inline]
    pub fn update_gens(&mut self, slot: usize, key: u64, gens: u64) -> bool {
        if let Some(h) = self.hot.get_mut(slot)
            && h.key == key
        {
            h.gens = gens;
            return true;
        }
        false
    }

    /// Updates `(hot, cold)` at `slot` if it still holds `key`; otherwise inserts.
    #[inline]
    pub fn update_at(&mut self, slot: usize, hot: &StampHot, cold: &StampCold) {
        if let Some(h) = self.hot.get_mut(slot)
            && h.key == hot.key
        {
            *h = *hot;
            self.cold[slot] = *cold;
            return;
        }
        self.put(hot, cold);
    }

    /// Updates tile proof fields at `slot` if it still holds `key`. Returns whether it matched.
    #[inline]
    pub fn update_tile(&mut self, slot: usize, key: u64, tile_gen: u64, tile_mirrors: u64) -> bool {
        if let Some(h) = self.hot.get_mut(slot)
            && h.key == key
        {
            h.flags |= FLAG_HAS_TILE;
            let c = &mut self.cold[slot];
            c.tile_gen = tile_gen;
            c.tile_mirrors = tile_mirrors;
            return true;
        }
        false
    }

    /// Prefetches the 16-byte `ctrl` group and `hot` cache line hint for `key`.
    #[inline]
    pub fn prefetch_key(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let h = key.wrapping_mul(0xf135_7aea_2e62_a9c5);
            let pos = ((h >> 26) & self.mask) as usize;
            // SAFETY: prefetch never faults and changes no state.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    self.ctrl.as_ptr().add(pos).cast::<i8>(),
                );
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    self.hot.as_ptr().add(pos).cast::<i8>(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }
}

mod scan;

#[cfg(test)]
mod tests;
