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
}

/// Summary returned by [`BloodStampMemo::scan_batch`].
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ScanStats {
    pub scanned_len: usize,
    pub slow_count: usize,
    pub hits: u64,
    pub kind0_hits: u64,
    pub zeros: u64,
    pub stopped_foreign: bool,
}

const _: () = assert!(std::mem::size_of::<StampHot>() == 64);
const _: () = assert!(std::mem::size_of::<StampCold>() == 48);
const _: () = assert!(std::mem::size_of::<ScanParams>() == 72);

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
        let idx = l0_index(key);
        let cached = self.l0[idx].get();
        if cached.slot1 != 0 && cached.key == key {
            let slot = (cached.slot1 - 1) as usize;
            if let Some(h) = self.hot.get(slot)
                && h.key == key
            {
                return Some(f(slot, h, &self.cold[slot]));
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
            Some(f(slot, &self.hot[slot], &self.cold[slot]))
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

    /// Scans up to `n_slots` 32-byte descriptor slots in a single Blood AVX2 pass.
    ///
    /// Returns `Some(ScanStats)` on success, filling `out_slow[..stats.slow_count]` with
    /// slot indices requiring Rust slow-path work.
    ///
    /// # Safety
    /// - `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    /// - `key_epochs_ptr` must point to at least [`EPOCH_LEN`] live `u32` elements.
    /// - `dirty_bits_ptr` must point to at least [`DIRTY_WORDS`] live `u64` elements.
    /// - `unindexed_bits_ptr` must point to at least [`UNINDEXED_WORDS`] live `u64` elements.
    /// - `table_words_ptr` must be readable for `n_slots * 8` `u32` elements.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow: &mut [u32],
    ) -> Option<ScanStats> {
        unsafe {
            self.scan_batch_raw(
                frees_ptr,
                key_epochs_ptr,
                dirty_bits_ptr,
                unindexed_bits_ptr,
                std::ptr::null(),
                0,
                table_words_ptr,
                n_slots,
                params,
                out_slow.as_mut_ptr(),
                out_slow.len(),
            )
        }
    }

    /// Scans up to `n_slots` 32-byte descriptor slots with heap-transient bitmap checking.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch`], plus `trans_bits_ptr` must be readable for `trans_bits_len`
    /// `u64` words (when `params.heap_start != params.heap_end` and `CFG_TRANS_ON` is set).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_with_trans(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow: &mut [u32],
    ) -> Option<ScanStats> {
        unsafe {
            self.scan_batch_raw(
                frees_ptr,
                key_epochs_ptr,
                dirty_bits_ptr,
                unindexed_bits_ptr,
                trans_bits_ptr,
                trans_bits_len,
                table_words_ptr,
                n_slots,
                params,
                out_slow.as_mut_ptr(),
                out_slow.len(),
            )
        }
    }

    /// Scans up to `n_slots` 32-byte descriptor slots into a caller-provided raw output buffer
    /// (which may be uninitialized; only `out_slow_ptr[..stats.slow_count]` is written).
    ///
    /// # Safety
    /// Same as [`Self::scan_batch`], plus `out_slow_ptr` must be valid for writes of at least
    /// `out_slow_cap` `u32` elements, and `trans_bits_ptr` must be readable for `trans_bits_len`
    /// `u64` words when `params.heap_start != params.heap_end && (params.cfg_flags & CFG_TRANS_ON) != 0`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_raw(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
    ) -> Option<ScanStats> {
        debug_assert!(out_slow_cap >= n_slots);
        let mut stats = std::mem::MaybeUninit::<[u64; 6]>::uninit();
        let (tb_ptr, tb_len) = if trans_bits_ptr.is_null() {
            (std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const(), 0)
        } else {
            (trans_bits_ptr, trans_bits_len)
        };
        // SAFETY: caller upholds all raw pointer readability guarantees and `out_slow_cap` capacity;
        // `victory_blood_stamp_scan_batch` initializes all 6 `stats` elements before returning 1.
        let ok = unsafe {
            victory_blood_stamp_scan_batch(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.hot.as_ptr(),
                self.hot.len(),
                self.cold.as_ptr(),
                self.cold.len(),
                self.mask,
                frees_ptr,
                FREES_LEN,
                key_epochs_ptr,
                EPOCH_LEN,
                dirty_bits_ptr,
                DIRTY_WORDS,
                unindexed_bits_ptr,
                UNINDEXED_WORDS,
                tb_ptr,
                tb_len,
                table_words_ptr,
                n_slots * 8,
                params as *const ScanParams,
                out_slow_ptr,
                out_slow_cap,
                stats.as_mut_ptr().cast::<u64>(),
                6,
            )
        };
        if ok == 1 {
            // SAFETY: kernel initialized all 6 entries on returning 1.
            let stats = unsafe { stats.assume_init() };
            Some(ScanStats {
                scanned_len: stats[0] as usize,
                slow_count: stats[1] as usize,
                hits: stats[2],
                kind0_hits: stats[3],
                zeros: stats[4],
                stopped_foreign: stats[5] != 0,
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seal_of(i: u32, generation: u32) -> u32 {
        u32::from_le_bytes(*b"vSTM")
            ^ i.wrapping_mul(0x9E37_79B1)
            ^ generation.rotate_left(13).wrapping_mul(0x85EB_CA6B)
    }

    fn write_slot(table: &mut [u32], idx: usize, w1: u32, w2: u32, size: u32, dev: u64, word6: u32) {
        let o = idx * 8;
        table[o] = VIEW_TAG;
        table[o + 1] = w1;
        table[o + 2] = w2;
        table[o + 3] = size;
        table[o + 4] = dev as u32;
        table[o + 5] = (dev >> 32) as u32;
        table[o + 6] = word6;
        table[o + 7] = seal_of(w1, w2);
    }

    #[test]
    fn put_lookup_rehash_round_trip() {
        let mut memo = BloodStampMemo::new(5, 13);
        assert_eq!(memo.capacity(), 32);
        for i in 1..=2000u32 {
            let w2 = (1u32 << 30) | i;
            let k = record_key(i, w2);
            memo.put(
                &StampHot {
                    key: k,
                    dev: 0xd000_0000 + u64::from(i) * 256,
                    target: 0x6000_0000 + u64::from(i) * 256,
                    gens: 7,
                    size: 256,
                    word6: i,
                    flags: FLAG_HAS_TARGET,
                    ..Default::default()
                },
                &StampCold {
                    full: 512,
                    owner_note: u64::from(i),
                    ..Default::default()
                },
            );
        }
        assert_eq!(memo.len(), 2000);
        assert!(memo.capacity() >= 4096);
        for i in 1..=2000u32 {
            let w2 = (1u32 << 30) | i;
            let k = record_key(i, w2);
            let (_, h, c) = memo.lookup(k).expect("present");
            assert_eq!(h.dev, 0xd000_0000 + u64::from(i) * 256);
            assert_eq!(h.word6, i);
            assert_eq!(c.full, 512);
        }
        assert!(memo.lookup(record_key(99999, 1 << 30)).is_none());
    }

    #[test]
    fn scan_batch_fast_path_and_slow_reasons() {
        let mut frees = vec![0u32; FREES_LEN];
        let mut epochs = vec![0u32; EPOCH_LEN];
        let mut dirty = vec![0u64; DIRTY_WORDS];
        let mut unindexed = vec![!0u64; UNINDEXED_WORDS];
        let mut memo = BloodStampMemo::new(6, 10);

        // Slot 0: constant buffer view, already stamped (fast hit)
        let k0 = record_key(10, (1u32 << 30) | 1);
        memo.put(
            &StampHot {
                key: k0,
                dev: 0xd000_0100,
                target: 0x6000_0100,
                gens: 5,
                size: 256,
                word6: 0,
                flags: FLAG_HAS_TARGET,
                ..Default::default()
            },
            &StampCold::default(),
        );
        // Slot 1: kind-0 buffer view, already stamped (fast hit)
        let k1 = record_key(20, 2);
        frees[20] = 3;
        memo.put(
            &StampHot {
                key: k1,
                dev: 0xd000_0200,
                target: 0x6000_0200,
                gens: 5,
                size: 64,
                word6: 0,
                frees: 3,
                flags: FLAG_HAS_TARGET | FLAG_KIND0,
                ..Default::default()
            },
            &StampCold::default(),
        );
        // Slot 2: zero slot (skipped)
        // Slot 3: placed texture, clean, same frame (fast hit)
        let tex_key = 0x70_0001_0000usize;
        let eb = (((tex_key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & 0xffff;
        epochs[eb] = 9;
        let k3 = record_key(30, (2u32 << 30) | 3);
        memo.put(
            &StampHot {
                key: k3,
                dev: 0,
                target: 0,
                gens: 5,
                frame: 12,
                size: 0,
                word6: 0x1234,
                flags: FLAG_HAS_KEYS | FLAG_TEX_NZ,
                epoch0: 9,
                ..Default::default()
            },
            &StampCold {
                key0: tex_key as u64,
                tex: 0x1234,
                ..Default::default()
            },
        );
        // Slot 4: constant buffer view, needs write (wrong dev in slot -> slow)
        // Slot 5: missing from memo (slow)
        // Slot 6: foreign tag (stop!)
        // Slot 7: after foreign (must NOT be scanned)

        let mut table = vec![0u32; 8 * 8];
        write_slot(&mut table, 0, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 0);
        write_slot(&mut table, 1, 20, 2, 64, 0xd000_0200, 0);
        write_slot(&mut table, 3, 30, (2u32 << 30) | 3, 0, 0, 0x1234);
        write_slot(&mut table, 4, 10, (1u32 << 30) | 1, 256, 0xdead_beef, 0);
        write_slot(&mut table, 5, 99, (1u32 << 30) | 9, 256, 0, 0);
        table[6 * 8] = 0x1234_5678;
        write_slot(&mut table, 7, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 0);

        let params = ScanParams {
            cur_gens: 5,
            cur_frame: 12,
            win_base: 0,
            win_size: 0,
            table_addr: 0,
            heap_start: 0,
            heap_end: 0,
            heap_stride: 32,
            cfg_flags: CFG_DIRTY_ANY
                | CFG_DIRTY_FILTER
                | CFG_KIND0_ON
                | CFG_TABLE_ALIGNED
                | CFG_TRACK_UNINDEXED,
            pad: 0,
        };
        let mut slow = [0u32; 16];
        let stats = unsafe {
            memo.scan_batch(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                table.as_ptr(),
                8,
                &params,
                &mut slow,
            )
        }
        .expect("scan ok");
        assert_eq!(stats.scanned_len, 7);
        assert!(stats.stopped_foreign);
        assert_eq!(stats.zeros, 1);
        assert_eq!(stats.hits, 3);
        assert_eq!(stats.kind0_hits, 1);
        assert_eq!(&slow[..stats.slow_count], &[4, 5]);

        // Mark dirty bit for tex_key -> slot 3 goes slow.
        let mut x = tex_key as u64 >> 4;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        let db = ((x >> 32) as usize) & 0x0f_ffff;
        dirty[db >> 6] |= 1u64 << (db & 63);
        let stats2 = unsafe {
            memo.scan_batch(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                table.as_ptr(),
                8,
                &params,
                &mut slow,
            )
        }
        .expect("scan ok");
        assert_eq!(stats2.hits, 2);
        assert_eq!(&slow[..stats2.slow_count], &[3, 4, 5]);

        // Clear unindexed bit -> buffer slots 0, 1 go slow.
        unindexed.fill(0);
        let stats3 = unsafe {
            memo.scan_batch(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                table.as_ptr(),
                8,
                &params,
                &mut slow,
            )
        }
        .expect("scan ok");
        assert_eq!(stats3.hits, 0);
        assert_eq!(&slow[..stats3.slow_count], &[0, 1, 3, 4, 5]);
    }

    #[test]
    fn scan_batch_mixed_heap_indexed_and_unindexed() {
        let frees = vec![0u32; FREES_LEN];
        let epochs = vec![0u32; EPOCH_LEN];
        let dirty = vec![0u64; DIRTY_WORDS];
        let unindexed = vec![!0u64; UNINDEXED_WORDS];
        let mut memo = BloodStampMemo::new(6, 10);

        let mut table = vec![0u32; 8 * 8];
        for i in 0..7u32 {
            let w1 = 100 + i;
            let w2 = (1u32 << 30) | (i + 1);
            let k = record_key(w1, w2);
            memo.put(
                &StampHot {
                    key: k,
                    dev: 0xd100_0000 + u64::from(i) * 256,
                    target: 0x6100_0000 + u64::from(i) * 256,
                    gens: 9,
                    size: 256,
                    word6: i,
                    flags: FLAG_HAS_TARGET,
                    ..Default::default()
                },
                &StampCold::default(),
            );
            write_slot(&mut table, i as usize, w1, w2, 256, 0xd100_0000 + u64::from(i) * 256, i);
        }
        // Foreign terminator at slot 7
        table[7 * 8] = 0xdead_beef;

        // Place table inside heap [0xf400_0000, 0xf400_2000). Mark slots 0, 1, 3, 5, 6 transient;
        // leave slots 2, 4 indexed.
        let heap_start = 0xf400_0000u64;
        let table_addr = heap_start + 64 * 32; // starts at heap slot index 64 (word 1, bit 0)
        let mut trans_bits = vec![0u64; 8];
        for &s in &[0usize, 1, 3, 5, 6] {
            let idx = 64 + s;
            trans_bits[idx >> 6] |= 1u64 << (idx & 63);
        }

        let params = ScanParams {
            cur_gens: 9,
            cur_frame: 1,
            win_base: 0,
            win_size: 0,
            table_addr,
            heap_start,
            heap_end: heap_start + 0x2000,
            heap_stride: 32,
            cfg_flags: CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TRANS_ON,
            pad: 0,
        };
        let mut slow = [0u32; 16];
        let stats = unsafe {
            memo.scan_batch_with_trans(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                trans_bits.as_ptr(),
                trans_bits.len(),
                table.as_ptr(),
                8,
                &params,
                &mut slow,
            )
        }
        .expect("scan ok");
        assert_eq!(stats.scanned_len, 8);
        assert!(stats.stopped_foreign);
        assert_eq!(stats.hits, 5);
        assert_eq!(&slow[..stats.slow_count], &[2, 4]);

        // With CFG_TRANS_ON off, every overlapping heap slot must go slow.
        let mut params_off = params;
        params_off.cfg_flags &= !CFG_TRANS_ON;
        let stats_off = unsafe {
            memo.scan_batch_with_trans(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                trans_bits.as_ptr(),
                trans_bits.len(),
                table.as_ptr(),
                8,
                &params_off,
                &mut slow,
            )
        }
        .expect("scan ok");
        assert_eq!(stats_off.hits, 0);
        assert_eq!(&slow[..stats_off.slow_count], &[0, 1, 2, 3, 4, 5, 6]);

        // Slot past heap_end (table straddles heap end at slot 4) stays unindexed outside heap.
        let mut params_straddle = params;
        params_straddle.heap_end = table_addr + 4 * 32;
        let stats_st = unsafe {
            memo.scan_batch_with_trans(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                trans_bits.as_ptr(),
                trans_bits.len(),
                table.as_ptr(),
                8,
                &params_straddle,
                &mut slow,
            )
        }
        .expect("scan ok");
        // Slots 0,1,3 transient; slot 2 indexed; slots 4,5,6 outside heap -> unindexed hits!
        assert_eq!(stats_st.hits, 6);
        assert_eq!(&slow[..stats_st.slow_count], &[2]);

        // Non-32 stride fallback: stride=64 makes odd relative slots indexed.
        let mut params_s64 = params;
        params_s64.heap_stride = 64;
        params_s64.table_addr = heap_start; // slots 0..7 at offsets 0, 32, 64, 96, ...
        trans_bits.fill(!0u64);
        let stats_s64 = unsafe {
            memo.scan_batch_with_trans(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                trans_bits.as_ptr(),
                trans_bits.len(),
                table.as_ptr(),
                8,
                &params_s64,
                &mut slow,
            )
        }
        .expect("scan ok");
        assert_eq!(stats_s64.hits, 4);
        assert_eq!(&slow[..stats_s64.slow_count], &[1, 3, 5]);
    }

    #[test]
    fn l0_cache_and_find_match_lookup_across_zero_key_clear_and_grow() {
        let mut memo = BloodStampMemo::new(5, 10);
        // Key 0 must never falsely hit an empty L0 slot.
        assert!(memo.lookup(0).is_none());
        assert!(memo.lookup_uncached(0).is_none());

        memo.put(
            &StampHot { key: 0, dev: 0x1000, size: 64, ..Default::default() },
            &StampCold { full: 128, ..Default::default() },
        );
        // First lookup populates L0; second hits L0; both must match uncached lookup.
        let r1 = memo.lookup(0).expect("key 0 present");
        let r2 = memo.lookup(0).expect("key 0 L0 hit");
        assert_eq!(r1, r2);
        assert_eq!(Some(r1), memo.lookup_uncached(0));

        // In-place updates must be visible immediately through L0.
        assert!(memo.update_frame(r1.0, 0, 77));
        assert_eq!(memo.lookup(0).unwrap().1.frame, 77);
        assert!(memo.update_tile(r1.0, 0, 99, 5));
        let updated = memo.lookup(0).unwrap();
        assert_eq!(updated.2.tile_gen, 99);
        assert_eq!(updated.2.tile_mirrors, 5);
        assert_eq!(memo.lookup_uncached(0), Some(updated));

        // Trigger multiple grows while checking parity with uncached lookup.
        for i in 1..=200u64 {
            memo.put(
                &StampHot { key: i, dev: 0x2000 + i * 32, size: 32, ..Default::default() },
                &StampCold { full: i as u32, ..Default::default() },
            );
        }
        for i in 0..=200u64 {
            let a = memo.lookup(i);
            let b = memo.lookup(i);
            let c = memo.lookup_uncached(i);
            assert_eq!(a, c, "key {i} mismatch after grow");
            assert_eq!(b, c, "key {i} L0 mismatch after grow");
        }

        // Clear invalidates L0 and empties the table.
        memo.clear();
        assert!(memo.lookup(0).is_none());
        assert!(memo.lookup(42).is_none());
        assert!(memo.lookup_uncached(42).is_none());
    }
}
