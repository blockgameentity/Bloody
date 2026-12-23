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

/// Validated texture dependency emitted by [`BloodStampMemo::scan_batch_record`].
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RecordedTex {
    pub key: u64,
    pub epoch: u32,
    pub volatile: u32,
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
                tex_count: 0,
            })
        } else {
            None
        }
    }

    /// Single-pass SIMD batch scanner matching `victory_blood_stamp_scan_batch` semantics while
    /// also validating texture hits when `CFG_RECORDING` is set and emitting their
    /// `(key, epoch, volatile)` dependencies into `out_tex_ptr[..stats.tex_count]`.
    ///
    /// Eliminates the `CFG_RECORDING` bailout that otherwise routes every texture slot through
    /// Rust `stamp_slot_with` -> `lookup_with` -> `victory_blood_stamp_memo_find` per slot.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_raw`], plus `out_tex_ptr` must be valid for writes of at least
    /// `out_tex_cap` [`RecordedTex`] elements (when `out_tex_cap != 0`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_raw(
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
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
    ) -> Option<ScanStats> {
        const FX_K: u64 = 0xf135_7aea_2e62_a9c5;
        const SLOT_MARK: u32 = 0x4d54_5376;
        const FREES_MASK: u32 = 0x3_ffff;
        const EPOCH_MASK: u64 = 0xffff;
        const DIRTY_MASK: u64 = 0x0f_ffff;
        const UNINDEXED_GRANULES: u64 = 65521;

        #[inline(always)]
        fn seal_of(i: u32, generation: u32) -> u32 {
            SLOT_MARK
                ^ i.wrapping_mul(0x9e37_79b1)
                ^ generation.rotate_left(13).wrapping_mul(0x85eb_ca6b)
        }
        #[inline(always)]
        fn epoch_bucket(key: u64) -> usize {
            ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & EPOCH_MASK as usize
        }
        #[inline(always)]
        fn dirty_bucket(key: u64) -> usize {
            let mut x = key >> 4;
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            ((x >> 32) & DIRTY_MASK) as usize
        }

        let mask = self.mask;
        let cap = (mask + 1) as usize;
        if mask > 0x0fff_ffff
            || self.ctrl.len() < cap + 16
            || self.hot.len() < cap
            || self.cold.len() < cap
            || out_slow_cap < n_slots
            || frees_ptr.is_null()
            || key_epochs_ptr.is_null()
            || dirty_bits_ptr.is_null()
            || unindexed_bits_ptr.is_null()
            || table_words_ptr.is_null()
        {
            return None;
        }

        let ctrl_ptr = self.ctrl.as_ptr();
        let hot_ptr = self.hot.as_ptr();
        let cold_ptr = self.cold.as_ptr();
        let cfg = params.cfg_flags;
        let dirty_any = (cfg & CFG_DIRTY_ANY) != 0;
        let dirty_filter = (cfg & CFG_DIRTY_FILTER) != 0;
        let kind0_on = (cfg & CFG_KIND0_ON) != 0;
        let live_vulkan = (cfg & CFG_LIVE_VULKAN) != 0;
        let recording = (cfg & CFG_RECORDING) != 0;
        let aligned = (cfg & CFG_TABLE_ALIGNED) != 0;
        let track_unindexed = (cfg & CFG_TRACK_UNINDEXED) != 0;
        let trans_on = (cfg & CFG_TRANS_ON) != 0;
        let cur_gens = params.cur_gens;
        let cur_frame = params.cur_frame;
        let win_base = params.win_base;
        let win_size = params.win_size;
        let table_addr = params.table_addr;
        let heap_start = params.heap_start;
        let heap_end = params.heap_end;
        let heap_stride = params.heap_stride;
        let heap_active = heap_start != heap_end;
        let trans_active = trans_on && !trans_bits_ptr.is_null() && trans_bits_len != 0;

        let mut scanned_len = n_slots;
        let mut slow_count = 0usize;
        let mut hits = 0u64;
        let mut kind0_hits = 0u64;
        let mut zeros = 0u64;
        let mut stopped_foreign = false;
        let mut tex_count = 0usize;

        #[cfg(target_arch = "x86_64")]
        let empty_splat = unsafe { std::arch::x86_64::_mm_set1_epi8(CTRL_EMPTY as i8) };

        let mut i = 0usize;
        while i < n_slots {
            let off = i * 8;
            // SAFETY: caller guarantees `table_words_ptr` is readable for `n_slots * 8` u32s.
            let w0 = unsafe { *table_words_ptr.add(off) };
            if w0 != VIEW_TAG {
                if w0 == 0
                    && unsafe { *table_words_ptr.add(off + 1) } == 0
                    && unsafe { *table_words_ptr.add(off + 2) } == 0
                {
                    if i + 4 <= n_slots {
                        let z = unsafe {
                            *table_words_ptr.add(off + 8)
                                | *table_words_ptr.add(off + 9)
                                | *table_words_ptr.add(off + 10)
                                | *table_words_ptr.add(off + 16)
                                | *table_words_ptr.add(off + 17)
                                | *table_words_ptr.add(off + 18)
                                | *table_words_ptr.add(off + 24)
                                | *table_words_ptr.add(off + 25)
                                | *table_words_ptr.add(off + 26)
                        };
                        if z == 0 {
                            zeros += 4;
                            i += 4;
                            continue;
                        }
                    }
                    zeros += 1;
                    i += 1;
                    continue;
                }
                scanned_len = i + 1;
                stopped_foreign = true;
                break;
            }
            let w1 = unsafe { *table_words_ptr.add(off + 1) };
            let w2 = unsafe { *table_words_ptr.add(off + 2) };
            let kind = w2 >> 30;
            let is_kind0 = kind == 0;
            if !aligned || (kind != 1 && kind != 2 && !(is_kind0 && kind0_on)) {
                unsafe { *out_slow_ptr.add(slow_count) = i as u32 };
                slow_count += 1;
                i += 1;
                continue;
            }
            if heap_active {
                let slot_addr = table_addr.wrapping_add((i as u64) << 5);
                if slot_addr >= heap_start && slot_addr < heap_end {
                    let mut is_trans = false;
                    if trans_active {
                        let delta = slot_addr - heap_start;
                        let idx_opt = if heap_stride == 32 {
                            ((delta & 31) == 0).then_some(delta >> 5)
                        } else if heap_stride != 0 && (delta % heap_stride) == 0 {
                            Some(delta / heap_stride)
                        } else {
                            None
                        };
                        if let Some(idx) = idx_opt {
                            let w_idx = (idx >> 6) as usize;
                            if w_idx < trans_bits_len
                                && (unsafe { *trans_bits_ptr.add(w_idx) } >> (idx & 63)) & 1 != 0
                            {
                                is_trans = true;
                            }
                        }
                    }
                    if !is_trans {
                        unsafe { *out_slow_ptr.add(slow_count) = i as u32 };
                        slow_count += 1;
                        i += 1;
                        continue;
                    }
                }
            }

            let k = record_key(w1, w2);
            let h = k.wrapping_mul(FX_K);
            let tag = (h >> 57) as u8;
            let mut pos = ((h >> 26) & mask) as usize;
            let mut step = 0usize;
            let mut found = false;
            let mut ok = false;

            #[cfg(target_arch = "x86_64")]
            let tag_splat = unsafe { std::arch::x86_64::_mm_set1_epi8(tag as i8) };

            loop {
                #[cfg(target_arch = "x86_64")]
                let (mut mm, em) = unsafe {
                    use std::arch::x86_64::*;
                    let g = _mm_loadu_si128(ctrl_ptr.add(pos).cast());
                    (
                        _mm_movemask_epi8(_mm_cmpeq_epi8(g, tag_splat)) as u32,
                        _mm_movemask_epi8(_mm_cmpeq_epi8(g, empty_splat)) as u32,
                    )
                };
                #[cfg(not(target_arch = "x86_64"))]
                let (mut mm, em) = {
                    let mut m = 0u32;
                    let mut e = 0u32;
                    for b in 0..16usize {
                        let cb = unsafe { *ctrl_ptr.add(pos + b) };
                        if cb == tag {
                            m |= 1u32 << b;
                        }
                        if cb == CTRL_EMPTY {
                            e |= 1u32 << b;
                        }
                    }
                    (m, e)
                };

                while mm != 0 {
                    let tz = mm.trailing_zeros() as usize;
                    let slot = (pos + tz) & (mask as usize);
                    let e = unsafe { &*hot_ptr.add(slot) };
                    if e.key == k {
                        found = true;
                        let fl = e.flags;
                        let mut valid = true;

                        if is_kind0 && unsafe { *frees_ptr.add((w1 & FREES_MASK) as usize) } != e.frees {
                            valid = false;
                        }

                        let target = e.target;
                        let mut exp_dev = 0u64;
                        if valid && target >= 0x10000 {
                            if e.gens != u64::MAX && e.gens == cur_gens {
                                exp_dev = e.dev;
                            } else {
                                valid = false;
                            }
                        }

                        if valid
                            && e.size != 0
                            && (fl & FLAG_TEX_NZ) == 0
                            && target >= 0x10000
                            && (exp_dev == 0 || (exp_dev == target && live_vulkan))
                        {
                            valid = false;
                        }

                        if valid {
                            let s_size = unsafe { *table_words_ptr.add(off + 3) };
                            let s_dev_lo = unsafe { *table_words_ptr.add(off + 4) };
                            let s_dev_hi = unsafe { *table_words_ptr.add(off + 5) };
                            let s_word6 = unsafe { *table_words_ptr.add(off + 6) };
                            let s_seal = unsafe { *table_words_ptr.add(off + 7) };
                            let s_dev = u64::from(s_dev_lo) | (u64::from(s_dev_hi) << 32);
                            if s_size != e.size
                                || s_word6 != e.word6
                                || s_dev != exp_dev
                                || s_seal != seal_of(w1, w2)
                            {
                                valid = false;
                            }
                        }

                        let mut emit_k0 = 0u64;
                        let mut emit_k1 = 0u64;
                        let mut emit_cnt = 0usize;
                        if valid && (fl & FLAG_HAS_KEYS) != 0 {
                            let has_k1 = (fl & FLAG_HAS_KEY1) != 0;
                            let need_tex = if recording { 1 + usize::from(has_k1) } else { 0 };
                            if e.frame != cur_frame
                                || (dirty_any && !dirty_filter)
                                || (recording && (out_tex_ptr.is_null() || tex_count + need_tex > out_tex_cap))
                            {
                                valid = false;
                            } else {
                                let c = unsafe { &*cold_ptr.add(slot) };
                                let k0 = c.key0;
                                let b0 = epoch_bucket(k0);
                                if unsafe { *key_epochs_ptr.add(b0) } != e.epoch0 {
                                    valid = false;
                                } else if dirty_any {
                                    let d0 = dirty_bucket(k0);
                                    if (unsafe { *dirty_bits_ptr.add(d0 >> 6) } & (1u64 << (d0 & 63))) != 0 {
                                        valid = false;
                                    }
                                }
                                if valid && has_k1 {
                                    let k1 = c.key1;
                                    let b1 = epoch_bucket(k1);
                                    if unsafe { *key_epochs_ptr.add(b1) } != e.epoch1 {
                                        valid = false;
                                    } else if dirty_any {
                                        let d1 = dirty_bucket(k1);
                                        if (unsafe { *dirty_bits_ptr.add(d1 >> 6) } & (1u64 << (d1 & 63))) != 0 {
                                            valid = false;
                                        }
                                    }
                                    emit_k1 = k1;
                                }
                                if valid && recording {
                                    emit_k0 = k0;
                                    emit_cnt = need_tex;
                                }
                            }
                        }

                        if valid && track_unindexed && target >= 0x10000 {
                            if win_size != 0
                                && exp_dev >= win_base
                                && (exp_dev - win_base) < win_size
                                && e.size > 1
                            {
                                valid = false;
                            } else {
                                let gr = (target >> 12) % UNINDEXED_GRANULES;
                                let uw = unsafe { *unindexed_bits_ptr.add((gr >> 6) as usize) };
                                if (uw & (1u64 << (gr & 63))) == 0 {
                                    valid = false;
                                }
                            }
                        }

                        if valid {
                            if emit_cnt != 0 {
                                let volatile = u32::from((fl & FLAG_VOLATILE) != 0);
                                unsafe {
                                    *out_tex_ptr.add(tex_count) = RecordedTex {
                                        key: emit_k0,
                                        epoch: e.epoch0,
                                        volatile,
                                    };
                                    tex_count += 1;
                                    if emit_cnt == 2 {
                                        *out_tex_ptr.add(tex_count) = RecordedTex {
                                            key: emit_k1,
                                            epoch: e.epoch1,
                                            volatile,
                                        };
                                        tex_count += 1;
                                    }
                                }
                            }
                            ok = true;
                        }
                        break;
                    }
                    mm &= mm - 1;
                }
                if found || em != 0 {
                    break;
                }
                step += 16;
                pos = (pos + step) & (mask as usize);
            }

            if ok {
                hits += 1;
                if is_kind0 {
                    kind0_hits += 1;
                }
            } else {
                unsafe { *out_slow_ptr.add(slow_count) = i as u32 };
                slow_count += 1;
            }
            i += 1;
        }

        Some(ScanStats {
            scanned_len,
            slow_count,
            hits,
            kind0_hits,
            zeros,
            stopped_foreign,
            tex_count,
        })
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
        assert!(memo.find_ref(0).is_none());
        assert!(memo.find_hot(42).is_none());
    }

    #[test]
    fn find_ref_and_find_hot_match_lookup() {
        let mut memo = BloodStampMemo::new(5, 10);
        for i in 0..100u64 {
            memo.put(
                &StampHot { key: i * 17, dev: 0x3000 + i * 16, size: 128, ..Default::default() },
                &StampCold { key0: 0x8000 + i, full: i as u32, ..Default::default() },
            );
        }
        for i in 0..100u64 {
            let k = i * 17;
            let expected = memo.lookup(k).expect("present");
            let (s1, h1, c1) = memo.find_ref(k).expect("find_ref");
            assert_eq!((s1, *h1, *c1), expected);
            let (s2, h2) = memo.find_hot(k).expect("find_hot");
            assert_eq!((s2, *h2), (expected.0, expected.1));
        }
        assert!(memo.find_ref(999_999).is_none());
        assert!(memo.find_hot(999_999).is_none());
    }

    #[test]
    fn scan_batch_record_matches_scan_batch_and_emits_tex_keys() {
        let mut frees = vec![0u32; FREES_LEN];
        let mut epochs = vec![0u32; EPOCH_LEN];
        let mut dirty = vec![0u64; DIRTY_WORDS];
        let unindexed = vec![!0u64; UNINDEXED_WORDS];
        let mut memo = BloodStampMemo::new(6, 10);

        let eb = |key: u64| ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & 0xffff;
        let db = |key: u64| {
            let mut x = key >> 4;
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            ((x >> 32) as usize) & 0x0f_ffff
        };

        // Slot 0: CBV hit
        let k0 = record_key(10, (1u32 << 30) | 1);
        memo.put(
            &StampHot {
                key: k0,
                dev: 0xd000_0100,
                target: 0x6000_0100,
                gens: 5,
                size: 256,
                word6: 16,
                flags: FLAG_HAS_TARGET,
                ..Default::default()
            },
            &StampCold::default(),
        );
        // Slot 1: single-key placed texture hit (volatile)
        let tk1 = 0x70_0001_0000u64;
        epochs[eb(tk1)] = 4;
        let k1 = record_key(20, (2u32 << 30) | 2);
        memo.put(
            &StampHot {
                key: k1,
                frame: 12,
                word6: 0x1111,
                flags: FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_VOLATILE,
                epoch0: 4,
                ..Default::default()
            },
            &StampCold { key0: tk1, tex: 0x1111, ..Default::default() },
        );
        // Slot 2: dual-key placed texture hit (non-volatile)
        let tk2a = 0x70_0002_0000u64;
        let tk2b = 0x70_0003_0000u64;
        epochs[eb(tk2a)] = 7;
        epochs[eb(tk2b)] = 8;
        let k2 = record_key(30, (2u32 << 30) | 3);
        memo.put(
            &StampHot {
                key: k2,
                frame: 12,
                word6: 0x2222,
                flags: FLAG_HAS_KEYS | FLAG_HAS_KEY1 | FLAG_TEX_NZ,
                epoch0: 7,
                epoch1: 8,
                ..Default::default()
            },
            &StampCold { key0: tk2a, key1: tk2b, tex: 0x2222, ..Default::default() },
        );
        // Slot 3: kind0 texture hit with stale frame -> slow
        let tk3 = 0x70_0004_0000u64;
        epochs[eb(tk3)] = 1;
        frees[40] = 2;
        let k3 = record_key(40, 4);
        memo.put(
            &StampHot {
                key: k3,
                frame: 11,
                frees: 2,
                word6: 0x3333,
                flags: FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_KIND0,
                epoch0: 1,
                ..Default::default()
            },
            &StampCold { key0: tk3, tex: 0x3333, ..Default::default() },
        );
        // Slot 4: texture with dirty bit set -> slow
        let tk4 = 0x70_0005_0000u64;
        epochs[eb(tk4)] = 3;
        let d4 = db(tk4);
        dirty[d4 >> 6] |= 1u64 << (d4 & 63);
        let k4 = record_key(50, (2u32 << 30) | 5);
        memo.put(
            &StampHot {
                key: k4,
                frame: 12,
                word6: 0x4444,
                flags: FLAG_HAS_KEYS | FLAG_TEX_NZ,
                epoch0: 3,
                ..Default::default()
            },
            &StampCold { key0: tk4, tex: 0x4444, ..Default::default() },
        );

        let mut table = vec![0u32; 8 * 8];
        write_slot(&mut table, 0, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 16);
        write_slot(&mut table, 1, 20, (2u32 << 30) | 2, 0, 0, 0x1111);
        write_slot(&mut table, 2, 30, (2u32 << 30) | 3, 0, 0, 0x2222);
        write_slot(&mut table, 3, 40, 4, 0, 0, 0x3333);
        write_slot(&mut table, 4, 50, (2u32 << 30) | 5, 0, 0, 0x4444);
        // Slot 5: zero
        // Slot 6: foreign terminator
        table[6 * 8] = 0x9999_1111;

        let base_params = ScanParams {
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

        // 1. Parity with Blood kernel when CFG_RECORDING is clear.
        let mut slow_b = [0u32; 16];
        let mut slow_r = [0u32; 16];
        let mut tex_r = [RecordedTex::default(); 16];
        let sb = unsafe {
            memo.scan_batch(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                table.as_ptr(),
                8,
                &base_params,
                &mut slow_b,
            )
        }
        .expect("blood scan");
        let sr = unsafe {
            memo.scan_batch_record_raw(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                std::ptr::null(),
                0,
                table.as_ptr(),
                8,
                &base_params,
                slow_r.as_mut_ptr(),
                slow_r.len(),
                tex_r.as_mut_ptr(),
                tex_r.len(),
            )
        }
        .expect("record scan");
        assert_eq!(sb, sr);
        assert_eq!(&slow_b[..sb.slow_count], &slow_r[..sr.slow_count]);

        // 2. With CFG_RECORDING set, texture hits complete in-batch and emit RecordedTex.
        let mut rec_params = base_params;
        rec_params.cfg_flags |= CFG_RECORDING;
        let sr_rec = unsafe {
            memo.scan_batch_record_raw(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                std::ptr::null(),
                0,
                table.as_ptr(),
                8,
                &rec_params,
                slow_r.as_mut_ptr(),
                slow_r.len(),
                tex_r.as_mut_ptr(),
                tex_r.len(),
            )
        }
        .expect("rec scan");
        assert_eq!(sr_rec.scanned_len, 7);
        assert!(sr_rec.stopped_foreign);
        assert_eq!(sr_rec.zeros, 1);
        assert_eq!(sr_rec.hits, 3);
        assert_eq!(&slow_r[..sr_rec.slow_count], &[3, 4]);
        assert_eq!(
            &tex_r[..sr_rec.tex_count],
            &[
                RecordedTex { key: tk1, epoch: 4, volatile: 1 },
                RecordedTex { key: tk2a, epoch: 7, volatile: 0 },
                RecordedTex { key: tk2b, epoch: 8, volatile: 0 },
            ]
        );

        // 3. When out_tex_cap is too small for slot 2's 2 keys, slot 2 falls to out_slow.
        let sr_cap = unsafe {
            memo.scan_batch_record_raw(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                std::ptr::null(),
                0,
                table.as_ptr(),
                8,
                &rec_params,
                slow_r.as_mut_ptr(),
                slow_r.len(),
                tex_r.as_mut_ptr(),
                2,
            )
        }
        .expect("cap scan");
        assert_eq!(sr_cap.hits, 2);
        assert_eq!(&slow_r[..sr_cap.slow_count], &[2, 3, 4]);
        assert_eq!(sr_cap.tex_count, 1);
        assert_eq!(tex_r[0], RecordedTex { key: tk1, epoch: 4, volatile: 1 });
    }
}
