//! Per-thread 16-way SIMD SwissTable view memo backed by `blood/kernels/view_memo.blood`.

use std::mem::MaybeUninit;

pub const VIEW_TAG: u32 = 0x4549_5676;
pub const KIND_SHIFT: u32 = 30;
pub const KIND_ENTRY: u32 = 0;
pub const KIND_CONSTANT: u32 = 1;
pub const KIND_PLACED: u32 = 2;
pub const FREES_LEN: usize = 1 << 18;

pub const TAG_NONE: u32 = 0;
pub const TAG_UNORDERED: u32 = 1;
pub const TAG_SHADER: u32 = 2;
pub const TAG_CONSTANT: u32 = 3;
pub const TAG_PLACED_UAV_SOME: u32 = 4;
pub const TAG_PLACED_UAV_NONE: u32 = 5;
pub const TAG_OTHER: u32 = 6;

pub const FLAG_B0: u32 = 16;
pub const FLAG_B1: u32 = 32;

const CTRL_EMPTY: u8 = 0xff;

/// 64-byte cache-line-aligned bucket stored in the SIMD SwissTable.
/// Layout shared with `kernels::ViewBucket` in `blood/kernels/view_memo.blood`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ViewBucket {
    pub key: u64,
    pub res: u64,
    pub counter: u64,
    pub b0_addr: u64,
    pub b0_len: u64,
    pub b1_addr: u64,
    pub b1_len: u64,
    pub frees: u32,
    pub meta: u32,
}

/// 56-byte flat resolved record returned from `resolve_batch`.
/// Layout shared with `kernels::ResolvedView` in `blood/kernels/view_memo.blood`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ResolvedView {
    pub res: u64,
    pub counter: u64,
    pub b0_addr: u64,
    pub b0_len: u64,
    pub b1_addr: u64,
    pub b1_len: u64,
    pub meta: u32,
    pub pad: u32,
}

/// 16-byte `(addr, len)` pair emitted by `extra_uavs_walk`.
/// Layout shared with `kernels::UavRange` in `blood/kernels/view_memo.blood`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct UavRange {
    pub addr: u64,
    pub len: u64,
}

/// Summary written by `taint_walk_table` on a full hit.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct TaintWalkStats {
    pub uav_len: usize,
    pub tables_len: usize,
    pub placed_len: usize,
    pub uav_other: usize,
    pub any_view: bool,
    pub hits: u64,
}

const _: () = assert!(std::mem::size_of::<ViewBucket>() == 64);
const _: () = assert!(std::mem::size_of::<ResolvedView>() == 56);
const _: () = assert!(std::mem::size_of::<UavRange>() == 16);

unsafe extern "C" {
    fn victory_blood_view_memo_insert(
        ctrl: *mut u8,
        ctrl_len: usize,
        buckets: *mut ViewBucket,
        buckets_len: usize,
        mask: u64,
        entry: *const ViewBucket,
    ) -> u32;

    fn victory_blood_view_memo_rehash(
        old_ctrl: *const u8,
        old_ctrl_len: usize,
        old_buckets: *const ViewBucket,
        old_buckets_len: usize,
        old_cap: u64,
        new_ctrl: *mut u8,
        new_ctrl_len: usize,
        new_buckets: *mut ViewBucket,
        new_buckets_len: usize,
        new_mask: u64,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_view_memo_resolve_batch(
        ctrl: *const u8,
        ctrl_len: usize,
        buckets: *const ViewBucket,
        buckets_len: usize,
        mask: u64,
        frees: *const u32,
        frees_len: usize,
        words: *const u32,
        words_len: usize,
        out: *mut ResolvedView,
        out_len: usize,
    ) -> u64;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_extra_uavs_walk(
        ctrl: *const u8,
        ctrl_len: usize,
        buckets: *const ViewBucket,
        buckets_len: usize,
        mask: u64,
        frees: *const u32,
        frees_len: usize,
        table_words: *const u32,
        table_words_len: usize,
        uav_out: *mut UavRange,
        uav_out_len: usize,
    ) -> u64;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_taint_walk_table(
        ctrl: *const u8,
        ctrl_len: usize,
        buckets: *const ViewBucket,
        buckets_len: usize,
        mask: u64,
        frees: *const u32,
        frees_len: usize,
        table_words: *const u32,
        table_words_len: usize,
        uav_out: *mut UavRange,
        uav_out_len: usize,
        tables_out: *mut UavRange,
        tables_out_len: usize,
        placed_out: *mut UavRange,
        placed_out_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;
}

/// Key for a kind-0 descriptor entry `(w1, w2)`.
#[inline]
pub const fn entry_key(w1: u32, w2: u32) -> u64 {
    ((w1 as u64) << 32) | (w2 as u64)
}

/// Key for a placed-view shape ID (disjoint from kind-0 keys because bits 30..32 == 2).
#[inline]
pub const fn placed_shape_key(shape_id: u64) -> u64 {
    (shape_id << 32) | ((KIND_PLACED as u64) << (KIND_SHIFT as u64))
}

/// Per-thread SwissTable owned by Rust, probed and updated by Blood SIMD kernels.
pub struct BloodViewMemo {
    ctrl: Box<[u8]>,
    buckets: Box<[ViewBucket]>,
    mask: u64,
    len: usize,
    max_cap: usize,
}

impl BloodViewMemo {
    /// Creates a new memo with initial capacity `1 << init_log2` (clamped to `5..=16`)
    /// growing dynamically up to `1 << max_log2` (clamped to `init_log2..=16`).
    pub fn new(init_log2: u32, max_log2: u32) -> Self {
        let init_log2 = init_log2.clamp(5, 16);
        let max_log2 = max_log2.clamp(init_log2, 16);
        let cap = 1usize << init_log2;
        Self {
            ctrl: vec![CTRL_EMPTY; cap + 16].into_boxed_slice(),
            buckets: vec![ViewBucket::default(); cap].into_boxed_slice(),
            mask: (cap - 1) as u64,
            len: 0,
            max_cap: 1usize << max_log2,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buckets.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn ensure_room(&mut self) {
        let cap = self.buckets.len();
        if self.len * 8 < cap * 7 {
            return;
        }
        if cap < self.max_cap {
            self.grow(cap * 2);
        } else {
            self.ctrl.fill(CTRL_EMPTY);
            self.len = 0;
        }
    }

    #[cold]
    fn grow(&mut self, new_cap: usize) {
        let mut new_ctrl = vec![CTRL_EMPTY; new_cap + 16].into_boxed_slice();
        let mut new_buckets = vec![ViewBucket::default(); new_cap].into_boxed_slice();
        let new_mask = (new_cap - 1) as u64;
        // SAFETY: all slices have valid pointers and exact lengths (`new_ctrl.len() == new_mask + 17`).
        let ok = unsafe {
            victory_blood_view_memo_rehash(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.buckets.as_ptr(),
                self.buckets.len(),
                self.buckets.len() as u64,
                new_ctrl.as_mut_ptr(),
                new_ctrl.len(),
                new_buckets.as_mut_ptr(),
                new_buckets.len(),
                new_mask,
            )
        };
        debug_assert_eq!(ok, 1);
        self.ctrl = new_ctrl;
        self.buckets = new_buckets;
        self.mask = new_mask;
    }

    /// Inserts or updates a bucket in the SwissTable.
    #[inline]
    pub fn insert(&mut self, entry: &ViewBucket) {
        self.ensure_room();
        // SAFETY: `self.ctrl` has length `cap + 16` (`mask + 17`), `self.buckets` has length `cap`.
        let added = unsafe {
            victory_blood_view_memo_insert(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.buckets.as_mut_ptr(),
                self.buckets.len(),
                self.mask,
                entry as *const ViewBucket,
            )
        };
        if added == 1 {
            self.len += 1;
        }
    }

    /// Resolves up to 32 `[u32; 3]` records into uninitialized `out` in one Blood SIMD pass.
    /// Returns `(miss_mask, kind0_hits)`. Every slot `i` whose bit in `miss_mask` is 0 is initialized.
    ///
    /// # Safety
    /// `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    #[inline]
    pub unsafe fn resolve_batch_uninit(
        &self,
        frees_ptr: *const u32,
        words: &[[u32; 3]],
        out: &mut [MaybeUninit<ResolvedView>],
    ) -> (u32, u64) {
        debug_assert!(!words.is_empty() && words.len() <= 32);
        debug_assert!(out.len() >= words.len());
        // SAFETY: caller guarantees `frees_ptr` points to `FREES_LEN` live `u32`s; `words` is a
        // contiguous slice of `[u32; 3]`; `out` is write-only for every non-missed slot.
        let packed = unsafe {
            victory_blood_view_memo_resolve_batch(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.buckets.as_ptr(),
                self.buckets.len(),
                self.mask,
                frees_ptr,
                FREES_LEN,
                words.as_ptr().cast::<u32>(),
                words.len() * 3,
                out.as_mut_ptr().cast::<ResolvedView>(),
                out.len(),
            )
        };
        (packed as u32, packed >> 32)
    }

    /// Resolves up to 32 `[u32; 3]` records into initialized `out`.
    ///
    /// # Safety
    /// `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    #[inline]
    pub unsafe fn resolve_batch(
        &self,
        frees_ptr: *const u32,
        words: &[[u32; 3]],
        out: &mut [ResolvedView],
    ) -> (u32, u64) {
        // SAFETY: `&mut [ResolvedView]` has identical layout to `&mut [MaybeUninit<ResolvedView>]`.
        let out_uninit = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<ResolvedView>>(), out.len())
        };
        unsafe { self.resolve_batch_uninit(frees_ptr, words, out_uninit) }
    }

    /// Fused scan over extra descriptor table slots into uninitialized `uav_out`.
    /// On `Some((n, hits))`, `uav_out[..n]` is initialized.
    ///
    /// # Safety
    /// - `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    /// - `table_words_ptr` must be 4-byte aligned and readable for `n_slots * 8` `u32`s.
    #[inline]
    pub unsafe fn extra_uavs_walk_uninit(
        &self,
        frees_ptr: *const u32,
        table_words_ptr: *const u32,
        n_slots: usize,
        uav_out: &mut [MaybeUninit<UavRange>],
    ) -> Option<(usize, u64)> {
        // SAFETY: caller upholds pointer readability and alignment for `frees_ptr` and `table_words_ptr`.
        let packed = unsafe {
            victory_blood_extra_uavs_walk(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.buckets.as_ptr(),
                self.buckets.len(),
                self.mask,
                frees_ptr,
                FREES_LEN,
                table_words_ptr,
                n_slots * 8,
                uav_out.as_mut_ptr().cast::<UavRange>(),
                uav_out.len(),
            )
        };
        if packed != u64::MAX {
            Some(((packed as u32) as usize, packed >> 32))
        } else {
            None
        }
    }

    /// Fused scan over extra descriptor table slots into initialized `uav_out`.
    ///
    /// # Safety
    /// - `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    /// - `table_words_ptr` must be 4-byte aligned and readable for `n_slots * 8` `u32`s.
    #[inline]
    pub unsafe fn extra_uavs_walk(
        &self,
        frees_ptr: *const u32,
        table_words_ptr: *const u32,
        n_slots: usize,
        uav_out: &mut [UavRange],
    ) -> Option<(usize, u64)> {
        let out_uninit = unsafe {
            std::slice::from_raw_parts_mut(uav_out.as_mut_ptr().cast::<MaybeUninit<UavRange>>(), uav_out.len())
        };
        unsafe { self.extra_uavs_walk_uninit(frees_ptr, table_words_ptr, n_slots, out_uninit) }
    }

    /// Fused root-table walk (slots `0..n_slots`, max 16) for `taint::walk::roots_of_params`.
    /// On `Some(stats)`, `uav_out[..stats.uav_len]`, `tables_out[..stats.tables_len]`, and
    /// `placed_out[..stats.placed_len]` are initialized.
    ///
    /// # Safety
    /// - `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    /// - `table_words_ptr` must be 4-byte aligned and readable for `n_slots * 8` `u32`s.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn taint_walk_table_uninit(
        &self,
        frees_ptr: *const u32,
        table_words_ptr: *const u32,
        n_slots: usize,
        uav_out: &mut [MaybeUninit<UavRange>],
        tables_out: &mut [MaybeUninit<UavRange>],
        placed_out: &mut [MaybeUninit<UavRange>],
    ) -> Option<TaintWalkStats> {
        if n_slots > 16 {
            return None;
        }
        let mut raw_stats = [0u64; 6];
        // SAFETY: caller upholds pointer readability and alignment for `frees_ptr` and `table_words_ptr`.
        let ok = unsafe {
            victory_blood_taint_walk_table(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.buckets.as_ptr(),
                self.buckets.len(),
                self.mask,
                frees_ptr,
                FREES_LEN,
                table_words_ptr,
                n_slots * 8,
                uav_out.as_mut_ptr().cast::<UavRange>(),
                uav_out.len(),
                tables_out.as_mut_ptr().cast::<UavRange>(),
                tables_out.len(),
                placed_out.as_mut_ptr().cast::<UavRange>(),
                placed_out.len(),
                raw_stats.as_mut_ptr(),
                raw_stats.len(),
            )
        };
        if ok != 1 {
            return None;
        }
        Some(TaintWalkStats {
            uav_len: raw_stats[0] as usize,
            tables_len: raw_stats[1] as usize,
            placed_len: raw_stats[2] as usize,
            uav_other: raw_stats[3] as usize,
            any_view: raw_stats[4] != 0,
            hits: raw_stats[5],
        })
    }

    /// Safe-output wrapper over [`Self::taint_walk_table_uninit`].
    ///
    /// # Safety
    /// - `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    /// - `table_words_ptr` must be 4-byte aligned and readable for `n_slots * 8` `u32`s.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn taint_walk_table(
        &self,
        frees_ptr: *const u32,
        table_words_ptr: *const u32,
        n_slots: usize,
        uav_out: &mut [UavRange],
        tables_out: &mut [UavRange],
        placed_out: &mut [UavRange],
    ) -> Option<TaintWalkStats> {
        let uav_u = unsafe {
            std::slice::from_raw_parts_mut(uav_out.as_mut_ptr().cast::<MaybeUninit<UavRange>>(), uav_out.len())
        };
        let tbl_u = unsafe {
            std::slice::from_raw_parts_mut(tables_out.as_mut_ptr().cast::<MaybeUninit<UavRange>>(), tables_out.len())
        };
        let pl_u = unsafe {
            std::slice::from_raw_parts_mut(placed_out.as_mut_ptr().cast::<MaybeUninit<UavRange>>(), placed_out.len())
        };
        unsafe { self.taint_walk_table_uninit(frees_ptr, table_words_ptr, n_slots, uav_u, tbl_u, pl_u) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_record(addr: u64, size: u32) -> [u32; 3] {
        let code = if size < (1 << 14) {
            u64::from(size)
        } else {
            (1u64 << 14) | u64::from(size >> 8)
        };
        let payload = (code << 47) | addr;
        [VIEW_TAG, payload as u32, (KIND_CONSTANT << KIND_SHIFT) | ((payload >> 32) as u32)]
    }

    fn placed_record(shape_id: u64, addr: u64) -> [u32; 3] {
        let payload = (shape_id << 40) | addr;
        [VIEW_TAG, payload as u32, (KIND_PLACED << KIND_SHIFT) | ((payload >> 32) as u32)]
    }

    #[test]
    fn resolve_batch_handles_entries_constants_placed_and_stale_frees() {
        let mut frees = vec![0u32; FREES_LEN];
        frees[7] = 3;
        let mut memo = BloodViewMemo::new(6, 12);

        memo.insert(&ViewBucket {
            key: entry_key(7, 42),
            res: 0x1000,
            counter: 0x2000,
            b0_addr: 0xaaa0_0000,
            b0_len: 0x400,
            b1_addr: 0xbbb0_0000,
            b1_len: 0x80,
            frees: 3,
            meta: TAG_UNORDERED | FLAG_B0 | FLAG_B1,
        });
        memo.insert(&ViewBucket {
            key: entry_key(9, 5),
            res: 0x3000,
            counter: 0,
            b0_addr: 0xccc0_0000,
            b0_len: 0x200,
            b1_addr: 0,
            b1_len: 0,
            frees: 0,
            meta: TAG_SHADER | FLAG_B0,
        });
        memo.insert(&ViewBucket {
            key: placed_shape_key(11),
            b0_len: 0x1234,
            meta: TAG_PLACED_UAV_SOME,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: placed_shape_key(12),
            meta: TAG_OTHER,
            ..Default::default()
        });

        let words = [
            [VIEW_TAG, 7, 42],
            [VIEW_TAG, 9, 5],
            [VIEW_TAG, 99, 1],
            constant_record(0x5000_0000, 256),
            constant_record(0x6000_0000, 65536),
            placed_record(11, 0x4000_0000),
            placed_record(11, 0x8000),
            placed_record(12, 0x4000_0000),
            placed_record(13, 0x4000_0000),
            [0, 0, 0],
            [VIEW_TAG, 1, (3 << KIND_SHIFT) | 1],
        ];
        let mut out = [ResolvedView::default(); 32];
        let (miss_mask, hits) = unsafe { memo.resolve_batch(frees.as_ptr(), &words, &mut out) };
        assert_eq!(miss_mask, (1 << 2) | (1 << 8));
        assert_eq!(hits, 2);

        assert_eq!(out[0].meta, TAG_UNORDERED | FLAG_B0 | FLAG_B1);
        assert_eq!(out[0].res, 0x1000);
        assert_eq!(out[0].counter, 0x2000);
        assert_eq!((out[0].b0_addr, out[0].b0_len), (0xaaa0_0000, 0x400));
        assert_eq!((out[0].b1_addr, out[0].b1_len), (0xbbb0_0000, 0x80));
        assert_eq!(out[1].meta, TAG_SHADER | FLAG_B0);
        assert_eq!((out[1].b0_addr, out[1].b0_len), (0xccc0_0000, 0x200));
        assert_eq!(out[3].meta, TAG_CONSTANT);
        assert_eq!((out[3].b0_addr, out[3].b0_len), (0x5000_0000, 256));
        assert_eq!(out[4].meta, TAG_CONSTANT);
        assert_eq!((out[4].b0_addr, out[4].b0_len), (0x6000_0000, 65536));
        assert_eq!(out[5].meta, TAG_PLACED_UAV_SOME);
        assert_eq!((out[5].b0_addr, out[5].b0_len), (0x4000_0000, 0x1234));
        assert_eq!(out[6].meta, TAG_PLACED_UAV_NONE);
        assert_eq!(out[7].meta, TAG_OTHER);
        assert_eq!(out[9].meta, TAG_NONE);
        assert_eq!(out[10].meta, TAG_NONE);

        frees[7] = 4;
        let (miss_mask2, hits2) = unsafe { memo.resolve_batch(frees.as_ptr(), &words, &mut out) };
        assert_eq!(miss_mask2, (1 << 0) | (1 << 2) | (1 << 8));
        assert_eq!(hits2, 1);
    }

    #[test]
    fn dynamic_rehash_preserves_all_entries() {
        let frees = vec![0u32; FREES_LEN];
        let mut memo = BloodViewMemo::new(5, 13);
        assert_eq!(memo.capacity(), 32);
        for i in 1..=3000u32 {
            memo.insert(&ViewBucket {
                key: entry_key(i, i + 100),
                res: u64::from(i) * 16,
                b0_addr: u64::from(i) * 0x1000,
                b0_len: 0x100,
                frees: 0,
                meta: TAG_SHADER | FLAG_B0,
                ..Default::default()
            });
        }
        assert_eq!(memo.len(), 3000);
        assert!(memo.capacity() >= 4096);
        let mut out = [ResolvedView::default(); 32];
        for chunk_start in (1..=3000u32).step_by(32) {
            let mut words = Vec::new();
            for i in chunk_start..(chunk_start + 32).min(3001) {
                words.push([VIEW_TAG, i, i + 100]);
            }
            let (miss, hits) = unsafe { memo.resolve_batch(frees.as_ptr(), &words, &mut out) };
            assert_eq!(miss, 0);
            assert_eq!(hits, words.len() as u64);
            for (idx, i) in (chunk_start..(chunk_start + 32).min(3001)).enumerate() {
                assert_eq!(out[idx].b0_addr, u64::from(i) * 0x1000);
            }
        }
    }

    #[test]
    fn extra_uavs_walk_matches_exact_order_and_stop_rules() {
        let mut frees = vec![0u32; FREES_LEN];
        let mut memo = BloodViewMemo::new(6, 10);
        memo.insert(&ViewBucket {
            key: entry_key(1, 1),
            b0_addr: 0x1000_0000,
            b0_len: 0x100,
            b1_addr: 0x2000_0000,
            b1_len: 0x40,
            frees: 0,
            meta: TAG_UNORDERED | FLAG_B0 | FLAG_B1,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: entry_key(2, 1),
            b0_addr: 0x3000_0000,
            b0_len: 0x200,
            frees: 0,
            meta: TAG_SHADER | FLAG_B0,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: placed_shape_key(5),
            b0_len: 0x800,
            meta: TAG_PLACED_UAV_SOME,
            ..Default::default()
        });

        let mut table = vec![0u32; 7 * 8];
        let set_slot = |t: &mut [u32], slot: usize, w: [u32; 3]| {
            t[slot * 8] = w[0];
            t[slot * 8 + 1] = w[1];
            t[slot * 8 + 2] = w[2];
        };
        set_slot(&mut table, 1, constant_record(0x9000_0000, 128));
        set_slot(&mut table, 2, [VIEW_TAG, 1, 1]);
        set_slot(&mut table, 3, [VIEW_TAG, 2, 1]);
        set_slot(&mut table, 4, placed_record(5, 0x5000_0000));
        set_slot(&mut table, 5, [0xdead_beef, 1, 2]);
        set_slot(&mut table, 6, [VIEW_TAG, 1, 1]);

        let mut uavs = [UavRange::default(); 16];
        let res = unsafe { memo.extra_uavs_walk(frees.as_ptr(), table.as_ptr(), 7, &mut uavs) };
        let (n, hits) = res.expect("all hits");
        assert_eq!(hits, 2);
        assert_eq!(
            &uavs[..n],
            &[
                UavRange { addr: 0x1000_0000, len: 0x100 },
                UavRange { addr: 0x2000_0000, len: 0x40 },
                UavRange { addr: 0x5000_0000, len: 0x800 },
            ]
        );

        frees[1] = 1;
        assert!(unsafe { memo.extra_uavs_walk(frees.as_ptr(), table.as_ptr(), 7, &mut uavs) }.is_none());
    }

    #[test]
    fn extra_uavs_walk_skips_4slot_zero_runs_accurately() {
        let frees = vec![0u32; FREES_LEN];
        let mut memo = BloodViewMemo::new(6, 10);
        memo.insert(&ViewBucket {
            key: entry_key(7, 1),
            b0_addr: 0x4000_0000,
            b0_len: 0x100,
            meta: TAG_UNORDERED | FLAG_B0,
            ..Default::default()
        });
        let mut table = vec![0u32; 24 * 8];
        // Slots 0..8 zeros, slot 8 UAV, slots 9..17 zeros, slot 17 UAV, slots 18..22 zeros, slot 22 foreign, slot 23 UAV.
        for s in [8usize, 17, 23] {
            table[s * 8] = VIEW_TAG;
            table[s * 8 + 1] = 7;
            table[s * 8 + 2] = 1;
        }
        table[22 * 8] = 0xdead_beef;
        let mut uavs = [UavRange::default(); 8];
        let (n, hits) = unsafe { memo.extra_uavs_walk(frees.as_ptr(), table.as_ptr(), 24, &mut uavs) }.unwrap();
        assert_eq!(n, 2);
        assert_eq!(hits, 2);
        assert_eq!(uavs[0], UavRange { addr: 0x4000_0000, len: 0x100 });
        assert_eq!(uavs[1], UavRange { addr: 0x4000_0000, len: 0x100 });
    }

    #[test]
    #[ignore = "timing"]
    fn bench_extra_uavs_walk() {
        let frees = vec![0u32; FREES_LEN];
        let mut memo = BloodViewMemo::new(8, 12);
        for k in 1..64u32 {
            memo.insert(&ViewBucket {
                key: entry_key(k, 1),
                b0_addr: 0x4000_0000 + u64::from(k) * 0x1000,
                b0_len: 0x100,
                meta: if k % 4 == 0 { TAG_UNORDERED | FLAG_B0 } else { TAG_SHADER | FLAG_B0 },
                ..Default::default()
            });
        }
        let mut sparse = vec![0u32; 64 * 8];
        for s in [0usize, 12, 24, 40, 56] {
            sparse[s * 8] = VIEW_TAG;
            sparse[s * 8 + 1] = (s as u32 % 60) + 1;
            sparse[s * 8 + 2] = 1;
        }
        let mut dense = vec![0u32; 64 * 8];
        for s in 0..64usize {
            dense[s * 8] = VIEW_TAG;
            dense[s * 8 + 1] = (s as u32 % 60) + 1;
            dense[s * 8 + 2] = 1;
        }
        let mut uavs = [UavRange::default(); 64];
        let iters = 200_000usize;
        for (label, tbl) in [("sparse 64-slot", &sparse), ("dense 64-slot", &dense)] {
            for _ in 0..10_000 {
                let _ = std::hint::black_box(unsafe { memo.extra_uavs_walk(frees.as_ptr(), tbl.as_ptr(), 64, &mut uavs) });
            }
            let t0 = std::time::Instant::now();
            let mut acc = 0usize;
            for _ in 0..iters {
                let (n, h) = unsafe { memo.extra_uavs_walk(frees.as_ptr(), tbl.as_ptr(), 64, &mut uavs) }.unwrap();
                acc += n + h as usize;
            }
            let el = t0.elapsed();
            eprintln!("extra_uavs_walk {label}: {:.1} ns/call (acc={acc})", el.as_nanos() as f64 / iters as f64);
        }
    }

    #[test]
    fn taint_walk_table_covers_all_variants_stale_frees_empty_and_partial_miss() {
        let mut frees = vec![0u32; FREES_LEN];
        frees[1] = 2;
        let mut memo = BloodViewMemo::new(6, 10);
        // Unordered with b0 + b1
        memo.insert(&ViewBucket {
            key: entry_key(1, 1),
            res: 100,
            counter: 200,
            b0_addr: 0x1000_0000,
            b0_len: 0x100,
            b1_addr: 0x2000_0000,
            b1_len: 0x40,
            frees: 2,
            meta: TAG_UNORDERED | FLAG_B0 | FLAG_B1,
        });
        // Unordered with missing buffers (both res and counter non-zero -> uav_other += 2)
        memo.insert(&ViewBucket {
            key: entry_key(2, 1),
            res: 300,
            counter: 400,
            frees: 0,
            meta: TAG_UNORDERED,
            ..Default::default()
        });
        // Unordered with res=0, counter=0 (no push, no uav_other)
        memo.insert(&ViewBucket {
            key: entry_key(3, 1),
            frees: 0,
            meta: TAG_UNORDERED,
            ..Default::default()
        });
        // Shader with buffer and without buffer
        memo.insert(&ViewBucket {
            key: entry_key(4, 1),
            res: 500,
            b0_addr: 0x3000_0000,
            b0_len: 0x200,
            frees: 0,
            meta: TAG_SHADER | FLAG_B0,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: entry_key(5, 1),
            res: 600,
            frees: 0,
            meta: TAG_SHADER,
            ..Default::default()
        });
        // Entry-kind Constant (above and below 0x10000) and Other
        memo.insert(&ViewBucket {
            key: entry_key(6, 1),
            b0_addr: 0x4000_0000,
            b0_len: 0x80,
            frees: 0,
            meta: TAG_CONSTANT,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: entry_key(7, 1),
            b0_addr: 0x2000,
            b0_len: 0x80,
            frees: 0,
            meta: TAG_CONSTANT,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: entry_key(8, 1),
            frees: 0,
            meta: TAG_OTHER,
            ..Default::default()
        });
        // Placed shapes: UAV some, UAV none, Other
        memo.insert(&ViewBucket {
            key: placed_shape_key(5),
            b0_len: 0x800,
            meta: TAG_PLACED_UAV_SOME,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: placed_shape_key(6),
            meta: TAG_PLACED_UAV_NONE,
            ..Default::default()
        });
        memo.insert(&ViewBucket {
            key: placed_shape_key(7),
            meta: TAG_OTHER,
            ..Default::default()
        });

        let mut table = vec![0u32; 16 * 8];
        let set_slot = |t: &mut [u32], slot: usize, w: [u32; 3]| {
            t[slot * 8] = w[0];
            t[slot * 8 + 1] = w[1];
            t[slot * 8 + 2] = w[2];
        };
        set_slot(&mut table, 0, [VIEW_TAG, 1, 1]);
        set_slot(&mut table, 1, [VIEW_TAG, 2, 1]);
        set_slot(&mut table, 2, [VIEW_TAG, 3, 1]);
        set_slot(&mut table, 3, [VIEW_TAG, 4, 1]);
        set_slot(&mut table, 4, [VIEW_TAG, 5, 1]);
        set_slot(&mut table, 5, [VIEW_TAG, 6, 1]);
        set_slot(&mut table, 6, [VIEW_TAG, 7, 1]);
        set_slot(&mut table, 7, [VIEW_TAG, 8, 1]);
        set_slot(&mut table, 8, constant_record(0x9000_0000, 128));
        set_slot(&mut table, 9, constant_record(0x4000, 128));
        set_slot(&mut table, 10, placed_record(5, 0x5000_0000));
        set_slot(&mut table, 11, placed_record(5, 0x8000));
        set_slot(&mut table, 12, placed_record(6, 0x5000_0000));
        set_slot(&mut table, 13, placed_record(7, 0x5000_0000));
        set_slot(&mut table, 14, [0xdead_beef, 1, 2]); // non-tag skipped (NOT stop!)
        set_slot(&mut table, 15, [VIEW_TAG, 1, 1]); // still visited after foreign slot

        let mut uav = [UavRange::default(); 32];
        let mut tbl = [UavRange::default(); 32];
        let mut pl = [UavRange::default(); 16];
        let st = unsafe { memo.taint_walk_table(frees.as_ptr(), table.as_ptr(), 16, &mut uav, &mut tbl, &mut pl) }
            .expect("full hit");
        assert!(st.any_view);
        assert_eq!(st.hits, 9);
        assert_eq!(st.uav_other, 4); // 2 (slot 1) + 1 (slot 11) + 1 (slot 12)
        assert_eq!(
            &uav[..st.uav_len],
            &[
                UavRange { addr: 0x1000_0000, len: 0x100 },
                UavRange { addr: 0x2000_0000, len: 0x40 },
                UavRange { addr: 0x1000_0000, len: 0x100 },
                UavRange { addr: 0x2000_0000, len: 0x40 },
            ]
        );
        assert_eq!(
            &tbl[..st.tables_len],
            &[
                UavRange { addr: 0x1000_0000, len: 0x100 },
                UavRange { addr: 0x2000_0000, len: 0x40 },
                UavRange { addr: 0x3000_0000, len: 0x200 },
                UavRange { addr: 0x4000_0000, len: 0x80 },
                UavRange { addr: 0x9000_0000, len: 128 },
                UavRange { addr: 0x1000_0000, len: 0x100 },
                UavRange { addr: 0x2000_0000, len: 0x40 },
            ]
        );
        assert_eq!(&pl[..st.placed_len], &[UavRange { addr: 0x5000_0000, len: 0x800 }]);

        // Empty / non-table returns Some with any_view=false.
        let empty_tbl = [0u32; 16 * 8];
        let st_empty = unsafe { memo.taint_walk_table(frees.as_ptr(), empty_tbl.as_ptr(), 16, &mut uav, &mut tbl, &mut pl) }.unwrap();
        assert!(!st_empty.any_view);
        assert_eq!((st_empty.uav_len, st_empty.tables_len, st_empty.placed_len, st_empty.uav_other), (0, 0, 0, 0));

        // Invalid kind=3 record does not set any_view.
        let mut kind3 = [0u32; 8];
        kind3[0] = VIEW_TAG;
        kind3[2] = 3 << KIND_SHIFT;
        let st_k3 = unsafe { memo.taint_walk_table(frees.as_ptr(), kind3.as_ptr(), 1, &mut uav, &mut tbl, &mut pl) }.unwrap();
        assert!(!st_k3.any_view);

        // Stale frees forces fallback (None).
        frees[1] = 3;
        assert!(unsafe { memo.taint_walk_table(frees.as_ptr(), table.as_ptr(), 16, &mut uav, &mut tbl, &mut pl) }.is_none());
        frees[1] = 2;

        // Partial miss on placed shape forces fallback.
        set_slot(&mut table, 13, placed_record(99, 0x5000_0000));
        assert!(unsafe { memo.taint_walk_table(frees.as_ptr(), table.as_ptr(), 16, &mut uav, &mut tbl, &mut pl) }.is_none());
        set_slot(&mut table, 13, placed_record(7, 0x5000_0000));

        // Too-small output buffer forces fallback.
        let mut tiny_uav = [UavRange::default(); 2];
        assert!(unsafe { memo.taint_walk_table(frees.as_ptr(), table.as_ptr(), 16, &mut tiny_uav, &mut tbl, &mut pl) }.is_none());
    }
}
