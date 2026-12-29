//! Bindings for the 100%-safe, zero-trap AVX2 Blood v5 kernels in
//! `blood/kernels/stamp_v5.blood`:
//! - `victory_blood_stamp_v5_scan_fast`: 2-stage software-pipelined (`WIN = 4`)
//!   batch scanner supporting 1..=512 descriptor slots, fused 64-bit loads,
//!   inline `UNOWNED_GRANULE` (4,096 x 16 B) and `PROMOTE_SEEN` (2,048 x 32 B)
//!   caches, and mixed-heap support.
//! - `victory_blood_stamp_v5_scan_skip`: `skip_done` scanner supporting 1..=512
//!   slots with next-bit lookahead prefetch and inline v5 caches.
//! - `victory_blood_stamp_v5_classify_batch`: fused-load 1..=512 slot classifier
//!   producing `view` / `zero` / `cand` bitmasks.

use crate::stamp_memo::{
    BloodStampMemo, CFG_TABLE_ALIGNED, FrameRenewal, RecordedTex, ScanParams, ScanStats,
    StampCold, StampHot,
};
pub use crate::stamp_v3::{
    StampV3Out as StampV5Out, V3_CFG_FRAME_INLINE as V5_CFG_FRAME_INLINE,
    V3_CFG_HAS_SKIP as V5_CFG_HAS_SKIP, V3_CFG_HOST_REVAL_ON as V5_CFG_HOST_REVAL_ON,
    V3_CFG_PROMOTE_CHECK as V5_CFG_PROMOTE_CHECK, V3_CFG_PROMOTE_OFF as V5_CFG_PROMOTE_OFF,
    V3_CFG_RETIRE_SCOPED as V5_CFG_RETIRE_SCOPED, V3_CFG_REVAL_TILE as V5_CFG_REVAL_TILE,
    finish_callbacks,
};
use crate::stamp_v4::V4InlineCaches;

/// Maximum descriptor table slots handled by `stamp_v5`.
pub const V5_MAX_SLOTS: usize = 512;

/// Optional inline caches passed into [`scan_v5_kernel_raw`], extending
/// [`V4InlineCaches`] with `VICTORY_STAMP_FAST_V5`'s thread-local caches.
#[derive(Clone, Copy, Default)]
pub struct V5InlineCaches {
    pub v4: V4InlineCaches,
    /// Optional `table_stamp_v5::UNOWNED_GRANULE` (4,096 x 16 B `V5GranuleEntry`).
    pub unowned_granule_ptr: *const V5GranuleEntry,
    /// Optional `table_stamp_v5::PROMOTE_SEEN` (2,048 x 32 B `V5PromoteEntry`).
    pub promote_seen_ptr: *const V5PromoteEntry,
}

/// Shared `#[repr(C)]` layout matching `table_stamp_v5::GranuleEntry` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct V5GranuleEntry {
    pub page: u64,
    pub tiles_gen: u64,
}

/// Shared `#[repr(C)]` layout matching `table_stamp_v5::PromoteEntry` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct V5PromoteEntry {
    pub start_page: u64,
    pub end_page: u64,
    pub frame: u64,
    pub tiles_gen: u64,
}

/// Read-only configuration block matching `kernels::StampV5Cfg` (320 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct StampV5Cfg {
    pub frees_ptr: u64,
    pub key_epochs_ptr: u64,
    pub dirty_bits_ptr: u64,
    pub unindexed_bits_ptr: u64,
    pub trans_bits_ptr: u64,
    pub table_words_ptr: u64,
    pub out_slow_ptr: u64,
    pub out_tex_ptr: u64,
    pub out_cb_ptr: u64,
    pub out_renew_ptr: u64,
    pub retired_ptr: u64,
    pub unowned_ptr: u64,
    pub miss_v2_ptr: u64,
    pub tile_cache_ptr: u64,
    pub mask: u64,
    pub n_slots: u64,
    pub out_slow_cap: u64,
    pub out_tex_cap: u64,
    pub out_cb_cap: u64,
    pub out_renew_cap: u64,
    pub trans_bits_len: u64,
    pub cur_gens: u64,
    pub cur_frame: u64,
    pub win_base: u64,
    pub win_size: u64,
    pub table_addr: u64,
    pub heap_start: u64,
    pub heap_end: u64,
    pub tile_gen: u64,
    pub tile_mirrors: u64,
    pub unowned_tiles_gen: u64,
    pub front_epoch: u64,
    pub skip0: u64,
    pub skip1: u64,
    pub skip2: u64,
    pub skip3: u64,
    pub skip_base: u64,
    pub cfg_flags: u32,
    pub pad0: u32,
    pub unowned_granule_ptr: u64,
    pub promote_seen_ptr: u64,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<V5GranuleEntry>() == 16);
    assert!(size_of::<V5PromoteEntry>() == 32);
    assert!(offset_of!(StampV5Cfg, cfg_flags) == 296);
    assert!(offset_of!(StampV5Cfg, unowned_granule_ptr) == 304);
    assert!(offset_of!(StampV5Cfg, promote_seen_ptr) == 312);
    assert!(size_of::<StampV5Cfg>() == 320);
};

unsafe extern "C" {
    fn victory_blood_stamp_v5_scan_fast(
        cfg: *const StampV5Cfg,
        out: *mut StampV5Out,
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
    ) -> u32;

    fn victory_blood_stamp_v5_scan_skip(
        cfg: *const StampV5Cfg,
        out: *mut StampV5Out,
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
    ) -> u32;

    fn victory_blood_stamp_v5_classify_batch(
        table_words_ptr: u64,
        n_slots: u64,
        cfg_flags: u32,
        out_view: *mut u64,
        out_view_len: usize,
        out_zero: *mut u64,
        out_zero_len: usize,
        out_cand: *mut u64,
        out_cand_len: usize,
    ) -> u64;
}

/// Exposes `memo`'s raw `(ctrl, hot, cold, mask)` slices for direct `call_raw_*` callers and tests.
#[inline]
pub fn memo_raw_parts(memo: &BloodStampMemo) -> (&[u8], &[StampHot], &[StampCold], u64) {
    memo.raw_parts()
}

/// Direct reusable-`cfg` entrypoint for `victory_blood_stamp_v5_scan_fast`.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v5_kernel_raw`].
#[inline]
pub unsafe fn call_raw_fast(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    cfg: &StampV5Cfg,
    out: &mut StampV5Out,
) -> bool {
    unsafe {
        victory_blood_stamp_v5_scan_fast(
            cfg, out, ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
        ) == 1
    }
}

/// Direct reusable-`cfg` entrypoint for `victory_blood_stamp_v5_scan_skip`.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v5_kernel_raw`].
#[inline]
pub unsafe fn call_raw_skip(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    cfg: &StampV5Cfg,
    out: &mut StampV5Out,
) -> bool {
    unsafe {
        victory_blood_stamp_v5_scan_skip(
            cfg, out, ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
        ) == 1
    }
}

/// Classifies `1..=512` 32-byte descriptor slots into `view`, `zero`, and `cand` bitmasks.
/// Returns `(scanned_len, stopped_foreign)`.
///
/// # Safety
/// `table_words_ptr` must be readable for `n_slots * 32` bytes.
#[inline]
pub unsafe fn classify_batch(
    table_words_ptr: *const u32,
    n_slots: usize,
    cfg_flags: u32,
    out_view: &mut [u64],
    out_zero: &mut [u64],
    out_cand: &mut [u64],
) -> Option<(usize, bool)> {
    if n_slots == 0 || n_slots > V5_MAX_SLOTS || table_words_ptr.is_null() {
        return None;
    }
    let words = n_slots.div_ceil(64);
    if out_view.len() < words || out_zero.len() < words || out_cand.len() < words {
        return None;
    }
    let packed = unsafe {
        victory_blood_stamp_v5_classify_batch(
            table_words_ptr as u64,
            n_slots as u64,
            cfg_flags,
            out_view.as_mut_ptr(),
            out_view.len(),
            out_zero.as_mut_ptr(),
            out_zero.len(),
            out_cand.as_mut_ptr(),
            out_cand.len(),
        )
    };
    if packed == 0 {
        return None;
    }
    Some(((packed & 0xffff_ffff) as usize, (packed >> 32) != 0))
}

/// Runs Phase 1 (the Blood v5 kernel only) without invoking any Rust renewal callbacks.
///
/// # Safety
/// Same raw pointer invariants as [`crate::stamp_v4::scan_v4_kernel_raw`].
/// When `n_slots > 256`, callers must pass a `cb_buf` of at least 512 entries via
/// [`call_raw_fast`] / [`call_raw_skip`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_v5_kernel_raw(
    memo: &BloodStampMemo,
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
    out_renew_ptr: *mut u32,
    out_renew_cap: usize,
    skip_done: Option<(&[u64; 4], usize)>,
    caches: &V5InlineCaches,
    reval_on: bool,
    frame_on: bool,
    retire_scoped_on: bool,
    cb_buf: &mut std::mem::MaybeUninit<[u64; 256]>,
) -> Option<StampV5Out> {
    if n_slots == 0
        || n_slots > 256
        || out_slow_cap < n_slots
        || (params.cfg_flags & CFG_TABLE_ALIGNED) == 0
        || (params.heap_start != params.heap_end && params.heap_stride != 32)
        || frees_ptr.is_null()
        || key_epochs_ptr.is_null()
        || dirty_bits_ptr.is_null()
        || unindexed_bits_ptr.is_null()
        || table_words_ptr.is_null()
    {
        return None;
    }

    let mut cfg = params.cfg_flags;
    let (skip0, skip1, skip2, skip3, skip_base) = match skip_done {
        Some((bits, base)) => {
            cfg |= V5_CFG_HAS_SKIP;
            (bits[0], bits[1], bits[2], bits[3], base as u64)
        }
        None => (0, 0, 0, 0, 0),
    };
    let can_renew = !out_renew_ptr.is_null() && out_renew_cap != 0;
    if reval_on && can_renew {
        cfg |= V5_CFG_REVAL_TILE;
    }
    if frame_on && can_renew {
        cfg |= V5_CFG_FRAME_INLINE;
    }
    if retire_scoped_on && can_renew {
        cfg |= V5_CFG_RETIRE_SCOPED;
    }
    if caches.v4.host_reval_on {
        cfg |= V5_CFG_HOST_REVAL_ON;
    }
    if caches.v4.promote_off {
        cfg |= V5_CFG_PROMOTE_OFF;
    }
    if caches.v4.promote_check {
        cfg |= V5_CFG_PROMOTE_CHECK;
    }

    let cb_cap = if can_renew { 256 } else { 0 };
    let (ctrl, hot, cold, mask) = memo.raw_parts();
    let cfg_s = StampV5Cfg {
        frees_ptr: frees_ptr as u64,
        key_epochs_ptr: key_epochs_ptr as u64,
        dirty_bits_ptr: dirty_bits_ptr as u64,
        unindexed_bits_ptr: unindexed_bits_ptr as u64,
        trans_bits_ptr: if trans_bits_ptr.is_null() { 0 } else { trans_bits_ptr as u64 },
        table_words_ptr: table_words_ptr as u64,
        out_slow_ptr: out_slow_ptr as u64,
        out_tex_ptr: if out_tex_ptr.is_null() { 0 } else { out_tex_ptr as u64 },
        out_cb_ptr: cb_buf.as_mut_ptr() as u64,
        out_renew_ptr: if can_renew { out_renew_ptr as u64 } else { 0 },
        retired_ptr: caches.v4.retired_ptr as u64,
        unowned_ptr: caches.v4.unowned_ptr as u64,
        miss_v2_ptr: caches.v4.miss_v2_ptr as u64,
        tile_cache_ptr: caches.v4.tile_cache_ptr as u64,
        mask,
        n_slots: n_slots as u64,
        out_slow_cap: out_slow_cap as u64,
        out_tex_cap: if out_tex_ptr.is_null() { 0 } else { out_tex_cap as u64 },
        out_cb_cap: cb_cap as u64,
        out_renew_cap: if can_renew { out_renew_cap as u64 } else { 0 },
        trans_bits_len: if trans_bits_ptr.is_null() { 0 } else { trans_bits_len as u64 },
        cur_gens: params.cur_gens,
        cur_frame: params.cur_frame,
        win_base: params.win_base,
        win_size: params.win_size,
        table_addr: params.table_addr,
        heap_start: params.heap_start,
        heap_end: params.heap_end,
        tile_gen: params.tile_gen,
        tile_mirrors: params.tile_mirrors,
        unowned_tiles_gen: caches.v4.unowned_tiles_gen,
        front_epoch: caches.v4.front_epoch,
        skip0,
        skip1,
        skip2,
        skip3,
        skip_base,
        cfg_flags: cfg,
        pad0: 0,
        unowned_granule_ptr: caches.unowned_granule_ptr as u64,
        promote_seen_ptr: caches.promote_seen_ptr as u64,
    };
    let mut out_s = std::mem::MaybeUninit::<StampV5Out>::uninit();

    let ok = if skip_done.is_none() {
        unsafe {
            victory_blood_stamp_v5_scan_fast(
                &cfg_s, out_s.as_mut_ptr(), ctrl.as_ptr(), ctrl.len(),
                hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
            )
        }
    } else {
        unsafe {
            victory_blood_stamp_v5_scan_skip(
                &cfg_s, out_s.as_mut_ptr(), ctrl.as_ptr(), ctrl.len(),
                hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
            )
        }
    };
    if ok != 1 {
        return None;
    }
    Some(unsafe { out_s.assume_init() })
}

/// Runs the full Blood v5 batch scanner + Phase 2 callbacks.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v5_kernel_raw`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_v5_record_raw<F, G, H>(
    memo: &BloodStampMemo,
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
    out_renew_ptr: *mut u32,
    out_renew_cap: usize,
    skip_done: Option<(&[u64; 4], usize)>,
    caches: &V5InlineCaches,
    reval_on: bool,
    reval_tile: F,
    frame_on: bool,
    renew_frame: G,
    retire_scoped_on: bool,
    reval_gens: H,
) -> Option<(ScanStats, u64, u64)>
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    let mut cb_buf = std::mem::MaybeUninit::<[u64; 256]>::uninit();
    let out = unsafe {
        scan_v5_kernel_raw(
            memo, frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
            trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
            out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
            out_renew_ptr, out_renew_cap, skip_done, caches,
            reval_on, frame_on, retire_scoped_on, &mut cb_buf,
        )
    }?;
    Some(unsafe {
        finish_callbacks(
            memo, params, out, &cb_buf, out_slow_ptr, out_tex_ptr,
            out_renew_ptr, out_renew_cap, reval_on, reval_tile,
            frame_on, renew_frame, retire_scoped_on, reval_gens,
        )
    })
}
