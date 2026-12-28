//! Bindings for the 100%-safe, zero-trap AVX2 Blood v4 kernels in
//! `blood/kernels/stamp_v4.blood`:
//! - `victory_blood_stamp_v4_scan_fast` / `_skip`: register-first `(ctx, out, ctrl, hot, cold)`
//!   ABI with full mixed-heap support (`heap_start != heap_end` via `v4_heap_all_trans` fast
//!   exit + inline `trans_bits` mixed path), inline `retire_scoped` (`retired::CHANGED` +
//!   `UNOWNED` + `misses_v2`), inline 8-slot `TileEntry` revalidation, and packed `u64`
//!   return value (zero `alloca i64`s).
//! - `victory_blood_stamp_v4_low_walk_rec`: lean register-only fast path for the live
//!   `recording == true` low-arena walk (`done0` + `left_mask`, pre-loaded `(old8, old16, old24)`
//!   forwarded into `v4_low_write_slow`).

use crate::low_stamp::{LOW_FL_FREE, LOW_FL_RECORDING, LOW_FL_SWIZZLED, LowStampArgs};
use crate::stamp_hot::{
    HOT_CB_FRAME, HOT_CB_GENS, HOT_CB_HAS_K1, HOT_CB_HAS_KEYS, HOT_CB_I_MASK, HOT_CB_I_SHIFT,
    HOT_CB_KIND0, HOT_CB_SLOT_MASK, HOT_CB_TILE, HOT_CB_VOLATILE,
};
use crate::stamp_memo::{
    BloodStampMemo, CFG_TABLE_ALIGNED, FrameRenewal, RENEW_FRAME_REFRESH, RENEW_FRAME_SHARED,
    RENEW_GENS, RENEW_TILE, RecordedTex, ScanParams, ScanStats, StampCold, StampHot,
};
pub use crate::stamp_v3::{
    StampV3Cfg as StampV4Cfg, StampV3Out as StampV4Out, V3InlineCaches as V4InlineCaches,
    V3_CFG_FRAME_INLINE as V4_CFG_FRAME_INLINE, V3_CFG_HAS_SKIP as V4_CFG_HAS_SKIP,
    V3_CFG_HOST_REVAL_ON as V4_CFG_HOST_REVAL_ON, V3_CFG_PROMOTE_CHECK as V4_CFG_PROMOTE_CHECK,
    V3_CFG_PROMOTE_OFF as V4_CFG_PROMOTE_OFF, V3_CFG_RETIRE_SCOPED as V4_CFG_RETIRE_SCOPED,
    V3_CFG_REVAL_TILE as V4_CFG_REVAL_TILE,
};

unsafe extern "C" {
    fn victory_blood_stamp_v4_scan_fast(
        cfg: *const StampV4Cfg,
        out: *mut StampV4Out,
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
    ) -> u32;

    fn victory_blood_stamp_v4_scan_skip(
        cfg: *const StampV4Cfg,
        out: *mut StampV4Out,
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
    ) -> u32;

    fn victory_blood_stamp_v4_low_walk_rec(args: *mut LowStampArgs) -> u32;
}

/// Direct reusable-`cfg` entrypoint for `victory_blood_stamp_v4_scan_fast`.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v4_record_raw`].
#[inline]
pub unsafe fn call_raw_fast(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    cfg: &StampV4Cfg,
    out: &mut StampV4Out,
) -> bool {
    unsafe {
        victory_blood_stamp_v4_scan_fast(
            cfg, out, ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
        ) == 1
    }
}

/// Direct reusable-`cfg` entrypoint for `victory_blood_stamp_v4_scan_skip`.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v4_record_raw`].
#[inline]
pub unsafe fn call_raw_skip(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    cfg: &StampV4Cfg,
    out: &mut StampV4Out,
) -> bool {
    unsafe {
        victory_blood_stamp_v4_scan_skip(
            cfg, out, ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
        ) == 1
    }
}

/// Executes `victory_blood_stamp_v4_low_walk_rec`.
///
/// # Safety
/// Same invariants as [`crate::low_stamp::walk`].
#[inline]
pub unsafe fn low_walk_rec(args: &mut LowStampArgs) -> bool {
    unsafe { victory_blood_stamp_v4_low_walk_rec(args) == 1 }
}

/// Returns `true` when `args` matches `victory_blood_stamp_v4_low_walk_rec`'s preconditions.
#[inline]
pub fn low_walk_rec_eligible(args: &LowStampArgs) -> bool {
    args.span_len == 1
        && args.max_slots <= 64
        && (args.flags & (LOW_FL_SWIZZLED | LOW_FL_RECORDING | LOW_FL_FREE))
            == (LOW_FL_RECORDING | LOW_FL_FREE)
}

/// Runs the Blood v4 batch scanner across BOTH non-heap and mixed-heap tables
/// (`heap_start != heap_end` with `trans_bits_ptr`/`trans_bits_len`), with inline
/// `retire_scoped` and 8-slot `TileEntry` renewals.
///
/// # Safety
/// Same raw pointer invariants as [`crate::stamp_v3::scan_v3_record_raw`], plus when
/// `trans_bits_ptr` is non-null it must be readable for `trans_bits_len` `u64` words.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_v4_record_raw<F, G, H>(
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
    caches: &V4InlineCaches,
    reval_on: bool,
    mut reval_tile: F,
    frame_on: bool,
    mut renew_frame: G,
    retire_scoped_on: bool,
    mut reval_gens: H,
) -> Option<(ScanStats, u64, u64)>
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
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
            cfg |= V4_CFG_HAS_SKIP;
            (bits[0], bits[1], bits[2], bits[3], base as u64)
        }
        None => (0, 0, 0, 0, 0),
    };
    let can_renew = !out_renew_ptr.is_null() && out_renew_cap != 0;
    if reval_on && can_renew {
        cfg |= V4_CFG_REVAL_TILE;
    }
    if frame_on && can_renew {
        cfg |= V4_CFG_FRAME_INLINE;
    }
    if retire_scoped_on && can_renew {
        cfg |= V4_CFG_RETIRE_SCOPED;
    }
    if caches.host_reval_on {
        cfg |= V4_CFG_HOST_REVAL_ON;
    }
    if caches.promote_off {
        cfg |= V4_CFG_PROMOTE_OFF;
    }
    if caches.promote_check {
        cfg |= V4_CFG_PROMOTE_CHECK;
    }

    let mut cb_buf = std::mem::MaybeUninit::<[u64; 256]>::uninit();
    let cb_cap = if can_renew { 256 } else { 0 };
    let (ctrl, hot, cold, mask) = memo.raw_parts();
    let hot_ptr = hot.as_ptr();
    let hot_len = hot.len();
    let cold_ptr = cold.as_ptr();
    let cold_len = cold.len();

    let cfg_s = StampV4Cfg {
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
        retired_ptr: caches.retired_ptr as u64,
        unowned_ptr: caches.unowned_ptr as u64,
        miss_v2_ptr: caches.miss_v2_ptr as u64,
        tile_cache_ptr: caches.tile_cache_ptr as u64,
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
        unowned_tiles_gen: caches.unowned_tiles_gen,
        front_epoch: caches.front_epoch,
        skip0,
        skip1,
        skip2,
        skip3,
        skip_base,
        cfg_flags: cfg,
        pad0: 0,
    };
    let mut out_s = std::mem::MaybeUninit::<StampV4Out>::uninit();

    let ok = if skip_done.is_none() {
        unsafe {
            victory_blood_stamp_v4_scan_fast(
                &cfg_s, out_s.as_mut_ptr(), ctrl.as_ptr(), ctrl.len(),
                hot_ptr, hot_len, cold_ptr, cold_len,
            )
        }
    } else {
        unsafe {
            victory_blood_stamp_v4_scan_skip(
                &cfg_s, out_s.as_mut_ptr(), ctrl.as_ptr(), ctrl.len(),
                hot_ptr, hot_len, cold_ptr, cold_len,
            )
        }
    };
    if ok != 1 {
        return None;
    }
    let out = unsafe { out_s.assume_init() };

    let scanned_len = out.out_scanned_len as usize;
    let mut slow_count = out.out_slow_count as usize;
    let mut hits = out.out_hits;
    let mut kind0_hits = out.out_kind0_hits;
    let zeros = out.out_zeros;
    let stopped_foreign = out.out_stopped_foreign != 0;
    let mut tex_count = out.out_tex_count as usize;
    let cb_count = out.out_cb_count as usize;
    let mut renew_count = out.out_renew_count as usize;
    let mut tile_revalidated = out.out_tile_inline;
    let mut retire_scoped = out.out_retire_inline;
    let mut note_stamps = out.out_note_stamps;
    let mut note_bytes = out.out_note_bytes;
    let mut frame_refreshed = 0u64;
    let mut frame_shared = 0u64;

    if cb_count != 0 {
        let recording = (params.cfg_flags & crate::stamp_memo::CFG_RECORDING) != 0;
        let cur_frame = params.cur_frame;
        let mut need_sort_slow = false;
        let cb_ptr = cb_buf.as_ptr().cast::<u64>();
        for idx in 0..cb_count {
            let item = unsafe { *cb_ptr.add(idx) };
            let slot = (item & HOT_CB_SLOT_MASK) as usize;
            let table_i = ((item >> HOT_CB_I_SHIFT) & HOT_CB_I_MASK) as u32;
            let need_tile = (item & HOT_CB_TILE) != 0;
            let need_gens = (item & HOT_CB_GENS) != 0;
            let need_frame = (item & HOT_CB_FRAME) != 0;
            let is_kind0 = (item & HOT_CB_KIND0) != 0;
            let has_keys = (item & HOT_CB_HAS_KEYS) != 0;
            let has_k1 = (item & HOT_CB_HAS_K1) != 0;
            let need_renew = usize::from(need_tile) + usize::from(need_gens) + usize::from(need_frame);

            let (e, c) = unsafe { (&*hot_ptr.add(slot), &*cold_ptr.add(slot)) };
            let mut valid = renew_count + need_renew <= out_renew_cap;
            if valid && reval_on && need_tile {
                valid = reval_tile(e.target, u64::from(e.size), e.dev);
            }
            let mut frame_action = FrameRenewal::None;
            if valid && frame_on && need_frame {
                frame_action = renew_frame(e, c, cur_frame);
                valid = frame_action != FrameRenewal::None;
            }
            if valid && retire_scoped_on && need_gens {
                valid = reval_gens(e, c);
            }

            if valid {
                if need_tile {
                    unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | RENEW_TILE };
                    renew_count += 1;
                    tile_revalidated += 1;
                }
                if need_gens {
                    unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | RENEW_GENS };
                    renew_count += 1;
                    retire_scoped += 1;
                    note_stamps += 1;
                    note_bytes += u64::from(e.size);
                }
                if frame_action != FrameRenewal::None {
                    let tag = match frame_action {
                        FrameRenewal::Refresh => {
                            frame_refreshed += 1;
                            RENEW_FRAME_REFRESH
                        }
                        FrameRenewal::Shared => {
                            frame_shared += 1;
                            RENEW_FRAME_SHARED
                        }
                        FrameRenewal::None => unreachable!(),
                    };
                    unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | tag };
                    renew_count += 1;
                }
                if recording && has_keys {
                    let volatile = u32::from((item & HOT_CB_VOLATILE) != 0);
                    unsafe {
                        *out_tex_ptr.add(tex_count) = RecordedTex {
                            key: c.key0,
                            epoch: e.epoch0,
                            volatile,
                        };
                        tex_count += 1;
                        if has_k1 {
                            *out_tex_ptr.add(tex_count) = RecordedTex {
                                key: c.key1,
                                epoch: e.epoch1,
                                volatile,
                            };
                            tex_count += 1;
                        }
                    }
                }
                hits += 1;
                if is_kind0 {
                    kind0_hits += 1;
                }
            } else {
                unsafe { *out_slow_ptr.add(slow_count) = table_i };
                slow_count += 1;
                need_sort_slow = true;
            }
        }
        if need_sort_slow && slow_count > 1 {
            let slow_slice = unsafe { std::slice::from_raw_parts_mut(out_slow_ptr, slow_count) };
            slow_slice.sort_unstable();
        }
    }

    Some((
        ScanStats {
            scanned_len,
            slow_count,
            hits,
            kind0_hits,
            zeros,
            stopped_foreign,
            tex_count,
            renew_count,
            tile_revalidated,
            retire_scoped,
            frame_refreshed,
            frame_shared,
        },
        note_stamps,
        note_bytes,
    ))
}

#[cfg(test)]
#[path = "stamp_v4_tests.rs"]
mod tests;
