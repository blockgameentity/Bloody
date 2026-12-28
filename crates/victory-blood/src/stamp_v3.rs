//! Bindings for the 100%-safe, zero-trap AVX2 Blood v3 kernels in
//! `blood/kernels/stamp_v3.blood`:
//! - `victory_blood_stamp_v3_scan_fast` / `_skip`: compact single-struct context ABI
//!   with inline `retire_scoped` (`retired::CHANGED` + `UNOWNED` + `misses_v2`) and
//!   inline 8-slot `TileEntry` revalidation (updating `hot[slot].gens` and
//!   `cold[slot].tile_gen` directly in place).
//! - `victory_blood_stamp_v3_low_walk_rec`: lean register-only fast path for the
//!   live `recording == true` low-arena walk (`span_len == 1 && max_slots <= 64`).

use crate::low_stamp::{LOW_FL_FREE, LOW_FL_RECORDING, LOW_FL_SWIZZLED, LowStampArgs};
use crate::stamp_hot::{HOT_CB_HAS_K1, HOT_CB_HAS_KEYS, HOT_CB_I_MASK, HOT_CB_I_SHIFT, HOT_CB_KIND0, HOT_CB_SLOT_MASK, HOT_CB_TILE, HOT_CB_GENS, HOT_CB_FRAME, HOT_CB_VOLATILE};
use crate::stamp_memo::{
    BloodStampMemo, CFG_TABLE_ALIGNED, FrameRenewal, RENEW_FRAME_REFRESH, RENEW_FRAME_SHARED,
    RENEW_GENS, RENEW_TILE, RecordedTex, ScanParams, ScanStats, StampCold, StampHot,
};

pub const V3_CFG_HAS_SKIP: u32 = 512;
pub const V3_CFG_REVAL_TILE: u32 = 1024;
pub const V3_CFG_FRAME_INLINE: u32 = 2048;
pub const V3_CFG_RETIRE_SCOPED: u32 = 4096;
pub const V3_CFG_PROMOTE_CHECK: u32 = 16384;
pub const V3_CFG_PROMOTE_OFF: u32 = 32768;
pub const V3_CFG_HOST_REVAL_ON: u32 = 65536;

/// Shared `#[repr(C)]` layout matching `stamp_memo_address::Unowned` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct V3UnownedEntry {
    pub target: u64,
    pub want: u64,
    pub tiles_gen: u64,
}

/// Shared `#[repr(C)]` layout matching `vram_tiles_stamp::MissEntry` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct V3MissEntry {
    pub page: u64,
    pub tiles_gen: u64,
    pub frame_tagged: u64,
    pub skip_epoch: u64,
}

/// Shared `#[repr(C)]` layout matching `vram_tiles_stamp::TileEntry` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct V3TileEntry {
    pub tiles_gen: u64,
    pub lo: u64,
    pub end: u64,
    pub base_dev: u64,
}

/// Optional inline renewal snapshots passed into [`scan_v3_record_raw`].
#[derive(Clone, Copy, Default)]
pub struct V3InlineCaches {
    pub retired_ptr: *const u64,
    pub unowned_ptr: *const V3UnownedEntry,
    pub unowned_tiles_gen: u64,
    pub miss_v2_ptr: *const V3MissEntry,
    pub front_epoch: u64,
    pub tile_cache_ptr: *const V3TileEntry,
    pub host_reval_on: bool,
    pub promote_off: bool,
    pub promote_check: bool,
}

/// Read-only configuration block matching `kernels::StampV3Cfg` (304 bytes).
/// Passed immutably so Blood marks it `readonly noalias nonnull` for LLVM hoisting.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct StampV3Cfg {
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
}

/// Write-only output block matching `kernels::StampV3Out` (104 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct StampV3Out {
    pub out_scanned_len: u64,
    pub out_slow_count: u64,
    pub out_hits: u64,
    pub out_kind0_hits: u64,
    pub out_zeros: u64,
    pub out_stopped_foreign: u64,
    pub out_tex_count: u64,
    pub out_cb_count: u64,
    pub out_renew_count: u64,
    pub out_retire_inline: u64,
    pub out_tile_inline: u64,
    pub out_note_stamps: u64,
    pub out_note_bytes: u64,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<V3UnownedEntry>() == 24);
    assert!(size_of::<V3MissEntry>() == 32);
    assert!(size_of::<V3TileEntry>() == 32);
    assert!(offset_of!(StampV3Cfg, out_renew_ptr) == 72);
    assert!(offset_of!(StampV3Cfg, cfg_flags) == 296);
    assert!(size_of::<StampV3Cfg>() == 304);
    assert!(offset_of!(StampV3Out, out_note_bytes) == 96);
    assert!(size_of::<StampV3Out>() == 104);
};

unsafe extern "C" {
    fn victory_blood_stamp_v3_scan_fast(
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
        cfg: *const StampV3Cfg,
        out: *mut StampV3Out,
    ) -> u32;

    fn victory_blood_stamp_v3_scan_skip(
        ctrl: *const u8,
        ctrl_len: usize,
        hot: *const StampHot,
        hot_len: usize,
        cold: *const StampCold,
        cold_len: usize,
        cfg: *const StampV3Cfg,
        out: *mut StampV3Out,
    ) -> u32;

    fn victory_blood_stamp_v3_low_walk_rec(args: *mut LowStampArgs) -> u32;
}

/// Direct reusable-`cfg` entrypoint for benchmarking/TLS caching (avoids re-zeroing
/// unchanged pointer fields across consecutive tables).
///
/// # Safety
/// Same raw pointer invariants as [`scan_v3_record_raw`].
#[inline]
pub unsafe fn call_raw_fast(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    cfg: &StampV3Cfg,
    out: &mut StampV3Out,
) -> bool {
    unsafe {
        victory_blood_stamp_v3_scan_fast(
            ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(), cfg, out,
        ) == 1
    }
}

/// Direct reusable-`cfg` entrypoint for `victory_blood_stamp_v3_scan_skip`.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v3_record_raw`].
#[inline]
pub unsafe fn call_raw_skip(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    cfg: &StampV3Cfg,
    out: &mut StampV3Out,
) -> bool {
    unsafe {
        victory_blood_stamp_v3_scan_skip(
            ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(), cfg, out,
        ) == 1
    }
}

/// Executes `victory_blood_stamp_v3_low_walk_rec` for the live `recording == true`
/// single-span, `max_slots <= 64`, `free && !swizzled` case.
///
/// # Safety
/// Same invariants as [`crate::low_stamp::walk`].
#[inline]
pub unsafe fn low_walk_rec(args: &mut LowStampArgs) -> bool {
    let ok = unsafe { victory_blood_stamp_v3_low_walk_rec(args) };
    ok == 1
}

/// Returns `true` when `args` matches `victory_blood_stamp_v3_low_walk_rec`'s preconditions.
#[inline]
pub fn low_walk_rec_eligible(args: &LowStampArgs) -> bool {
    args.span_len == 1
        && args.max_slots <= 64
        && (args.flags & (LOW_FL_SWIZZLED | LOW_FL_RECORDING | LOW_FL_FREE))
            == (LOW_FL_RECORDING | LOW_FL_FREE)
}

/// Runs Phase 1 (the Blood v3 kernel only) without invoking any Rust renewal callbacks.
/// Callers holding TLS `RefCell` guards for `caches` must drop those guards before calling
/// [`finish_callbacks`] so renewal callbacks can borrow TLS caches mutably.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v3_record_raw`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_v3_kernel_raw(
    memo: &BloodStampMemo,
    frees_ptr: *const u32,
    key_epochs_ptr: *const u32,
    dirty_bits_ptr: *const u64,
    unindexed_bits_ptr: *const u64,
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
    caches: &V3InlineCaches,
    reval_on: bool,
    frame_on: bool,
    retire_scoped_on: bool,
    cb_buf: &mut std::mem::MaybeUninit<[u64; 256]>,
) -> Option<StampV3Out> {
    if n_slots == 0
        || n_slots > 256
        || out_slow_cap < n_slots
        || params.heap_start != params.heap_end
        || (params.cfg_flags & CFG_TABLE_ALIGNED) == 0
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
            cfg |= V3_CFG_HAS_SKIP;
            (bits[0], bits[1], bits[2], bits[3], base as u64)
        }
        None => (0, 0, 0, 0, 0),
    };
    let can_renew = !out_renew_ptr.is_null() && out_renew_cap != 0;
    if reval_on && can_renew {
        cfg |= V3_CFG_REVAL_TILE;
    }
    if frame_on && can_renew {
        cfg |= V3_CFG_FRAME_INLINE;
    }
    if retire_scoped_on && can_renew {
        cfg |= V3_CFG_RETIRE_SCOPED;
    }
    if caches.host_reval_on {
        cfg |= V3_CFG_HOST_REVAL_ON;
    }
    if caches.promote_off {
        cfg |= V3_CFG_PROMOTE_OFF;
    }
    if caches.promote_check {
        cfg |= V3_CFG_PROMOTE_CHECK;
    }

    let cb_cap = if can_renew { 256 } else { 0 };
    let (ctrl, hot, cold, mask) = memo.raw_parts();
    let cfg_s = StampV3Cfg {
        frees_ptr: frees_ptr as u64,
        key_epochs_ptr: key_epochs_ptr as u64,
        dirty_bits_ptr: dirty_bits_ptr as u64,
        unindexed_bits_ptr: unindexed_bits_ptr as u64,
        trans_bits_ptr: 0,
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
        trans_bits_len: 0,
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
    let mut out_s = std::mem::MaybeUninit::<StampV3Out>::uninit();

    let ok = if skip_done.is_none() {
        unsafe {
            victory_blood_stamp_v3_scan_fast(
                ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
                &cfg_s, out_s.as_mut_ptr(),
            )
        }
    } else {
        unsafe {
            victory_blood_stamp_v3_scan_skip(
                ctrl.as_ptr(), ctrl.len(), hot.as_ptr(), hot.len(), cold.as_ptr(), cold.len(),
                &cfg_s, out_s.as_mut_ptr(),
            )
        }
    };
    if ok != 1 {
        return None;
    }
    Some(unsafe { out_s.assume_init() })
}

/// Runs Phase 2 (Rust renewal callbacks over `cb_buf[..out.out_cb_count]`) for both v3 and v4
/// after any TLS `RefCell` guards used during Phase 1 have been released.
///
/// # Safety
/// `out` and `cb_buf` must come from a successful [`scan_v3_kernel_raw`] or
/// [`crate::stamp_v4::scan_v4_kernel_raw`] call on the same `memo` and output buffers.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn finish_callbacks<F, G, H>(
    memo: &BloodStampMemo,
    params: &ScanParams,
    out: StampV3Out,
    cb_buf: &std::mem::MaybeUninit<[u64; 256]>,
    out_slow_ptr: *mut u32,
    out_tex_ptr: *mut RecordedTex,
    out_renew_ptr: *mut u32,
    out_renew_cap: usize,
    reval_on: bool,
    mut reval_tile: F,
    frame_on: bool,
    mut renew_frame: G,
    retire_scoped_on: bool,
    mut reval_gens: H,
) -> (ScanStats, u64, u64)
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    let (_, hot, cold, _) = memo.raw_parts();
    let hot_ptr = hot.as_ptr();
    let cold_ptr = cold.as_ptr();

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

    (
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
    )
}

/// Runs the Blood v3 batch scanner with inline `retire_scoped` and 8-slot `TileEntry`
/// renewals directly on `memo`'s hot/cold tables.
///
/// # Safety
/// Same raw pointer invariants as [`scan_v3_kernel_raw`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_v3_record_raw<F, G, H>(
    memo: &BloodStampMemo,
    frees_ptr: *const u32,
    key_epochs_ptr: *const u32,
    dirty_bits_ptr: *const u64,
    unindexed_bits_ptr: *const u64,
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
    caches: &V3InlineCaches,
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
        scan_v3_kernel_raw(
            memo, frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
            table_words_ptr, n_slots, params, out_slow_ptr, out_slow_cap,
            out_tex_ptr, out_tex_cap, out_renew_ptr, out_renew_cap,
            skip_done, caches, reval_on, frame_on, retire_scoped_on, &mut cb_buf,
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

#[cfg(test)]
#[path = "stamp_v3_tests.rs"]
mod tests;
