//! Bindings for the 100%-safe, zero-trap AVX2 Blood kernel
//! `blood/kernels/stamp_hot.blood` (`victory_blood_stamp_hot_scan`).
//!
//! Replaces the Rust `BloodStampMemo::scan_batch_record_inner` loop on the live
//! `stamp_table_with_fill` path while preserving bit-exact parity across all
//! flags (`CFG_TITLE_FAST`, `skip_done`, `REVAL_TILE`, `FRAME_INLINE`,
//! `RETIRE_SCOPED`, `TAG_RENEW`, `heap_active`, `trans_bits`, `dirty_filter`,
//! `track_unindexed`, `kind0`).

use crate::stamp_memo::{
    BloodStampMemo, DIRTY_WORDS, EPOCH_LEN, FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_KIND0,
    FLAG_VOLATILE, FREES_LEN, FrameRenewal, RENEW_FRAME_REFRESH, RENEW_FRAME_SHARED, RENEW_GENS,
    RENEW_TILE, RecordedTex, ScanParams, ScanStats, StampCold, StampHot, UNINDEXED_WORDS,
};

pub const HOT_CFG_HAS_SKIP: u32 = 512;
pub const HOT_CFG_REVAL_TILE: u32 = 1024;
pub const HOT_CFG_FRAME_INLINE: u32 = 2048;
pub const HOT_CFG_RETIRE_SCOPED: u32 = 4096;
pub const HOT_CFG_TAG_RENEW: u32 = 8192;

pub const HOT_CB_SLOT_MASK: u64 = (1u64 << 28) - 1;
pub const HOT_CB_I_SHIFT: u32 = 28;
pub const HOT_CB_I_MASK: u64 = 0xff;
pub const HOT_CB_TILE: u64 = 1u64 << 36;
pub const HOT_CB_GENS: u64 = 1u64 << 37;
pub const HOT_CB_FRAME: u64 = 1u64 << 38;
pub const HOT_CB_KIND0: u64 = 1u64 << 39;
pub const HOT_CB_HAS_KEYS: u64 = 1u64 << 40;
pub const HOT_CB_HAS_K1: u64 = 1u64 << 41;
pub const HOT_CB_VOLATILE: u64 = 1u64 << 42;

/// Shared `#[repr(C)]` layout with `kernels::HotScanParams` in `blood/kernels/stamp_hot.blood`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct HotScanParams {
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
    pub skip0: u64,
    pub skip1: u64,
    pub skip2: u64,
    pub skip3: u64,
    pub skip_base: u64,
    pub cfg_flags: u32,
    pub pad: u32,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<HotScanParams>() == 128);
    assert!(offset_of!(HotScanParams, tile_gen) == 64);
    assert!(offset_of!(HotScanParams, skip0) == 80);
    assert!(offset_of!(HotScanParams, skip_base) == 112);
    assert!(offset_of!(HotScanParams, cfg_flags) == 120);
};

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_stamp_hot_scan(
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
        params: *const HotScanParams,
        out_slow: *mut u32,
        out_slow_len: usize,
        out_tex: *mut RecordedTex,
        out_tex_len: usize,
        out_cb: *mut u64,
        out_cb_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_stamp_hot_scan_fast(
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
        table_words: *const u32,
        table_words_len: usize,
        params: *const HotScanParams,
        out_slow: *mut u32,
        out_slow_len: usize,
        out_tex: *mut RecordedTex,
        out_tex_len: usize,
        out_cb: *mut u64,
        out_cb_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_stamp_hot_scan_skip(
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
        table_words: *const u32,
        table_words_len: usize,
        params: *const HotScanParams,
        out_slow: *mut u32,
        out_slow_len: usize,
        out_tex: *mut RecordedTex,
        out_tex_len: usize,
        out_cb: *mut u64,
        out_cb_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;
}

/// Calls the Blood `victory_blood_stamp_hot_scan` kernel and resolves any pending
/// inline-renewal callbacks (`REVAL_TILE`, `FRAME_INLINE`, `RETIRE_SCOPED`) with
/// direct slot indexing (zero hash re-probe).
///
/// # Safety
/// Same raw pointer readability/writability requirements as
/// [`BloodStampMemo::scan_batch_record_fast_skip_v2_raw`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_hot_record_raw<F, G, H>(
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
    reval_on: bool,
    mut reval_tile: F,
    frame_on: bool,
    mut renew_frame: G,
    retire_scoped_on: bool,
    mut reval_gens: H,
) -> Option<ScanStats>
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    if n_slots == 0
        || n_slots > 256
        || out_slow_cap < n_slots
        || frees_ptr.is_null()
        || key_epochs_ptr.is_null()
        || dirty_bits_ptr.is_null()
        || unindexed_bits_ptr.is_null()
        || table_words_ptr.is_null()
    {
        return None;
    }

    let mut cfg = params.cfg_flags | HOT_CFG_TAG_RENEW;
    let (skip0, skip1, skip2, skip3, skip_base) = match skip_done {
        Some((bits, base)) => {
            cfg |= HOT_CFG_HAS_SKIP;
            (bits[0], bits[1], bits[2], bits[3], base as u64)
        }
        None => (0, 0, 0, 0, 0),
    };
    let can_renew = !out_renew_ptr.is_null() && out_renew_cap != 0;
    if reval_on && can_renew {
        cfg |= HOT_CFG_REVAL_TILE;
    }
    if frame_on && can_renew {
        cfg |= HOT_CFG_FRAME_INLINE;
    }
    if retire_scoped_on && can_renew {
        cfg |= HOT_CFG_RETIRE_SCOPED;
    }

    let hp = HotScanParams {
        cur_gens: params.cur_gens,
        cur_frame: params.cur_frame,
        win_base: params.win_base,
        win_size: params.win_size,
        table_addr: params.table_addr,
        heap_start: params.heap_start,
        heap_end: params.heap_end,
        heap_stride: params.heap_stride,
        tile_gen: params.tile_gen,
        tile_mirrors: params.tile_mirrors,
        skip0,
        skip1,
        skip2,
        skip3,
        skip_base,
        cfg_flags: cfg,
        pad: 0,
    };

    let (tb_ptr, tb_len) = if trans_bits_ptr.is_null() {
        (std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const(), 0)
    } else {
        (trans_bits_ptr, trans_bits_len)
    };
    let (tex_ptr, tex_cap) = if out_tex_ptr.is_null() {
        (std::ptr::NonNull::<RecordedTex>::dangling().as_ptr(), 0)
    } else {
        (out_tex_ptr, out_tex_cap)
    };

    let mut cb_buf = std::mem::MaybeUninit::<[u64; 256]>::uninit();
    let cb_cap = if can_renew { 256 } else { 0 };
    let mut stats_raw = std::mem::MaybeUninit::<[u64; 8]>::uninit();
    let (ctrl, hot, cold, mask) = memo.raw_parts();

    let no_heap_aligned = params.heap_start == params.heap_end
        && (cfg & crate::stamp_memo::CFG_TABLE_ALIGNED) != 0;
    // SAFETY: caller upholds raw pointer guarantees; all three kernels initialize
    // all 8 `stats_raw` entries, `out_slow_ptr[..slow_count]`, `out_tex_ptr[..tex_count]`, and
    // `cb_buf[..cb_count]` before returning 1.
    let ok = if no_heap_aligned {
        let f = if skip_done.is_none() {
            victory_blood_stamp_hot_scan_fast
        } else {
            victory_blood_stamp_hot_scan_skip
        };
        unsafe {
            f(
                ctrl.as_ptr(),
                ctrl.len(),
                hot.as_ptr(),
                hot.len(),
                cold.as_ptr(),
                cold.len(),
                mask,
                frees_ptr,
                FREES_LEN,
                key_epochs_ptr,
                EPOCH_LEN,
                dirty_bits_ptr,
                DIRTY_WORDS,
                unindexed_bits_ptr,
                UNINDEXED_WORDS,
                table_words_ptr,
                n_slots * 8,
                &hp as *const HotScanParams,
                out_slow_ptr,
                out_slow_cap,
                tex_ptr,
                tex_cap,
                cb_buf.as_mut_ptr().cast::<u64>(),
                cb_cap,
                stats_raw.as_mut_ptr().cast::<u64>(),
                8,
            )
        }
    } else {
        unsafe {
            victory_blood_stamp_hot_scan(
                ctrl.as_ptr(),
                ctrl.len(),
                hot.as_ptr(),
                hot.len(),
                cold.as_ptr(),
                cold.len(),
                mask,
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
                &hp as *const HotScanParams,
                out_slow_ptr,
                out_slow_cap,
                tex_ptr,
                tex_cap,
                cb_buf.as_mut_ptr().cast::<u64>(),
                cb_cap,
                stats_raw.as_mut_ptr().cast::<u64>(),
                8,
            )
        }
    };
    if ok != 1 {
        return None;
    }

    // SAFETY: kernel initialized all 8 entries on returning 1.
    let st = unsafe { stats_raw.assume_init() };
    let scanned_len = st[0] as usize;
    let mut slow_count = st[1] as usize;
    let mut hits = st[2];
    let mut kind0_hits = st[3];
    let zeros = st[4];
    let stopped_foreign = st[5] != 0;
    let mut tex_count = st[6] as usize;
    let cb_count = st[7] as usize;

    let mut renew_count = 0usize;
    let mut tile_revalidated = 0u64;
    let mut retire_scoped = 0u64;
    let mut frame_refreshed = 0u64;
    let mut frame_shared = 0u64;

    if cb_count != 0 {
        let recording = (params.cfg_flags & crate::stamp_memo::CFG_RECORDING) != 0;
        let cur_frame = params.cur_frame;
        let mut need_sort_slow = false;
        let cb_ptr = cb_buf.as_ptr().cast::<u64>();
        for idx in 0..cb_count {
            // SAFETY: kernel initialized `cb_buf[..cb_count]`.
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

            // SAFETY: `slot` came from Blood's masked probe (`<= mask < hot.len() == cold.len()`).
            let (e, c) = unsafe { (hot.get_unchecked(slot), cold.get_unchecked(slot)) };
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
                    // SAFETY: `renew_count + need_renew <= out_renew_cap` checked above.
                    unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | RENEW_TILE };
                    renew_count += 1;
                    tile_revalidated += 1;
                }
                if need_gens {
                    unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | RENEW_GENS };
                    renew_count += 1;
                    retire_scoped += 1;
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
                    // SAFETY: Blood reserved `need_tex` slots in `out_tex_cap`.
                    unsafe {
                        *tex_ptr.add(tex_count) = RecordedTex {
                            key: c.key0,
                            epoch: e.epoch0,
                            volatile,
                        };
                        tex_count += 1;
                        if has_k1 {
                            *tex_ptr.add(tex_count) = RecordedTex {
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
                // SAFETY: `slow_count < n_slots <= out_slow_cap` since every `i` enters at most once.
                unsafe { *out_slow_ptr.add(slow_count) = table_i };
                slow_count += 1;
                need_sort_slow = true;
            }
        }
        if need_sort_slow && slow_count > 1 {
            // SAFETY: `out_slow_ptr[..slow_count]` are initialized.
            unsafe { std::slice::from_raw_parts_mut(out_slow_ptr, slow_count).sort_unstable() };
        }
    }

    // Touch unused constants so clippy/unused warnings stay clean.
    let _ = (FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_KIND0, FLAG_VOLATILE);

    Some(ScanStats {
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
    })
}

#[cfg(test)]
#[path = "stamp_hot_tests.rs"]
mod tests;
