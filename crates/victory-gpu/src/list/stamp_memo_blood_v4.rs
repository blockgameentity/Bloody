//! Default-ON AVX2+BMI1+BMI2 Blood v4 dispatcher (`blood/kernels/stamp_v4.blood`)
//! for `stamp_table_with_fill` (BOTH non-heap and mixed-heap live tables!) and
//! `stamp_cbv::low_blood`.
//! Escape hatch: `VICTORY_BLOOD_STAMP_V4=0|off|false`.

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_TABLE_ALIGNED, FrameRenewal, RecordedTex, ScanParams, ScanStats,
    StampCold, StampHot,
};
use victory_blood::stamp_v4::V4InlineCaches;

use super::super::{address, retired};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_BLOOD_STAMP_V4` on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

#[inline]
fn has_avx2_bmi() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether `VICTORY_BLOOD_STAMP_V4` (default ON on AVX2+BMI1+BMI2 CPUs) is enabled.
/// `VICTORY_BLOOD_STAMP_V4=0|off|false` disables and falls back to v3/v2/Rust.
#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on && has_avx2_bmi();
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let off = std::env::var("VICTORY_BLOOD_STAMP_V4")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
    let on = !off && has_avx2_bmi();
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Dispatches through Blood v4 for ALL 8B-aligned tables (non-heap AND mixed-heap!),
/// falling back to `v3::scan_record_dispatch_v3` only when `VICTORY_BLOOD_STAMP_V4=0`
/// or the CPU lacks AVX2+BMI1+BMI2 or the table is unaligned.
///
/// # Safety
/// Same raw pointer invariants as [`super::v3::scan_record_dispatch_v3`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn scan_record_dispatch_v4<F, G, H>(
    table: &mut BloodStampMemo,
    frees_ptr: *const u32,
    key_epochs_ptr: *const u32,
    dirty_bits_ptr: *const u64,
    unindexed_bits_ptr: *const u64,
    tb_ptr: *const u64,
    tb_len: usize,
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
    use_reval: bool,
    mut reval_tile: F,
    use_frame: bool,
    mut renew_frame: G,
    retire_scoped_on: bool,
    mut reval_gens: H,
) -> (Option<ScanStats>, bool)
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    if enabled()
        && (params.cfg_flags & CFG_TABLE_ALIGNED) != 0
        && (params.heap_start == params.heap_end || params.heap_stride == 32)
    {
        let retired_ptr = if retire_scoped_on && retired::enabled() {
            retired::changed_ptr()
        } else {
            std::ptr::null()
        };
        let host_reval_on = retire_scoped_on && address::host_reval_enabled();
        let mut cb_buf = std::mem::MaybeUninit::<[u64; 256]>::uninit();
        let out = address::with_unowned_snapshot(|unowned_ptr, unowned_tiles_gen| {
            crate::phys::vram_tiles::with_stamp_v3_caches(
                |tile_cache_ptr, miss_v2_ptr, front_epoch, promote_off, promote_check| {
                    let caches = V4InlineCaches {
                        retired_ptr,
                        unowned_ptr,
                        unowned_tiles_gen,
                        miss_v2_ptr,
                        front_epoch,
                        tile_cache_ptr,
                        host_reval_on,
                        promote_off,
                        promote_check,
                    };
                    unsafe {
                        victory_blood::stamp_v4::scan_v4_kernel_raw(
                            table,
                            frees_ptr,
                            key_epochs_ptr,
                            dirty_bits_ptr,
                            unindexed_bits_ptr,
                            tb_ptr,
                            tb_len,
                            table_words_ptr,
                            n_slots,
                            params,
                            out_slow_ptr,
                            out_slow_cap,
                            out_tex_ptr,
                            out_tex_cap,
                            out_renew_ptr,
                            out_renew_cap,
                            skip_done,
                            &caches,
                            use_reval,
                            use_frame,
                            retire_scoped_on,
                            &mut cb_buf,
                        )
                    }
                },
            )
        });
        if let Some(out) = out {
            let (stats, note_cnt, note_bytes) = unsafe {
                victory_blood::stamp_v4::finish_callbacks(
                    table,
                    params,
                    out,
                    &cb_buf,
                    out_slow_ptr,
                    out_tex_ptr,
                    out_renew_ptr,
                    out_renew_cap,
                    use_reval,
                    &mut reval_tile,
                    use_frame,
                    &mut renew_frame,
                    retire_scoped_on,
                    &mut reval_gens,
                )
            };
            if note_cnt != 0 {
                crate::placement::note_stamps(note_cnt, note_bytes);
            }
            return (Some(stats), true);
        }
    }
    unsafe {
        super::v3::scan_record_dispatch_v3(
            table,
            frees_ptr,
            key_epochs_ptr,
            dirty_bits_ptr,
            unindexed_bits_ptr,
            tb_ptr,
            tb_len,
            table_words_ptr,
            n_slots,
            params,
            out_slow_ptr,
            out_slow_cap,
            out_tex_ptr,
            out_tex_cap,
            out_renew_ptr,
            out_renew_cap,
            skip_done,
            use_reval,
            reval_tile,
            use_frame,
            renew_frame,
            retire_scoped_on,
            reval_gens,
        )
    }
}
