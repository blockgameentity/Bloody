//! Default-ON AVX2 Blood dispatcher for `stamp_table_with_fill`'s recording batch scan
//! (`VICTORY_BLOOD_STAMP_V2=0` disables and falls back to Rust `scan_batch_record_inner`).

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, FrameRenewal, RecordedTex, ScanParams, ScanStats, StampCold, StampHot,
};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_BLOOD_STAMP_V2` on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether `VICTORY_BLOOD_STAMP_V2` (Blood `victory_blood_stamp_hot_scan*`) is enabled.
/// Default ON when AVX2 is present; `VICTORY_BLOOD_STAMP_V2=0` disables.
#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on && has_avx2();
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
    let on = has_avx2()
        && std::env::var_os("VICTORY_BLOOD_STAMP_V2").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Runs the Blood `victory_blood_stamp_hot_scan*` kernel when `enabled()`, or falls back
/// to Rust `scan_batch_record_fast_skip_v2_raw` / `scan_batch_record_fast_skip_raw`.
///
/// # Safety
/// Same raw pointer requirements as [`BloodStampMemo::scan_batch_record_fast_skip_v2_raw`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn scan_record_dispatch<F, G, H>(
    table: &BloodStampMemo,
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
    reval_tile: F,
    use_frame: bool,
    renew_frame: G,
    retire_scoped_on: bool,
    reval_gens: H,
) -> Option<ScanStats>
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    if enabled() {
        unsafe {
            victory_blood::stamp_hot::scan_hot_record_raw(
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
    } else if retire_scoped_on {
        unsafe {
            table.scan_batch_record_fast_skip_v2_raw(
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
                reval_gens,
            )
        }
    } else {
        unsafe {
            table.scan_batch_record_fast_skip_raw(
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
            )
        }
    }
}
