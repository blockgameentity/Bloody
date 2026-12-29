//! Default-ON AVX2+BMI1+BMI2 Blood v5 dispatcher (`blood/kernels/stamp_v5.blood`)
//! for `stamp_table_with_fill` (BOTH non-heap and mixed-heap live tables!).
//!
//! Passes `table_stamp_v5`'s `UNOWNED_GRANULE` (4,096 x 16 B) and `PROMOTE_SEEN`
//! (2,048 x 32 B) thread-local caches directly into Blood so views missing the
//! 1,024-entry `UNOWNED` cache stay inline without kicking to Rust `finish_callbacks`.
//!
//! Escape hatch: `VICTORY_BLOOD_STAMP_V5=0|off|false` (falls back to `v4`).

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_TABLE_ALIGNED, FrameRenewal, RecordedTex, ScanParams, ScanStats,
    StampCold, StampHot,
};
use victory_blood::stamp_v4::V4InlineCaches;
use victory_blood::stamp_v5::V5InlineCaches;

use super::super::{address, retired};

#[path = "stamp_memo_blood_v5_rust.rs"]
mod rust_fast;

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_BLOOD_STAMP_V5` on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests: `Some(on)` overrides `VICTORY_STAMP_MEMO_RUST_V5` on this thread.
    pub(in crate::list) static TEST_RUST_V5: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the inlined const-generic Rust v5 scanner is enabled (`VICTORY_STAMP_MEMO_RUST_V5=1`,
/// default OFF until pinned-core A/B confirms a win over Blood v5).
#[inline]
pub(in crate::list) fn rust_v5_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RUST_V5.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_rust_v5(&ON),
    }
}

#[cold]
fn init_rust_v5(slot: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_STAMP_MEMO_RUST_V5")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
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

/// Whether `VICTORY_BLOOD_STAMP_V5` (default ON on AVX2+BMI1+BMI2 CPUs) is enabled.
/// `VICTORY_BLOOD_STAMP_V5=0|off|false` disables and falls back to v4/v3/v2/Rust.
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
    let off = std::env::var("VICTORY_BLOOD_STAMP_V5")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
    let on = !off && has_avx2_bmi();
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Dispatches through Blood v5 for ALL 8B-aligned tables (non-heap AND mixed-heap!),
/// falling back to `v4::scan_record_dispatch_v4` when `VICTORY_BLOOD_STAMP_V5=0`,
/// the CPU lacks AVX2+BMI1+BMI2, or the table is ineligible.
///
/// # Safety
/// Same raw pointer invariants as [`super::v4::scan_record_dispatch_v4`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn scan_record_dispatch_v5<F, G, H>(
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
    let v5_fast = super::super::super::table_stamp_v2::v5::enabled();
    if enabled()
        && v5_fast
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
        let tg = if params.tile_gen != u64::MAX {
            params.tile_gen
        } else if crate::phys::vram_tiles::enabled() {
            crate::phys::vram_tiles::generation()
        } else {
            u64::MAX
        };
        let mut run = |unowned_ptr: *const victory_blood::stamp_v3::V3UnownedEntry, unowned_tiles_gen: u64| {
            crate::phys::vram_tiles::with_stamp_v3_caches(
                |tile_cache_ptr, miss_v2_ptr, front_epoch, promote_off, promote_check| {
                    super::super::super::table_stamp_v2::v5::with_v5_inline_ptrs(
                        |unowned_granule_ptr, promote_seen_ptr| {
                            let caches = V5InlineCaches {
                                v4: V4InlineCaches {
                                    retired_ptr, unowned_ptr, unowned_tiles_gen, miss_v2_ptr,
                                    front_epoch, tile_cache_ptr, host_reval_on, promote_off, promote_check,
                                },
                                unowned_granule_ptr,
                                promote_seen_ptr,
                            };
                            if rust_v5_enabled() {
                                unsafe {
                                    rust_fast::scan_v5_rust_raw(
                                        table, frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                                        tb_ptr, tb_len, table_words_ptr, n_slots, params, out_slow_ptr,
                                        out_slow_cap, out_tex_ptr, out_tex_cap, out_renew_ptr, out_renew_cap,
                                        skip_done, &caches, use_reval, use_frame, retire_scoped_on, &mut cb_buf,
                                    )
                                }
                            } else {
                                unsafe {
                                    victory_blood::stamp_v5::scan_v5_kernel_raw(
                                        table, frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                                        tb_ptr, tb_len, table_words_ptr, n_slots, params, out_slow_ptr,
                                        out_slow_cap, out_tex_ptr, out_tex_cap, out_renew_ptr, out_renew_cap,
                                        skip_done, &caches, use_reval, use_frame, retire_scoped_on, &mut cb_buf,
                                    )
                                }
                            }
                        },
                    )
                },
            )
        };
        if let Some(out) = address::with_unowned_snapshot_at(tg, &mut run) {
            let (stats, note_cnt, note_bytes) = unsafe {
                victory_blood::stamp_v5::finish_callbacks(
                    table, params, out, &cb_buf, out_slow_ptr, out_tex_ptr,
                    out_renew_ptr, out_renew_cap, use_reval, &mut reval_tile,
                    use_frame, &mut renew_frame, retire_scoped_on, &mut reval_gens,
                )
            };
            if note_cnt != 0 {
                crate::placement::note_stamps(note_cnt, note_bytes);
            }
            return (Some(stats), true);
        }
    }
    unsafe {
        super::v4::scan_record_dispatch_v4(
            table, frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
            tb_ptr, tb_len, table_words_ptr, n_slots, params, out_slow_ptr,
            out_slow_cap, out_tex_ptr, out_tex_cap, out_renew_ptr, out_renew_cap,
            skip_done, use_reval, reval_tile, use_frame, renew_frame,
            retire_scoped_on, reval_gens,
        )
    }
}

#[cfg(test)]
#[path = "stamp_memo_blood_v5_tests.rs"]
mod tests;
