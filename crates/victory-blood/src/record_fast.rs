//! Safe Rust wrappers for `blood/kernels/record_fast.blood` (W3-09 recording + range/barrier dedup).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; `VICTORY_BLOOD_RECORD_FAST=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const MISS: u64 = u64::MAX;

unsafe extern "C" {
    fn victory_blood_record_fast_anchor() -> u64;
    fn victory_blood_rf_ranges_intersect(
        a_s: *const u64,
        a_s_len: usize,
        a_e: *const u64,
        a_e_len: usize,
        b_s: *const u64,
        b_s_len: usize,
        b_e: *const u64,
        b_e_len: usize,
    ) -> u32;
    fn victory_blood_rf_ranges_cover(
        sup_s: *const u64,
        sup_s_len: usize,
        sup_e: *const u64,
        sup_e_len: usize,
        sub_s: *const u64,
        sub_s_len: usize,
        sub_e: *const u64,
        sub_e_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_rf_ranges_merge(
        a_s: *const u64,
        a_s_len: usize,
        a_e: *const u64,
        a_e_len: usize,
        b_s: *const u64,
        b_s_len: usize,
        b_e: *const u64,
        b_e_len: usize,
        out_s: *mut u64,
        out_s_len: usize,
        out_e: *mut u64,
        out_e_len: usize,
    ) -> u64;
    fn victory_blood_rf_reduce_globals(
        ss: *const u64,
        ss_len: usize,
        ds: *const u64,
        ds_len: usize,
        sa: *const u64,
        sa_len: usize,
        da: *const u64,
        da_len: usize,
        plain: *const u8,
        plain_len: usize,
        count: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_rf_dedup_images(
        img: *const u64,
        img_len: usize,
        k0: *const u64,
        k0_len: usize,
        k1: *const u64,
        k1_len: usize,
        k2: *const u64,
        k2_len: usize,
        ss: *const u64,
        ss_len: usize,
        ds: *const u64,
        ds_len: usize,
        sa: *mut u64,
        sa_len: usize,
        da: *mut u64,
        da_len: usize,
        plain: *const u8,
        plain_len: usize,
        count: u64,
    ) -> u64;
    fn victory_blood_rf_trace_pending_find(
        ats: *const u64,
        ats_len: usize,
        roots: *const u8,
        roots_len: usize,
        count: u64,
        target_at: u64,
        target_root: u8,
    ) -> u64;
    fn victory_blood_rf_view_tag_mask(
        w0: *const u32,
        w0_len: usize,
        count: u64,
        tag: u32,
    ) -> u64;
}

/// Ensures the linker retains `record_fast` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant return with no memory access.
    unsafe { victory_blood_record_fast_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `record_fast.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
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
    })
}

/// Whether `VICTORY_BLOOD_RECORD_FAST` is enabled (default ON when AVX2 + BMI1/2 are supported;
/// `0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        0 => init_enabled(&STATE),
        s => s == 2,
    }
}

#[cold]
fn init_enabled(state: &AtomicU8) -> bool {
    let env_on = std::env::var("VICTORY_BLOOD_RECORD_FAST")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    if on {
        let _ = anchor();
    }
    state.store(1 + u8::from(on), Relaxed);
    on
}

/// Checks whether sorted disjoint `[a_s[i], a_e[i])` and `[b_s[j], b_e[j])` overlap.
#[inline]
pub fn ranges_intersect(a_s: &[u64], a_e: &[u64], b_s: &[u64], b_e: &[u64]) -> bool {
    // SAFETY: live slices paired with exact lengths; Blood checks bounds upfront.
    unsafe {
        victory_blood_rf_ranges_intersect(
            a_s.as_ptr(),
            a_s.len(),
            a_e.as_ptr(),
            a_e.len(),
            b_s.as_ptr(),
            b_s.len(),
            b_e.as_ptr(),
            b_e.len(),
        ) != 0
    }
}

/// Checks whether sorted disjoint `[sup_s, sup_e)` covers every byte of `[sub_s, sub_e)`.
#[inline]
pub fn ranges_cover(sup_s: &[u64], sup_e: &[u64], sub_s: &[u64], sub_e: &[u64]) -> bool {
    // SAFETY: live slices paired with exact lengths.
    unsafe {
        victory_blood_rf_ranges_cover(
            sup_s.as_ptr(),
            sup_s.len(),
            sup_e.as_ptr(),
            sup_e.len(),
            sub_s.as_ptr(),
            sub_s.len(),
            sub_e.as_ptr(),
            sub_e.len(),
        ) != 0
    }
}

/// Linear O(n+m) merge of two sorted disjoint interval arrays into `(out_s, out_e)`.
/// Returns `Some(merged_len)` or `None` if output capacity would overflow.
#[inline]
pub fn ranges_merge(
    a_s: &[u64],
    a_e: &[u64],
    b_s: &[u64],
    b_e: &[u64],
    out_s: &mut [u64],
    out_e: &mut [u64],
) -> Option<usize> {
    // SAFETY: live slices with exact lengths; output slices are exclusive.
    let n = unsafe {
        victory_blood_rf_ranges_merge(
            a_s.as_ptr(),
            a_s.len(),
            a_e.as_ptr(),
            a_e.len(),
            b_s.as_ptr(),
            b_s.len(),
            b_e.as_ptr(),
            b_e.len(),
            out_s.as_mut_ptr(),
            out_s.len(),
            out_e.as_mut_ptr(),
            out_e.len(),
        )
    };
    (n != MISS).then_some(n as usize)
}

/// Returns survival bitmask matching `command::reduce::globals` (`count <= 64`).
#[inline]
pub fn reduce_globals(
    ss: &[u64],
    ds: &[u64],
    sa: &[u64],
    da: &[u64],
    plain: &[u8],
    count: usize,
) -> u64 {
    // SAFETY: live slices paired with exact lengths.
    unsafe {
        victory_blood_rf_reduce_globals(
            ss.as_ptr(),
            ss.len(),
            ds.as_ptr(),
            ds.len(),
            sa.as_ptr(),
            sa.len(),
            da.as_ptr(),
            da.len(),
            plain.as_ptr(),
            plain.len(),
            count as u64,
        )
    }
}

/// Coalesces and subsumes plain same-layout image barriers (`count <= 64`).
/// Updates `sa`/`da` in place and returns `Some(keep_mask)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dedup_images(
    img: &[u64],
    k0: &[u64],
    k1: &[u64],
    k2: &[u64],
    ss: &[u64],
    ds: &[u64],
    sa: &mut [u64],
    da: &mut [u64],
    plain: &[u8],
    count: usize,
) -> Option<u64> {
    if count > 64 {
        return None;
    }
    // SAFETY: live slices paired with exact lengths; `sa`/`da` are exclusive.
    let mask = unsafe {
        victory_blood_rf_dedup_images(
            img.as_ptr(),
            img.len(),
            k0.as_ptr(),
            k0.len(),
            k1.as_ptr(),
            k1.len(),
            k2.as_ptr(),
            k2.len(),
            ss.as_ptr(),
            ss.len(),
            ds.as_ptr(),
            ds.len(),
            sa.as_mut_ptr(),
            sa.len(),
            da.as_mut_ptr(),
            da.len(),
            plain.as_ptr(),
            plain.len(),
            count as u64,
        )
    };
    (mask != MISS).then_some(mask)
}

/// AVX2 4-wide scan for `(target_at, target_root)` in `trace_pending::add_slice`.
#[inline]
pub fn trace_pending_find(
    ats: &[u64],
    roots: &[u8],
    count: usize,
    target_at: u64,
    target_root: u8,
) -> Option<usize> {
    // SAFETY: live slices paired with exact lengths.
    let idx = unsafe {
        victory_blood_rf_trace_pending_find(
            ats.as_ptr(),
            ats.len(),
            roots.as_ptr(),
            roots.len(),
            count as u64,
            target_at,
            target_root,
        )
    };
    (idx != MISS).then_some(idx as usize)
}

/// AVX2 8-wide scan returning bitmask of slots `< count.min(64)` where `w0[i] == tag`.
#[inline]
pub fn view_tag_mask(w0: &[u32], count: usize, tag: u32) -> u64 {
    // SAFETY: live slice paired with exact length.
    unsafe { victory_blood_rf_view_tag_mask(w0.as_ptr(), w0.len(), count as u64, tag) }
}
