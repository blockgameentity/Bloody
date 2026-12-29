//! Safe Rust wrappers for `blood/kernels/roots_flush_v2.blood` (W6-15).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_ROOTS_FLUSH_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const RF2_MAX_SLOTS: usize = 256;
pub const RF2_MISS: u32 = u32::MAX;
/// Words per `#[repr(C)] Sample` (48 bytes = 6 `u64`s).
pub const RF2_SAMPLE_WORDS: usize = 6;

unsafe extern "C" {
    fn victory_blood_rf2_anchor() -> u64;
    fn victory_blood_rf2_desc_size_mask(
        words: *const u32,
        words_len: usize,
        slots: u64,
        most: u32,
        out_mask: *mut u64,
        out_mask_len: usize,
    ) -> u32;
    fn victory_blood_rf2_desc_size_and_tag_mask(
        words: *const u32,
        words_len: usize,
        slots: u64,
        most: u32,
        tag: u32,
        out_size_mask: *mut u64,
        out_size_mask_len: usize,
        out_zero_tag_mask: *mut u64,
        out_zero_tag_mask_len: usize,
    ) -> u32;
    fn victory_blood_rf2_desc_exact_mask(
        words: *const u32,
        words_len: usize,
        slots: u64,
        exact: u32,
        out_mask: *mut u64,
        out_mask_len: usize,
    ) -> u32;
    fn victory_blood_rf2_pending_match_samples(
        slots_u64: *const u64,
        slots_u64_len: usize,
        before: u64,
        new_u64: *const u64,
        new_u64_len: usize,
        new_count: u64,
        out_pos: *mut u32,
        out_pos_len: usize,
    ) -> u32;
    fn victory_blood_rf2_pairs_eq(
        a: *const u64,
        a_len: usize,
        b: *const u64,
        b_len: usize,
        count: u64,
        slot_first: u32,
    ) -> u32;
}

/// Ensures the linker retains `roots_flush_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant return with no memory access.
    unsafe { victory_blood_rf2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `roots_flush_v2.blood`.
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

/// Whether `VICTORY_BLOOD_ROOTS_FLUSH_V2` is enabled (default ON when AVX2 + BMI1 + BMI2
/// are supported; `0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    #[cfg(test)]
    if let Some(on) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return on && supported();
    }
    match STATE.load(Relaxed) {
        0 => init_enabled(&STATE),
        s => s == 2,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn set_test_override(on: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(on));
}

#[cold]
fn init_enabled(state: &AtomicU8) -> bool {
    let env_on = std::env::var("VICTORY_BLOOD_ROOTS_FLUSH_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    state.store(1 + u8::from(on), Relaxed);
    on
}

/// Scans `min(slots, 256)` 32-byte descriptor slots (`words.len() >= slots * 8`) for
/// `1 <= words[s * 8 + 3] <= most`. Returns `(mask, hit_count)`.
#[inline]
pub fn desc_size_mask(words: &[u32], slots: usize, most: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    // SAFETY: live slice lengths passed verbatim; Blood validates `words.len() >= n * 8`.
    let hits = unsafe {
        victory_blood_rf2_desc_size_mask(
            words.as_ptr(),
            words.len(),
            slots as u64,
            most,
            mask.as_mut_ptr(),
            4,
        )
    };
    (mask, hits)
}

/// Single-pass scan producing `(size_mask, zero_tag_mask, size_hits, zero_tag_hits)` where:
/// - `size_mask`: `1 <= words[s * 8 + 3] <= most`
/// - `zero_tag_mask`: `words[s * 8 + 3] == 0 && words[s * 8 + 0] == tag`
#[inline]
pub fn desc_size_and_tag_mask(
    words: &[u32],
    slots: usize,
    most: u32,
    tag: u32,
) -> ([u64; 4], [u64; 4], u32, u32) {
    let mut size_mask = [0u64; 4];
    let mut zero_tag_mask = [0u64; 4];
    // SAFETY: live slice lengths passed verbatim; Blood validates all bounds upfront.
    let packed = unsafe {
        victory_blood_rf2_desc_size_and_tag_mask(
            words.as_ptr(),
            words.len(),
            slots as u64,
            most,
            tag,
            size_mask.as_mut_ptr(),
            4,
            zero_tag_mask.as_mut_ptr(),
            4,
        )
    };
    (size_mask, zero_tag_mask, packed & 0xffff, packed >> 16)
}

/// Scans `min(slots, 256)` 32-byte descriptor slots for `words[s * 8 + 3] == exact`.
/// Returns `(mask, hit_count)`.
#[inline]
pub fn desc_exact_mask(words: &[u32], slots: usize, exact: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    // SAFETY: live slice lengths passed verbatim; Blood validates all bounds upfront.
    let hits = unsafe {
        victory_blood_rf2_desc_exact_mask(
            words.as_ptr(),
            words.len(),
            slots as u64,
            exact,
            mask.as_mut_ptr(),
            4,
        )
    };
    (mask, hits)
}

/// Batched 4x4 tiled AVX2 `(at, root)` matcher over stride-6 `u64` (`48 B`) sample arrays.
///
/// Writes the lowest matching index `< before` (or [`RF2_MISS`]) for each query in `0..new_count`.
///
/// # Safety
/// `slots_u64` must be readable for `before * 6` `u64` words and `new_u64` for `new_count * 6`
/// `u64` words, with `out_pos.len() >= new_count`.
#[inline]
pub unsafe fn pending_match_samples_raw(
    slots_u64: *const u64,
    before: usize,
    new_u64: *const u64,
    new_count: usize,
    out_pos: &mut [u32],
) -> usize {
    // SAFETY: caller upholds pointer readability matching the explicit word lengths.
    unsafe {
        victory_blood_rf2_pending_match_samples(
            slots_u64,
            before.saturating_mul(RF2_SAMPLE_WORDS),
            before as u64,
            new_u64,
            new_count.saturating_mul(RF2_SAMPLE_WORDS),
            new_count as u64,
            out_pos.as_mut_ptr(),
            out_pos.len(),
        ) as usize
    }
}

/// Padding-masked AVX2 equality check for two slices of `count` `(u32, u64)` root words.
///
/// # Safety
/// `a` and `b` must each be readable for `count * 2` `u64` words.
#[inline]
pub unsafe fn pairs_eq_raw(
    a: *const u64,
    b: *const u64,
    count: usize,
    slot_first: bool,
) -> bool {
    // SAFETY: caller guarantees readability for `count * 2` words on both pointers.
    unsafe {
        victory_blood_rf2_pairs_eq(
            a,
            count.saturating_mul(2),
            b,
            count.saturating_mul(2),
            count as u64,
            u32::from(slot_first),
        ) != 0
    }
}

#[cfg(test)]
#[path = "roots_flush_v2_tests.rs"]
mod tests;
