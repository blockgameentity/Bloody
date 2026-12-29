//! Safe Rust wrappers for the zero-trap AVX2 Blood XXH3 kernel (`blood/kernels/xxh3_fast.blood`).
//!
//! - 100% safe Blood (ZERO `std.Unsafe`), zero `setjmp`, zero bounds traps.
//! - Default ON when AVX2 + BMI1 + BMI2 are supported.
//! - Escape hatch: `VICTORY_BLOOD_XXH3=0|off|false` disables Blood XXH3 and uses
//!   `xxhash_rust::xxh3` directly.

use std::sync::OnceLock;

/// Measured pinned-core (`taskset -c 0`, release) crossover where Blood AVX2
/// `xxh3_128` beats baseline `xxhash_rust::xxh3::xxh3_128` (1.05x-2.39x).
pub const XXH3_128_MIN_BYTES: usize = 129;

/// Measured pinned-core (`taskset -c 0`, release) crossover where Blood AVX2
/// `xxh3_64` beats baseline `xxhash_rust::xxh3::xxh3_64` (1.02x-2.13x).
pub const XXH3_64_MIN_BYTES: usize = 128;

unsafe extern "C" {
    fn victory_blood_xxh3_fast_anchor() -> u64;
    fn victory_blood_xxh3_64(data: *const u8, len: usize) -> u64;
    fn victory_blood_xxh3_128(data: *const u8, len: usize, out_hi: *mut u64, out_hi_len: usize) -> u64;
}

/// Ensures the linker retains all `xxh3_fast` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_xxh3_fast_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `xxh3_fast.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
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

/// Parses `VICTORY_BLOOD_XXH3` (default ON; `0|off|false` disables).
#[inline]
pub fn enabled_from(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) => !["0", "off", "false"].iter().any(|off| v.eq_ignore_ascii_case(off)),
        None => true,
    }
}

/// Whether Blood XXH3 is enabled on this CPU and process (`VICTORY_BLOOD_XXH3=0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| supported() && enabled_from(std::env::var("VICTORY_BLOOD_XXH3").ok().as_deref()))
}

/// Raw Blood `xxh3_64` call (caller must ensure AVX2 + BMI1 + BMI2 support).
#[inline]
pub fn xxh3_64_raw(data: &[u8]) -> u64 {
    // SAFETY: `data` is a live slice; Blood kernel is `@c_fn(..., signal_safe: true, trusted_abi: true)`
    // with zero `std.Unsafe`, zero `setjmp`, and zero traps.
    unsafe { victory_blood_xxh3_64(data.as_ptr(), data.len()) }
}

/// Raw Blood `xxh3_128` call (caller must ensure AVX2 + BMI1 + BMI2 support).
#[inline]
pub fn xxh3_128_raw(data: &[u8]) -> u128 {
    let mut hi = 0u64;
    // SAFETY: `data` is live and `hi` is an exclusive 1-element mutable buffer.
    let lo = unsafe { victory_blood_xxh3_128(data.as_ptr(), data.len(), &mut hi, 1) };
    u128::from(lo) | (u128::from(hi) << 64)
}
