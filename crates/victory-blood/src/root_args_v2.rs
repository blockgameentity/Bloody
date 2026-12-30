//! Safe Rust wrappers for `blood/kernels/root_args_v2.blood` (W13-08 AVX2+P13-16).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_ROOT_ARGS_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const RA2_MAX_SLOTS: usize = 256;
pub const RA2_ROOT_SLOTS: usize = 64;
pub const RA2_ROOT_U64_WORDS: usize = RA2_ROOT_SLOTS * 2;
pub const RA2_ROOT_U32_WORDS: usize = RA2_ROOT_SLOTS * 4;
pub const RA2_ROOT_BYTES: usize = RA2_ROOT_SLOTS * 16;
pub const RA2_MISS: u32 = u32::MAX;
/// Words per `#[repr(C)] Sample` (48 bytes = 6 `u64`s).
pub const RA2_SAMPLE_WORDS: usize = 6;

unsafe extern "C" {
    fn victory_blood_ra2_anchor() -> u64;
    fn victory_blood_ra2_addr_mask_u32(roots: *const u32, roots_len: usize) -> u64;
    fn victory_blood_ra2_diff_mask_64(
        prev: *const u32,
        prev_len: usize,
        cur: *const u32,
        cur_len: usize,
    ) -> u64;
    fn victory_blood_ra2_hash_64(bytes: *const u8, bytes_len: usize) -> u64;
    fn victory_blood_ra2_pack_block(
        roots: *const u64,
        roots_len: usize,
        mask: u64,
        out_words: *mut u64,
        out_words_len: usize,
        slot_first: u32,
    ) -> u32;
    fn victory_blood_ra2_pack_constants_pairs(
        slot_ids: *const u32,
        slot_ids_len: usize,
        slot_lens: *const u32,
        slot_lens_len: usize,
        words: *const u32,
        words_len: usize,
        out_words: *mut u64,
        out_words_len: usize,
        slot_first: u32,
    ) -> u32;
    fn victory_blood_ra2_desc_size_mask(
        words: *const u32,
        words_len: usize,
        slots: u64,
        most: u32,
        out_mask: *mut u64,
        out_mask_len: usize,
    ) -> u32;
    fn victory_blood_ra2_desc_size_and_tag_mask(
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
    fn victory_blood_ra2_desc_exact_mask(
        words: *const u32,
        words_len: usize,
        slots: u64,
        exact: u32,
        out_mask: *mut u64,
        out_mask_len: usize,
    ) -> u32;
    fn victory_blood_ra2_pairs_eq(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        count: u64,
        slot_first: u32,
    ) -> u32;
    fn victory_blood_ra2_pending_match_samples(
        slots_u64: *const u64,
        slots_u64_len: usize,
        before: u64,
        new_u64: *const u64,
        new_u64_len: usize,
        new_count: u64,
        out_pos: *mut u32,
        out_pos_len: usize,
    ) -> u32;
}

/// Ensures the linker retains `root_args_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant return with no memory access.
    unsafe { victory_blood_ra2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `root_args_v2.blood`.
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

/// Parses `VICTORY_BLOOD_ROOT_ARGS_V2` (default ON; `0|off|false` disables).
#[inline]
pub fn parse_flag(val: Option<&str>) -> bool {
    val.is_none_or(|v| !matches!(v.trim(), "0" | "off" | "false"))
}

/// Whether `VICTORY_BLOOD_ROOT_ARGS_V2` is enabled (default ON when AVX2 + BMI1 + BMI2
/// are supported; `0|off|false` disables).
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
    let env_on = parse_flag(std::env::var("VICTORY_BLOOD_ROOT_ARGS_V2").ok().as_deref());
    let on = env_on && supported();
    state.store(1 + u8::from(on), Relaxed);
    on
}

/// Scans 64 `#[repr(C, u64)]` `Root` entries (`128` `u64` / `256` `u32` words = 1024 B)
/// using AVX2 `u32x8` + `vpcmpeqd` + `vmovmskps` and returns the bitmask of `tag == 1` slots.
///
/// # Safety
/// `roots` must point to 128 initialized `u64` words (1024 readable bytes).
#[inline]
pub unsafe fn addr_mask_raw(roots: *const u64) -> u64 {
    // SAFETY: caller guarantees 1024 readable bytes aligned for `u64` (hence `u32`).
    unsafe { victory_blood_ra2_addr_mask_u32(roots.cast::<u32>(), RA2_ROOT_U32_WORDS) }
}

/// Exact 64-slot `[Root; 64]` dirty-diff over 1024 bytes each.
/// Returns a 64-bit bitmask of changed slots (`0` = identical).
///
/// # Safety
/// `prev` and `cur` must each point to 128 initialized `u64` words (1024 readable bytes).
#[inline]
pub unsafe fn diff_mask_64_raw(prev: *const u64, cur: *const u64) -> u64 {
    // SAFETY: caller guarantees 1024 readable bytes on both pointers.
    unsafe {
        victory_blood_ra2_diff_mask_64(
            prev.cast::<u32>(),
            RA2_ROOT_U32_WORDS,
            cur.cast::<u32>(),
            RA2_ROOT_U32_WORDS,
        )
    }
}

/// Fast AVX2 64-slot root-arg hash over 1024 bytes.
#[inline]
pub fn hash_64(bytes: &[u8; RA2_ROOT_BYTES]) -> u64 {
    // SAFETY: fixed-size 1024-byte slice matches exact length check in Blood.
    unsafe { victory_blood_ra2_hash_64(bytes.as_ptr(), RA2_ROOT_BYTES) }
}

/// Zero-alloc masked extraction of active `(slot, addr)` pairs directly into `out_words`.
///
/// # Safety
/// `roots` must point to 128 readable `u64` words; `out_words` must point to at least
/// `out_cap_pairs * 2` writable `u64` words disjoint from `roots`.
#[inline]
pub unsafe fn pack_block_raw(
    roots: *const u64,
    mask: u64,
    out_words: *mut u64,
    out_cap_pairs: usize,
    slot_first: bool,
) -> usize {
    // SAFETY: caller upholds pointer validity, capacity, and disjointness.
    unsafe {
        victory_blood_ra2_pack_block(
            roots,
            RA2_ROOT_U64_WORDS,
            mask,
            out_words,
            out_cap_pairs.saturating_mul(2),
            u32::from(slot_first),
        ) as usize
    }
}

/// Directly packs inline 32-bit root constant slices into `(slot, val)` `u64` pairs in
/// `out_words` (slots `64..128`), with zero temporary slot/value arrays.
///
/// # Safety
/// `out_words` must point to at least `out_cap_pairs * 2` writable `u64` words disjoint from inputs.
#[inline]
pub unsafe fn pack_constants_pairs_raw(
    slot_ids: &[u32],
    slot_lens: &[u32],
    words: &[u32],
    out_words: *mut u64,
    out_cap_pairs: usize,
    slot_first: bool,
) -> usize {
    // SAFETY: inputs are live slices; caller guarantees `out_words` capacity and disjointness.
    unsafe {
        victory_blood_ra2_pack_constants_pairs(
            slot_ids.as_ptr(),
            slot_ids.len(),
            slot_lens.as_ptr(),
            slot_lens.len(),
            words.as_ptr(),
            words.len(),
            out_words,
            out_cap_pairs.saturating_mul(2),
            u32::from(slot_first),
        ) as usize
    }
}

/// Scans `min(slots, 256)` 32-byte descriptor slots for `1 <= words[s * 8 + 3] <= most`.
/// Returns `(mask, hit_count)`.
#[inline]
pub fn desc_size_mask(words: &[u32], slots: usize, most: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    // SAFETY: live slice lengths passed verbatim; Blood checks `words.len() >= n * 8`.
    let hits = unsafe {
        victory_blood_ra2_desc_size_mask(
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
        victory_blood_ra2_desc_size_and_tag_mask(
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
        victory_blood_ra2_desc_exact_mask(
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

/// Padding-masked AVX2 equality check for two slices of `count` `(u32, u64)` root words.
///
/// # Safety
/// `a` and `b` must each be readable for `count * 16` bytes.
#[inline]
pub unsafe fn pairs_eq_raw(
    a: *const u64,
    b: *const u64,
    count: usize,
    slot_first: bool,
) -> bool {
    let bytes = count.saturating_mul(16);
    // SAFETY: caller guarantees readability for `count * 16` bytes on both pointers.
    unsafe {
        victory_blood_ra2_pairs_eq(
            a.cast::<u8>(),
            bytes,
            b.cast::<u8>(),
            bytes,
            count as u64,
            u32::from(slot_first),
        ) != 0
    }
}

/// Batched 4x4 tiled AVX2 `(at, root)` matcher over stride-6 `u64` (`48 B`) sample arrays.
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
    // SAFETY: caller upholds pointer readability matching explicit word lengths.
    unsafe {
        victory_blood_ra2_pending_match_samples(
            slots_u64,
            before.saturating_mul(RA2_SAMPLE_WORDS),
            before as u64,
            new_u64,
            new_count.saturating_mul(RA2_SAMPLE_WORDS),
            new_count as u64,
            out_pos.as_mut_ptr(),
            out_pos.len(),
        ) as usize
    }
}
