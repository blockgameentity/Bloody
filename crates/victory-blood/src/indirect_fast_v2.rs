//! Safe Rust wrappers for `blood/kernels/indirect_fast_v2.blood` (W12-07:
//! AVX2 + Patches #13 (`vpmovmskb`), #14 (`vpshufb`, `vmovmskps`), and #15
//! (`vpackusdw`, `vpackuswb`, `vpblendvb`, `vblendvps`)).
//!
//! Default ON when AVX2 + BMI1 are supported;
//! `VICTORY_BLOOD_INDIRECT_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const OVERFLOW: u64 = u64::MAX;
pub const MISS_U32: u32 = u32::MAX;

/// Signature flag bits written by [`sig_arg_offsets`].
pub const SIG_VALID: u8 = 0x01;
pub const SIG_COMPUTE: u8 = 0x02;
pub const SIG_NOOP_MAX0: u8 = 0x04;
pub const SIG_MULTI_DISPATCH: u8 = 0x08;

/// Return bits from [`spans_contained_any`].
pub const SPAN_OVERLAP: u32 = 0x01;
pub const SPAN_CONTAINED: u32 = 0x02;

unsafe extern "C" {
    fn victory_blood_if2_anchor() -> u64;
    fn victory_blood_if2_coalesce_sorted_ranges(
        starts: *const u64,
        starts_len: usize,
        lens: *const u64,
        lens_len: usize,
        n: u64,
        out_starts: *mut u64,
        out_starts_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_if2_dedup_ranges_batch(
        starts: *const u64,
        starts_len: usize,
        lens: *const u64,
        lens_len: usize,
        n: u64,
        out_starts: *mut u64,
        out_starts_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
        max_out: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_if2_dirty_span_mask(
        span_starts: *const u64,
        span_starts_len: usize,
        span_ends: *const u64,
        span_ends_len: usize,
        n: u64,
        has_hi: u32,
        dirty_start: u64,
        dirty_end: u64,
        out_bits: *mut u8,
        out_bits_len: usize,
    ) -> u64;
    fn victory_blood_if2_spans_contained_any(
        span_starts: *const u64,
        span_starts_len: usize,
        span_ends: *const u64,
        span_ends_len: usize,
        n: u64,
        has_hi: u32,
        q_start: u64,
        q_end: u64,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_if2_sig_arg_offsets(
        kinds: *const u8,
        kinds_len: usize,
        counts: *const u32,
        counts_len: usize,
        strides: *const u32,
        strides_len: usize,
        counted: *const u8,
        counted_len: usize,
        n: u64,
        out_bytes: *mut u64,
        out_bytes_len: usize,
        out_flags: *mut u8,
        out_flags_len: usize,
    ) -> u64;
    fn victory_blood_if2_root_diff_u32_mask(
        prev: *const u32,
        prev_len: usize,
        curr: *const u32,
        curr_len: usize,
        len: u64,
        out_mask: *mut u64,
        out_mask_len: usize,
    ) -> u32;
    fn victory_blood_if2_root_diff_u64_mask64(
        prev: *const u64,
        prev_len: usize,
        curr: *const u64,
        curr_len: usize,
        len: u64,
    ) -> u64;
    fn victory_blood_if2_pack_slot_dirty_u8(
        diff_i32: *const i32,
        diff_i32_len: usize,
        n: u64,
        out_u8: *mut u8,
        out_u8_len: usize,
    ) -> u32;
    fn victory_blood_if2_blend_root_bytes(
        dst: *mut u8,
        dst_len: usize,
        src: *const u8,
        src_len: usize,
        mask: *const u8,
        mask_len: usize,
        len: u64,
    ) -> u64;
    fn victory_blood_if2_blend_f32_args(
        dst: *mut f32,
        dst_len: usize,
        src: *const f32,
        src_len: usize,
        mask: *const u32,
        mask_len: usize,
        len: u64,
    ) -> u64;
    fn victory_blood_if2_probe_page_u64x32(
        slots: *const u64,
        slots_len: usize,
        n: u64,
        page: u64,
    ) -> u32;
}

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[inline]
pub fn parse_flag(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

#[cold]
fn init_enabled() -> bool {
    let env_on = parse_flag(std::env::var("VICTORY_BLOOD_INDIRECT_V2").ok().as_deref());
    let on = env_on && supported();
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `indirect_fast_v2` Blood kernels are enabled (`VICTORY_BLOOD_INDIRECT_V2=0|off|false`
/// disables; default ON when AVX2 + BMI1 are supported).
#[inline]
pub fn enabled() -> bool {
    match ENABLED.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
}

/// Whether this CPU supports AVX2 + BMI1.
#[inline]
pub fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Ensures the linker retains all `indirect_fast_v2` `@c_fn` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory dereference.
    unsafe { victory_blood_if2_anchor() }
}

/// Coalesces non-empty overlapping/adjacent sorted `[starts[i], starts[i] + lens[i])` intervals.
/// Returns `Some(merged_count)` or `None` if unsorted or output slices are too short.
#[inline]
pub fn coalesce_sorted_ranges(
    starts: &[u64],
    lens: &[u64],
    out_starts: &mut [u64],
    out_ends: &mut [u64],
) -> Option<usize> {
    let n = starts.len().min(lens.len());
    // SAFETY: live slices paired with their exact lengths; output slices are exclusive.
    let res = unsafe {
        victory_blood_if2_coalesce_sorted_ranges(
            starts.as_ptr(),
            starts.len(),
            lens.as_ptr(),
            lens.len(),
            n as u64,
            out_starts.as_mut_ptr(),
            out_starts.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        )
    };
    (res != OVERFLOW).then_some(res as usize)
}

/// Deduplicates unsorted non-empty `(starts[i], starts[i] + lens[i])` pairs into SoA outputs.
/// Returns `Some(unique_count)` or `None` on overflow (`> max_out`) or short slices.
#[inline]
pub fn dedup_ranges_batch(
    starts: &[u64],
    lens: &[u64],
    out_starts: &mut [u64],
    out_ends: &mut [u64],
    max_out: usize,
) -> Option<usize> {
    let n = starts.len().min(lens.len());
    // SAFETY: live slices paired with their lengths; output slices are exclusive.
    let res = unsafe {
        victory_blood_if2_dedup_ranges_batch(
            starts.as_ptr(),
            starts.len(),
            lens.as_ptr(),
            lens.len(),
            n as u64,
            out_starts.as_mut_ptr(),
            out_starts.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
            max_out as u64,
        )
    };
    (res != OVERFLOW).then_some(res as usize)
}

/// Writes LSB-first overlap bits for spans against `[dirty_start, dirty_end)`.
/// Returns `Some(overlap_count)` or `None` if output slice is too short.
#[inline]
pub fn dirty_span_mask(
    span_starts: &[u64],
    span_ends: &[u64],
    has_hi: bool,
    dirty_start: u64,
    dirty_end: u64,
    out_bits: &mut [u8],
) -> Option<usize> {
    let n = span_starts.len().min(span_ends.len());
    // SAFETY: live slices paired with their lengths; `out_bits` is exclusive.
    let res = unsafe {
        victory_blood_if2_dirty_span_mask(
            span_starts.as_ptr(),
            span_starts.len(),
            span_ends.as_ptr(),
            span_ends.len(),
            n as u64,
            u32::from(has_hi),
            dirty_start,
            dirty_end,
            out_bits.as_mut_ptr(),
            out_bits.len(),
        )
    };
    (res != OVERFLOW).then_some(res as usize)
}

/// Returns `SPAN_OVERLAP` (bit 0) and/or `SPAN_CONTAINED` (bit 1) for `[q_start, q_end)`.
#[inline]
pub fn spans_contained_any(
    span_starts: &[u64],
    span_ends: &[u64],
    has_hi: bool,
    q_start: u64,
    q_end: u64,
) -> u32 {
    let n = span_starts.len().min(span_ends.len());
    // SAFETY: live slices paired with their lengths.
    unsafe {
        victory_blood_if2_spans_contained_any(
            span_starts.as_ptr(),
            span_starts.len(),
            span_ends.as_ptr(),
            span_ends.len(),
            n as u64,
            u32::from(has_hi),
            q_start,
            q_end,
        )
    }
}

/// Extracts arg byte sizes and validity/kind flags for a batch of `ExecuteIndirect` signatures.
/// Returns `Some(active_non_empty_count)` or `None` if output slices are too short.
#[inline]
pub fn sig_arg_offsets(
    kinds: &[u8],
    counts: &[u32],
    strides: &[u32],
    counted: &[u8],
    out_bytes: &mut [u64],
    out_flags: &mut [u8],
) -> Option<usize> {
    let n = kinds
        .len()
        .min(counts.len())
        .min(strides.len())
        .min(counted.len());
    // SAFETY: live slices paired with their lengths; output slices are exclusive.
    let res = unsafe {
        victory_blood_if2_sig_arg_offsets(
            kinds.as_ptr(),
            kinds.len(),
            counts.as_ptr(),
            counts.len(),
            strides.as_ptr(),
            strides.len(),
            counted.as_ptr(),
            counted.len(),
            n as u64,
            out_bytes.as_mut_ptr(),
            out_bytes.len(),
            out_flags.as_mut_ptr(),
            out_flags.len(),
        )
    };
    (res != OVERFLOW).then_some(res as usize)
}

/// Writes per-slot `u32` root-constant dirty bitmask words into `out_mask`.
/// Returns `Some(changed_count)` or `None` if `out_mask` is too short.
#[inline]
pub fn root_diff_u32_mask(prev: &[u32], curr: &[u32], out_mask: &mut [u64]) -> Option<usize> {
    let len = prev.len().min(curr.len());
    // SAFETY: live slices paired with their lengths; `out_mask` is exclusive.
    let res = unsafe {
        victory_blood_if2_root_diff_u32_mask(
            prev.as_ptr(),
            prev.len(),
            curr.as_ptr(),
            curr.len(),
            len as u64,
            out_mask.as_mut_ptr(),
            out_mask.len(),
        )
    };
    (res != MISS_U32).then_some(res as usize)
}

/// Returns a 64-bit dirty bitmask for up to 64 `u64` root slots.
#[inline]
pub fn root_diff_u64_mask64(prev: &[u64], curr: &[u64]) -> u64 {
    let len = prev.len().min(curr.len()).min(64);
    // SAFETY: live slices paired with their lengths.
    unsafe {
        victory_blood_if2_root_diff_u64_mask64(
            prev.as_ptr(),
            prev.len(),
            curr.as_ptr(),
            curr.len(),
            len as u64,
        )
    }
}

/// Saturates signed `i32` dirty counters into `u8` (`clamp(0, 255)`) in linear order.
/// Returns `Some(nonzero_count)` or `None` if `out_u8` is too short.
#[inline]
pub fn pack_slot_dirty_u8(diff_i32: &[i32], out_u8: &mut [u8]) -> Option<usize> {
    let n = diff_i32.len();
    // SAFETY: live slices paired with their lengths; `out_u8` is exclusive.
    let res = unsafe {
        victory_blood_if2_pack_slot_dirty_u8(
            diff_i32.as_ptr(),
            diff_i32.len(),
            n as u64,
            out_u8.as_mut_ptr(),
            out_u8.len(),
        )
    };
    (res != MISS_U32).then_some(res as usize)
}

/// Masked byte merge (`mask[i] >= 0x80 => src[i], else dst[i]`).
/// Returns `Some(selected_count)` or `None` if slice lengths do not match.
#[inline]
pub fn blend_root_bytes(dst: &mut [u8], src: &[u8], mask: &[u8]) -> Option<usize> {
    let len = dst.len().min(src.len()).min(mask.len());
    // SAFETY: live slices paired with their lengths; `dst` is exclusive.
    let res = unsafe {
        victory_blood_if2_blend_root_bytes(
            dst.as_mut_ptr(),
            dst.len(),
            src.as_ptr(),
            src.len(),
            mask.as_ptr(),
            mask.len(),
            len as u64,
        )
    };
    (res != OVERFLOW).then_some(res as usize)
}

/// Exact bitwise masked `f32` merge (`(mask[i] & 0x8000_0000) != 0 => src[i], else dst[i]`).
/// Returns `Some(selected_count)` or `None` if slice lengths do not match.
#[inline]
pub fn blend_f32_args(dst: &mut [f32], src: &[f32], mask: &[u32]) -> Option<usize> {
    let len = dst.len().min(src.len()).min(mask.len());
    // SAFETY: live slices paired with their lengths; `dst` is exclusive.
    let res = unsafe {
        victory_blood_if2_blend_f32_args(
            dst.as_mut_ptr(),
            dst.len(),
            src.as_ptr(),
            src.len(),
            mask.as_ptr(),
            mask.len(),
            len as u64,
        )
    };
    (res != OVERFLOW).then_some(res as usize)
}

/// Associative AVX2 `u64x4` tag probe for up to 32 `u64` page keys.
#[inline]
pub fn probe_page_u64x32(slots: &[u64; 32], page: u64) -> Option<usize> {
    // SAFETY: fixed-size live array paired with its exact length.
    let idx = unsafe { victory_blood_if2_probe_page_u64x32(slots.as_ptr(), 32, 32, page) };
    (idx != MISS_U32).then_some(idx as usize)
}
