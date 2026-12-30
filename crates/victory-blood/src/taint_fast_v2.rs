//! Safe Rust wrappers for `blood/kernels/taint_fast_v2.blood` (W12-08).
//!
//! Uses Patch #13 (`vpmovmskb`), Patch #14 (`vmovmskps`), and Patch #15 (`vpblendvb`).
//! Default ON when AVX2 + BMI1 + BMI2 are supported; `VICTORY_BLOOD_TAINT_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const TF2_MISS: u64 = u64::MAX;
pub const TF2_ERR_U32: u32 = u32::MAX;
pub const TF2_ERR_U64: u64 = u64::MAX;
pub const TF2_HEAD_FLAG: u32 = 0x8000_0000;
pub const FREES_LEN: usize = 1 << 18;

/// Outcome of [`l0_verify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L0Verdict {
    Mismatch,
    Hit,
    Stale,
    Err,
}

/// Decoded result of [`scan_head_split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSplit {
    pub n_rest: usize,
    pub n_const: usize,
    pub any_const: bool,
    pub is_head: bool,
    pub total_views: usize,
}

/// Decoded result of [`classify_tail_slots`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailScan {
    pub n_emitted: usize,
    pub consumed: usize,
    pub overflow: bool,
}

/// Decoded result of [`subtract_trim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubtractInfo {
    pub changed: u64,
    pub has_split: bool,
    pub has_drop: bool,
}

/// Per-range flag bits written by [`subtract_trim`].
pub const SUB_OVERLAP: u8 = 1;
pub const SUB_DROP: u8 = 2;
pub const SUB_SPLIT: u8 = 4;
pub const SUB_RTRIM: u8 = 8;

unsafe extern "C" {
    fn victory_blood_taint_fast_v2_anchor() -> u64;
    fn victory_blood_tf2_scan_head_slots(
        table: *const u8,
        table_len: usize,
        n_slots: u64,
        out_words: *mut u32,
        out_words_len: usize,
    ) -> u32;
    fn victory_blood_tf2_scan_head_split(
        table: *const u8,
        table_len: usize,
        n_slots: u64,
        out_rest: *mut u32,
        out_rest_len: usize,
        out_const: *mut u64,
        out_const_len: usize,
    ) -> u64;
    fn victory_blood_tf2_find_tail_tag(table: *const u8, table_len: usize, n_slots: u64) -> u64;
    fn victory_blood_tf2_find_tail_tag_blend(
        table: *const u8,
        table_len: usize,
        n_slots: u64,
    ) -> u64;
    fn victory_blood_tf2_classify_tail_slots(
        table: *const u8,
        table_len: usize,
        n_slots: u64,
        out_words: *mut u32,
        out_words_len: usize,
        out_cap: u64,
    ) -> u64;
    fn victory_blood_tf2_l0_verify(
        slot_bytes: *const u8,
        slot_bytes_len: usize,
        word_bytes: *const u8,
        word_bytes_len: usize,
        frees: *const u32,
        frees_len: usize,
        frees_table: *const u32,
        frees_table_len: usize,
    ) -> u32;
    fn victory_blood_tf2_overlap_bbox_1(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        bbox_min: u64,
        bbox_max: u64,
        s0: u64,
        e0: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tf2_overlap_bbox_2(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        bbox_min: u64,
        bbox_max: u64,
        s0: u64,
        e0: u64,
        s1: u64,
        e1: u64,
    ) -> u64;
    fn victory_blood_tf2_overlap_sorted_1(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        bbox_max: u64,
        s0: u64,
        e0: u64,
    ) -> u64;
    fn victory_blood_tf2_subtract_trim(
        starts: *mut u64,
        starts_len: usize,
        ends: *mut u64,
        ends_len: usize,
        cut_s: u64,
        cut_e: u64,
        out_flags: *mut u8,
        out_flags_len: usize,
    ) -> u64;
}

/// Ensures the linker retains `taint_fast_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_taint_fast_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `taint_fast_v2.blood`.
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

/// Parses `VICTORY_BLOOD_TAINT_V2` (`0|off|false` disables; default ON when supported).
pub fn parse_enabled(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `taint_fast_v2` Blood kernels are active (default ON on AVX2+BMI1+BMI2 CPUs).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_TAINT_V2").ok().as_deref());
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Scans `n_slots` (`<= 16`) 32-byte descriptor slots for `VIEW_TAG`, writing matches into `out_words`.
/// Returns `(n_words, is_head)` where `is_head` is true if any slot `< 4` held `VIEW_TAG`.
#[inline]
pub fn scan_head_slots(
    table: &[u8],
    n_slots: usize,
    out_words: &mut [[u32; 3]; 16],
) -> Option<(usize, bool)> {
    if n_slots > 16 {
        return None;
    }
    // SAFETY: live slices with explicit lengths; `[u32; 3]` is 3 contiguous `u32`s (`16 * 3`).
    let raw = unsafe {
        victory_blood_tf2_scan_head_slots(
            table.as_ptr(),
            table.len(),
            n_slots as u64,
            out_words.as_mut_ptr().cast::<u32>(),
            16 * 3,
        )
    };
    if raw == TF2_ERR_U32 {
        return None;
    }
    Some(((raw & !TF2_HEAD_FLAG) as usize, (raw & TF2_HEAD_FLAG) != 0))
}

/// Single-pass head descriptor scan + constant-buffer split (`n_slots <= 16`).
#[inline]
pub fn scan_head_split(
    table: &[u8],
    n_slots: usize,
    out_rest: &mut [[u32; 3]; 16],
    out_const: &mut [(u64, u64); 16],
) -> Option<HeadSplit> {
    if n_slots > 16 {
        return None;
    }
    // SAFETY: live slices with explicit lengths; `out_rest` holds 48 `u32`s, `out_const` 32 `u64`s.
    let raw = unsafe {
        victory_blood_tf2_scan_head_split(
            table.as_ptr(),
            table.len(),
            n_slots as u64,
            out_rest.as_mut_ptr().cast::<u32>(),
            16 * 3,
            out_const.as_mut_ptr().cast::<u64>(),
            16 * 2,
        )
    };
    if raw == TF2_ERR_U64 {
        return None;
    }
    Some(HeadSplit {
        n_rest: (raw & 0xff) as usize,
        n_const: ((raw >> 8) & 0xff) as usize,
        any_const: (raw & (1 << 30)) != 0,
        is_head: (raw & (1 << 31)) != 0,
        total_views: ((raw >> 32) & 0xff) as usize,
    })
}

/// Finds the first `VIEW_TAG` slot in `table[0..n_slots * 32]`, skipping `[0, 0, 0]` slots
/// and returning `None` on any non-zero non-tag terminator or end of slice.
#[inline]
pub fn find_tail_tag(table: &[u8], n_slots: usize) -> Option<usize> {
    // SAFETY: live slice with explicit length; kernel checks `n_slots` and `table.len()`.
    let idx = unsafe { victory_blood_tf2_find_tail_tag(table.as_ptr(), table.len(), n_slots as u64) };
    (idx != TF2_MISS).then_some(idx as usize)
}

/// `vpblendvb` + `vpmovmskb` variant of [`find_tail_tag`] (1 slot/iter).
#[inline]
pub fn find_tail_tag_blend(table: &[u8], n_slots: usize) -> Option<usize> {
    // SAFETY: live slice with explicit length; kernel checks `n_slots` and `table.len()`.
    let idx = unsafe {
        victory_blood_tf2_find_tail_tag_blend(table.as_ptr(), table.len(), n_slots as u64)
    };
    (idx != TF2_MISS).then_some(idx as usize)
}

/// Classifies and compacts descriptor tail slots (`VIEW_TAG` kept, `[0, 0, 0]` skipped, other stops).
#[inline]
pub fn classify_tail_slots(
    table: &[u8],
    n_slots: usize,
    out_words: &mut [[u32; 3]],
) -> Option<TailScan> {
    // SAFETY: live slices with explicit lengths; `[u32; 3]` is 3 contiguous `u32`s.
    let raw = unsafe {
        victory_blood_tf2_classify_tail_slots(
            table.as_ptr(),
            table.len(),
            n_slots as u64,
            out_words.as_mut_ptr().cast::<u32>(),
            out_words.len() * 3,
            out_words.len() as u64,
        )
    };
    if raw == TF2_ERR_U64 {
        return None;
    }
    Some(TailScan {
        n_emitted: (raw & 0xffff_ffff) as usize,
        consumed: ((raw >> 32) & 0x7fff_ffff) as usize,
        overflow: (raw & (1 << 63)) != 0,
    })
}

/// Combined L0 / ExtraMemo verification using `vpmovmskb` + `vpblendvb` tail masking.
///
/// # Safety
/// `frees_table` must point to at least [`FREES_LEN`] readable `u32`s.
#[inline]
pub unsafe fn l0_verify(
    slot_words: &[[u32; 3]],
    words: &[[u32; 3]],
    frees: &[(u32, u32)],
    frees_table: *const u32,
) -> L0Verdict {
    let slot_bytes = slot_words.len() * 12;
    let word_bytes = words.len() * 12;
    // SAFETY: `[u32; 3]` has no padding (12 contiguous bytes), `(u32, u32)` is 2 contiguous `u32`s,
    // and caller guarantees `frees_table` has `FREES_LEN` readable `u32`s.
    let code = unsafe {
        victory_blood_tf2_l0_verify(
            slot_words.as_ptr().cast::<u8>(),
            slot_bytes,
            words.as_ptr().cast::<u8>(),
            word_bytes,
            frees.as_ptr().cast::<u32>(),
            frees.len() * 2,
            frees_table,
            FREES_LEN,
        )
    };
    match code {
        0 => L0Verdict::Mismatch,
        1 => L0Verdict::Hit,
        2 => L0Verdict::Stale,
        _ => L0Verdict::Err,
    }
}

/// 1-span SoA overlap scan with bounding-box early-out (`[bbox_min, bbox_max)`).
#[inline]
pub fn overlap_bbox_1(
    starts: &[u64],
    ends: &[u64],
    bbox_min: u64,
    bbox_max: u64,
    s0: u64,
    e0: u64,
) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_tf2_overlap_bbox_1(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            bbox_min,
            bbox_max,
            s0,
            e0,
        )
    };
    (idx != TF2_MISS).then_some(idx as usize)
}

/// 2-span SoA overlap scan with per-span bounding-box pruning.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn overlap_bbox_2(
    starts: &[u64],
    ends: &[u64],
    bbox_min: u64,
    bbox_max: u64,
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_tf2_overlap_bbox_2(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            bbox_min,
            bbox_max,
            s0,
            e0,
            s1,
            e1,
        )
    };
    (idx != TF2_MISS).then_some(idx as usize)
}

/// Sorted-start SoA overlap scan with bounding-box early-out and `starts[i] >= e0` early-stop.
#[inline]
pub fn overlap_sorted_1(
    starts: &[u64],
    ends: &[u64],
    bbox_max: u64,
    s0: u64,
    e0: u64,
) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_tf2_overlap_sorted_1(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            bbox_max,
            s0,
            e0,
        )
    };
    (idx != TF2_MISS).then_some(idx as usize)
}

/// Branchless batch range subtraction/trim over parallel `(starts, ends)`.
/// Writes per-entry flag bits (`SUB_*`) into `out_flags` and updates `starts`/`ends` in place
/// for left-trim, right-trim, and split-left halves.
#[inline]
pub fn subtract_trim(
    starts: &mut [u64],
    ends: &mut [u64],
    cut_s: u64,
    cut_e: u64,
    out_flags: &mut [u8],
) -> Option<SubtractInfo> {
    // SAFETY: exclusive mutable slices with explicit lengths; kernel checks lengths upfront.
    let raw = unsafe {
        victory_blood_tf2_subtract_trim(
            starts.as_mut_ptr(),
            starts.len(),
            ends.as_mut_ptr(),
            ends.len(),
            cut_s,
            cut_e,
            out_flags.as_mut_ptr(),
            out_flags.len(),
        )
    };
    if raw == TF2_ERR_U64 {
        return None;
    }
    Some(SubtractInfo {
        changed: raw & 0xffff_ffff,
        has_split: (raw & (1 << 32)) != 0,
        has_drop: (raw & (1 << 33)) != 0,
    })
}
