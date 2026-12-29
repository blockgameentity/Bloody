//! Safe Rust wrappers for `blood/kernels/table_scan_v2.blood` (W8-13: `stamp_index`,
//! `table_slots`, and `stamp_cbv` hot loops).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_TABLE_SCAN_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const TSV2_NOT_FOUND: u64 = u64::MAX;
pub const TSV2_FAIL: u64 = u64::MAX;
pub const TSV2_RADIX_BUCKETS: usize = 2048;
pub const TSV2_OVERFLOW_TAG: u64 = 0xff;

unsafe extern "C" {
    fn victory_blood_table_scan_v2_anchor() -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tsv2_log_overlap(
        epochs: *const u64,
        epochs_len: usize,
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        head: u64,
        count: u64,
        since: u64,
        target: u64,
        target_end: u64,
    ) -> u32;
    fn victory_blood_tsv2_find_u64(
        words: *const u64,
        words_len: usize,
        target: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tsv2_sort_dedup_merge_slots(
        slots: *mut u64,
        slots_len: usize,
        count: u64,
        scratch: *mut u64,
        scratch_len: usize,
        counts: *mut u32,
        counts_len: usize,
        out_ranges: *mut u64,
        out_ranges_len: usize,
        max_ranges: u64,
        merge_gap: u64,
    ) -> u64;
    fn victory_blood_tsv2_digest_slots_xxh3(
        table: *const u8,
        table_len: usize,
        n_slots: u64,
        out_digests: *mut u64,
        out_digests_len: usize,
    ) -> u32;
    fn victory_blood_tsv2_digest_slot32_xxh3(
        slot: *const u8,
        slot_len: usize,
    ) -> u64;
    fn victory_blood_tsv2_digest_slots_fast(
        table: *const u8,
        table_len: usize,
        n_slots: u64,
        out_digests: *mut u64,
        out_digests_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tsv2_find_run_avx2(
        lo: *const u64,
        lo_len: usize,
        hi: *const u64,
        hi_len: usize,
        valid_mask: u64,
        buf: u64,
        end: u64,
        len: u64,
    ) -> u64;
}

/// Ensures the linker retains all `table_scan_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_table_scan_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `table_scan_v2.blood`.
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

static ON: AtomicU8 = AtomicU8::new(0);

/// Whether `table_scan_v2` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_TABLE_SCAN_V2=0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => enabled_cold(),
    }
}

#[cold]
fn enabled_cold() -> bool {
    let env_on = std::env::var("VICTORY_BLOOD_TABLE_SCAN_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Reverse AVX2 `u64x4` scan over the SoA retire ring buffer.
/// Returns `true` if any entry with `epoch > since` overlaps `[target, target_end)`
/// or if the ring no longer covers `since + 1`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn log_overlap(
    epochs: &[u64],
    starts: &[u64],
    ends: &[u64],
    head: usize,
    count: usize,
    since: u64,
    target: u64,
    target_end: u64,
) -> bool {
    // SAFETY: all slices are live with matching lengths; Blood validates bounds and has zero traps.
    unsafe {
        victory_blood_tsv2_log_overlap(
            epochs.as_ptr(),
            epochs.len(),
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            head as u64,
            count as u64,
            since,
            target,
            target_end,
        ) != 0
    }
}

/// 2x-unrolled AVX2 `u64x4` equality search returning the first index matching `target`.
#[inline]
pub fn find_u64(words: &[u64], target: u64) -> Option<usize> {
    // SAFETY: `words` is a live slice; Blood validates bounds and has zero traps.
    let idx = unsafe { victory_blood_tsv2_find_u64(words.as_ptr(), words.len(), target) };
    (idx != TSV2_NOT_FOUND).then_some(idx as usize)
}

/// Result of [`sort_dedup_merge_slots`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeSlotsOut {
    /// `slots[..dedup_len]` is sorted & deduplicated; `out_ranges[..2*range_count]` holds `(lo, hi)`.
    Ranges { dedup_len: usize, range_count: usize },
    /// `slots[..dedup_len]` is sorted & deduplicated; more than `max_ranges` ranges were needed.
    Overflow { dedup_len: usize },
}

/// Sorts `slots`, deduplicates in place, and merges adjacent `[s, s + 32)` intervals separated
/// by at most `merge_gap` into `out_ranges` (length >= `max_ranges * 2`).
#[inline]
pub fn sort_dedup_merge_slots(
    slots: &mut [u64],
    scratch: &mut [u64],
    counts: &mut [u32; TSV2_RADIX_BUCKETS],
    out_ranges: &mut [u64],
    max_ranges: usize,
    merge_gap: u64,
) -> Option<MergeSlotsOut> {
    let count = slots.len();
    if count == 0 {
        return Some(MergeSlotsOut::Ranges { dedup_len: 0, range_count: 0 });
    }
    // SAFETY: all slices are live and exclusively borrowed; Blood validates lengths and has zero traps.
    let raw = unsafe {
        victory_blood_tsv2_sort_dedup_merge_slots(
            slots.as_mut_ptr(),
            count,
            count as u64,
            scratch.as_mut_ptr(),
            scratch.len(),
            counts.as_mut_ptr(),
            counts.len(),
            out_ranges.as_mut_ptr(),
            out_ranges.len(),
            max_ranges as u64,
            merge_gap,
        )
    };
    if raw == TSV2_FAIL {
        return None;
    }
    let dedup_len = (raw >> 8) as usize;
    let tag = raw & 0xff;
    if tag == TSV2_OVERFLOW_TAG {
        Some(MergeSlotsOut::Overflow { dedup_len })
    } else {
        Some(MergeSlotsOut::Ranges { dedup_len, range_count: tag as usize })
    }
}

/// Bit-exact XXH3-64 batch digest for `n_slots` contiguous 32-byte descriptor slots.
#[inline]
pub fn digest_slots_xxh3(table: &[u8], out_digests: &mut [u64]) -> bool {
    let n_slots = out_digests.len();
    // SAFETY: `table` and `out_digests` are live slices; Blood validates lengths and has zero traps.
    unsafe {
        victory_blood_tsv2_digest_slots_xxh3(
            table.as_ptr(),
            table.len(),
            n_slots as u64,
            out_digests.as_mut_ptr(),
            out_digests.len(),
        ) != 0
    }
}

/// Bit-exact XXH3-64 digest of a single 32-byte descriptor slot.
#[inline]
pub fn digest_slot32_xxh3(slot: &[u8; 32]) -> u64 {
    // SAFETY: `slot` is exactly 32 live bytes; Blood has zero traps.
    unsafe { victory_blood_tsv2_digest_slot32_xxh3(slot.as_ptr(), 32) }
}

/// Fast 256-bit AVX2 ARX+mul batch digest for `n_slots` contiguous 32-byte descriptor slots.
#[inline]
pub fn digest_slots_fast(table: &[u8], out_digests: &mut [u64]) -> bool {
    let n_slots = out_digests.len();
    // SAFETY: `table` and `out_digests` are live slices; Blood validates lengths and has zero traps.
    unsafe {
        victory_blood_tsv2_digest_slots_fast(
            table.as_ptr(),
            table.len(),
            n_slots as u64,
            out_digests.as_mut_ptr(),
            out_digests.len(),
        ) != 0
    }
}

/// AVX2 `u64x4` SoA run lookup (`lo[i] <= buf && end <= hi[i]` and bit `i` of `valid_mask`).
#[inline]
pub fn find_run_avx2(lo: &[u64], hi: &[u64], valid_mask: u64, buf: u64, end: u64, len: usize) -> Option<usize> {
    // SAFETY: `lo` and `hi` are live slices; Blood validates `len` and has zero traps.
    let idx = unsafe {
        victory_blood_tsv2_find_run_avx2(
            lo.as_ptr(),
            lo.len(),
            hi.as_ptr(),
            hi.len(),
            valid_mask,
            buf,
            end,
            len as u64,
        )
    };
    (idx != TSV2_NOT_FOUND).then_some(idx as usize)
}
