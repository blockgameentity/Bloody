//! Safe Rust wrappers for `blood/kernels/table_scan_v3.blood` (W9-13: `write_gen_pages_raw`
//! & `table_cache` hot loops using Patch #13's `std.simd.u8x32.movemask` / `vpmovmskb`).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_TABLE_SCAN_V3=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const TSV3_NOT_FOUND: u64 = u64::MAX;
pub const TSV3_FAIL: u64 = u64::MAX;
pub const TSV3_MAX_SLOTS: usize = 256;

/// Result of [`scan_slot_tags`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotScan {
    /// Number of slots examined (including a stopping foreign slot if `stopped_foreign`).
    pub scanned_len: usize,
    /// Number of zero slots (`bytes[0..12] == 0`) seen before stopping.
    pub zeros: u64,
    /// Number of `VIEW_TAG` (`0x4549_5676`) slots seen before stopping.
    pub records: u64,
    /// Whether the scan stopped at a non-zero, non-tag foreign slot.
    pub stopped_foreign: bool,
    /// Whether any slot in `0..min(4, max_slots)` matched `VIEW_TAG`.
    pub probe_has_tag: bool,
}

/// Result of scanning one contiguous AoS segment of `(gen, start, end)` entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapSeg {
    /// Reached an entry with `gen <= since` without overlap; stop searching.
    Clean,
    /// Found an overlapping entry with `gen > since`.
    Hit,
    /// Exhausted this segment with all `gen > since` and no overlap; check older segment.
    Continue,
}

unsafe extern "C" {
    fn victory_blood_table_scan_v3_anchor() -> u64;
    fn victory_blood_tsv3_write_gen_pages(
        base_addr: u64,
        buckets_mask: u64,
        first: u64,
        last: u64,
        acc_in: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tsv3_write_gen_pages_pair(
        base_addr: u64,
        buckets_mask: u64,
        first: u64,
        last_a: u64,
        last_b: u64,
        acc_in: u64,
        out_pair: *mut u64,
        out_pair_len: usize,
    ) -> u32;
    fn victory_blood_tsv3_write_gen_chunks(
        base_addr: u64,
        buckets_mask: u64,
        first: u64,
        last: u64,
        acc_in: u64,
    ) -> u64;
    fn victory_blood_tsv3_scan_slot_tags(
        table: *const u8,
        table_len: usize,
        max_slots: u64,
        out_record_bits: *mut u64,
        out_record_bits_len: usize,
    ) -> u64;
    fn victory_blood_tsv3_diff_bytes_u8x32(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        n_bytes: u64,
    ) -> u64;
    fn victory_blood_tsv3_log_overlap_aos(
        entries: *const u64,
        entries_len: usize,
        count: u64,
        since: u64,
        target: u64,
        target_end: u64,
    ) -> u32;
}

/// Ensures the linker retains all `table_scan_v3` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_table_scan_v3_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `table_scan_v3.blood`.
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

/// Whether `table_scan_v3` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_TABLE_SCAN_V3=0|off|false` disables).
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
    let env_on = std::env::var("VICTORY_BLOOD_TABLE_SCAN_V3")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Acquire-atomic hash mix over `PaddedGen` (64 B stride) for `first..=last`.
///
/// # Safety
/// `base_addr + ((at & buckets_mask) * 64)` must be a valid 8-byte-aligned readable
/// `u64` / `AtomicU64` for every `at` in `first..=last`.
#[inline]
pub unsafe fn write_gen_pages_raw(
    base_addr: u64,
    buckets_mask: u64,
    first: u64,
    last: u64,
    acc: u64,
) -> u64 {
    // SAFETY: caller guarantees valid aligned atomic table spanning `buckets_mask + 1` entries.
    unsafe { victory_blood_tsv3_write_gen_pages(base_addr, buckets_mask, first, last, acc) }
}

/// Fused single-pass Acquire-atomic digest for two `PAGE_GEN` ranges sharing `first`:
/// returns `(digest(first..=last_a), digest(first..=last_b))`.
///
/// # Safety
/// `base_addr + ((at & buckets_mask) * 64)` must be a valid 8-byte-aligned readable
/// `u64` / `AtomicU64` for every `at` in `first..=max(last_a, last_b)`.
#[inline]
pub unsafe fn write_gen_pages_pair_raw(
    base_addr: u64,
    buckets_mask: u64,
    first: u64,
    last_a: u64,
    last_b: u64,
    acc: u64,
) -> (u64, u64) {
    let mut pair = [0u64; 2];
    // SAFETY: caller guarantees valid aligned atomic table; `pair` has length 2.
    unsafe {
        let _ = victory_blood_tsv3_write_gen_pages_pair(
            base_addr,
            buckets_mask,
            first,
            last_a,
            last_b,
            acc,
            pair.as_mut_ptr(),
            2,
        );
    }
    (pair[0], pair[1])
}

/// Acquire-atomic hash mix over contiguous `CHUNK_GEN` (8 B stride) for `first..=last`.
///
/// # Safety
/// `base_addr + ((at & buckets_mask) * 8)` must be a valid 8-byte-aligned readable
/// `u64` / `AtomicU64` for every `at` in `first..=last`.
#[inline]
pub unsafe fn write_gen_chunks_raw(
    base_addr: u64,
    buckets_mask: u64,
    first: u64,
    last: u64,
    acc: u64,
) -> u64 {
    // SAFETY: caller guarantees valid aligned atomic table spanning `buckets_mask + 1` entries.
    unsafe { victory_blood_tsv3_write_gen_chunks(base_addr, buckets_mask, first, last, acc) }
}

/// Classifies up to `max_slots` (<= 256) contiguous 32-byte descriptor slots using
/// Patch #13's `std.simd.u8x32.movemask` (`vpmovmskb`).
#[inline]
pub fn scan_slot_tags(
    table: &[u8],
    max_slots: usize,
    out_record_bits: &mut [u64; 4],
) -> Option<SlotScan> {
    if max_slots > TSV3_MAX_SLOTS || max_slots.saturating_mul(32) > table.len() {
        return None;
    }
    // SAFETY: `table` covers `max_slots * 32` live bytes; `out_record_bits` is 4 exclusive `u64`s.
    let raw = unsafe {
        victory_blood_tsv3_scan_slot_tags(
            table.as_ptr(),
            table.len(),
            max_slots as u64,
            out_record_bits.as_mut_ptr(),
            4,
        )
    };
    if raw == TSV3_FAIL {
        return None;
    }
    Some(SlotScan {
        scanned_len: (raw & 0xffff) as usize,
        zeros: (raw >> 16) & 0xffff,
        records: (raw >> 32) & 0xffff,
        stopped_foreign: (raw & (1u64 << 48)) != 0,
        probe_has_tag: (raw & (1u64 << 49)) != 0,
    })
}

/// Raw-pointer wrapper around [`scan_slot_tags`] for readable descriptor-heap memory.
///
/// # Safety
/// `table_host..table_host + max_slots * 32` must be live and readable for `max_slots <= 256`.
#[inline]
pub unsafe fn scan_slot_tags_raw(
    table_host: u64,
    max_slots: usize,
    out_record_bits: &mut [u64; 4],
) -> Option<SlotScan> {
    if max_slots > TSV3_MAX_SLOTS || table_host < 0x10000 {
        return None;
    }
    let bytes = max_slots * 32;
    // SAFETY: caller guarantees `table_host..table_host + bytes` is live and readable.
    let raw = unsafe {
        victory_blood_tsv3_scan_slot_tags(
            table_host as *const u8,
            bytes,
            max_slots as u64,
            out_record_bits.as_mut_ptr(),
            4,
        )
    };
    if raw == TSV3_FAIL {
        return None;
    }
    Some(SlotScan {
        scanned_len: (raw & 0xffff) as usize,
        zeros: (raw >> 16) & 0xffff,
        records: (raw >> 32) & 0xffff,
        stopped_foreign: (raw & (1u64 << 48)) != 0,
        probe_has_tag: (raw & (1u64 << 49)) != 0,
    })
}

/// 2x-unrolled Patch #13 `u8x32.movemask` (`vpmovmskb`) byte-diff finder (64 B/iter).
/// Returns the offset of the first differing byte within `0..n_bytes.min(a.len()).min(b.len())`.
#[inline]
pub fn diff_bytes_u8x32(a: &[u8], b: &[u8], n_bytes: usize) -> Option<usize> {
    // SAFETY: `a` and `b` are live slices; Blood clamps to `min(a.len(), b.len(), n_bytes)`.
    let off = unsafe {
        victory_blood_tsv3_diff_bytes_u8x32(
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
            n_bytes as u64,
        )
    };
    (off != TSV3_NOT_FOUND).then_some(off as usize)
}

/// Reverse scan over a contiguous AoS slice of `(gen, start, end)` tuples.
/// Zero-copy adapter over `VecDeque::as_slices()`.
#[inline]
pub fn log_overlap_aos(
    entries: &[(u64, u64, u64)],
    since: u64,
    target: u64,
    target_end: u64,
) -> Option<OverlapSeg> {
    let count = entries.len();
    if count == 0 {
        return Some(OverlapSeg::Continue);
    }
    // SAFETY: `(u64, u64, u64)` has exact layout of 3 contiguous `u64` words (size 24, align 8).
    let words = unsafe { std::slice::from_raw_parts(entries.as_ptr().cast::<u64>(), count * 3) };
    // SAFETY: `words` is a live slice of `count * 3` elements; Blood validates bounds and has zero traps.
    let rc = unsafe {
        victory_blood_tsv3_log_overlap_aos(
            words.as_ptr(),
            words.len(),
            count as u64,
            since,
            target,
            target_end,
        )
    };
    match rc {
        0 => Some(OverlapSeg::Clean),
        1 => Some(OverlapSeg::Hit),
        2 => Some(OverlapSeg::Continue),
        _ => None,
    }
}
