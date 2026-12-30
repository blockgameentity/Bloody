//! Safe Rust wrappers for `blood/kernels/dstorage_fast.blood` (W11-07).
//!
//! Zero-trap, 100%-safe AVX2 Blood kernels using Patch #13 (`vpmovmskb`) and
//! Patch #14 (`vpshufb`, `vmovmskps`).
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_DSTORAGE_FAST=0|off|false` disables.

use std::cell::RefCell;
use std::sync::OnceLock;

use victory_formats::bcpack::{Error, Layout};

use crate::bcpack::LaneTables;
use crate::bcpack_blocks::{BlockTables, unpack_records};

unsafe extern "C" {
    fn victory_blood_dstorage_fast_anchor() -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_ds_bcpack_lanes_v2(
        ent: *const u64,
        ent_len: usize,
        starts: *const i32,
        starts_len: usize,
        keep: *const u8,
        keep_len: usize,
        spread: *const u64,
        spread_len: usize,
        widths: *const u8,
        widths_len: usize,
        src: *const u8,
        src_len: usize,
        out: *mut u8,
        out_len: usize,
        lanes: u32,
        per: u32,
    ) -> u32;
    fn victory_blood_ds_ranges_disjoint(ranges: *const u64, ranges_len: usize, count: u64) -> u32;
    fn victory_blood_ds_ranges_overlap(
        a: *const u64,
        a_len: usize,
        na: u64,
        b: *const u64,
        b_len: usize,
        nb: u64,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_ds_coalesce_spans(
        items: *const u64,
        items_len: usize,
        item_count: u64,
        base_gap: u64,
        hard_gap: u64,
        max_span: u64,
        amortize_extra_gap: u32,
        out_spans: *mut u64,
        out_spans_len: usize,
        span_cap: u64,
    ) -> u64;
    fn victory_blood_ds_mark_unspanned(
        spanned: *const u8,
        spanned_len: usize,
        n: u64,
        out_idx: *mut u64,
        out_idx_len: usize,
    ) -> u64;
    fn victory_blood_ds_copy_avx2(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u32;
}

const _: () = {
    assert!(std::mem::size_of::<(usize, usize)>() == 16);
    assert!(std::mem::offset_of!((usize, usize), 0) == 0);
    assert!(std::mem::offset_of!((usize, usize), 1) == 8);
    assert!(std::mem::size_of::<[u64; 4]>() == 32);
    assert!(std::mem::size_of::<[u64; 5]>() == 40);
};

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `dstorage_fast.blood`.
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

/// Parses `VICTORY_BLOOD_DSTORAGE_FAST`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `dstorage_fast` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_DSTORAGE_FAST").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `dstorage_fast.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_dstorage_fast_anchor() }
}

/// Runs the Patch #14 `vpshufb` + `vmovmskps` BCPack rANS lane decoder (`LaneTables` compatible).
#[inline]
pub fn bcpack_lanes_v2(
    tables: &LaneTables,
    widths: &[u8],
    per: usize,
    src: &[u8],
    out: &mut [u8],
) -> bool {
    let mut padded = [0u8; 16];
    let Some(head) = padded.get_mut(..widths.len()) else {
        return false;
    };
    head.copy_from_slice(widths);
    // SAFETY: live slices with their exact lengths; `out` is exclusive and disjoint from inputs.
    let status = unsafe {
        victory_blood_ds_bcpack_lanes_v2(
            tables.ent.as_ptr(),
            tables.ent.len(),
            tables.starts.as_ptr(),
            tables.starts.len(),
            tables.keep.as_ptr(),
            tables.keep.len(),
            tables.spread.as_ptr(),
            tables.spread.len(),
            padded.as_ptr(),
            padded.len(),
            src.as_ptr(),
            src.len(),
            out.as_mut_ptr(),
            out.len(),
            widths.len() as u32,
            per as u32,
        )
    };
    status == 0
}

/// Decodes BCPack using `bcpack_lanes_v2` (into reusable TLS scratch) + Blood block assembly.
pub fn decode_bcpack_v2(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    lanes: &LaneTables,
    bt: &BlockTables,
) -> Result<(), Error> {
    let layout = Layout::of(bc, dst.len())?;
    let stride = 16 * layout.per;
    let rec_len = (dst.len() / layout.block) * stride;
    thread_local! {
        static REC_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    REC_SCRATCH.with(|cell| {
        let mut rec = cell.borrow_mut();
        if rec.len() < rec_len {
            rec.resize(rec_len, 0);
        }
        let slice = &mut rec[..rec_len];
        let res = if !bcpack_lanes_v2(lanes, layout.widths, layout.per, src, slice) {
            Err(Error("the stream ends early or is corrupt"))
        } else {
            unpack_records(bc, slice, stride, dst, bt)
        };
        if rec.capacity() > (1 << 20) {
            rec.truncate(256 << 10);
            rec.shrink_to(256 << 10);
        }
        res
    })
}

/// Checks whether sorted interleaved `(start, end)` pairs satisfy `end[i] <= start[i + 1]`.
#[inline]
pub fn ranges_disjoint(ranges: &[(usize, usize)]) -> bool {
    if ranges.len() < 2 {
        return true;
    }
    // SAFETY: on 64-bit, `[(usize, usize)]` has identical layout to contiguous `[u64; 2]` pairs.
    #[cfg(target_pointer_width = "64")]
    unsafe {
        victory_blood_ds_ranges_disjoint(
            ranges.as_ptr().cast::<u64>(),
            ranges.len().saturating_mul(2),
            ranges.len() as u64,
        ) != 0
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        ranges.windows(2).all(|w| w[0].1 <= w[1].0)
    }
}

/// Checks whether two sorted, non-overlapping half-open `(start, end)` slices intersect.
#[inline]
pub fn ranges_overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    // SAFETY: on 64-bit, `[(usize, usize)]` has identical layout to contiguous `[u64; 2]` pairs.
    #[cfg(target_pointer_width = "64")]
    unsafe {
        victory_blood_ds_ranges_overlap(
            a.as_ptr().cast::<u64>(),
            a.len().saturating_mul(2),
            a.len() as u64,
            b.as_ptr().cast::<u64>(),
            b.len().saturating_mul(2),
            b.len() as u64,
        ) != 0
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            let (sa, ea) = a[i];
            if sa >= ea {
                i += 1;
                continue;
            }
            let (sb, eb) = b[j];
            if sb >= eb {
                j += 1;
                continue;
            }
            if sa < eb && sb < ea {
                return true;
            }
            if ea <= sb {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }
}

/// Coalesces sorted `[file, start, end, idx]` items into `[file, start, end, first, count]` spans.
/// Returns `Some(span_count)` or `None` if `out_spans` capacity is insufficient or input is malformed.
#[inline]
pub fn coalesce_spans(
    items: &[[u64; 4]],
    base_gap: u64,
    hard_gap: u64,
    max_span: u64,
    amortize_extra_gap: bool,
    out_spans: &mut [[u64; 5]],
) -> Option<usize> {
    let n = items.len();
    let cap = out_spans.len();
    // SAFETY: contiguous `[u64; 4]` and `[u64; 5]` buffers; Blood validates all bounds upfront.
    let count = unsafe {
        victory_blood_ds_coalesce_spans(
            items.as_ptr().cast::<u64>(),
            n.saturating_mul(4),
            n as u64,
            base_gap,
            hard_gap,
            max_span,
            u32::from(amortize_extra_gap),
            out_spans.as_mut_ptr().cast::<u64>(),
            cap.saturating_mul(5),
            cap as u64,
        )
    };
    (count != u64::MAX).then_some(count as usize)
}

/// Scans `spanned` (`0` = unspanned, `1` = spanned) via `vpmovmskb` and writes unspanned indices.
/// Returns `Some(written)` or `None` if `out_idx.len() < spanned.len()`.
#[inline]
pub fn mark_unspanned(spanned: &[u8], out_idx: &mut [u64]) -> Option<usize> {
    let n = spanned.len();
    // SAFETY: live disjoint slices; Blood validates `out_idx.len() >= n`.
    let w = unsafe {
        victory_blood_ds_mark_unspanned(
            spanned.as_ptr(),
            n,
            n as u64,
            out_idx.as_mut_ptr(),
            out_idx.len(),
        )
    };
    (w != u64::MAX).then_some(w as usize)
}

/// Non-overlapping 128 B/iter AVX2 `u8x32` copy (benchmark candidate vs `copy_from_slice`).
#[inline]
pub fn copy_avx2(src: &[u8], dst: &mut [u8]) -> bool {
    // SAFETY: live disjoint slices; Blood checks `dst.len() >= src.len()`.
    unsafe { victory_blood_ds_copy_avx2(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len()) != 0 }
}
