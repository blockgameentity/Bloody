//! Safe wrappers for `blood/kernels/devmem_ops.blood`:
//! seam delta range extraction, AVX2 all-zero block scan, sorted interval union,
//! single-pass upload segment clipping/coalescing, and branchless gap lookup.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Sentinel returned by `victory_blood_upload_segments` when clipped segments are not ascending.
const UNSORTED: u64 = u64::MAX - 1;

unsafe extern "C" {
    fn victory_blood_seam_delta_ranges(
        shadow: *const u8,
        shadow_len: usize,
        mem: *const u8,
        mem_len: usize,
        out_starts: *mut u64,
        out_starts_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
    ) -> u64;
    fn victory_blood_zero_blocks(
        vram: *const u8,
        vram_len: usize,
        block: u64,
        out_is_zero: *mut u8,
        out_is_zero_len: usize,
    ) -> u64;
    fn victory_blood_spans_union(
        a: *const u64,
        a_len: usize,
        b: *const u64,
        b_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
    fn victory_blood_upload_segments(
        data: *const u64,
        data_len: usize,
        start: u64,
        len: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
    fn victory_blood_gap_in_spans(
        spans: *const u64,
        spans_len: usize,
        address: u64,
        lo: u64,
        hi: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u32;
}

/// Whether this CPU supports the ISA features the Blood kernels target (AVX2 + BMI1/2 + LZCNT).
#[inline]
pub fn supported() -> bool {
    static OK: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let ok = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt");
        OK.store(if ok { 2 } else { 1 }, Relaxed);
        ok
    }
    match OK.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

/// `VICTORY_BLOOD_DEVMEM_OPS` (default on when AVX2/BMI1/2/LZCNT present; `=0` disables).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = supported()
            && std::env::var_os("VICTORY_BLOOD_DEVMEM_OPS").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

/// Exact `(start, end)` byte ranges where `shadow[i] != mem[i]` into `out_starts` / `out_ends`.
/// Returns `None` on mismatched lengths or insufficient output capacity.
#[inline]
pub fn seam_delta_ranges(
    shadow: &[u8],
    mem: &[u8],
    out_starts: &mut [u64],
    out_ends: &mut [u64],
) -> Option<usize> {
    // SAFETY: live slices with their lengths; outputs are exclusive from inputs and each other.
    let n = unsafe {
        victory_blood_seam_delta_ranges(
            shadow.as_ptr(),
            shadow.len(),
            mem.as_ptr(),
            mem.len(),
            out_starts.as_mut_ptr(),
            out_starts.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Scans `vram` in `block`-byte chunks, writing `1` to `out_is_zero[i]` if chunk `i` is all zero,
/// else `0`. Returns chunk count, or `None` if `block == 0` or `out_is_zero` is too short.
#[inline]
pub fn zero_blocks(vram: &[u8], block: usize, out_is_zero: &mut [u8]) -> Option<usize> {
    // SAFETY: live slices with their lengths; output is exclusive from input.
    let n = unsafe {
        victory_blood_zero_blocks(
            vram.as_ptr(),
            vram.len(),
            block as u64,
            out_is_zero.as_mut_ptr(),
            out_is_zero.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Merged union of two sorted disjoint `[lo, hi)` interval lists into `out` (length >= `a.len() + b.len()`).
/// Returns output span count, or `None` on short output.
#[inline]
pub fn spans_union(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut [(u64, u64)]) -> Option<usize> {
    // SAFETY: `(u64, u64)` is a two-element homogeneous tuple with layout `[u64; 2]` on all targets.
    let (a_u, b_u, o_u) = unsafe {
        (
            std::slice::from_raw_parts(a.as_ptr().cast::<u64>(), a.len() * 2),
            std::slice::from_raw_parts(b.as_ptr().cast::<u64>(), b.len() * 2),
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u64>(), out.len() * 2),
        )
    };
    // SAFETY: live slices with their lengths; output is exclusive from inputs.
    let n = unsafe {
        victory_blood_spans_union(
            a_u.as_ptr(),
            a_u.len(),
            b_u.as_ptr(),
            b_u.len(),
            o_u.as_mut_ptr(),
            o_u.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Result of [`upload_segments`]: count of coalesced segments, unsorted input, or invalid/short output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadSegsResult {
    Ok(usize),
    Unsorted,
    Error,
}

/// Single-pass clip & coalesce of `(offset, len)` ranges to `[start, start + len)`, chunk-relative.
#[inline]
pub fn upload_segments(
    data: &[(u64, u64)],
    start: u64,
    len: u64,
    out: &mut [(u64, u64)],
) -> UploadSegsResult {
    // SAFETY: `(u64, u64)` has identical layout to `[u64; 2]`.
    let (d_u, o_u) = unsafe {
        (
            std::slice::from_raw_parts(data.as_ptr().cast::<u64>(), data.len() * 2),
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u64>(), out.len() * 2),
        )
    };
    // SAFETY: live slices with their lengths; output is exclusive from input.
    let n = unsafe {
        victory_blood_upload_segments(
            d_u.as_ptr(),
            d_u.len(),
            start,
            len,
            o_u.as_mut_ptr(),
            o_u.len(),
        )
    };
    match n {
        u64::MAX => UploadSegsResult::Error,
        UNSORTED => UploadSegsResult::Unsorted,
        _ => UploadSegsResult::Ok(n as usize),
    }
}

/// Branchless binary-search lookup of the uncovered sub-interval of `[lo, hi)` containing `address`.
#[inline]
pub fn gap_in_spans(spans: &[(u64, u64)], address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    // SAFETY: `(u64, u64)` has identical layout to `[u64; 2]`.
    let s_u = unsafe { std::slice::from_raw_parts(spans.as_ptr().cast::<u64>(), spans.len() * 2) };
    let mut out = [0u64; 2];
    // SAFETY: live slices with their lengths; `out` is stack-local.
    let found = unsafe {
        victory_blood_gap_in_spans(
            s_u.as_ptr(),
            s_u.len(),
            address,
            lo,
            hi,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (found == 1).then_some((out[0], out[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 64 << 10;

    #[test]
    fn seam_delta_ranges_matches_edges_and_multi_chunk_runs() {
        let n = 65536usize;
        let shadow = vec![0xAAu8; n];
        let mut mem = shadow.clone();
        let mut s = vec![0u64; n / 2 + 1];
        let mut e = vec![0u64; n / 2 + 1];
        assert_eq!(seam_delta_ranges(&shadow, &mem, &mut s, &mut e), Some(0));

        // Single byte at 0, run spanning 128-byte boundary (120..140), full 32B chunk (256..288),
        // run spanning 32B boundary (510..550), single byte at end.
        mem[0] = 1;
        for b in &mut mem[120..140] {
            *b = 2;
        }
        for b in &mut mem[256..288] {
            *b = 3;
        }
        for b in &mut mem[510..550] {
            *b = 4;
        }
        mem[n - 1] = 5;
        let got = seam_delta_ranges(&shadow, &mem, &mut s, &mut e).unwrap();
        let ranges: Vec<(u64, u64)> = (0..got).map(|i| (s[i], e[i])).collect();
        assert_eq!(
            ranges,
            vec![(0, 1), (120, 140), (256, 288), (510, 550), (65535, 65536)]
        );
        // Short output returns None.
        assert_eq!(seam_delta_ranges(&shadow, &mem, &mut s[..2], &mut e[..2]), None);
        // All-differing buffer emits one range [0, n].
        let all_diff = vec![0x55u8; 300];
        let all_ref = vec![0x11u8; 300];
        let k = seam_delta_ranges(&all_ref, &all_diff, &mut s, &mut e).unwrap();
        assert_eq!((k, s[0], e[0]), (1, 0, 300));
        // Short tail (< 32 bytes).
        let (sa, ma) = ([1u8, 2, 3, 4, 5], [1u8, 9, 9, 4, 8]);
        let k = seam_delta_ranges(&sa, &ma, &mut s, &mut e).unwrap();
        let got_tail: Vec<(u64, u64)> = (0..k).map(|i| (s[i], e[i])).collect();
        assert_eq!(got_tail, vec![(1, 3), (4, 5)]);
    }

    #[test]
    fn zero_blocks_handles_all_zero_dirty_and_short_tail() {
        let mut buf = vec![0u8; 4 * 4096 + 37];
        buf[4096 + 150] = 1; // block 1 dirty
        buf[3 * 4096 + 4095] = 0x80; // block 3 dirty
        let mut flags = [0u8; 5];
        assert_eq!(zero_blocks(&buf, 4096, &mut flags), Some(5));
        assert_eq!(flags, [1, 0, 1, 0, 1]);
        buf[4 * 4096 + 36] = 7; // tail byte dirty
        assert_eq!(zero_blocks(&buf, 4096, &mut flags), Some(5));
        assert_eq!(flags, [1, 0, 1, 0, 0]);
        assert_eq!(zero_blocks(&buf, 0, &mut flags), None);
        assert_eq!(zero_blocks(&buf, 4096, &mut flags[..2]), None);
        assert_eq!(zero_blocks(&[], 4096, &mut []), Some(0));
    }

    #[test]
    fn spans_union_merges_and_copies_tails() {
        let a = [(0, 2 * G), (4 * G, 5 * G), (10 * G, 11 * G), (12 * G, 13 * G), (14 * G, 15 * G)];
        let b = [(2 * G, 4 * G), (8 * G, 9 * G)];
        let mut out = vec![(0u64, 0u64); a.len() + b.len()];
        let n = spans_union(&a, &b, &mut out).unwrap();
        assert_eq!(
            &out[..n],
            &[(0, 5 * G), (8 * G, 9 * G), (10 * G, 11 * G), (12 * G, 13 * G), (14 * G, 15 * G)]
        );
        assert_eq!(spans_union(&a, &b, &mut out[..2]), None);
        let n = spans_union(&[], &b, &mut out).unwrap();
        assert_eq!(&out[..n], &b);
    }

    #[test]
    fn upload_segments_clips_coalesces_and_flags_unsorted() {
        let data = [(0, 0x1000), (0x1800, 0x1000), (0x2800, 0x800), (0x4000, 0x2000)];
        let mut out = vec![(0u64, 0u64); data.len()];
        assert_eq!(upload_segments(&data, 0x1000, 0x4000, &mut out), UploadSegsResult::Ok(2));
        assert_eq!(&out[..2], &[(0x800, 0x1800), (0x3000, 0x1000)]);
        let unsorted = [(0x3000, 0x1000), (0x1000, 0x1000)];
        assert_eq!(upload_segments(&unsorted, 0, 0x8000, &mut out), UploadSegsResult::Unsorted);
        assert_eq!(upload_segments(&[], 0, 0x1000, &mut out), UploadSegsResult::Ok(0));
    }

    #[test]
    fn gap_in_spans_matches_model() {
        let spans = [(2 * G, 3 * G), (5 * G, 8 * G), (10 * G, 11 * G)];
        assert_eq!(gap_in_spans(&spans, 0, 0, 12 * G), Some((0, 2 * G)));
        assert_eq!(gap_in_spans(&spans, 2 * G, 0, 12 * G), None);
        assert_eq!(gap_in_spans(&spans, 3 * G, 0, 12 * G), Some((3 * G, 5 * G)));
        assert_eq!(gap_in_spans(&spans, 4 * G + 123, 0, 12 * G), Some((3 * G, 5 * G)));
        assert_eq!(gap_in_spans(&spans, 7 * G, 0, 12 * G), None);
        assert_eq!(gap_in_spans(&spans, 9 * G, 0, 12 * G), Some((8 * G, 10 * G)));
        assert_eq!(gap_in_spans(&spans, 11 * G, 0, 12 * G), Some((11 * G, 12 * G)));
        assert_eq!(gap_in_spans(&spans, 12 * G, 0, 12 * G), None);
        assert_eq!(gap_in_spans(&spans, G, G, 2 * G), Some((G, 2 * G)));
        assert_eq!(gap_in_spans(&[], G, 0, 4 * G), Some((0, 4 * G)));
    }
}
