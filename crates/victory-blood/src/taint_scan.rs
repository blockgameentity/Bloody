//! Safe Rust wrapper around `blood/kernels/taint_scan.blood` (AVX2 `u64x4` SoA overlap scans).

pub const TAINT_MISS: u64 = u64::MAX;

unsafe extern "C" {
    fn victory_blood_taint_overlap_1_u64x4(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        s0: u64,
        e0: u64,
    ) -> u64;

    fn victory_blood_taint_overlap_2_u64x4(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        s0: u64,
        e0: u64,
        s1: u64,
        e1: u64,
    ) -> u64;

    fn victory_blood_taint_overlap_1_u64x4_x2(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        s0: u64,
        e0: u64,
    ) -> u64;

    fn victory_blood_taint_overlap_2_u64x4_x2(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        s0: u64,
        e0: u64,
        s1: u64,
        e1: u64,
    ) -> u64;
}

/// Returns the first index `i` where `[starts[i], ends[i])` overlaps `[s0, e0)`.
#[inline]
pub fn overlap_1(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_taint_overlap_1_u64x4(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            s0,
            e0,
        )
    };
    (idx != TAINT_MISS).then_some(idx as usize)
}

/// Returns the first index `i` where `[starts[i], ends[i])` overlaps `[s0, e0)` or `[s1, e1)`.
#[inline]
pub fn overlap_2(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_taint_overlap_2_u64x4(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            s0,
            e0,
            s1,
            e1,
        )
    };
    (idx != TAINT_MISS).then_some(idx as usize)
}

/// 2x-unrolled variant (8 entries/iter) of [`overlap_1`].
#[inline]
pub fn overlap_1_x2(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_taint_overlap_1_u64x4_x2(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            s0,
            e0,
        )
    };
    (idx != TAINT_MISS).then_some(idx as usize)
}

/// 2x-unrolled variant (8 entries/iter) of [`overlap_2`].
#[inline]
pub fn overlap_2_x2(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_taint_overlap_2_u64x4_x2(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            s0,
            e0,
            s1,
            e1,
        )
    };
    (idx != TAINT_MISS).then_some(idx as usize)
}

/// Size threshold at which the 2x-unrolled (8 entries/iter) AVX2 kernel beats 4 entries/iter.
const X2_THRESHOLD: usize = 128;

/// Returns the first index `i` where `[starts[i], ends[i])` overlaps `[s0, e0)`, picking the
/// 4-wide or 8-wide Blood AVX2 kernel based on slice length.
#[inline]
pub fn overlap_1_auto(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    if starts.len() >= X2_THRESHOLD {
        overlap_1_x2(starts, ends, s0, e0)
    } else {
        overlap_1(starts, ends, s0, e0)
    }
}

/// Returns the first index `i` where `[starts[i], ends[i])` overlaps `[s0, e0)` or `[s1, e1)`,
/// picking the 4-wide or 8-wide Blood AVX2 kernel based on slice length.
#[inline]
pub fn overlap_2_auto(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    if starts.len() >= X2_THRESHOLD {
        overlap_2_x2(starts, ends, s0, e0, s1, e1)
    } else {
        overlap_2(starts, ends, s0, e0, s1, e1)
    }
}

/// Returns the first index `i` where `[starts[i], ends[i])` overlaps any `(s, e)` in `spans`.
/// Uses the 1-span and 2-span AVX2 Blood kernels, narrowing the upper bound `limit` on each hit.
#[inline]
pub fn overlap_spans(starts: &[u64], ends: &[u64], spans: &[(u64, u64)]) -> Option<usize> {
    let n = starts.len().min(ends.len());
    if n == 0 || spans.is_empty() {
        return None;
    }
    match spans {
        [(s0, e0)] => overlap_1_auto(&starts[..n], &ends[..n], *s0, *e0),
        [(s0, e0), (s1, e1)] => overlap_2_auto(&starts[..n], &ends[..n], *s0, *e0, *s1, *e1),
        _ => {
            let mut limit = n;
            let mut best: Option<usize> = None;
            let mut chunks = spans.chunks_exact(2);
            for chunk in &mut chunks {
                if limit == 0 {
                    break;
                }
                let (s0, e0) = chunk[0];
                let (s1, e1) = chunk[1];
                if let Some(i) = overlap_2_auto(&starts[..limit], &ends[..limit], s0, e0, s1, e1) {
                    best = Some(i);
                    limit = i;
                }
            }
            if limit > 0
                && let Some(&(s0, e0)) = chunks.remainder().first()
                && let Some(i) = overlap_1_auto(&starts[..limit], &ends[..limit], s0, e0)
            {
                best = Some(i);
            }
            best
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_overlap_1(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
        if s0 >= e0 {
            return None;
        }
        let n = starts.len().min(ends.len());
        (0..n).find(|&i| starts[i] < e0 && s0 < ends[i])
    }

    fn ref_overlap_2(
        starts: &[u64],
        ends: &[u64],
        s0: u64,
        e0: u64,
        s1: u64,
        e1: u64,
    ) -> Option<usize> {
        let a = ref_overlap_1(starts, ends, s0, e0);
        let b = ref_overlap_1(starts, ends, s1, e1);
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        }
    }

    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    #[test]
    fn parity_sizes_edges_and_high_bit_unsigned() {
        // Explicit unsigned high-bit boundary cases (catches signed vpcmpgtq bugs).
        let hi = 1u64 << 63;
        let starts = [
            0,
            10,
            hi - 5,
            hi,
            hi + 100,
            u64::MAX - 10,
            u64::MAX - 1,
            0x7fff_ffff_ffff_fff0,
            0x8000_0000_0000_0000,
        ];
        let ends = [
            5,
            20,
            hi + 5,
            hi + 10,
            hi + 200,
            u64::MAX - 2,
            u64::MAX,
            0x8000_0000_0000_0010,
            0xffff_ffff_ffff_ffff,
        ];
        let queries = [
            (0, 0),
            (5, 5),
            (5, 10),
            (19, 20),
            (20, 30),
            (hi - 10, hi - 5),
            (hi - 6, hi - 4),
            (hi - 1, hi + 1),
            (hi, hi + 1),
            (hi + 9, hi + 10),
            (hi + 10, hi + 50),
            (hi + 150, hi + 250),
            (u64::MAX - 3, u64::MAX - 1),
            (u64::MAX - 2, u64::MAX - 1),
            (u64::MAX - 1, u64::MAX),
            (u64::MAX, u64::MAX),
            (10, 5),
            (0, u64::MAX),
            (0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0001),
        ];
        for &(s0, e0) in &queries {
            let want = ref_overlap_1(&starts, &ends, s0, e0);
            assert_eq!(overlap_1(&starts, &ends, s0, e0), want, "1s [{s0:#x},{e0:#x})");
            assert_eq!(overlap_1_x2(&starts, &ends, s0, e0), want, "1s_x2 [{s0:#x},{e0:#x})");
            for &(s1, e1) in &queries {
                let want2 = ref_overlap_2(&starts, &ends, s0, e0, s1, e1);
                assert_eq!(
                    overlap_2(&starts, &ends, s0, e0, s1, e1),
                    want2,
                    "2s [{s0:#x},{e0:#x}) [{s1:#x},{e1:#x})"
                );
                assert_eq!(
                    overlap_2_x2(&starts, &ends, s0, e0, s1, e1),
                    want2,
                    "2s_x2 [{s0:#x},{e0:#x}) [{s1:#x},{e1:#x})"
                );
            }
        }

        // Sweep all lengths around SIMD boundaries + large sizes.
        let mut seed = 0xdead_beef_cafe_babeu64;
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 256, 1025, 4096] {
            let mut st = Vec::with_capacity(n);
            let mut en = Vec::with_capacity(n);
            for _ in 0..n {
                let a = match next(&mut seed) % 4 {
                    0 => next(&mut seed) & 0xffff_ffff,
                    1 => 0xf3_0000_0000u64 + (next(&mut seed) & 0x3fff_ffff),
                    2 => hi | (next(&mut seed) & 0xffff_ffff),
                    _ => next(&mut seed),
                };
                let len = 1 + (next(&mut seed) & 0xffff);
                st.push(a);
                en.push(a.saturating_add(len));
            }
            for _ in 0..40 {
                let s0 = if n > 0 && next(&mut seed) & 1 == 0 {
                    st[next(&mut seed) as usize % n].wrapping_sub(next(&mut seed) & 0x100)
                } else {
                    next(&mut seed)
                };
                let e0 = s0.saturating_add(1 + (next(&mut seed) & 0x1000));
                let s1 = next(&mut seed);
                let e1 = s1.saturating_add(1 + (next(&mut seed) & 0x1000));
                let w1 = ref_overlap_1(&st, &en, s0, e0);
                let w2 = ref_overlap_2(&st, &en, s0, e0, s1, e1);
                assert_eq!(overlap_1(&st, &en, s0, e0), w1, "n={n}");
                assert_eq!(overlap_1_x2(&st, &en, s0, e0), w1, "x2 n={n}");
                assert_eq!(overlap_2(&st, &en, s0, e0, s1, e1), w2, "2s n={n}");
                assert_eq!(overlap_2_x2(&st, &en, s0, e0, s1, e1), w2, "2s x2 n={n}");
            }
        }
        // Shorter ends slice must not panic or read out of bounds.
        assert_eq!(overlap_1(&[0, 10, 20, 30], &[5, 15], 10, 12), None);
        assert_eq!(overlap_2(&[0, 10, 20, 30], &[5, 15], 10, 12, 20, 25), None);
        // Empty spans slice / multi-span narrowing.
        assert_eq!(overlap_spans(&starts, &ends, &[]), None);
        assert_eq!(
            overlap_spans(&starts, &ends, &[(hi + 150, hi + 200), (12, 15), (0, 1)]),
            Some(0)
        );
    }
}
