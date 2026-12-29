//! Safe Rust wrappers for `blood/kernels/taint_fast.blood` (W5-15 remaining taint + memo hot loops).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; `VICTORY_BLOOD_TAINT_FAST=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const TF_MISS: u64 = u64::MAX;
pub const FREES_LEN: usize = 1 << 18;

/// Outcome of [`l0_verify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L0Verdict {
    Mismatch,
    Hit,
    Stale,
    Err,
}

unsafe extern "C" {
    fn victory_blood_taint_fast_anchor() -> u64;
    fn victory_blood_tf_pair_find(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        s0: u64,
        e0: u64,
    ) -> u64;
    fn victory_blood_tf_page_level_maybe(
        filter: *const u64,
        filter_len: usize,
        lo: u64,
        hi: u64,
        bits: u32,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tf_page_filter_maybe(
        f0: *const u64,
        f0_len: usize,
        f1: *const u64,
        f1_len: usize,
        f2: *const u64,
        f2_len: usize,
        f3: *const u64,
        f3_len: usize,
        held_mask: u32,
        start: u64,
        end: u64,
    ) -> u32;
    fn victory_blood_tf_l0_verify(
        slot_words: *const u32,
        slot_words_len: usize,
        words: *const u32,
        words_len: usize,
        frees: *const u32,
        frees_len: usize,
        frees_table: *const u32,
        frees_table_len: usize,
    ) -> u32;
    fn victory_blood_tf_pairs_eq2(
        a0: *const u64,
        a0_len: usize,
        b0: *const u64,
        b0_len: usize,
        a1: *const u64,
        a1_len: usize,
        b1: *const u64,
        b1_len: usize,
    ) -> u32;
    fn victory_blood_tf_note_ranges_hash(words: *const u64, words_len: usize) -> u64;
    fn victory_blood_tf_readable_memo_get(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        address: u64,
    ) -> u64;
}

/// Ensures the linker retains `taint_fast` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_taint_fast_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `taint_fast.blood`.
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

/// Parses `VICTORY_BLOOD_TAINT_FAST` (`0|off|false` disables; default ON when supported).
pub fn parse_enabled(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `taint_fast` Blood kernels are active (default ON on AVX2+BMI1+BMI2 CPUs).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_TAINT_FAST").ok().as_deref());
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Finds the first index `i` where `starts[i] == s0 && ends[i] == e0`.
#[inline]
pub fn pair_find(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    // SAFETY: live slices with lengths passed explicitly; kernel is 100%-safe signal-safe Blood.
    let idx = unsafe {
        victory_blood_tf_pair_find(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            s0,
            e0,
        )
    };
    (idx != TF_MISS).then_some(idx as usize)
}

/// Single-level page-filter probe (5 register args) matching one level of `Index::maybe`.
#[inline]
pub fn page_level_maybe(filter: &[u64], lo: u64, hi: u64, bits: u32) -> bool {
    // SAFETY: live slice with explicit length; kernel checks `hi - lo < 64` and `filter.len()`.
    unsafe { victory_blood_tf_page_level_maybe(filter.as_ptr(), filter.len(), lo, hi, bits) != 0 }
}

/// 4-level page-filter bitmap probe matching `victory_gpu::taint::index::Index::maybe`.
/// `held_mask` has bit `l` set when level `l` holds at least one range.
#[inline]
pub fn page_filter_maybe(
    f0: &[u64],
    f1: &[u64],
    f2: &[u64],
    f3: &[u64],
    held_mask: u32,
    start: u64,
    end: u64,
) -> bool {
    // SAFETY: live slices with lengths passed explicitly; kernel validates every level length upfront.
    unsafe {
        victory_blood_tf_page_filter_maybe(
            f0.as_ptr(),
            f0.len(),
            f1.as_ptr(),
            f1.len(),
            f2.as_ptr(),
            f2.len(),
            f3.as_ptr(),
            f3.len(),
            held_mask,
            start,
            end,
        ) != 0
    }
}

/// Combined L0 / ExtraMemo verification: AVX2 `u32x8` word comparison plus `frees_table` validation.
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
    // SAFETY: `[u32; 3]` is 3 contiguous `u32`s, `(u32, u32)` is 2 contiguous `u32`s (same layout
    // passed via explicit element count); caller guarantees `frees_table` has `FREES_LEN` `u32`s.
    let code = unsafe {
        victory_blood_tf_l0_verify(
            slot_words.as_ptr().cast::<u32>(),
            slot_words.len() * 3,
            words.as_ptr().cast::<u32>(),
            words.len() * 3,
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

/// Checks equality of two `(u64, u64)` slice pairs in one call via AVX2 `u64x4`.
#[inline]
pub fn pairs_eq2(a0: &[(u64, u64)], b0: &[(u64, u64)], a1: &[(u64, u64)], b1: &[(u64, u64)]) -> bool {
    // SAFETY: `(u64, u64)` is two contiguous `u64`s; lengths are passed as `len * 2`.
    unsafe {
        victory_blood_tf_pairs_eq2(
            a0.as_ptr().cast::<u64>(),
            a0.len() * 2,
            b0.as_ptr().cast::<u64>(),
            b0.len() * 2,
            a1.as_ptr().cast::<u64>(),
            a1.len() * 2,
            b1.as_ptr().cast::<u64>(),
            b1.len() * 2,
        ) != 0
    }
}

/// Parallel AVX2 `u32x8` hash over `(start, len)` ranges (order & length sensitive, always non-zero).
#[inline]
pub fn note_ranges_hash(ranges: &[(u64, u64)]) -> u64 {
    // SAFETY: `(u64, u64)` is two contiguous `u64`s; length is passed as `len * 2`.
    unsafe { victory_blood_tf_note_ranges_hash(ranges.as_ptr().cast::<u64>(), ranges.len() * 2) }
}

/// 4-way AVX2 `u64x4` lookup for `readable_memo`: returns matching `end`, or `None`.
#[inline]
pub fn readable_memo_get(starts: &[u64; 4], ends: &[u64; 4], address: u64) -> Option<u64> {
    // SAFETY: fixed 4-element arrays with explicit lengths; kernel checks `>= 4`.
    let end = unsafe {
        victory_blood_tf_readable_memo_get(starts.as_ptr(), 4, ends.as_ptr(), 4, address)
    };
    (end != 0).then_some(end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    #[test]
    fn parse_enabled_handles_escape_hatch() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some(" 0 ")));
        assert_ne!(anchor(), 0);
    }

    #[test]
    fn pair_find_parity() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 513] {
            let mut st = Vec::with_capacity(n);
            let mut en = Vec::with_capacity(n);
            for _ in 0..n {
                let s = next(&mut seed);
                let e = s.saturating_add(1 + (next(&mut seed) & 0xffff));
                st.push(s);
                en.push(e);
            }
            for _ in 0..20 {
                let (s0, e0) = if n > 0 && next(&mut seed) & 1 == 0 {
                    let i = (next(&mut seed) as usize) % n;
                    (st[i], en[i])
                } else {
                    (next(&mut seed), next(&mut seed))
                };
                let want = (0..n).find(|&i| st[i] == s0 && en[i] == e0);
                assert_eq!(pair_find(&st, &en, s0, e0), want, "n={n}");
            }
        }
        assert_eq!(pair_find(&[1, 2, 3, 4], &[5, 6], 3, 7), None);
    }

    #[test]
    fn page_filter_maybe_parity() {
        const SHIFTS: [u32; 4] = [12, 21, 30, 39];
        const BITS: [u32; 4] = [20, 16, 12, 12];
        const MAX_PAGES: u64 = 64;
        let slot = |page: u64, bits: u32| -> (usize, u64) {
            let h = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits);
            ((h >> 6) as usize, 1u64 << (h & 63))
        };
        let mut f = [
            vec![0u64; 1 << (BITS[0] - 6)],
            vec![0u64; 1 << (BITS[1] - 6)],
            vec![0u64; 1 << (BITS[2] - 6)],
            vec![0u64; 1 << (BITS[3] - 6)],
        ];
        let mut seed = 0xfeed_face_cafe_beefu64;
        for l in 0..4 {
            for _ in 0..24 {
                let addr = 0xf3_0000_0000u64 + (next(&mut seed) & 0x3fff_ffff);
                let len = (next(&mut seed) & 0x3f) << SHIFTS[l];
                let lo = addr >> SHIFTS[l];
                let hi = addr.saturating_add(len).saturating_sub(1).max(addr) >> SHIFTS[l];
                if hi - lo < MAX_PAGES {
                    for p in lo..=hi {
                        let (w, m) = slot(p, BITS[l]);
                        f[l][w] |= m;
                    }
                }
            }
        }
        let ref_maybe = |start: u64, end: u64, held_mask: u32| -> bool {
            let em1 = end.saturating_sub(1).max(start);
            (0..4).any(|l| {
                if held_mask & (1 << l) == 0 {
                    return false;
                }
                let lo = start >> SHIFTS[l];
                let hi = em1 >> SHIFTS[l];
                hi - lo >= MAX_PAGES
                    || (lo..=hi).any(|p| {
                        let (w, m) = slot(p, BITS[l]);
                        f[l][w] & m != 0
                    })
            })
        };
        for _ in 0..2000 {
            let s = 0xf3_0000_0000u64 + (next(&mut seed) & 0x7fff_ffff);
            let e = s.saturating_add(1 + (next(&mut seed) & 0x1fff_ffff));
            let hm = (next(&mut seed) & 0xf) as u32;
            let got = page_filter_maybe(&f[0], &f[1], &f[2], &f[3], hm, s, e);
            assert_eq!(got, ref_maybe(s, e, hm), "hm={hm} s={s:#x} e={e:#x}");
            for l in 0..4 {
                let lo = s >> SHIFTS[l];
                let hi = e.saturating_sub(1).max(s) >> SHIFTS[l];
                let want_l = hi - lo >= MAX_PAGES
                    || (lo..=hi).any(|p| {
                        let (w, m) = slot(p, BITS[l]);
                        f[l][w] & m != 0
                    });
                assert_eq!(page_level_maybe(&f[l], lo, hi, BITS[l]), want_l, "lvl={l}");
            }
        }
        // Edge: empty end=0, short slice returns conservative true.
        assert!(!page_filter_maybe(&f[0], &f[1], &f[2], &f[3], 0, 0, 0));
        assert!(page_filter_maybe(&[], &f[1], &f[2], &f[3], 1, 0, 100));
        assert!(page_level_maybe(&[], 0, 0, 20));
        assert!(page_level_maybe(&f[0], 0, 64, 20));
    }

    #[test]
    fn l0_verify_parity() {
        let mut table = vec![0u32; FREES_LEN];
        for (i, t) in table.iter_mut().enumerate().take(100) {
            *t = (i as u32).wrapping_mul(3) + 1;
        }
        for n in [0, 1, 2, 3, 4, 8, 12, 16, 32] {
            let words: Vec<[u32; 3]> = (0..n).map(|i| [0x4549_5676, i as u32, i as u32 * 5]).collect();
            let mut slot = words.clone();
            let frees: Vec<(u32, u32)> = (0..n.min(16))
                .map(|i| (i as u32, table[i]))
                .collect();
            assert_eq!(
                unsafe { l0_verify(&slot, &words, &frees, table.as_ptr()) },
                L0Verdict::Hit,
                "n={n}"
            );
            if n > 0 {
                slot[n - 1][2] ^= 1;
                assert_eq!(
                    unsafe { l0_verify(&slot, &words, &frees, table.as_ptr()) },
                    L0Verdict::Mismatch,
                    "n={n}"
                );
                slot[n - 1][2] ^= 1;
                table[0] ^= 1;
                assert_eq!(
                    unsafe { l0_verify(&slot, &words, &frees, table.as_ptr()) },
                    L0Verdict::Stale,
                    "n={n}"
                );
                table[0] ^= 1;
            }
        }
        // Short slot_words returns Err.
        assert_eq!(
            unsafe { l0_verify(&[], &[[1, 2, 3]], &[], table.as_ptr()) },
            L0Verdict::Err
        );
    }

    #[test]
    fn pairs_eq2_and_note_hash_and_readable_memo() {
        let a = [(1u64, 2u64), (3, 4), (5, 6), (7, 8), (9, 10)];
        let b = [(11u64, 12u64), (13, 14)];
        let mut a_mut = a;
        assert!(pairs_eq2(&a, &a_mut, &b, &b));
        assert!(pairs_eq2(&[], &[], &[], &[]));
        a_mut[4].1 ^= 1;
        assert!(!pairs_eq2(&a, &a_mut, &b, &b));
        assert!(!pairs_eq2(&a, &a[..4], &b, &b));
        assert!(!pairs_eq2(&a, &a, &b, &b[..1]));

        assert_ne!(note_ranges_hash(&[]), 0);
        assert_ne!(note_ranges_hash(&a), note_ranges_hash(&a[..4]));
        let mut swapped = a;
        swapped.swap(0, 1);
        assert_ne!(note_ranges_hash(&a), note_ranges_hash(&swapped));
        assert_eq!(note_ranges_hash(&a), note_ranges_hash(&a));

        // High-bit unsigned test for readable_memo_get.
        let hi = 1u64 << 63;
        let starts = [0x1000, hi - 16, hi + 16, 0];
        let ends = [0x2000, hi + 8, u64::MAX, 0];
        assert_eq!(readable_memo_get(&starts, &ends, 0x0fff), None);
        assert_eq!(readable_memo_get(&starts, &ends, 0x1000), Some(0x2000));
        assert_eq!(readable_memo_get(&starts, &ends, 0x1fff), Some(0x2000));
        assert_eq!(readable_memo_get(&starts, &ends, 0x2000), None);
        assert_eq!(readable_memo_get(&starts, &ends, hi - 16), Some(hi + 8));
        assert_eq!(readable_memo_get(&starts, &ends, hi), Some(hi + 8));
        assert_eq!(readable_memo_get(&starts, &ends, hi + 7), Some(hi + 8));
        assert_eq!(readable_memo_get(&starts, &ends, hi + 8), None);
        assert_eq!(readable_memo_get(&starts, &ends, hi + 16), Some(u64::MAX));
        assert_eq!(readable_memo_get(&starts, &ends, u64::MAX - 1), Some(u64::MAX));
        assert_eq!(readable_memo_get(&starts, &ends, u64::MAX), None);
    }
}
