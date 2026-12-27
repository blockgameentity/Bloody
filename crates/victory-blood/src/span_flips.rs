//! Safe Rust wrapper around `blood/kernels/span_flips.blood` (streaming span/flip merge).

use std::mem::MaybeUninit;

pub const SPAN_FLIPS_ERR: u64 = u64::MAX;

unsafe extern "C" {
    fn victory_blood_span_flips_probe(
        spans: *const u64,
        spans_len: usize,
        flips_va: *const u64,
        flips_va_len: usize,
        flips_on: *const u8,
        flips_on_len: usize,
    ) -> u64;

    fn victory_blood_span_flips_tracked(
        spans: *const u64,
        spans_len: usize,
        flips_va: *const u64,
        flips_va_len: usize,
        flips_on: *const u8,
        flips_on_len: usize,
        granule: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
}

/// Fast probe returning `true` if any flip in `(flips_va, flips_on)` changes membership in `spans`.
#[inline]
pub fn probe_changed(spans: &[u64], flips_va: &[u64], flips_on: &[u8]) -> Option<bool> {
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let rc = unsafe {
        victory_blood_span_flips_probe(
            spans.as_ptr(),
            spans.len(),
            flips_va.as_ptr(),
            flips_va.len(),
            flips_on.as_ptr(),
            flips_on.len(),
        )
    };
    (rc != SPAN_FLIPS_ERR).then_some(rc != 0)
}

/// Fast probe over `&[(u64, u64)]` spans returning `true` if any flip changes membership.
#[inline]
pub fn probe_changed_spans(spans: &[(u64, u64)], flips_va: &[u64], flips_on: &[u8]) -> Option<bool> {
    const {
        assert!(std::mem::size_of::<(u64, u64)>() == 16);
        assert!(std::mem::align_of::<(u64, u64)>() == 8);
    }
    // SAFETY: `(u64, u64)` has size 16, align 8 (matching interleaved `[lo, hi]` layout).
    let flat = unsafe { std::slice::from_raw_parts(spans.as_ptr().cast::<u64>(), spans.len() * 2) };
    probe_changed(flat, flips_va, flips_on)
}

/// Merges interleaved `[lo, hi)` `spans` with strictly sorted `(flips_va, flips_on)` into `out`
/// using exponential galloping + AVX2 `u64x4` bulk copy.
/// Returns `(out_span_count, changed)`.
#[inline]
pub fn apply_tracked_gallop(
    spans: &[u64],
    flips_va: &[u64],
    flips_on: &[u8],
    granule: u64,
    out: &mut [u64],
) -> Option<(usize, bool)> {
    // SAFETY: live slices; `out` is exclusive; kernel validates lengths upfront.
    let rc = unsafe {
        victory_blood_span_flips_tracked(
            spans.as_ptr(),
            spans.len(),
            flips_va.as_ptr(),
            flips_va.len(),
            flips_on.as_ptr(),
            flips_on.len(),
            granule,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (rc != SPAN_FLIPS_ERR).then_some(((rc >> 1) as usize, (rc & 1) != 0))
}

/// Write-only variant of [`apply_tracked_gallop`] accepting uninitialized `out`.
/// On `Some((out_spans, changed))`, `out[..out_spans * 2]` is initialized.
#[inline]
pub fn apply_tracked_gallop_uninit(
    spans: &[u64],
    flips_va: &[u64],
    flips_on: &[u8],
    granule: u64,
    out: &mut [MaybeUninit<u64>],
) -> Option<(usize, bool)> {
    // SAFETY: live slices; `out` is exclusive and write-only in the Blood kernel (never read);
    // kernel validates lengths upfront and initializes `out[..out_spans * 2]` on success.
    let rc = unsafe {
        victory_blood_span_flips_tracked(
            spans.as_ptr(),
            spans.len(),
            flips_va.as_ptr(),
            flips_va.len(),
            flips_on.as_ptr(),
            flips_on.len(),
            granule,
            out.as_mut_ptr().cast::<u64>(),
            out.len(),
        )
    };
    (rc != SPAN_FLIPS_ERR).then_some(((rc >> 1) as usize, (rc & 1) != 0))
}

/// Allocates an uninitialized output `Vec<(u64, u64)>` (no zero-fill) and merges `spans` with
/// sorted `(flips_va, flips_on)` via [`apply_tracked_gallop_uninit`].
/// Returns `(out, changed)` (on error returns `None`).
#[inline]
pub fn apply_tracked_vec(
    spans: &[(u64, u64)],
    flips_va: &[u64],
    flips_on: &[u8],
    granule: u64,
) -> Option<(Vec<(u64, u64)>, bool)> {
    const {
        assert!(std::mem::size_of::<(u64, u64)>() == 16);
        assert!(std::mem::align_of::<(u64, u64)>() == 8);
    }
    let ns = spans.len();
    let nf = flips_va.len();
    let cap = ns.checked_add(nf)?;
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(cap);
    // SAFETY: `spans` is `[ (u64, u64) ]` with size 16, align 8; `out` has spare capacity `cap`.
    let flat_in = unsafe { std::slice::from_raw_parts(spans.as_ptr().cast::<u64>(), ns * 2) };
    let flat_out = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u64>>(), cap * 2)
    };
    let (out_spans, changed) = apply_tracked_gallop_uninit(flat_in, flips_va, flips_on, granule, flat_out)?;
    debug_assert!(out_spans <= cap);
    // SAFETY: `apply_tracked_gallop_uninit` initialized `out_spans * 2` u64s = `out_spans` pairs.
    unsafe { out.set_len(out_spans) };
    Some((out, changed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    const P: u64 = 64 << 10;

    fn pack_spans(spans: &[(u64, u64)]) -> Vec<u64> {
        let mut v = Vec::with_capacity(spans.len() * 2);
        for &(lo, hi) in spans {
            v.push(lo);
            v.push(hi);
        }
        v
    }

    fn unpack_spans(flat: &[u64], count: usize) -> Vec<(u64, u64)> {
        (0..count).map(|i| (flat[2 * i], flat[2 * i + 1])).collect()
    }

    fn push_span(spans: &mut Vec<(u64, u64)>, va: u64) {
        let end = va.saturating_add(P);
        match spans.last_mut() {
            Some((_, last_end)) if *last_end == va => *last_end = end,
            _ => spans.push((va, end)),
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn matches_page_set_model_and_edge_cases() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..3000 {
            let n = rng.next() % 80;
            let mut model: BTreeSet<u64> = (0..n).map(|_| (rng.next() % 128) * P).collect();
            let mut spans = Vec::new();
            for &va in &model {
                push_span(&mut spans, va);
            }
            let before = model.clone();
            let mut flip_map = BTreeMap::new();
            for _ in 0..rng.next() % 96 {
                flip_map.insert((rng.next() % 140) * P, (rng.next() & 1) as u8);
            }
            let fva: Vec<u64> = flip_map.keys().copied().collect();
            let fon: Vec<u8> = flip_map.values().copied().collect();
            for (&va, &on) in fva.iter().zip(fon.iter()) {
                if on != 0 {
                    model.insert(va);
                } else {
                    model.remove(&va);
                }
            }
            let mut want = Vec::new();
            for &va in &model {
                push_span(&mut want, va);
            }
            let want_changed = model != before;
            let flat = pack_spans(&spans);
            let mut out_g = vec![0u64; 2 * (spans.len() + fva.len() + 2)];
            let (cg, chg_g) = apply_tracked_gallop(&flat, &fva, &fon, P, &mut out_g).unwrap();
            let (vec_g, chg_v) = apply_tracked_vec(&spans, &fva, &fon, P).unwrap();
            let pr = probe_changed(&flat, &fva, &fon).unwrap();
            let prs = probe_changed_spans(&spans, &fva, &fon).unwrap();
            assert_eq!(unpack_spans(&out_g, cg), want, "gallop spans={spans:?} fva={fva:?} fon={fon:?}");
            assert_eq!(vec_g, want, "vec spans={spans:?} fva={fva:?} fon={fon:?}");
            assert_eq!(chg_g, want_changed, "gallop changed");
            assert_eq!(chg_v, want_changed, "vec changed");
            assert_eq!(pr, want_changed, "probe changed");
            assert_eq!(prs, want_changed, "probe_spans changed");
        }
        // Invalid lengths return None cleanly.
        assert_eq!(probe_changed(&[0], &[], &[]), None);
        assert_eq!(apply_tracked_gallop(&[0], &[], &[], P, &mut []), None);
        assert_eq!(apply_tracked_gallop(&[0, P], &[0], &[1], P, &mut [0, 0]), None);
    }
}
