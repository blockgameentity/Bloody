//! Safe Rust wrappers around `blood/kernels/hazard_scan.blood` (AVX2 `u64x4` SoA interval
//! overlap and alias scans for `victory-gpu::hazard`).

/// Sentinel returned by [`written_alias`] when no candidate matches.
pub const HAZARD_NONE: u64 = u64::MAX;

unsafe extern "C" {
    fn victory_blood_hazard_scan_anchor() -> u64;

    fn victory_blood_hazard_has_overlap(
        keys: *const u64,
        keys_len: usize,
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        exclude_key: u64,
        q_start: u64,
        q_end: u64,
    ) -> u64;

    fn victory_blood_hazard_collect_overlaps(
        keys: *const u64,
        keys_len: usize,
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        exclude_key: u64,
        q_start: u64,
        q_end: u64,
        out_keys: *mut u64,
        out_keys_len: usize,
    ) -> u64;

    fn victory_blood_hazard_written_alias(
        keys: *const u64,
        keys_len: usize,
        frames: *const u64,
        frames_len: usize,
        dims: *const u64,
        dims_len: usize,
        fmts: *const u32,
        fmts_len: usize,
        exclude_key: u64,
        want_dim: u64,
        want_fmt: u32,
    ) -> u64;
}

/// Ensures the `@c_fn` symbols stay linked in the archive.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol address XOR with no side effects.
    unsafe { victory_blood_hazard_scan_anchor() }
}

/// Returns `true` if any `i` in `0..min(keys.len(), starts.len(), ends.len())` satisfies
/// `keys[i] != exclude_key && starts[i] < q_end && ends[i] > q_start`.
#[inline]
pub fn has_overlap(
    keys: &[u64],
    starts: &[u64],
    ends: &[u64],
    exclude_key: u64,
    q_start: u64,
    q_end: u64,
) -> bool {
    let n = keys.len().min(starts.len()).min(ends.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`.
    unsafe {
        victory_blood_hazard_has_overlap(
            keys.as_ptr(),
            n,
            starts.as_ptr(),
            n,
            ends.as_ptr(),
            n,
            exclude_key,
            q_start,
            q_end,
        ) != 0
    }
}

/// Writes every matching `keys[i]` into `out_keys[..out_keys.len()]` and returns the total
/// number of matches (may exceed `out_keys.len()`).
#[inline]
pub fn collect_overlaps(
    keys: &[u64],
    starts: &[u64],
    ends: &[u64],
    exclude_key: u64,
    q_start: u64,
    q_end: u64,
    out_keys: &mut [u64],
) -> usize {
    let n = keys.len().min(starts.len()).min(ends.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`; `out_keys` is exclusive.
    unsafe {
        victory_blood_hazard_collect_overlaps(
            keys.as_ptr(),
            n,
            starts.as_ptr(),
            n,
            ends.as_ptr(),
            n,
            exclude_key,
            q_start,
            q_end,
            out_keys.as_mut_ptr(),
            out_keys.len(),
        ) as usize
    }
}

/// Returns the index maximizing `(frames[i], fmts[i] == want_fmt)` among entries with
/// `keys[i] != exclude_key && dims[i] == want_dim`, or `None` if no entry matches.
#[inline]
pub fn written_alias(
    keys: &[u64],
    frames: &[u64],
    dims: &[u64],
    fmts: &[u32],
    exclude_key: u64,
    want_dim: u64,
    want_fmt: u32,
) -> Option<usize> {
    let n = keys.len().min(frames.len()).min(dims.len()).min(fmts.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`.
    let idx = unsafe {
        victory_blood_hazard_written_alias(
            keys.as_ptr(),
            n,
            frames.as_ptr(),
            n,
            dims.as_ptr(),
            n,
            fmts.as_ptr(),
            n,
            exclude_key,
            want_dim,
            want_fmt,
        )
    };
    (idx != HAZARD_NONE).then_some(idx as usize)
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
    fn hazard_overlap_and_alias_parity() {
        let _ = anchor();
        let hi = 1u64 << 63;
        let mut seed = 0xfeed_face_1234_5678u64;
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 128] {
            let mut keys = Vec::with_capacity(n);
            let mut starts = Vec::with_capacity(n);
            let mut ends = Vec::with_capacity(n);
            let mut frames = Vec::with_capacity(n);
            let mut dims = Vec::with_capacity(n);
            let mut fmts = Vec::with_capacity(n);
            for i in 0..n {
                keys.push(0x1000 + i as u64 * 0x100);
                let s = match next(&mut seed) % 3 {
                    0 => next(&mut seed) & 0xffff,
                    1 => hi | (next(&mut seed) & 0xffff),
                    _ => 0xf3_0000_0000 + (next(&mut seed) & 0xffff),
                };
                starts.push(s);
                ends.push(s.saturating_add(1 + (next(&mut seed) & 0x400)));
                frames.push(next(&mut seed) % 8);
                dims.push(next(&mut seed) % 4);
                fmts.push((next(&mut seed) % 3) as u32);
            }
            for _ in 0..24 {
                let ex = if n > 0 && next(&mut seed) & 1 == 0 { keys[next(&mut seed) as usize % n] } else { 0xdead };
                let qs = if n > 0 && next(&mut seed) & 1 == 0 {
                    starts[next(&mut seed) as usize % n].saturating_sub(0x80)
                } else {
                    next(&mut seed)
                };
                let qe = qs.saturating_add(if next(&mut seed) & 7 == 0 { 0 } else { 1 + (next(&mut seed) & 0x800) });
                let want: Vec<u64> = (0..n)
                    .filter(|&i| keys[i] != ex && qe > qs && starts[i] < qe && ends[i] > qs)
                    .map(|i| keys[i])
                    .collect();
                assert_eq!(has_overlap(&keys, &starts, &ends, ex, qs, qe), !want.is_empty(), "has n={n}");
                let mut buf = vec![0u64; n.max(1)];
                let got_n = collect_overlaps(&keys, &starts, &ends, ex, qs, qe, &mut buf);
                assert_eq!(got_n, want.len(), "collect count n={n}");
                assert_eq!(&buf[..got_n], &want[..], "collect keys n={n}");
                if want.len() > 1 {
                    let mut small = vec![0u64; 1];
                    let total = collect_overlaps(&keys, &starts, &ends, ex, qs, qe, &mut small);
                    assert_eq!(total, want.len());
                    assert_eq!(small[0], want[0]);
                }
                let wd = next(&mut seed) % 4;
                let wf = (next(&mut seed) % 3) as u32;
                let want_alias = (0..n)
                    .filter(|&i| keys[i] != ex && dims[i] == wd)
                    .max_by_key(|&i| (frames[i], fmts[i] == wf));
                assert_eq!(written_alias(&keys, &frames, &dims, &fmts, ex, wd, wf), want_alias, "alias n={n}");
            }
        }
    }
}
