//! Measured-winner bridge helpers connecting `stream_opt` to
//! `victory_blood::vk_replay_v3` (W11-08: Patch #14 `vmovmskps` / `vpmovmskb`).
//!
//! Only measured pinned-core winners are routed default-ON when AVX2+BMI1+BMI2
//! are supported (`VICTORY_BLOOD_VK_REPLAY_V3=0|off|false` falls back to Rust):
//! - `index_passes`: 20.20x render-pass `[start, end)` range indexing
//! - `scan_tags`: 11.52x uniform / 16.65x game-like tag stream
//! - `elide_u32_binds`: 7.91x redundant bind elision bitmask
//! - `scan_indirect_runs`: 5.76x indirect-draw/dispatch run coalescing
//! - `dirty_u32_indices`: 2.84x dirty slot index collector
//! - `dirty_u32_mask64`: 64-slot dirty bitmask via `u32x8.movemask`
//!
//! `push_diff_copy`, `u32_diff_copy`, `desc_bind_diff`, and `dedup_images_v3`
//! are NOT routed default-ON because pinned-core benchmarks showed Rust inlined
//! `memcmp` or `vk_replay_v2` matched or beat them.

#![allow(dead_code)]

use victory_blood::vk_replay_v3 as vr3;

/// Whether `vk_replay_v3` AVX2 kernels are active.
#[inline]
pub(crate) fn enabled() -> bool {
    vr3::enabled()
}

/// Tag scan counts: `[barriers, passes, work, bind_gfx, clears, begin_cond]`.
pub(crate) type TagScanCounts = vr3::TagScanCounts;

/// Single-pass command-tag scan collecting barrier, pass-boundary, and work indices.
#[inline]
pub(crate) fn scan_tags(
    tags: &[u8],
    out_barriers: &mut [u32],
    out_passes: &mut [u32],
    out_work: &mut [u32],
) -> TagScanCounts {
    if tags.len() >= 32 && vr3::enabled() {
        return vr3::scan_tags(tags, out_barriers, out_passes, out_work);
    }
    let mut c = TagScanCounts::default();
    for (i, &t) in tags.iter().enumerate() {
        if t == 0x04 {
            if c.barriers < out_barriers.len() {
                out_barriers[c.barriers] = i as u32;
            }
            c.barriers += 1;
        } else if (t & 0x40) != 0 {
            if c.work < out_work.len() {
                out_work[c.work] = i as u32;
            }
            c.work += 1;
        } else if (t & 0x38) != 0 {
            if c.passes < out_passes.len() {
                out_passes[c.passes] = i as u32;
            }
            c.passes += 1;
        } else if t == 0x01 {
            c.bind_gfx += 1;
        } else if t == 0x02 {
            c.clears += 1;
        } else if (t & 0x80) != 0 {
            c.begin_cond += 1;
        }
    }
    c
}

/// Single-pass render-pass `[start, end)` range indexer over compact command tags.
#[inline]
pub(crate) fn index_passes(tags: &[u8], out_start: &mut [u32], out_end: &mut [u32]) -> usize {
    if tags.len() >= 32 && vr3::enabled() {
        return vr3::index_passes(tags, out_start, out_end);
    }
    let cap = out_start.len().min(out_end.len());
    let mut count = 0usize;
    let mut in_pass = false;
    let mut start = 0u32;
    for (i, &t) in tags.iter().enumerate() {
        if (t & 0x40) != 0 {
            continue;
        }
        if (t & 0x30) != 0 {
            if in_pass {
                if count < cap {
                    out_start[count] = start;
                    out_end[count] = i as u32;
                }
                count += 1;
            }
            start = i as u32;
            in_pass = true;
        } else if t == 0x08 && in_pass {
            if count < cap {
                out_start[count] = start;
                out_end[count] = (i + 1) as u32;
            }
            count += 1;
            in_pass = false;
        }
    }
    if in_pass {
        if count < cap {
            out_start[count] = start;
            out_end[count] = tags.len() as u32;
        }
        count += 1;
    }
    count
}

/// Batch indirect-draw / dispatch coalescing scan over `(kind, buf_lo, buf_hi)`.
#[inline]
pub(crate) fn scan_indirect_runs(
    kind: &[u8],
    buf_lo: &[u32],
    buf_hi: &[u32],
    out_start: &mut [u32],
    out_len: &mut [u32],
) -> usize {
    let n = kind.len().min(buf_lo.len()).min(buf_hi.len());
    if n >= 32 && vr3::enabled() {
        return vr3::scan_indirect_runs(kind, buf_lo, buf_hi, out_start, out_len);
    }
    let cap = out_start.len().min(out_len.len());
    let mut runs = 0usize;
    let mut i = 0;
    while i < n {
        if kind[i] == 0 {
            i += 1;
            continue;
        }
        let s = i;
        let (k0, l0, h0) = (kind[i], buf_lo[i], buf_hi[i]);
        i += 1;
        while i < n && kind[i] == k0 && buf_lo[i] == l0 && buf_hi[i] == h0 {
            i += 1;
        }
        if runs < cap {
            out_start[runs] = s as u32;
            out_len[runs] = (i - s) as u32;
        }
        runs += 1;
    }
    runs
}

/// Computes packed keep-bitmask bytes (`bit (i & 7)` set iff `i == 0 || keys[i] != keys[i-1]`).
#[inline]
pub(crate) fn elide_u32_binds(keys: &[u32], out_keep_bits: &mut [u8]) -> Option<usize> {
    if keys.len() >= 16 && vr3::enabled() {
        return vr3::elide_u32_binds(keys, out_keep_bits);
    }
    if keys.is_empty() {
        return Some(0);
    }
    let need = keys.len().div_ceil(8);
    if out_keep_bits.len() < need {
        return None;
    }
    out_keep_bits[..need].fill(0);
    let mut kept = 0usize;
    for i in 0..keys.len() {
        if i == 0 || keys[i] != keys[i - 1] {
            out_keep_bits[i >> 3] |= 1u8 << (i & 7);
            kept += 1;
        }
    }
    Some(kept)
}

/// Collects indices of differing `u32` slots between `prev` and `curr`.
#[inline]
pub(crate) fn dirty_u32_indices(prev: &[u32], curr: &[u32], out_idx: &mut [u32]) -> usize {
    let n = prev.len().min(curr.len());
    if n >= 16 && vr3::enabled() {
        return vr3::dirty_u32_indices(prev, curr, out_idx);
    }
    let mut count = 0usize;
    for i in 0..n {
        if prev[i] != curr[i] {
            if count < out_idx.len() {
                out_idx[count] = i as u32;
            }
            count += 1;
        }
    }
    count
}

/// Exact 64-bit dirty bitmask for up to 64 `u32` slots.
#[inline]
pub(crate) fn dirty_u32_mask64(prev: &[u32], curr: &[u32]) -> u64 {
    let n = prev.len().min(curr.len()).min(64);
    if n >= 16 && vr3::enabled() {
        return vr3::dirty_u32_mask64(prev, curr);
    }
    let mut mask = 0u64;
    for i in 0..n {
        if prev[i] != curr[i] {
            mask |= 1u64 << i;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_v3_matches_scalar_fallback() {
        let tags: Vec<u8> = (0..131)
            .map(|i| match i % 10 {
                0 => 0x00, 1 => 0x01, 2 => 0x02, 3 => 0x04, 4 => 0x08,
                5 => 0x10, 6 => 0x20, 7 => 0x40, 8 => 0x7f, _ => 0x80,
            })
            .collect();
        let (mut b1, mut p1, mut w1) = (vec![0u32; 131], vec![0u32; 131], vec![0u32; 131]);
        let (mut b2, mut p2, mut w2) = (vec![0u32; 131], vec![0u32; 131], vec![0u32; 131]);
        let c1 = scan_tags(&tags, &mut b1, &mut p1, &mut w1);
        let c2 = vr3::scan_tags(&tags, &mut b2, &mut p2, &mut w2);
        assert_eq!(c1, c2);
        assert_eq!(&b1[..c1.barriers], &b2[..c2.barriers]);
        assert_eq!(&p1[..c1.passes], &p2[..c2.passes]);
        assert_eq!(&w1[..c1.work], &w2[..c2.work]);

        let (mut s1, mut e1) = (vec![0u32; 132], vec![0u32; 132]);
        let (mut s2, mut e2) = (vec![0u32; 132], vec![0u32; 132]);
        let n1 = index_passes(&tags, &mut s1, &mut e1);
        let n2 = vr3::index_passes(&tags, &mut s2, &mut e2);
        assert_eq!(n1, n2);
        assert_eq!(&s1[..n1], &s2[..n2]);
        assert_eq!(&e1[..n1], &e2[..n2]);

        let keys: Vec<u32> = (0..96).map(|i| i / 3).collect();
        let mut kb = vec![0u8; 12];
        assert_eq!(elide_u32_binds(&keys, &mut kb), Some(32));

        let prev: Vec<u32> = (0..64).collect();
        let mut curr = prev.clone();
        curr[7] ^= 1;
        curr[63] ^= 0x8000_0000;
        let mut idx = [0u32; 64];
        assert_eq!(dirty_u32_indices(&prev, &curr, &mut idx), 2);
        assert_eq!(&idx[..2], &[7, 63]);
        assert_eq!(dirty_u32_mask64(&prev, &curr), (1u64 << 7) | (1u64 << 63));
    }
}
