//! `blood/kernels/bcpack.blood` in safe Rust, line for line where the languages allow it: the fair opponent.

use std::arch::x86_64::{
    __m256i, _mm_shuffle_epi8, _mm256_castsi256_ps, _mm256_movemask_ps, _mm256_mullo_epi32, _mm256_shuffle_epi8,
    _mm256_sllv_epi32, _mm256_srlv_epi32,
};
use std::simd::{Select, ToBytes, prelude::*, simd_swizzle};
use victory_blood::bcpack::LaneTables;

type V = Simd<i32, 8>;

struct Half {
    x: V,
    left: V,
    lat: V,
    pend: V,
    take: u32,
    dec: u32,
    empty: u32,
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
fn signs(v: V) -> u32 {
    _mm256_movemask_ps(_mm256_castsi256_ps(__m256i::from(v))) as u32
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
fn lanes_of(m: u32) -> V {
    let bits = V::from_array([1, 2, 4, 8, 16, 32, 64, 128]);
    (V::splat((m & 255) as i32) & bits).simd_eq(bits).to_simd()
}

/// Lane-wise `mask < 0 ? a : b`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
fn blend(mask: V, a: V, b: V) -> V {
    mask.simd_lt(V::splat(0)).select(a, b)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
fn step(t: &LaneTables, st: &[V; 8], [x0, left0, lat0, pend0, base]: [V; 5], active: u32) -> Half {
    let zero = V::splat(0);
    let low16 = V::splat(0xffff);
    let top = V::splat(-16777216);
    let av = lanes_of(active);
    let take = (x0 & top).simd_eq(zero).to_simd() & av & lat0.simd_ne(zero).to_simd();
    let x = blend(take, x0 << V::splat(8) | lat0 & V::splat(255), x0);
    let left = left0 + take;
    let lat = lat0 & !take;
    let dec = (x & top).simd_ne(zero).to_simd() & av & x.simd_ne(V::splat(1 << 24)).to_simd();
    let slot = x & low16;
    let mut c = V::splat(8);
    for s in st {
        c += s.simd_gt(slot).to_simd();
    }
    let ix = (base + c).to_array();
    let e = |k: usize| t.ent[(ix[k] & 2047) as usize];
    let ea = u64x4::from_array([e(0), e(2), e(4), e(6)]);
    let eb = u64x4::from_array([e(1), e(3), e(5), e(7)]);
    let (lo32, s32) = (u64x4::splat(0xffff_ffff), u64x4::splat(32));
    let sf = V::from_ne_bytes((ea & lo32 | eb << s32).to_ne_bytes());
    let rc = V::from_ne_bytes((ea >> s32 | eb & (lo32 << s32)).to_ne_bytes());
    let f = (sf >> V::splat(16)) & low16;
    let off = slot - (sf & low16);
    // The shifts by intrinsics: `portable_simd` masks its counts first.
    let product = V::from(_mm256_mullo_epi32(off.into(), rc.into()));
    let half = (product >> V::splat(1)) & V::splat(0x7fff_ffff);
    let k = V::from(_mm256_srlv_epi32(half.into(), ((V::splat(32) - c) & V::splat(31)).into()));
    let nx = ((x >> V::splat(16)) & low16) * f + (off - k * f);
    let sym = (V::from(_mm256_sllv_epi32(V::splat(1).into(), c.into())) >> V::splat(1)) + k;
    Half {
        x: blend(dec, nx, x),
        left,
        lat,
        pend: blend(dec, sym, pend0),
        take: signs(take),
        dec: signs(dec),
        empty: signs(left.simd_eq(zero).to_simd()),
    }
}

/// `LaneTables::rows`.
pub fn rows(t: &LaneTables, widths: &[u8], per: usize, src: &[u8], out: &mut [u8]) -> bool {
    assert!(victory_blood::bcpack::supported());
    // SAFETY: AVX2, BMI1 and BMI2 were asked for just now, and every such processor has POPCNT.
    unsafe {
        if per == 2 { rows_v3::<true>(t, widths, src, out) } else { rows_v3::<false>(t, widths, src, out) }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
fn rows_v3<const PAIRS: bool>(t: &LaneTables, widths: &[u8], src: &[u8], out: &mut [u8]) -> bool {
    let z = V::splat(0);
    let n = widths.len();
    let full = (1u32 << n) - 1;
    let mut width = [0u8; 16];
    width[..n].copy_from_slice(widths);
    let (mut x, mut left, mut lat, mut base, mut pend) = ([z; 2], [z; 2], [z; 2], [z; 2], [z; 2]);
    let (mut cur, mut old, mut st) = ([z; 2], [z; 2], [[z; 8]; 2]);
    let (mut phase, mut flags) = ([0u8; 16], [0u8; 16]);
    let (mut latched, mut need, mut held, mut stalled, mut paying, mut done) = (0u32, full, 0u32, 0u32, 0u32, 0u32);
    let (mut i, mut idle, mut odd) = (0usize, 0u32, false);
    let mut rows = out.chunks_exact_mut(if PAIRS { 32 } else { 16 });
    let mut row = rows.next();
    while row.is_some() {
        let live = full & !stalled;
        let ap = live & paying;
        let mut head = live & !paying & latched;
        let a = step(t, &st[0], [x[0], left[0], lat[0], pend[0], base[0]], ap);
        let b = step(t, &st[1], [x[1], left[1], lat[1], pend[1], base[1]], ap >> 8);
        (x, left, lat, pend) = ([a.x, b.x], [a.left, b.left], [a.lat, b.lat], [a.pend, b.pend]);
        let decoded = a.dec | b.dec << 8;
        let empty = a.empty | b.empty << 8;
        let took = a.take | b.take << 8;
        latched &= !took;
        need = need & !ap | ap & !empty & !latched;
        held |= decoded;
        let mut end = ap & empty & !decoded;
        if (end | head) != 0 {
            while end != 0 {
                let j = (end.trailing_zeros() & 15) as usize;
                let bit = end & end.wrapping_neg();
                end &= end - 1;
                paying &= !bit;
                phase[j] = 0;
                need = need & !bit | bit & !latched;
                if took & bit != 0 {
                    x[j >> 3][j & 7] = x[j >> 3][j & 7] >> 8 & 0x00ff_ffff;
                }
                if flags[j] & 0x10 != 0 {
                    x[j >> 3][j & 7] = 0;
                }
            }
            while head != 0 {
                let j = (head.trailing_zeros() & 15) as usize;
                let bit = head & head.wrapping_neg();
                head &= head - 1;
                latched &= !bit;
                need |= bit;
                let (h, k) = (j >> 3, j & 7);
                let v = lat[h][k] & 255;
                lat[h][k] = 0;
                match phase[j] {
                    0 => {
                        let model = ((i32::from(width[j]) - (v >> 6)) * 16 + (v & 15)) & 127;
                        base[h][k] = model * 16;
                        for (q, s) in st[h].iter_mut().enumerate() {
                            s[k] = t.starts[model as usize * 8 + q];
                        }
                        flags[j] = v as u8;
                        left[h][k] = 0;
                        phase[j] = 1;
                    }
                    1 if flags[j] & 0x20 != 0 => {
                        left[h][k] = v;
                        phase[j] = 2;
                    }
                    1 => {
                        left[h][k] = v + 1;
                        paying |= bit;
                    }
                    _ => {
                        left[h][k] = (v << 8 | left[h][k]) + 257;
                        paying |= bit;
                    }
                }
            }
        }
        let waiting = held & done;
        let ask = need & !waiting;
        let rest = &src[i..];
        let room = rest.len().min(8);
        let g0 = u32::from(t.keep[room * 256 + (ask & 255) as usize]);
        let n0 = g0.count_ones() as usize;
        let g1 = u32::from(t.keep[room.saturating_sub(n0) * 256 + (ask >> 8 & 255) as usize]);
        let got = n0 + g1.count_ones() as usize;
        let given = g0 | g1 << 8;
        let bytes = match rest.first_chunk::<16>() {
            Some(b) => u8x16::from_array(*b),
            None => u8x16::load_or_default(rest),
        };
        let idx = u64x2::from_array([
            t.spread[g0 as usize & 255],
            t.spread[g1 as usize & 255].wrapping_add(0x0101_0101_0101_0101 * n0 as u64),
        ])
        .to_ne_bytes();
        let picked = u8x16::from(_mm_shuffle_epi8(bytes.into(), idx.into()));
        let wide = picked.cast::<i16>()
            | ((idx.cast::<i16>() ^ i16x16::splat(0x80)) << i16x16::splat(1)) & i16x16::splat(0x100);
        lat[0] |= simd_swizzle!(wide, [0, 1, 2, 3, 4, 5, 6, 7]).cast::<i32>();
        lat[1] |= simd_swizzle!(wide, [8, 9, 10, 11, 12, 13, 14, 15]).cast::<i32>();
        i += got;
        latched |= given;
        stalled = waiting | if got == 8 { ask & !given } else { 0 };
        let now = held & !stalled;
        held &= !now;
        done |= now;
        cur[0] = blend(lanes_of(now), pend[0], cur[0]);
        cur[1] = blend(lanes_of(now >> 8), pend[1], cur[1]);
        idle = if given | now != 0 { 0 } else { idle + 1 };
        if done == full {
            (done, idle) = (0, 0);
            if !PAIRS {
                let v = (cur[0] | cur[1] << V::splat(8)).to_ne_bytes();
                let order = simd_swizzle!(
                    u8x16::from_array([0, 4, 8, 12, 1, 5, 9, 13, 128, 128, 128, 128, 128, 128, 128, 128]),
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                );
                let p = u32x8::from_ne_bytes(u8x32::from(_mm256_shuffle_epi8(v.into(), order.into())));
                if let Some(r) = row {
                    simd_swizzle!(p, [0, 4, 1, 5]).to_ne_bytes().copy_to_slice(r);
                }
                row = rows.next();
            } else if odd {
                let v = (old[0] | cur[0] << V::splat(8) | (old[1] | cur[1] << V::splat(8)) << V::splat(16)).to_ne_bytes();
                let order = simd_swizzle!(
                    u8x16::from_array([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15]),
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                );
                let p = u64x4::from_ne_bytes(u8x32::from(_mm256_shuffle_epi8(v.into(), order.into())));
                if let Some(r) = row {
                    simd_swizzle!(p, [0, 2, 1, 3]).to_ne_bytes().copy_to_slice(r);
                }
                row = rows.next();
                odd = false;
            } else {
                old = cur;
                odd = true;
            }
        }
        if idle > 3 {
            return false;
        }
    }
    true
}
