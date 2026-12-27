//! XXH3-128 of long inputs: the crate as `victory_core::hash` calls it (SSE2, a plain x86-64 build), the same
//! algorithm in AVX2 Rust (reference form, and with the shuffle taken out as the kernel does), and Blood.
//!
//! `taskset -c 4 scripts/shell cargo bench -j 2 -p victory-blood --bench core_fast`

#![feature(portable_simd)]

use std::arch::x86_64::*;
use std::hint::black_box;
use std::time::Instant;
use victory_blood::core_fast::{finish, xxh3_128_long};
use xxhash_rust::xxh3::xxh3_128;

const S: [u64; 24] = [
    0xbe4ba423396cfeb8, 0x1cad21f72c81017c, 0xdb979083e96dd4de, 0x1f67b3b7a4a44072, 0x78e5c0cc4ee679cb, 0x2172ffcc7dd05a82,
    0x8e2443f7744608b8, 0x4c263a81e69035e0, 0xcb00c391bb52283c, 0xa32e531b8b65d088, 0x4ef90da297486471, 0xd8acdea946ef1938,
    0x3f349ce33f76faa8, 0x1d4f0bc7c7bbdcf9, 0x3159b4cd4be0518a, 0x647378d9c97e9fc8, 0xc3ebd33483acc5ea, 0xeb6313faffa081c5,
    0x49daf0b751dd0d17, 0x9e68d429265516d3, 0xfca1477d58be162b, 0xce31d07ad1b8f88f, 0x280416958f3acb45, 0x7e404bbbcafbd7af,
];
/// The secret from byte 121 on.
fn last_secret() -> [u64; 8] {
    std::array::from_fn(|i| S[15 + i] >> 8 | S[16 + i] << 56)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(b: &[u8; 32]) -> __m256i {
    // Not `_mm256_set_epi64x` of four words: LLVM builds that word by word, at half the speed.
    std::simd::u8x32::from_array(*b).into()
}

#[inline]
#[target_feature(enable = "avx2")]
fn words(w: &[u64]) -> __m256i {
    std::simd::u64x4::from_slice(w).into()
}

/// 100% safe AVX2 Rust. `LATE`: the data is summed apart and swapped once a block.
#[target_feature(enable = "avx2")]
fn rust_avx2<const LATE: bool, const UNROLL: bool>(input: &[u8]) -> u128 {
    let prime = _mm256_set1_epi64x(0x9e3779b1);
    let mut acc = [
        words(&[0xc2b2ae3d, 0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f, 0x165667b19e3779f9]),
        words(&[0x85ebca77c2b2ae63, 0x85ebca77, 0x27d4eb2f165667c5, 0x9e3779b1]),
    ];
    let mut sum = [_mm256_setzero_si256(); 2];
    let stripe = |acc: &mut [__m256i; 2], sum: &mut [__m256i; 2], x: &[u8; 64], k: &[u64; 8]| {
        for h in 0..2 {
            let data = load(x[h * 32..h * 32 + 32].try_into().unwrap());
            let key = _mm256_xor_si256(data, words(&k[h * 4..]));
            acc[h] = _mm256_add_epi64(acc[h], _mm256_mul_epu32(key, _mm256_srli_epi64::<32>(key)));
            if LATE {
                sum[h] = _mm256_add_epi64(sum[h], data);
            } else {
                acc[h] = _mm256_add_epi64(acc[h], _mm256_shuffle_epi32::<0x4e>(data));
            }
        }
    };
    let settle = |acc: &mut [__m256i; 2], sum: &mut [__m256i; 2]| {
        if LATE {
            for h in 0..2 {
                acc[h] = _mm256_add_epi64(acc[h], _mm256_shuffle_epi32::<0x4e>(sum[h]));
                sum[h] = _mm256_setzero_si256();
            }
        }
    };
    let mut blocks = input[..input.len() - 1].chunks_exact(1024);
    for block in &mut blocks {
        let block: &[u8; 1024] = block.try_into().unwrap();
        if UNROLL {
            for (i, x) in block.as_chunks::<256>().0.iter().enumerate() {
                let (x, k): (_, &[u64; 11]) = (x.as_chunks::<64>().0, S[i * 4..i * 4 + 11].try_into().unwrap());
                stripe(&mut acc, &mut sum, &x[0], k[0..8].try_into().unwrap());
                stripe(&mut acc, &mut sum, &x[1], k[1..9].try_into().unwrap());
                stripe(&mut acc, &mut sum, &x[2], k[2..10].try_into().unwrap());
                stripe(&mut acc, &mut sum, &x[3], k[3..11].try_into().unwrap());
            }
        } else {
            for (j, x) in block.as_chunks::<64>().0.iter().enumerate() {
                stripe(&mut acc, &mut sum, x, S[j..j + 8].try_into().unwrap());
            }
        }
        settle(&mut acc, &mut sum);
        for h in 0..2 {
            let x = _mm256_xor_si256(acc[h], _mm256_srli_epi64::<47>(acc[h]));
            let x = _mm256_xor_si256(x, words(&S[16 + h * 4..]));
            let high = _mm256_mul_epu32(_mm256_srli_epi64::<32>(x), prime);
            acc[h] = _mm256_add_epi64(_mm256_mul_epu32(x, prime), _mm256_slli_epi64::<32>(high));
        }
    }
    for (j, x) in blocks.remainder().as_chunks::<64>().0.iter().enumerate() {
        stripe(&mut acc, &mut sum, x, S[j..j + 8].try_into().unwrap());
    }
    stripe(&mut acc, &mut sum, input.last_chunk().unwrap(), &last_secret());
    settle(&mut acc, &mut sum);
    let w = |v: __m256i| {
        [_mm256_extract_epi64::<0>(v), _mm256_extract_epi64::<1>(v), _mm256_extract_epi64::<2>(v), _mm256_extract_epi64::<3>(v)]
    };
    let (a, b) = (w(acc[0]), w(acc[1]));
    finish(&std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] } as u64), input.len() as u64)
}

#[inline(never)]
fn live(x: &[u8]) -> u128 {
    xxh3_128(x)
}
#[inline(never)]
fn rust_ref(x: &[u8]) -> u128 {
    assert!(is_x86_feature_detected!("avx2"));
    // SAFETY: AVX2 checked above.
    unsafe { rust_avx2::<false, false>(x) }
}
#[inline(never)]
fn rust_late(x: &[u8]) -> u128 {
    assert!(is_x86_feature_detected!("avx2"));
    // SAFETY: AVX2 checked above.
    unsafe { rust_avx2::<true, false>(x) }
}
#[inline(never)]
fn rust_unrolled(x: &[u8]) -> u128 {
    assert!(is_x86_feature_detected!("avx2"));
    // SAFETY: AVX2 checked above.
    unsafe { rust_avx2::<true, true>(x) }
}
#[inline(never)]
fn blood(x: &[u8]) -> u128 {
    xxh3_128_long(x).unwrap()
}

fn main() {
    const ROUNDS: usize = 61;
    let data: Vec<u8> = (0..(64usize << 20) + 64).map(|i| (i.wrapping_mul(2654435761) >> 9) as u8).collect();
    let sides: [(&str, fn(&[u8]) -> u128); 5] =
        [("live", live), ("rust avx2", rust_ref), ("rust late swap", rust_late), ("rust late x4", rust_unrolled), ("blood", blood)];
    println!("GB/s, median (best) of {ROUNDS} alternating rounds");
    for len in [241usize, 512, 1024, 4096, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 8 << 20, 64 << 20] {
        let input = &data[5..5 + len];
        let want = live(input);
        for (name, f) in sides {
            assert_eq!(f(input), want, "{name} {len}");
        }
        let calls = ((2 << 20) / len).clamp(1, 4000);
        let rounds = if len > 1 << 20 { 15 } else { ROUNDS };
        let mut ns = [const { Vec::new() }; 5];
        for r in 0..rounds {
            for i in 0..5 {
                let i = if r % 2 == 0 { i } else { 4 - i };
                let t = Instant::now();
                for _ in 0..calls {
                    black_box(sides[i].1(black_box(input)));
                }
                ns[i].push(t.elapsed().as_nanos() as f64 / calls as f64);
            }
        }
        print!("{len:>9}");
        let mut mid = [0.0; 5];
        for i in 0..5 {
            ns[i].sort_by(f64::total_cmp);
            mid[i] = ns[i][rounds / 2];
            print!(" | {} {:6.2} ({:6.2})", sides[i].0, len as f64 / mid[i], len as f64 / ns[i][0]);
        }
        println!(" | blood x{:.2} live, x{:.2} avx2, x{:.2} late, x{:.2} late x4", mid[0] / mid[4], mid[1] / mid[4], mid[2] / mid[4], mid[3] / mid[4]);
    }
}
