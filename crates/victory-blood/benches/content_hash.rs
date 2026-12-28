//! Head-to-head benchmark: `xxh3_64` vs live `unsafe` Rust `hash_avx2_full` vs matched
//! `unsafe` Rust `8x_pf2m` vs 100%-safe Blood AVX2 (`victory_blood::content_hash::hash`).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::content_hash as ch;
use xxhash_rust::xxh3::xxh3_64;

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Exact copy of `crates/victory-gpu/src/target/content_hash.rs::hash_avx2_full`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rust_hash_avx2_full(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;

    let len = bytes.len();
    let mut ptr = bytes.as_ptr();
    let mut rem = len;

    let (mut a0, mut a1, mut a2, mut a3, mut k0, mut k1, mut k2, mut k3, k_step) = (
        _mm256_set_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64, 0xbf58_476d_1ce4_e5b9u64 as i64, 0x94d0_49bb_1331_11ebu64 as i64, 0xd6e8_feb8_6659_fd93u64 as i64),
        _mm256_set_epi64x(0xa076_1d64_78bd_642fu64 as i64, 0xe703_7ed1_a0b4_28dbu64 as i64, 0x8ebc_6af0_9c88_c6e3u64 as i64, 0x5899_65cc_7537_4cc3u64 as i64),
        _mm256_set_epi64x(0x1d8e_4e27_c47d_124fu64 as i64, 0x517c_c1b7_2722_0a95u64 as i64, 0x2545_f491_4f6c_dd1du64 as i64, 0x6c8e_9cf5_7093_2bd5u64 as i64),
        _mm256_set_epi64x(0x369d_ea0f_31a5_3f85u64 as i64, 0xdb4f_0b91_75ae_2165u64 as i64, 0xb79f_7b95_8342_3101u64 as i64, 0x9fb2_1c65_1e98_df25u64 as i64),
        _mm256_set_epi64x(0x243f_6a88_85a3_08d3u64 as i64, 0x1319_8a2e_0370_7344u64 as i64, 0xa409_3822_299f_31d0u64 as i64, 0x082e_fa98_ec4e_6c89u64 as i64),
        _mm256_set_epi64x(0x4528_21e6_38d0_1377u64 as i64, 0xbe54_66cf_34e9_0c6cu64 as i64, 0xc0ac_29b7_c97c_50ddu64 as i64, 0x3f84_d5b5_b547_0917u64 as i64),
        _mm256_set_epi64x(0x9216_d5d9_8979_fb1bu64 as i64, 0xd131_0ba6_98df_b5acu64 as i64, 0x2ffd_72db_d01a_dfb7u64 as i64, 0xb8e1_afed_6a26_7e96u64 as i64),
        _mm256_set_epi64x(0xba7c_9045_f12c_7f99u64 as i64, 0x24a1_9947_b391_6cf7u64 as i64, 0x0801_f2e2_858e_fc16u64 as i64, 0x6369_20d8_7157_4e69u64 as i64),
        _mm256_set_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64, 0xbf58_476d_1ce4_e5b9u64 as i64, 0x94d0_49bb_1331_11ebu64 as i64, 0xd6e8_feb8_6659_fd93u64 as i64),
    );

    while rem >= 128 {
        unsafe {
            let v0 = _mm256_loadu_si256(ptr as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
            let s0 = _mm256_xor_si256(v0, k0);
            let s1 = _mm256_xor_si256(v1, k1);
            let s2 = _mm256_xor_si256(v2, k2);
            let s3 = _mm256_xor_si256(v3, k3);
            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, v1), _mm256_mul_epu32(s0, _mm256_srli_epi64(s0, 32)));
            a1 = _mm256_add_epi64(_mm256_add_epi64(a1, v0), _mm256_mul_epu32(s1, _mm256_srli_epi64(s1, 32)));
            a2 = _mm256_add_epi64(_mm256_add_epi64(a2, v3), _mm256_mul_epu32(s2, _mm256_srli_epi64(s2, 32)));
            a3 = _mm256_add_epi64(_mm256_add_epi64(a3, v2), _mm256_mul_epu32(s3, _mm256_srli_epi64(s3, 32)));
            k0 = _mm256_add_epi64(k0, k_step);
            k1 = _mm256_add_epi64(k1, k_step);
            k2 = _mm256_add_epi64(k2, k_step);
            k3 = _mm256_add_epi64(k3, k_step);
            ptr = ptr.add(128);
        }
        rem -= 128;
    }
    while rem >= 32 {
        unsafe {
            let v = _mm256_loadu_si256(ptr as *const __m256i);
            let s = _mm256_xor_si256(v, k0);
            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, _mm256_mul_epu32(s, _mm256_srli_epi64(s, 32))), v);
            k0 = _mm256_add_epi64(k0, k_step);
            ptr = ptr.add(32);
        }
        rem -= 32;
    }
    let (mut l0, mut l1, mut l2, mut l3) = ([0u64; 4], [0u64; 4], [0u64; 4], [0u64; 4]);
    unsafe {
        _mm256_storeu_si256(l0.as_mut_ptr() as *mut __m256i, a0);
        _mm256_storeu_si256(l1.as_mut_ptr() as *mut __m256i, a1);
        _mm256_storeu_si256(l2.as_mut_ptr() as *mut __m256i, a2);
        _mm256_storeu_si256(l3.as_mut_ptr() as *mut __m256i, a3);
    }
    let mut h = mix64((len as u64).wrapping_add(l0[0].wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ l0[1].rotate_left(17) ^ l0[2].rotate_left(31) ^ l0[3].rotate_left(47));
    h = mix64(h.wrapping_add(l1[0]) ^ l1[1].rotate_left(13) ^ l1[2].rotate_left(29) ^ l1[3].rotate_left(43));
    h = mix64(h.wrapping_add(l2[0]) ^ l2[1].rotate_left(11) ^ l2[2].rotate_left(23) ^ l2[3].rotate_left(37));
    h = mix64(h.wrapping_add(l3[0]) ^ l3[1].rotate_left(7) ^ l3[2].rotate_left(19) ^ l3[3].rotate_left(41));
    let mut tail_idx = 0usize;
    while rem >= 8 {
        let word = unsafe { (ptr as *const u64).read_unaligned() }.to_le();
        h = mix64(h ^ word.wrapping_add((tail_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        ptr = unsafe { ptr.add(8) };
        rem -= 8;
        tail_idx += 1;
    }
    if rem > 0 {
        let mut last = 0u64;
        for i in 0..rem {
            last |= u64::from(unsafe { *ptr.add(i) }) << (i * 8);
        }
        h = mix64(h ^ last ^ ((rem as u64) << 56));
    }
    h
}

/// Matched `unsafe` Rust 8-acc 256 B/iter `vpmuludq` + single rolling key + prefetch (`>= 2 MiB`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rust_hash_avx2_8x_pf2m(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;

    let len = bytes.len();
    let mut ptr = bytes.as_ptr();
    let mut rem = len;

    let mut a0 = _mm256_set_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64, 0xbf58_476d_1ce4_e5b9u64 as i64, 0x94d0_49bb_1331_11ebu64 as i64, 0xd6e8_feb8_6659_fd93u64 as i64);
    let mut a1 = _mm256_set_epi64x(0xa076_1d64_78bd_642fu64 as i64, 0xe703_7ed1_a0b4_28dbu64 as i64, 0x8ebc_6af0_9c88_c6e3u64 as i64, 0x5899_65cc_7537_4cc3u64 as i64);
    let mut a2 = _mm256_set_epi64x(0x1d8e_4e27_c47d_124fu64 as i64, 0x517c_c1b7_2722_0a95u64 as i64, 0x2545_f491_4f6c_dd1du64 as i64, 0x6c8e_9cf5_7093_2bd5u64 as i64);
    let mut a3 = _mm256_set_epi64x(0x369d_ea0f_31a5_3f85u64 as i64, 0xdb4f_0b91_75ae_2165u64 as i64, 0xb79f_7b95_8342_3101u64 as i64, 0x9fb2_1c65_1e98_df25u64 as i64);
    let mut a4 = _mm256_set_epi64x(0x4528_21e6_38d0_1377u64 as i64, 0xbe54_66cf_34e9_0c6cu64 as i64, 0xc0ac_29b7_c97c_50ddu64 as i64, 0x3f84_d5b5_b547_0917u64 as i64);
    let mut a5 = _mm256_set_epi64x(0x9216_d5d9_8979_fb1bu64 as i64, 0xd131_0ba6_98df_b5acu64 as i64, 0x2ffd_72db_d01a_dfb7u64 as i64, 0xb8e1_afed_6a26_7e96u64 as i64);
    let mut a6 = _mm256_set_epi64x(0xba7c_9045_f12c_7f99u64 as i64, 0x24a1_9947_b391_6cf7u64 as i64, 0x0801_f2e2_858e_fc16u64 as i64, 0x6369_20d8_7157_4e69u64 as i64);
    let mut a7 = _mm256_set_epi64x(0x85eb_ca77_c2b2_ae63u64 as i64, 0x1656_67b1_9e37_79f9u64 as i64, 0xc2b2_ae3d_27d4_eb4fu64 as i64, 0x27d4_eb2f_1656_67c5u64 as i64);
    let mut k = _mm256_set_epi64x(0x243f_6a88_85a3_08d3u64 as i64, 0x1319_8a2e_0370_7344u64 as i64, 0xa409_3822_299f_31d0u64 as i64, 0x082e_fa98_ec4e_6c89u64 as i64);
    let k_step = _mm256_set_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64, 0xbf58_476d_1ce4_e5b9u64 as i64, 0x94d0_49bb_1331_11ebu64 as i64, 0xd6e8_feb8_6659_fd93u64 as i64);

    if rem >= 2 << 20 {
        while rem > 2304 {
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(2048) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(2112) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(2176) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(2240) as *const i8);
                let v0 = _mm256_loadu_si256(ptr as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                let v3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
                let s0 = _mm256_xor_si256(v0, k);
                let s1 = _mm256_xor_si256(v1, k);
                let s2 = _mm256_xor_si256(v2, k);
                let s3 = _mm256_xor_si256(v3, k);
                a0 = _mm256_add_epi64(_mm256_add_epi64(a0, v1), _mm256_mul_epu32(s0, _mm256_srli_epi64(s0, 32)));
                a1 = _mm256_add_epi64(_mm256_add_epi64(a1, v0), _mm256_mul_epu32(s1, _mm256_srli_epi64(s1, 32)));
                a2 = _mm256_add_epi64(_mm256_add_epi64(a2, v3), _mm256_mul_epu32(s2, _mm256_srli_epi64(s2, 32)));
                a3 = _mm256_add_epi64(_mm256_add_epi64(a3, v2), _mm256_mul_epu32(s3, _mm256_srli_epi64(s3, 32)));
                let v4 = _mm256_loadu_si256(ptr.add(128) as *const __m256i);
                let v5 = _mm256_loadu_si256(ptr.add(160) as *const __m256i);
                let v6 = _mm256_loadu_si256(ptr.add(192) as *const __m256i);
                let v7 = _mm256_loadu_si256(ptr.add(224) as *const __m256i);
                let s4 = _mm256_xor_si256(v4, k);
                let s5 = _mm256_xor_si256(v5, k);
                let s6 = _mm256_xor_si256(v6, k);
                let s7 = _mm256_xor_si256(v7, k);
                a4 = _mm256_add_epi64(_mm256_add_epi64(a4, v5), _mm256_mul_epu32(s4, _mm256_srli_epi64(s4, 32)));
                a5 = _mm256_add_epi64(_mm256_add_epi64(a5, v4), _mm256_mul_epu32(s5, _mm256_srli_epi64(s5, 32)));
                a6 = _mm256_add_epi64(_mm256_add_epi64(a6, v7), _mm256_mul_epu32(s6, _mm256_srli_epi64(s6, 32)));
                a7 = _mm256_add_epi64(_mm256_add_epi64(a7, v6), _mm256_mul_epu32(s7, _mm256_srli_epi64(s7, 32)));
                k = _mm256_add_epi64(k, k_step);
                ptr = ptr.add(256);
            }
            rem -= 256;
        }
    }
    while rem >= 256 {
        unsafe {
            let v0 = _mm256_loadu_si256(ptr as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
            let s0 = _mm256_xor_si256(v0, k);
            let s1 = _mm256_xor_si256(v1, k);
            let s2 = _mm256_xor_si256(v2, k);
            let s3 = _mm256_xor_si256(v3, k);
            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, v1), _mm256_mul_epu32(s0, _mm256_srli_epi64(s0, 32)));
            a1 = _mm256_add_epi64(_mm256_add_epi64(a1, v0), _mm256_mul_epu32(s1, _mm256_srli_epi64(s1, 32)));
            a2 = _mm256_add_epi64(_mm256_add_epi64(a2, v3), _mm256_mul_epu32(s2, _mm256_srli_epi64(s2, 32)));
            a3 = _mm256_add_epi64(_mm256_add_epi64(a3, v2), _mm256_mul_epu32(s3, _mm256_srli_epi64(s3, 32)));
            let v4 = _mm256_loadu_si256(ptr.add(128) as *const __m256i);
            let v5 = _mm256_loadu_si256(ptr.add(160) as *const __m256i);
            let v6 = _mm256_loadu_si256(ptr.add(192) as *const __m256i);
            let v7 = _mm256_loadu_si256(ptr.add(224) as *const __m256i);
            let s4 = _mm256_xor_si256(v4, k);
            let s5 = _mm256_xor_si256(v5, k);
            let s6 = _mm256_xor_si256(v6, k);
            let s7 = _mm256_xor_si256(v7, k);
            a4 = _mm256_add_epi64(_mm256_add_epi64(a4, v5), _mm256_mul_epu32(s4, _mm256_srli_epi64(s4, 32)));
            a5 = _mm256_add_epi64(_mm256_add_epi64(a5, v4), _mm256_mul_epu32(s5, _mm256_srli_epi64(s5, 32)));
            a6 = _mm256_add_epi64(_mm256_add_epi64(a6, v7), _mm256_mul_epu32(s6, _mm256_srli_epi64(s6, 32)));
            a7 = _mm256_add_epi64(_mm256_add_epi64(a7, v6), _mm256_mul_epu32(s7, _mm256_srli_epi64(s7, 32)));
            k = _mm256_add_epi64(k, k_step);
            ptr = ptr.add(256);
        }
        rem -= 256;
    }
    while rem >= 128 {
        unsafe {
            let v0 = _mm256_loadu_si256(ptr as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
            let s0 = _mm256_xor_si256(v0, k);
            let s1 = _mm256_xor_si256(v1, k);
            let s2 = _mm256_xor_si256(v2, k);
            let s3 = _mm256_xor_si256(v3, k);
            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, v1), _mm256_mul_epu32(s0, _mm256_srli_epi64(s0, 32)));
            a1 = _mm256_add_epi64(_mm256_add_epi64(a1, v0), _mm256_mul_epu32(s1, _mm256_srli_epi64(s1, 32)));
            a2 = _mm256_add_epi64(_mm256_add_epi64(a2, v3), _mm256_mul_epu32(s2, _mm256_srli_epi64(s2, 32)));
            a3 = _mm256_add_epi64(_mm256_add_epi64(a3, v2), _mm256_mul_epu32(s3, _mm256_srli_epi64(s3, 32)));
            k = _mm256_add_epi64(k, k_step);
            ptr = ptr.add(128);
        }
        rem -= 128;
    }
    while rem >= 32 {
        unsafe {
            let v = _mm256_loadu_si256(ptr as *const __m256i);
            let s = _mm256_xor_si256(v, k);
            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, _mm256_mul_epu32(s, _mm256_srli_epi64(s, 32))), v);
            k = _mm256_add_epi64(k, k_step);
            ptr = ptr.add(32);
        }
        rem -= 32;
    }
    let rot = |v: __m256i, n: i32| match n {
        17 => _mm256_or_si256(_mm256_slli_epi64(v, 17), _mm256_srli_epi64(v, 47)),
        29 => _mm256_or_si256(_mm256_slli_epi64(v, 29), _mm256_srli_epi64(v, 35)),
        13 => _mm256_or_si256(_mm256_slli_epi64(v, 13), _mm256_srli_epi64(v, 51)),
        _ => _mm256_or_si256(_mm256_slli_epi64(v, 37), _mm256_srli_epi64(v, 27)),
    };
    let b0 = _mm256_add_epi64(a0, rot(a4, 17));
    let b1 = _mm256_add_epi64(a1, rot(a5, 29));
    let b2 = _mm256_add_epi64(a2, rot(a6, 13));
    let b3 = _mm256_add_epi64(a3, rot(a7, 37));
    let (mut l0, mut l1, mut l2, mut l3) = ([0u64; 4], [0u64; 4], [0u64; 4], [0u64; 4]);
    unsafe {
        _mm256_storeu_si256(l0.as_mut_ptr() as *mut __m256i, b0);
        _mm256_storeu_si256(l1.as_mut_ptr() as *mut __m256i, b1);
        _mm256_storeu_si256(l2.as_mut_ptr() as *mut __m256i, b2);
        _mm256_storeu_si256(l3.as_mut_ptr() as *mut __m256i, b3);
    }
    let mut h = mix64((len as u64).wrapping_add(l0[0].wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ l0[1].rotate_left(17) ^ l0[2].rotate_left(31) ^ l0[3].rotate_left(47));
    h = mix64(h.wrapping_add(l1[0]) ^ l1[1].rotate_left(13) ^ l1[2].rotate_left(29) ^ l1[3].rotate_left(43));
    h = mix64(h.wrapping_add(l2[0]) ^ l2[1].rotate_left(11) ^ l2[2].rotate_left(23) ^ l2[3].rotate_left(37));
    h = mix64(h.wrapping_add(l3[0]) ^ l3[1].rotate_left(7) ^ l3[2].rotate_left(19) ^ l3[3].rotate_left(41));
    let mut tail_idx = 0usize;
    while rem >= 8 {
        let word = unsafe { (ptr as *const u64).read_unaligned() }.to_le();
        h = mix64(h ^ word.wrapping_add((tail_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        ptr = unsafe { ptr.add(8) };
        rem -= 8;
        tail_idx += 1;
    }
    if rem > 0 {
        let mut last = 0u64;
        for i in 0..rem {
            last |= u64::from(unsafe { *ptr.add(i) }) << (i * 8);
        }
        h = mix64(h ^ last ^ ((rem as u64) << 56));
    }
    h
}

fn rust_avx2(bytes: &[u8]) -> u64 {
    unsafe { rust_hash_avx2_full(bytes) }
}

fn rust_8x_pf2m(bytes: &[u8]) -> u64 {
    unsafe { rust_hash_avx2_8x_pf2m(bytes) }
}

fn blood_hybrid(bytes: &[u8]) -> u64 {
    if bytes.len() < 1024 {
        return xxh3_64(bytes);
    }
    ch::hash(bytes)
}

fn make_buf(size: usize) -> Vec<u8> {
    let mut buf = vec![0u8; size];
    let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (size as u64);
    for chunk in buf.as_chunks_mut::<8>().0 {
        s = s.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(0x94d0_49bb_1331_11eb);
        *chunk = (s ^ (s >> 29)).to_le_bytes();
    }
    buf
}

fn main() {
    type HashSide = (&'static str, fn(&[u8]) -> u64);
    let fns: [HashSide; 5] = [
        ("xxh3_64", xxh3_64),
        ("rust_avx2", rust_avx2),
        ("rust_8x_pf", rust_8x_pf2m),
        ("blood_8x", ch::hash),
        ("blood_hybrid", blood_hybrid),
    ];

    let sizes = [
        128usize,
        512,
        1 << 10,
        2 << 10,
        4 << 10,
        16 << 10,
        64 << 10,
        256 << 10,
        1 << 20,
        4 << 20,
        16 << 20,
    ];
    let rounds = 9usize;

    print!("{:>8}", "size");
    for (name, _) in fns {
        print!(" | {:>22}", name);
    }
    println!();
    println!("{}", "-".repeat(8 + fns.len() * 25));

    for &size in &sizes {
        let buf = make_buf(size);
        assert_eq!(rust_8x_pf2m(&buf), ch::hash(&buf), "matched 8x_pf2m mismatch at {size}");

        let iters = ((64 << 20) / size).clamp(4, 200_000);
        for (_, f) in fns {
            black_box(f(black_box(&buf)));
        }

        let mut best_ns = [f64::INFINITY; 5];
        for r in 0..rounds {
            for idx in 0..fns.len() {
                let k = if r % 2 == 0 { idx } else { fns.len() - 1 - idx };
                let f = fns[k].1;
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {
                    acc ^= f(black_box(&buf));
                }
                let dt = t0.elapsed().as_nanos() as f64 / iters as f64;
                black_box(acc);
                if dt < best_ns[k] {
                    best_ns[k] = dt;
                }
            }
        }

        let label = if size >= 1 << 20 {
            format!("{} MiB", size >> 20)
        } else if size >= 1024 {
            format!("{} KiB", size >> 10)
        } else {
            format!("{} B", size)
        };
        let rust_ns = best_ns[1];
        print!("{:>8}", label);
        for &ns in &best_ns {
            let gbs = (size as f64) / ns;
            let us = ns / 1000.0;
            print!(" | {:>6.2}G {:>6.3}us {:>4.2}x", gbs, us, rust_ns / ns);
        }
        println!();
    }
    println!();
    println!("(best of {rounds} alternating rounds; decimal GB/s, us/call, speedup vs live rust_avx2)");
}
