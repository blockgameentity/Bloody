//! Bit-exact parity tests and pinned-core benchmark for `blood/kernels/xxh3_fast.blood`.

use victory_blood::xxh3_fast;

fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
    let mut out = vec![0u8; len];
    for b in &mut out {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        *b = (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8;
    }
    out
}

#[test]
fn escape_hatch_parsing() {
    assert!(xxh3_fast::enabled_from(None));
    assert!(xxh3_fast::enabled_from(Some("1")));
    assert!(xxh3_fast::enabled_from(Some("on")));
    assert!(xxh3_fast::enabled_from(Some("true")));
    assert!(!xxh3_fast::enabled_from(Some("0")));
    assert!(!xxh3_fast::enabled_from(Some("off")));
    assert!(!xxh3_fast::enabled_from(Some("false")));
    assert!(!xxh3_fast::enabled_from(Some(" FALSE ")));
    assert_ne!(xxh3_fast::anchor(), 0);
}

#[test]
fn parity_every_length_0_to_2048_and_boundaries() {
    if !xxh3_fast::supported() {
        return;
    }

    // Every single byte length from 0 to 2048 inclusive.
    let buf = fill_pattern(2048 + 64, 0x1234_5678_9abc_def0);
    for len in 0..=2048 {
        let s = &buf[..len];
        let want64 = xxhash_rust::xxh3::xxh3_64(s);
        let got64 = xxh3_fast::xxh3_64_raw(s);
        assert_eq!(got64, want64, "xxh3_64 mismatch at len={len}");

        let want128 = xxhash_rust::xxh3::xxh3_128(s);
        let got128 = xxh3_fast::xxh3_128_raw(s);
        assert_eq!(got128, want128, "xxh3_128 mismatch at len={len}");
    }

    // All-zero buffers across every boundary regime.
    let zeros = vec![0u8; 4096];
    for len in [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 143, 144,
        159, 160, 175, 176, 191, 192, 207, 208, 223, 224, 239, 240, 241, 255, 256, 304, 305, 511, 512, 1023, 1024,
        1025, 1088, 1089, 2047, 2048, 2049, 4096,
    ] {
        let s = &zeros[..len];
        assert_eq!(xxh3_fast::xxh3_64_raw(s), xxhash_rust::xxh3::xxh3_64(s), "zero xxh3_64 len={len}");
        assert_eq!(xxh3_fast::xxh3_128_raw(s), xxhash_rust::xxh3::xxh3_128(s), "zero xxh3_128 len={len}");
    }

    // Misaligned slice offsets (1..=31 bytes).
    for off in 1..=31 {
        for len in [0usize, 1, 3, 4, 8, 9, 16, 17, 33, 64, 128, 129, 240, 241, 1024, 1025, 2000] {
            let s = &buf[off..off + len];
            assert_eq!(xxh3_fast::xxh3_64_raw(s), xxhash_rust::xxh3::xxh3_64(s), "misaligned64 off={off} len={len}");
            assert_eq!(
                xxh3_fast::xxh3_128_raw(s),
                xxhash_rust::xxh3::xxh3_128(s),
                "misaligned128 off={off} len={len}"
            );
        }
    }
}

#[test]
fn parity_large_spirv_sizes_up_to_2mb() {
    if !xxh3_fast::supported() {
        return;
    }

    let big = fill_pattern(2_000_000, 0xdead_beef_cafe_babe);
    for len in [4096usize, 16_384, 65_536, 65_537, 262_144, 524_288, 1_048_576, 1_600_000, 1_677_721, 2_000_000] {
        let s = &big[..len];
        assert_eq!(xxh3_fast::xxh3_64_raw(s), xxhash_rust::xxh3::xxh3_64(s), "big xxh3_64 len={len}");
        assert_eq!(xxh3_fast::xxh3_128_raw(s), xxhash_rust::xxh3::xxh3_128(s), "big xxh3_128 len={len}");
    }
    // Single-bit flip check at 1.6 MiB.
    let mut flipped = big[..1_600_000].to_vec();
    let h0 = xxh3_fast::xxh3_128_raw(&flipped);
    for pos in [0usize, 17, 1023, 1024, 800_000, 1_599_999] {
        flipped[pos] ^= 1;
        assert_ne!(xxh3_fast::xxh3_128_raw(&flipped), h0);
        assert_eq!(xxh3_fast::xxh3_128_raw(&flipped), xxhash_rust::xxh3::xxh3_128(&flipped));
        flipped[pos] ^= 1;
    }
}

#[test]
#[ignore = "run explicitly in release mode with taskset -c 0"]
fn bench_xxh3_pinned() {
    use std::hint::black_box;
    use std::time::Instant;

    assert!(xxh3_fast::supported());
    let sizes: &[(usize, usize)] = &[
        (16, 1_000_000),
        (64, 500_000),
        (128, 500_000),
        (129, 400_000),
        (192, 400_000),
        (240, 300_000),
        (241, 300_000),
        (256, 300_000),
        (512, 200_000),
        (1024, 150_000),
        (4096, 80_000),
        (65_536, 8_000),
        (524_288, 1_000),
        (1_600_000, 400),
    ];

    eprintln!("size_B\tmode\trust_ns\tblood_ns\tratio_rust_over_blood\trust_GBs\tblood_GBs");
    for &(size, iters) in sizes {
        let data = fill_pattern(size, 0x0123_4567_89ab_cdef ^ size as u64);
        let d = black_box(data.as_slice());

        // Sanity parity.
        assert_eq!(xxh3_fast::xxh3_128_raw(d), xxhash_rust::xxh3::xxh3_128(d));
        assert_eq!(xxh3_fast::xxh3_64_raw(d), xxhash_rust::xxh3::xxh3_64(d));

        // 128-bit (median of 5)
        let mut r128 = [0f64; 5];
        let mut b128 = [0f64; 5];
        for round in 0..5 {
            let mut sink = 0u128;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= xxhash_rust::xxh3::xxh3_128(black_box(d));
            }
            r128[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            black_box(sink);

            let mut sink = 0u128;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= xxh3_fast::xxh3_128_raw(black_box(d));
            }
            b128[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            black_box(sink);
        }
        r128.sort_by(f64::total_cmp);
        b128.sort_by(f64::total_cmp);
        let rust_ns = r128[2];
        let blood_ns = b128[2];

        eprintln!(
            "{size}\t128\t{rust_ns:.2}\t{blood_ns:.2}\t{:.3}x\t{:.2}\t{:.2}",
            rust_ns / blood_ns,
            size as f64 / rust_ns,
            size as f64 / blood_ns,
        );

        // 64-bit (median of 5)
        let mut r64 = [0f64; 5];
        let mut b64 = [0f64; 5];
        for round in 0..5 {
            let mut sink = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= xxhash_rust::xxh3::xxh3_64(black_box(d));
            }
            r64[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            black_box(sink);

            let mut sink = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= xxh3_fast::xxh3_64_raw(black_box(d));
            }
            b64[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            black_box(sink);
        }
        r64.sort_by(f64::total_cmp);
        b64.sort_by(f64::total_cmp);
        let rust_ns = r64[2];
        let blood_ns = b64[2];

        eprintln!(
            "{size}\t64\t{rust_ns:.2}\t{blood_ns:.2}\t{:.3}x\t{:.2}\t{:.2}",
            rust_ns / blood_ns,
            size as f64 / rust_ns,
            size as f64 / blood_ns,
        );
    }
}
