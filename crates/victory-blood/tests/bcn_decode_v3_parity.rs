//! Exhaustive + randomized bit-exact parity tests and pinned-core benchmark
//! for `victory_blood::bcn_decode_v3` (W13-03, Patch #16 + #15 + #14).
//!
//! Run parity:
//!   cargo test --release -p victory-blood --test bcn_decode_v3_parity
//! Run pinned benchmark:
//!   taskset -c 0 cargo test --release -p victory-blood --test bcn_decode_v3_parity -- --ignored --nocapture

use std::hint::black_box;
use std::time::Instant;
use victory_blood::{bcn_decode_v2, bcn_decode_v3};
use victory_formats::bcn::{BcFormat, Texels, decode_block};

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn texels_eq_bits(a: &Texels, b: &Texels) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits()))
}

fn rust_bc7_rgba8(block: &[u8]) -> Result<[u8; 64], String> {
    let texels = decode_block(98, block)?;
    let mut out = [0u8; 64];
    for i in 0..16 {
        for c in 0..4 {
            out[i * 4 + c] = (texels[i][c].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(out)
}

fn rust_yuy2(src: &[u8], dst: &mut [u8]) {
    let pairs = (src.len() / 4).min(dst.len() / 8);
    for p in 0..pairs {
        let du = i32::from(src[p * 4 + 1]) - 128;
        let dv = i32::from(src[p * 4 + 3]) - 128;
        for (k, yi) in [src[p * 4], src[p * 4 + 2]].into_iter().enumerate() {
            let y298 = 298 * (i32::from(yi) - 16) + 128;
            let d = p * 8 + k * 4;
            dst[d] = ((y298 + 409 * dv) >> 8).clamp(0, 255) as u8;
            dst[d + 1] = ((y298 - 100 * du - 208 * dv) >> 8).clamp(0, 255) as u8;
            dst[d + 2] = ((y298 + 516 * du) >> 8).clamp(0, 255) as u8;
            dst[d + 3] = 255;
        }
    }
}

fn rust_mip_exact(src: &[u8], dst: &mut [u8], src_w: usize, src_h: usize) {
    let dw = src_w / 2;
    let dh = src_h / 2;
    for y in 0..dh {
        let r0 = (y * 2) * src_w * 4;
        let r1 = (y * 2 + 1) * src_w * 4;
        for x in 0..dw {
            let so = x * 8;
            let d = (y * dw + x) * 4;
            for c in 0..4 {
                let s = u32::from(src[r0 + so + c])
                    + u32::from(src[r0 + so + 4 + c])
                    + u32::from(src[r1 + so + c])
                    + u32::from(src[r1 + so + 4 + c]);
                dst[d + c] = ((s + 2) >> 2) as u8;
            }
        }
    }
}

fn rust_mip_fast(src: &[u8], dst: &mut [u8], src_w: usize, src_h: usize) {
    let dw = src_w / 2;
    let dh = src_h / 2;
    for y in 0..dh {
        let r0 = (y * 2) * src_w * 4;
        let r1 = (y * 2 + 1) * src_w * 4;
        for x in 0..dw {
            let so = x * 8;
            let d = (y * dw + x) * 4;
            for c in 0..4 {
                let v0 = (u32::from(src[r0 + so + c]) + u32::from(src[r1 + so + c]) + 1) >> 1;
                let v1 = (u32::from(src[r0 + so + 4 + c]) + u32::from(src[r1 + so + 4 + c]) + 1) >> 1;
                dst[d + c] = ((v0 + v1 + 1) >> 1) as u8;
            }
        }
    }
}

#[test]
fn env_gate_and_anchor() {
    assert!(bcn_decode_v3::parse_enabled(None));
    assert!(bcn_decode_v3::parse_enabled(Some("1")));
    assert!(bcn_decode_v3::parse_enabled(Some("on")));
    assert!(bcn_decode_v3::parse_enabled(Some("true")));
    assert!(!bcn_decode_v3::parse_enabled(Some("0")));
    assert!(!bcn_decode_v3::parse_enabled(Some("off")));
    assert!(!bcn_decode_v3::parse_enabled(Some("FALSE")));
    assert!(!bcn_decode_v3::parse_enabled(Some("  Off ")));
    assert_ne!(bcn_decode_v3::anchor(), 0);
}

#[test]
fn bc1_bc2_bc3_bc4_bc5_parity() {
    let mut rng = 0x1337_b00b_cafe_5678u64;
    const N: usize = 4096;
    let mut raw8 = vec![0u8; N * 8];
    let mut raw16 = vec![0u8; N * 16];
    for c in raw8.as_chunks_mut::<8>().0 {
        *c = next(&mut rng).to_le_bytes();
    }
    for c in raw16.as_chunks_mut::<8>().0 {
        *c = next(&mut rng).to_le_bytes();
    }
    for (k, (c0, c1)) in [(0u16, 0u16), (0xffff, 0xffff), (0, 0xffff), (0xffff, 0), (0x1234, 0x1234)]
        .into_iter()
        .enumerate()
    {
        raw8[k * 8..k * 8 + 2].copy_from_slice(&c0.to_le_bytes());
        raw8[k * 8 + 2..k * 8 + 4].copy_from_slice(&c1.to_le_bytes());
        raw16[k * 16 + 8..k * 16 + 10].copy_from_slice(&c0.to_le_bytes());
        raw16[k * 16 + 10..k * 16 + 12].copy_from_slice(&c1.to_le_bytes());
    }

    let mut out_v3 = vec![[[0.0f32; 4]; 16]; N];
    let mut out_u8 = vec![0u8; N * 64];

    assert_eq!(bcn_decode_v3::decode_bc1_blocks(&[0u8; 7], &mut out_v3[..1]), 0);
    assert_eq!(bcn_decode_v3::decode_bc1_blocks(&raw8, &mut out_v3), N);
    assert_eq!(bcn_decode_v3::decode_bc1_rgba8(&raw8, &mut out_u8), N);
    for (i, got) in out_v3.iter().enumerate() {
        let want = decode_block(BcFormat::Bc1Unorm as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
        assert!(texels_eq_bits(got, &want), "bc1 f32 mismatch at {i}");
        for j in 0..16 {
            for c in 0..4 {
                let w8 = (want[j][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                assert_eq!(out_u8[i * 64 + j * 4 + c], w8, "bc1 u8 mismatch at {i}.{j}.{c}");
            }
        }
    }

    assert_eq!(bcn_decode_v3::decode_bc2_blocks(&raw16, &mut out_v3), N);
    for (i, got) in out_v3.iter().enumerate() {
        let want = decode_block(BcFormat::Bc2Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
        assert!(texels_eq_bits(got, &want), "bc2 mismatch at {i}");
    }

    assert_eq!(bcn_decode_v3::decode_bc3_blocks(&raw16, &mut out_v3), N);
    assert_eq!(bcn_decode_v3::decode_bc3_rgba8(&raw16, &mut out_u8), N);
    for (i, got) in out_v3.iter().enumerate() {
        let want = decode_block(BcFormat::Bc3Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
        assert!(texels_eq_bits(got, &want), "bc3 f32 mismatch at {i}");
        for j in 0..16 {
            for c in 0..4 {
                let w8 = (want[j][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                assert_eq!(out_u8[i * 64 + j * 4 + c], w8, "bc3 u8 mismatch at {i}.{j}.{c}");
            }
        }
    }

    let mut all_bc4 = vec![0u8; 65_536 * 8];
    for a0 in 0..256usize {
        for a1 in 0..256usize {
            let idx = a0 * 256 + a1;
            let o = idx * 8;
            all_bc4[o] = a0 as u8;
            all_bc4[o + 1] = a1 as u8;
            let sel: u64 = 0o76543210u64 | (0o01234567u64 << 24);
            all_bc4[o + 2..o + 8].copy_from_slice(&sel.to_le_bytes()[..6]);
        }
    }
    let mut au = vec![[[0.0f32; 4]; 16]; 65_536];
    let mut as_ = vec![[[0.0f32; 4]; 16]; 65_536];
    assert_eq!(bcn_decode_v3::decode_bc4_blocks(&all_bc4, &mut au, false), 65_536);
    assert_eq!(bcn_decode_v3::decode_bc4_blocks(&all_bc4, &mut as_, true), 65_536);
    for idx in 0..65_536usize {
        let blk = &all_bc4[idx * 8..idx * 8 + 8];
        let wu = decode_block(BcFormat::Bc4Unorm as u32, blk).unwrap();
        assert!(texels_eq_bits(&au[idx], &wu), "bc4u pair ({},{})", blk[0], blk[1]);
        let ws = decode_block(BcFormat::Bc4Snorm as u32, blk).unwrap();
        assert!(texels_eq_bits(&as_[idx], &ws), "bc4s pair ({},{})", blk[0] as i8, blk[1] as i8);
    }

    for signed in [false, true] {
        let fmt4 = if signed { BcFormat::Bc4Snorm } else { BcFormat::Bc4Unorm };
        let fmt5 = if signed { BcFormat::Bc5Snorm } else { BcFormat::Bc5Unorm };
        assert_eq!(bcn_decode_v3::decode_bc4_blocks(&raw8, &mut out_v3, signed), N);
        for (i, got) in out_v3.iter().enumerate() {
            let want = decode_block(fmt4 as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
            assert!(texels_eq_bits(got, &want), "bc4 signed={signed} at {i}");
        }
        assert_eq!(bcn_decode_v3::decode_bc5_blocks(&raw16, &mut out_v3, signed), N);
        for (i, got) in out_v3.iter().enumerate() {
            let want = decode_block(fmt5 as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
            assert!(texels_eq_bits(got, &want), "bc5 signed={signed} at {i}");
        }
    }
}

#[test]
fn bc7_all_modes_parity() {
    let mut rng = 0xd00d_feed_9876_5432u64;
    for mode in 0u8..8 {
        let n = 256usize;
        let mut src = vec![0u8; n * 16];
        for i in 0..n {
            let mut lo = next(&mut rng);
            let hi = next(&mut rng);
            let mask = if mode == 7 { 0xffu64 } else { (1u64 << (mode + 1)) - 1 };
            lo = (lo & !mask) | (1u64 << mode);
            src[i * 16..i * 16 + 8].copy_from_slice(&lo.to_le_bytes());
            src[i * 16 + 8..i * 16 + 16].copy_from_slice(&hi.to_le_bytes());
        }
        let mut dst_v3 = vec![0u8; n * 64];
        let mut dst_v2 = vec![0u8; n * 64];
        assert_eq!(bcn_decode_v3::decode_bc7_blocks(&src, &mut dst_v3), n);
        assert_eq!(bcn_decode_v2::decode_bc7_blocks(&src, &mut dst_v2), n);
        assert_eq!(dst_v3, dst_v2, "bc7 v3 vs v2 mismatch mode={mode}");
        for i in 0..n {
            let want = rust_bc7_rgba8(&src[i * 16..i * 16 + 16]).unwrap();
            assert_eq!(&dst_v3[i * 64..i * 64 + 64], &want[..], "bc7 mode={mode} blk={i}");
        }
    }
    let mut s = vec![0x40u8; 8 * 16];
    s[3 * 16] = 0x00;
    let mut dst = vec![0u8; 8 * 64];
    assert_eq!(bcn_decode_v3::decode_bc7_blocks(&s, &mut dst), 3);
    assert_eq!(bcn_decode_v3::decode_bc7_blocks(&s, &mut dst[..8 * 64 - 1]), 0);
}

#[test]
fn yuy2_and_mip_downsample_parity() {
    let mut rng = 0x51a7_c0de_2468_ace0u64;
    for pairs in [0, 1, 2, 3, 4, 5, 7, 8, 9, 127, 256] {
        let mut ysrc = vec![0u8; pairs * 4];
        for b in &mut ysrc {
            *b = next(&mut rng) as u8;
        }
        let mut yg = vec![0u8; pairs * 8];
        let mut yw = vec![0u8; pairs * 8];
        assert_eq!(bcn_decode_v3::yuy2_to_rgba8(&ysrc, &mut yg), pairs * 2);
        rust_yuy2(&ysrc, &mut yw);
        assert_eq!(yg, yw, "yuy2 pairs={pairs}");
    }
    let vals = [0u8, 1, 2, 3, 127, 128, 253, 254, 255];
    let mut edge = vec![0u8; 9 * 9 * 4 * 4];
    for i in 0..(9 * 9) {
        let a = vals[i % 9];
        let b = vals[i / 9];
        for c in 0..4 {
            let p = i * 4;
            edge[p * 4 + c] = a;
            edge[(p + 1) * 4 + c] = b;
            edge[(p + 2) * 4 + c] = vals[(i + c) % 9];
            edge[(p + 3) * 4 + c] = vals[(i * 3 + c) % 9];
        }
    }
    let mut ge = vec![0u8; 162 * 4];
    let mut we = vec![0u8; 162 * 4];
    assert_eq!(bcn_decode_v3::mip_downsample_2x2_rgba8(&edge, &mut ge, 162, 2), 81);
    rust_mip_exact(&edge, &mut we, 162, 2);
    assert_eq!(ge, we, "mip exact boundary");

    for (w, h) in [(2, 2), (4, 4), (6, 2), (10, 8), (18, 6), (64, 32), (129, 65)] {
        let mut src = vec![0u8; w * h * 4];
        for b in &mut src {
            *b = next(&mut rng) as u8;
        }
        let dw = w / 2;
        let dh = h / 2;
        let mut g_ex = vec![0u8; dw * dh * 4];
        let mut w_ex = vec![0u8; dw * dh * 4];
        let mut g_fa = vec![0u8; dw * dh * 4];
        let mut w_fa = vec![0u8; dw * dh * 4];
        assert_eq!(bcn_decode_v3::mip_downsample_2x2_rgba8(&src, &mut g_ex, w, h), dw * dh);
        assert_eq!(bcn_decode_v3::mip_downsample_2x2_rgba8_fast(&src, &mut g_fa, w, h), dw * dh);
        rust_mip_exact(&src, &mut w_ex, w, h);
        rust_mip_fast(&src, &mut w_fa, w, h);
        assert_eq!(g_ex, w_ex, "mip exact {w}x{h}");
        assert_eq!(g_fa, w_fa, "mip fast {w}x{h}");
        for i in 0..g_fa.len() {
            assert!(g_fa[i].abs_diff(w_ex[i]) <= 1, "mip fast diff>1 at {i}");
        }
    }
    assert_eq!(bcn_decode_v3::mip_downsample_2x2_rgba8(&[0u8; 4], &mut [0u8; 4], 1, 1), 0);
}

#[cfg(target_os = "linux")]
fn pin_core0() {
    // SAFETY: valid cpu_set_t for current thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn median_us(mut f: impl FnMut(), iters: usize) -> f64 {
    const ROUNDS: usize = 21;
    for _ in 0..3 {
        f();
    }
    let mut times = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        times.push(t0.elapsed().as_nanos() as f64 / (iters as f64 * 1e3));
    }
    times.sort_by(f64::total_cmp);
    times[ROUNDS / 2]
}

fn report(name: &str, rust_us: f64, v2_us: Option<f64>, v3_us: f64) {
    match v2_us {
        Some(v2) => println!(
            "{name:<26} rust={rust_us:>9.1} us  v2={v2:>9.1} us  v3={v3_us:>9.1} us  vs_rust={:>5.2}x  vs_v2={:>5.2}x",
            rust_us / v3_us,
            v2 / v3_us
        ),
        None => println!(
            "{name:<26} rust={rust_us:>9.1} us  v2=       --     v3={v3_us:>9.1} us  vs_rust={:>5.2}x",
            rust_us / v3_us
        ),
    }
}

#[test]
#[ignore = "benchmark: run with taskset -c 0 cargo test --release -p victory-blood --test bcn_decode_v3_parity -- --ignored --nocapture"]
fn bench_bcn_decode_v3_pinned() {
    #[cfg(target_os = "linux")]
    pin_core0();
    let _ = black_box(bcn_decode_v2::anchor());
    let _ = black_box(bcn_decode_v3::anchor());
    let mut rng = 0x5eed_1234_abcd_ef01u64;
    const NB: usize = 16_384;
    let mut raw8 = vec![0u8; NB * 8];
    let mut raw16 = vec![0u8; NB * 16];
    let mut raw_bc7 = vec![0u8; NB * 16];
    for c in raw8.as_chunks_mut::<8>().0 {
        *c = next(&mut rng).to_le_bytes();
    }
    for c in raw16.as_chunks_mut::<8>().0 {
        *c = next(&mut rng).to_le_bytes();
    }
    for i in 0..NB {
        let mode = (next(&mut rng) & 7) as u8;
        let mut lo = next(&mut rng);
        let hi = next(&mut rng);
        let mask = if mode == 7 { 0xffu64 } else { (1u64 << (mode + 1)) - 1 };
        lo = (lo & !mask) | (1u64 << mode);
        raw_bc7[i * 16..i * 16 + 8].copy_from_slice(&lo.to_le_bytes());
        raw_bc7[i * 16 + 8..i * 16 + 16].copy_from_slice(&hi.to_le_bytes());
    }
    let mut tex: Vec<Texels> = vec![[[0.0f32; 4]; 16]; NB];
    let mut bc_u8 = vec![0u8; NB * 64];

    println!("=== BCn decoders ({NB} blocks, taskset -c 0) ===");
    for (name, fmt, signed) in [
        ("bc1_unorm", BcFormat::Bc1Unorm, false),
        ("bc2_unorm", BcFormat::Bc2Unorm, false),
        ("bc3_unorm", BcFormat::Bc3Unorm, false),
        ("bc4_unorm", BcFormat::Bc4Unorm, false),
        ("bc4_snorm", BcFormat::Bc4Snorm, true),
        ("bc5_unorm", BcFormat::Bc5Unorm, false),
        ("bc5_snorm", BcFormat::Bc5Snorm, true),
    ] {
        let stride = fmt.block_bytes();
        let src = if stride == 8 { &raw8 } else { &raw16 };
        let code = fmt as u32;
        let ru = median_us(|| {
            for (i, d) in black_box(&mut tex).iter_mut().enumerate() {
                *d = decode_block(code, &src[i * stride..(i + 1) * stride]).unwrap();
            }
        }, 2);
        let v2u = median_us(|| {
            let n = match fmt {
                BcFormat::Bc1Unorm => bcn_decode_v2::decode_bc1_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc2Unorm => bcn_decode_v2::decode_bc2_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc3Unorm => bcn_decode_v2::decode_bc3_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc4Unorm | BcFormat::Bc4Snorm => bcn_decode_v2::decode_bc4_blocks(black_box(src), black_box(&mut tex), signed),
                BcFormat::Bc5Unorm | BcFormat::Bc5Snorm => bcn_decode_v2::decode_bc5_blocks(black_box(src), black_box(&mut tex), signed),
                _ => 0,
            };
            black_box(n);
        }, 4);
        let v3u = median_us(|| {
            let n = match fmt {
                BcFormat::Bc1Unorm => bcn_decode_v3::decode_bc1_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc2Unorm => bcn_decode_v3::decode_bc2_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc3Unorm => bcn_decode_v3::decode_bc3_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc4Unorm | BcFormat::Bc4Snorm => bcn_decode_v3::decode_bc4_blocks(black_box(src), black_box(&mut tex), signed),
                BcFormat::Bc5Unorm | BcFormat::Bc5Snorm => bcn_decode_v3::decode_bc5_blocks(black_box(src), black_box(&mut tex), signed),
                _ => 0,
            };
            black_box(n);
        }, 4);
        report(name, ru, Some(v2u), v3u);
    }

    let r_bc1_u8 = median_us(|| {
        for i in 0..NB {
            let t = decode_block(BcFormat::Bc1Unorm as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
            for j in 0..16 {
                for c in 0..4 {
                    bc_u8[i * 64 + j * 4 + c] = (t[j][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        black_box(&bc_u8);
    }, 2);
    let v2_bc1_u8 = median_us(|| {
        black_box(bcn_decode_v2::decode_bc1_rgba8(black_box(&raw8), black_box(&mut bc_u8)));
    }, 4);
    let v3_bc1_u8 = median_us(|| {
        black_box(bcn_decode_v3::decode_bc1_rgba8(black_box(&raw8), black_box(&mut bc_u8)));
    }, 4);
    report("bc1_rgba8", r_bc1_u8, Some(v2_bc1_u8), v3_bc1_u8);

    let r_bc3_u8 = median_us(|| {
        for i in 0..NB {
            let t = decode_block(BcFormat::Bc3Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
            for j in 0..16 {
                for c in 0..4 {
                    bc_u8[i * 64 + j * 4 + c] = (t[j][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        black_box(&bc_u8);
    }, 2);
    let v3_bc3_u8 = median_us(|| {
        black_box(bcn_decode_v3::decode_bc3_rgba8(black_box(&raw16), black_box(&mut bc_u8)));
    }, 4);
    report("bc3_rgba8", r_bc3_u8, None, v3_bc3_u8);

    let r_bc7 = median_us(|| {
        for i in 0..NB {
            let w = rust_bc7_rgba8(&raw_bc7[i * 16..i * 16 + 16]).unwrap();
            bc_u8[i * 64..i * 64 + 64].copy_from_slice(&w);
        }
        black_box(&bc_u8);
    }, 1);
    let v2_bc7 = median_us(|| {
        black_box(bcn_decode_v2::decode_bc7_blocks(black_box(&raw_bc7), black_box(&mut bc_u8)));
    }, 2);
    let v3_bc7 = median_us(|| {
        black_box(bcn_decode_v3::decode_bc7_blocks(black_box(&raw_bc7), black_box(&mut bc_u8)));
    }, 2);
    report("bc7_rgba8", r_bc7, Some(v2_bc7), v3_bc7);

    println!("=== Pixel conversions (512Kpx YUY2, 1024x1024->512x512 mip) ===");
    let yuy2_src = vec![0x80u8; 512 * 1024 * 2];
    let mut yuy2_dst = vec![0u8; 512 * 1024 * 4];
    let r_yuy2 = median_us(|| {
        rust_yuy2(black_box(&yuy2_src), black_box(&mut yuy2_dst));
    }, 2);
    let v2_yuy2 = median_us(|| {
        black_box(bcn_decode_v2::yuy2_to_rgba8(black_box(&yuy2_src), black_box(&mut yuy2_dst)));
    }, 2);
    let v3_yuy2 = median_us(|| {
        black_box(bcn_decode_v3::yuy2_to_rgba8(black_box(&yuy2_src), black_box(&mut yuy2_dst)));
    }, 2);
    report("yuy2_to_rgba8", r_yuy2, Some(v2_yuy2), v3_yuy2);

    let mut mip_src = vec![0u8; 1024 * 1024 * 4];
    for b in &mut mip_src {
        *b = next(&mut rng) as u8;
    }
    let mut mip_dst = vec![0u8; 512 * 512 * 4];
    let r_me = median_us(|| {
        rust_mip_exact(black_box(&mip_src), black_box(&mut mip_dst), 1024, 1024);
    }, 4);
    let v3_me = median_us(|| {
        black_box(bcn_decode_v3::mip_downsample_2x2_rgba8(black_box(&mip_src), black_box(&mut mip_dst), 1024, 1024));
    }, 4);
    report("mip_2x2_rgba8_exact", r_me, None, v3_me);

    let r_mf = median_us(|| {
        rust_mip_fast(black_box(&mip_src), black_box(&mut mip_dst), 1024, 1024);
    }, 4);
    let v3_mf = median_us(|| {
        black_box(bcn_decode_v3::mip_downsample_2x2_rgba8_fast(black_box(&mip_src), black_box(&mut mip_dst), 1024, 1024));
    }, 4);
    report("mip_2x2_rgba8_fast", r_mf, None, v3_mf);
}
