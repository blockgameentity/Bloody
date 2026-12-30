//! Pinned-core (`taskset -c 0`) `--release` benchmark comparing `victory_blood::bcn_decode_v2`
//! (Patch #14 `vpshufb`) against live Rust and Blood v1 kernels (W11-03).
//!
//! Run:
//!   taskset -c 0 cargo test --release -p victory-blood --test bcn_decode_v2_bench -- --ignored --nocapture

use std::hint::black_box;
use std::time::Instant;
use victory_blood::{bc7_decode, bcn_decode, bcn_decode_v2, pixel_conv};
use victory_formats::bcn::{BcFormat, Texels, decode_block};

const ROUNDS: usize = 21;

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn pin_core0() {
    #[cfg(target_os = "linux")]
    // SAFETY: valid cpu_set_t for current thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn median_ns(mut f: impl FnMut(), iters: usize) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut times = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        times.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    times.sort_by(f64::total_cmp);
    times[ROUNDS / 2]
}

fn report(name: &str, rust_ns: f64, v1_ns: Option<f64>, v2_ns: f64) {
    match v1_ns {
        Some(v1) => println!(
            "{name:<24} rust={rust_ns:>9.1} us  v1={v1:>9.1} us  v2={v2_ns:>9.1} us  vs_rust={:>5.2}x  vs_v1={:>5.2}x",
            rust_ns / v2_ns,
            v1 / v2_ns
        ),
        None => println!(
            "{name:<24} rust={rust_ns:>9.1} us  v1=       --     v2={v2_ns:>9.1} us  vs_rust={:>5.2}x",
            rust_ns / v2_ns
        ),
    }
}

#[test]
#[ignore = "benchmark: run with taskset -c 0 cargo test --release -- --ignored --nocapture"]
fn bench_bcn_decode_v2_pinned() {
    pin_core0();
    let mut rng = 0x5eed_1234_abcd_ef01u64;
    let _ = black_box(bcn_decode_v2::anchor());

    // --- 1. Pixel conversions (262,144 pixels = 1 MiB RGBA8) ---
    const NPX: usize = 262_144;
    let mut buf_u8 = vec![0u8; NPX * 4];
    for b in &mut buf_u8 {
        *b = next(&mut rng) as u8;
    }
    let mut buf_u16 = vec![0u16; NPX];
    for p in &mut buf_u16 {
        *p = next(&mut rng) as u16;
    }
    let mut buf_u32 = vec![0u32; NPX];
    for p in &mut buf_u32 {
        *p = next(&mut rng) as u32;
    }
    let mut out_u8 = vec![0u8; NPX * 4];
    let mut out_f32 = vec![0.0f32; NPX * 4];

    println!("=== Pixel conversions ({NPX} pixels, median of {ROUNDS}) ===");
    let mut work = buf_u8.clone();
    let r_sw = median_ns(|| {
        for px in black_box(&mut work).as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
    }, 8) / 1e3;
    let v2_sw = median_ns(|| {
        black_box(bcn_decode_v2::bgra_rgba_swizzle_inplace(black_box(&mut work)));
    }, 8) / 1e3;
    report("bgra_rgba_swizzle", r_sw, None, v2_sw);

    let r_so = median_ns(|| {
        for px in black_box(&mut work).as_chunks_mut::<4>().0 {
            px.swap(0, 2);
            px[3] = 255;
        }
    }, 8) / 1e3;
    let v2_so = median_ns(|| {
        black_box(bcn_decode_v2::bgra_to_rgba_opaque_inplace(black_box(&mut work)));
    }, 8) / 1e3;
    report("bgra_to_rgba_opaque", r_so, None, v2_so);

    let r_pm = median_ns(|| {
        for px in black_box(&mut work).as_chunks_mut::<4>().0 {
            let a = u32::from(px[3]);
            px[0] = ((u32::from(px[0]) * a + 127) / 255) as u8;
            px[1] = ((u32::from(px[1]) * a + 127) / 255) as u8;
            px[2] = ((u32::from(px[2]) * a + 127) / 255) as u8;
        }
    }, 4) / 1e3;
    let v2_pm = median_ns(|| {
        black_box(bcn_decode_v2::rgba8_premul_alpha_inplace(black_box(&mut work)));
    }, 4) / 1e3;
    report("rgba8_premul_alpha", r_pm, None, v2_pm);

    let r_b4 = median_ns(|| {
        for (i, &p) in black_box(&buf_u16).iter().enumerate() {
            out_u8[i * 4] = (((p >> 8) & 15) * 17) as u8;
            out_u8[i * 4 + 1] = (((p >> 4) & 15) * 17) as u8;
            out_u8[i * 4 + 2] = ((p & 15) * 17) as u8;
            out_u8[i * 4 + 3] = ((p >> 12) * 17) as u8;
        }
        black_box(&out_u8);
    }, 4) / 1e3;
    let v2_b4 = median_ns(|| {
        black_box(bcn_decode_v2::b4g4r4a4_to_rgba8(black_box(&buf_u16), black_box(&mut out_u8)));
    }, 4) / 1e3;
    report("b4g4r4a4_to_rgba8", r_b4, None, v2_b4);

    let r_565 = median_ns(|| {
        for (i, &p) in black_box(&buf_u16).iter().enumerate() {
            let r = (p >> 11) & 31;
            let g = (p >> 5) & 63;
            let b = p & 31;
            out_u8[i * 4] = ((r << 3) | (r >> 2)) as u8;
            out_u8[i * 4 + 1] = ((g << 2) | (g >> 4)) as u8;
            out_u8[i * 4 + 2] = ((b << 3) | (b >> 2)) as u8;
            out_u8[i * 4 + 3] = 255;
        }
        black_box(&out_u8);
    }, 4) / 1e3;
    let v2_565 = median_ns(|| {
        black_box(bcn_decode_v2::r5g6b5_to_rgba8(black_box(&buf_u16), black_box(&mut out_u8)));
    }, 4) / 1e3;
    report("r5g6b5_to_rgba8", r_565, None, v2_565);

    let r_5551 = median_ns(|| {
        for (i, &p) in black_box(&buf_u16).iter().enumerate() {
            let r = (p >> 10) & 31;
            let g = (p >> 5) & 31;
            let b = p & 31;
            out_u8[i * 4] = ((r << 3) | (r >> 2)) as u8;
            out_u8[i * 4 + 1] = ((g << 3) | (g >> 2)) as u8;
            out_u8[i * 4 + 2] = ((b << 3) | (b >> 2)) as u8;
            out_u8[i * 4 + 3] = if (p >> 15) != 0 { 255 } else { 0 };
        }
        black_box(&out_u8);
    }, 4) / 1e3;
    let v2_5551 = median_ns(|| {
        black_box(bcn_decode_v2::b5g5r5a1_to_rgba8(black_box(&buf_u16), black_box(&mut out_u8)));
    }, 4) / 1e3;
    report("b5g5r5a1_to_rgba8", r_5551, None, v2_5551);

    let r_1010102 = median_ns(|| {
        for (i, &w) in black_box(&buf_u32).iter().enumerate() {
            out_u8[i * 4] = (((w & 0x3ff) * 255 + 511) / 1023) as u8;
            out_u8[i * 4 + 1] = ((((w >> 10) & 0x3ff) * 255 + 511) / 1023) as u8;
            out_u8[i * 4 + 2] = ((((w >> 20) & 0x3ff) * 255 + 511) / 1023) as u8;
            out_u8[i * 4 + 3] = (((w >> 30) & 0x3) * 85) as u8;
        }
        black_box(&out_u8);
    }, 4) / 1e3;
    let v2_1010102 = median_ns(|| {
        black_box(bcn_decode_v2::r10g10b10a2_to_rgba8(black_box(&buf_u32), black_box(&mut out_u8)));
    }, 4) / 1e3;
    report("r10g10b10a2_to_rgba8", r_1010102, None, v2_1010102);

    let r_9995 = median_ns(|| {
        for (i, &w) in black_box(&buf_u32).iter().enumerate() {
            let [r, g, b] = victory_formats::pixel::r9g9b9e5(w);
            out_f32[i * 4] = r;
            out_f32[i * 4 + 1] = g;
            out_f32[i * 4 + 2] = b;
            out_f32[i * 4 + 3] = 1.0;
        }
        black_box(&out_f32);
    }, 4) / 1e3;
    let v1_9995 = median_ns(|| {
        black_box(pixel_conv::r9g9b9e5_to_rgba32f(black_box(&buf_u32), black_box(&mut out_f32)));
    }, 4) / 1e3;
    let v2_9995 = median_ns(|| {
        black_box(bcn_decode_v2::r9g9b9e5_to_rgba32f(black_box(&buf_u32), black_box(&mut out_f32)));
    }, 4) / 1e3;
    report("r9g9b9e5_to_rgba32f", r_9995, Some(v1_9995), v2_9995);

    let r_yuy2 = median_ns(|| {
        let pairs = buf_u8.len() / 4;
        let n_pairs = pairs.min(out_u8.len() / 8);
        for p in 0..n_pairs {
            let du = i32::from(buf_u8[p * 4 + 1]) - 128;
            let dv = i32::from(buf_u8[p * 4 + 3]) - 128;
            for (k, yi) in [buf_u8[p * 4], buf_u8[p * 4 + 2]].into_iter().enumerate() {
                let y298 = 298 * (i32::from(yi) - 16) + 128;
                let d = p * 8 + k * 4;
                out_u8[d] = ((y298 + 409 * dv) >> 8).clamp(0, 255) as u8;
                out_u8[d + 1] = ((y298 - 100 * du - 208 * dv) >> 8).clamp(0, 255) as u8;
                out_u8[d + 2] = ((y298 + 516 * du) >> 8).clamp(0, 255) as u8;
                out_u8[d + 3] = 255;
            }
        }
        black_box(&out_u8);
    }, 2) / 1e3;
    let v2_yuy2 = median_ns(|| {
        black_box(bcn_decode_v2::yuy2_to_rgba8(black_box(&buf_u8[..NPX * 2]), black_box(&mut out_u8)));
    }, 2) / 1e3;
    report("yuy2_to_rgba8 (512Kpx)", r_yuy2, None, v2_yuy2);

    // --- 2. BC1-BC5 & BC7 (16,384 blocks = 262,144 texels) ---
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

    println!("=== BCn decoders ({NB} blocks, median of {ROUNDS}) ===");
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
        let rn = median_ns(|| {
            for (i, d) in black_box(&mut tex).iter_mut().enumerate() {
                *d = decode_block(code, &src[i * stride..(i + 1) * stride]).unwrap();
            }
        }, 2) / 1e3;
        let v1n = median_ns(|| {
            let n = match fmt {
                BcFormat::Bc1Unorm => bcn_decode::decode_bc1_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc2Unorm => bcn_decode::decode_bc2_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc3Unorm => bcn_decode::decode_bc3_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc4Unorm | BcFormat::Bc4Snorm => bcn_decode::decode_bc4_blocks(black_box(src), black_box(&mut tex), signed),
                BcFormat::Bc5Unorm | BcFormat::Bc5Snorm => bcn_decode::decode_bc5_blocks(black_box(src), black_box(&mut tex), signed),
                _ => 0,
            };
            black_box(n);
        }, 4) / 1e3;
        let v2n = median_ns(|| {
            let n = match fmt {
                BcFormat::Bc1Unorm => bcn_decode_v2::decode_bc1_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc2Unorm => bcn_decode_v2::decode_bc2_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc3Unorm => bcn_decode_v2::decode_bc3_blocks(black_box(src), black_box(&mut tex)),
                BcFormat::Bc4Unorm | BcFormat::Bc4Snorm => bcn_decode_v2::decode_bc4_blocks(black_box(src), black_box(&mut tex), signed),
                BcFormat::Bc5Unorm | BcFormat::Bc5Snorm => bcn_decode_v2::decode_bc5_blocks(black_box(src), black_box(&mut tex), signed),
                _ => 0,
            };
            black_box(n);
        }, 4) / 1e3;
        report(name, rn, Some(v1n), v2n);
    }

    let r_bc1_u8 = median_ns(|| {
        for i in 0..NB {
            let t = decode_block(BcFormat::Bc1Unorm as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
            for j in 0..16 {
                for c in 0..4 {
                    bc_u8[i * 64 + j * 4 + c] = (t[j][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        black_box(&bc_u8);
    }, 2) / 1e3;
    let v2_bc1_u8 = median_ns(|| {
        black_box(bcn_decode_v2::decode_bc1_rgba8(black_box(&raw8), black_box(&mut bc_u8)));
    }, 4) / 1e3;
    report("bc1_rgba8", r_bc1_u8, None, v2_bc1_u8);

    let r_bc7 = median_ns(|| {
        for i in 0..NB {
            let t = decode_block(98, &raw_bc7[i * 16..i * 16 + 16]).unwrap();
            for j in 0..16 {
                for c in 0..4 {
                    bc_u8[i * 64 + j * 4 + c] = (t[j][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        black_box(&bc_u8);
    }, 1) / 1e3;
    let v1_bc7 = median_ns(|| {
        black_box(bc7_decode::decode_blocks(black_box(&raw_bc7), black_box(&mut bc_u8)));
    }, 2) / 1e3;
    let v2_bc7 = median_ns(|| {
        black_box(bcn_decode_v2::decode_bc7_blocks(black_box(&raw_bc7), black_box(&mut bc_u8)));
    }, 2) / 1e3;
    report("bc7_rgba8", r_bc7, Some(v1_bc7), v2_bc7);
}
