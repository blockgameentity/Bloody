//! Bit-exact parity & coverage tests for `victory_blood::detile_v2` across
//! all RDNA2 swizzle modes, both console pipe configs, element sizes 1..=16,
//! BC1/BC3/BC5/BC7/RGBA8/R8/R16, 1D/2D/3D, arrays, non-power-of-two,
//! odd mip tails, partial subrects, and short/overlapping slice refusals.
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

#[test]
fn detile_v2_matches_rust_100pct_including_swizzle_fallbacks() {
    let modes = [
        (Swizzle::LINEAR, false),
        (Swizzle::SW_256B_S, false),
        (Swizzle::SW_256B_D, false),
        (Swizzle::SW_4KB_S, false),
        (Swizzle::SW_4KB_D, false),
        (Swizzle::SW_64KB_S, false),
        (Swizzle::SW_64KB_D, false),
        (Swizzle::SW_4KB_S_X, true),
        (Swizzle::SW_4KB_D_X, true),
        (Swizzle::SW_64KB_S_X, true),
        (Swizzle::SW_64KB_D_X, true),
        (Swizzle::SW_64KB_R_X, true),
        (Swizzle::SW_64KB_Z_X, true),
        (Swizzle::SW_64KB_S_T, true),
        (Swizzle::SW_64KB_D_T, true),
    ];
    let configs = [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8];
    let shapes = [
        (Dimension::Tex1d, 77u32, 1u32, 1u32),
        (Dimension::Tex2d, 1, 1, 1),
        (Dimension::Tex2d, 3, 5, 1),
        (Dimension::Tex2d, 17, 19, 1),
        (Dimension::Tex2d, 64, 64, 1),
        (Dimension::Tex2d, 109, 71, 2),
        (Dimension::Tex2d, 300, 77, 3),
        (Dimension::Tex2d, 257, 129, 1),
        (Dimension::Tex2d, 512, 512, 1),
        (Dimension::Tex3d, 33, 21, 9),
        (Dimension::Tex3d, 37, 19, 13),
    ];
    let mut v1_miss = 0usize;
    let mut v2_ok = 0usize;
    let mut v1_miss_by_mode: std::collections::BTreeMap<&'static str, usize> = Default::default();
    let mut v1_miss_reasons: Vec<String> = Vec::new();
    for config in configs {
        for (swizzle, xor) in modes {
            for (dimension, width, height, depth) in shapes {
                for element_bytes in [1u32, 2, 4, 8, 16] {
                    if !xor && config == PipeConfig::Pipes8Packers4 {
                        continue;
                    }
                    let largest: u32 = if dimension == Dimension::Tex3d {
                        width.max(height).max(depth)
                    } else {
                        width.max(height)
                    };
                    let mips = largest.ilog2() + 1;
                    let desc = Desc {
                        dimension,
                        width,
                        height,
                        depth,
                        mips,
                        element_bytes,
                        block: 1,
                        samples: 1,
                        swizzle,
                    };
                    let Ok(mut layout) = Layout::new(&desc) else { continue };
                    if xor {
                        layout.configure_xor(config);
                    }
                    if !layout.addressable() {
                        continue;
                    }
                    let tiled: Vec<u8> = (0..layout.size as usize)
                        .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
                        .collect();
                    let slices = if dimension == Dimension::Tex3d { 1 } else { depth };
                    for (mip, m) in layout.mips.iter().enumerate() {
                        let row = m.width as usize * element_bytes as usize + 5;
                        let plane = row * m.height as usize + 7;
                        for slice in 0..slices {
                            let mut rust = vec![0xa5u8; plane * m.depth as usize];
                            let mut v2 = rust.clone();
                            layout.detile(&tiled, mip as u32, slice, &mut rust, row, plane).unwrap();
                            let ok_v1 = victory_blood::detile_swizzle::detile(
                                &layout, &tiled, mip as u32, slice, &mut v2, row, plane,
                            );
                            if !ok_v1 {
                                v1_miss += 1;
                                *v1_miss_by_mode.entry(swizzle.name()).or_default() += 1;
                                if v1_miss_reasons.len() < 12 {
                                    v1_miss_reasons.push(format!(
                                        "{} {:?} {}x{}x{} bpe={} mip={} tail={:?}",
                                        swizzle.name(),
                                        dimension,
                                        width,
                                        height,
                                        depth,
                                        element_bytes,
                                        mip,
                                        m.tail
                                    ));
                                }
                            }
                            v2.fill(0xa5);
                            let ok_v2 = victory_blood::detile_v2::detile(
                                &layout, &tiled, mip as u32, slice, &mut v2, row, plane,
                            );
                            assert!(
                                ok_v2,
                                "detile_v2 refused valid layout: {} {:?} {:?} {}x{}x{} bpe={} mip={} slice={slice} tail={:?}",
                                swizzle.name(),
                                config,
                                dimension,
                                width,
                                height,
                                depth,
                                element_bytes,
                                mip,
                                m.tail
                            );
                            assert_eq!(
                                v2, rust,
                                "detile_v2 mismatch: {} {:?} {:?} {}x{}x{} bpe={} mip={} slice={slice} tail={:?}",
                                swizzle.name(),
                                config,
                                dimension,
                                width,
                                height,
                                depth,
                                element_bytes,
                                mip,
                                m.tail
                            );
                            v2_ok += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("detile_v2_ok={v2_ok}, detile_swizzle_v1_misses={v1_miss}");
    for (mode, n) in &v1_miss_by_mode {
        eprintln!("  v1 miss mode {mode}: {n}");
    }
    for m in &v1_miss_reasons {
        eprintln!("  sample: {m}");
    }
    assert!(v2_ok > 2000, "too few cases tested: {v2_ok}");
}

#[test]
fn detile_v2_subrects_match_full_detile_across_odd_offsets() {
    let modes = [
        (Swizzle::LINEAR, false),
        (Swizzle::SW_256B_D, false),
        (Swizzle::SW_4KB_S, false),
        (Swizzle::SW_64KB_S, false),
        (Swizzle::SW_64KB_D, false),
        (Swizzle::SW_4KB_S_X, true),
        (Swizzle::SW_64KB_S_X, true),
        (Swizzle::SW_64KB_D_X, true),
        (Swizzle::SW_64KB_R_X, true),
        (Swizzle::SW_64KB_Z_X, true),
    ];
    let rects = [
        (0u32, 0u32, 13u32, 11u32),
        (1, 1, 17, 15),
        (3, 2, 19, 13),
        (4, 4, 24, 16),
        (5, 3, 29, 21),
        (16, 17, 33, 19),
    ];
    let mut checked = 0usize;
    for (swizzle, xor) in modes {
        for element_bytes in [1u32, 2, 4, 8, 16] {
            let desc = Desc {
                dimension: Dimension::Tex2d,
                width: 97,
                height: 83,
                depth: 1,
                mips: 4,
                element_bytes,
                block: 1,
                samples: 1,
                swizzle,
            };
            let Ok(mut layout) = Layout::new(&desc) else { continue };
            if xor {
                layout.configure_xor(PipeConfig::Pipes32Packers8);
            }
            if !layout.addressable() {
                continue;
            }
            let tiled: Vec<u8> = (0..layout.size as usize)
                .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                .collect();
            let full_pitch = 97 * element_bytes as usize;
            let mut full = vec![0u8; full_pitch * 83];
            layout.detile(&tiled, 0, 0, &mut full, full_pitch, 0).unwrap();
            let bpe = element_bytes as usize;
            for &(x0, y0, w, h) in &rects {
                let sub_pitch = w as usize * bpe + 3;
                let mut got = vec![0xCCu8; sub_pitch * h as usize];
                assert!(victory_blood::detile_v2::detile_subrect(
                    &layout, &tiled, 0, 0, x0, y0, w, h, &mut got, sub_pitch, 0
                ));
                for y in 0..h as usize {
                    let src_off = (y0 as usize + y) * full_pitch + x0 as usize * bpe;
                    let dst_off = y * sub_pitch;
                    assert_eq!(
                        &got[dst_off..dst_off + w as usize * bpe],
                        &full[src_off..src_off + w as usize * bpe],
                        "{} bpe={element_bytes} rect=({x0},{y0},{w},{h}) y={y}",
                        swizzle.name()
                    );
                    assert!(got[dst_off + w as usize * bpe..dst_off + sub_pitch].iter().all(|&b| b == 0xCC));
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 250, "checked={checked}");
}

#[test]
fn detile_v2_bc_block_formats_and_noise_volumes() {
    let bc_cases = [
        (Dimension::Tex2d, 256u32, 256u32, 1u32, 9u32, 8u32, 4u32), // BC1
        (Dimension::Tex2d, 256, 256, 1, 9, 16, 4),                // BC3/BC7
        (Dimension::Tex2d, 257, 131, 1, 9, 8, 4),                 // NPOT BC1
        (Dimension::Tex2d, 257, 131, 1, 9, 16, 4),                // NPOT BC7
        (Dimension::Tex3d, 64, 64, 64, 7, 16, 4),                 // 3D BC5
        (Dimension::Tex3d, 33, 33, 33, 1, 4, 1),                  // 3D LUT RGBA8
    ];
    for (swizzle, xor) in [
        (Swizzle::SW_256B_D, false),
        (Swizzle::SW_4KB_S, false),
        (Swizzle::SW_64KB_S, false),
        (Swizzle::SW_64KB_D, false),
        (Swizzle::SW_64KB_R_X, true),
        (Swizzle::SW_64KB_Z_X, true),
        (Swizzle::SW_64KB_S_X, true),
        (Swizzle::SW_64KB_D_X, true),
    ] {
        for &(dimension, width, height, depth, mips, element_bytes, block) in &bc_cases {
            let desc = Desc { dimension, width, height, depth, mips, element_bytes, block, samples: 1, swizzle };
            let Ok(mut layout) = Layout::new(&desc) else { continue };
            if xor {
                layout.configure_xor(PipeConfig::Pipes32Packers8);
            }
            if !layout.addressable() {
                continue;
            }
            let tiled: Vec<u8> = (0..layout.size as usize)
                .map(|i| ((i.wrapping_mul(131)) ^ (i >> 9)) as u8)
                .collect();
            for (mip, m) in layout.mips.iter().enumerate() {
                let row = m.width as usize * element_bytes as usize;
                let plane = row * m.height as usize;
                let mut rust = vec![0u8; plane * m.depth as usize];
                let mut v2 = vec![0u8; plane * m.depth as usize];
                layout.detile(&tiled, mip as u32, 0, &mut rust, row, plane).unwrap();
                assert!(victory_blood::detile_v2::detile(&layout, &tiled, mip as u32, 0, &mut v2, row, plane));
                assert_eq!(v2, rust, "{} {:?} {}x{}x{} bpe={} mip={mip}", swizzle.name(), dimension, width, height, depth, element_bytes);
            }
        }
    }
}

#[test]
fn detile_v2_refuses_short_and_overlapping_slices() {
    let desc = Desc {
        dimension: Dimension::Tex2d,
        width: 256,
        height: 256,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    };
    let layout = Layout::new(&desc).unwrap();
    let tiled = vec![9u8; layout.size as usize];
    let mut out = vec![0u8; 256 * 256 * 4];
    assert!(!victory_blood::detile_v2::detile(&layout, &tiled[..1000], 0, 0, &mut out, 1024, 0));
    assert!(!victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out[..5000], 1024, 0));
    assert!(!victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out, 512, 0));
    assert!(victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out, 1024, 0));
    assert!(out.iter().all(|&b| b == 9));
    assert!(victory_blood::detile_v2::anchor() != 0);
}

#[test]
fn detile_v2_pack_rows_matches_scalar_copy() {
    for &(rows, row_bytes, sp, dp) in &[
        (0usize, 128, 256, 256),
        (16, 1, 8, 4),
        (32, 63, 128, 64),
        (17, 1024, 1280, 1024),
        (5, 4096, 4096, 4096),
        (3, 9000, 9216, 9000),
    ] {
        let src_len = if rows == 0 { 0 } else { (rows - 1) * sp + row_bytes };
        let dst_len = if rows == 0 { 0 } else { (rows - 1) * dp + row_bytes };
        let src: Vec<u8> = (0..src_len).map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8).collect();
        let mut expected = vec![0xEEu8; dst_len];
        let mut got = vec![0xEEu8; dst_len];
        for r in 0..rows {
            expected[r * dp..r * dp + row_bytes].copy_from_slice(&src[r * sp..r * sp + row_bytes]);
        }
        assert!(victory_blood::detile_v2::pack_rows(&src, &mut got, rows, row_bytes, sp, dp));
        assert_eq!(got, expected);
    }
    let src = vec![1u8; 200];
    let mut dst = vec![0u8; 200];
    assert!(!victory_blood::detile_v2::pack_rows(&src, &mut dst, 4, 64, 64, 64));
}

#[test]
#[ignore = "run with --release --ignored --nocapture under taskset -c 0"]
fn bench_detile_v2_three_way() {
    use std::time::{Duration, Instant};
    // Force single-thread rayon so original Rust compares apples-to-apples on pinned core 0.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        let formats = [
            ("bc1", 8u32, 4u32),
            ("bc3", 16, 4),
            ("bc7", 16, 4),
            ("rgba8", 4, 1),
            ("r8", 1, 1),
        ];
        let sizes = [256u32, 1024, 4096];
        let swizzles = [
            ("256b_d", Swizzle::SW_256B_D, false),
            ("4kb_s", Swizzle::SW_4KB_S, false),
            ("64kb_s", Swizzle::SW_64KB_S, false),
            ("64kb_d", Swizzle::SW_64KB_D, false),
            ("4kb_sx", Swizzle::SW_4KB_S_X, true),
            ("64kb_sx", Swizzle::SW_64KB_S_X, true),
            ("64kb_dx", Swizzle::SW_64KB_D_X, true),
            ("64kb_rx", Swizzle::SW_64KB_R_X, true),
            ("64kb_zx", Swizzle::SW_64KB_Z_X, true),
        ];
        println!("\n=== 3-WAY CORE-0 BENCH: orig Rust vs Blood v1 (detile_swizzle) vs Blood v2 (detile_v2) ===");
        println!(
            "{:<22} {:>10} {:>10} {:>10} {:>8} {:>8} {:>8}",
            "case", "rust us", "v1 us", "v2 us", "v2/rust", "v2/v1", "GB/s v2"
        );
        for (fname, eb, blk) in formats {
            for side in sizes {
                // Skip redundant bc3 on 256/1024? No, keep all requested!
                for (sname, sw, xor) in swizzles {
                    let desc = Desc {
                        dimension: Dimension::Tex2d,
                        width: side,
                        height: side,
                        depth: 1,
                        mips: side.ilog2() + 1,
                        element_bytes: eb,
                        block: blk,
                        samples: 1,
                        swizzle: sw,
                    };
                    let Ok(mut layout) = Layout::new(&desc) else { continue };
                    if xor {
                        layout.configure_xor(PipeConfig::Pipes32Packers8);
                    }
                    if !layout.addressable() {
                        continue;
                    }
                    let tiled: Vec<u8> = (0..layout.size as usize)
                        .map(|i| (i ^ (i >> 9)) as u8)
                        .collect();
                    let pitch = layout.mips[0].width as usize * eb as usize;
                    let bytes = pitch * layout.mips[0].height as usize;
                    let mut out = vec![0u8; bytes];
                    let mut ref_out = vec![0u8; bytes];
                    layout.detile(&tiled, 0, 0, &mut ref_out, pitch, 0).unwrap();
                    let v1_ok = victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0);
                    if v1_ok {
                        assert_eq!(out, ref_out, "v1 mismatch {fname}_{side}_{sname}");
                    }
                    out.fill(0);
                    assert!(victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0));
                    assert_eq!(out, ref_out, "v2 mismatch {fname}_{side}_{sname}");

                    let rounds = if bytes >= 16 << 20 { 16 } else if bytes >= 4 << 20 { 32 } else if bytes >= 512 << 10 { 80 } else { 200 };
                    let mut ts = [const { Vec::<Duration>::new() }; 3];
                    for r in 0..rounds {
                        for t in 0..3 {
                            let w = (r + t) % 3;
                            let st = Instant::now();
                            match w {
                                0 => { let _ = layout.detile(&tiled, 0, 0, &mut out, pitch, 0); }
                                1 => {
                                    if v1_ok {
                                        let _ = victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0);
                                    } else {
                                        let _ = layout.detile(&tiled, 0, 0, &mut out, pitch, 0);
                                    }
                                }
                                _ => { let _ = victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0); }
                            }
                            ts[w].push(st.elapsed());
                            std::hint::black_box(&out);
                        }
                    }
                    for v in &mut ts { v.sort_unstable(); }
                    let r_ns = ts[0][rounds / 4].as_nanos() as f64;
                    let v1_ns = ts[1][rounds / 4].as_nanos() as f64;
                    let v2_ns = ts[2][rounds / 4].as_nanos() as f64;
                    let gbs = (bytes as f64) / v2_ns;
                    let mark = if v2_ns > v1_ns * 1.05 { " !" } else if v2_ns * 1.15 < v1_ns { " *" } else { "" };
                    println!(
                        "{:<22} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x {:>8.2}{mark}",
                        format!("{fname}_{side}_{sname}"),
                        r_ns / 1000.0,
                        v1_ns / 1000.0,
                        v2_ns / 1000.0,
                        r_ns / v2_ns,
                        v1_ns / v2_ns,
                        gbs,
                    );
                }
            }
        }
        // Also benchmark 3D noise volumes (hit fb_no_view=5339 -> CPU detile!).
        for (name, side, eb, blk, sw, xor) in [
            ("vol_bc5_128_4kb_s", 128u32, 16u32, 4u32, Swizzle::SW_4KB_S, false),
            ("vol_bc5_128_64kb_s", 128, 16, 4, Swizzle::SW_64KB_S, false),
            ("vol_r8_64_4kb_s", 64, 1, 1, Swizzle::SW_4KB_S, false),
            ("vol_rgba8_33_4kb_s", 33, 4, 1, Swizzle::SW_4KB_S, false),
            ("npot_rgba8_109x71_4sx", 109, 4, 1, Swizzle::SW_4KB_S_X, true),
        ] {
            let h = if name.starts_with("npot") { 71 } else { side };
            let d = if name.starts_with("npot") { 1 } else { side };
            let dim = if name.starts_with("npot") { Dimension::Tex2d } else { Dimension::Tex3d };
            let desc = Desc { dimension: dim, width: side, height: h, depth: d, mips: 1, element_bytes: eb, block: blk, samples: 1, swizzle: sw };
            let mut layout = Layout::new(&desc).unwrap();
            if xor { layout.configure_xor(PipeConfig::Pipes32Packers8); }
            let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i ^ (i >> 7)) as u8).collect();
            let m = &layout.mips[0];
            let row = m.width as usize * eb as usize;
            let dp = row * m.height as usize;
            let bytes = dp * m.depth as usize;
            let mut out = vec![0u8; bytes];
            let v1_ok = victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, row, dp);
            let rounds = if bytes >= 4 << 20 { 24 } else { 120 };
            let mut ts = [const { Vec::<Duration>::new() }; 3];
            for r in 0..rounds {
                for t in 0..3 {
                    let w = (r + t) % 3;
                    let st = Instant::now();
                    match w {
                        0 => { let _ = layout.detile(&tiled, 0, 0, &mut out, row, dp); }
                        1 => {
                            if v1_ok { let _ = victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, row, dp); }
                            else { let _ = layout.detile(&tiled, 0, 0, &mut out, row, dp); }
                        }
                        _ => { let _ = victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out, row, dp); }
                    }
                    ts[w].push(st.elapsed());
                }
            }
            for v in &mut ts { v.sort_unstable(); }
            let r_ns = ts[0][rounds / 4].as_nanos() as f64;
            let v1_ns = ts[1][rounds / 4].as_nanos() as f64;
            let v2_ns = ts[2][rounds / 4].as_nanos() as f64;
            println!(
                "{:<22} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x {:>8.2}{}",
                name, r_ns / 1000.0, v1_ns / 1000.0, v2_ns / 1000.0,
                r_ns / v2_ns, v1_ns / v2_ns, (bytes as f64) / v2_ns,
                if v1_ok { "" } else { " [v1-MISS]" }
            );
        }
    });
}
