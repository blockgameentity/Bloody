//! Bit-exact parity & 3-way pinned-core benchmark tests for `victory_blood::detile_v3`
//! (AVX2 + Patch #14 `vpshufb` 256B micro-tile detiler).
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

#[test]
fn detile_v3_matches_rust_and_v2_across_all_modes_and_configs() {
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
    let mut checked = 0usize;
    for config in configs {
        for (swizzle, xor) in modes {
            for (dimension, width, height, depth) in shapes {
                for element_bytes in [1u32, 2, 4, 8, 16] {
                    if !xor && config == PipeConfig::Pipes8Packers4 {
                        continue;
                    }
                    let largest = if dimension == Dimension::Tex3d {
                        width.max(height).max(depth)
                    } else {
                        width.max(height)
                    };
                    let desc = Desc {
                        dimension,
                        width,
                        height,
                        depth,
                        mips: largest.ilog2() + 1,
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
                            let mut v3 = rust.clone();
                            layout.detile(&tiled, mip as u32, slice, &mut rust, row, plane).unwrap();
                            let ok_v3 = victory_blood::detile_v3::detile(
                                &layout, &tiled, mip as u32, slice, &mut v3, row, plane,
                            );
                            assert!(
                                ok_v3,
                                "detile_v3 refused: {} {:?} {:?} {}x{}x{} bpe={} mip={} slice={slice} tail={:?}",
                                swizzle.name(), config, dimension, width, height, depth, element_bytes, mip, m.tail
                            );
                            assert_eq!(
                                v3, rust,
                                "detile_v3 mismatch: {} {:?} {:?} {}x{}x{} bpe={} mip={} slice={slice} tail={:?}",
                                swizzle.name(), config, dimension, width, height, depth, element_bytes, mip, m.tail
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("detile_v3_checked={checked}");
    assert!(checked > 2000, "too few cases tested: {checked}");
}

#[test]
fn detile_v3_subrects_match_full_detile_across_odd_offsets() {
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
        (16, 16, 48, 32),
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
                assert!(victory_blood::detile_v3::detile_subrect(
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
    assert!(checked >= 300, "checked={checked}");
}

#[test]
fn detile_v3_bc_block_formats_noise_volumes_and_random_tiles() {
    let cases = [
        (Dimension::Tex2d, 256u32, 256u32, 1u32, 9u32, 8u32, 4u32), // BC1
        (Dimension::Tex2d, 256, 256, 1, 9, 16, 4),                // BC3/BC7
        (Dimension::Tex2d, 257, 131, 1, 9, 8, 4),                 // NPOT BC1
        (Dimension::Tex2d, 257, 131, 1, 9, 16, 4),                // NPOT BC7
        (Dimension::Tex2d, 272, 144, 1, 1, 8, 4),                 // BC1 16B tail
        (Dimension::Tex2d, 192, 192, 1, 1, 1, 1),                 // R8 16x16 odd-tile count
        (Dimension::Tex2d, 176, 176, 1, 1, 1, 1),                 // R8 11 tiles (tests 16-col tail in m1)
        (Dimension::Tex2d, 144, 144, 1, 1, 2, 1),                 // R16 9 tiles
        (Dimension::Tex2d, 136, 136, 1, 1, 4, 1),                 // RGBA8 odd tiles
        (Dimension::Tex3d, 64, 64, 64, 7, 16, 4),                 // 3D BC5
        (Dimension::Tex3d, 33, 33, 33, 1, 4, 1),                  // 3D LUT RGBA8
    ];
    let mut seed: u64 = 0x517c_c1b7_2722_0a95;
    let mut next_byte = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 24) as u8
    };
    for config in [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8] {
        for (swizzle, xor) in [
            (Swizzle::SW_256B_S, false),
            (Swizzle::SW_256B_D, false),
            (Swizzle::SW_4KB_S, false),
            (Swizzle::SW_4KB_D, false),
            (Swizzle::SW_64KB_S, false),
            (Swizzle::SW_64KB_D, false),
            (Swizzle::SW_4KB_S_X, true),
            (Swizzle::SW_4KB_D_X, true),
            (Swizzle::SW_64KB_R_X, true),
            (Swizzle::SW_64KB_Z_X, true),
            (Swizzle::SW_64KB_S_X, true),
            (Swizzle::SW_64KB_D_X, true),
        ] {
            if !xor && config == PipeConfig::Pipes8Packers4 {
                continue;
            }
            for &(dimension, width, height, depth, mips, element_bytes, block) in &cases {
                let desc = Desc { dimension, width, height, depth, mips, element_bytes, block, samples: 1, swizzle };
                let Ok(mut layout) = Layout::new(&desc) else { continue };
                if xor {
                    layout.configure_xor(config);
                }
                if !layout.addressable() {
                    continue;
                }
                let tiled: Vec<u8> = (0..layout.size as usize).map(|_| next_byte()).collect();
                for (mip, m) in layout.mips.iter().enumerate() {
                    let row = m.width as usize * element_bytes as usize;
                    let plane = row * m.height as usize;
                    let mut rust = vec![0u8; plane * m.depth as usize];
                    let mut v3 = vec![0u8; plane * m.depth as usize];
                    layout.detile(&tiled, mip as u32, 0, &mut rust, row, plane).unwrap();
                    assert!(victory_blood::detile_v3::detile(&layout, &tiled, mip as u32, 0, &mut v3, row, plane));
                    assert_eq!(
                        v3, rust,
                        "{} {:?} {:?} {}x{}x{} bpe={} mip={mip}",
                        swizzle.name(), config, dimension, width, height, depth, element_bytes
                    );
                }
            }
        }
    }
}

#[test]
fn detile_v3_refuses_short_slices_and_packs_rows() {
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
    assert!(!victory_blood::detile_v3::detile(&layout, &tiled[..1000], 0, 0, &mut out, 1024, 0));
    assert!(!victory_blood::detile_v3::detile(&layout, &tiled, 0, 0, &mut out[..5000], 1024, 0));
    assert!(!victory_blood::detile_v3::detile(&layout, &tiled, 0, 0, &mut out, 512, 0));
    assert!(victory_blood::detile_v3::detile(&layout, &tiled, 0, 0, &mut out, 1024, 0));
    assert!(out.iter().all(|&b| b == 9));
    assert!(victory_blood::detile_v3::anchor() != 0);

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
        assert!(victory_blood::detile_v3::pack_rows(&src, &mut got, rows, row_bytes, sp, dp));
        assert_eq!(got, expected);
    }
    let src = vec![1u8; 200];
    let mut dst = vec![0u8; 200];
    assert!(!victory_blood::detile_v3::pack_rows(&src, &mut dst, 4, 64, 64, 64));
}

#[test]
#[ignore = "run with taskset -c 0 cargo test -p victory-blood --release --test detile_v3_parity bench_detile_v3_three_way -- --ignored --nocapture"]
fn bench_detile_v3_three_way() {
    use std::time::{Duration, Instant};
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        let formats = [
            ("bc1", 8u32, 4u32),
            ("bc3", 16, 4),
            ("bc7", 16, 4),
            ("rgba8", 4, 1),
            ("rgba16f", 8, 1),
            ("r16", 2, 1),
            ("r8", 1, 1),
        ];
        let sizes = [2048u32, 4096];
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
        println!("\n=== 3-WAY CORE-0 BENCH: Rust vs Blood v2 (detile_v2) vs Blood v3 (detile_v3 AVX2+vpshufb) ===");
        println!(
            "{:<24} {:>10} {:>10} {:>10} {:>8} {:>8} {:>8}",
            "case", "rust us", "v2 us", "v3 us", "v3/rust", "v3/v2", "GB/s v3"
        );
        let (mut wins, mut losses, mut total) = (0usize, 0usize, 0usize);
        for (fname, eb, blk) in formats {
            for side in sizes {
                // Skip 4K rgba16f to keep bench fast & well under memory budget (128 MiB/buf).
                if fname == "rgba16f" && side == 4096 {
                    continue;
                }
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
                    assert!(victory_blood::detile_v3::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0));
                    assert_eq!(out, ref_out, "v3 mismatch {fname}_{side}_{sname}");
                    let rounds = if bytes >= 64 << 20 { 8 } else if bytes >= 16 << 20 { 16 } else if bytes >= 4 << 20 { 24 } else { 40 };
                    let mut ts = [const { Vec::<Duration>::new() }; 3];
                    for r in 0..rounds {
                        for t in 0..3 {
                            let w = (r + t) % 3;
                            let st = Instant::now();
                            match w {
                                0 => { let _ = layout.detile(&tiled, 0, 0, &mut out, pitch, 0); }
                                1 => { let _ = victory_blood::detile_v2::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0); }
                                _ => { let _ = victory_blood::detile_v3::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0); }
                            }
                            ts[w].push(st.elapsed());
                            std::hint::black_box(&out);
                        }
                    }
                    for v in &mut ts {
                        v.sort_unstable();
                    }
                    let r_ns = ts[0][rounds / 4].as_nanos() as f64;
                    let v2_ns = ts[1][rounds / 4].as_nanos() as f64;
                    let v3_ns = ts[2][rounds / 4].as_nanos() as f64;
                    total += 1;
                    let mark = if v3_ns * 1.05 < v2_ns {
                        wins += 1;
                        " *"
                    } else if v3_ns > v2_ns * 1.05 {
                        losses += 1;
                        " !"
                    } else {
                        ""
                    };
                    println!(
                        "{:<24} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x {:>8.2}{mark}",
                        format!("{fname}_{side}_{sname}"),
                        r_ns / 1000.0,
                        v2_ns / 1000.0,
                        v3_ns / 1000.0,
                        r_ns / v3_ns,
                        v2_ns / v3_ns,
                        (bytes as f64) / v3_ns,
                    );
                }
            }
        }
        println!("--- total={total} v3_wins(>5%)={wins} v3_losses(>5%)={losses}");
    });
}
