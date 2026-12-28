//! Bit-exact parity tests for `victory_blood::detile_swizzle` (detile, XOR swizzle, and pack_rows).
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

#[test]
fn detile_swizzle_matches_rust_across_all_modes_sizes_and_mips() {
    let modes = [
        (Swizzle::LINEAR, false),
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
    ];
    let mut checked = [0usize; 3];
    for (swizzle, xor) in modes {
        for (dimension, width, height, depth) in [
            (Dimension::Tex2d, 64, 64, 1),
            (Dimension::Tex2d, 300, 77, 3),
            (Dimension::Tex2d, 512, 512, 1),
            (Dimension::Tex3d, 37, 21, 9),
        ] {
            for element_bytes in [1u32, 2, 4, 8, 16] {
                let largest: u32 = if dimension == Dimension::Tex3d { width.max(depth) } else { width };
                let mips = largest.ilog2() + 1;
                let desc = Desc { dimension, width, height, depth, mips, element_bytes, block: 1, samples: 1, swizzle };
                let Ok(mut layout) = Layout::new(&desc) else { continue };
                if xor {
                    layout.configure_xor(PipeConfig::Pipes32Packers8);
                }
                if !layout.addressable() {
                    continue;
                }
                let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
                let slices = if dimension == Dimension::Tex3d { 1 } else { depth };
                for (mip, m) in layout.mips.iter().enumerate() {
                    let row = m.width as usize * element_bytes as usize + 3;
                    let plane = row * m.height as usize + 5;
                    for slice in 0..slices {
                        let mut rust = vec![0xa5u8; plane * m.depth as usize];
                        let mut blood = rust.clone();
                        layout.detile(&tiled, mip as u32, slice, &mut rust, row, plane).unwrap();
                        if victory_blood::detile_swizzle::detile(&layout, &tiled, mip as u32, slice, &mut blood, row, plane) {
                            assert_eq!(blood, rust, "{swizzle:?} {dimension:?} {width}x{height} bpe={element_bytes} mip={mip} slice={slice}");
                            checked[layout.walk_input(mip as u32, slice).unwrap().0.kind as usize] += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked.iter().all(|&n| n > 100), "expected full coverage, got {checked:?}");
}

#[test]
fn detile_swizzle_refuses_short_and_overlapping_slices() {
    let desc = Desc { dimension: Dimension::Tex2d, width: 256, height: 256, depth: 1, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S };
    let layout = Layout::new(&desc).unwrap();
    let tiled = vec![7u8; layout.size as usize];
    let mut out = vec![0u8; 256 * 256 * 4];
    assert!(!victory_blood::detile_swizzle::detile(&layout, &tiled[..1000], 0, 0, &mut out, 1024, 0));
    assert!(!victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out[..5000], 1024, 0));
    assert!(!victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, 512, 0));
    assert!(victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, 1024, 0));
    assert!(out.iter().all(|&b| b == 7));
}

#[test]
fn pack_rows_matches_row_by_row_copy_and_preserves_padding() {
    for &(rows, row_bytes, src_pitch, dst_pitch) in &[
        (0usize, 128, 256, 256),
        (16, 1, 8, 4),
        (32, 63, 128, 64),
        (64, 256, 512, 256),
        (17, 1024, 1280, 1024),
        (13, 1536, 1792, 2048),
        (8, 2048, 2304, 2048),
        (5, 4096, 4096, 4096),
        (3, 9000, 9216, 9000),
    ] {
        let src_len = if rows == 0 { 0 } else { (rows - 1) * src_pitch + row_bytes };
        let dst_len = if rows == 0 { 0 } else { (rows - 1) * dst_pitch + row_bytes };
        let src: Vec<u8> = (0..src_len).map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8).collect();
        let mut expected = vec![0xEEu8; dst_len];
        let mut got = vec![0xEEu8; dst_len];
        for r in 0..rows {
            expected[r * dst_pitch..r * dst_pitch + row_bytes].copy_from_slice(&src[r * src_pitch..r * src_pitch + row_bytes]);
        }
        assert!(victory_blood::detile_swizzle::pack_rows(&src, &mut got, rows, row_bytes, src_pitch, dst_pitch));
        assert_eq!(got, expected, "rows={rows} row_bytes={row_bytes} sp={src_pitch} dp={dst_pitch}");
    }
    // Short buffers refused cleanly.
    let src = vec![1u8; 200];
    let mut dst = vec![0u8; 200];
    assert!(!victory_blood::detile_swizzle::pack_rows(&src, &mut dst, 4, 64, 64, 64));
}
