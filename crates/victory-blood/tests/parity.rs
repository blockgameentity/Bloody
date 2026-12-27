//! The Blood kernel writes the bytes the Rust one writes.
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

#[test]
fn every_mode_mip_and_slice_matches_rust() {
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
    let mut in_rust = 0;
    let mut raw = 0;
    let mut fast = 0;
    for (swizzle, xor) in modes {
        for (dimension, width, height, depth) in
            [(Dimension::Tex2d, 300, 77, 3), (Dimension::Tex2d, 512, 512, 1), (Dimension::Tex3d, 37, 21, 9)]
        {
            for element_bytes in [1, 2, 4, 8, 16] {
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
                let tiled: Vec<u8> =
                    (0..layout.size as usize).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
                let slices = if dimension == Dimension::Tex3d { 1 } else { depth };
                for (mip, m) in layout.mips.iter().enumerate() {
                    let row = m.width as usize * element_bytes as usize + 3;
                    let plane = row * m.height as usize + 5;
                    for slice in 0..slices {
                        let mut rust = vec![0xa5; plane * m.depth as usize];
                        let mut blood = rust.clone();
                        layout.detile(&tiled, mip as u32, slice, &mut rust, row, plane).unwrap();
                        assert!(victory_blood::detile(&layout, &tiled, mip as u32, slice, &mut blood, row, plane));
                        let mut tuned = vec![0xa5; plane * m.depth as usize];
                        assert!(victory_blood::detile_tuned(&layout, &tiled, mip as u32, slice, &mut tuned, row, plane));
                        assert!(rust == tuned, "tuned blood {swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                        tuned.fill(0xa5);
                        if victory_blood::tuned::detile(&layout, &tiled, mip as u32, slice, &mut tuned, row, plane) {
                            assert!(rust == tuned, "tuned rust {swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                            in_rust += 1;
                        }
                        tuned.fill(0xa5);
                        let raw_ok = victory_blood::raw::detile(&layout, &tiled, mip as u32, slice, &mut tuned, row, plane);
                        if raw_ok {
                            assert!(rust == tuned, "raw rust {swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                            tuned.fill(0xa5);
                            assert!(victory_blood::detile_raw(&layout, &tiled, mip as u32, slice, &mut tuned, row, plane));
                            assert!(rust == tuned, "raw blood {swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                            raw += 1;
                        }
                        tuned.fill(0xa5);
                        let fast_ok = victory_blood::detile_fast(&layout, &tiled, mip as u32, slice, &mut tuned, row, plane);
                        if raw_ok {
                            assert!(fast_ok, "fast blood missed raw-supported {swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                        }
                        if fast_ok {
                            assert!(rust == tuned, "fast blood {swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                            fast += 1;
                        }
                        assert!(rust == blood, "{swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                        checked[layout.walk_input(mip as u32, slice).unwrap().0.kind as usize] += 1;
                    }
                }
            }
        }
    }
    println!("linear, pattern, xor subresources: {checked:?}, tuned Rust {in_rust}");
    println!("raw {raw}, fast {fast}");
    assert!(raw > 100);
    assert!(fast > 500, "fast={fast}");
    assert!(in_rust > 500 && checked.iter().all(|&n| n > 100), "{checked:?}");
}

#[test]
fn a_short_slice_is_refused_not_read_past() {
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
    let tiled = vec![1; layout.size as usize];
    let mut out = vec![0; 256 * 256 * 4];
    assert!(!victory_blood::detile(&layout, &tiled[..1000], 0, 0, &mut out, 1024, 0));
    assert!(!victory_blood::detile(&layout, &tiled, 0, 0, &mut out[..5000], 1024, 0));
    assert!(!victory_blood::detile_fast(&layout, &tiled[..1000], 0, 0, &mut out, 1024, 0));
    assert!(!victory_blood::detile_fast(&layout, &tiled, 0, 0, &mut out[..5000], 1024, 0));
    // The library still works after a trap.
    assert!(victory_blood::detile(&layout, &tiled, 0, 0, &mut out, 1024, 0));
    assert!(out.iter().all(|&b| b == 1));
    out.fill(0);
    assert!(victory_blood::detile_fast(&layout, &tiled, 0, 0, &mut out, 1024, 0));
    assert!(out.iter().all(|&b| b == 1));
}
