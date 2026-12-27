//! `tile_fast` writes the bytes `Layout::tile` writes, and refuses what it refuses.
use victory_blood::tile_fast;
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

const MODES: [(Swizzle, bool); 12] = [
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

#[test]
fn every_mode_mip_and_slice_matches_rust() {
    let (mut all, mut fast) = ([0usize; 3], [0usize; 3]);
    for (swizzle, xor) in MODES {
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
                let slices = if dimension == Dimension::Tex3d { 1 } else { depth };
                // The whole texture is compared each time, so a write outside the subresource shows.
                let mut rust = vec![0xa5u8; layout.size as usize];
                let mut blood = rust.clone();
                for (mip, m) in layout.mips.iter().enumerate() {
                    let mip = mip as u32;
                    let bytes = m.width as usize * element_bytes as usize;
                    let row = bytes + 3;
                    let plane = row * m.height as usize + 5;
                    // Exactly the bytes needed: a read past the last row is refused.
                    let len = plane * (m.depth as usize - 1) + row * (m.height as usize - 1) + bytes;
                    for slice in 0..slices {
                        let salt = 1 + mip as usize * 7 + slice as usize;
                        let linear: Vec<u8> = (0..len).map(|i| ((i + salt).wrapping_mul(2654435761) >> 7) as u8).collect();
                        let name = format!("{swizzle:?} {dimension:?} bpe {element_bytes} mip {mip} slice {slice}");
                        layout.tile(&mut rust, mip, slice, &linear, row, plane).unwrap();
                        let before = blood.clone();
                        let kind = layout.walk_input(mip, slice).unwrap().0.kind as usize;
                        all[kind] += 1;
                        if tile_fast(&layout, &mut blood, mip, slice, &linear, row, plane) {
                            fast[kind] += 1;
                        } else {
                            assert!(blood == before, "an unsupported layout was partly written: {name}");
                            layout.tile(&mut blood, mip, slice, &linear, row, plane).unwrap();
                        }
                        assert!(rust == blood, "{name}");
                        let short = &linear[..len - 1];
                        assert!(!tile_fast(&layout, &mut blood, mip, slice, short, row, plane), "short linear {name}");
                        let end = blood.len() - 1;
                        assert!(!tile_fast(&layout, &mut blood[..end], mip, slice, &linear, row, plane), "short tiled {name}");
                        assert!(rust == blood, "a refused call wrote: {name}");
                    }
                }
            }
        }
    }
    println!("linear, pattern, xor subresources: {all:?}, by tile_fast {fast:?}");
    assert_eq!(all.iter().sum::<usize>(), 2490);
    assert!(all[0] == fast[0] && fast.iter().sum::<usize>() > 1500, "{fast:?} of {all:?}");
}

#[test]
fn bad_pitches_are_refused_as_rust_does() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_S] {
        let desc = Desc { dimension: Dimension::Tex3d, width: 64, height: 64, depth: 4, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle };
        let layout = Layout::new(&desc).unwrap();
        let mut tiled = vec![7u8; layout.size as usize];
        let linear = vec![1u8; 64 * 64 * 4 * 4];
        for (row, plane) in [(255, 16384), (256, 16383), (0, 0), (usize::MAX, 16384), (256, usize::MAX), (1 << 63, 1 << 63)] {
            assert!(layout.tile(&mut tiled, 0, 0, &linear, row, plane).is_err());
            assert!(!tile_fast(&layout, &mut tiled, 0, 0, &linear, row, plane), "{row} {plane}");
        }
        assert!(!tile_fast(&layout, &mut tiled, 1, 0, &linear, 256, 16384));
        assert!(!tile_fast(&layout, &mut tiled, 0, 1, &linear, 256, 16384));
        assert!(tiled.iter().all(|&b| b == 7));
        assert!(tile_fast(&layout, &mut tiled, 0, 0, &linear, 256, 16384));
        assert_eq!(tiled.iter().filter(|&&b| b == 1).count(), linear.len());
    }
}
