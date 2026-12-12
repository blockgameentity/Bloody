//! The runtime's own detile paths ([`super::made::linear_mip0`],
//! [`super::detile::detile_placed_cpu`]) on textures in the pipe/bank XOR
//! modes, through [`crate::resource::texture_layout`]: byte exact against
//! `Layout::offset` (the per-element addrlib equations) and against XCL's
//! independent GFX10 tiler (golden digest).

use ash::vk;
use victory_formats::texture::{Desc, Layout, PipeConfig, Swizzle};

use crate::resource::{ResourceDesc, texture_layout};

/// Every XOR mode GFX10 addresses (`SW_4KB_R_X` has no pattern).
const XOR_MODES: [Swizzle; 8] = [
    Swizzle::SW_64KB_S_T,
    Swizzle::SW_64KB_D_T,
    Swizzle::SW_4KB_S_X,
    Swizzle::SW_4KB_D_X,
    Swizzle::SW_64KB_Z_X,
    Swizzle::SW_64KB_S_X,
    Swizzle::SW_64KB_D_X,
    Swizzle::SW_64KB_R_X,
];

/// A distinct value for each element: the bytes a level holds.
fn texel(mip: u32, slice: u32, x: u32, y: u32, n: usize) -> Vec<u8> {
    let i = u64::from(mip) << 48 | u64::from(slice) << 40 | u64::from(y) << 20 | u64::from(x);
    let a = i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
    let b = (!i).wrapping_mul(0xc2b2_ae3d_27d4_eb4f).to_le_bytes();
    a.iter().chain(b.iter()).copied().take(n).collect()
}

/// Title memory for `layout` in `tiled` (zeroed first) with each element
/// written where `Layout::offset` puts it (not through the walk under test).
fn tile_by_offset(layout: &Layout, slices: u32, tiled: &mut [u8]) {
    let n = layout.desc.element_bytes as usize;
    tiled.fill(0);
    for (mip, m) in layout.mips.iter().enumerate() {
        for s in 0..slices {
            for y in 0..m.height {
                for x in 0..m.width {
                    let at = layout.offset(mip as u32, x, y, s).unwrap() as usize;
                    tiled[at..at + n].copy_from_slice(&texel(mip as u32, s, x, y, n));
                }
            }
        }
    }
}

fn rows(layout: &Layout, mip: u32, slice: u32) -> Vec<u8> {
    let n = layout.desc.element_bytes as usize;
    let m = &layout.mips[mip as usize];
    (0..m.height)
        .flat_map(|y| (0..m.width).flat_map(move |x| texel(mip, slice, x, y, n)))
        .collect()
}

#[test]
fn texture_layout_addresses_every_xor_mode_as_the_xg_computer_does() {
    let _serial = crate::test_serial::lock();
    // (DXGI format, element bytes): R8G8B8A8, R16G16B16A16_FLOAT, R32_FLOAT,
    // R16_FLOAT, BC7 (16-byte blocks), BC1 (8-byte blocks).
    for (format, bytes, block) in [(28, 4, 1), (10, 8, 1), (41, 4, 1), (54, 2, 1), (98, 16, 4), (71, 8, 4)] {
        for mode in XOR_MODES {
            if mode == Swizzle::SW_64KB_Z_X && block != 1 {
                continue; // GFX10 refuses Z-order for block compression
            }
            let desc = ResourceDesc::sampled(format, 300, 172)
                .with_mips_and_flags(9, 0)
                .with_layout(0x100 | mode.0);
            let t = texture_layout(&desc).expect("layout");
            let l = &t.planes[0].layout;
            assert!(l.addressable(), "{mode:?} fmt {format}");
            assert!(l.detile_params(0, 0).is_none(), "the card's separable tables cannot walk {mode:?}");
            // `xg` (victory-hle) configures its computer's layouts with the
            // same console pipes: the title's own tiling.
            let mut xg = Layout::new(&Desc {
                dimension: victory_formats::texture::Dimension::Tex2d,
                width: 300,
                height: 172,
                depth: 1,
                mips: 9,
                element_bytes: bytes,
                block,
                samples: 1,
                swizzle: mode,
            })
            .unwrap();
            xg.configure_xor(PipeConfig::Pipes32Packers8);
            assert_eq!(l.size, xg.size);
            for (mip, m) in l.mips.iter().enumerate() {
                for (x, y) in [(0, 0), (m.width - 1, 0), (0, m.height - 1), (m.width / 2, m.height / 3)] {
                    assert_eq!(l.offset(mip as u32, x, y, 0), xg.offset(mip as u32, x, y, 0));
                }
            }
        }
    }
}

#[test]
fn linear_mip0_detiles_the_ocean_height_map_like_xcl_tiles_it() {
    let _serial = crate::test_serial::lock();
    // 256x256 R32_FLOAT in SW_64KB_R_X (the title's ocean height map), each
    // texel its own index. XCL 85e3826's GFX10 tiler gives this FNV-1a digest
    // of the tiled bytes on Series X (32 pipes, 8 packers).
    let desc = ResourceDesc::sampled(41, 256, 256).with_layout(0x100 | Swizzle::SW_64KB_R_X.0);
    let t = texture_layout(&desc).unwrap();
    let l = &t.planes[0].layout;
    let mut tiled = vec![0u8; l.size as usize];
    for y in 0..256u32 {
        for x in 0..256u32 {
            let at = l.offset(0, x, y, 0).unwrap() as usize;
            tiled[at..at + 4].copy_from_slice(&(y * 256 + x).to_le_bytes());
        }
    }
    let digest = tiled.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    assert_eq!(digest, 0x4952_7ce7_01b6_e325);
    let linear = super::made::linear_mip0(tiled.as_ptr(), &desc, 256 * 256 * 4).expect("detiled");
    for (i, w) in linear.chunks_exact(4).enumerate() {
        assert_eq!(u32::from_le_bytes(w.try_into().unwrap()), i as u32);
    }
}

#[test]
fn placed_cpu_detile_is_byte_exact_for_every_level_of_xor_textures() {
    let _serial = crate::test_serial::lock();
    // (DXGI, Vulkan format, w, h, mips, slices, mode)
    let cases = [
        (98, vk::Format::BC7_UNORM_BLOCK, 256, 256, 7, 1, Swizzle::SW_64KB_S_X),
        (28, vk::Format::R8G8B8A8_UNORM, 200, 120, 6, 2, Swizzle::SW_64KB_D_X),
        (10, vk::Format::R16G16B16A16_SFLOAT, 96, 64, 5, 1, Swizzle::SW_4KB_S_X),
        (41, vk::Format::R32_SFLOAT, 128, 128, 4, 3, Swizzle::SW_64KB_R_X),
        (71, vk::Format::BC1_RGB_UNORM_BLOCK, 512, 256, 8, 1, Swizzle::SW_64KB_S_T),
    ];
    // One arena for every case, made before the first readability question:
    // the runtime reads `/proc/self/maps` through a short-lived snapshot, and
    // memory mapped after it is not in it (a test artefact, not a title's).
    let mut arena = vec![0u8; 1 << 20];
    for (dxgi, vkf, w, h, mips, slices, mode) in cases {
        let desc = ResourceDesc::sampled(dxgi, w, h)
            .with_mips_and_flags(mips, 0)
            .with_depth_or_array(slices)
            .with_layout(0x100 | mode.0);
        let t = texture_layout(&desc).unwrap();
        let l = &t.planes[0].layout;
        let tiled = &mut arena[..l.size as usize];
        tile_by_offset(l, u32::from(slices), tiled);
        let mut d = victory_vulkan::image::Description::sampled_2d(vkf, w as u32, h);
        d.mips = u32::from(mips);
        d.layers = u32::from(slices);
        let m0 = &l.mips[0];
        let needed = u64::from(m0.width * m0.height) * u64::from(l.desc.element_bytes);
        let out = super::detile::detile_placed_cpu(tiled.as_ptr() as u64, &desc, d, needed, 0, 0);
        let mip0 = out.mip0.expect("mip 0").expect("mip 0 detiled");
        assert_eq!(mip0, rows(l, 0, 0), "{mode:?} fmt {dxgi} mip 0");
        assert_eq!(out.rest.len(), usize::from(mips) * usize::from(slices) - 1);
        for ((mip, slice), got) in &out.rest {
            assert_eq!(*got, rows(l, *mip, *slice), "{mode:?} fmt {dxgi} mip {mip} slice {slice}");
        }
    }
    assert!(super::tex_modes::counts().contains(&("texture.detile_failed".into(), 0)));
}

/// A real title image through the runtime's detile: `XOR_DEMO_DIR` holds
/// `splash.rgba` (the title's 1920x1080 `xbs_splash.png` as raw RGBA). It is
/// tiled in `SW_64KB_R_X` for Series X by the per-element equations, then
/// read back as the runtime reads title memory. Writes `before.rgba` (the
/// tiled bytes as linear rows: what a XOR texture was uploaded as) and
/// `after.rgba` (the detile), and asserts `after` is the image.
#[test]
#[ignore = "needs XOR_DEMO_DIR with splash.rgba"]
fn xor_demo_title_splash_through_the_runtime_detile() {
    let _serial = crate::test_serial::lock();
    let dir = std::path::PathBuf::from(std::env::var("XOR_DEMO_DIR").expect("XOR_DEMO_DIR"));
    let image = std::fs::read(dir.join("splash.rgba")).unwrap();
    let (w, h) = (1920u32, 1080u32);
    assert_eq!(image.len(), (w * h * 4) as usize);
    let desc = ResourceDesc::sampled(28, u64::from(w), h).with_layout(0x100 | Swizzle::SW_64KB_R_X.0);
    let t = texture_layout(&desc).unwrap();
    let l = &t.planes[0].layout;
    let mut tiled = vec![0u8; l.size as usize];
    for y in 0..h {
        for x in 0..w {
            let at = l.offset(0, x, y, 0).unwrap() as usize;
            let from = ((y * w + x) * 4) as usize;
            tiled[at..at + 4].copy_from_slice(&image[from..from + 4]);
        }
    }
    std::fs::write(dir.join("before.rgba"), &tiled[..image.len()]).unwrap();
    let after = super::made::linear_mip0(tiled.as_ptr(), &desc, image.len() as u64).expect("detiled");
    std::fs::write(dir.join("after.rgba"), &after).unwrap();
    assert!(after == image, "the detile is the image, byte for byte");
}
