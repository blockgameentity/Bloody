//! `copy_placed::plan`: the compressor's copies as `vkCmdCopyImage` regions.

use super::*;

/// Raw `VkFormat`s (the gpu crate has no `ash`).
const RGBA32_UINT: i32 = 107;
const RGBA16_UINT: i32 = 95;
const RGBA8_UNORM: i32 = 37;
const BC1: i32 = 133;
const BC7: i32 = 145;

fn side(format: i32, width: u32, height: u32, mips: u32) -> CopySide {
    CopySide { key: 0x1000, image: 0x10, format, width, height, mips, layers: 1, mip_shift: 0 }
}

fn sub(mip: u32, width: u32, height: u32) -> Sub {
    Sub { mip, layer: 0, width, height }
}

#[test]
fn a_bc7_mip_from_its_scratch_texture_is_one_whole_region() {
    // 2048x2048 BC7, 12 mips <- 512x512 RGBA32_UINT, 10 mips: mip 2 is 128x128 blocks.
    let from = side(RGBA32_UINT, 512, 512, 10);
    let to = side(BC7, 2048, 2048, 12);
    let r = plan(&from, &to, sub(2, 128, 128), sub(2, 512, 512), [0, 0, 128, 128], (0, 0)).unwrap();
    assert_eq!((r.from_sub, r.to_sub), ((2, 0), (2, 0)));
    assert_eq!((r.from_offset, r.to_offset, r.extent), ((0, 0), (0, 0), (128, 128)));
    // The last scratch mip (1x1) is the BC7 mip of 4x4 texels; 2x2 and 1x1 mips are one block too.
    let r = plan(&from, &to, sub(9, 1, 1), sub(9, 4, 4), [0, 0, 1, 1], (0, 0)).unwrap();
    assert_eq!(r.extent, (1, 1));
    let r = plan(&from, &to, sub(9, 1, 1), sub(10, 2, 2), [0, 0, 1, 1], (0, 0)).unwrap();
    assert_eq!(r.to_sub, (10, 0));
}

#[test]
fn a_rectangle_lands_inside_the_atlas_at_its_offset() {
    // 330x330 RGBA16_UINT blocks into a 5808x5808 BC1 atlas at texel (1320, 2640).
    let from = side(RGBA16_UINT, 330, 330, 1);
    let to = side(BC1, 5808, 5808, 1);
    let r = plan(&from, &to, sub(0, 330, 330), sub(0, 5808, 5808), [0, 0, 330, 330], (1320, 2640)).unwrap();
    assert_eq!((r.to_offset, r.extent), ((1320, 2640), (330, 330)));
    // The last cell of the row ends on the atlas edge: 5808 = 4488 + 330 * 4.
    assert!(plan(&from, &to, sub(0, 330, 330), sub(0, 5808, 5808), [0, 0, 330, 330], (4488, 0)).is_ok());
    // One block further is outside.
    let past = plan(&from, &to, sub(0, 330, 330), sub(0, 5808, 5808), [0, 0, 330, 330], (4492, 0));
    assert_eq!(past, Err("the rectangle is outside the destination mip"));
    // A destination offset inside a block is not a copy D3D12 or Vulkan can make.
    let off = plan(&from, &to, sub(0, 330, 330), sub(0, 5808, 5808), [0, 0, 330, 330], (2, 0));
    assert_eq!(off, Err("a destination offset off the destination's block grid"));
}

#[test]
fn a_part_of_the_source_is_copied_from_its_offset() {
    let from = side(RGBA16_UINT, 512, 512, 1);
    let to = side(BC1, 1024, 1024, 1);
    let r = plan(&from, &to, sub(0, 512, 512), sub(0, 1024, 1024), [64, 32, 128, 96], (256, 512)).unwrap();
    assert_eq!((r.from_offset, r.to_offset, r.extent), ((64, 32), (256, 512), (64, 64)));
}

#[test]
fn block_compressed_to_uncompressed_counts_the_source_blocks() {
    // A BC1 mip read back as RGBA16 texels: 64x64 texels are 16x16 blocks.
    let from = side(BC1, 64, 64, 1);
    let to = side(RGBA16_UINT, 16, 16, 1);
    let r = plan(&from, &to, sub(0, 64, 64), sub(0, 16, 16), [0, 0, 64, 64], (0, 0)).unwrap();
    assert_eq!(r.extent, (64, 64));
    let skew = plan(&from, &to, sub(0, 64, 64), sub(0, 16, 16), [2, 0, 64, 64], (0, 0));
    assert_eq!(skew, Err("a source box off the source's block grid"));
    // A partial block only at the edge of a BC mip: 6x6 texels are 2x2 blocks.
    let from = side(BC1, 6, 6, 1);
    let to = side(RGBA16_UINT, 2, 2, 1);
    assert!(plan(&from, &to, sub(0, 6, 6), sub(0, 2, 2), [0, 0, 6, 6], (0, 0)).is_ok());
}

#[test]
fn mismatched_images_and_formats_are_refused() {
    let to = side(BC7, 2048, 2048, 12);
    // RGBA16 (8 bytes) cannot fill BC7 blocks (16 bytes).
    let small = side(RGBA16_UINT, 512, 512, 10);
    let e = plan(&small, &to, sub(0, 512, 512), sub(0, 2048, 2048), [0, 0, 512, 512], (0, 0));
    assert_eq!(e, Err("formats of different texel-block sizes"));
    let e = plan(&side(RGBA8_UNORM, 512, 512, 1), &to, sub(0, 512, 512), sub(0, 2048, 2048), [0, 0, 512, 512], (0, 0));
    assert_eq!(e, Err("formats of different texel-block sizes"));
    // An image under the source's address that is another texture's (256x256, not 512x512).
    let other = side(RGBA32_UINT, 256, 256, 9);
    let e = plan(&other, &to, sub(0, 512, 512), sub(0, 2048, 2048), [0, 0, 512, 512], (0, 0));
    assert_eq!(e, Err("the source image is not the shape of the source"));
    // A destination image that starts two mips later (a streamed texture) holds no mip 1.
    let from = side(RGBA32_UINT, 512, 512, 10);
    let streamed = CopySide { width: 512, height: 512, mips: 10, mip_shift: 2, ..to };
    let e = plan(&from, &streamed, sub(1, 256, 256), sub(1, 1024, 1024), [0, 0, 256, 256], (0, 0));
    assert_eq!(e, Err("the destination image is not the shape of the destination"));
    // ... but its mip 2 is the image's level 0.
    let r = plan(&from, &streamed, sub(2, 128, 128), sub(2, 512, 512), [0, 0, 128, 128], (0, 0)).unwrap();
    assert_eq!(r.to_sub, (0, 0));
    // A layer the image does not have.
    let e = plan(&from, &to, Sub { layer: 1, ..sub(0, 512, 512) }, sub(0, 2048, 2048), [0, 0, 512, 512], (0, 0));
    assert_eq!(e, Err("the source image is not the shape of the source"));
}

#[test]
fn dst_rect_pairs_bc1_bc3_bc7_mip_dimensions_and_clamps_tail_mips() {
    const BC3: i32 = 138;
    // BC1 256x256 (8 B/block) <- RGBA16_UINT 64x64: mip 0, mip 1, and 1x1 tail mip 8.
    assert_eq!(dst_rect(RGBA16_UINT, BC1, [0, 0, 64, 64], (0, 0), (256, 256)), (0, 0, 256, 256));
    assert_eq!(dst_rect(RGBA16_UINT, BC1, [0, 0, 32, 32], (0, 0), (128, 128)), (0, 0, 128, 128));
    assert_eq!(dst_rect(RGBA16_UINT, BC1, [0, 0, 1, 1], (0, 0), (1, 1)), (0, 0, 1, 1));

    // BC3 1024x1024 (16 B/block) <- RGBA32_UINT 256x256: mip 0 and mip 1 full-mip rects.
    assert_eq!(dst_rect(RGBA32_UINT, BC3, [0, 0, 256, 256], (0, 0), (1024, 1024)), (0, 0, 1024, 1024));
    assert_eq!(dst_rect(RGBA32_UINT, BC3, [0, 0, 128, 128], (0, 0), (512, 512)), (0, 0, 512, 512));

    // BC7 2048x2048 streamed (mip_shift=2, image level 0 is 512x512): plan maps console mip 2 -> to_sub 0.
    let from = side(RGBA32_UINT, 512, 512, 10);
    let streamed = CopySide { width: 512, height: 512, mips: 10, mip_shift: 2, ..side(BC7, 2048, 2048, 12) };
    let r = plan(&from, &streamed, sub(2, 128, 128), sub(2, 512, 512), [0, 0, 128, 128], (0, 0)).unwrap();
    assert_eq!(r.to_sub, (0, 0));
    assert_eq!(dst_rect(RGBA32_UINT, BC7, [0, 0, 128, 128], (0, 0), (512, 512)), (0, 0, 512, 512));

    // Atlas sub-rectangle preserves offset and clamps at edge.
    assert_eq!(dst_rect(RGBA16_UINT, BC1, [0, 0, 330, 330], (1320, 2640), (5808, 5808)), (1320, 2640, 1320, 1320));
    assert_eq!(dst_rect(RGBA16_UINT, BC1, [0, 0, 1, 1], (5804, 5804), (5806, 5806)), (5804, 5804, 2, 2));
}
