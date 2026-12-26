//! Round trips: rows written by [`super::write`] are the rows the detiler reads back, and nothing else moved.

use super::*;
use crate::resource::ResourceDesc;

const RGBA8: u32 = 28;
const BC1: u32 = 71;
const BC7: u32 = 98;

fn noise(n: usize, seed: u32) -> Vec<u8> {
    (0..n as u32).map(|i| ((i ^ seed).wrapping_mul(2_654_435_761) >> 13) as u8).collect()
}

/// A subresource as the detiler reads it.
fn read(layout: &Layout, memory: &[u8], mip: u32, slice: u32) -> Vec<u8> {
    let m = &layout.mips[mip as usize];
    let row = m.width as usize * layout.desc.element_bytes as usize;
    let mut out = vec![0; row * m.height as usize * m.depth as usize];
    crate::target::detile::detile_into(layout, memory, mip, slice, &mut out, row, row * m.height as usize).expect("detile");
    out
}

/// Copies a box out of a pitched, noisy buffer into a noisy texture as `copy_vulkan` does; every subresource must then
/// read back as before but for the box, which must hold the buffer's texels.
fn round_trip(desc: &ResourceDesc, index: u32, at: (u32, u32, u32), size: (u32, u32, u32), corner: (u32, u32, u32)) {
    let texture = crate::resource::texture_layout(desc).expect("a layout");
    let layout = &texture.planes[0].layout;
    let (n, block) = (layout.desc.element_bytes as usize, layout.desc.block);
    let what = format!("{desc:?} sub {index} at {at:?} size {size:?} from {corner:?}");
    let foot = ((corner.0 + size.0).next_multiple_of(block), (corner.1 + size.1).next_multiple_of(block), corner.2 + size.2);
    let pitch = (foot.0.div_ceil(block) * n as u32).next_multiple_of(256);
    let source_box = [corner.0, corner.1, corner.2, corner.0 + size.0, corner.1 + size.1, corner.2 + size.2];
    let parts = (desc.console_format(), foot.0, foot.1, foot.2, pitch);
    let (r, s) = plan(layout, index, at, parts, Some(&source_box)).unwrap_or_else(|e| panic!("{what}: {e}"));

    let slice_pitch = pitch as usize * foot.1.div_ceil(block) as usize;
    let buffer = noise(slice_pitch * foot.2 as usize, 77);
    assert!(s.start + s.span() <= buffer.len() as u64, "{what}");
    let mut rows = Vec::new();
    for z in 0..s.slices {
        for y in 0..s.rows {
            let from = (s.start + z * s.slice_pitch + y * s.pitch) as usize;
            rows.extend_from_slice(&buffer[from..from + s.row_bytes as usize]);
        }
    }
    let mut memory = noise(layout.size as usize, 5);
    let before = memory.clone();
    // Only the part the mip needs is mapped when a title streams its mips.
    write(layout, &mut memory[..layout.bytes_from(r.mip) as usize], &r, &rows).unwrap_or_else(|e| panic!("{what}: {e}"));

    let is_3d = layout.desc.dimension == Dimension::Tex3d;
    for mip in 0..layout.mips.len() as u32 {
        for slice in 0..if is_3d { 1 } else { layout.slices } {
            let mut want = read(layout, &before, mip, slice);
            if (mip, if is_3d { r.z } else { slice }) == (r.mip, r.z) {
                let m = &layout.mips[mip as usize];
                let (row, plane) = (m.width as usize * n, m.width as usize * n * m.height as usize);
                for z in 0..size.2 as usize {
                    for y in 0..size.1.div_ceil(block) as usize {
                        for x in 0..size.0.div_ceil(block) as usize {
                            // From the arguments alone, not from the plan.
                            let from = (corner.2 as usize + z) * slice_pitch
                                + ((corner.1 / block) as usize + y) * pitch as usize
                                + ((corner.0 / block) as usize + x) * n;
                            let to = (at.2 as usize + z) * plane
                                + ((at.1 / block) as usize + y) * row
                                + ((at.0 / block) as usize + x) * n;
                            want[to..to + n].copy_from_slice(&buffer[from..from + n]);
                        }
                    }
                }
            }
            assert!(read(layout, &memory, mip, slice) == want, "{what}: mip {mip} slice {slice}");
        }
    }
    let moved = memory.iter().zip(&before).filter(|(a, b)| a != b).count();
    assert!(moved <= rows.len(), "{what}: {moved} bytes moved for {} copied", rows.len());
}

#[test]
fn every_mode_reads_back_what_was_copied() {
    let _serial = crate::test_serial::lock();
    // Linear, the library's pick (4KB_S), 256B_D, 64KB_S, and the XOR modes 64KB_S_X and 64KB_R_X.
    let modes = [1, 0, 0x100 | Swizzle::SW_256B_D.0, 0x100 | Swizzle::SW_64KB_S.0, 0x100 | Swizzle::SW_64KB_S_X.0, 0x100 | Swizzle::SW_64KB_R_X.0];
    for mode in modes {
        let plain = ResourceDesc::sampled(RGBA8, 200, 120).with_layout(mode);
        let chain = plain.with_mips_and_flags(6, 0).with_depth_or_array(3);
        round_trip(&plain, 0, (0, 0, 0), (200, 120, 1), (0, 0, 0));
        round_trip(&plain, 0, (37, 21, 0), (50, 33, 1), (3, 5, 0));
        // Mip 2 of layer 1 whole (50x30), part of it, and the last mip of layer 2.
        round_trip(&chain, 8, (0, 0, 0), (50, 30, 1), (0, 0, 0));
        round_trip(&chain, 8, (11, 7, 0), (20, 9, 1), (2, 1, 0));
        round_trip(&chain, 17, (0, 0, 0), (6, 3, 1), (0, 0, 0));
        for format in [BC1, BC7] {
            let bc = ResourceDesc::sampled(format, 256, 128).with_layout(mode).with_mips_and_flags(8, 0);
            round_trip(&bc, 0, (0, 0, 0), (256, 128, 1), (0, 0, 0));
            round_trip(&bc, 0, (64, 12, 0), (40, 24, 1), (8, 4, 0));
            round_trip(&bc, 2, (4, 8, 0), (32, 16, 1), (0, 4, 0));
            // 2x1 texels are one block.
            round_trip(&bc, 7, (0, 0, 0), (4, 4, 1), (0, 0, 0));
        }
    }
}

#[test]
fn a_volume_is_copied_by_depth_slices() {
    let _serial = crate::test_serial::lock();
    for mode in [1, 0x100 | Swizzle::SW_4KB_S.0, 0x100 | Swizzle::SW_64KB_S_X.0] {
        let desc = ResourceDesc::sampled(RGBA8, 33, 33).with_depth_or_array(33).with_dimension(4).with_layout(mode);
        round_trip(&desc, 0, (0, 0, 0), (33, 33, 33), (0, 0, 0));
        round_trip(&desc, 0, (4, 9, 11), (17, 8, 6), (1, 2, 3));
    }
}

/// The bug: a padded linear row, a tiled texture and a chain's mip 0 are none of them packed rows from the start.
#[test]
fn packed_rows_from_the_start_are_right_only_where_the_layout_says_so() {
    let _serial = crate::test_serial::lock();
    let packed = |desc: ResourceDesc| starts_packed(&crate::resource::texture_layout(&desc).unwrap().planes[0].layout);
    assert!(packed(ResourceDesc::sampled(61, 2048, 2048).with_layout(1)), "the glyph cache");
    assert!(!packed(ResourceDesc::sampled(RGBA8, 200, 120).with_layout(1)), "a padded row");
    assert!(!packed(ResourceDesc::sampled(RGBA8, 256, 256).with_layout(1).with_mips_and_flags(3, 0)), "mip 0 lies last");
    assert!(!packed(ResourceDesc::sampled(RGBA8, 256, 256)), "tiled");
}

#[test]
fn what_cannot_be_laid_out_is_refused_by_name() {
    let _serial = crate::test_serial::lock();
    let refused = |desc: ResourceDesc, index, at, parts, b: Option<[u32; 6]>| {
        plan(&crate::resource::texture_layout(&desc).unwrap().planes[0].layout, index, at, parts, b.as_ref()).unwrap_err()
    };
    let bc = ResourceDesc::sampled(BC7, 64, 64).with_mips_and_flags(3, 0);
    let foot = (BC7, 64, 64, 1, 256);
    assert_eq!(refused(bc, 3, (0, 0, 0), foot, None), "a destination subresource out of range");
    assert_eq!(refused(bc, 1, (0, 0, 0), foot, None), "the rectangle is outside the destination");
    assert_eq!(refused(bc, 0, (4, 0, 0), foot, None), "the rectangle is outside the destination");
    assert_eq!(refused(bc, 0, (0, 0, 1), foot, None), "the rectangle is outside the destination");
    assert_eq!(refused(bc, 0, (2, 0, 0), foot, Some([0, 0, 0, 4, 4, 1])), "a corner inside a compressed block");
    assert_eq!(refused(bc, 0, (0, 0, 0), foot, Some([0, 0, 0, 68, 4, 1])), "an empty or outside source box");
    assert_eq!(refused(bc, 0, (0, 0, 0), (BC1, 64, 64, 1, 256), None), "a footprint of another element size than the texture");
    assert_eq!(refused(bc, 0, (0, 0, 0), (BC7, 64, 64, 1, 128), None), "a row pitch shorter than a row");
    let no_pattern = ResourceDesc::sampled(RGBA8, 64, 64).with_layout(0x100 | Swizzle::SW_4KB_R_X.0);
    assert_eq!(refused(no_pattern, 0, (0, 0, 0), (RGBA8, 64, 64, 1, 256), None), "a swizzle mode with no addressing");
}
