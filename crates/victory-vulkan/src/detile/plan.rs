//! Where the buffer path puts each mip/layer of one texture: rows in the scratch
//! buffer and the `VkBufferImageCopy` that reads them. Pure arithmetic.

use smallvec::SmallVec;

use super::DetileDispatch;

/// Every region starts at a multiple of this: a multiple of every texel block
/// size (1..16) and of 4, as `VkBufferImageCopy::bufferOffset` must be.
pub(super) const REGION_ALIGN: u64 = 16;

/// The image a texture's regions are copied into.
#[derive(Clone, Copy, Debug)]
pub(super) struct Target {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mips: u32,
    pub layers: u32,
    /// `VK_IMAGE_TYPE_3D`: `DetileDispatch::layer` carries the depth slice `z`.
    pub is_3d: bool,
    /// Texels along each side of a block (`4` for BC, `1` otherwise).
    pub block: u32,
    /// Bytes of an element: a BC block or an uncompressed texel.
    pub elem: u32,
}

/// One mip/layer (or 3D depth slice) of a texture in the scratch buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Region {
    /// From the start of the texture's scratch range.
    pub offset: u64,
    /// Bytes from one row of elements to the next, a multiple of 4.
    pub row_bytes: u32,
    /// `bufferRowLength`: the same in texels.
    pub row_texels: u32,
    /// Rows of elements the shader writes.
    pub rows: u32,
    pub mip: u32,
    pub layer: u32,
    /// `imageOffset.z` for 3D images (`0` for 1D/2D/arrays).
    pub z_offset: u32,
    /// `imageExtent` in texels.
    pub extent: (u32, u32),
    /// The dispatch's group counts. The shader writes whole 32-bit words for
    /// elements under 4 bytes, so `x` counts words there.
    pub groups: (u32, u32),
}

impl Region {
    /// Bytes the region takes.
    pub fn bytes(&self) -> u64 {
        u64::from(self.row_bytes) * u64::from(self.rows)
    }
}

/// Appends one region per dispatch to `out` and returns the bytes of scratch the
/// texture needs, or `None` when a dispatch names no subresource of the image
/// (the caller takes the storage-view path, which reports it).
pub(super) fn plan(
    t: Target,
    dispatches: &[DetileDispatch],
    out: &mut SmallVec<[Region; 16]>,
) -> Option<u64> {
    out.clear();
    let mut at = 0u64;
    for d in dispatches {
        if d.mip >= t.mips || d.width_blocks == 0 || d.height_blocks == 0 {
            return None;
        }
        let (layer, z_offset) = if t.is_3d {
            let mip_depth = (t.depth >> d.mip).max(1);
            if d.layer >= mip_depth {
                return None;
            }
            (0, d.layer)
        } else {
            if d.layer >= t.layers {
                return None;
            }
            (d.layer, 0)
        };
        let row = d.width_blocks.checked_mul(t.elem)?.checked_next_multiple_of(4)?;
        // A mip narrower than a block still holds one: the extent is the mip's
        // own size there (the only case it may not be a multiple of the block).
        let extent = (
            (t.width >> d.mip).max(1).min(d.width_blocks.checked_mul(t.block)?),
            (t.height >> d.mip).max(1).min(d.height_blocks.checked_mul(t.block)?),
        );
        let columns = if t.elem < 4 { row / 4 } else { d.width_blocks };
        let region = Region {
            offset: at.next_multiple_of(REGION_ALIGN),
            row_bytes: row,
            row_texels: (row / t.elem).checked_mul(t.block)?,
            rows: d.height_blocks,
            mip: d.mip,
            layer,
            z_offset,
            extent,
            groups: (columns.div_ceil(8), d.height_blocks.div_ceil(8)),
        };
        at = region.offset.checked_add(region.bytes())?;
        out.push(region);
    }
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detile::PUSH_BYTES;

    fn d(mip: u32, layer: u32, w: u32, h: u32) -> DetileDispatch {
        DetileDispatch { mip, layer, width_blocks: w, height_blocks: h, push_bytes: [0; PUSH_BYTES] }
    }

    fn check(t: Target, list: &[DetileDispatch]) -> (Vec<Region>, u64) {
        let mut out = SmallVec::new();
        let total = plan(t, list, &mut out).expect("plan");
        let mut end = 0;
        for r in &out {
            // `VUID-vkCmdCopyBufferToImage-*`: offset a multiple of the block
            // size and of 4, row length a multiple of the block and no shorter
            // than the extent, extent inside the mip and whole blocks unless it
            // reaches the mip's edge.
            assert_eq!(r.offset % u64::from(t.elem.max(4)), 0, "{r:?}");
            assert_eq!(r.row_bytes % 4, 0, "{r:?}");
            assert_eq!(r.row_texels % t.block, 0, "{r:?}");
            assert!(r.row_texels >= r.extent.0, "{r:?}");
            assert_eq!(u64::from(r.row_texels / t.block) * u64::from(t.elem), u64::from(r.row_bytes));
            let mip = ((t.width >> r.mip).max(1), (t.height >> r.mip).max(1));
            assert!(r.extent.0 <= mip.0 && r.extent.1 <= mip.1, "{r:?}");
            assert!(r.extent.0 % t.block == 0 || r.extent.0 == mip.0, "{r:?}");
            assert!(r.extent.1 % t.block == 0 || r.extent.1 == mip.1, "{r:?}");
            assert!(r.extent.1.div_ceil(t.block) <= r.rows, "{r:?}");
            assert!(r.offset >= end, "regions overlap");
            end = r.offset + r.bytes();
        }
        assert_eq!(total, end);
        (out.to_vec(), total)
    }

    #[test]
    fn bc_mips_below_a_block_copy_one_block_with_the_mips_own_extent() {
        let t = Target { width: 64, height: 32, depth: 1, mips: 7, layers: 1, is_3d: false, block: 4, elem: 8 };
        let list: Vec<_> = (0..7)
            .map(|m| d(m, 0, (64u32 >> m).max(1).div_ceil(4), (32u32 >> m).max(1).div_ceil(4)))
            .collect();
        let (regions, _) = check(t, &list);
        assert_eq!(regions[0].extent, (64, 32));
        assert_eq!((regions[5].extent, regions[5].row_texels, regions[5].rows), ((2, 1), 4, 1));
        assert_eq!((regions[6].extent, regions[6].row_bytes), ((1, 1), 8));
        assert_eq!(regions[0].groups, (2, 1));
    }

    #[test]
    fn narrow_elements_pad_rows_to_words_and_dispatch_per_word() {
        for elem in [1u32, 2] {
            let t = Target { width: 37, height: 5, depth: 1, mips: 6, layers: 3, is_3d: false, block: 1, elem };
            let list: Vec<_> = (0..3)
                .flat_map(|layer| {
                    (0..6).map(move |m| d(m, layer, (37u32 >> m).max(1), (5u32 >> m).max(1)))
                })
                .collect();
            let (regions, _) = check(t, &list);
            assert_eq!(regions[0].row_bytes, (37 * elem).next_multiple_of(4));
            assert_eq!(regions[0].groups.0, regions[0].row_bytes / 4 / 8 + 1);
            assert_eq!(regions.len(), 18);
        }
    }

    #[test]
    fn a_layout_wider_than_the_mip_is_clipped_and_a_narrower_one_stays_in_its_blocks() {
        let t = Target { width: 20, height: 20, depth: 1, mips: 1, layers: 1, is_3d: false, block: 4, elem: 16 };
        let (wide, _) = check(t, &[d(0, 0, 8, 8)]);
        assert_eq!((wide[0].extent, wide[0].row_texels), ((20, 20), 32));
        let (narrow, _) = check(t, &[d(0, 0, 2, 3)]);
        assert_eq!(narrow[0].extent, (8, 12));
    }

    #[test]
    fn a_dispatch_outside_the_image_is_refused() {
        let t = Target { width: 16, height: 16, depth: 1, mips: 2, layers: 2, is_3d: false, block: 1, elem: 4 };
        let mut out = SmallVec::new();
        for bad in [d(2, 0, 1, 1), d(0, 2, 1, 1), d(0, 0, 0, 1), d(0, 0, 1, 0)] {
            assert_eq!(plan(t, &[bad], &mut out), None, "{bad:?}");
        }
    }

    #[test]
    fn volume_3d_uses_z_offset_zero_layer_and_rejects_out_of_range_slices() {
        let t = Target { width: 32, height: 16, depth: 4, mips: 3, layers: 1, is_3d: true, block: 1, elem: 4 };
        let mut list = Vec::new();
        for m in 0..3u32 {
            let md = (4u32 >> m).max(1);
            for z in 0..md {
                list.push(d(m, z, (32u32 >> m).max(1), (16u32 >> m).max(1)));
            }
        }
        let (regions, _) = check(t, &list);
        assert_eq!(regions.len(), 7);
        assert_eq!((regions[0].mip, regions[0].layer, regions[0].z_offset), (0, 0, 0));
        assert_eq!((regions[3].mip, regions[3].layer, regions[3].z_offset), (0, 0, 3));
        assert_eq!((regions[4].mip, regions[4].layer, regions[4].z_offset), (1, 0, 0));
        assert_eq!((regions[5].mip, regions[5].layer, regions[5].z_offset), (1, 0, 1));
        assert_eq!((regions[6].mip, regions[6].layer, regions[6].z_offset), (2, 0, 0));
        let mut out = SmallVec::new();
        assert_eq!(plan(t, &[d(0, 4, 32, 16)], &mut out), None);
        assert_eq!(plan(t, &[d(1, 2, 16, 8)], &mut out), None);
        assert_eq!(plan(t, &[d(2, 1, 8, 4)], &mut out), None);
    }

    #[test]
    fn image_1d_and_bc_3d_plan_vuid_clean_regions() {
        let t1d = Target { width: 256, height: 1, depth: 1, mips: 5, layers: 2, is_3d: false, block: 1, elem: 4 };
        let list1d: Vec<_> = (0..2)
            .flat_map(|l| (0..5).map(move |m| d(m, l, (256u32 >> m).max(1), 1)))
            .collect();
        let (r1d, _) = check(t1d, &list1d);
        assert_eq!(r1d.len(), 10);
        assert_eq!(r1d[0].extent, (256, 1));
        assert_eq!(r1d[5].layer, 1);

        let tbc3d = Target { width: 16, height: 16, depth: 2, mips: 2, layers: 1, is_3d: true, block: 4, elem: 16 };
        let list3d = [d(0, 0, 4, 4), d(0, 1, 4, 4), d(1, 0, 2, 2)];
        let (rbc, _) = check(tbc3d, &list3d);
        assert_eq!(rbc[1].z_offset, 1);
        assert_eq!(rbc[1].layer, 0);
        assert_eq!(rbc[2].extent, (8, 8));
    }
}
