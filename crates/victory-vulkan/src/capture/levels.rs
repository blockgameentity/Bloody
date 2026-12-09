//! The levels an image's contents are kept as: every mip, array layer and
//! aspect of a 1D, 2D or 3D image as the raw bytes of its format, tightly
//! packed, in one fixed order that capture and replay both derive from the
//! image's description alone.

use ash::vk;

use crate::image::Description;

/// Staging offsets are padded to this.
pub const ALIGN: u64 = 64;

/// One level of an image: mip, array layer, aspect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub mip: u32,
    pub layer: u32,
    /// A single aspect (`COLOR`, `DEPTH` or `STENCIL`).
    pub aspect: vk::ImageAspectFlags,
    /// Where the level starts in a staging buffer (a multiple of [`ALIGN`]).
    pub offset: u64,
    /// Texels of the level.
    pub extent: (u32, u32, u32),
    /// Tightly packed bytes of the level.
    pub bytes: u64,
}

/// Bytes per texel of the depth or stencil aspect of a depth format, as
/// `vkCmdCopyImageToBuffer` writes it (a 24-bit depth is a 32-bit word).
pub fn aspect_texel_bytes(format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<u64> {
    use vk::Format as F;
    if aspect == vk::ImageAspectFlags::STENCIL {
        return matches!(format, F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT | F::S8_UINT).then_some(1);
    }
    match format {
        F::D16_UNORM | F::D16_UNORM_S8_UINT => Some(2),
        F::D32_SFLOAT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => Some(4),
        _ => None,
    }
}

/// The single aspects an image of `format` has, in storage order.
pub fn aspects_of(format: vk::Format) -> Vec<vk::ImageAspectFlags> {
    let both = crate::format::aspect(format);
    let mut out = Vec::new();
    for a in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
        if both.contains(a) {
            out.push(a);
        }
    }
    if format == vk::Format::S8_UINT {
        out = vec![vk::ImageAspectFlags::STENCIL];
    }
    out
}

/// The levels of an image made as `d`, mip-major then layer then aspect, and
/// the staging bytes they take; `None` when a level has no known size.
pub fn levels_of(d: &Description) -> Option<(Vec<Level>, u64)> {
    let (mut at, mut out) = (0u64, Vec::new());
    let (depth, layers) = if d.image_type == vk::ImageType::TYPE_3D { (d.depth.max(1), 1) } else { (1, d.layers.max(1)) };
    let height = if d.image_type == vk::ImageType::TYPE_1D { 1 } else { d.height.max(1) };
    for mip in 0..d.mips.max(1) {
        let extent = ((d.width >> mip).max(1), (height >> mip).max(1), (depth >> mip).max(1));
        for layer in 0..layers {
            for aspect in aspects_of(d.format) {
                let bytes = if aspect == vk::ImageAspectFlags::COLOR {
                    crate::upload::byte_size_3d(d.format, extent.0, extent.1, extent.2)?
                } else {
                    u64::from(extent.0) * u64::from(extent.1) * u64::from(extent.2) * aspect_texel_bytes(d.format, aspect)?
                };
                out.push(Level { mip, layer, aspect, offset: at, extent, bytes });
                at += bytes.div_ceil(ALIGN) * ALIGN;
            }
        }
    }
    Some((out, at))
}

/// The bytes all levels hold, tightly packed back to back.
pub fn packed_bytes(levels: &[Level]) -> u64 {
    levels.iter().map(|l| l.bytes).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(image_type: vk::ImageType, format: vk::Format, w: u32, h: u32, depth: u32, mips: u32, layers: u32) -> Description {
        Description {
            image_type,
            format,
            width: w,
            height: h,
            depth,
            mips,
            layers,
            usage: vk::ImageUsageFlags::SAMPLED,
            prefers_dedicated: false,
            block_view_compatible: false,
            mutable_format: false,
        }
    }

    #[test]
    fn a_3d_image_has_depth_slices_per_level_and_one_layer() {
        let (l, total) = levels_of(&d(vk::ImageType::TYPE_3D, vk::Format::R8G8B8A8_UNORM, 8, 8, 4, 3, 9)).unwrap();
        assert_eq!(l.len(), 3);
        assert_eq!((l[0].extent, l[0].bytes), ((8, 8, 4), 8 * 8 * 4 * 4));
        assert_eq!((l[1].extent, l[1].bytes), ((4, 4, 2), 4 * 4 * 2 * 4));
        assert_eq!((l[2].extent, l[2].bytes), ((2, 2, 1), 2 * 2 * 4));
        assert!(l.iter().all(|x| x.offset % ALIGN == 0) && total % ALIGN == 0);
    }

    #[test]
    fn a_1d_image_is_one_row() {
        let (l, _) = levels_of(&d(vk::ImageType::TYPE_1D, vk::Format::R32_SFLOAT, 16, 5, 1, 2, 2)).unwrap();
        assert_eq!(l.len(), 4);
        assert_eq!((l[0].extent, l[0].bytes), ((16, 1, 1), 64));
        assert_eq!((l[2].mip, l[2].layer, l[2].extent), (1, 0, (8, 1, 1)));
    }

    #[test]
    fn a_depth_stencil_image_keeps_both_aspects_apart() {
        let (l, _) = levels_of(&d(vk::ImageType::TYPE_2D, vk::Format::D24_UNORM_S8_UINT, 4, 4, 1, 1, 1)).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].aspect, l[0].bytes), (vk::ImageAspectFlags::DEPTH, 64));
        assert_eq!((l[1].aspect, l[1].bytes, l[1].offset), (vk::ImageAspectFlags::STENCIL, 16, 64));
        let (l, _) = levels_of(&d(vk::ImageType::TYPE_2D, vk::Format::D16_UNORM, 4, 4, 1, 1, 1)).unwrap();
        assert_eq!((l.len(), l[0].bytes), (1, 32));
        assert_eq!(packed_bytes(&l), 32);
    }

    #[test]
    fn a_colour_image_matches_the_old_layout() {
        let (l, total) = levels_of(&d(vk::ImageType::TYPE_2D, vk::Format::BC7_UNORM_BLOCK, 16, 16, 1, 3, 1)).unwrap();
        assert_eq!(l.iter().map(|x| x.bytes).collect::<Vec<_>>(), [256, 64, 16]);
        assert_eq!(total, 256 + 64 + 64);
    }
}
