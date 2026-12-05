//! Where each mip of an image goes in a buffer: `GetCopyableFootprints`.
//!
//! D3D12 answers this with one call — given a description, it hands back the
//! offset, the row pitch and the slice pitch of every mip and layer, and a
//! title sizes its staging buffer from that. Vulkan has no such call: the
//! layout of a mipmapped image in a buffer is the *caller's* choice, so the
//! arithmetic is here, stated once, instead of per call site.
//!
//! Two rules decide it and both are easy to get wrong:
//!
//! - **The row pitch.** A block-compressed mip is measured in 4x4 blocks, so
//!   its row pitch is `ceil(width / 4) * bytes_per_block` — a 1280x720 `BC1`
//!   mip is 320 blocks of 8 bytes, 2560 bytes per row, not 1280*8.
//! - **The alignment.** `VkPhysicalDeviceLimits::optimalBufferCopyOffsetAlignment`
//!   is what a copy's buffer offset must be a multiple of; 4 is the spec's
//!   floor and is what this uses, so a caller with a stricter adapter can
//!   round up further without the offsets being wrong.
//!
//! The total is what a staging buffer has to be, and it is the number
//! `GetCopyableFootprints` would have returned.

use ash::vk;

/// The layout of one mip and layer in a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    /// Where the mip starts in the buffer.
    pub offset: u64,
    /// Bytes per row of blocks, as Vulkan wants it stated.
    pub row_length: u32,
    /// Block rows in the image, as Vulkan wants it stated.
    pub image_height: u32,
    /// Bytes the mip occupies, including any padding to the alignment.
    pub size: u64,
    /// The extent of this mip, after halving.
    pub extent: vk::Extent2D,
}

/// Every mip of a `width` x `height` image of `format`, top level first.
///
/// `mips` is clamped to what the size allows, so asking for one more mip
/// than a 4x4 image can have states 3 mips rather than an extent of zero
/// (which Vulkan refuses).
pub fn footprints(format: vk::Format, width: u32, height: u32, mips: u32) -> Vec<Footprint> {
    let Some((block_x, block_y, bytes_per_block)) = block_size(format) else {
        return Vec::new();
    };
    // The most mips a non-zero extent can have: log2 of the larger side, +1.
    let allowed = 32 - width.max(height).max(1).leading_zeros();
    let mips = mips.clamp(1, allowed);
    let mut out = Vec::with_capacity(mips as usize);
    let mut offset = 0u64;
    for level in 0..mips {
        let extent = vk::Extent2D {
            width: (width >> level).max(1),
            height: (height >> level).max(1),
        };
        let blocks_x = extent.width.div_ceil(block_x);
        let blocks_y = extent.height.div_ceil(block_y);
        let row_bytes = blocks_x as u64 * bytes_per_block;
        let size = row_bytes * blocks_y as u64;
        out.push(Footprint {
            offset,
            // Vulkan states the row length in blocks for a compressed
            // format, which is the block count itself.
            row_length: blocks_x,
            image_height: blocks_y,
            size,
            extent,
        });
        // The next mip starts on the alignment, which is what makes an
        // offset usable in `VkBufferImageCopy`.
        offset = align(offset + size, ALIGNMENT);
    }
    out
}

/// The bytes a staging buffer needs for every mip of this image.
pub fn total(format: vk::Format, width: u32, height: u32, mips: u32) -> u64 {
    footprints(format, width, height, mips)
        .last()
        .map(|last| last.offset + last.size)
        .unwrap_or(0)
}

/// The buffer offset a copy may name: `optimalBufferCopyOffsetAlignment`'s
/// floor, which every adapter accepts.
pub const ALIGNMENT: u64 = 4;

/// Round `value` up to the next multiple of `alignment`.
fn align(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    value.div_ceil(alignment) * alignment
}

/// The block geometry of `format`: how many texels a block covers and how
/// many bytes it is.
///
/// `None` for a format this backend has no size for, so an unknown format is
/// an error rather than a guess about how much memory to reserve.
pub fn block_size(format: vk::Format) -> Option<(u32, u32, u64)> {
    Some(match format {
        vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => (4, 4, 8),
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => (4, 4, 16),
        vk::Format::R8_UNORM
        | vk::Format::R8_SRGB
        | vk::Format::R8_UINT
        | vk::Format::R8_SNORM
        | vk::Format::R8_SINT
        | vk::Format::A8_UNORM => (1, 1, 1),
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SRGB
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SNORM
        | vk::Format::R16_SINT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A4R4G4B4_UNORM_PACK16 => (1, 1, 2),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32 => (1, 1, 4),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => (1, 1, 8),
        vk::Format::R32G32B32_SFLOAT | vk::Format::R32G32B32_UINT | vk::Format::R32G32B32_SINT => {
            (1, 1, 12)
        }
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => (1, 1, 16),
        vk::Format::D16_UNORM => (1, 1, 2),
        vk::Format::D32_SFLOAT => (1, 1, 4),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The top mip of an uncompressed image is width * height * texel, and
    /// each following mip is a quarter of the one before.
    #[test]
    fn a_mip_chain_shrinks_by_a_quarter_and_starts_at_zero() {
        let chain = footprints(vk::Format::R8G8B8A8_UNORM, 4, 4, 3);
        assert_eq!(chain.len(), 3, "a 4x4 image has three mips");
        assert_eq!(chain[0].offset, 0);
        assert_eq!(chain[0].size, 4 * 4 * 4);
        assert_eq!(
            chain[1].extent,
            vk::Extent2D {
                width: 2,
                height: 2
            }
        );
        assert_eq!(chain[1].size, 2 * 2 * 4);
        assert_eq!(
            chain[2].extent,
            vk::Extent2D {
                width: 1,
                height: 1
            }
        );
        assert_eq!(chain[2].size, 4);
        // Every offset is a multiple of the alignment a copy may name.
        for mip in &chain {
            assert_eq!(mip.offset % ALIGNMENT, 0, "{mip:?}");
        }
        assert_eq!(
            total(vk::Format::R8G8B8A8_UNORM, 4, 4, 3),
            chain[2].offset + 4
        );
    }

    /// A compressed mip is measured in blocks, so its row length is the block
    /// count — the same number, stated the way Vulkan wants it.
    #[test]
    fn a_compressed_mip_states_its_row_length_in_blocks() {
        let chain = footprints(vk::Format::BC1_RGBA_UNORM_BLOCK, 1280, 720, 1);
        assert_eq!(chain[0].row_length, 320);
        assert_eq!(chain[0].image_height, 180);
        assert_eq!(chain[0].size, 320 * 180 * 8);
    }

    /// Asking for more mips than the size allows states what exists rather
    /// than a zero-sized extent, which `vkCreateImage` refuses.
    #[test]
    fn too_many_mips_is_clamped_to_what_the_size_allows() {
        let chain = footprints(vk::Format::R8G8B8A8_UNORM, 4, 4, 12);
        assert_eq!(chain.len(), 3);
        assert!(chain.iter().all(|mip| mip.extent.width >= 1));
        // A 1x1 image has exactly one mip, whatever was asked for.
        assert_eq!(footprints(vk::Format::R8G8B8A8_UNORM, 1, 1, 8).len(), 1);
    }

    /// A format with no known size is not guessed at.
    #[test]
    fn an_unknown_format_has_no_footprints() {
        assert!(footprints(vk::Format::UNDEFINED, 16, 16, 4).is_empty());
        assert_eq!(total(vk::Format::UNDEFINED, 16, 16, 4), 0);
        assert_eq!(block_size(vk::Format::UNDEFINED), None);
        assert_eq!(block_size(vk::Format::BC7_UNORM_BLOCK), Some((4, 4, 16)));
    }
}
