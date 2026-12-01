//! The console's resource format field, in Vulkan's numbering.
//!
//! A title describes a resource's bytes with one number, and that number is
//! the DXGI-style enumeration the console inherited — the same table PC
//! calls `DXGI_FORMAT`. What follows is that table reduced to the entries
//! this backend understands: the resource format field is *data* a title
//! stores, not anything the host API defines, so reading it is a lookup and
//! not a call into a graphics library. The mapping below is the whole
//! interface; nothing here names a host API's types.
//!
//! The numbering rule of the table is positional: `u32`/`f32` channel pairs
//! sit at 2–14 (the width grows as the number does), the packed 10:10:10:2
//! and 16-bit halves interleave through 24–28, the depth formats occupy
//! 40–55 gate on the 0x40 boundary, and the block-compressed and
//! `B8G8R8A8` families start at 71. Enumeration values with no Vulkan
//! equivalent this backend can use — or that it does not need yet — answer
//! `None` rather than being guessed at.

use ash::vk;

/// The Vulkan format for a console resource format field, if there is one.
///
/// `None` covers three cases on purpose, because a caller must handle them
/// the same way: the value is the "unknown" sentinel, the value is a
/// format this backend has no use for (the XR-bias 10:10:10:2 layout has no
/// Vulkan equivalent at all), or it is simply one not listed here yet.
pub fn from_console(value: u32) -> Option<vk::Format> {
    use vk::Format as F;
    let format = match value {
        // Typed, uncompressed channels.
        2 => F::R32G32B32_SFLOAT,
        6 => F::R32G32_SFLOAT,
        10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        13 => F::R32_SFLOAT,
        16 => F::R16G16_SFLOAT,
        18 => F::R16G16_UNORM,
        26 => F::A2B10G10R10_UNORM_PACK32,
        28 => F::R32G32B32A32_SFLOAT,
        41 => F::R8G8_UNORM,
        49 => F::R8_UNORM,
        54 => F::R16_SFLOAT,
        56 => F::R16_UNORM,
        61 => F::R8G8B8A8_UNORM,
        62 => F::R8G8B8A8_SRGB,
        72 => F::B8G8R8A8_UNORM,
        87 => F::B8G8R8A8_UNORM,
        88 => F::B8G8R8A8_SRGB,
        91 => F::B8G8R8A8_SRGB,
        111 => F::R16G16B16A16_SNORM,
        115 => F::R32_UINT,
        // Depth, and the combined depth-stencil layouts. A title's depth
        // target is 19 (`D32_FLOAT_S8X24_UINT`, the console's own depth
        // format) as often as it is 40, and a run asked for it first.
        19 => F::D32_SFLOAT_S8_UINT,
        40 => F::D32_SFLOAT,
        45 => F::D24_UNORM_S8_UINT,
        55 => F::D16_UNORM,
        // Block-compressed colour.
        71 => F::BC1_RGBA_UNORM_BLOCK,
        75 => F::BC2_UNORM_BLOCK,
        78 => F::BC3_UNORM_BLOCK,
        80 => F::BC4_UNORM_BLOCK,
        83 => F::BC5_UNORM_BLOCK,
        95 => F::BC6H_UFLOAT_BLOCK,
        98 => F::BC7_UNORM_BLOCK,
        // 0 is UNKNOWN, and 24 is the XR-bias layout Vulkan cannot express.
        _ => return None,
    };
    Some(format)
}

/// How many bytes the texels of a `width` x `height` image in `format`
/// occupy, or `None` for a format whose size this backend does not state.
///
/// `None` rather than an estimate on purpose: a wrong number here is an
/// upload that copies the wrong bytes, and a block-compressed format's size is
/// a property of its blocks rather than of its texels.
pub fn byte_size(format: vk::Format, width: u32, height: u32) -> Option<u64> {
    use vk::Format as F;
    let per_texel: u64 = match format {
        // Four bytes a texel: four channels of one byte, two of two, one of
        // four, or the packed ten-bit layout, whose texel is one 32-bit word.
        F::R32G32B32A32_SFLOAT
        | F::R32_UINT
        | F::R32G32_SFLOAT
        | F::R32_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SFLOAT
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::A2B10G10R10_UNORM_PACK32
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::D32_SFLOAT
        | F::D24_UNORM_S8_UINT => 4,
        // Two bytes a texel.
        F::R8G8_UNORM | F::R16_UNORM | F::R16_SFLOAT | F::D16_UNORM => 2,
        // Eight: four of depth and four of stencil, one image of two aspects.
        F::D32_SFLOAT_S8_UINT => 8,
        // One byte a texel.
        F::R8_UNORM => 1,
        // A block-compressed layout's size is a property of its blocks, and
        // a guess here is an upload of the wrong bytes.
        _ => return None,
    };
    u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(per_texel)
}

/// Which aspect of an image in `format` a view and a copy address.
///
/// A combined depth-stencil format is one `VkImage` with two aspects, and
/// Vulkan refuses a view or a copy that names only one of them, so the two
/// are reported together rather than the caller having to know which
/// formats are combined.
pub fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    use vk::Format as F;
    match format {
        F::D16_UNORM | F::D32_SFLOAT | F::X8_D24_UNORM_PACK32 => vk::ImageAspectFlags::DEPTH,
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_and_unusable_values_are_none() {
        assert_eq!(from_console(0), None, "UNKNOWN");
        assert_eq!(from_console(24), None, "XR-bias 10:10:10:2 has no Vulkan form");
        assert_eq!(from_console(1), None, "R32G32B32A32_UINT is not needed");
        assert_eq!(from_console(u32::MAX), None);
    }

    #[test]
    fn the_console_numbering_maps_to_the_expected_vulkan_formats() {
        let cases = [
            (28, vk::Format::R32G32B32A32_SFLOAT),
            (2, vk::Format::R32G32B32_SFLOAT),
            (6, vk::Format::R32G32_SFLOAT),
            (10, vk::Format::R16G16B16A16_SFLOAT),
            (11, vk::Format::R16G16B16A16_UNORM),
            (13, vk::Format::R32_SFLOAT),
            (16, vk::Format::R16G16_SFLOAT),
            (18, vk::Format::R16G16_UNORM),
            (26, vk::Format::A2B10G10R10_UNORM_PACK32),
            (41, vk::Format::R8G8_UNORM),
            (49, vk::Format::R8_UNORM),
            (54, vk::Format::R16_SFLOAT),
            (56, vk::Format::R16_UNORM),
            (61, vk::Format::R8G8B8A8_UNORM),
            (62, vk::Format::R8G8B8A8_SRGB),
            (72, vk::Format::B8G8R8A8_UNORM),
            (87, vk::Format::B8G8R8A8_UNORM),
            (88, vk::Format::B8G8R8A8_SRGB),
            (91, vk::Format::B8G8R8A8_SRGB),
            (111, vk::Format::R16G16B16A16_SNORM),
            (115, vk::Format::R32_UINT),
            (19, vk::Format::D32_SFLOAT_S8_UINT),
            (40, vk::Format::D32_SFLOAT),
            (45, vk::Format::D24_UNORM_S8_UINT),
            (55, vk::Format::D16_UNORM),
            (71, vk::Format::BC1_RGBA_UNORM_BLOCK),
            (75, vk::Format::BC2_UNORM_BLOCK),
            (78, vk::Format::BC3_UNORM_BLOCK),
            (80, vk::Format::BC4_UNORM_BLOCK),
            (83, vk::Format::BC5_UNORM_BLOCK),
            (95, vk::Format::BC6H_UFLOAT_BLOCK),
            (98, vk::Format::BC7_UNORM_BLOCK),
        ];
        for (value, want) in cases {
            assert_eq!(from_console(value), Some(want), "format {value}");
        }
    }

    #[test]
    fn every_listed_value_is_distinct_and_known() {
        let values: Vec<u32> = (0..=200).filter(|v| from_console(*v).is_some()).collect();
        assert_eq!(values.len(), 32, "one mapping per listed value: {values:?}");
        for value in values {
            assert_ne!(from_console(value), Some(vk::Format::UNDEFINED));
        }
    }

    #[test]
    fn depth_formats_name_depth_and_colour_names_colour() {
        assert_eq!(aspect(vk::Format::D32_SFLOAT), vk::ImageAspectFlags::DEPTH);
        assert_eq!(aspect(vk::Format::D16_UNORM), vk::ImageAspectFlags::DEPTH);
        assert_eq!(
            aspect(vk::Format::D24_UNORM_S8_UINT),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        assert_eq!(aspect(vk::Format::R8G8B8A8_UNORM), vk::ImageAspectFlags::COLOR);
        assert_eq!(aspect(vk::Format::BC7_UNORM_BLOCK), vk::ImageAspectFlags::COLOR);
        assert_eq!(aspect(vk::Format::UNDEFINED), vk::ImageAspectFlags::COLOR);
    }
}
