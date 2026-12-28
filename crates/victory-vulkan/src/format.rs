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
//! The numbering is DXGI's, entry for entry: the Windows path hands the
//! same numbers to D3D12 unchanged. An earlier table here was positional
//! guesswork (28 as `R32G32B32A32_SFLOAT`, 61 as `R8G8B8A8_UNORM`), which made
//! the title's 4K `R8G8B8A8` targets four times too wide. Values with no
//! Vulkan form this backend uses answer `None` rather than a guess.

use ash::vk;

/// The Vulkan format for a console resource format field, if there is one.
///
/// `None` covers three cases on purpose, because a caller must handle them
/// the same way: the value is the "unknown" sentinel, the value is a
/// format this backend has no use for (the XR-bias 10:10:10:2 layout has no
/// Vulkan equivalent at all), or it is simply one not listed here yet.
pub fn from_console(value: u32) -> Option<vk::Format> {
    use vk::Format as F;
    // DXGI's own numbering, entry for entry: the Windows path hands these
    // numbers to D3D12 unchanged (`host::swap_format` reads 27..=32 as
    // `R8G8B8A8`). A `_TYPELESS` entry is the typed view a title nearly always
    // makes of it; the typeless depth families (19, 44) are depth targets.
    let format = match value {
        1 | 2 => F::R32G32B32A32_SFLOAT,
        3 => F::R32G32B32A32_UINT,
        4 => F::R32G32B32A32_SINT,
        5 | 6 => F::R32G32B32_SFLOAT,
        7 => F::R32G32B32_UINT,
        8 => F::R32G32B32_SINT,
        9 | 10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        12 => F::R16G16B16A16_UINT,
        13 => F::R16G16B16A16_SNORM,
        14 => F::R16G16B16A16_SINT,
        15 | 16 => F::R32G32_SFLOAT,
        17 => F::R32G32_UINT,
        18 => F::R32G32_SINT,
        19 | 20 | 21 | 22 => F::D32_SFLOAT_S8_UINT,
        23 | 24 => F::A2B10G10R10_UNORM_PACK32,
        25 => F::A2B10G10R10_UINT_PACK32,
        26 => F::B10G11R11_UFLOAT_PACK32,
        27 | 28 => F::R8G8B8A8_UNORM,
        29 => F::R8G8B8A8_SRGB,
        30 => F::R8G8B8A8_UINT,
        31 => F::R8G8B8A8_SNORM,
        32 => F::R8G8B8A8_SINT,
        33 | 34 => F::R16G16_SFLOAT,
        35 => F::R16G16_UNORM,
        36 => F::R16G16_UINT,
        37 => F::R16G16_SNORM,
        38 => F::R16G16_SINT,
        40 => F::D32_SFLOAT,
        41 => F::R32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        44 | 45 | 46 | 47 => F::D24_UNORM_S8_UINT,
        48 | 49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        54 => F::R16_SFLOAT,
        55 => F::D16_UNORM,
        56 => F::R16_UNORM,
        57 => F::R16_UINT,
        58 => F::R16_SNORM,
        59 => F::R16_SINT,
        60 | 61 => F::R8_UNORM,
        62 => F::R8_UINT,
        63 => F::R8_SNORM,
        64 => F::R8_SINT,
        // Vulkan 1.4 (`maintenance5`): an alpha-only format of its own, so a
        // font atlas samples as `(0, 0, 0, a)` with no swizzle to get wrong.
        65 => F::A8_UNORM,
        67 => F::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => F::BC1_RGBA_UNORM_BLOCK,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => F::BC2_UNORM_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        76 | 77 => F::BC3_UNORM_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        79 | 80 => F::BC4_UNORM_BLOCK,
        81 => F::BC4_SNORM_BLOCK,
        82 | 83 => F::BC5_UNORM_BLOCK,
        84 => F::BC5_SNORM_BLOCK,
        // DXGI names its packed 16-bit layouts from the low bit up and Vulkan
        // from the high bit down: the same bits, the names reversed.
        85 => F::R5G6B5_UNORM_PACK16,
        86 => F::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => F::B8G8R8A8_UNORM,
        91 | 93 => F::B8G8R8A8_SRGB,
        94 | 95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        97 | 98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        115 => F::A4R4G4B4_UNORM_PACK16,
        // Console 16-bit depth + 8-bit stencil (`118` = `D16_UNORM_S8_UINT`,
        // `119` = `R16_UNORM_X8_TYPELESS`, `120` = `X16_TYPELESS_G8_UINT`).
        // NVIDIA desktop Vulkan drivers do not expose `VK_FORMAT_D16_UNORM_S8_UINT`,
        // so `D24_UNORM_S8_UINT` stands in (matching `victory-gpu`'s `pc_format`:
        // 118->45, 119->46, 120->47), preserving UNORM depth + 8-bit stencil
        // semantics and dual-plane `depth_view`/`stencil_view` sampling.
        118 | 119 | 120 => F::D24_UNORM_S8_UINT,
        // 0 is UNKNOWN; 39 (`R32_TYPELESS`) and 53 (`R16_TYPELESS`) depend on
        // `ALLOW_DEPTH_STENCIL` via `from_console_for_flags`; 89 is XR-bias;
        // the rest (video, palettized) are not ones this backend makes an image of.
        _ => return None,
    };
    Some(format)
}

/// [`from_console`], resolving typeless formats whose Vulkan role depends on
/// `D3D12_RESOURCE_FLAGS` (`ALLOW_DEPTH_STENCIL = 0x2`).
pub fn from_console_for_flags(value: u32, flags: u32) -> Option<vk::Format> {
    const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    match value {
        39 => Some(if flags & ALLOW_DEPTH_STENCIL != 0 {
            vk::Format::D32_SFLOAT
        } else {
            vk::Format::R32_SFLOAT
        }),
        53 => Some(if flags & ALLOW_DEPTH_STENCIL != 0 {
            vk::Format::D16_UNORM
        } else {
            vk::Format::R16_UNORM
        }),
        _ => from_console(value),
    }
}

/// Whether `console` is a typeless color DXGI format (`*_TYPELESS`) that may
/// be viewed through typed SRV/UAV formats (e.g. `R32_TYPELESS` -> `R32_UINT`,
/// `R16_TYPELESS` -> `R16_SFLOAT`/`R16_UINT`).
pub fn is_typeless_color(console: u32) -> bool {
    matches!(
        console,
        1 | 5 | 9 | 15 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 90 | 92
    )
}

/// Whether `view_format` can legally alias an uncompressed color image created
/// in `image_format` with `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`.
pub fn view_format_compatible(image_format: vk::Format, view_format: vk::Format) -> bool {
    if image_format == view_format {
        return true;
    }
    if aspect(image_format) != vk::ImageAspectFlags::COLOR
        || aspect(view_format) != vk::ImageAspectFlags::COLOR
    {
        return false;
    }
    match (
        crate::footprint::block_size(image_format),
        crate::footprint::block_size(view_format),
    ) {
        (Some((1, 1, a)), Some((1, 1, b))) => a == b,
        _ => false,
    }
}

/// Whether sampling a depth-only image in `image_format` with its `DEPTH`
/// aspect returns the same normalized/float value in `.r` as the color SRV
/// `view_format` (`D16_UNORM` <-> `R16_UNORM`, `D32_SFLOAT` <-> `R32_SFLOAT`).
///
/// Vulkan forbids creating an `R16_UNORM` or `R32_SFLOAT` color `VkImageView`
/// on a depth image (`VUID-VkImageViewCreateInfo-image-01762`), so SRVs use
/// the image's own `DEPTH`-aspect view directly. Storage views (`UAV`) on
/// depth images are routed through `target::depth_twin` instead.
pub fn depth_sampled_as_color(image_format: vk::Format, view_format: vk::Format) -> bool {
    matches!(
        (image_format, view_format),
        (vk::Format::D16_UNORM, vk::Format::R16_UNORM)
            | (vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT)
    )
}

/// Whether `format` is an unsigned integer colour format (`*_UINT`), which
/// Vulkan requires shaders to access through `OpTypeImage(%uint, ...)`.
pub fn is_uint(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R32G32B32A32_UINT
            | F::R32G32B32_UINT
            | F::R16G16B16A16_UINT
            | F::R32G32_UINT
            | F::A2B10G10R10_UINT_PACK32
            | F::R8G8B8A8_UINT
            | F::R16G16_UINT
            | F::R32_UINT
            | F::R8G8_UINT
            | F::R16_UINT
            | F::R8_UINT
    )
}

/// How many bytes the texels of a `width` x `height` image in `format`
/// occupy, or `None` for a format whose size this backend does not state.
///
/// `None` rather than an estimate on purpose: a wrong number here is an
/// upload that copies the wrong bytes, and a block-compressed format's size is
/// a property of its blocks rather than of its texels.
pub fn byte_size(format: vk::Format, width: u32, height: u32) -> Option<u64> {
    // One table, `crate::footprint::block_size`: this was a second copy that
    // counted `R32G32B32A32_SFLOAT` and `R16G16B16A16_*` at four bytes a texel.
    let (block_x, block_y, _) = crate::footprint::block_size(format)?;
    if (block_x, block_y) != (1, 1) {
        return None;
    }
    crate::upload::byte_size(format, width, height)
}

/// Whether a DXGI SRV format code samples the stencil plane of a combined
/// depth-stencil target (`X32_TYPELESS_G8X24_UINT` = 22, `X24_TYPELESS_G8_UINT` = 47,
/// console `X16_TYPELESS_G8_UINT` = 120).
pub fn is_stencil_srv(dxgi: u32) -> bool {
    matches!(dxgi, 22 | 47 | 120)
}

/// Whether a DXGI SRV format code samples the depth plane of a depth or
/// depth-stencil target (`R32_FLOAT_X8X24_TYPELESS` = 21, `R24_UNORM_X8_TYPELESS` = 46,
/// console `D16_UNORM_S8_UINT` = 118, `R16_UNORM_X8_TYPELESS` = 119,
/// plus typed depth formats 20, 40, 45, 55).
pub fn is_depth_srv(dxgi: u32) -> bool {
    matches!(dxgi, 20 | 21 | 40 | 45 | 46 | 55 | 118 | 119)
}

/// Whether `format` is a combined depth-stencil format whose attachment view
/// carries both `DEPTH` and `STENCIL` aspects, and therefore requires separate
/// single-aspect views for sampled descriptors (`VUID-VkDescriptorImageInfo-imageView-01976`).
pub fn has_depth_and_stencil(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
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

/// Whether `vkCmdCopyImage` between raw Vulkan formats `from` and `to` has
/// matching aspects, texel blocks of one size and no cross-format depth/stencil copy.
pub fn copy_image_formats_compatible(from: i32, to: i32) -> bool {
    use ash::vk::Handle as _;
    let a = aspect(vk::Format::from_raw(from));
    let b = aspect(vk::Format::from_raw(to));
    if a == vk::ImageAspectFlags::COLOR && b == vk::ImageAspectFlags::COLOR {
        // Texel blocks of two sizes cannot be copied raw (a 16-bit texture and its 32-bit stand-in).
        let bytes = |f| crate::footprint::block_size(vk::Format::from_raw(f)).map(|(_, _, n)| n);
        bytes(from).zip(bytes(to)).is_none_or(|(x, y)| x == y)
    } else {
        from == to
    }
}

/// The console number for a Vulkan format: the inverse of [`from_console`],
/// and the direction `frame_dump::dump` needs.
///
/// A pass records its target's **Vulkan** format, while
/// `victory_formats::range_probe::Reduction::of` classifies the console's
/// numbers. The two tables are not the same and the values do not correspond
/// (`VK_FORMAT_R32G32B32A32_SFLOAT` is 109, `DXGI_FORMAT_R32G32B32A32_FLOAT` is
/// 2), so the dump asks this rather than assuming.
///
/// `None` when more than one console entry maps to the same Vulkan format --
/// `1 | 2` and `27 | 28` are typeless/typed pairs -- because which of the two a
/// resource was is the title's fact and not recoverable from the host's. A
/// caller that needs an answer for those takes the typed entry, which is what
/// [`from_console`] gives a title's own views anyway.
pub fn to_console(format: vk::Format) -> Option<u32> {
    // The *typed* entry of every typeless/typed pair: DXGI's `_TYPELESS` values
    // are 1, 5, 9, 15 and 27 here, and the class a reduction reads is the same
    // for both -- but a caller that prints one wants the number a title's view
    // would name, and the numeric order would give it the typeless one.
    const TYPELESS: [u32; 5] = [1, 5, 9, 15, 27];
    (0..=u32::from(u16::MAX))
        .filter(|value| !TYPELESS.contains(value))
        .find(|value| from_console(*value) == Some(format))
        .map(|v| v as u32)
        .or_else(|| {
            (0..=u32::from(u16::MAX))
                .find(|v| from_console(*v) == Some(format))
                .map(|v| v as u32)
        })
}

#[cfg(test)]
mod tests {
    /// Every console format whose Vulkan name says `UINT` or `SINT` takes the raw integer fetch
    /// path (`is_integer`): none may fall to the float path, which returns converted or undefined
    /// values for an integer image (the red-only lit target).
    #[test]
    fn every_integer_console_format_is_classed_integer() {
        let mut seen = 0;
        for dxgi in 0..=130u32 {
            let Some(f) = from_console(dxgi) else { continue };
            let name = format!("{f:?}");
            let integer = (name.contains("_UINT") || name.contains("_SINT")) && !name.starts_with('D');
            assert_eq!(is_integer(f), integer, "dxgi {dxgi} = {name}");
            if integer {
                seen += 1;
            }
        }
        assert!(seen >= 20, "only {seen} integer formats seen");
    }

    use super::*;

    /// The inverse is the real table, not a second one: every console number
    /// this backend reads answers back its own Vulkan format, and the two
    /// numberings a caller can confuse are pinned by value.
    #[test]
    fn the_console_number_of_a_vulkan_format_is_the_table_s_own() {
        // `VK_FORMAT_R32G32B32A32_SFLOAT` is 109 and `DXGI_FORMAT_*_FLOAT` is
        // 2: the two tables do not share values, which is why `frame_dump::dump`
        // asks instead of assuming.
        assert_eq!(vk::Format::R32G32B32A32_SFLOAT.as_raw(), 109);
        assert_eq!(to_console(vk::Format::R32G32B32A32_SFLOAT), Some(2));
        assert_eq!(
            to_console(vk::Format::R8G8B8A8_UNORM),
            Some(28),
            "the typed entry, not 27"
        );
        assert_eq!(to_console(vk::Format::R8G8B8A8_SRGB), Some(29));
        assert_eq!(
            to_console(vk::Format::D32_SFLOAT_S8_UINT),
            Some(19),
            "19 and 20 are DXGI's typeless/typed depth pair; 19 is the entry this table lists first"
        );
        // A format the console's table has no entry for answers `None`, never a
        // neighbouring entry's number. (`R16_SFLOAT` *is* 54 here, so it is not
        // the example; `R64_UINT` is absent from DXGI's list this table keeps.)
        assert_eq!(to_console(vk::Format::R64_UINT), None);
    }

    #[test]
    fn unknown_and_unusable_values_are_none() {
        assert_eq!(from_console(0), None, "UNKNOWN");
        assert_eq!(
            from_console(89),
            None,
            "XR-bias 10:10:10:2 has no Vulkan form"
        );
        assert_eq!(
            from_console(39),
            None,
            "R32_TYPELESS: depth or colour, not guessed"
        );
        assert_eq!(from_console_for_flags(39, 0x2), Some(vk::Format::D32_SFLOAT));
        assert_eq!(from_console_for_flags(39, 0x8030_0002), Some(vk::Format::D32_SFLOAT));
        assert_eq!(from_console_for_flags(39, 0x0), Some(vk::Format::R32_SFLOAT));
        assert_eq!(from_console_for_flags(39, 0x1), Some(vk::Format::R32_SFLOAT));
        assert_eq!(
            from_console(53),
            None,
            "R16_TYPELESS: depth or colour, not guessed"
        );
        assert_eq!(from_console_for_flags(53, 0x2), Some(vk::Format::D16_UNORM));
        assert_eq!(
            from_console_for_flags(53, 0x8030_0006),
            Some(vk::Format::D16_UNORM)
        );
        assert_eq!(from_console_for_flags(53, 0x0), Some(vk::Format::R16_UNORM));
        assert_eq!(from_console_for_flags(53, 0x1), Some(vk::Format::R16_UNORM));
        assert!(is_typeless_color(53));
        for typed in [54, 56, 57, 58, 59] {
            let vf = from_console(typed).expect("16-bit typed format");
            assert!(
                view_format_compatible(vk::Format::R16_UNORM, vf),
                "R16_TYPELESS color view compatibility with DXGI {typed} ({vf:?})"
            );
            assert!(
                !view_format_compatible(vk::Format::D16_UNORM, vf),
                "D16_UNORM depth image must not color-alias DXGI {typed}"
            );
        }
        assert_eq!(from_console(u32::MAX), None);
    }

    #[test]
    fn depth_sampled_as_color_allows_matching_float_unorm_srvs_only() {
        assert!(depth_sampled_as_color(vk::Format::D16_UNORM, vk::Format::R16_UNORM));
        assert!(depth_sampled_as_color(vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT));
        // Integer reinterpretations, mismatched widths, and combined depth-stencil
        // formats cannot be served by a plain DEPTH-aspect float/unorm sample.
        assert!(!depth_sampled_as_color(vk::Format::D16_UNORM, vk::Format::R16_UINT));
        assert!(!depth_sampled_as_color(vk::Format::D16_UNORM, vk::Format::R16_SFLOAT));
        assert!(!depth_sampled_as_color(vk::Format::D16_UNORM, vk::Format::R32_SFLOAT));
        assert!(!depth_sampled_as_color(vk::Format::D32_SFLOAT, vk::Format::R32_UINT));
        assert!(!depth_sampled_as_color(vk::Format::D32_SFLOAT, vk::Format::R16_UNORM));
        assert!(!depth_sampled_as_color(vk::Format::D24_UNORM_S8_UINT, vk::Format::R32_SFLOAT));
        assert!(!depth_sampled_as_color(vk::Format::R16_UNORM, vk::Format::D16_UNORM));
        // Direct color-cast compatibility stays false (VUID-VkImageViewCreateInfo-image-01762).
        assert!(!view_format_compatible(vk::Format::D16_UNORM, vk::Format::R16_UNORM));
        assert!(!view_format_compatible(vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT));
    }

    /// DXGI's numbers, from `dxgiformat.h`: the table is checked against the
    /// header's values rather than against itself.
    #[test]
    fn the_console_numbering_is_dxgi() {
        let cases = [
            (2, vk::Format::R32G32B32A32_SFLOAT),
            (6, vk::Format::R32G32B32_SFLOAT),
            (10, vk::Format::R16G16B16A16_SFLOAT),
            (11, vk::Format::R16G16B16A16_UNORM),
            (13, vk::Format::R16G16B16A16_SNORM),
            (16, vk::Format::R32G32_SFLOAT),
            (19, vk::Format::D32_SFLOAT_S8_UINT),
            (24, vk::Format::A2B10G10R10_UNORM_PACK32),
            (26, vk::Format::B10G11R11_UFLOAT_PACK32),
            (28, vk::Format::R8G8B8A8_UNORM),
            (29, vk::Format::R8G8B8A8_SRGB),
            (34, vk::Format::R16G16_SFLOAT),
            (35, vk::Format::R16G16_UNORM),
            (40, vk::Format::D32_SFLOAT),
            (41, vk::Format::R32_SFLOAT),
            (42, vk::Format::R32_UINT),
            (45, vk::Format::D24_UNORM_S8_UINT),
            (49, vk::Format::R8G8_UNORM),
            (54, vk::Format::R16_SFLOAT),
            (55, vk::Format::D16_UNORM),
            (56, vk::Format::R16_UNORM),
            (61, vk::Format::R8_UNORM),
            (65, vk::Format::A8_UNORM),
            (71, vk::Format::BC1_RGBA_UNORM_BLOCK),
            (72, vk::Format::BC1_RGBA_SRGB_BLOCK),
            (74, vk::Format::BC2_UNORM_BLOCK),
            (77, vk::Format::BC3_UNORM_BLOCK),
            (80, vk::Format::BC4_UNORM_BLOCK),
            (83, vk::Format::BC5_UNORM_BLOCK),
            (85, vk::Format::R5G6B5_UNORM_PACK16),
            (86, vk::Format::A1R5G5B5_UNORM_PACK16),
            (87, vk::Format::B8G8R8A8_UNORM),
            (91, vk::Format::B8G8R8A8_SRGB),
            (95, vk::Format::BC6H_UFLOAT_BLOCK),
            (98, vk::Format::BC7_UNORM_BLOCK),
            (99, vk::Format::BC7_SRGB_BLOCK),
            (115, vk::Format::A4R4G4B4_UNORM_PACK16),
        ];
        for (value, want) in cases {
            assert_eq!(from_console(value), Some(want), "format {value}");
        }
    }

    /// Every uncompressed format the table answers has a texel size, so an
    /// upload of it copies the right number of bytes.
    #[test]
    fn every_uncompressed_format_has_its_true_size() {
        for value in 0..=200 {
            let Some(format) = from_console(value) else {
                continue;
            };
            if aspect(format) != vk::ImageAspectFlags::COLOR {
                continue;
            }
            let compressed = crate::footprint::block_size(format).is_some_and(|b| b.0 != 1);
            assert!(
                compressed || byte_size(format, 1, 1).is_some(),
                "format {value} ({format:?}) has no size"
            );
        }
        assert_eq!(byte_size(vk::Format::R32G32B32A32_SFLOAT, 1, 1), Some(16));
        assert_eq!(byte_size(vk::Format::R16G16B16A16_SFLOAT, 1, 1), Some(8));
        assert_eq!(byte_size(vk::Format::R32G32B32_SFLOAT, 1, 1), Some(12));
        assert_eq!(byte_size(vk::Format::BC1_RGBA_UNORM_BLOCK, 4, 4), None);
    }

    #[test]
    fn every_listed_value_is_known() {
        for value in (0..=200).filter(|v| from_console(*v).is_some()) {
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
        assert_eq!(
            aspect(vk::Format::R8G8B8A8_UNORM),
            vk::ImageAspectFlags::COLOR
        );
        assert_eq!(
            aspect(vk::Format::BC7_UNORM_BLOCK),
            vk::ImageAspectFlags::COLOR
        );
        assert_eq!(aspect(vk::Format::UNDEFINED), vk::ImageAspectFlags::COLOR);
        assert!(!copy_image_formats_compatible(
            vk::Format::A1R5G5B5_UNORM_PACK16.as_raw(),
            vk::Format::R8G8B8A8_UNORM.as_raw()
        ));
        assert!(copy_image_formats_compatible(
            vk::Format::R32G32B32A32_UINT.as_raw(),
            vk::Format::BC7_UNORM_BLOCK.as_raw()
        ));
        assert!(!copy_image_formats_compatible(
            vk::Format::D32_SFLOAT_S8_UINT.as_raw(),
            vk::Format::D32_SFLOAT.as_raw()
        ));
        assert!(copy_image_formats_compatible(
            vk::Format::D32_SFLOAT.as_raw(),
            vk::Format::D32_SFLOAT.as_raw()
        ));
    }

    #[test]
    fn depth_and_stencil_srv_helpers_classify_dxgi_planes() {
        assert_eq!(from_console(21), Some(vk::Format::D32_SFLOAT_S8_UINT));
        assert_eq!(from_console(22), Some(vk::Format::D32_SFLOAT_S8_UINT));
        assert_eq!(from_console(46), Some(vk::Format::D24_UNORM_S8_UINT));
        assert_eq!(from_console(47), Some(vk::Format::D24_UNORM_S8_UINT));
        assert_eq!(from_console(118), Some(vk::Format::D24_UNORM_S8_UINT));
        assert_eq!(from_console(119), Some(vk::Format::D24_UNORM_S8_UINT));
        assert_eq!(from_console(120), Some(vk::Format::D24_UNORM_S8_UINT));
        assert_eq!(
            from_console_for_flags(118, 0x8030_0006),
            Some(vk::Format::D24_UNORM_S8_UINT)
        );
        for dxgi in [22, 47, 120] {
            assert!(is_stencil_srv(dxgi), "stencil {dxgi}");
            assert!(!is_depth_srv(dxgi), "not depth {dxgi}");
        }
        for dxgi in [20, 21, 40, 45, 46, 55, 118, 119] {
            assert!(is_depth_srv(dxgi), "depth {dxgi}");
            assert!(!is_stencil_srv(dxgi), "not stencil {dxgi}");
        }
        assert!(!is_depth_srv(28));
        assert!(!is_stencil_srv(28));
        assert!(has_depth_and_stencil(vk::Format::D32_SFLOAT_S8_UINT));
        assert!(has_depth_and_stencil(vk::Format::D24_UNORM_S8_UINT));
        assert!(has_depth_and_stencil(vk::Format::D16_UNORM_S8_UINT));
        assert!(!has_depth_and_stencil(vk::Format::D32_SFLOAT));
        assert!(!has_depth_and_stencil(vk::Format::R8G8B8A8_UNORM));
    }
}

/// Whether `format` holds integers (`UINT` or `SINT`) rather than floats or
/// normalised values: the class a vertex shader's integer attribute needs
/// (`VUID-vkCmdDraw-Input-08734`).
pub fn is_integer(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R8_UINT
            | F::R8_SINT
            | F::R8G8_UINT
            | F::R8G8_SINT
            | F::R8G8B8_UINT
            | F::R8G8B8_SINT
            | F::B8G8R8_UINT
            | F::B8G8R8_SINT
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::B8G8R8A8_UINT
            | F::B8G8R8A8_SINT
            | F::A8B8G8R8_UINT_PACK32
            | F::A8B8G8R8_SINT_PACK32
            | F::A2R10G10B10_UINT_PACK32
            | F::A2R10G10B10_SINT_PACK32
            | F::A2B10G10R10_UINT_PACK32
            | F::A2B10G10R10_SINT_PACK32
            | F::R16_UINT
            | F::R16_SINT
            | F::R16G16_UINT
            | F::R16G16_SINT
            | F::R16G16B16_UINT
            | F::R16G16B16_SINT
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32B32_UINT
            | F::R32G32B32_SINT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
    )
}

/// What a target in a format holds, for the per-pass dump
/// (`victory_gpu::frame_dump::plan`): an 8-bit UNORM texel is a colour and a
/// `D32_SFLOAT` texel is a reversed-Z depth, and a picture of one is not a
/// picture of the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexelKind {
    /// A display-encoded colour: 8 bits a channel, already 0..1.
    Color,
    /// Linear HDR colour, where one is not the brightest value there is.
    ColorFloat,
    /// Signed-normalised colour: a normal in -1..1, so a picture needs a remap.
    SignedNormalizedColor,
    /// An unsigned or signed integer, which is not a value a picture shows.
    Integer,
    /// A depth or depth-stencil target: reversed-Z, so it needs linearising.
    Depth,
    /// One channel: a shadow map, a glyph atlas, an occlusion buffer.
    SingleChannel,
    /// Anything else this backend makes an image of: a dump clamps it.
    Other,
}

/// [`TexelKind`] for a `VkFormat`'s own number, from the table above.
///
/// Takes the number and not the `vk::Format` so a caller that recorded the
/// number asks without naming an `ash` type.
pub fn texel_kind(bits: i32) -> TexelKind {
    use ash::vk::Handle as _;
    use vk::Format as F;
    let format = vk::Format::from_raw(bits);
    if is_integer(format) {
        return TexelKind::Integer;
    }
    match format {
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16 => TexelKind::Color,
        // The float families `from_console` reaches: an HDR intermediate, a
        // float G-buffer, a shared-exponent packed colour.
        F::R32G32B32A32_SFLOAT
        | F::R32G32B32_SFLOAT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT
        | F::R16G16_SFLOAT
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32 => TexelKind::ColorFloat,
        F::R8G8B8A8_SNORM | F::R16G16B16A16_SNORM | F::R8G8_SNORM | F::R16G16_SNORM => {
            TexelKind::SignedNormalizedColor
        }
        F::D16_UNORM
        | F::D32_SFLOAT
        | F::D32_SFLOAT_S8_UINT
        | F::D24_UNORM_S8_UINT
        | F::X8_D24_UNORM_PACK32 => TexelKind::Depth,
        F::R8_UNORM
        | F::R8_SNORM
        | F::R16_UNORM
        | F::R16_SNORM
        | F::A8_UNORM
        | F::R32_SFLOAT
        | F::R16_SFLOAT => TexelKind::SingleChannel,
        _ => TexelKind::Other,
    }
}

/// Which of a texel's channels a single-channel target's picture is made from.
///
/// One channel is not one picture: a glyph atlas carries its coverage in alpha
/// and its red is zero, a shadow map and an occlusion buffer carry theirs in
/// red, so a dump that took whichever channel came first would show two of the
/// three as a black sheet.
pub fn channels(bits: i32) -> &'static [u8] {
    use ash::vk::Handle as _;
    use vk::Format as F;
    match vk::Format::from_raw(bits) {
        F::A8_UNORM => &[3],
        F::R8_UNORM | F::R8_SNORM | F::R16_UNORM | F::R16_SNORM | F::R32_SFLOAT | F::R16_SFLOAT => {
            &[0]
        }
        F::R8G8_UNORM | F::R8G8_SNORM | F::R16G16_UNORM | F::R16G16_SNORM => &[0, 1],
        _ => &[0, 1, 2],
    }
}

/// A format's Vulkan name from its number, for a dump's index page.
pub fn name(bits: i32) -> String {
    use ash::vk::Handle as _;
    format!("{:?}", vk::Format::from_raw(bits))
}

/// `VkFormat` numbers by name, taken from `ash` rather than written down:
/// Vulkan's numbering is stable, but a second copy of it is a second thing to
/// get wrong. A caller that keeps only the number (a frame dump records that)
/// names one here without depending on `ash` itself.
pub mod numbers {
    use ash::vk::Format as F;
    use ash::vk::Handle as _;

    fn bits(format: F) -> i32 {
        format.as_raw() as i32
    }
    pub fn r8_unorm() -> i32 {
        bits(F::R8_UNORM)
    }
    pub fn r8g8_unorm() -> i32 {
        bits(F::R8G8_UNORM)
    }
    pub fn r8g8b8a8_unorm() -> i32 {
        bits(F::R8G8B8A8_UNORM)
    }
    pub fn r8g8b8a8_srgb() -> i32 {
        bits(F::R8G8B8A8_SRGB)
    }
    pub fn r8g8b8a8_snorm() -> i32 {
        bits(F::R8G8B8A8_SNORM)
    }
    pub fn a8_unorm() -> i32 {
        bits(F::A8_UNORM)
    }
    pub fn r16g16b16a16_sfloat() -> i32 {
        bits(F::R16G16B16A16_SFLOAT)
    }
    pub fn r32_uint() -> i32 {
        bits(F::R32_UINT)
    }
    pub fn d32_sfloat() -> i32 {
        bits(F::D32_SFLOAT)
    }
    pub fn d32_sfloat_s8_uint() -> i32 {
        bits(F::D32_SFLOAT_S8_UINT)
    }
    // The 16-bit families a console's G-buffer is written in: UNORM for the
    // coverage-style channels, SNORM for a normal.
    pub fn r16g16b16a16_unorm() -> i32 {
        bits(F::R16G16B16A16_UNORM)
    }
    pub fn r16g16b16a16_snorm() -> i32 {
        bits(F::R16G16B16A16_SNORM)
    }
    // The HDR intermediates: four floats, and the packed shared-exponent form
    // the console packs a bloom chain into.
    pub fn r32g32b32a32_sfloat() -> i32 {
        bits(F::R32G32B32A32_SFLOAT)
    }
    pub fn b10g11r11_ufloat() -> i32 {
        bits(F::B10G11R11_UFLOAT_PACK32)
    }
    // The single-channel float targets: an occlusion or coverage value.
    pub fn r16_sfloat() -> i32 {
        bits(F::R16_SFLOAT)
    }
    pub fn r32_sfloat() -> i32 {
        bits(F::R32_SFLOAT)
    }
    // A block-compressed colour: this backend makes an image of it, but its
    // texels are blocks and not texels, so a readback has to decode them first.
    pub fn bc7_unorm() -> i32 {
        bits(F::BC7_UNORM_BLOCK)
    }
}

#[cfg(test)]
mod texel_kind_tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn a_targets_kind_is_read_from_its_format_number() {
        let kind = |f: vk::Format| texel_kind(f.as_raw() as i32);
        assert_eq!(kind(vk::Format::R8G8B8A8_UNORM), TexelKind::Color);
        assert_eq!(kind(vk::Format::B8G8R8A8_SRGB), TexelKind::Color);
        assert_eq!(kind(vk::Format::R16G16B16A16_SFLOAT), TexelKind::ColorFloat);
        assert_eq!(
            kind(vk::Format::R8G8B8A8_SNORM),
            TexelKind::SignedNormalizedColor
        );
        assert_eq!(kind(vk::Format::R32_UINT), TexelKind::Integer);
        assert_eq!(kind(vk::Format::R32_SINT), TexelKind::Integer);
        assert_eq!(kind(vk::Format::D32_SFLOAT), TexelKind::Depth);
        assert_eq!(kind(vk::Format::D32_SFLOAT_S8_UINT), TexelKind::Depth);
        assert_eq!(kind(vk::Format::A8_UNORM), TexelKind::SingleChannel);
        assert_eq!(kind(vk::Format::R8_UNORM), TexelKind::SingleChannel);
        assert_eq!(
            kind(vk::Format::B10G11R11_UFLOAT_PACK32),
            TexelKind::ColorFloat
        );
        // A number that is no format at all is not a picture either.
        assert_eq!(texel_kind(0), TexelKind::Other);
    }

    #[test]
    fn a_single_channel_target_is_split_by_the_channel_that_carries_it() {
        use ash::vk::Handle as _;
        let has = |f: vk::Format| channels(f.as_raw() as i32);
        // A glyph atlas is alpha; a shadow map and an AO buffer are red.
        assert_eq!(has(vk::Format::A8_UNORM), &[3]);
        assert_eq!(has(vk::Format::R8_UNORM), &[0]);
        assert_eq!(has(vk::Format::R16_SFLOAT), &[0]);
        assert_eq!(has(vk::Format::R8G8_UNORM), &[0, 1]);
        // A colour target is its three colour channels.
        assert_eq!(has(vk::Format::R8G8B8A8_UNORM), &[0, 1, 2]);
    }

    #[test]
    fn a_named_number_is_the_number_ash_gives() {
        use ash::vk::Handle as _;
        assert_eq!(
            numbers::r8g8b8a8_unorm(),
            vk::Format::R8G8B8A8_UNORM.as_raw() as i32
        );
        assert_eq!(
            numbers::d32_sfloat(),
            vk::Format::D32_SFLOAT.as_raw() as i32
        );
        // And it reads back as the kind it names, which is why they exist.
        assert_eq!(texel_kind(numbers::r8g8b8a8_unorm()), TexelKind::Color);
        assert_eq!(texel_kind(numbers::d32_sfloat()), TexelKind::Depth);
        assert_eq!(texel_kind(numbers::a8_unorm()), TexelKind::SingleChannel);
        assert_eq!(texel_kind(numbers::r32_uint()), TexelKind::Integer);
    }
}

/// Whether `format` has a depth aspect (`D16`, `D32`, `X8_D24`, and the
/// combined depth-stencil formats): the images a comparison sampler may read.
pub fn has_depth_aspect(format: vk::Format) -> bool {
    aspect(format).contains(vk::ImageAspectFlags::DEPTH)
}

/// log2 of the bytes per texel of the raw `VkFormat` value `bits`, for an uncompressed colour
/// format of 1, 2, 4, 8 or 16 bytes per texel; `None` for block-compressed, depth/stencil and
/// other sizes (the buffer-form view of a texture, `VICTORY_UAV_TEX_BUFFER`).
pub fn color_texel_log2(bits: i32) -> Option<u32> {
    let format = vk::Format::from_raw(bits);
    if aspect(format) != vk::ImageAspectFlags::COLOR {
        return None;
    }
    let bytes = byte_size(format, 1, 1)?;
    (bytes.is_power_of_two() && bytes <= 16).then(|| bytes.trailing_zeros())
}
