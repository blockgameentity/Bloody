//! DXGI / console resource formats in Vulkan's numbering (`PLAN.md` §24 R6).
//!
//! Pure lookup table: every supported DXGI format maps to its exact Vulkan
//! format, and ambiguous or unsupported formats (`UNKNOWN`, `XR_BIAS`, video,
//! untyped `R32_TYPELESS` without `ALLOW_DEPTH_STENCIL`, console-only D16S8)
//! are refused by name rather than guessed.

use ash::vk;

/// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
pub const ALLOW_DEPTH_STENCIL: u32 = 0x2;

/// Translates a `DXGI_FORMAT` and `D3D12_RESOURCE_FLAGS` to `vk::Format`.
///
/// Ambiguous typeless formats (`39` `R32_TYPELESS`, `53` `R16_TYPELESS`) use
/// `ALLOW_DEPTH_STENCIL` (`0x2`) to choose depth vs colour; formats with no
/// Vulkan equivalent are refused by name.
pub fn dxgi_format(dxgi: u32, flags: u32) -> Result<vk::Format, String> {
    let depth = flags & ALLOW_DEPTH_STENCIL != 0;
    match dxgi {
        39 => Ok(if depth { vk::Format::D32_SFLOAT } else { vk::Format::R32_SFLOAT }),
        53 => Ok(if depth { vk::Format::D16_UNORM } else { vk::Format::R16_UNORM }),
        _ => dxgi_format_typed(dxgi),
    }
}

/// Translates a `DXGI_FORMAT` without resource flags, refusing `R32_TYPELESS`
/// and `R16_TYPELESS` because their Vulkan format depends on depth vs colour.
pub fn dxgi_format_typed(dxgi: u32) -> Result<vk::Format, String> {
    use vk::Format as F;
    Ok(match dxgi {
        0 => return Err("DXGI_FORMAT_UNKNOWN (0) has no Vulkan format".to_owned()),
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
        19 | 20 => F::D32_SFLOAT_S8_UINT,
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
        39 => return Err("DXGI_FORMAT_R32_TYPELESS (39) requires resource flags to choose D32_SFLOAT vs R32_SFLOAT".to_owned()),
        40 => F::D32_SFLOAT,
        41 => F::R32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        44 | 45 => F::D24_UNORM_S8_UINT,
        48 | 49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        53 => return Err("DXGI_FORMAT_R16_TYPELESS (53) requires resource flags to choose D16_UNORM vs R16_UNORM".to_owned()),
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
        65 => F::A8_UNORM,
        66 => return Err("DXGI_FORMAT_R1_UNORM (66) has no Vulkan format".to_owned()),
        67 => F::E5B9G9R9_UFLOAT_PACK32,
        68 | 69 => return Err(format!("DXGI subsampled format {dxgi} has no direct Vulkan format")),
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
        85 => F::R5G6B5_UNORM_PACK16,
        86 => F::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => F::B8G8R8A8_UNORM,
        91 | 93 => F::B8G8R8A8_SRGB,
        89 => return Err("DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM (89) has no Vulkan equivalent".to_owned()),
        94 | 95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        97 | 98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        100..=114 => return Err(format!("DXGI video/YUV format {dxgi} is not mapped")),
        115 => F::A4R4G4B4_UNORM_PACK16,
        118..=120 => return Err(format!("console 16-bit depth-stencil format {dxgi} requires split depth/stencil translation")),
        other => return Err(format!("DXGI format {other} is not supported")),
    })
}

/// Returns the `(linear, srgb)` DXGI format pair if `dxgi` has an sRGB twin.
pub fn srgb_twin(dxgi: u32) -> Option<(u32, u32)> {
    const PAIRS: [(u32, u32); 7] = [
        (28, 29), // R8G8B8A8
        (71, 72), // BC1
        (74, 75), // BC2
        (77, 78), // BC3
        (87, 91), // B8G8R8A8
        (88, 93), // B8G8R8X8 -> B8G8R8A8_SRGB
        (98, 99), // BC7
    ];
    PAIRS.iter().copied().find(|&(lin, srgb)| dxgi == lin || dxgi == srgb)
}

/// Returns the Vulkan image aspect flags for a translated format.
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
    use vk::Format as F;

    #[test]
    fn packed_and_hdr_formats_keep_exact_bit_order() {
        assert_eq!(dxgi_format_typed(24), Ok(F::A2B10G10R10_UNORM_PACK32));
        assert_eq!(dxgi_format_typed(26), Ok(F::B10G11R11_UFLOAT_PACK32));
        assert_eq!(dxgi_format_typed(67), Ok(F::E5B9G9R9_UFLOAT_PACK32));
        assert_eq!(dxgi_format_typed(85), Ok(F::R5G6B5_UNORM_PACK16));
        assert_eq!(dxgi_format_typed(86), Ok(F::A1R5G5B5_UNORM_PACK16));
        assert_eq!(dxgi_format_typed(115), Ok(F::A4R4G4B4_UNORM_PACK16));
    }

    #[test]
    fn bc_and_srgb_formats_match_every_row() {
        let rows = [
            (28u32, F::R8G8B8A8_UNORM),
            (29, F::R8G8B8A8_SRGB),
            (65, F::A8_UNORM),
            (71, F::BC1_RGBA_UNORM_BLOCK),
            (72, F::BC1_RGBA_SRGB_BLOCK),
            (74, F::BC2_UNORM_BLOCK),
            (75, F::BC2_SRGB_BLOCK),
            (77, F::BC3_UNORM_BLOCK),
            (78, F::BC3_SRGB_BLOCK),
            (80, F::BC4_UNORM_BLOCK),
            (81, F::BC4_SNORM_BLOCK),
            (83, F::BC5_UNORM_BLOCK),
            (84, F::BC5_SNORM_BLOCK),
            (87, F::B8G8R8A8_UNORM),
            (91, F::B8G8R8A8_SRGB),
            (95, F::BC6H_UFLOAT_BLOCK),
            (96, F::BC6H_SFLOAT_BLOCK),
            (98, F::BC7_UNORM_BLOCK),
            (99, F::BC7_SRGB_BLOCK),
        ];
        for (dxgi, want) in rows {
            assert_eq!(dxgi_format_typed(dxgi), Ok(want), "DXGI {dxgi}");
        }
        assert_eq!(srgb_twin(28), Some((28, 29)));
        assert_eq!(srgb_twin(99), Some((98, 99)));
        assert_eq!(srgb_twin(41), None);
    }

    #[test]
    fn typeless_depth_and_unsupported_formats_resolve_or_refuse_explicitly() {
        assert!(dxgi_format_typed(39).is_err());
        assert_eq!(dxgi_format(39, 0), Ok(F::R32_SFLOAT));
        assert_eq!(dxgi_format(39, ALLOW_DEPTH_STENCIL), Ok(F::D32_SFLOAT));
        assert_eq!(dxgi_format(53, 0), Ok(F::R16_UNORM));
        assert_eq!(dxgi_format(53, ALLOW_DEPTH_STENCIL), Ok(F::D16_UNORM));
        assert_eq!(aspect(F::D32_SFLOAT), vk::ImageAspectFlags::DEPTH);
        assert_eq!(
            aspect(F::D32_SFLOAT_S8_UINT),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        for bad in [0u32, 66, 68, 69, 89, 100, 114, 118, 120, 999] {
            assert!(dxgi_format(bad, 0).is_err(), "DXGI {bad} must be refused");
        }
    }
}
