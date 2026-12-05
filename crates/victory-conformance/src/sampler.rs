//! A sampler as the console states it and Vulkan needs it: the three-bit
//! address mode, the `D3D12_FILTER` word, the comparison field and the border
//! colour, each a table with a row per state — and a name for the rows Vulkan
//! has no form for.
//!
//! The console's address mode is AMD's own enumeration (`SQ_TEX_ADDRESS`),
//! eight values, of which the two *half border* modes have no term in either
//! D3D12 or Vulkan: the texel just outside the image is half the border colour
//! and half the edge texel. `victory_shader::binding` folds them onto clamp
//! today, and a sampler that reads half a shadow-map border is a band of
//! wrongly-lit texels, so [`address_mode`] refuses them by name instead.
//!
//! Every function here is pure: the title's numbers in, Vulkan's out, with no
//! device and no command. Where support is a question it is an argument
//! (`minmax`, a device's `maxAnisotropy`), so the rows that must refuse can be
//! tested on a host with no GPU at all.

use ash::vk;

/// The three point/linear bits of a `D3D12_FILTER`.
const POINT_BITS: u32 = 0x1 | 0x4 | 0x10;
/// `D3D12_FILTER_ANISOTROPIC`'s bit.
const ANISOTROPIC: u32 = 0x40;
/// The reduction field (`D3D12_FILTER_REDUCTION_TYPE_MASK`): 0 standard,
/// 1 comparison, 2 minimum, 3 maximum.
const REDUCTION_MASK: u32 = 0x180;

/// A console address mode, as Vulkan's.
///
/// Rows 4 and 5 are the half-border modes and row 7 is mirror-once with a
/// border colour; Vulkan's address mode and border colour are independent, so
/// none of the three can be stated. A number wider than three bits is not an
/// address mode at all.
pub fn address_mode(console: u32) -> Result<vk::SamplerAddressMode, String> {
    Ok(match console {
        0 => vk::SamplerAddressMode::REPEAT,
        1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        2 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        3 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        4 => return Err(half_border("clamp half border")),
        5 => return Err(half_border("mirror-once half border")),
        6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        7 => {
            return Err(
                "address mode 7 is mirror once *with* a border colour: Vulkan has \
                        mirror-once to edge and clamp to border, and no mode that mirrors a \
                        border"
                    .to_owned(),
            );
        }
        other => return Err(format!("{other} is not a three-bit console address mode")),
    })
}

fn half_border(name: &str) -> String {
    format!(
        "address mode {name}: the texel outside the image is half the border colour and half \
         the edge texel, which Vulkan cannot state (its address mode and border colour are \
         independent)"
    )
}

/// What a `D3D12_FILTER` says about one sampler, in Vulkan's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Filter {
    pub min: vk::Filter,
    pub mag: vk::Filter,
    pub mip: vk::SamplerMipmapMode,
    /// `WEIGHTED_AVERAGE` except for a minimum or maximum filter.
    pub reduction: vk::SamplerReductionMode,
    /// Whether the filter is a comparison one, whose op the sampler states
    /// separately ([`compare`]).
    pub comparison: bool,
}

/// A `D3D12_FILTER` in Vulkan's terms.
///
/// `minmax` is whether `VK_EXT_sampler_filter_minmax` is enabled: a minimum or
/// maximum filter is state this device then cannot express, and it is refused
/// rather than sampled as a weighted average, which is a different picture
/// (an AO or culling reduction's tail is exactly what the filter is for).
///
/// An anisotropic filter is standard-reduction only in D3D12's own enumeration
/// — there is no anisotropic comparison or minimum filter — so a word that asks
/// for both is not a `D3D12_FILTER` and is refused.
pub fn filter(d3d12: u32, minmax: bool) -> Result<Filter, String> {
    let unknown = d3d12 & !(POINT_BITS | ANISOTROPIC | REDUCTION_MASK);
    if unknown != 0 {
        return Err(format!(
            "0x{d3d12:x} sets 0x{unknown:x}, which is not a D3D12_FILTER bit"
        ));
    }
    let linear = |bit: u32| {
        if d3d12 & bit == 0 {
            vk::Filter::NEAREST
        } else {
            vk::Filter::LINEAR
        }
    };
    let reduction = d3d12 & REDUCTION_MASK;
    if d3d12 & ANISOTROPIC != 0 && reduction != 0 {
        return Err(format!(
            "0x{d3d12:x} is anisotropic and reduction 0x{reduction:x} at once: D3D12's \
             anisotropic filters are standard-reduction only, and one sampler cannot state both"
        ));
    }
    let reduction = match reduction {
        0 => (vk::SamplerReductionMode::WEIGHTED_AVERAGE, false),
        // `D3D12_FILTER_REDUCTION_TYPE_COMPARISON`: the op is the sampler's
        // own, and the filter itself averages.
        0x80 => (vk::SamplerReductionMode::WEIGHTED_AVERAGE, true),
        field @ (0x100 | 0x180) if minmax => {
            let mode = if field == 0x100 {
                vk::SamplerReductionMode::MIN
            } else {
                vk::SamplerReductionMode::MAX
            };
            (mode, false)
        }
        field => {
            return Err(format!(
                "0x{d3d12:x} is a {} filter and this device has no \
                 VK_EXT_sampler_filter_minmax: a weighted average samples a different texel",
                if field == 0x100 { "minimum" } else { "maximum" }
            ));
        }
    };
    Ok(Filter {
        min: linear(0x1),
        mag: linear(0x4),
        mip: if d3d12 & 0x10 == 0 {
            vk::SamplerMipmapMode::NEAREST
        } else {
            vk::SamplerMipmapMode::LINEAR
        },
        reduction: reduction.0,
        comparison: reduction.1,
    })
}

/// The comparison function a sampler states, as the op a comparison sampler
/// compares with.
///
/// D3D12's `D3D12_COMPARISON_FUNC` numbering: 1 `NEVER` .. 8 `ALWAYS`, and 0
/// is "not stated", which both APIs' defaults read as less-or-equal. A
/// comparison filter needs one; a sampler that does not compare ignores it.
/// The op is *not* flipped for a reversed-Z target: the console states the
/// `GREATER` family itself, and the reversal lives in the projection
/// (`victory_vulkan::raster::bias`).
pub fn compare(d3d12: u32) -> Result<vk::CompareOp, String> {
    Ok(match d3d12 {
        0 | 4 => vk::CompareOp::LESS_OR_EQUAL,
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        other => {
            return Err(format!(
                "{other} is not a D3D12_COMPARISON_FUNC (1..=8, 0 unstated)"
            ));
        }
    })
}

/// The border colour a console sampler states, as Vulkan's.
///
/// `D3D12_STATIC_BORDER_COLOR`: 0 transparent black, 1 opaque black, 2 opaque
/// white. The console keeps a custom colour in a table entry (row 3) and no
/// static sampler has a form for it, so it is refused rather than read as one
/// of the three.
pub fn border(d3d12: u32) -> Result<vk::BorderColor, String> {
    Ok(match d3d12 {
        0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        3 => {
            return Err(
                "border colour 3 is a custom colour from a table entry, which a static \
                        sampler cannot state in D3D12 or in Vulkan without an extension"
                    .to_owned(),
            );
        }
        other => return Err(format!("{other} is not a D3D12_STATIC_BORDER_COLOR")),
    })
}

/// The anisotropy a sampler asks for, as Vulkan's `maxAnisotropy`.
///
/// Two refusals, both invisible if defaulted: a device whose
/// `maxSamplerAnisotropy` is below what the sampler asks for, and a sampler
/// that is anisotropic with a limit of 1, which is point sampling whatever the
/// filter bits say.
pub fn anisotropy(max_anisotropy: u32, limit: f32, anisotropic: bool) -> Result<f32, String> {
    if max_anisotropy == 0 {
        return Err("anisotropy 0 is not a count: the least a sampler can ask for is 1".to_owned());
    }
    if anisotropic && max_anisotropy == 1 {
        return Err(
            "an anisotropic filter with a limit of 1 is point sampling: the console's \
                    filter and its anisotropy disagree"
                .to_owned(),
        );
    }
    if (max_anisotropy as f32) > limit {
        return Err(format!(
            "anisotropy {max_anisotropy} is above this device's maxSamplerAnisotropy {limit}"
        ));
    }
    Ok(max_anisotropy as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::SamplerAddressMode as A;

    /// Every console address mode is a row: five Vulkan can state and three it
    /// cannot, each of the three refused by name.
    #[test]
    fn every_address_mode_is_a_row_and_the_half_border_rows_refuse() {
        let table = [
            (0u32, Ok(A::REPEAT)),
            (1, Ok(A::MIRRORED_REPEAT)),
            (2, Ok(A::CLAMP_TO_EDGE)),
            (3, Ok(A::MIRROR_CLAMP_TO_EDGE)),
            (4, Err("half")),
            (5, Err("half")),
            (6, Ok(A::CLAMP_TO_BORDER)),
            (7, Err("mirror once")),
        ];
        for (console, want) in table {
            match (address_mode(console), want) {
                (Ok(got), Ok(want)) => assert_eq!(got, want, "address mode {console}"),
                (Err(why), Err(fragment)) => {
                    assert!(why.contains(fragment), "address mode {console}: {why}")
                }
                (got, want) => panic!("address mode {console}: {got:?}, wanted {want:?}"),
            }
        }
        // The half-border rows name what Vulkan cannot state, so a reader is
        // told which of the two meanings differs and not just "unsupported".
        assert!(
            address_mode(4)
                .unwrap_err()
                .contains("half the border colour")
        );
        assert!(
            address_mode(5)
                .unwrap_err()
                .contains("half the border colour")
        );
        // A fourth bit, or a word that is not a mode at all, is refused too
        // rather than masked down to its low three bits.
        for console in [8, 15, u32::MAX] {
            assert!(address_mode(console).is_err(), "address mode {console}");
        }
    }

    /// Every point/linear combination is a row, and the reduction field is a
    /// row of its own: comparison averages, min/max needs the extension.
    #[test]
    fn every_filter_word_is_a_row_and_minmax_refuses_without_the_extension() {
        // (D3D12_FILTER, min, mag, mip, reduction, comparison)
        let table = [
            (
                0x00u32,
                vk::Filter::NEAREST,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST,
            ),
            // `D3D12_FILTER_MIN_LINEAR`, `_MAG_LINEAR`, `_MIP_LINEAR`, and all three.
            (
                0x01,
                vk::Filter::LINEAR,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST,
            ),
            (
                0x04,
                vk::Filter::NEAREST,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::NEAREST,
            ),
            (
                0x05,
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::NEAREST,
            ),
            (
                0x10,
                vk::Filter::NEAREST,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::LINEAR,
            ),
            (
                0x15,
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR,
            ),
            // `D3D12_FILTER_ANISOTROPIC`, all three bits set.
            (
                0x55,
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR,
            ),
        ];
        for (word, min, mag, mip) in table {
            let f = filter(word, false).unwrap();
            assert_eq!((f.min, f.mag, f.mip), (min, mag, mip), "filter 0x{word:x}");
            assert_eq!(
                f.reduction,
                vk::SamplerReductionMode::WEIGHTED_AVERAGE,
                "0x{word:x}"
            );
            assert!(!f.comparison, "0x{word:x} does not compare");
            assert_eq!(filter(word, true), Ok(f), "0x{word:x} ignores its own word");
        }

        // The comparison bit averages and says it compares.
        let comparison = filter(0x95, false).unwrap();
        assert!(comparison.comparison);
        assert_eq!(
            comparison.reduction,
            vk::SamplerReductionMode::WEIGHTED_AVERAGE
        );
        assert_eq!(filter(0x94, false).unwrap().mag, vk::Filter::LINEAR);

        // A minimum or maximum filter is a different texel, so it is refused
        // rather than sampled as an average unless the device offers it.
        for (word, mode) in [
            (0x100u32, vk::SamplerReductionMode::MIN),
            (0x180, vk::SamplerReductionMode::MAX),
        ] {
            assert_eq!(filter(word, true).unwrap().reduction, mode, "0x{word:x}");
            assert!(
                !filter(word, true).unwrap().comparison,
                "min/max does not compare"
            );
            let why = filter(word, false).unwrap_err();
            assert!(why.contains("minmax"), "0x{word:x}: {why}");
            assert_eq!(
                filter(word | 0x15, true).is_ok(),
                true,
                "0x{word:x} with linear bits"
            );
        }

        // Anisotropic with a reduction is not a `D3D12_FILTER`.
        for word in [0xd5u32, 0x155, 0x1d5] {
            assert!(
                filter(word, true).is_err(),
                "0x{word:x} is anisotropic and reduced"
            );
        }
        // A bit outside the ones D3D12 uses, and the two it leaves out.
        for word in [0x2u32, 0x8, 0x20, 0x200, 0x8000_0000] {
            assert!(filter(word, true).is_err(), "0x{word:x} is not a filter");
        }
    }

    /// Every comparison function is a row, zero reads as the default, and a
    /// number D3D12 does not have is refused rather than defaulted.
    #[test]
    fn every_comparison_function_is_a_row() {
        use vk::CompareOp as O;
        let table = [
            (0u32, O::LESS_OR_EQUAL),
            (1, O::NEVER),
            (2, O::LESS),
            (3, O::EQUAL),
            (4, O::LESS_OR_EQUAL),
            (5, O::GREATER),
            (6, O::NOT_EQUAL),
            (7, O::GREATER_OR_EQUAL),
            (8, O::ALWAYS),
        ];
        for (d3d12, want) in table {
            assert_eq!(compare(d3d12), Ok(want), "function {d3d12}");
        }
        for other in [9u32, 0x8000_0000, u32::MAX] {
            assert!(compare(other).is_err(), "function {other}");
        }
        // A comparison sampler in a reversed-Z pass reads the `GREATER` family
        // because the title states it, so the table is the title's numbers and
        // never a flipped op.
        assert_eq!(compare(5), Ok(O::GREATER));
    }

    /// The three static border colours, the custom one refused.
    #[test]
    fn every_border_colour_is_a_row_and_a_custom_one_refuses() {
        use vk::BorderColor as B;
        let table = [
            (0u32, B::FLOAT_TRANSPARENT_BLACK),
            (1, B::FLOAT_OPAQUE_BLACK),
            (2, B::FLOAT_OPAQUE_WHITE),
        ];
        for (d3d12, want) in table {
            assert_eq!(border(d3d12), Ok(want), "border {d3d12}");
        }
        assert!(border(3).unwrap_err().contains("custom"));
        for other in [4u32, 0x8000_0000] {
            assert!(border(other).is_err(), "border {other}");
        }
    }

    /// The anisotropy rows: what the device offers is a row, and a filter that
    /// says anisotropic with a limit of one is point sampling.
    #[test]
    fn anisotropy_is_the_devices_limit_or_a_refusal() {
        assert_eq!(anisotropy(1, 16.0, false), Ok(1.0));
        assert_eq!(anisotropy(16, 16.0, true), Ok(16.0));
        assert_eq!(anisotropy(8, 16.0, true), Ok(8.0));
        // Above the device's limit, no count at all, and an anisotropic filter
        // whose limit says one sample.
        assert!(
            anisotropy(16, 8.0, true)
                .unwrap_err()
                .contains("maxSamplerAnisotropy")
        );
        assert!(anisotropy(0, 16.0, false).is_err());
        assert!(
            anisotropy(1, 16.0, true)
                .unwrap_err()
                .contains("point sampling")
        );
        // A sampler that does not claim anisotropy may still carry a limit of
        // one, which Vulkan accepts and ignores.
        assert_eq!(anisotropy(1, 1.0, false), Ok(1.0));
    }
}
