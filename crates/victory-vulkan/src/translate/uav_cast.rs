//! Which UAV textures get `MUTABLE_FORMAT` so a packed-float SRV of the same memory can view them.
//!
//! A title packs a format no UAV can store (`R9G9B9E5_SHAREDEXP`, `R11G11B10_FLOAT`) through an
//! `R32_UINT` UAV and samples the same memory as the packed float format. Without the flag
//! `ImageView::cast_for_dxgi` refused the cast and the float sample read the `R32_UINT` view:
//! raw bits in red, green and blue 0. That was the tiled-lighting pass's indirect diffuse and
//! specular (`TL_PS_*`, table `+0x720`/`+0xfc0`, `image_sample_lz` dmask 0x7), the lit HDR
//! target's `RED-ONLY` flag (2026-12-12).

use ash::vk;

use crate::format;

/// Whether a UAV texture in `format` is one a title packs another format through: an uncompressed
/// integer colour format (`R32_UINT`, `R32G32_UINT`, ...), which the title writes with integer
/// stores and samples as the same-size float format (`R9G9B9E5_SHAREDEXP`, `R11G11B10_FLOAT`).
/// Float and normalised UAVs keep their single format (and the driver's compression with it).
pub(super) fn packs_through_uav(format: vk::Format) -> bool {
    format::is_integer(format)
        && format::aspect(format) == vk::ImageAspectFlags::COLOR
        && matches!(crate::footprint::block_size(format), Some((1, 1, _)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::Content;

    /// The tiled-lighting pass's indirect light: an `R32_UINT` UAV texture (DXGI 42, flags
    /// `ALLOW_UNORDERED_ACCESS`) sampled through an `R9G9B9E5_SHAREDEXP` SRV (DXGI 67). The image
    /// must be mutable and the view format in its class, or `ImageView::cast_for_dxgi` refuses
    /// the cast and the float sample reads the `R32_UINT` view (red = raw bits, green = blue = 0).
    #[test]
    fn an_integer_uav_texture_can_be_viewed_as_its_packed_float_format() {
        let uav = Content::texture(42, 2560, 1440).image_with_flags(0x4).expect("R32_UINT UAV");
        assert_eq!(uav.format, vk::Format::R32_UINT);
        assert!(uav.mutable_format, "R32_UINT UAV is MUTABLE_FORMAT");
        assert!(uav.create_info().flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        for packed in [67, 26] {
            let view = format::from_console(packed).expect("packed float format");
            assert!(format::view_format_compatible(uav.format, view), "{view:?} in R32_UINT's class");
        }
        let wide = Content::texture(17, 64, 64).image_with_flags(0x4).expect("R32G32_UINT UAV");
        assert!(wide.mutable_format);
        assert!(format::view_format_compatible(wide.format, format::from_console(10).unwrap()));
    }

    #[test]
    fn srgb_attachments_allow_linear_stores_only_when_requested() {
        for (srgb, linear) in [(29, 28), (91, 87), (93, 87)] {
            let texture = Content::texture(srgb, 2560, 1440);
            let d = texture.image_with_flags(0xc00005).unwrap();
            assert_eq!(d.linear_uav_dxgi(), Some(linear));
            assert!(format::view_format_compatible(d.format, format::from_console(linear).unwrap()));
            let flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            assert!(d.create_info().flags.contains(flags));
            let rtv_only = texture.image_with_flags_mode(1, true).unwrap().create_info().flags;
            assert!(rtv_only.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
            assert!(!rtv_only.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
            assert!(!texture.image_with_flags(0).unwrap().create_info().flags.intersects(flags));
        }
    }

    /// Other textures retain their original format: an `R32_UINT` texture with no UAV flag, a float or normalised UAV
    /// and a block-compressed texture keep their single format.
    #[test]
    fn other_textures_keep_their_single_format() {
        let plain = Content::texture(42, 64, 64).image_with_flags(0).expect("R32_UINT");
        assert!(!plain.mutable_format);
        for console in [28, 10, 41, 26] {
            let d = Content::texture(console, 64, 64).image_with_flags(0x4 | 0x1).expect("UAV");
            assert!(!d.mutable_format, "DXGI {console}");
        }
        let bc7 = Content::texture(98, 64, 64).image_with_flags(0x4).expect("BC7");
        assert!(!bc7.mutable_format);
        assert!(!packs_through_uav(vk::Format::D32_SFLOAT_S8_UINT));
        assert!(packs_through_uav(vk::Format::R8G8B8A8_UINT));
    }
}
