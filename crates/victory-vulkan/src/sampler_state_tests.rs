use super::*;

const CAPS: Caps = Caps { anisotropy: true, max_anisotropy: 16.0, max_lod_bias: 15.99, mirror_clamp: true };

/// The title's commonest literal S#: bilinear, point mips, clamp, LOD 0..12.
#[test]
fn the_common_literal_sampler() {
    let i = create_info([0x92, 0x00c0_0000, 0x1450_0000, 0], false, CAPS);
    assert_eq!((i.mag_filter, i.min_filter), (vk::Filter::LINEAR, vk::Filter::LINEAR));
    assert_eq!(i.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    assert_eq!(i.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!((i.min_lod, i.max_lod), (0.0, 12.0));
    assert_eq!(i.compare_enable, vk::FALSE);
    assert_eq!(i.anisotropy_enable, vk::FALSE);
}

#[test]
fn wrap_modes_border_and_compare() {
    // wrap x, mirror y, clamp-border z, border colour opaque white, less-equal.
    let w = [0 | 1 << 3 | 6 << 6 | 3 << 12, 0xFFF << 12, 2 << 26, 2 << 30];
    let plain = create_info(w, false, CAPS);
    assert_eq!(plain.address_mode_u, vk::SamplerAddressMode::REPEAT);
    assert_eq!(plain.address_mode_v, vk::SamplerAddressMode::MIRRORED_REPEAT);
    assert_eq!(plain.address_mode_w, vk::SamplerAddressMode::CLAMP_TO_BORDER);
    assert_eq!(plain.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
    assert_eq!(plain.compare_enable, vk::FALSE);
    let cmp = create_info(w, true, CAPS);
    assert_eq!(cmp.compare_enable, vk::TRUE);
    assert_eq!(cmp.compare_op, vk::CompareOp::LESS_OR_EQUAL);
    // Mirror-once variants.
    let m = create_info([3 | 5 << 3 | 7 << 6, 0, 0, 0], false, CAPS);
    assert_eq!(m.address_mode_u, vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE);
    let no_mc = Caps { mirror_clamp: false, ..CAPS };
    assert_eq!(
        create_info([3, 0, 0, 0], false, no_mc).address_mode_u,
        vk::SamplerAddressMode::MIRRORED_REPEAT
    );
}

#[test]
fn anisotropy_bias_and_the_missing_mip_filter() {
    // Aniso bilinear 8x, linear mips, bias -20 (clamped to the limit).
    let bias = (-20.0f32 * 256.0) as i32 as u32 & 0x3FFF;
    let w = [3 << 9, 0xFFF << 12, bias | 3 << 20 | 3 << 22 | 2 << 26, 0];
    let i = create_info(w, false, CAPS);
    assert_eq!(i.anisotropy_enable, vk::TRUE);
    assert_eq!(i.max_anisotropy, 8.0);
    assert!(i.mip_lod_bias >= -15.99 && i.mip_lod_bias < -8.0, "{}", i.mip_lod_bias);
    let none = Caps { anisotropy: false, ..CAPS };
    assert_eq!(create_info(w, false, none).anisotropy_enable, vk::FALSE);
    // Mip filter none: base level only whatever the LOD fields say.
    let n = create_info([0, 0xFFF << 12, 1 << 20, 0], false, CAPS);
    assert_eq!((n.min_lod, n.max_lod), (0.0, 0.0));
    assert_eq!(n.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    assert_eq!(n.mag_filter, vk::Filter::LINEAR);
    assert_eq!(n.min_filter, vk::Filter::NEAREST);
}

#[test]
fn defaults_are_the_stand_ins() {
    let d = default_info(false, CAPS);
    assert_eq!(d.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(d.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
    assert_eq!(d.compare_enable, vk::FALSE);
    assert_eq!(default_info(true, CAPS).compare_op, vk::CompareOp::LESS_OR_EQUAL);
}

#[test]
fn the_switch_is_off_by_default() {
    assert!(std::env::var_os("VICTORY_SAMPLER_STATE").is_some() || !enabled());
}
