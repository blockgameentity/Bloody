use super::*;

const CAPS: Caps = Caps { anisotropy: true, max_anisotropy: 16.0, max_lod_bias: 15.99, mirror_clamp: true, filter_minmax: true };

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
    // Mip filter none: zero minimum selects level zero.
    let n = create_info([0, 0xFFF << 12, 1 << 20, 0], false, CAPS);
    assert_eq!((n.min_lod, n.max_lod), (0.0, 0.25), "a zero-width range would never minify");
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
fn the_switch_is_on_by_default() {
    assert!(std::env::var_os("VICTORY_SAMPLER_STATE").is_some() || enabled());
    assert!(enabled_from(None));
    assert!(enabled_from(Some(std::ffi::OsStr::new("1"))));
    assert!(enabled_from(Some(std::ffi::OsStr::new("on"))));
    assert!(enabled_from(Some(std::ffi::OsStr::new("true"))));
    for off in ["0", "off", "false", "OFF", " 0 "] {
        assert!(!enabled_from(Some(std::ffi::OsStr::new(off))), "{off:?}");
    }
}

#[test]
fn no_mip_filter_keeps_the_console_minimum() {
    let mut words = [0; 27];
    words[9] = 2.5f32.to_bits();
    words[10] = 9.0f32.to_bits();
    let w = victory_shader::sampler_state::Desc::from_console(&words).to_sharp();
    for compare in [false, true] {
        let i = create_info(w, compare, CAPS);
        assert_eq!((i.min_lod, i.max_lod), (2.5, 2.75));
    }
}

#[test]
fn reduction_requires_device_support_and_a_plain_sample() {
    let fallback = Caps { filter_minmax: false, ..CAPS };
    for (field, mode) in [(1, vk::SamplerReductionMode::MIN), (2, vk::SamplerReductionMode::MAX)] {
        let w = [field << 29, 0, 0, 0];
        assert_eq!(reduction_mode(w, false, CAPS), Some(mode));
        assert_eq!(reduction_mode(w, true, CAPS), None);
        assert_eq!(reduction_mode(w, false, fallback), None);
    }
    assert_eq!(reduction_mode([0; 4], false, CAPS), None);
}

#[test]
#[ignore = "requires VICTORY_SAMPLER_STATE=1 and a Vulkan adapter"]
fn device_creates_reduction_and_comparison_samplers() {
    assert!(enabled());
    let device = crate::device::create(c"sampler reduction test", &[]).unwrap().unwrap();
    let registry = Registry::new(&device);
    eprintln!("{} sampler capabilities {:?}", device.name(), registry.caps());
    // A cached literal with comparison bits zero still needs two different
    // VkSamplers. A later heap entry must populate its own hashed slots.
    let literal = [0x92, 0xc0_0000, 0x1450_0000, 0];
    let mut dense = Vec::new();
    assert_eq!(registry.learn(literal, true, |i, s| dense.push((i, s))), 2);
    assert_eq!(dense[0].0, dense_index(literal, false));
    assert_eq!(dense[1].0, dense_index(literal, true));
    assert_ne!(dense[0].1, dense[1].1);
    let mut dynamic = Vec::new();
    assert_eq!(registry.learn(literal, false, |i, s| dynamic.push((i, s))), 0);
    assert_eq!(dynamic, [(index(literal, false), dense[0].1), (index(literal, true), dense[1].1)]);
    assert_eq!(registry.learn(literal, true, |_, _| panic!("duplicate write")), 0);
    for field in [1, 2] {
        let w = [field << 29 | 3 | 3 << 12, 0xfff << 12, 0x0950_0000, 0];
        let mut slots = Vec::new();
        assert_eq!(registry.learn(w, false, |i, _| slots.push(i)), 2);
        assert_eq!(slots, [index(w, false), index(w, true)]);
    }
}

#[test]
fn lod_bias_signed_6_8_range_and_clamping() {
    // -1/256 (0x3FFF), -32.0 (0x2000), +31.99609375 (0x1FFF), 0.0 (0x0000).
    let tiny_neg = create_info([0x92, 0, 0x3FFF, 0], false, CAPS);
    assert!((tiny_neg.mip_lod_bias - (-1.0 / 256.0)).abs() < 1e-6);
    let min_neg = create_info([0x92, 0, 0x2000, 0], false, CAPS);
    assert_eq!(min_neg.mip_lod_bias, -CAPS.max_lod_bias);
    let max_pos = create_info([0x92, 0, 0x1FFF, 0], false, CAPS);
    assert_eq!(max_pos.mip_lod_bias, CAPS.max_lod_bias);
    let zero = create_info([0x92, 0, 0, 0], false, CAPS);
    assert_eq!(zero.mip_lod_bias, 0.0);
}
