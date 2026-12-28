use super::*;

/// A null-desc SRV (view format 0) of a placed R9G9B9E5 texture over an R32_UINT UAV's memory asks
/// the alias owner for DXGI 67, so `cast_or_default_view` casts; it used to fall to the owner's
/// R32_UINT view with no "cast was refused" line (b13). Explicit formats and other planes stay.
#[test]
fn an_inherited_view_of_a_written_alias_is_the_placed_resources_format() {
    assert_eq!(alias_view_dxgi_with(true, 0, 67, Plane::Default), 67);
    assert_eq!(alias_view_dxgi_with(true, 26, 67, Plane::Default), 26, "explicit SRV format kept");
    assert_eq!(alias_view_dxgi_with(false, 0, 67, Plane::Default), 0, "VICTORY_ALIAS_INHERIT=0 = old");
    assert_eq!(alias_view_dxgi_with(true, 0, 67, Plane::Stencil), 0, "planes keep their own view");
    let e5 = victory_vulkan::format::from_console(67).expect("DXGI 67");
    let r32 = victory_vulkan::format::from_console(42).expect("DXGI 42");
    assert!(victory_vulkan::format::view_format_compatible(r32, e5), "castable on a MUTABLE R32_UINT UAV");
}

#[test]
fn recycled_readonly_placed_target_mismatch_is_rejected_unless_switch_is_off() {
    let old = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(6, 0);
    let new_size = ResourceDesc::sampled(71, 256, 256).with_mips_and_flags(6, 0);
    let new_fmt = ResourceDesc::sampled(98, 128, 128).with_mips_and_flags(6, 0);
    let new_mips = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(9, 0);
    let new_layout = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(6, 0).with_layout(0x109);
    let same = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(6, 0);

    for wanted in [new_size, new_fmt, new_mips, new_layout] {
        assert_eq!(
            placed_existing_matches(&old, &wanted, false),
            ExistingMatch::ReadonlyMismatch,
            "read-only mismatch must not reuse old image: {wanted:?}"
        );
        assert_eq!(
            check_target_desc_with(true, 0x7818_3c00_00, Some(&old), &wanted, false, None).0,
            ExistingMatch::ReadonlyMismatch
        );
        assert_eq!(
            check_target_desc_with(false, 0x7818_3c00_00, Some(&old), &wanted, false, None),
            (ExistingMatch::Exact, None),
            "VICTORY_PLACED_DESC_CHECK=0 = old"
        );
    }
    assert_eq!(placed_existing_matches(&old, &same, false), ExistingMatch::Exact);
}

#[test]
fn legal_gpu_written_format_alias_is_kept() {
    // R32_UINT UAV (DXGI 42, ALLOW_UNORDERED_ACCESS = 4) packing R9G9B9E5 (DXGI 67) or R11G11B10 (DXGI 26).
    let uav_r32 = ResourceDesc::sampled(42, 1920, 1080).with_mips_and_flags(1, 4);
    let srv_e5 = ResourceDesc::sampled(67, 1920, 1080).with_mips_and_flags(1, 0);
    let srv_11 = ResourceDesc::sampled(26, 1920, 1080).with_mips_and_flags(1, 0);
    assert_eq!(placed_existing_matches(&uav_r32, &srv_e5, false), ExistingMatch::ReadonlyMismatch);
    assert_eq!(placed_existing_matches(&uav_r32, &srv_e5, true), ExistingMatch::FormatAlias);
    assert_eq!(
        check_target_desc_with(true, 0x7000_0000_00, Some(&uav_r32), &srv_e5, false, Some(123)).0,
        ExistingMatch::FormatAlias,
        "existing.gpu_writable() counts in check_target_desc_with"
    );
    assert_eq!(placed_existing_matches(&uav_r32, &srv_11, true), ExistingMatch::FormatAlias);

    // D16_UNORM depth target (DXGI 55, ALLOW_DEPTH_STENCIL = 2) read back as R16_UNORM (DXGI 56).
    let depth16 = ResourceDesc::sampled(55, 1024, 1024).with_mips_and_flags(1, 2);
    let srv_r16 = ResourceDesc::sampled(56, 1024, 1024).with_mips_and_flags(1, 0);
    assert_eq!(placed_existing_matches(&depth16, &srv_r16, true), ExistingMatch::FormatAlias);
}

#[test]
fn gpu_written_shape_or_format_mismatch_is_counted_only_and_never_retired() {
    let uav_r32 = ResourceDesc::sampled(42, 1920, 1080).with_mips_and_flags(1, 4);
    let srv_other_size = ResourceDesc::sampled(67, 1280, 720).with_mips_and_flags(1, 0);
    let srv_other_mips = ResourceDesc::sampled(67, 1920, 1080).with_mips_and_flags(4, 0);
    let srv_other_layers = ResourceDesc::sampled(67, 1920, 1080).with_mips_and_flags(1, 0).with_depth_or_array(2);
    let srv_rgba16f = ResourceDesc::sampled(10, 1920, 1080).with_mips_and_flags(1, 0);
    let bc1 = ResourceDesc::sampled(71, 256, 256).with_mips_and_flags(9, 4);
    let bc7 = ResourceDesc::sampled(98, 256, 256).with_mips_and_flags(9, 0);
    for wanted in [srv_other_size, srv_other_mips, srv_other_layers, srv_rgba16f] {
        assert_eq!(placed_existing_matches(&uav_r32, &wanted, true), ExistingMatch::WrittenMismatch);
        assert_eq!(
            check_target_desc_with(true, 0x7000_0000_00, Some(&uav_r32), &wanted, true, Some(456)),
            (ExistingMatch::WrittenMismatch, None)
        );
    }
    assert_eq!(placed_existing_matches(&bc1, &bc7, true), ExistingMatch::WrittenMismatch);
    // When DESCRIPTIONS is transiently absent on a GPU-written target, do not demand a retiring geometry check.
    assert_eq!(check_target_desc_with(true, 0x7000_0000_00, None, &bc7, true, Some(456)), (ExistingMatch::Exact, None));
}

#[test]
fn missing_description_falls_back_to_image_geometry_check_for_readonly() {
    let wanted = ResourceDesc::sampled(71, 256, 256).with_mips_and_flags(9, 0);
    let (verdict, geom) = check_target_desc_with(true, 0x7000_0000_00, None, &wanted, false, None);
    assert_eq!(verdict, ExistingMatch::Exact);
    let geom = geom.expect("missing DESCRIPTIONS on read-only target must demand an image geometry check");
    let base = wanted.vulkan_image().expect("vk desc");
    let full = victory_vulkan::image::Description {
        width: 256, height: 256, depth: 1, layers: 1, mips: 9, ..base
    };
    let shifted = victory_vulkan::image::Description {
        width: 128, height: 128, depth: 1, layers: 1, mips: 8, ..base
    };
    let wrong = victory_vulkan::image::Description {
        width: 128, height: 128, depth: 1, layers: 1, mips: 6, ..base
    };
    assert!(image_geom_matches(full, 0, geom));
    assert!(image_geom_matches(shifted, 1, geom));
    assert!(!image_geom_matches(wrong, 0, geom));
}

#[test]
fn mip_stream_resize_is_distinguished_from_recycled_address_collision() {
    let base = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(6, 0).with_layout(261);
    let upgraded = ResourceDesc::sampled(71, 1024, 1024).with_mips_and_flags(9, 0).with_layout(261);
    let same = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(6, 0).with_layout(261);
    let other_fmt = ResourceDesc::sampled(98, 1024, 1024).with_mips_and_flags(9, 0).with_layout(261);
    let other_layout = ResourceDesc::sampled(71, 1024, 1024).with_mips_and_flags(9, 0).with_layout(266);
    let other_array = ResourceDesc::sampled(71, 1024, 1024).with_mips_and_flags(9, 0).with_layout(261).with_depth_or_array(2);

    assert!(views::is_mip_stream_resize(&base, &upgraded));
    assert!(!views::is_mip_stream_resize(&base, &same));
    assert!(!views::is_mip_stream_resize(&base, &other_fmt));
    assert!(!views::is_mip_stream_resize(&base, &other_layout));
    assert!(!views::is_mip_stream_resize(&base, &other_array));
}
