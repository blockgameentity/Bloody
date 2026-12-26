use super::*;

/// A sampled texture must be a transfer destination as well, or its
/// bytes cannot arrive — the one default that is silent when wrong.
#[test]
fn the_default_usage_lets_a_texture_be_uploaded_and_sampled() {
    let usage = default_usage();
    assert!(usage.contains(vk::ImageUsageFlags::SAMPLED));
    assert!(usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
}

#[test]
fn a_zero_sized_or_formatless_image_is_refused_before_vulkan_sees_it() {
    let ok = Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 64, 64);
    assert_eq!(ok.validate(), Ok(()));
    let flat = Description { width: 0, ..ok };
    assert!(flat.validate().is_err());
    let undefined = Description {
        format: vk::Format::UNDEFINED,
        ..ok
    };
    assert!(undefined.validate().is_err());
}

/// The create info must not lie about the extent or the tiling: a
/// sampled image may not be `LINEAR`.
#[test]
fn the_create_info_states_what_the_description_says() {
    let description = Description {
        mips: 0,
        layers: 0,
        ..Description::sampled_2d(vk::Format::B8G8R8A8_SRGB, 1280, 720)
    };
    let info = description.create_info();
    assert_eq!(info.extent.width, 1280);
    assert_eq!(info.extent.height, 720);
    assert_eq!(info.extent.depth, 1);
    assert_eq!(info.image_type, vk::ImageType::TYPE_2D);
    assert_eq!(info.tiling, vk::ImageTiling::OPTIMAL);
    assert_eq!(info.mip_levels, 1, "zero means one, not none");
    assert_eq!(info.array_layers, 1);
    assert_eq!(info.initial_layout, vk::ImageLayout::UNDEFINED);
}

/// A point-sampled lookup table is `NEAREST` and clamped, and its mip
/// mode has to be spelled out because `VkSamplerCreateInfo` has no
/// "none".
#[test]
fn a_nearest_clamp_sampler_states_itself() {
    let info = SamplerDescription::nearest_clamp().create_info();
    assert_eq!(info.mag_filter, vk::Filter::NEAREST);
    assert_eq!(info.min_filter, vk::Filter::NEAREST);
    assert_eq!(info.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    assert_eq!(info.anisotropy_enable, vk::FALSE);
    let linear = SamplerDescription::default().create_info();
    assert_eq!(linear.mag_filter, vk::Filter::LINEAR);
    assert_eq!(linear.address_mode_v, vk::SamplerAddressMode::REPEAT);
    assert_eq!(linear.max_lod, vk::LOD_CLAMP_NONE);
}

#[test]
fn image_sharing_families_combines_graphics_transfer_and_compute() {
    use vk::ImageUsageFlags as U;
    // Sampled upload texture on RTX 4090 (gfx=0, xfer=1, compute=2): shares all 3.
    let (f, n, xfer_ok) =
        description::image_sharing_families(0, Some(1), Some(2), U::SAMPLED | U::TRANSFER_DST);
    assert_eq!(&f[..n], &[0, 1, 2]);
    assert!(xfer_ok);

    // Color render target: excludes transfer, still shares [0, 2] with compute.
    let (f, n, xfer_ok) = description::image_sharing_families(
        0,
        Some(1),
        Some(2),
        U::COLOR_ATTACHMENT | U::SAMPLED | U::TRANSFER_DST,
    );
    assert_eq!(&f[..n], &[0, 2]);
    assert!(!xfer_ok);

    // Depth target: shares [0, 2] with compute.
    let (f, n, xfer_ok) = description::image_sharing_families(
        0,
        Some(1),
        Some(2),
        U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED,
    );
    assert_eq!(&f[..n], &[0, 2]);
    assert!(!xfer_ok);

    // Storage image with only dedicated compute: shares [0, 2].
    let (f, n, xfer_ok) =
        description::image_sharing_families(0, None, Some(2), U::STORAGE | U::SAMPLED);
    assert_eq!(&f[..n], &[0, 2]);
    assert!(xfer_ok);

    // Single family (no dedicated transfer or compute): EXCLUSIVE (count == 1).
    let (f, n, xfer_ok) =
        description::image_sharing_families(0, None, None, U::STORAGE | U::COLOR_ATTACHMENT);
    assert_eq!(&f[..n], &[0]);
    assert!(xfer_ok);
}
