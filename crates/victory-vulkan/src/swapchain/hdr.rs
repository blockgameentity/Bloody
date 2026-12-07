//! Swapchain HDR10 selection and `VK_EXT_hdr_metadata` helpers (H2).

use ash::vk;

use crate::hdr::HdrLuminance;

/// Explicit or automatic HDR swapchain selection policy for [`super::Swapchain::with_hdr_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HdrOptions {
    /// Always use SDR swapchain formats.
    #[default]
    Off,
    /// Enable HDR10 when `VICTORY_HDR` is `auto`/`on` and both H0 surface caps
    /// and H1 EDID luminance agree.
    Auto,
    /// Force HDR10 swapchain selection with the supplied luminance when the
    /// surface offers `A2B10G10R10_UNORM_PACK32` + `HDR10_ST2084_EXT`.
    Force(HdrLuminance),
}

impl HdrOptions {
    /// Returns [`HdrOptions::Auto`] for blit/windowed swapchains and [`HdrOptions::Off`] otherwise.
    pub fn for_blit(blit: bool) -> Self {
        if blit { Self::Auto } else { Self::Off }
    }

    pub(super) fn resolve_luminance(self) -> Option<HdrLuminance> {
        match self {
            Self::Off => None,
            Self::Auto => crate::hdr::active_hdr_luminance(),
            Self::Force(lum) => Some(lum),
        }
    }
}

/// Builds CTA-861 / SMPTE ST.2086 `VkHdrMetadataEXT` with ITU-R BT.2020 primaries
/// and the display's real luminance values.
pub fn build_hdr_metadata(lum: HdrLuminance) -> vk::HdrMetadataEXT<'static> {
    // ITU-R BT.2020 primaries and CIE D65 white point.
    let red = vk::XYColorEXT::default().x(0.708).y(0.292);
    let green = vk::XYColorEXT::default().x(0.170).y(0.797);
    let blue = vk::XYColorEXT::default().x(0.131).y(0.046);
    let white = vk::XYColorEXT::default().x(0.3127).y(0.3290);

    vk::HdrMetadataEXT::default()
        .display_primary_red(red)
        .display_primary_green(green)
        .display_primary_blue(blue)
        .white_point(white)
        .max_luminance(lum.max_nits)
        .min_luminance(lum.min_nits)
        .max_content_light_level(lum.max_nits)
        .max_frame_average_light_level(lum.max_frame_avg_nits)
}

/// Calls `vkSetHdrMetadataEXT` when the device exposes `VK_EXT_hdr_metadata`.
pub fn apply_hdr_metadata(
    instance: &ash::Instance,
    device: &ash::Device,
    swapchain: vk::SwapchainKHR,
    lum: HdrLuminance,
) -> bool {
    // SAFETY: `device` is live on `instance`; querying whether `vkSetHdrMetadataEXT`
    // is enabled on this logical device avoids calling an unloaded function pointer.
    let has_proc = unsafe {
        instance.get_device_proc_addr(device.handle(), c"vkSetHdrMetadataEXT".as_ptr())
    }
    .is_some();
    if !has_proc {
        return false;
    }
    let loader = ash::ext::hdr_metadata::Device::load(instance, device);
    let metadata = build_hdr_metadata(lum);
    // SAFETY: `swapchain` was created on `device`, and the slices outlive the call.
    unsafe { loader.set_hdr_metadata(&[swapchain], &[metadata]) };
    true
}
