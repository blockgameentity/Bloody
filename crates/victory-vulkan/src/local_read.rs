//! O11: `VK_KHR_dynamic_rendering_local_read` (Vulkan 1.4 core) helpers.
//!
//! Configures attachment-to-location and input-attachment mappings inside an
//! open dynamic rendering pass so same-pixel deferred lighting/post passes
//! read G-buffer attachments on-chip without closing and reopening the pass.

use std::sync::OnceLock;

use ash::vk;

use crate::device::Device;

/// Whether O11 local-read pass merging is enabled (default ON;
/// `VICTORY_LOCAL_READ=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_LOCAL_READ").is_some_and(|v| v == "0"))
}

/// Applies identity colour attachment locations (`0..count`) and input
/// attachment indices inside an open dynamic rendering pass (Vulkan 1.4 core).
pub fn set_identity_locations(device: &Device, cb: vk::CommandBuffer, color_count: u32) {
    if !enabled() || color_count == 0 {
        return;
    }
    let locs: Vec<u32> = (0..color_count).collect();
    let loc_info = vk::RenderingAttachmentLocationInfo::default().color_attachment_locations(&locs);
    let idx_info =
        vk::RenderingInputAttachmentIndexInfo::default().color_attachment_input_indices(&locs);
    // SAFETY: `cb` is recording inside a dynamic rendering pass on Vulkan 1.4.
    unsafe {
        device
            .device()
            .cmd_set_rendering_attachment_locations(cb, &loc_info);
        device
            .device()
            .cmd_set_rendering_input_attachment_indices(cb, &idx_info);
    }
}
