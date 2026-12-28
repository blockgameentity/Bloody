//! R8: `VK_NV_device_diagnostic_checkpoints` per-pass breadcrumbs.
//!
//! Inserts zero-overhead static marker pointers into recorded command buffers
//! when `VK_NV_device_diagnostic_checkpoints` is enabled on the device, and
//! queries `vkGetQueueCheckpointData2NV` on `VK_ERROR_DEVICE_LOST` to name the
//! exact pass/dispatch the GPU was executing when it hung.

use std::ffi::c_void;

use ash::vk;

use crate::device::Device;

/// Emits a `vkCmdSetCheckpointNV` breadcrumb with a static marker pointer
/// when `VK_NV_device_diagnostic_checkpoints` is supported.
/// # Safety
/// Caller ensures `VK_NV_device_diagnostic_checkpoints` is enabled on
/// `device`, `cb` is recording, and `marker` is a valid static address.
pub unsafe fn mark(device: &Device, cb: vk::CommandBuffer, marker: *const c_void) {
    if marker.is_null() {
        return;
    }
    let ext = ash::nv::device_diagnostic_checkpoints::Device::load(
        device.instance(),
        device.device(),
    );
    // SAFETY: caller ensures `VK_NV_device_diagnostic_checkpoints` is enabled
    // on `device`, `cb` is recording, and `marker` is a valid static address.
    unsafe {
        ext.cmd_set_checkpoint(cb, marker);
    }
}

/// Queries the last reached checkpoint markers on the device's graphics queue
/// after a `VK_ERROR_DEVICE_LOST` event.
pub fn query_markers(device: &Device) -> Vec<(vk::PipelineStageFlags2, usize)> {
    let ext = ash::nv::device_diagnostic_checkpoints::Device::load(
        device.instance(),
        device.device(),
    );
    let _queue = device.queue_access();
    let mut count = 0u32;
    // SAFETY: `device.queue()` is synchronized by `queue_access()`.
    unsafe {
        (ext.fp().get_queue_checkpoint_data2_nv)(
            device.queue(),
            &mut count,
            std::ptr::null_mut(),
        );
    }
    if count == 0 {
        return Vec::new();
    }
    let mut data = vec![vk::CheckpointData2NV::default(); count as usize];
    // SAFETY: `data` has `count` initialized elements.
    unsafe {
        (ext.fp().get_queue_checkpoint_data2_nv)(
            device.queue(),
            &mut count,
            data.as_mut_ptr(),
        );
    }
    data.truncate(count as usize);
    data.into_iter()
        .map(|d| (d.stage, d.p_checkpoint_marker as usize))
        .collect()
}
