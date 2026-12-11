//! Stencil-plane UAV twin sync: an `R8_UINT` colour image the title's compute
//! wrote through a stencil-plane UAV (`DXGI 62` on a depth-stencil texture:
//! `CS_GenerateMaterialMasks` writes per-pixel material flags into the stencil
//! of its 2560x1440 `D16_UNORM_S8_UINT` mask target) copied into the stencil
//! aspect of the depth-stencil image the tiled-lighting draws test against.
//!
//! `vkCmdCopyImage` cannot copy a colour image into a stencil aspect (before
//! `VK_KHR_maintenance8`), so it goes through a buffer: colour to buffer,
//! buffer to the stencil aspect (stencil buffer data is tightly packed
//! `S8_UINT`). Core Vulkan 1.0 copies, so every adapter (Pascal, RADV on the
//! Deck) takes the same path; the buffer is one device-local heap per byte
//! size, kept for the process (a 2560x1440 target needs 3.5 MiB).

use std::collections::HashMap;

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use crate::command::CommandBuffer;
use crate::heap::Heap;
use crate::resource::Class;

/// `(device, bytes)` -> the heap whose buffer stages the copy. Never freed: a
/// recorded copy may still be in flight, and there is one per target size.
static STAGING: Mutex<Option<HashMap<(u64, u64), Kept>>> = Mutex::new(None);

/// A staging heap held only for its buffer handle.
struct Kept(Heap);
// SAFETY: only the heap's `vk::Buffer` is read, under `STAGING`'s lock; its mapping
// pointer (if the device-local class is host-visible) is never dereferenced here.
unsafe impl Send for Kept {}

fn staging(commands: &CommandBuffer<'_>, bytes: u64) -> Option<vk::Buffer> {
    let device = commands.backend_device();
    let key = (device.device().handle().as_raw(), bytes);
    let mut guard = STAGING.lock();
    let map = guard.get_or_insert_with(HashMap::new);
    if let Some(heap) = map.get(&key) {
        return heap.0.buffer();
    }
    // SAFETY: the heap lives for the process (kept in `STAGING`, never
    // destroyed), so it never outlives a use; it is only used on this device.
    let heap = match unsafe { device.heap(Class::Device, bytes) } {
        Ok(heap) => heap,
        Err(why) => {
            tracing::warn!(bytes, %why, "stencil copy: no staging heap");
            return None;
        }
    };
    let buffer = heap.buffer();
    map.insert(key, Kept(heap));
    buffer
}

/// Records the copy of `src` (an `R8_UINT` colour image in `GENERAL`, written
/// by compute) into the stencil aspect of `dst` (left in `GENERAL`), over
/// `extent` at the origin. Outside a render pass only.
pub fn record(commands: &CommandBuffer<'_>, src: vk::Image, dst: vk::Image, dst_format: vk::Format, extent: (u32, u32)) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if commands.pass_is_open() || extent.0 == 0 || extent.1 == 0 || !crate::format::aspect(dst_format).contains(vk::ImageAspectFlags::STENCIL) {
        return;
    }
    let bytes = u64::from(extent.0) * u64::from(extent.1);
    let Some(buffer) = staging(commands, bytes) else { return };
    let (dst_was, dst_writer) = crate::target_layout::state_of(dst);
    let (dst_stage, dst_src_access) = dst_writer.src_scope();
    let dst_aspect = crate::format::aspect(dst_format);
    let sub = |aspect| vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
    let layers = |aspect| vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
    let region = |aspect| {
        vk::BufferImageCopy::default()
            .image_subresource(layers(aspect))
            .image_extent(vk::Extent3D { width: extent.0, height: extent.1, depth: 1 })
    };
    let device = commands.device();
    // The twin: compute wrote it; the staging buffer: the last copy read it.
    let before = [
        vk::ImageMemoryBarrier2::default()
            .image(src)
            .subresource_range(sub(vk::ImageAspectFlags::COLOR))
            .old_layout(L::GENERAL)
            .new_layout(L::GENERAL)
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ),
        vk::ImageMemoryBarrier2::default()
            .image(dst)
            .subresource_range(sub(dst_aspect))
            .old_layout(if dst_was == L::UNDEFINED { L::UNDEFINED } else { dst_was })
            .new_layout(L::GENERAL)
            .src_stage_mask(dst_stage)
            .src_access_mask(dst_src_access)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_WRITE),
    ];
    let staged = [vk::BufferMemoryBarrier2::default()
        .buffer(buffer)
        .size(vk::WHOLE_SIZE)
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_WRITE)];
    let written = [vk::BufferMemoryBarrier2::default()
        .buffer(buffer)
        .size(vk::WHOLE_SIZE)
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_READ)];
    let after = [vk::ImageMemoryBarrier2::default()
        .image(dst)
        .subresource_range(sub(dst_aspect))
        .old_layout(L::GENERAL)
        .new_layout(L::GENERAL)
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER)
        .dst_access_mask(A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::SHADER_SAMPLED_READ)];
    // SAFETY: recording is open and no pass is; both images and the buffer
    // are live (the twin and target belong to the caller's target, the buffer
    // to `STAGING`), the buffer holds `bytes` (`R8_UINT` and `S8_UINT` are one
    // byte a texel) and was made with TRANSFER_SRC | TRANSFER_DST.
    unsafe {
        device.cmd_pipeline_barrier2(commands.raw(), &vk::DependencyInfo::default().image_memory_barriers(&before).buffer_memory_barriers(&staged));
        device.cmd_copy_image_to_buffer(commands.raw(), src, L::GENERAL, buffer, &[region(vk::ImageAspectFlags::COLOR)]);
        device.cmd_pipeline_barrier2(commands.raw(), &vk::DependencyInfo::default().buffer_memory_barriers(&written));
        device.cmd_copy_buffer_to_image(commands.raw(), buffer, dst, L::GENERAL, &[region(vk::ImageAspectFlags::STENCIL)]);
        device.cmd_pipeline_barrier2(commands.raw(), &vk::DependencyInfo::default().image_memory_barriers(&after));
    }
    crate::target_layout::set_writer(dst, L::GENERAL, crate::target_layout::TargetWriter::TRANSFER);
}
