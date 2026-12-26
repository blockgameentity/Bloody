//! Stencil-plane UAV twin sync: an `R8_UINT` colour image the title's compute
//! wrote through a stencil-plane UAV (`DXGI 62` on a depth-stencil texture:
//! `CS_GenerateMaterialMasks` writes per-pixel material flags into the stencil
//! of its 2560x1440 `D16_UNORM_S8_UINT` mask target) copied into the stencil
//! aspect of the depth-stencil image the tiled-lighting draws test against.
//!
//! `vkCmdCopyImage` cannot copy a colour image into a stencil aspect (before
//! `VK_KHR_maintenance8`), so without that extension it goes through a buffer: colour to buffer,
//! buffer to the stencil aspect (stencil buffer data is tightly packed
//! `S8_UINT`). Core Vulkan 1.0 copies, so every adapter (Pascal, RADV on the
//! Deck) takes the same path; the buffer is one device-local heap per byte
//! size, kept for the process (a 2560x1440 target needs 3.5 MiB). With it, one image copy: 268 us
//! against 338 for that target on an RTX 4090, 127 against 268 into `D32_SFLOAT_S8_UINT` (gate G26).
//! `VICTORY_STENCIL_COPY_DIRECT=0` = always through the buffer.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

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

/// `VICTORY_STENCIL_COPY_DIRECT` (on unless `0`).
fn direct_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STENCIL_COPY_DIRECT").is_none_or(|v| v != "0"))
}

/// The copies `(from, to)` that had to be left out since [`take_refused`]; kept only once somebody watches.
static REFUSED: Mutex<Vec<(vk::Image, vk::Image)>> = Mutex::new(Vec::new());
static WATCHED: AtomicBool = AtomicBool::new(false);

/// From now on [`take_refused`] tells which copies were not made (`VICTORY_STENCIL_LAZY`).
pub fn watch_refusals() {
    WATCHED.store(true, Ordering::Relaxed);
}

/// The copies `(from, to)` left out since the last call: a pass that could not be closed was open, or there was no staging heap. A
/// plane that was never written is not among them, as there was nothing to copy.
pub fn take_refused() -> Vec<(vk::Image, vk::Image)> {
    std::mem::take(&mut *REFUSED.lock())
}

fn refuse(from: vk::Image, to: vk::Image) {
    if WATCHED.load(Ordering::Relaxed) {
        REFUSED.lock().push((from, to));
    }
}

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

fn src_barrier_scope(
    src_was: vk::ImageLayout,
    src_writer: crate::target_layout::TargetWriter,
) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let (src_stage, src_access) = if src_was == L::UNDEFINED || src_writer.is_empty() {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        src_writer.src_scope()
    };
    let from = if src_was == L::UNDEFINED { L::GENERAL } else { src_was };
    (from, src_stage, src_access)
}

/// Records the copy of `src` (an `R8_UINT` colour image in `GENERAL`, written
/// by compute) into the stencil aspect of `dst` (left in `GENERAL`), over
/// `extent` at the origin. Outside a render pass only.
pub fn record(commands: &CommandBuffer<'_>, src: vk::Image, dst: vk::Image, dst_format: vk::Format, extent: (u32, u32)) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if extent.0 == 0 || extent.1 == 0 || !crate::format::aspect(dst_format).contains(vk::ImageAspectFlags::STENCIL) {
        return;
    }
    if commands.pass_is_open() {
        return refuse(src, dst);
    }
    let bytes = u64::from(extent.0) * u64::from(extent.1);
    let direct = direct_enabled() && commands.backend_device().extensions.extras.maintenance8;
    let buffer = if direct { vk::Buffer::null() } else {
        let Some(buffer) = staging(commands, bytes) else { return refuse(src, dst) };
        buffer
    };
    let (src_was, src_writer) = crate::target_layout::state_of(src);
    let (src_from, src_stage, src_access) = src_barrier_scope(src_was, src_writer);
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
    // The twin: use tracked writer stage when known; the staging buffer: the last copy read it.
    let before = [
        vk::ImageMemoryBarrier2::default()
            .image(src)
            .subresource_range(sub(vk::ImageAspectFlags::COLOR))
            .old_layout(src_from)
            .new_layout(L::GENERAL)
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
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
        .size(bytes)
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_WRITE)];
    let written = [vk::BufferMemoryBarrier2::default()
        .buffer(buffer)
        .size(bytes)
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
    if direct {
        let straight = [vk::ImageCopy::default()
            .src_subresource(layers(vk::ImageAspectFlags::COLOR))
            .dst_subresource(layers(vk::ImageAspectFlags::STENCIL))
            .extent(vk::Extent3D { width: extent.0, height: extent.1, depth: 1 })];
        // SAFETY: recording is open and no pass is; both images are live and in GENERAL, and `maintenance8`
        // (enabled) lets an `R8_UINT` colour aspect be copied into an `S8_UINT` stencil aspect.
        unsafe {
            device.cmd_pipeline_barrier2(commands.raw(), &vk::DependencyInfo::default().image_memory_barriers(&before));
            device.cmd_copy_image(commands.raw(), src, L::GENERAL, dst, L::GENERAL, &straight);
            device.cmd_pipeline_barrier2(commands.raw(), &vk::DependencyInfo::default().image_memory_barriers(&after));
        }
        crate::target_layout::set_writer(dst, L::GENERAL, crate::target_layout::TargetWriter::TRANSFER);
        return;
    }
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

/// The other way: the stencil aspect of `src` into its `R8_UINT` twin `dst` (in `GENERAL`), over `extent` at the origin. `src` keeps
/// its layout; one that was never written (`UNDEFINED`) has nothing to copy. Outside a render pass only.
pub fn record_back(commands: &CommandBuffer<'_>, src: vk::Image, src_format: vk::Format, dst: vk::Image, extent: (u32, u32)) {
    use vk::{AccessFlags2 as A, ImageAspectFlags as Aspect, ImageLayout as L, PipelineStageFlags2 as S};
    let (src_was, src_writer) = crate::target_layout::state_of(src);
    if extent.0 == 0 || extent.1 == 0 || src_was == L::UNDEFINED {
        return;
    }
    if commands.pass_is_open() {
        return refuse(src, dst);
    }
    let bytes = u64::from(extent.0) * u64::from(extent.1);
    let direct = direct_enabled() && commands.backend_device().extensions.extras.maintenance8;
    let buffer = if direct { vk::Buffer::null() } else {
        let Some(buffer) = staging(commands, bytes) else { return refuse(src, dst) };
        buffer
    };
    let layers = |aspect| vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
    let size = vk::Extent3D { width: extent.0, height: extent.1, depth: 1 };
    let region = |aspect| [vk::BufferImageCopy::default().image_subresource(layers(aspect)).image_extent(size)];
    let image = |image, aspect, from, to| {
        vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1))
            .old_layout(from)
            .new_layout(to)
    };
    let planes = crate::format::aspect(src_format);
    let (src_stage, src_access) = src_writer.src_scope();
    let shaders = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
    let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    let depth_rw = A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
    let before = [
        image(src, planes, src_was, L::GENERAL)
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ),
        // Shaders may still read the twin as it was.
        image(dst, Aspect::COLOR, L::GENERAL, L::GENERAL)
            .src_stage_mask(shaders | S::COPY)
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_WRITE),
    ];
    let after = [
        image(src, planes, L::GENERAL, src_was)
            .src_stage_mask(S::COPY)
            .dst_stage_mask(tests | shaders | S::ALL_TRANSFER)
            .dst_access_mask(depth_rw | A::SHADER_SAMPLED_READ | A::TRANSFER_READ | A::TRANSFER_WRITE),
        image(dst, Aspect::COLOR, L::GENERAL, L::GENERAL)
            .src_stage_mask(S::COPY)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(shaders | S::COPY)
            .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ),
    ];
    let staged = |from, to, src_access, dst_access| {
        [vk::BufferMemoryBarrier2::default()
            .buffer(buffer)
            .size(bytes)
            .src_stage_mask(from)
            .src_access_mask(src_access)
            .dst_stage_mask(to)
            .dst_access_mask(dst_access)]
    };
    let device = commands.device();
    let cb = commands.raw();
    // SAFETY: recording is open and no pass is; both images are live and in GENERAL between the barriers. `maintenance8`
    // (enabled) allows the direct copy; without it the buffer holds `bytes`, one a texel, and has both transfer usages.
    unsafe {
        if direct {
            let straight = [vk::ImageCopy::default()
                .src_subresource(layers(Aspect::STENCIL))
                .dst_subresource(layers(Aspect::COLOR))
                .extent(size)];
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&before));
            device.cmd_copy_image(cb, src, L::GENERAL, dst, L::GENERAL, &straight);
        } else {
            let reuse = staged(S::COPY, S::COPY, A::TRANSFER_READ | A::TRANSFER_WRITE, A::TRANSFER_WRITE);
            let filled = staged(S::COPY, S::COPY, A::TRANSFER_WRITE, A::TRANSFER_READ);
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&before).buffer_memory_barriers(&reuse));
            device.cmd_copy_image_to_buffer(cb, src, L::GENERAL, buffer, &region(Aspect::STENCIL));
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&filled));
            device.cmd_copy_buffer_to_image(cb, buffer, dst, L::GENERAL, &region(Aspect::COLOR));
        }
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&after));
    }
    crate::target_layout::set_writer(dst, L::GENERAL, crate::target_layout::TargetWriter::TRANSFER);
}

#[cfg(test)]
mod tests {
    use super::src_barrier_scope;

    #[test]
    fn refused_copies_are_kept_only_for_a_watcher() {
        use ash::vk::Handle as _;
        let image = ash::vk::Image::from_raw;
        super::refuse(image(1), image(2));
        assert!(super::take_refused().is_empty());
        super::watch_refusals();
        super::refuse(image(1), image(2));
        assert_eq!(super::take_refused(), [(image(1), image(2))]);
        assert!(super::take_refused().is_empty());
    }

    use crate::target_layout::TargetWriter;
    use ash::vk;

    #[test]
    fn src_barrier_scope_narrows_known_compute_writer_and_falls_back_when_unknown() {
        let (from, stage, access) = src_barrier_scope(vk::ImageLayout::GENERAL, TargetWriter::COMPUTE);
        assert_eq!(from, vk::ImageLayout::GENERAL);
        assert_eq!(stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(access, vk::AccessFlags2::SHADER_WRITE);

        let (from, stage, access) = src_barrier_scope(vk::ImageLayout::UNDEFINED, TargetWriter::NONE);
        assert_eq!(from, vk::ImageLayout::GENERAL);
        assert_eq!(stage, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(access, vk::AccessFlags2::MEMORY_WRITE);
    }
}
