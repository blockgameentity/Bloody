//! The commands of one staged copy: transition to a transfer destination,
//! `vkCmdCopyBufferToImage`, transition to sampled.
//!
//! Both barriers cover every mip and layer of the image (a title's texture
//! has a mip chain and the lists that sample it expect one layout).
//!
//! * The first one's source is `ALL_COMMANDS`: whatever is on the queue
//!   before this (a draw still sampling the image, the previous owner of its
//!   memory) finishes first. That is the GPU-side wait that host copy could
//!   not make.
//! * The second one's destination is `ALL_COMMANDS` with every read access:
//!   the synchronization scope of a pipeline barrier includes every command
//!   that comes later *in submission order*, so every later submission on
//!   the queue (the title's, which can only name the image after this
//!   returns) sees the finished image. No semaphore is needed between the
//!   two on a single queue.
//!
//! A device without `synchronization2` takes the version-1 barriers (the same
//! dependencies, spelled with the 32-bit masks).

use ash::vk;

use crate::command::{ALL_READS, ALL_WRITES, CommandBuffer};
use crate::device::Device;
use crate::image::Image;

use super::plan::{self, Plan};

/// Records the copy of `plan` from `buffer` at `offset` into `sub` of `image`
/// (which is in `from`) on `cb`, ending with the image sampled-readable.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    device: &Device,
    cb: vk::CommandBuffer,
    image: &Image,
    from: vk::ImageLayout,
    sub: (u32, u32),
    plan: &Plan,
    buffer: vk::Buffer,
    offset: u64,
) -> Result<(), String> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(image.aspects())
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS);
    let mut commands = CommandBuffer::adopt(device, cb);
    commands.begin()?;
    let region = [plan::region(plan, offset, image.format(), sub)];
    let dev = commands.device();
    let sync2 = device.extensions.synchronization2;
    if sync2 {
        barrier2(
            dev,
            cb,
            image,
            range,
            from,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            true,
        );
    } else {
        barrier1(
            dev,
            cb,
            image,
            range,
            from,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            true,
        );
    }
    // SAFETY: recording is open; the image is made with `TRANSFER_DST` and is
    // in that layout now; `buffer` is a staging buffer (`TRANSFER_SRC`) whose
    // range holds the rows; the region borrows for the call.
    unsafe {
        dev.cmd_copy_buffer_to_image(
            cb,
            buffer,
            image.handle(),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        )
    };
    if sync2 {
        barrier2(
            dev,
            cb,
            image,
            range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            false,
        );
    } else {
        barrier1(
            dev,
            cb,
            image,
            range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            false,
        );
    }
    commands.end()
}

/// `opening`: before the copy (everything earlier -> the transfer), else
/// after it (the transfer -> everything later).
fn barrier2(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: &Image,
    range: vk::ImageSubresourceRange,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    opening: bool,
) {
    use vk::PipelineStageFlags2 as S;
    let (src, dst, src_access, dst_access) = if opening {
        (
            S::ALL_COMMANDS,
            S::ALL_TRANSFER,
            ALL_WRITES,
            vk::AccessFlags2::TRANSFER_WRITE,
        )
    } else {
        (
            S::ALL_TRANSFER,
            S::ALL_COMMANDS,
            vk::AccessFlags2::TRANSFER_WRITE,
            ALL_READS,
        )
    };
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src)
        .dst_stage_mask(dst)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image.handle())
        .subresource_range(range)];
    let info = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    // SAFETY: recording is open and `synchronization2` is enabled (the caller
    // checked); the arrays borrow for the call.
    unsafe { dev.cmd_pipeline_barrier2(cb, &info) };
}

/// The version-1 spelling of [`barrier2`].
fn barrier1(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: &Image,
    range: vk::ImageSubresourceRange,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    opening: bool,
) {
    use vk::PipelineStageFlags as S;
    let (src, dst, src_access, dst_access) = if opening {
        (
            S::ALL_COMMANDS,
            S::TRANSFER,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
        )
    } else {
        (
            S::TRANSFER,
            S::ALL_COMMANDS,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ
                | vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::TRANSFER_READ,
        )
    };
    let barrier = [vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image.handle())
        .subresource_range(range)];
    // SAFETY: recording is open; the arrays borrow for the call.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barrier,
        )
    };
}
