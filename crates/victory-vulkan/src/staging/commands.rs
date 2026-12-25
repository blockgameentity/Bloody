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

/// Records the copies `region` (each from `buffer` into one level of `image`,
/// which is in `from`) on `cb`, ending in `to_layout`. One barrier pair for
/// all of them: a texture's levels travel together.
///
/// When `transfer_only` is `true`, the image is freshly `UNDEFINED` and
/// uploaded on the async transfer queue, so only transfer-queue-valid stages
/// and accesses (`NONE -> ALL_TRANSFER -> NONE`) are used and cross-queue
/// visibility is established by the staging timeline semaphore.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    device: &Device,
    cb: vk::CommandBuffer,
    image: &Image,
    from: vk::ImageLayout,
    to_layout: vk::ImageLayout,
    region: &[vk::BufferImageCopy],
    buffer: vk::Buffer,
    transfer_only: bool,
) -> Result<(), String> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(image.aspects())
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS);
    let mut commands = CommandBuffer::adopt(device, cb);
    commands.begin()?;
    let dev = commands.device();
    let sync2 = device.extensions.synchronization2;
    let ray_tracing = device.extensions.ray_tracing.ray_tracing_pipeline;
    if sync2 {
        barrier2(
            dev,
            cb,
            image,
            range,
            from,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            true,
            transfer_only,
            ray_tracing,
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
            transfer_only,
            ray_tracing,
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
            region,
        )
    };
    if sync2 {
        barrier2(
            dev,
            cb,
            image,
            range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            to_layout,
            false,
            transfer_only,
            ray_tracing,
        );
    } else {
        barrier1(
            dev,
            cb,
            image,
            range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            to_layout,
            false,
            transfer_only,
            ray_tracing,
        );
    }
    commands.end()
}

/// Computes `(src_stage, dst_stage, src_access, dst_access)` for a standalone
/// `synchronization2` layout transition on the graphics queue.
fn transition2_masks(
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    ray_tracing: bool,
) -> (
    vk::PipelineStageFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::AccessFlags2,
) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let src_access = if from == L::UNDEFINED {
        A::NONE
    } else {
        ALL_WRITES
    };
    let shaders = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | if ray_tracing {
            S::RAY_TRACING_SHADER_KHR
        } else {
            S::NONE
        };
    let (dst_stage, dst_access) = match to {
        L::SHADER_READ_ONLY_OPTIMAL => (shaders, A::SHADER_READ | A::INPUT_ATTACHMENT_READ),
        L::READ_ONLY_OPTIMAL => (
            shaders,
            A::SHADER_READ | A::INPUT_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        L::GENERAL => (shaders | S::ALL_TRANSFER, ALL_READS | ALL_WRITES),
        L::COLOR_ATTACHMENT_OPTIMAL => (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        ),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_READ),
        L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
        _ => (S::ALL_COMMANDS, ALL_READS | ALL_WRITES),
    };
    (S::ALL_COMMANDS, dst_stage, src_access, dst_access)
}

/// Version-1 spelling of [`transition2_masks`].
fn transition1_masks(
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    ray_tracing: bool,
) -> (
    vk::PipelineStageFlags,
    vk::PipelineStageFlags,
    vk::AccessFlags,
    vk::AccessFlags,
) {
    use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
    let src_access = if from == L::UNDEFINED {
        A::empty()
    } else {
        A::MEMORY_WRITE
    };
    let shaders = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | if ray_tracing {
            S::RAY_TRACING_SHADER_KHR
        } else {
            S::empty()
        };
    let (dst_stage, dst_access) = match to {
        L::SHADER_READ_ONLY_OPTIMAL => (shaders, A::SHADER_READ | A::INPUT_ATTACHMENT_READ),
        L::READ_ONLY_OPTIMAL => (
            shaders,
            A::SHADER_READ | A::INPUT_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        L::GENERAL => (
            shaders | S::TRANSFER,
            A::MEMORY_READ | A::MEMORY_WRITE,
        ),
        L::COLOR_ATTACHMENT_OPTIMAL => (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        ),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        L::TRANSFER_SRC_OPTIMAL => (S::TRANSFER, A::TRANSFER_READ),
        L::TRANSFER_DST_OPTIMAL => (S::TRANSFER, A::TRANSFER_WRITE),
        _ => (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
    };
    (S::ALL_COMMANDS, dst_stage, src_access, dst_access)
}

/// Records a standalone layout transition for `image` (`from -> to`) on `cb`,
/// synchronizing all prior GPU writes and making it visible to the destination
/// layout's consumer stages on the graphics queue.
pub(super) fn record_transition(
    device: &Device,
    cb: vk::CommandBuffer,
    image: &Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> Result<(), String> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(image.aspects())
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS);
    let mut commands = CommandBuffer::adopt(device, cb);
    commands.begin()?;
    let dev = commands.device();
    let ray_tracing = device.extensions.ray_tracing.ray_tracing_pipeline;
    if device.extensions.synchronization2 {
        let (src_stage, dst_stage, src_access, dst_access) =
            transition2_masks(from, to, ray_tracing);
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .dst_stage_mask(dst_stage)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.handle())
            .subresource_range(range)];
        let info = vk::DependencyInfo::default().image_memory_barriers(&barrier);
        // SAFETY: recording is open and `synchronization2` is enabled.
        unsafe { dev.cmd_pipeline_barrier2(cb, &info) };
    } else {
        let (src_stage, dst_stage, src_access, dst_access) =
            transition1_masks(from, to, ray_tracing);
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.handle())
            .subresource_range(range)];
        // SAFETY: recording is open.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            )
        };
    }
    commands.end()
}

/// Computes `(src_stage, dst_stage, src_access, dst_access)` for the opening
/// or closing `synchronization2` barrier around a staged `CopyBufferToImage`.
fn barrier2_masks(
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    opening: bool,
    transfer_only: bool,
    ray_tracing: bool,
) -> (
    vk::PipelineStageFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::AccessFlags2,
) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let shaders = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | if ray_tracing {
            S::RAY_TRACING_SHADER_KHR
        } else {
            S::NONE
        };
    match (opening, transfer_only) {
        (true, true) => (S::NONE, S::COPY, A::NONE, A::TRANSFER_WRITE),
        (false, true) => (S::COPY, S::NONE, A::TRANSFER_WRITE, A::NONE),
        (true, false) => (
            S::ALL_COMMANDS,
            S::COPY,
            if from == L::UNDEFINED {
                A::NONE
            } else {
                ALL_WRITES
            },
            A::TRANSFER_WRITE,
        ),
        (false, false) => {
            let (dst, dst_access) = match to {
                L::SHADER_READ_ONLY_OPTIMAL => (shaders, A::SHADER_READ | A::INPUT_ATTACHMENT_READ),
                L::READ_ONLY_OPTIMAL => (
                    shaders,
                    A::SHADER_READ | A::INPUT_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_READ,
                ),
                L::GENERAL => (shaders | S::ALL_TRANSFER, ALL_READS | ALL_WRITES),
                L::COLOR_ATTACHMENT_OPTIMAL => (
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
                ),
                L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                    S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                    A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
                L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_READ),
                L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
                _ => (S::ALL_COMMANDS, ALL_READS),
            };
            (S::COPY, dst, A::TRANSFER_WRITE, dst_access)
        }
    }
}

/// `opening`: before the copy (everything earlier -> the transfer), else
/// after it (the transfer -> consumer stages for `to`).
#[allow(clippy::too_many_arguments)]
fn barrier2(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: &Image,
    range: vk::ImageSubresourceRange,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    opening: bool,
    transfer_only: bool,
    ray_tracing: bool,
) {
    let (src, dst, src_access, dst_access) =
        barrier2_masks(from, to, opening, transfer_only, ray_tracing);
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

/// The version-1 spelling of [`barrier2_masks`].
fn barrier1_masks(
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    opening: bool,
    transfer_only: bool,
    ray_tracing: bool,
) -> (
    vk::PipelineStageFlags,
    vk::PipelineStageFlags,
    vk::AccessFlags,
    vk::AccessFlags,
) {
    use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
    let shaders = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | if ray_tracing {
            S::RAY_TRACING_SHADER_KHR
        } else {
            S::empty()
        };
    match (opening, transfer_only) {
        (true, true) => (S::TOP_OF_PIPE, S::TRANSFER, A::empty(), A::TRANSFER_WRITE),
        (false, true) => (S::TRANSFER, S::BOTTOM_OF_PIPE, A::TRANSFER_WRITE, A::empty()),
        (true, false) => (
            S::ALL_COMMANDS,
            S::TRANSFER,
            if from == L::UNDEFINED {
                A::empty()
            } else {
                A::MEMORY_WRITE
            },
            A::TRANSFER_WRITE,
        ),
        (false, false) => {
            let (dst, dst_access) = match to {
                L::SHADER_READ_ONLY_OPTIMAL => (shaders, A::SHADER_READ | A::INPUT_ATTACHMENT_READ),
                L::READ_ONLY_OPTIMAL => (
                    shaders,
                    A::SHADER_READ | A::INPUT_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_READ,
                ),
                L::GENERAL => (shaders | S::TRANSFER, A::MEMORY_READ | A::MEMORY_WRITE),
                L::COLOR_ATTACHMENT_OPTIMAL => (
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
                ),
                L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                    S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                    A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
                L::TRANSFER_SRC_OPTIMAL => (S::TRANSFER, A::TRANSFER_READ),
                L::TRANSFER_DST_OPTIMAL => (S::TRANSFER, A::TRANSFER_WRITE),
                _ => (
                    S::ALL_COMMANDS,
                    A::MEMORY_READ | A::SHADER_READ | A::TRANSFER_READ,
                ),
            };
            (S::TRANSFER, dst, A::TRANSFER_WRITE, dst_access)
        }
    }
}

/// The version-1 spelling of [`barrier2`].
#[allow(clippy::too_many_arguments)]
fn barrier1(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: &Image,
    range: vk::ImageSubresourceRange,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    opening: bool,
    transfer_only: bool,
    ray_tracing: bool,
) {
    let (src, dst, src_access, dst_access) =
        barrier1_masks(from, to, opening, transfer_only, ray_tracing);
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

#[cfg(test)]
mod tests {
    use super::*;
    use vk::{AccessFlags as A1, AccessFlags2 as A2, ImageLayout as L, PipelineStageFlags as S1, PipelineStageFlags2 as S2};

    #[test]
    fn staged_closing_barriers_narrow_known_layouts_and_include_rt_only_when_enabled() {
        let sro_no_rt = barrier2_masks(L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, false, false, false);
        assert_eq!(sro_no_rt.0, S2::COPY);
        assert_eq!(sro_no_rt.1, S2::ALL_GRAPHICS | S2::COMPUTE_SHADER);
        assert!(!sro_no_rt.1.contains(S2::ALL_COMMANDS));
        assert_eq!(sro_no_rt.2, A2::TRANSFER_WRITE);
        assert_eq!(sro_no_rt.3, A2::SHADER_READ | A2::INPUT_ATTACHMENT_READ);

        let ro_rt = barrier2_masks(L::TRANSFER_DST_OPTIMAL, L::READ_ONLY_OPTIMAL, false, false, true);
        assert_eq!(
            ro_rt.1,
            S2::ALL_GRAPHICS | S2::COMPUTE_SHADER | S2::RAY_TRACING_SHADER_KHR
        );
        assert!(ro_rt.3.contains(A2::DEPTH_STENCIL_ATTACHMENT_READ));

        let general = barrier2_masks(L::TRANSFER_DST_OPTIMAL, L::GENERAL, false, false, false);
        assert_eq!(general.1, S2::ALL_GRAPHICS | S2::COMPUTE_SHADER | S2::ALL_TRANSFER);
        assert!(!general.1.contains(S2::ALL_COMMANDS));
        assert_eq!(general.3, ALL_READS | ALL_WRITES);

        let color_dst = barrier2_masks(L::TRANSFER_DST_OPTIMAL, L::COLOR_ATTACHMENT_OPTIMAL, false, false, false);
        assert_eq!(color_dst.1, S2::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(color_dst.3, A2::COLOR_ATTACHMENT_READ | A2::COLOR_ATTACHMENT_WRITE);

        let other = barrier2_masks(L::TRANSFER_DST_OPTIMAL, L::PRESENT_SRC_KHR, false, false, false);
        assert_eq!(other.1, S2::ALL_COMMANDS);

        let sro1 = barrier1_masks(L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, false, false, true);
        assert_eq!(sro1.0, S1::TRANSFER);
        assert_eq!(sro1.1, S1::ALL_GRAPHICS | S1::COMPUTE_SHADER | S1::RAY_TRACING_SHADER_KHR);
        assert_eq!(sro1.3, A1::SHADER_READ | A1::INPUT_ATTACHMENT_READ);

        let gen1 = barrier1_masks(L::TRANSFER_DST_OPTIMAL, L::GENERAL, false, false, false);
        assert_eq!(gen1.1, S1::ALL_GRAPHICS | S1::COMPUTE_SHADER | S1::TRANSFER);
        assert_eq!(gen1.3, A1::MEMORY_READ | A1::MEMORY_WRITE);
    }

    #[test]
    fn staged_opening_and_transition_barriers_skip_src_access_from_undefined() {
        let open_undef = barrier2_masks(L::UNDEFINED, L::TRANSFER_DST_OPTIMAL, true, false, false);
        assert_eq!(open_undef, (S2::ALL_COMMANDS, S2::COPY, A2::NONE, A2::TRANSFER_WRITE));

        let open_gen = barrier2_masks(L::GENERAL, L::TRANSFER_DST_OPTIMAL, true, false, false);
        assert_eq!(open_gen, (S2::ALL_COMMANDS, S2::COPY, ALL_WRITES, A2::TRANSFER_WRITE));

        let xfer_open = barrier2_masks(L::UNDEFINED, L::TRANSFER_DST_OPTIMAL, true, true, false);
        assert_eq!(xfer_open, (S2::NONE, S2::COPY, A2::NONE, A2::TRANSFER_WRITE));

        let xfer_close = barrier2_masks(L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, false, true, false);
        assert_eq!(xfer_close, (S2::COPY, S2::NONE, A2::TRANSFER_WRITE, A2::NONE));

        let tr_undef = transition2_masks(L::UNDEFINED, L::SHADER_READ_ONLY_OPTIMAL, false);
        assert_eq!(tr_undef.0, S2::ALL_COMMANDS);
        assert_eq!(tr_undef.1, S2::ALL_GRAPHICS | S2::COMPUTE_SHADER);
        assert_eq!(tr_undef.2, A2::NONE);
        assert_eq!(tr_undef.3, A2::SHADER_READ | A2::INPUT_ATTACHMENT_READ);

        let tr_gen = transition2_masks(L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL, true);
        assert_eq!(
            tr_gen.1,
            S2::ALL_GRAPHICS | S2::COMPUTE_SHADER | S2::ALL_TRANSFER | S2::RAY_TRACING_SHADER_KHR
        );
        assert_eq!(tr_gen.2, ALL_WRITES);
        assert_eq!(tr_gen.3, ALL_READS | ALL_WRITES);

        let tr_xfer_src = transition2_masks(L::GENERAL, L::TRANSFER_SRC_OPTIMAL, false);
        assert_eq!(tr_xfer_src.1, S2::ALL_TRANSFER);
        assert_eq!(tr_xfer_src.3, A2::TRANSFER_READ);

        let tr_other = transition2_masks(L::GENERAL, L::PRESENT_SRC_KHR, false);
        assert_eq!(tr_other.1, S2::ALL_COMMANDS);

        let tr1 = transition1_masks(L::UNDEFINED, L::GENERAL, false);
        assert_eq!(tr1.0, S1::ALL_COMMANDS);
        assert_eq!(tr1.1, S1::ALL_GRAPHICS | S1::COMPUTE_SHADER | S1::TRANSFER);
        assert_eq!(tr1.2, A1::empty());
        assert_eq!(tr1.3, A1::MEMORY_READ | A1::MEMORY_WRITE);
    }
}
