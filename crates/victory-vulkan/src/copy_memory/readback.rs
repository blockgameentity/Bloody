//! Image-to-buffer readback recording (`vkCmdCopyImageToBuffer`).

use super::{ImageToBuffer, region, regions, writer_after_read_back};
use crate::command::{Barrier, CommandBuffer};
use ash::vk;

/// Like [`record_to_buffer`], but under `VICTORY_BARRIER_TIGHT_V2=1` routes the
/// `pre` image barrier and `post` memory barrier through `pending` so adjacent
/// barriers before and after the readback merge into one `vkCmdPipelineBarrier2`.
pub(crate) fn record_to_buffer_into(
    commands: &CommandBuffer<'_>,
    r: &ImageToBuffer,
    pending: &mut crate::stream_opt::PendingBarriers,
    coalesce: bool,
) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if !crate::command::barrier_tight_v2::enabled() {
        pending.flush(commands);
        record_to_buffer(commands, r);
        return;
    }
    if commands.pass_is_open() {
        pending.flush(commands);
        return;
    }
    let (was, writer) = crate::target_layout::state_of(r.image);
    let (src_stage, src_access) = if was == L::UNDEFINED {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        writer.src_scope()
    };
    let pre = Barrier::Image {
        image: r.image,
        aspect: crate::format::aspect(r.format),
        from: if was == L::UNDEFINED { L::GENERAL } else { was },
        to: L::GENERAL,
        src: src_stage,
        dst: S::ALL_TRANSFER,
        src_access,
        dst_access: A::TRANSFER_READ,
    };
    let merged_pre = !pending.is_empty();
    pending.push_slice(commands, &[pre], coalesce);
    pending.flush(commands);
    if merged_pre {
        crate::command::barrier_tight_v2::note_copy_merged();
    }
    crate::target_layout::set_writer(r.image, L::GENERAL, writer_after_read_back(was, writer));
    let single;
    let owned;
    let regions: &[vk::BufferImageCopy] = if r.grid.0 == 0 || r.grid.1 == 0 {
        single = [region(r)];
        &single
    } else {
        owned = regions(r);
        &owned
    };
    // SAFETY: recording is open outside a pass, the image is in `GENERAL`
    // (the barrier above), `buffer` is an import of the title's memory made
    // with `TRANSFER_DST` (the caller found it with `device_span`), and the
    // region borrows for the call.
    unsafe {
        commands.device().cmd_copy_image_to_buffer(
            commands.raw(),
            r.image,
            L::GENERAL,
            r.buffer,
            regions,
        )
    };
    let mut dst_stage = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | S::DRAW_INDIRECT
        | S::ALL_TRANSFER
        | S::HOST;
    if commands
        .backend_device()
        .extensions
        .ray_tracing
        .ray_tracing_pipeline
    {
        dst_stage |= S::RAY_TRACING_SHADER_KHR;
    }
    let post = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
    };
    pending.push_slice(commands, &[post], coalesce);
    crate::command::barrier_tight_v2::note_copy_merged();
}

/// Records the read back. The image is taken as the GPU left it (a
/// never-recorded one counts as `GENERAL`, as in [`crate::copy_region`]) and
/// stays in `GENERAL`, the layout a title's target is sampled in.
pub fn record_to_buffer(commands: &CommandBuffer<'_>, r: &ImageToBuffer) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if commands.pass_is_open() {
        return;
    }
    let (was, writer) = crate::target_layout::state_of(r.image);
    let (src_stage, src_access) = if was == L::UNDEFINED {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        writer.src_scope()
    };
    commands.barrier(&[Barrier::Image {
        image: r.image,
        aspect: crate::format::aspect(r.format),
        from: if was == L::UNDEFINED { L::GENERAL } else { was },
        to: L::GENERAL,
        src: src_stage,
        dst: S::ALL_TRANSFER,
        src_access,
        dst_access: A::TRANSFER_READ,
    }]);
    crate::target_layout::set_writer(r.image, L::GENERAL, writer_after_read_back(was, writer));
    let single;
    let owned;
    let regions: &[vk::BufferImageCopy] = if r.grid.0 == 0 || r.grid.1 == 0 {
        single = [region(r)];
        &single
    } else {
        owned = regions(r);
        &owned
    };
    // SAFETY: recording is open outside a pass, the image is in `GENERAL`
    // (the barrier above), `buffer` is an import of the title's memory made
    // with `TRANSFER_DST` (the caller found it with `device_span`), and the
    // region borrows for the call.
    unsafe {
        commands.device().cmd_copy_image_to_buffer(
            commands.raw(),
            r.image,
            L::GENERAL,
            r.buffer,
            regions,
        )
    };
    let mut dst_stage = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | S::DRAW_INDIRECT
        | S::ALL_TRANSFER
        | S::HOST;
    if commands
        .backend_device()
        .extensions
        .ray_tracing
        .ray_tracing_pipeline
    {
        dst_stage |= S::RAY_TRACING_SHADER_KHR;
    }
    commands.barrier(&[Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
    }]);
}
