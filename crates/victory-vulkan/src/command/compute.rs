//! Compute-queue eligibility checks and barrier sanitization for dedicated
//! `VK_QUEUE_COMPUTE_BIT` (non-graphics) Vulkan queues.
//!
//! A D3D12 `COMPUTE` queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`) is routed to
//! [`Device::compute_queue`](crate::device::Device::compute_queue) only when
//! every command in its submitted streams is legal on a compute+transfer-only
//! queue family. Barriers carrying graphics-only stage or access masks (for
//! example `ALL_WRITES` or `ALL_SHADING` from generic D3D12 barrier helpers)
//! are sanitized to compute-queue-valid masks so `vkCmdPipelineBarrier2` never
//! emits a VUID on family 2.

use std::borrow::Cow;

use ash::vk;

use super::Barrier;
use crate::stream::{Command, Stream};

/// Pipeline stages valid on a `COMPUTE | TRANSFER` queue family (no `GRAPHICS`).
const COMPUTE_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw()
        | vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw()
        | vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw()
        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw()
        | vk::PipelineStageFlags2::COPY.as_raw()
        | vk::PipelineStageFlags2::CLEAR.as_raw()
        | vk::PipelineStageFlags2::HOST.as_raw()
        | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
);

/// Access flags valid on a `COMPUTE | TRANSFER` queue family (no `GRAPHICS`).
const COMPUTE_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()
        | vk::AccessFlags2::UNIFORM_READ.as_raw()
        | vk::AccessFlags2::SHADER_READ.as_raw()
        | vk::AccessFlags2::SHADER_WRITE.as_raw()
        | vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_READ.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
        | vk::AccessFlags2::HOST_READ.as_raw()
        | vk::AccessFlags2::HOST_WRITE.as_raw()
        | vk::AccessFlags2::MEMORY_READ.as_raw()
        | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);

const SHADER_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::UNIFORM_READ.as_raw()
        | vk::AccessFlags2::SHADER_READ.as_raw()
        | vk::AccessFlags2::SHADER_WRITE.as_raw()
        | vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
);

const TRANSFER_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
);

const HOST_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::HOST_READ.as_raw() | vk::AccessFlags2::HOST_WRITE.as_raw(),
);

fn is_compute_image_layout(layout: vk::ImageLayout) -> bool {
    matches!(
        layout,
        vk::ImageLayout::UNDEFINED
            | vk::ImageLayout::GENERAL
            | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            | vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            | vk::ImageLayout::TRANSFER_DST_OPTIMAL
            | vk::ImageLayout::READ_ONLY_OPTIMAL
    )
}

/// What a command means for a compute-only queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// Legal there (or records nothing at all: `DispatchHint`).
    Legal,
    /// Graphics state that no command of a list without draws and passes reads: left out of the recording.
    /// Illegal to record there, harmless to drop (a list with a draw or a pass has a `Graphics` command too).
    State,
    /// Graphics work: the list stays on the graphics queue.
    Graphics,
}

fn class(command: &Command) -> Class {
    let compute_point = |point: vk::PipelineBindPoint| if point == vk::PipelineBindPoint::COMPUTE { Class::Legal } else { Class::State };
    match command {
        Command::Barrier(barriers) => {
            let ok = barriers.iter().all(|b| match b {
                Barrier::Image { from, to, .. } => is_compute_image_layout(*from) && is_compute_image_layout(*to),
                Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => true,
            });
            if ok { Class::Legal } else { Class::Graphics }
        }
        Command::BindPipeline { point, .. }
        | Command::SetDescriptorOffsets { point, .. }
        | Command::BindDescriptorSets { point, .. }
        | Command::PushDescriptorBuffer { point, .. } => compute_point(*point),
        Command::PushConstants { .. }
        | Command::DispatchHint(_)
        | Command::BindHeaps(_)
        | Command::Dispatch { .. }
        | Command::DispatchIndirect { .. }
        | Command::CopyBuffer { .. }
        | Command::CopyBufferToImage { .. }
        | Command::CopyImage { .. }
        | Command::CopyImageRegion(_)
        | Command::CopyMemory(_)
        | Command::Accel(_)
        | Command::Ambient(_)
        | Command::CopyImageToBuffer(_)
        | Command::ClearColorImage { .. }
        | Command::BeginConditional { .. }
        | Command::EndConditional
        | Command::ResetQueries { .. }
        | Command::WriteTimestamp { .. }
        | Command::CopyQueryResults { .. } => Class::Legal,
        Command::SetViewport(_)
        | Command::SetScissor(_)
        | Command::SetStencilReference(_)
        | Command::Dynamic(_)
        | Command::BindVertexBuffers { .. }
        | Command::BindIndexBuffer { .. } => Class::State,
        Command::BeginRendering { .. }
        | Command::EndRendering
        | Command::BeginTarget { .. }
        | Command::ClearTarget { .. }
        | Command::CopyDepthFromImage(_)
        | Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasks { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. }
        | Command::BeginQuery { .. }
        | Command::EndQuery { .. } => Class::Graphics,
    }
}

/// Returns `true` when every command in `stream` can legally execute on a
/// compute-only (`VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT`) queue.
pub fn stream_is_compute_eligible(stream: &Stream) -> bool {
    stream.commands().iter().all(|c| class(c) != Class::Graphics)
}

/// The first command of `streams` that keeps them on the graphics queue, by name (for the counters).
pub fn first_graphics_command(streams: &[Stream]) -> Option<&'static str> {
    streams.iter().flat_map(|s| s.commands().iter()).find(|c| class(c) == Class::Graphics).map(crate::stream::name_of)
}

/// Returns `true` when every stream in `streams` can legally execute on a
/// compute-only queue.
pub fn streams_are_compute_eligible(streams: &[Stream]) -> bool {
    streams.iter().all(stream_is_compute_eligible)
}

fn sanitize_stage_and_access(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    is_src: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let mut s = stage & COMPUTE_STAGES;
    if !stage.is_empty() && s.is_empty() {
        s = vk::PipelineStageFlags2::ALL_COMMANDS;
        crate::barrier_ask::note_sanitize_all(is_src);
    }
    let a = access & COMPUTE_ACCESS;
    if !s.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
        if a.intersects(SHADER_ACCESS) {
            s |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        }
        if a.intersects(TRANSFER_ACCESS)
            && !s.intersects(
                vk::PipelineStageFlags2::ALL_TRANSFER
                    | vk::PipelineStageFlags2::COPY
                    | vk::PipelineStageFlags2::CLEAR,
            )
        {
            s |= vk::PipelineStageFlags2::ALL_TRANSFER;
        }
        if a.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ) {
            s |= vk::PipelineStageFlags2::DRAW_INDIRECT;
        }
        if a.intersects(HOST_ACCESS) {
            s |= vk::PipelineStageFlags2::HOST;
        }
    }
    (s, a)
}

/// Strips graphics-only stage and access flags from `barrier` so it is valid
/// on a compute+transfer-only Vulkan queue family without VUIDs.
pub fn sanitize_barrier_for_compute(barrier: Barrier) -> Barrier {
    match barrier {
        Barrier::Memory {
            src_access,
            dst_access,
        } => Barrier::Memory {
            src_access: src_access & COMPUTE_ACCESS,
            dst_access: dst_access & COMPUTE_ACCESS,
        },
        Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        } => {
            let (src_stage, src_access) = sanitize_stage_and_access(src_stage, src_access, true);
            let (dst_stage, dst_access) = sanitize_stage_and_access(dst_stage, dst_access, false);
            Barrier::MemoryScoped {
                src_stage,
                dst_stage,
                src_access,
                dst_access,
            }
        }
        Barrier::Image {
            image,
            aspect,
            from,
            to,
            src,
            dst,
            src_access,
            dst_access,
        } => {
            let (src, src_access) = sanitize_stage_and_access(src, src_access, true);
            let (dst, dst_access) = sanitize_stage_and_access(dst, dst_access, false);
            Barrier::Image {
                image,
                aspect,
                from,
                to,
                src,
                dst,
                src_access,
                dst_access,
            }
        }
    }
}

fn barrier_needs_sanitize(barrier: &Barrier) -> bool {
    match *barrier {
        Barrier::Memory {
            src_access,
            dst_access,
        } => !(src_access & !COMPUTE_ACCESS).is_empty() || !(dst_access & !COMPUTE_ACCESS).is_empty(),
        Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        } => {
            !(src_stage & !COMPUTE_STAGES).is_empty()
                || !(dst_stage & !COMPUTE_STAGES).is_empty()
                || !(src_access & !COMPUTE_ACCESS).is_empty()
                || !(dst_access & !COMPUTE_ACCESS).is_empty()
        }
        Barrier::Image {
            src,
            dst,
            src_access,
            dst_access,
            ..
        } => {
            !(src & !COMPUTE_STAGES).is_empty()
                || !(dst & !COMPUTE_STAGES).is_empty()
                || !(src_access & !COMPUTE_ACCESS).is_empty()
                || !(dst_access & !COMPUTE_ACCESS).is_empty()
        }
    }
}

/// Returns `stream` borrowed unchanged when it is already compute-queue-clean, or an owned copy with
/// sanitized barriers and without graphics state otherwise. Barriers the recorder adds itself (indirect
/// clamp, title-barrier plans) are cleaned as they are written, `CommandBuffer::barrier`.
pub fn sanitize_stream_for_compute(stream: &Stream) -> Cow<'_, Stream> {
    let needs = stream.commands().iter().any(|cmd| match cmd {
        Command::Barrier(barriers) => barriers.iter().any(barrier_needs_sanitize),
        _ => class(cmd) == Class::State,
    });
    if !needs {
        return Cow::Borrowed(stream);
    }
    stream.note_replaced();
    let mut out = Stream::new();
    for cmd in stream.commands() {
        match cmd {
            Command::Barrier(barriers) => {
                let clean: Vec<Barrier> = barriers
                    .iter()
                    .copied()
                    .map(sanitize_barrier_for_compute)
                    .collect();
                out.barrier(clean);
            }
            other if class(other) == Class::State => {}
            other => out.push(other.clone()),
        }
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::{ALL_READS, ALL_WRITES};
    use crate::stream::handles;

    #[test]
    fn compute_eligibility_accepts_compute_copy_barriers_and_rejects_graphics() {
        let mut ok = Stream::new();
        ok.push(Command::unbind(handles::compute()));
        ok.push(Command::Dispatch { x: 8, y: 4, z: 1 });
        ok.barrier(vec![Barrier::Memory {
            src_access: ALL_WRITES,
            dst_access: ALL_READS | ALL_WRITES,
        }]);
        ok.push(Command::CopyBuffer {
            src: vk::Buffer::null(),
            src_offset: 0,
            dst: vk::Buffer::null(),
            dst_offset: 0,
            size: 64,
        });
        assert!(stream_is_compute_eligible(&ok));

        // Graphics draw disqualifies the stream.
        let mut with_draw = ok.clone();
        with_draw.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        assert!(!stream_is_compute_eligible(&with_draw));

        // BeginTarget disqualifies the stream.
        let mut with_target = Stream::new();
        with_target.push(Command::BeginTarget {
            color: Vec::new(),
            depth: None,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            clear: [0.0; 4],
        });
        assert!(!stream_is_compute_eligible(&with_target));

        // Graphics state alone does not: it is left out of the recording. A hint records nothing
        // (until 2026-12-25 it disqualified every list with a dispatch, so no list ever reached the lane).
        let mut with_state = Stream::new();
        with_state.push(Command::unbind(handles::graphics()));
        with_state.push(Command::SetStencilReference(1));
        with_state.push(Command::DispatchHint(crate::indirect_clamp::precise::DispatchHint {
            writes: crate::indirect_clamp::precise::WriteSet::Unknown,
            args: None,
            args_in_uav: true,
            access: None,
        }));
        with_state.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        assert!(stream_is_compute_eligible(&with_state));
        assert_eq!(first_graphics_command(std::slice::from_ref(&with_state)), None);
        let kept = sanitize_stream_for_compute(&with_state);
        assert!(matches!(kept.commands(), [Command::DispatchHint(_), Command::Dispatch { .. }]));
        assert!(first_graphics_command(&[with_draw]).is_some());

        // Image barrier with COLOR_ATTACHMENT_OPTIMAL disqualifies the stream.
        let mut with_rt_layout = Stream::new();
        with_rt_layout.barrier(vec![Barrier::Image {
            image: vk::Image::null(),
            aspect: vk::ImageAspectFlags::COLOR,
            from: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_access: vk::AccessFlags2::SHADER_READ,
        }]);
        assert!(!stream_is_compute_eligible(&with_rt_layout));
    }

    #[test]
    fn sanitize_barrier_strips_graphics_stages_and_accesses() {
        let mem = sanitize_barrier_for_compute(Barrier::Memory {
            src_access: ALL_WRITES,
            dst_access: ALL_READS | ALL_WRITES,
        });
        let Barrier::Memory {
            src_access,
            dst_access,
        } = mem
        else {
            panic!("expected Memory barrier");
        };
        assert!(!src_access.contains(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
        assert!(!src_access.contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE));
        assert!(src_access.contains(vk::AccessFlags2::SHADER_WRITE));
        assert!(src_access.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(dst_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));

        let get = |name: &str| {
            crate::barrier_ask::fields()
                .into_iter()
                .find(|f| f.0 == name)
                .map(|f| f.1)
                .unwrap_or(0)
        };
        let base_san_src = get("barrier_ask_sanitize_all_src");
        let scoped = sanitize_barrier_for_compute(Barrier::MemoryScoped {
            src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            dst_stage: vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ,
        });
        let Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        } = scoped
        else {
            panic!("expected MemoryScoped barrier");
        };
        assert_eq!(src_stage, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(dst_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(src_access, vk::AccessFlags2::NONE);
        assert_eq!(dst_access, vk::AccessFlags2::SHADER_READ);
        assert!(get("barrier_ask_sanitize_all_src") >= base_san_src + 1);

        // Already-clean stream is borrowed without cloning.
        let mut clean = Stream::new();
        clean.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        assert!(matches!(sanitize_stream_for_compute(&clean), Cow::Borrowed(_)));

        // Dirty barrier stream returns owned sanitized copy.
        let mut dirty = Stream::new();
        dirty.barrier(vec![Barrier::Memory {
            src_access: ALL_WRITES,
            dst_access: ALL_READS,
        }]);
        assert!(matches!(sanitize_stream_for_compute(&dirty), Cow::Owned(_)));
    }
}
