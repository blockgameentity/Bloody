//! Async compute routing: which Vulkan lane runs a title submission.
//!
//! When a device exposes a second queue for compute (`Device::has_async_compute`:
//! a compute-only family, or a second queue of the graphics family) and
//! `VICTORY_ASYNC_COMPUTE=1`, D3D12 `COMPUTE` (`kind == 2`) submissions whose
//! commands are all legal on a compute queue run on the compute lane's own
//! `Ring` and `VkQueue`. Everything else, and every device with one queue,
//! runs on the graphics lane as before.
//!
//! The ordering between the lanes (title `Signal`/`Wait` as timeline waits, a
//! `Wait` before its `Signal`, fences, ring reuse, layouts) is
//! [`super::xqueue`]'s.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_vulkan::command::streams_are_compute_eligible;
use victory_vulkan::stream::{Command, Stream};

/// D3D12 `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: u32 = 2;

/// Whether async compute queue routing is asked for (`VICTORY_ASYNC_COMPUTE=1`;
/// off by default until a live A/B has run clean).
#[inline]
pub fn async_compute_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_async_compute(&ON),
    }
}

#[cold]
fn init_async_compute(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_ASYNC_COMPUTE").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Which Vulkan submission lane executes a D3D12 submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueLane {
    Graphics = 0,
    Compute = 1,
}

impl QueueLane {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn other(self) -> Self {
        match self {
            QueueLane::Graphics => QueueLane::Compute,
            QueueLane::Compute => QueueLane::Graphics,
        }
    }
}

/// Whether any stream in `streams` reads or updates `target_layout::LAYOUTS`
/// image entries (render passes, clears, image copies, or image barriers).
pub(crate) fn touches_image_layouts(streams: &[&Stream]) -> bool {
    use victory_vulkan::command::Barrier;
    streams.iter().any(|s| {
        s.commands().iter().any(|c| match c {
            Command::BeginTarget { .. }
            | Command::BeginRendering { .. }
            | Command::ClearTarget { .. }
            | Command::ClearColorImage { .. }
            | Command::CopyBufferToImage { .. }
            | Command::CopyImage { .. }
            | Command::CopyImageRegion(_)
            | Command::CopyDepthFromImage(_)
            | Command::CopyImageToBuffer(_) => true,
            Command::Barrier(barriers) => barriers.iter().any(|b| matches!(b, Barrier::Image { .. })),
            _ => false,
        })
    })
}

/// Whether a compute-lane run of `streams` avoids cross-lane `VkImage` layout
/// transitions and `target_layout` reads/writes that the title may not fence.
/// Same-layout `Barrier::Image` (`from == to`) is allowed; image copies, clears
/// and layout-changing barriers stay on graphics so image layouts remain strictly
/// ordered on a single queue.
fn layouts_are_writes_only(streams: &[Stream]) -> bool {
    use victory_vulkan::command::Barrier;
    !streams.iter().any(|s| {
        s.commands().iter().any(|c| match c {
            Command::CopyImageToBuffer(_)
            | Command::CopyImageRegion(_)
            | Command::CopyImage { .. }
            | Command::CopyBufferToImage { .. }
            | Command::ClearColorImage { .. } => true,
            Command::Barrier(barriers) => barriers.iter().any(|b| match b {
                Barrier::Image { from, to, .. } => from != to,
                Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => false,
            }),
            _ => false,
        })
    })
}

/// Selects the Vulkan lane for a D3D12 `ExecuteCommandLists` submission.
///
/// Only `D3D12_COMMAND_LIST_TYPE_COMPUTE` (`kind == 2`) submissions with an
/// active async compute ring, every command compute-queue eligible and no
/// image-layout transition/copy are routed to [`QueueLane::Compute`]; everything
/// else falls back to [`QueueLane::Graphics`] (the title queue's order across
/// the lanes is kept by `xqueue`).
pub fn select_lane(queue_kind: u32, async_compute_ready: bool, streams: &[Stream]) -> QueueLane {
    if queue_kind == D3D12_COMMAND_LIST_TYPE_COMPUTE
        && async_compute_ready
        && !streams.iter().any(|s| s.commands().iter().any(|c| matches!(c, Command::Accel(_))))
        && streams_are_compute_eligible(streams)
        && layouts_are_writes_only(streams)
    {
        QueueLane::Compute
    } else {
        QueueLane::Graphics
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;
    use victory_vulkan::command::Barrier;
    use victory_vulkan::stream::{Command, handles};

    fn compute_base() -> Stream {
        let mut s = Stream::new();
        s.push(Command::unbind(handles::compute()));
        s.push(Command::Dispatch { x: 4, y: 4, z: 1 });
        s
    }

    #[test]
    fn select_lane_routes_eligible_compute_lists_and_falls_back_for_graphics() {
        let _serial = crate::test_serial::lock();
        let compute_stream = compute_base();

        let mut draw_stream = compute_stream.clone();
        draw_stream.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });

        assert_eq!(
            select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[compute_stream.clone()]),
            QueueLane::Compute
        );
        assert_eq!(
            select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, false, &[compute_stream.clone()]),
            QueueLane::Graphics
        );
        assert_eq!(select_lane(0, true, &[compute_stream.clone()]), QueueLane::Graphics);
        assert_eq!(
            select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[compute_stream, draw_stream]),
            QueueLane::Graphics
        );
    }

    #[test]
    fn select_lane_keeps_image_layout_transitions_and_copies_on_graphics() {
        let mut copy_img = compute_base();
        copy_img.push(Command::CopyImage {
            from: vk::Image::null(),
            to: vk::Image::null(),
            extent: vk::Extent2D { width: 4, height: 4 },
        });
        assert_eq!(select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[copy_img]), QueueLane::Graphics);

        let mut copy_region = compute_base();
        copy_region.push(Command::CopyImageRegion(victory_vulkan::copy_region::ImageRegion {
            from: vk::Image::null(),
            to: vk::Image::null(),
            from_format: vk::Format::R8G8B8A8_UNORM,
            to_format: vk::Format::R8G8B8A8_UNORM,
            from_sub: (0, 0),
            to_sub: (0, 0),
            from_offset: (0, 0),
            to_offset: (0, 0),
            extent: (4, 4),
        }));
        assert_eq!(select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[copy_region]), QueueLane::Graphics);

        let mut transition = compute_base();
        transition.push(Command::Barrier(vec![Barrier::Image {
            image: vk::Image::null(),
            aspect: vk::ImageAspectFlags::COLOR,
            from: vk::ImageLayout::UNDEFINED,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_access: vk::AccessFlags2::SHADER_STORAGE_READ,
        }]));
        assert_eq!(select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[transition]), QueueLane::Graphics);

        let mut same_layout = compute_base();
        same_layout.push(Command::Barrier(vec![Barrier::Image {
            image: vk::Image::null(),
            aspect: vk::ImageAspectFlags::COLOR,
            from: vk::ImageLayout::GENERAL,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
            dst_access: vk::AccessFlags2::SHADER_STORAGE_READ,
        }]));
        assert_eq!(select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[same_layout]), QueueLane::Compute);
    }
}
