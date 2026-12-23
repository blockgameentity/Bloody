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

/// Whether a compute-lane run of `streams` changes the layout only of images
/// it writes. `CopyImageToBuffer` reads its image and moves it to `GENERAL`
/// (`Stream::trace_layouts`): a layout write the title does not fence, which
/// could race a graphics-lane read of the same image, so it stays on graphics.
fn layouts_are_writes_only(streams: &[Stream]) -> bool {
    !streams.iter().any(|s| s.commands().iter().any(|c| matches!(c, Command::CopyImageToBuffer(_))))
}

/// Selects the Vulkan lane for a D3D12 `ExecuteCommandLists` submission.
///
/// Only `D3D12_COMMAND_LIST_TYPE_COMPUTE` (`kind == 2`) submissions with an
/// active async compute ring, every command compute-queue eligible and no
/// read that moves a layout are routed to [`QueueLane::Compute`]; everything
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
    use victory_vulkan::stream::{Command, handles};

    #[test]
    fn select_lane_routes_eligible_compute_lists_and_falls_back_for_graphics() {
        let _serial = crate::test_serial::lock();
        let mut compute_stream = Stream::new();
        compute_stream.push(Command::unbind(handles::compute()));
        compute_stream.push(Command::Dispatch { x: 4, y: 4, z: 1 });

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
}
