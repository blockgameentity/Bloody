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

use victory_vulkan::command::first_graphics_command;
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

/// Whether fast async-compute execution is enabled (`VICTORY_ASYNC_COMPUTE_FAST=1`;
/// default OFF, only active when `VICTORY_ASYNC_COMPUTE=1`).
///
/// Enables:
/// - dual `xqueue` release workers (`xqueue-release` for graphics + callbacks,
///   `xqueue-compute` for compute) so compute recording bursts and `Present`
///   never stall the other lane;
/// - empty compute submission fast-forwarding (no empty `vkQueueSubmit2`,
///   no fake `graphics -> empty compute -> graphics` cross-lane waits).
#[inline]
pub fn async_compute_fast_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    let fast = match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_async_compute_fast(&ON),
    };
    fast && async_compute_enabled()
}

#[cold]
fn init_async_compute_fast(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_ASYNC_COMPUTE_FAST").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Parses a boolean env flag accepting `1|on|true` (trimmed, ASCII case-insensitive).
#[inline]
pub(crate) fn parse_bool_flag(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// Whether async present + low-contention lane-order v2 is enabled
/// (`VICTORY_PRESENT_ASYNC_V2=1|on|true`, trimmed case-insensitive; default OFF).
///
/// No shader cache key change.
#[inline]
pub fn present_async_v2_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_present_async_v2(&ON),
    }
}

#[cold]
fn init_present_async_v2(slot: &AtomicU8) -> bool {
    let on = parse_bool_flag(std::env::var("VICTORY_PRESENT_ASYNC_V2").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Decision for ordering a present's graphics work after prior async compute work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PresentComputeSync {
    /// No async compute queue exists on this device/run; skip locking `xqueue` entirely.
    SkipNoCompute,
    /// Queue position has no compute dependency (`point[1] == 0`); skip `xqueue`/GPU wait.
    SkipZeroPoint,
    /// GPU timeline counter already reached `compute_pos`; skip `xqueue`/GPU wait.
    SkipCompleted,
    /// Submit a non-blocking GPU-side timeline semaphore wait for `compute_pos`.
    GpuWait(u64),
}

/// Plans whether a present running in queue order needs a GPU-side compute timeline wait.
///
/// Never blocks the CPU on the GPU; skips the wait and `xqueue` lock whenever compute is
/// disabled, the queue has no compute dependency, or the GPU has already completed it.
#[inline]
pub(crate) fn plan_present_compute_sync(
    has_async_compute: bool,
    compute_pos: u64,
    completed_compute: Option<u64>,
) -> PresentComputeSync {
    if !has_async_compute {
        return PresentComputeSync::SkipNoCompute;
    }
    if compute_pos == 0 {
        return PresentComputeSync::SkipZeroPoint;
    }
    if completed_compute.is_some_and(|done| done >= compute_pos) {
        return PresentComputeSync::SkipCompleted;
    }
    PresentComputeSync::GpuWait(compute_pos)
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

/// Why a compute-lane run of `streams` could cross a `VkImage` layout transition or a
/// `target_layout` read/write that the title may not fence (`None` = it cannot).
/// Same-layout `Barrier::Image` (`from == to`) is allowed; image copies, clears
/// and layout-changing barriers stay on graphics so image layouts remain strictly
/// ordered on a single queue.
fn layout_reason(streams: &[Stream]) -> Option<&'static str> {
    use victory_vulkan::command::Barrier;
    streams.iter().flat_map(|s| s.commands().iter()).find_map(|c| match c {
        Command::CopyImageToBuffer(_) => Some("copy_image_to_buffer"),
        Command::CopyImageRegion(_) | Command::CopyImage { .. } => Some("copy_image"),
        Command::CopyBufferToImage { .. } => Some("copy_buffer_to_image"),
        Command::ClearColorImage { .. } => Some("clear_image"),
        Command::Barrier(barriers) => barriers
            .iter()
            .any(|b| matches!(b, Barrier::Image { from, to, .. } if from != to))
            .then_some("layout_change"),
        _ => None,
    })
}

/// Why `streams` of a compute queue stay on the graphics lane (`None` = they do not have to).
fn refusal(streams: &[Stream]) -> Option<&'static str> {
    if streams.iter().any(|s| s.commands().iter().any(|c| matches!(c, Command::Accel(_)))) {
        return Some("accel");
    }
    first_graphics_command(streams).or_else(|| layout_reason(streams))
}

/// Compute-queue submissions by outcome: `async_lane.taken`, `async_lane.kept.<why>` and the
/// dispatches in them. Only while `VICTORY_ASYNC_COMPUTE=1` (a few dozen submissions a frame).
static OUTCOMES: parking_lot::Mutex<Vec<(&'static str, u64, u64)>> = parking_lot::Mutex::new(Vec::new());

fn note(outcome: &'static str, streams: &[Stream]) {
    let work = streams
        .iter()
        .flat_map(|s| s.commands().iter())
        .filter(|c| matches!(c, Command::Dispatch { .. } | Command::DispatchIndirect { .. }))
        .count() as u64;
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| crate::counters::register_provider(outcomes));
    let mut all = OUTCOMES.lock();
    match all.iter_mut().find(|o| o.0 == outcome) {
        Some(o) => {
            o.1 += 1;
            o.2 += work;
        }
        None => all.push((outcome, 1, work)),
    }
}

fn outcomes(out: &mut Vec<(String, u64)>) {
    for &(outcome, submits, dispatches) in OUTCOMES.lock().iter() {
        let kept = if outcome == "taken" { "" } else { "kept." };
        out.push((format!("async_lane.{kept}{outcome}"), submits));
        out.push((format!("async_lane.{kept}{outcome}.dispatches"), dispatches));
    }
}

/// Selects the Vulkan lane for a D3D12 `ExecuteCommandLists` submission.
///
/// Only `D3D12_COMMAND_LIST_TYPE_COMPUTE` (`kind == 2`) submissions with an
/// active async compute ring, every command compute-queue eligible and no
/// image-layout transition/copy are routed to [`QueueLane::Compute`]; everything
/// else falls back to [`QueueLane::Graphics`] (the title queue's order across
/// the lanes is kept by `xqueue`).
pub fn select_lane(queue_kind: u32, async_compute_ready: bool, streams: &[Stream]) -> QueueLane {
    if queue_kind != D3D12_COMMAND_LIST_TYPE_COMPUTE || !async_compute_ready {
        return QueueLane::Graphics;
    }
    let why = refusal(streams);
    note(why.unwrap_or("taken"), streams);
    if why.is_none() { QueueLane::Compute } else { QueueLane::Graphics }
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

    #[test]
    fn present_async_v2_flag_defaults_off_and_accepts_truthy_values() {
        assert!(!parse_bool_flag(None));
        assert!(!parse_bool_flag(Some("")));
        assert!(!parse_bool_flag(Some("0")));
        assert!(!parse_bool_flag(Some("off")));
        assert!(!parse_bool_flag(Some("false")));
        assert!(!parse_bool_flag(Some("2")));
        assert!(parse_bool_flag(Some("1")));
        assert!(parse_bool_flag(Some(" 1 ")));
        assert!(parse_bool_flag(Some("on")));
        assert!(parse_bool_flag(Some(" ON ")));
        assert!(parse_bool_flag(Some("true")));
        assert!(parse_bool_flag(Some("TrUe")));
    }

    #[test]
    fn plan_present_compute_sync_skips_unneeded_waits_and_keeps_live_gpu_wait() {
        assert_eq!(plan_present_compute_sync(false, 42, Some(0)), PresentComputeSync::SkipNoCompute);
        assert_eq!(plan_present_compute_sync(false, 0, None), PresentComputeSync::SkipNoCompute);
        assert_eq!(plan_present_compute_sync(true, 0, Some(0)), PresentComputeSync::SkipZeroPoint);
        assert_eq!(plan_present_compute_sync(true, 10, Some(10)), PresentComputeSync::SkipCompleted);
        assert_eq!(plan_present_compute_sync(true, 10, Some(25)), PresentComputeSync::SkipCompleted);
        assert_eq!(plan_present_compute_sync(true, 10, Some(9)), PresentComputeSync::GpuWait(10));
        assert_eq!(plan_present_compute_sync(true, 10, None), PresentComputeSync::GpuWait(10));
    }
}
