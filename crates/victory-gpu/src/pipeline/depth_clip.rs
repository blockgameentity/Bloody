//! `DepthClipEnable` of the title's stream pipelines (`D3D12_RASTERIZER_DESC`
//! offset 24, word 6), which was read by `ignored_census` and dropped until
//! 2026-12-27 (~4,271 pipelines a run set it to 0).
//!
//! Dynamic state through `victory_vulkan::raster::depth_clip_pair`: one slot of
//! `super::dynamic`'s block holds `DynamicState::DepthClip(Option<bool>)` so the
//! next pipeline bound in the same pass or another undoes it. No pipeline key
//! and no shader translation moves; older GPUs without EDS3
//! `depthClampEnable` / core `depthClamp` / `VK_EXT_depth_clip_enable` fall back
//! cleanly inside `depth_clip_pair`.
//!
//! `VICTORY_DEPTH_CLIP=0`: `DepthClip(None)` for every draw (clip on, clamp
//! off — the picture until 2026-12-27). Counters `depth_clip.*`.

use std::sync::OnceLock;

use victory_vulkan::dynamic::DynamicState;

use super::draw_state::State;
use crate::sharded::Sharded;

fn parse(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_DEPTH_CLIP").ok().as_deref()))
}

const NAMES: [&str; 7] = [
    "pipelines.off",
    "pipelines.on",
    "binds.off",
    "binds.on",
    "applied.off",
    "applied.on",
    "applied.fallback",
];
static COUNTS: [Sharded; NAMES.len()] = [const { Sharded::new() }; NAMES.len()];

/// `depth_clip.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    NAMES.iter().zip(&COUNTS).map(|(name, n)| (format!("depth_clip.{name}"), n.get())).collect()
}

/// `DepthClipEnable` (word 6, byte offset 24) of a `D3D12_RASTERIZER_DESC`.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_RASTERIZER_DESC` (at least 44 bytes).
pub(super) unsafe fn stream(data: *const u8) -> bool {
    // SAFETY: the caller vouches for the description; word 6 follows fill, cull,
    // front-ccw, depth bias, depth bias clamp and slope-scaled depth bias.
    unsafe { data.add(24).cast::<u32>().read_unaligned() != 0 }
}

/// Counts a stream pipeline's stated `DepthClipEnable` value and returns it.
pub(super) fn described(clip_enable: bool) -> Option<bool> {
    COUNTS[usize::from(clip_enable)].add(1);
    Some(clip_enable)
}

/// Whether the open device can apply any part of `DepthClip` dynamically.
fn device_can_apply(clip_enable: bool) -> bool {
    let Some(queue) = crate::record::shared_if_open() else {
        return true;
    };
    let e = &queue.device().extensions;
    let (clamp, clip) = victory_vulkan::raster::depth_clip_pair(
        Some(clip_enable),
        e.eds3.depth_clamp_enable,
        e.depth_clamp,
        e.eds3.depth_clip_enable,
    );
    if clip_enable {
        clamp.is_some() || clip.is_some()
    } else {
        (clamp == Some(true)) || (clip == Some(false))
    }
}

/// The one dynamic-state call for `state`.
pub(super) fn state(state: &State) -> DynamicState {
    let out = state_in(enabled(), state);
    match out {
        DynamicState::DepthClip(Some(false)) if device_can_apply(false) => COUNTS[4].add(1),
        DynamicState::DepthClip(Some(true)) if device_can_apply(true) => COUNTS[5].add(1),
        DynamicState::DepthClip(Some(_)) => COUNTS[6].add(1),
        _ => {}
    }
    out
}

fn state_in(on: bool, state: &State) -> DynamicState {
    if on {
        DynamicState::DepthClip(state.depth_clip)
    } else {
        DynamicState::DepthClip(None)
    }
}

/// Counts a bind of a pipeline that stated `DepthClipEnable`.
pub(crate) fn note_bind(state: &State) {
    match state.depth_clip {
        Some(false) => COUNTS[2].add(1),
        Some(true) => COUNTS[3].add(1),
        None => {}
    }
}

#[cfg(test)]
#[path = "depth_clip_tests.rs"]
mod tests;
