//! `OMSetDepthBounds` and `DepthBoundsTestEnable` (`D3D12_DEPTH_STENCIL_DESC1`
//! subobject 21, offset 52; ~112 pipelines), previously counted by `depth_census`
//! and dropped.
//!
//! Dynamic state through Vulkan 1.0 core `DEPTH_BOUNDS_TEST_ENABLE` and
//! `DEPTH_BOUNDS` (gated on `VkPhysicalDeviceFeatures::depthBounds`).
//! Two slots in `super::dynamic`'s block ensure a subsequent pipeline or list
//! reset always restores D3D12's default (`false`, `[0.0, 1.0]`).
//!
//! `VICTORY_DEPTH_BOUNDS=0`: forces `DepthBoundsTest(false)` and
//! `DepthBounds { min: 0.0, max: 1.0 }` (the behavior before 2026-12-27).
//! Counters `depth_bounds.*`.

use std::sync::OnceLock;

use victory_vulkan::dynamic::DynamicState;

use super::draw_state::{self, State};
use crate::object::This;
use crate::sharded::Sharded;

fn parse(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_DEPTH_BOUNDS").ok().as_deref()))
}

const NAMES: [&str; 6] = [
    "pipelines.enabled",
    "calls",
    "binds.enabled",
    "applied.test_on",
    "applied.range",
    "applied.fallback",
];
static COUNTS: [Sharded; NAMES.len()] = [const { Sharded::new() }; NAMES.len()];

/// `depth_bounds.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    NAMES.iter().zip(&COUNTS).map(|(name, n)| (format!("depth_bounds.{name}"), n.get())).collect()
}

/// Counts a stream pipeline created with `DepthBoundsTestEnable != 0` (subobject 21).
pub(super) fn note_pipeline_enabled() {
    COUNTS[0].add(1);
}

/// Counts a bind of a pipeline whose `DB_DEPTH_CONTROL` has bit 3 set.
pub(crate) fn note_bind() {
    COUNTS[2].add(1);
}

/// Records `OMSetDepthBounds(min, max)` on list `this`'s per-list state.
pub(crate) fn set(this: This, min: f32, max: f32) {
    COUNTS[1].add(1);
    let bits = [min.to_bits(), max.to_bits()];
    draw_state::edit(this, |d| d.depth_bounds = Some(bits));
}

fn device_can_apply() -> bool {
    crate::record::shared_if_open().is_none_or(|q| q.device().extensions.depth_bounds)
}

fn test_state_in(on: bool, state: &State, has_depth: bool) -> DynamicState {
    let want = on
        && has_depth
        && state
            .depth_stencil
            .is_some_and(|w| victory_vulkan::depth_stencil::DepthStencil::from_words(w).bounds_test());
    DynamicState::DepthBoundsTest(want)
}

fn range_state_in(on: bool, state: &State) -> DynamicState {
    if !on {
        return DynamicState::DepthBounds { min: 0.0, max: 1.0 };
    }
    let (min, max) = state
        .depth_bounds
        .map_or((0.0, 1.0), |[lo, hi]| (f32::from_bits(lo), f32::from_bits(hi)));
    DynamicState::DepthBounds { min, max }
}

/// The `DepthBoundsTest` dynamic-state call for `state`.
pub(super) fn test_state(state: &State, has_depth: bool) -> DynamicState {
    let out = test_state_in(enabled(), state, has_depth);
    if matches!(out, DynamicState::DepthBoundsTest(true)) {
        if device_can_apply() {
            COUNTS[3].add(1);
        } else {
            COUNTS[5].add(1);
        }
    }
    out
}

/// The `DepthBounds` dynamic-state call for `state` (defaults to `0.0..=1.0`).
pub(super) fn range_state(state: &State) -> DynamicState {
    let out = range_state_in(enabled(), state);
    if let DynamicState::DepthBounds { min, max } = out
        && (min != 0.0 || max != 1.0)
    {
        if device_can_apply() {
            COUNTS[4].add(1);
        } else {
            COUNTS[5].add(1);
        }
    }
    out
}

#[cfg(test)]
#[path = "depth_bounds_tests.rs"]
mod tests;
