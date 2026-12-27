//! `IndependentBlendEnable` of the title's stream pipelines
//! (`D3D12_BLEND_DESC` offset 4; targets 1..7 at offset `8 + i * 40`), which
//! `ignored_census` counted and `create_stream` dropped until 2026-12-27 (~2,263
//! pipelines a run).
//!
//! Targets 1..7 are carried in `Pipeline::blend_rest` and `State::blend_rest`,
//! which native descriptions already used. Color blend enable, equation and
//! write mask are already dynamic EDS3 states (`PIPELINE_STATES`,
//! `MESH_PIPELINE_STATES`, `FRAGMENT_OUTPUT_STATES`), and `hot_pipelines.rs`
//! records no blend equations (only `|dual` and `|quad:<mask>`), so **no
//! pipeline warm is needed** and existing warm books / stored binaries remain
//! valid.
//!
//! `VICTORY_INDEPENDENT_BLEND=0`: stream pipelines keep `blend_rest` empty
//! (the behaviour until 2026-12-27). Counters `independent_blend.*`.

use std::sync::OnceLock;

use crate::sharded::Sharded;

fn parse(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

/// Whether `VICTORY_INDEPENDENT_BLEND` is enabled (default on).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_INDEPENDENT_BLEND").ok().as_deref()))
}

/// Whether the open device supports `VkPhysicalDeviceFeatures::independentBlend`.
/// Defaults to `true` before a device is opened (unit tests).
pub(super) fn supported() -> bool {
    let Some(queue) = crate::record::shared_if_open() else {
        return true;
    };
    queue.device().extensions.independent_blend
}

const NAMES: [&str; 7] = [
    "pipelines.indep",
    "pipelines.indep_applied",
    "pipelines.non_indep_rt0_on",
    "pipelines.unsupported_target",
    "binds.with_rest",
    "applied.with_rest",
    "applied.fallback_no_feature",
];
static COUNTS: [Sharded; NAMES.len()] = [const { Sharded::new() }; NAMES.len()];

/// `independent_blend.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    NAMES.iter().zip(&COUNTS).map(|(name, n)| (format!("independent_blend.{name}"), n.get())).collect()
}

pub(super) fn note_indep() {
    COUNTS[0].add(1);
}

pub(super) fn note_indep_applied() {
    COUNTS[1].add(1);
}

pub(super) fn note_non_indep_rt0_on() {
    COUNTS[2].add(1);
}

pub(super) fn note_unsupported_target() {
    COUNTS[3].add(1);
}

pub(crate) fn note_bind() {
    COUNTS[4].add(1);
}

pub(super) fn note_applied_rest() {
    COUNTS[5].add(1);
}

pub(super) fn note_fallback_no_feature() {
    COUNTS[6].add(1);
}

#[cfg(test)]
#[path = "independent_blend_tests.rs"]
mod tests;
