//! Opt-in `VICTORY_MEM_BUDGET_V2=1` policy toward the 13.5 GiB host RAM &
//! 6 GiB VRAM budget.
//!
//! Default OFF (`AtomicU8` cached: `0 = unset, 1 = off, 2 = on`), accepts
//! `1|on|true` (ASCII case-insensitive, trimmed).
//!
//! Crash fix (W7-17 / `r200-w6-rt-all-v2`): NVIDIA's `[vkrt] Analysis` thread
//! SIGSEGVed at 52.1 s (right after `DEFAULT_STEADY_AFTER_MS = 40 s`) when V2
//! flipped `VICTORY_PIPELINE_KEEP_USED` off and evicted/destroyed 398 live
//! graphics pipelines (same driver UAF class as `linked/evict.rs:36`).
//! By default, `VICTORY_MEM_BUDGET_V2=1` now keeps used graphics/RT pipelines
//! alive and focuses strictly on safe target reclamation (`rt_reuse.rs` and
//! `readonly_cap.rs`). Aggressive cold pipeline eviction requires the separate
//! explicit opt-in `VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1` (default OFF).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{MAX_RELOADS_BEFORE_PIN, Policy, is_cold};

/// Pre-world (boot/splash/loading) pipelines idle this many frames past world
/// entry (and [`BOOT_ONLY_IDLE_MS`] wall ms) are evicted under V2 **only** when
/// `VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1` is also enabled.
pub(super) const BOOT_ONLY_FRAMES: u64 = 120;
pub(super) const BOOT_ONLY_IDLE_MS: u64 = 5_000;
/// Steady-state idle thresholds under V2 pipeline eviction (matches pressure tier).
pub(super) const STEADY_FRAMES: u64 = 300;
pub(super) const STEADY_IDLE_MS: u64 = 15_000;
/// Never-bound primed/prelinked pipelines idle thresholds once in world under
/// V2 pipeline eviction.
pub(super) const NEVER_BOUND_FRAMES: u64 = 60;
pub(super) const NEVER_BOUND_MS: u64 = 5_000;

/// Cached switch state: `0 = uninit`, `1 = off`, `2 = on`.
static ENABLED: AtomicU8 = AtomicU8::new(0);
static EVICT_PIPELINES: AtomicU8 = AtomicU8::new(0);
static V2_SWEEPS: AtomicU64 = AtomicU64::new(0);
static V2_PIPELINE_EVICT_BLOCKED: AtomicU64 = AtomicU64::new(0);

/// Parses a `VICTORY_MEM_BUDGET_V2*` env value (`1|on|true`, ASCII case-insensitive).
#[inline]
pub(crate) fn parse_switch(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_MEM_BUDGET_V2` is enabled (cached in an `AtomicU8`).
#[inline]
pub(crate) fn enabled() -> bool {
    match ENABLED.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
}

/// Whether `VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES` is enabled (default OFF).
/// Only effective when `VICTORY_MEM_BUDGET_V2` is also enabled.
#[inline]
pub(crate) fn evict_pipelines_enabled() -> bool {
    match EVICT_PIPELINES.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_evict_pipelines(),
    }
}

#[cold]
fn init_enabled() -> bool {
    super::register_counters();
    let on = parse_switch(std::env::var("VICTORY_MEM_BUDGET_V2").ok().as_deref());
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        let evict_pipes = evict_pipelines_enabled();
        tracing::info!(
            evict_pipelines = evict_pipes,
            boot_only_frames = BOOT_ONLY_FRAMES,
            boot_only_idle_ms = BOOT_ONLY_IDLE_MS,
            steady_frames = STEADY_FRAMES,
            steady_idle_ms = STEADY_IDLE_MS,
            never_bound_frames = NEVER_BOUND_FRAMES,
            never_bound_ms = NEVER_BOUND_MS,
            "VICTORY_MEM_BUDGET_V2 enabled: safe RT reuse & readonly cap active \
             (live pipeline eviction gated behind VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1)"
        );
    }
    on
}

#[cold]
fn init_evict_pipelines() -> bool {
    super::register_counters();
    let on = parse_switch(
        std::env::var("VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES")
            .ok()
            .as_deref(),
    );
    EVICT_PIPELINES.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::warn!(
            "VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1 enabled: live graphics/RT pipeline eviction \
             may trigger NVIDIA [vkrt] Analysis SIGSEGV (see linked/evict.rs:36)"
        );
    }
    on
}

/// Whether used graphics pipelines stay pinned, given `VICTORY_PIPELINE_KEEP_USED`,
/// `VICTORY_MEM_BUDGET_V2`, and `VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES`.
///
/// Only defaults to `false` when **both** `v2` and `evict_pipelines` are true.
#[inline]
pub(super) fn keep_used_from(raw: Option<&str>, v2: bool, evict_pipelines: bool) -> bool {
    let allow_evict = v2 && evict_pipelines;
    match raw.map(str::trim) {
        Some("0") => false,
        Some(_) if !allow_evict => true,
        Some(v) => !v.is_empty(),
        None => !allow_evict,
    }
}

#[inline]
pub(super) fn note_sweep() {
    V2_SWEEPS.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn note_pipeline_evict_blocked() {
    V2_PIPELINE_EVICT_BLOCKED.fetch_add(1, Relaxed);
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    let on = u64::from(enabled());
    let evict_pipes = u64::from(evict_pipelines_enabled());
    let blocked = V2_PIPELINE_EVICT_BLOCKED.load(Relaxed);
    out.push(("pipeline.mem_budget_v2".to_owned(), on));
    out.push(("pipeline.mem_budget_v2_evict_pipelines".to_owned(), evict_pipes));
    out.push(("pipeline.cold_evict_v2_sweeps".to_owned(), V2_SWEEPS.load(Relaxed)));
    out.push(("pipeline.cold_evict_v2_blocked_for_safety".to_owned(), blocked));
    out.push(("mem_budget_v2.enabled".to_owned(), on));
    out.push(("mem_budget_v2.evict_pipelines".to_owned(), evict_pipes));
    out.push(("mem_budget_v2.pipeline_evict_blocked".to_owned(), blocked));
}

/// Tightens a sweep [`Policy`] when `VICTORY_MEM_BUDGET_V2` and
/// `VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES` are both enabled.
/// Preserves explicit disable (`max_idle_frames == 0`) and never evicts
/// primed never-bound pipelines before world entry.
#[inline]
pub(super) fn apply_policy(mut policy: Policy) -> Policy {
    if policy.max_idle_frames == 0 {
        return policy;
    }
    let has_entered_world = policy.world_entered_frame != 0;
    let steady = has_entered_world || policy.now_ms > super::DEFAULT_STEADY_AFTER_MS;
    if !steady {
        return policy;
    }
    policy.max_idle_frames = policy.max_idle_frames.min(STEADY_FRAMES);
    policy.min_idle_ms = policy.min_idle_ms.min(STEADY_IDLE_MS);
    if has_entered_world {
        policy.never_bound_frames = policy.never_bound_frames.min(NEVER_BOUND_FRAMES);
        policy.never_bound_ms = policy.never_bound_ms.min(NEVER_BOUND_MS);
    }
    policy.under_pressure = true;
    policy
}

/// Returns whether a pipeline that was last used *before* world entry
/// (`last_frame < world_entered_frame`) is cold under V2 boot-only eviction.
#[inline]
pub(super) fn is_boot_only_cold(
    policy: Policy,
    last_frame: u64,
    last_ms: u64,
    reload_count: u8,
) -> bool {
    if policy.max_idle_frames == 0
        || policy.world_entered_frame == 0
        || reload_count >= MAX_RELOADS_BEFORE_PIN
        || last_frame >= policy.world_entered_frame
    {
        return false;
    }
    let mult = 1u64 << reload_count;
    let anchor_frame = last_frame.max(policy.world_entered_frame);
    let anchor_ms = last_ms.max(policy.world_entered_ms);
    is_cold(
        policy.now_frame,
        anchor_frame,
        BOOT_ONLY_FRAMES.saturating_mul(mult),
        policy.now_ms,
        anchor_ms,
        BOOT_ONLY_IDLE_MS.saturating_mul(mult),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_parser_accepts_truthy_values_and_defaults_off() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("bogus"), Some("2")] {
            assert!(!parse_switch(off), "expected off for {off:?}");
        }
        for on in [Some("1"), Some("on"), Some("true"), Some(" ON "), Some("True"), Some(" 1 ")] {
            assert!(parse_switch(on), "expected on for {on:?}");
        }
    }

    #[test]
    fn keep_used_stays_on_under_v2_without_explicit_pipeline_evict_opt_in() {
        // V2 off: default keep_used = true.
        assert!(keep_used_from(None, false, false));
        assert!(keep_used_from(None, false, true));
        assert!(!keep_used_from(Some("0"), false, false));
        assert!(keep_used_from(Some("1"), false, false));
        // V2 on WITHOUT VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1: MUST keep used pipelines!
        assert!(keep_used_from(None, true, false));
        assert!(!keep_used_from(Some("0"), true, false));
        assert!(keep_used_from(Some("1"), true, false));
        // V2 on WITH explicit VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1: flips default off.
        assert!(!keep_used_from(None, true, true));
        assert!(!keep_used_from(Some("0"), true, true));
        assert!(keep_used_from(Some("1"), true, true));
    }

    #[test]
    fn apply_policy_tightens_steady_and_preserves_boot_and_disable() {
        let disabled = Policy::build(5000, 0, 200_000, true, 40_000, 30_000, 1000, 50_000);
        let got = apply_policy(disabled);
        assert_eq!(got.max_idle_frames, 0);
        assert!(!got.is_cold_for(0, 0, true));

        let boot = Policy::build(1000, 600, 25_000, false, 40_000, 30_000, 0, 0);
        let got_boot = apply_policy(boot);
        assert_eq!(got_boot.never_bound_frames, 0);
        assert_eq!(got_boot.max_idle_frames, 600);

        let steady = Policy::build(2000, 600, 100_000, true, 40_000, 30_000, 1500, 60_000);
        let got_steady = apply_policy(steady);
        assert!(got_steady.under_pressure);
        assert_eq!(got_steady.max_idle_frames, STEADY_FRAMES);
        assert_eq!(got_steady.min_idle_ms, STEADY_IDLE_MS);
        assert_eq!(got_steady.never_bound_frames, NEVER_BOUND_FRAMES);
        assert_eq!(got_steady.never_bound_ms, NEVER_BOUND_MS);
    }

    #[test]
    fn boot_only_eviction_targets_pre_world_pipelines_with_backoff_and_pin() {
        let policy = apply_policy(Policy::build(
            12_000, 600, 100_000, true, 40_000, 30_000, 10_000, 80_000,
        ));
        assert!(is_boot_only_cold(policy, 2000, 20_000, 0));
        assert!(!is_boot_only_cold(policy, 10_000, 80_000, 0));
        assert!(is_boot_only_cold(policy, 2000, 20_000, 1));
        assert!(is_boot_only_cold(policy, 2000, 20_000, 2));
        assert!(!is_boot_only_cold(policy, 2000, 20_000, MAX_RELOADS_BEFORE_PIN));

        let early = apply_policy(Policy::build(
            10_100, 600, 82_000, true, 40_000, 30_000, 10_000, 80_000,
        ));
        assert!(!is_boot_only_cold(early, 2000, 20_000, 0));
    }

    #[test]
    fn counters_include_mem_budget_v2_fields() {
        let mut out = Vec::new();
        super::super::fields(&mut out);
        for name in [
            "pipeline.mem_budget_v2",
            "pipeline.mem_budget_v2_evict_pipelines",
            "pipeline.cold_evict_v2_sweeps",
            "pipeline.cold_evict_v2_blocked_for_safety",
            "mem_budget_v2.enabled",
            "mem_budget_v2.evict_pipelines",
            "mem_budget_v2.pipeline_evict_blocked",
        ] {
            assert!(out.iter().any(|(k, _)| k == name), "missing counter {name}");
        }
    }
}
