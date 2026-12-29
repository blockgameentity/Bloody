//! Opt-in `VICTORY_MEM_BUDGET_V2=1` policy for tighter cold pipeline eviction
//! toward the 13.5 GiB host RAM & 6 GiB VRAM budget.
//!
//! Default OFF (`AtomicU8` cached: `0 = unset, 1 = off, 2 = on`), accepts
//! `1|on|true` (ASCII case-insensitive, trimmed). When enabled:
//! - Graphics pipelines that were bound only during boot/loading/splash and
//!   never rebound after world entry become eligible for fence-synchronized
//!   deferred retirement (`crate::remap::retire`) with instant binary-store
//!   reload on rebind.
//! - Steady-state idle thresholds tighten to match the pressure tier while
//!   retaining exponential backoff (`1x`, `2x`, `4x`) and pinning after
//!   [`MAX_RELOADS_BEFORE_PIN`] reloads.
//! - `VICTORY_PIPELINE_KEEP_USED` defaults to `false` under V2 unless the user
//!   explicitly sets it to a non-`0` value.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{MAX_RELOADS_BEFORE_PIN, Policy, is_cold};

/// Pre-world (boot/splash/loading) pipelines idle this many frames past world
/// entry (and [`BOOT_ONLY_IDLE_MS`] wall ms) are evicted under V2.
pub(super) const BOOT_ONLY_FRAMES: u64 = 120;
pub(super) const BOOT_ONLY_IDLE_MS: u64 = 5_000;
/// Steady-state idle thresholds under V2 (matches pressure tier).
pub(super) const STEADY_FRAMES: u64 = 300;
pub(super) const STEADY_IDLE_MS: u64 = 15_000;
/// Never-bound primed/prelinked pipelines idle thresholds once in world under V2.
pub(super) const NEVER_BOUND_FRAMES: u64 = 60;
pub(super) const NEVER_BOUND_MS: u64 = 5_000;

/// Cached switch state: `0 = uninit`, `1 = off`, `2 = on`.
static ENABLED: AtomicU8 = AtomicU8::new(0);
static V2_SWEEPS: AtomicU64 = AtomicU64::new(0);

/// Parses a `VICTORY_MEM_BUDGET_V2` env value (`1|on|true`, ASCII case-insensitive).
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

#[cold]
fn init_enabled() -> bool {
    super::register_counters();
    let on = parse_switch(std::env::var("VICTORY_MEM_BUDGET_V2").ok().as_deref());
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            boot_only_frames = BOOT_ONLY_FRAMES,
            boot_only_idle_ms = BOOT_ONLY_IDLE_MS,
            steady_frames = STEADY_FRAMES,
            steady_idle_ms = STEADY_IDLE_MS,
            never_bound_frames = NEVER_BOUND_FRAMES,
            never_bound_ms = NEVER_BOUND_MS,
            "VICTORY_MEM_BUDGET_V2 enabled: tighter cold pipeline eviction & RT reuse active"
        );
    }
    on
}

/// Whether used graphics pipelines stay pinned, given `VICTORY_PIPELINE_KEEP_USED`
/// and whether `VICTORY_MEM_BUDGET_V2` is active.
#[inline]
pub(super) fn keep_used_from(raw: Option<&str>, v2: bool) -> bool {
    match raw.map(str::trim) {
        Some("0") => false,
        Some(_) if !v2 => true,
        Some(v) => !v.is_empty(),
        None => !v2,
    }
}

#[inline]
pub(super) fn note_sweep() {
    V2_SWEEPS.fetch_add(1, Relaxed);
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("pipeline.mem_budget_v2".to_owned(), u64::from(enabled())));
    out.push(("pipeline.cold_evict_v2_sweeps".to_owned(), V2_SWEEPS.load(Relaxed)));
}

/// Tightens a sweep [`Policy`] when `VICTORY_MEM_BUDGET_V2` is enabled.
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
    fn keep_used_flips_default_off_only_under_v2() {
        assert!(keep_used_from(None, false));
        assert!(!keep_used_from(Some("0"), false));
        assert!(keep_used_from(Some("1"), false));
        assert!(!keep_used_from(None, true));
        assert!(!keep_used_from(Some("0"), true));
        assert!(keep_used_from(Some("1"), true));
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
        assert!(out.iter().any(|(k, _)| k == "pipeline.mem_budget_v2"));
        assert!(out.iter().any(|(k, _)| k == "pipeline.cold_evict_v2_sweeps"));
    }
}
