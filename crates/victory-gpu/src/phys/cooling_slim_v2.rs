//! `VICTORY_COOLING_SLIM_V2` (default OFF; `1|on|true`, trimmed ASCII case-insensitive, cached
//! `AtomicU8`, no shader cache key change): eliminates collateral `cooling` domino holds, shortens
//! recovery for provably unchanged quarantined pages via backing-file content probes, and tiers
//! pool-buffer shadow promotion so 24–48 MiB mega buffers move in Batch #1.
//!
//! ## Live evidence (`r200-w7-rt-safe` -> `r200-w8-shaders-14`)
//! 1. **`host.pool` (`93.5 -> 48.4 MB/f` W, `57.1 -> 51.9 MB/f` R):**
//!    - All 40 fast-tracked pool buffers got `created|Ok(())`, cutting pool writes 48%.
//!    - However, because `GIANT_POOL_BYTES = 12 MiB` lumped 12..48 MiB into one tier and
//!      `batch::in_turn()` sorts ascending by size, `0x705f8f0000` (48 MiB), `0x7071340000` (36 MiB),
//!      and `0x7073840000` (24 MiB) still finished last (1.9 s after 384 B..8 MiB buffers).
//!    - Tiered priority (`Mega >= 24 MiB` > `Giant >= 12 MiB` > `Large >= 4 MiB` > `Small >= 64 KiB`)
//!      moves the 24–48 MiB buffers in Batch #1 before smaller pool buffers.
//! 2. **`host.cooling` (`128.4 -> 175.5 MB/f` R, `34.5 -> 6.3 MB/f` W):**
//!    - `join_collateral_blocked = 558` cut `lease.joined_pages` 79% (`12,373 -> 2,580`),
//!      `collateral_bytes = 551.2 MB` (84.8%), `page.quarantine_bytes = 729.9 MB` (97.9% = 11,138 pages).
//!    - `until_capped = 0` (`EXTRA_HOLD_CAP = 32` matched `raw_base = 30`).
//!    - `COLLATERAL_CAP_FRAMES = 48` caused `lease.extended` to jump `75 -> 440` (5.9×) and
//!      `page.open_bytes` `2.2 -> 37.1 MiB`.
//!    - The content probe only sampled `1,758` pages and released `520` (4.7%) in `28 ms` total
//!      while `203` changed entries occupied 40% of `PROBE_SLOTS = 512`. See `cooling_slim_v2_probe.rs`.
//!    - `FIRST_PROBATION = 120` is intentionally preserved (shrinking it to 48 spiked CPU faults
//!      5.1× in `r200-w6-rt-all-v2`).
//!
//! Telemetry: `vram_tiles.cooling_slim_v2.*`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

#[path = "cooling_slim_v2_probe.rs"]
mod probe;

#[allow(unused_imports)]
pub(crate) use probe::{
    EDGE_SUBPAGE_MASK, PROBE_BATCH, PROBE_MIN_GAP_FRAMES, PROBE_SLOTS, ProbeBook, ProbeVerdict,
    SUBPAGE_BYTES, SubpageDigest, may_probe_release, probe_and_release, probe_and_release_with,
};
#[cfg(test)]
pub(crate) use probe::PROBE_BOOK;

/// Maximum hold extension (frames) for a purely `Cause::Collateral` view or non-root lease view
/// without a live struck cooldown of its own (`48 -> 24` after `r200-w8-shaders-14` saw
/// `lease.extended` jump 75 -> 440 and `host.cooling` R grow 128.4 -> 175.5 MB/f).
pub(crate) const COLLATERAL_CAP_FRAMES: u64 = 24;
/// Maximum hold cap (frames) for transient `Cause::Until` mixed-view quarantines (permanent banned
/// views still start at `LONG_HOLD = 600` and are never capped here).
pub(crate) const UNTIL_MAX_FRAMES: u64 = 128;
/// Maximum extra frames a `Cause::Until` quarantine may extend past a finite `cause_hold`
/// (aligned with `args_split::SPLIT_EXTRA_HOLD_CAP = 16`).
pub(crate) const EXTRA_HOLD_CAP: u64 = 16;
/// Fine-grid ceiling in `backoff::next_on`: holds below this round to 16 frames instead of 64.
pub(crate) const FINE_BELOW_FRAMES: u64 = 1024;
/// Maximum pages joined into one fallback demotion (root views); collateral views never join.
pub(crate) const MAX_JOIN_PAGES: usize = 128;
/// Pool-buffer priority tiers when `pcie_slim_v3` is off.
/// Tier 3 (Mega >= 24 MiB) catches `0x7073840000` (24 MiB), `0x7068000000` (24 MiB),
/// `0x7082a20000` (25 MiB), `0x7071340000` (36 MiB), and `0x705f8f0000` (48 MiB) in Batch #1.
pub(crate) const MEGA_POOL_BYTES: u64 = 24 << 20;
pub(crate) const GIANT_POOL_BYTES: u64 = 12 << 20;
pub(crate) const LARGE_POOL_BYTES: u64 = 4 << 20;
/// Effective minimum fast-track size for aligned pool buffers when `cooling_slim_v2` is active.
pub(crate) const SLIM_MIN_POOL_BYTES: u64 = 64 << 10;

static C_COLLATERAL_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_FRAMES_SAVED: AtomicU64 = AtomicU64::new(0);
static C_UNTIL_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_UNTIL_FRAMES_SAVED: AtomicU64 = AtomicU64::new(0);
static C_JOIN_COLLATERAL_BLOCKED: AtomicU64 = AtomicU64::new(0);
static C_JOIN_PAGES_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_DIRECT_SETTLES: AtomicU64 = AtomicU64::new(0);
static C_LEASE_EXT_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_POOL_MEGA_PRIO: AtomicU64 = AtomicU64::new(0);
static C_POOL_GIANT_PRIO: AtomicU64 = AtomicU64::new(0);
static C_POOL_SMALL_DEFERRED: AtomicU64 = AtomicU64::new(0);
static C_POOL_CREATED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

pub(crate) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_enabled(std::env::var("VICTORY_COOLING_SLIM_V2").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_COOLING_SLIM_V2` is active (default OFF; `1|on|true`, cached `AtomicU8`).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Caps a `Cause::Collateral` hold to `now + COLLATERAL_CAP_FRAMES`. Never increases `until`.
#[inline]
pub(crate) fn cap_collateral_with(on: bool, until: u64, now: u64) -> (u64, u64) {
    if !on {
        return (until, 0);
    }
    let capped = until.min(now.saturating_add(COLLATERAL_CAP_FRAMES));
    (capped, until.saturating_sub(capped))
}

#[inline]
pub(crate) fn cap_collateral(until: u64, now: u64) -> u64 {
    let (capped, saved) = cap_collateral_with(enabled(), until, now);
    if saved != 0 {
        C_COLLATERAL_CAPPED.fetch_add(1, Relaxed);
        C_COLLATERAL_FRAMES_SAVED.fetch_add(saved, Relaxed);
    }
    capped
}

/// Caps a finite `Cause::Until` quarantine hold to `cause_hold + EXTRA_HOLD_CAP` (16-frame grid),
/// never shortening below `cause_hold`.
#[inline]
pub(crate) fn cap_until_with(on: bool, planned: u64, cause_hold: u64) -> (u64, u64) {
    if !on {
        return (planned, 0);
    }
    let cap = cause_hold
        .saturating_add(EXTRA_HOLD_CAP)
        .checked_next_multiple_of(16)
        .unwrap_or(u64::MAX);
    let capped = planned.min(cap).max(cause_hold);
    (capped, planned.saturating_sub(capped))
}

#[inline]
pub(crate) fn cap_until(planned: u64, cause_hold: u64) -> u64 {
    let (capped, saved) = cap_until_with(enabled(), planned, cause_hold);
    if saved != 0 {
        C_UNTIL_CAPPED.fetch_add(1, Relaxed);
        C_UNTIL_FRAMES_SAVED.fetch_add(saved, Relaxed);
    }
    capped
}

/// Effective `mixedq` max hold for transient `Cause::Until` views (permanent views are untouched).
#[inline]
pub(crate) fn until_max_frames(default_max: u64) -> u64 {
    if enabled() { default_max.min(UNTIL_MAX_FRAMES) } else { default_max }
}

/// Effective `FINE_BELOW` threshold in `backoff::next_on`.
#[inline]
pub(crate) fn fine_below(default_below: u64) -> u64 {
    if enabled() { default_below.max(FINE_BELOW_FRAMES) } else { default_below }
}

/// Maximum pages a fallback demotion may transitively join from overlapping views.
/// Returns `0` for `Cause::Collateral` (breaks domino chains) and [`MAX_JOIN_PAGES`] for roots.
#[inline]
pub(crate) fn join_page_limit_for(on: bool, join_on: bool, root: bool) -> usize {
    if !join_on {
        return 0;
    }
    if !on {
        return usize::MAX;
    }
    if root { MAX_JOIN_PAGES } else { 0 }
}

#[inline]
pub(crate) fn note_join_collateral_blocked() {
    C_JOIN_COLLATERAL_BLOCKED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_join_capped() {
    C_JOIN_PAGES_CAPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_direct_settle() {
    C_DIRECT_SETTLES.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_lease_ext_capped() {
    C_LEASE_EXT_CAPPED.fetch_add(1, Relaxed);
}

/// Pool priority tier for a buffer length: 3 (Mega >= 24 MiB), 2 (Giant >= 12 MiB),
/// 1 (Large >= 4 MiB), 0 (< 4 MiB).
#[inline]
pub(crate) fn pool_priority_tier(len: u64) -> u8 {
    if len >= MEGA_POOL_BYTES {
        3
    } else if len >= GIANT_POOL_BYTES {
        2
    } else if len >= LARGE_POOL_BYTES {
        1
    } else {
        0
    }
}

/// Tiered pool priority filter when `pcie_slim_v3` is off: only buffers in the highest occupied
/// tier among queued priority buffers report `true`, so 24–48 MiB mega buffers move in Batch #1
/// ahead of 12–20 MiB giants, 4–11 MiB large buffers, and < 4 MiB small buffers.
#[inline]
pub(crate) fn tiered_priority_filter(on: bool, v3_on: bool, max_tier: u8, len: u64) -> bool {
    if !on || v3_on || max_tier == 0 {
        return true;
    }
    pool_priority_tier(len) >= max_tier
}

#[inline]
pub(crate) fn note_pool_priority_decision(tier: u8, deferred: bool) {
    if deferred {
        C_POOL_SMALL_DEFERRED.fetch_add(1, Relaxed);
    } else if tier >= 3 {
        C_POOL_MEGA_PRIO.fetch_add(1, Relaxed);
    } else if tier >= 2 {
        C_POOL_GIANT_PRIO.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(crate) fn note_pool_created() {
    C_POOL_CREATED.fetch_add(1, Relaxed);
}

/// Effective minimum fast-track byte length when `cooling_slim_v2` is on (`64 KiB` vs `1 MiB`).
#[inline]
pub(crate) fn effective_pool_min_bytes(default_min: u64) -> u64 {
    if enabled() { default_min.min(SLIM_MIN_POOL_BYTES) } else { default_min }
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("collateral_capped", C_COLLATERAL_CAPPED.load(Relaxed)),
        ("collateral_frames_saved", C_COLLATERAL_FRAMES_SAVED.load(Relaxed)),
        ("until_capped", C_UNTIL_CAPPED.load(Relaxed)),
        ("until_frames_saved", C_UNTIL_FRAMES_SAVED.load(Relaxed)),
        ("join_collateral_blocked", C_JOIN_COLLATERAL_BLOCKED.load(Relaxed)),
        ("join_pages_capped", C_JOIN_PAGES_CAPPED.load(Relaxed)),
        ("direct_settles", C_DIRECT_SETTLES.load(Relaxed)),
        ("lease_ext_capped", C_LEASE_EXT_CAPPED.load(Relaxed)),
        ("pool_mega_prioritized", C_POOL_MEGA_PRIO.load(Relaxed)),
        ("pool_giant_prioritized", C_POOL_GIANT_PRIO.load(Relaxed)),
        ("pool_small_deferred", C_POOL_SMALL_DEFERRED.load(Relaxed)),
        ("pool_created", C_POOL_CREATED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.cooling_slim_v2.{name}"), v));
    }
    probe::probe_counts(out);
}

#[cfg(test)]
#[path = "cooling_slim_v2_tests.rs"]
mod tests;
