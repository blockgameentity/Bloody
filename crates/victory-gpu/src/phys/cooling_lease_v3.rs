//! `VICTORY_COOLING_LEASE_V3` (default OFF; `1|on|true`, trimmed ASCII case-insensitive, cached
//! `AtomicU8`, no shader cache key change): eliminates the `settle_direct` sliding re-extension
//! loop and separates genuinely CPU-faulted/banned pages from clean collateral pages.
//!
//! ## Live evidence (`r200-w7-rt-safe` -> `r200-w8-shaders-14` -> `r200-w9-shaders-19[-safe]`)
//! - `placement rt`: `host.cooling` R jumped `128.4 -> 175.5 MB/f` (`w8-14`) and `258.1 MB/f`
//!   (`w9-19-safe`, 36.8% of all host reads!), `cooling.page.quarantine_bytes` reached
//!   `1,178 MB` (vs only `39.6 MB` `page.cpu_bytes` — 30× amplification), and
//!   `cooling.probe` confirmed **70–84%** of quarantined pages were unchanged.
//! - Root cause in `vram_tiles_lease_sweep.rs::settle_direct`:
//!   1. `coll_cap = now + COLLATERAL_CAP_FRAMES (24)` slid forward on every tick while
//!      `GRID_FRAMES (64) <= near - now`, so `v.until <= near && coll_cap > v.until` fired on
//!      every sweep forever (`lease.extended`: `75 -> 440 -> 809`, `lease_ext_capped`: `0 -> 588 -> 2080`).
//!   2. Each sliding extension pushed `(v.keys.clone(), Some(blocked), 0)` to `drain`,
//!      wholesale re-quarantining clean collateral pages (including pages already released by
//!      `cooling_slim_v2_probe`).
//!   3. `look()` ran `while v.until <= near && v.asked < pages` on collateral views too,
//!      promoting them into `v.own = renewed, v.hard = true` (`held_page_s.hard`: `128,103`).
//!   4. `join()` still dragged `3,258` clean neighbour pages across `147` joins in `w9-19-safe`.
//!
//! ## Fixes under `VICTORY_COOLING_LEASE_V3=1`
//! 1. **Anchored (non-sliding) cumulative caps:** deadlines are anchored to `v.admitted_at`,
//!    never `now`. Collateral views (`!root_owned` with zero own struck/hard cooldown) cap at
//!    `initial_until.min(admitted_at + COLLATERAL_MAX_HOLD_FRAMES)` with `COLLATERAL_MAX_EXT = 0`
//!    and never inherit a neighbour's extension. Root views cap at `ROOT_MAX_HOLD_FRAMES`
//!    (`HARD_MAX_HOLD_FRAMES` for direct `is_host`/excluded pages), `ROOT_MAX_EXT = 2` extensions
//!    per hold episode, with `MIN_EXTEND_DELTA_FRAMES` hysteresis to prevent micro-drift churn.
//! 2. **Immediate clean collateral exit:** once a collateral view's faulted root neighbour
//!    settles (`neigh_block <= now`) or its bounded initial hold expires, it drops immediately
//!    and releases clean pages (`need` in `drain` only counts held rooted views for clean pages).
//! 3. **Faulted-only re-quarantine on extension:** when a root view legitimately extends,
//!    `drain` uses `WorkKind::ExtendFaultedOnly(until)` so clean collateral pages are never
//!    re-quarantined; only pages with a live strike or own cooldown stay extended, while
//!    `TileRegistry` permanently preserves `host_pages` bans and strike counts (100% coherence).
//! 4. **No collateral poisoning in `look()` and no proactive `join()` blasts.**
//!
//! Telemetry: `vram_tiles.cooling_lease_v3.*`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// Maximum total hold (frames) from `admitted_at` for a collateral view with zero own faults.
/// Aligned with `cooling_slim_v2::COLLATERAL_CAP_FRAMES` (24) so collateral views exit promptly.
pub(crate) const COLLATERAL_MAX_HOLD_FRAMES: u64 = 24;
/// Maximum lease extensions allowed for a clean collateral view (never re-extends).
pub(crate) const COLLATERAL_MAX_EXT: u16 = 0;
/// Maximum total hold (frames) from `admitted_at` for a rooted view with transient cooldowns.
pub(crate) const ROOT_MAX_HOLD_FRAMES: u64 = 128;
/// Maximum total hold (frames) from `admitted_at` for a rooted view with a direct banned/excluded page.
pub(crate) const HARD_MAX_HOLD_FRAMES: u64 = 192;
/// Maximum lease extensions allowed for a rooted view in one hold episode.
pub(crate) const ROOT_MAX_EXT: u16 = 1;
/// Minimum extension delta (frames) required to trigger a root lease extension (hysteresis).
pub(crate) const MIN_EXTEND_DELTA_FRAMES: u64 = 16;
/// Proactive `join()` page limit under v3 (0 = never blast overlapping clean neighbours).
pub(crate) const MAX_JOIN_PAGES: usize = 0;
/// Maximum admission hold (frames) for `Cause::Other` mixed views under v3.
/// In `r200-w12-rt-warm`, 364/452 (80.5%) of `quarantine.views` were `Cause::Other` and bypassed
/// `cooling_slim_v2`/`seam_adapt_v2`/`pcie_slim_v3` caps, doubling up to 19,200 frames.
pub(crate) const OTHER_MAX_HOLD_FRAMES: u64 = 64;
/// Maximum quarantine hold (frames) for a `Cause::Permanent` view's non-banned pages under v3.
/// The banned page itself remains permanently protected in `TileRegistry::host_pages`.
pub(crate) const PERMANENT_CLEAN_HOLD_FRAMES: u64 = HARD_MAX_HOLD_FRAMES;
/// Minimum/maximum clean-expiry quiet window (frames) before v3 resets a view's backoff `repeats`.
pub(crate) const BACKOFF_RESET_MIN_FRAMES: u64 = 64;
pub(crate) const BACKOFF_RESET_MAX_FRAMES: u64 = 240;

/// Classification of a mixed-view admission for `cooling_lease_v3` capping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdmitKind {
    Collateral,
    Until,
    Other,
    Permanent,
}

static C_SETTLES: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_EXITED_CLEAN: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_EXT_BLOCKED: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_SHORTENED: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_ADMIT_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_QUARANTINES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static C_CLEAN_PAGES_RESCUED: AtomicU64 = AtomicU64::new(0);
static C_CLEAN_FRAMES_RESCUED: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_OTHER_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_UNTIL_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_PERMANENT_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_FRAMES_SAVED: AtomicU64 = AtomicU64::new(0);
static C_BACKOFF_RESETS: AtomicU64 = AtomicU64::new(0);
static C_ROOT_EXTENDED: AtomicU64 = AtomicU64::new(0);
static C_ROOT_EXT_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_EXT_COUNT_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_EXT_HYSTERESIS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_HARD_RENEW_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_CLEAN_EXT_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_FAULTED_EXT_KEPT: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_PAGES_FREED: AtomicU64 = AtomicU64::new(0);
static C_JOINS_SKIPPED: AtomicU64 = AtomicU64::new(0);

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
    let on = parse_enabled(std::env::var("VICTORY_COOLING_LEASE_V3").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_COOLING_LEASE_V3` is active (default OFF; `1|on|true`, cached `AtomicU8`).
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

/// Input snapshot describing one held lease view for pure v3 settling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ViewInput {
    pub(crate) now: u64,
    pub(crate) near: u64,
    pub(crate) admitted_at: u64,
    pub(crate) initial_until: u64,
    pub(crate) until: u64,
    pub(crate) own: u64,
    pub(crate) cools: u64,
    pub(crate) struck: u64,
    pub(crate) hard: bool,
    pub(crate) root_owned: bool,
    pub(crate) ext_count: u16,
    /// Latest `own.max(cools)` across direct 1-hop held root neighbours (0 if none).
    pub(crate) neigh_root_block: u64,
}

/// Decision produced by [`decide_settle`] for one held lease view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettleDecision {
    /// Leave the view untouched; `blocked` records the effective target frame.
    Keep { blocked: u64 },
    /// Shorten `until` to `new_until` and enqueue clean page release.
    Shorten { new_until: u64 },
    /// Extend a rooted view to `new_until` (faulted pages only; never re-quarantine clean pages).
    ExtendFaulted { new_until: u64 },
    /// Drop the view immediately and release clean collateral pages.
    Drop { clean_collateral: bool },
}

/// Pure, side-effect-free decision for a single held view under `VICTORY_COOLING_LEASE_V3`.
///
/// Guarantees:
/// - All caps are anchored to `admitted_at` (never sliding with `now`).
/// - Clean collateral views (`!root_owned`, no live own cooldown/strike/ban) NEVER extend.
/// - Clean collateral views exit immediately once `neigh_root_block <= now` or `now >= cap`.
/// - Rooted views extend at most [`ROOT_MAX_EXT`] times with [`MIN_EXTEND_DELTA_FRAMES`]
///   hysteresis and never past their anchored cap.
pub(crate) fn decide_settle(in_: ViewInput) -> (SettleDecision, SettleNotes) {
    let mut notes = SettleNotes::default();
    // Case 1: Clean collateral view (not a root, zero live own CPU strike).
    // Permanently banned (`hard`) pages are already protected forever in `reg.host_pages`,
    // and importer/sibling holds in `cools` are preserved by `shorten_quarantine` via `r.base`,
    // so neither justifies escalating a collateral view into a rooted extension.
    let has_own_cooldown = in_.cools > in_.now || in_.struck > in_.now;
    let has_own_strike = in_.struck > in_.now;
    if !in_.root_owned && !has_own_strike {
        let cap = in_.initial_until.min(in_.admitted_at.saturating_add(COLLATERAL_MAX_HOLD_FRAMES));
        if in_.neigh_root_block <= in_.now || in_.now >= cap {
            notes.collateral_exited_clean = true;
            return (SettleDecision::Drop { clean_collateral: true }, notes);
        }
        if in_.neigh_root_block > cap || in_.neigh_root_block > in_.until {
            notes.collateral_ext_blocked = true;
        }
        let target = in_.neigh_root_block.min(cap).min(in_.until);
        if target <= in_.now {
            notes.collateral_exited_clean = true;
            return (SettleDecision::Drop { clean_collateral: true }, notes);
        }
        if target < in_.until {
            notes.collateral_shortened = true;
            return (SettleDecision::Shorten { new_until: target }, notes);
        }
        return (SettleDecision::Keep { blocked: target }, notes);
    }

    // Case 2: Rooted view or view directly containing a struck/cooling/banned page.
    // Once `look()` has run near expiry (`until <= near`), a rooted view with zero live own
    // cooldown/strike and no banned/excluded page is clean: drop it immediately rather than
    // holding all clean pages (e.g. 208-page `fa264909` / 97-page `eed314ce`) until `initial_until`.
    if !has_own_cooldown && !in_.hard && in_.until <= in_.near {
        notes.collateral_exited_clean = true;
        return (SettleDecision::Drop { clean_collateral: true }, notes);
    }
    let max_hold = if in_.hard { HARD_MAX_HOLD_FRAMES } else { ROOT_MAX_HOLD_FRAMES };
    let cap = in_.admitted_at.saturating_add(max_hold).max(in_.initial_until.min(in_.admitted_at.saturating_add(HARD_MAX_HOLD_FRAMES)));
    let own_block = in_.own.max(in_.cools).max(in_.struck);
    // Never inherit a neighbour root's hold deadline onto a rooted view: `ExtendFaultedOnly`
    // only keeps faulted pages anyway, and inflating `v.blocked` traps all clean pages of the
    // rooted view in `drain`'s `need` mask (`r200-w11-rt-warm`: 615 root_ext_capped, 4598
    // hysteresis skips, 857 MB quarantine vs 2.6 MB CPU bytes).
    let raw_block = own_block;
    if in_.neigh_root_block > own_block && in_.neigh_root_block > in_.until {
        notes.collateral_ext_blocked = true;
    }
    let blocked = if raw_block > cap {
        notes.root_ext_capped = true;
        cap
    } else {
        raw_block
    };

    if blocked <= in_.now {
        return (SettleDecision::Drop { clean_collateral: false }, notes);
    }
    if in_.until <= in_.near && blocked > in_.until {
        if in_.ext_count >= ROOT_MAX_EXT {
            notes.ext_count_capped = true;
            return (SettleDecision::Keep { blocked: in_.until }, notes);
        }
        if blocked.saturating_sub(in_.until) < MIN_EXTEND_DELTA_FRAMES {
            notes.ext_hysteresis_skipped = true;
            return (SettleDecision::Keep { blocked: in_.until }, notes);
        }
        notes.root_extended = true;
        return (SettleDecision::ExtendFaulted { new_until: blocked }, notes);
    }
    if blocked < in_.until {
        return (SettleDecision::Shorten { new_until: blocked }, notes);
    }
    (SettleDecision::Keep { blocked }, notes)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SettleNotes {
    pub(crate) collateral_exited_clean: bool,
    pub(crate) collateral_ext_blocked: bool,
    pub(crate) collateral_shortened: bool,
    pub(crate) root_extended: bool,
    pub(crate) root_ext_capped: bool,
    pub(crate) ext_count_capped: bool,
    pub(crate) ext_hysteresis_skipped: bool,
}

pub(crate) fn record_settle_notes(n: SettleNotes) {
    if n.collateral_exited_clean {
        C_COLLATERAL_EXITED_CLEAN.fetch_add(1, Relaxed);
    }
    if n.collateral_ext_blocked {
        C_COLLATERAL_EXT_BLOCKED.fetch_add(1, Relaxed);
    }
    if n.collateral_shortened {
        C_COLLATERAL_SHORTENED.fetch_add(1, Relaxed);
    }
    if n.root_extended {
        C_ROOT_EXTENDED.fetch_add(1, Relaxed);
    }
    if n.root_ext_capped {
        C_ROOT_EXT_CAPPED.fetch_add(1, Relaxed);
    }
    if n.ext_count_capped {
        C_EXT_COUNT_CAPPED.fetch_add(1, Relaxed);
    }
    if n.ext_hysteresis_skipped {
        C_EXT_HYSTERESIS_SKIPPED.fetch_add(1, Relaxed);
    }
}

/// Caps a collateral view's initial hold at admission time (never extends `until`).
#[inline]
pub(crate) fn cap_collateral_admit(until: u64, now: u64) -> u64 {
    let cap = now.saturating_add(COLLATERAL_MAX_HOLD_FRAMES);
    if until > cap {
        C_COLLATERAL_ADMIT_CAPPED.fetch_add(1, Relaxed);
        C_ADMIT_FRAMES_SAVED.fetch_add(until - cap, Relaxed);
        cap
    } else {
        until
    }
}

/// Pure hold cap for `mixedq::admit` under `VICTORY_COOLING_LEASE_V3`.
/// Never shortens a live `cause_hold` on `AdmitKind::Until` and never increases `planned_until`.
#[inline]
pub(crate) fn cap_admit_hold_pure(kind: AdmitKind, planned_until: u64, cause_hold: Option<u64>, now: u64) -> (u64, u64) {
    let cap = match kind {
        AdmitKind::Collateral => now.saturating_add(COLLATERAL_MAX_HOLD_FRAMES),
        AdmitKind::Other => now.saturating_add(OTHER_MAX_HOLD_FRAMES),
        AdmitKind::Permanent => now.saturating_add(PERMANENT_CLEAN_HOLD_FRAMES),
        AdmitKind::Until => {
            let ch = cause_hold.unwrap_or(now);
            let extra = ch.saturating_add(MIN_EXTEND_DELTA_FRAMES).checked_next_multiple_of(16).unwrap_or(u64::MAX);
            extra.min(now.saturating_add(ROOT_MAX_HOLD_FRAMES)).max(ch)
        }
    };
    let capped = planned_until.min(cap);
    (capped, planned_until.saturating_sub(capped))
}

/// Caps a `mixedq::admit` hold under `VICTORY_COOLING_LEASE_V3` and updates admission telemetry.
#[inline]
pub(crate) fn cap_admit_hold(kind: AdmitKind, planned_until: u64, cause_hold: Option<u64>, now: u64) -> u64 {
    let (capped, saved) = cap_admit_hold_pure(kind, planned_until, cause_hold, now);
    if saved != 0 {
        C_ADMIT_FRAMES_SAVED.fetch_add(saved, Relaxed);
        match kind {
            AdmitKind::Collateral => C_COLLATERAL_ADMIT_CAPPED.fetch_add(1, Relaxed),
            AdmitKind::Other => C_ADMIT_OTHER_CAPPED.fetch_add(1, Relaxed),
            AdmitKind::Until => C_ADMIT_UNTIL_CAPPED.fetch_add(1, Relaxed),
            AdmitKind::Permanent => C_ADMIT_PERMANENT_CAPPED.fetch_add(1, Relaxed),
        };
    }
    capped
}

/// Maximum hold frame for clean non-tile, non-faulted pages of a mixed view under v3.
#[inline]
pub(crate) fn clean_sibling_cap(view_until: u64, now: u64) -> u64 {
    now.saturating_add(COLLATERAL_MAX_HOLD_FRAMES).min(view_until)
}

#[inline]
pub(crate) fn note_clean_page_rescued(frames_saved: u64) {
    C_COLLATERAL_QUARANTINES_AVOIDED.fetch_add(1, Relaxed);
    C_CLEAN_PAGES_RESCUED.fetch_add(1, Relaxed);
    C_CLEAN_FRAMES_RESCUED.fetch_add(frames_saved, Relaxed);
}

#[inline]
pub(crate) fn note_backoff_reset() {
    C_BACKOFF_RESETS.fetch_add(1, Relaxed);
}

/// Clamps a `look()` hard-page renewal for a rooted view to its anchored cap.
/// Returns `None` if renewal is disallowed (collateral view, extension cap, or past anchored cap).
#[inline]
pub(crate) fn cap_hard_renew(
    root_owned: bool,
    admitted_at: u64,
    current_own: u64,
    ext_count: u16,
    renewed: u64,
) -> Option<u64> {
    if !root_owned || ext_count >= ROOT_MAX_EXT {
        C_HARD_RENEW_CAPPED.fetch_add(1, Relaxed);
        return None;
    }
    let cap = admitted_at.saturating_add(HARD_MAX_HOLD_FRAMES);
    let target = renewed.min(cap);
    if target <= current_own {
        C_HARD_RENEW_CAPPED.fetch_add(1, Relaxed);
        return None;
    }
    Some(target)
}

#[inline]
pub(crate) fn note_settle() {
    C_SETTLES.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_clean_ext_skipped() {
    C_CLEAN_EXT_SKIPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_faulted_ext_kept() {
    C_FAULTED_EXT_KEPT.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_collateral_pages_freed(n: u64) {
    if n != 0 {
        C_COLLATERAL_PAGES_FREED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(crate) fn note_join_skipped() {
    C_JOINS_SKIPPED.fetch_add(1, Relaxed);
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("settles", C_SETTLES.load(Relaxed)),
        ("collateral_exited_clean", C_COLLATERAL_EXITED_CLEAN.load(Relaxed)),
        ("collateral_ext_blocked", C_COLLATERAL_EXT_BLOCKED.load(Relaxed)),
        ("collateral_shortened", C_COLLATERAL_SHORTENED.load(Relaxed)),
        ("collateral_admit_capped", C_COLLATERAL_ADMIT_CAPPED.load(Relaxed)),
        ("collateral_quarantines_avoided", C_COLLATERAL_QUARANTINES_AVOIDED.load(Relaxed)),
        ("clean_pages_rescued", C_CLEAN_PAGES_RESCUED.load(Relaxed)),
        ("clean_frames_rescued", C_CLEAN_FRAMES_RESCUED.load(Relaxed)),
        ("admit_other_capped", C_ADMIT_OTHER_CAPPED.load(Relaxed)),
        ("admit_until_capped", C_ADMIT_UNTIL_CAPPED.load(Relaxed)),
        ("admit_permanent_capped", C_ADMIT_PERMANENT_CAPPED.load(Relaxed)),
        ("admit_frames_saved", C_ADMIT_FRAMES_SAVED.load(Relaxed)),
        ("backoff_resets", C_BACKOFF_RESETS.load(Relaxed)),
        ("root_extended", C_ROOT_EXTENDED.load(Relaxed)),
        ("root_ext_capped", C_ROOT_EXT_CAPPED.load(Relaxed)),
        ("ext_count_capped", C_EXT_COUNT_CAPPED.load(Relaxed)),
        ("ext_hysteresis_skipped", C_EXT_HYSTERESIS_SKIPPED.load(Relaxed)),
        ("hard_renew_capped", C_HARD_RENEW_CAPPED.load(Relaxed)),
        ("clean_ext_skipped", C_CLEAN_EXT_SKIPPED.load(Relaxed)),
        ("faulted_ext_kept", C_FAULTED_EXT_KEPT.load(Relaxed)),
        ("collateral_pages_freed", C_COLLATERAL_PAGES_FREED.load(Relaxed)),
        ("joins_skipped", C_JOINS_SKIPPED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.cooling_lease_v3.{name}"), v));
    }
}

#[cfg(test)]
#[path = "cooling_lease_v3_tests.rs"]
mod tests;
