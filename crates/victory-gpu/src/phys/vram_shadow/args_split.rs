//! `VICTORY_ARGS_SHADOW_SPLIT=1` (default OFF; `1|on|true`, trimmed ASCII case-insensitive;
//! runtime, no shader cache key change).
//!
//! Narrow sub-range isolation and faster cooldown recovery for `indirect_args` and transient
//! CPU-touch bans across `vram_shadow/{args,bans,calm,edge}.rs` and `pcie_slim_v3.rs`:
//!
//! 1. **Exact sub-range `indirect_args` isolation**: tracks exact `[start, end)` byte spans of
//!    actual indirect-argument/count records (`args::note`), separating them from copy/index-buffer
//!    places (`args::note_place`) and from 64 KiB page-mates. `args::inside` skips non-args
//!    (`n.args == 0`) entries and checks exact byte overlap so read-only/copy neighbors are not
//!    forced into sealed moves.
//! 2. **Span-splitting & strike decay (`bans.rs`)**: prevents a tiny overlapping ban from merging
//!    and poisoning a wider neighbor span (`[lo, hi)`), prevents a `Hard` ban from infecting
//!    non-overlapping neighbor bytes, decays expired non-`Hard` strikes after a quiet window, and
//!    uses shorter initial cooldowns for `Soft` / first `Store` bans (especially on never-CPU-
//!    touched `indirect_args` ranges) while keeping strike-4 permanent bans and `Store` weight 2.
//! 3. **Adaptive calm wait (`calm.rs`)**: raises the calm target from 35 ms to 55 ms (matching real
//!    18-25 fps GPU frames) and shrinks the search cap to 20 ms after consecutive give-ups so the
//!    shadow worker does not stall 100 ms per batch when the GPU is continuously busy.
//! 4. **Edge echo skip (`edge.rs`)**: when every changed host edge byte already equals the live
//!    shadow's VRAM byte bit-for-bit, refreshes the baseline without uploading a redundant patch
//!    or burning an `adopt_cap()` strike (bounded per shadow).
//! 5. **Tighter mixed-view quarantine cap (`pcie_slim_v3.rs`)**: when both `VICTORY_PCIE_SLIM_V3`
//!    and `VICTORY_ARGS_SHADOW_SPLIT` are enabled, caps `Cause::Until` extra hold to 16 frames
//!    (still never below `cause_hold`).
//!
//! Counters: `vram_shadow.args_split.*`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

#[path = "args_split_tracker.rs"]
mod tracker;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) use tracker::{AdmitDecision, GranuleSplit, LARGE_BUFFER_EXEMPT_BYTES, is_args_arena_exempt_classified, subpage_mask_in_granule};
use tracker::Tracker;

/// 64 KiB granule size used for page-mate classification.
pub(crate) const GRANULE: u64 = 64 << 10;
/// 4 KiB sub-page granularity inside a 64 KiB granule (16 sub-pages per granule).
pub(crate) const SUBPAGE_BYTES: u64 = 4096;
/// Maximum tracked exact indirect-argument byte spans (`3,990/4,096` saturated in `r200-w8-shaders-14`).
const MAX_RANGES: usize = 8192;
/// Stale tracked indirect-argument span expiry (ms), aligned with `args.rs::KEEP_MS`.
const KEEP_MS: u64 = 10_000;
/// Minimum interval (ms) between opportunistic stale-entry sweeps.
const PRUNE_EVERY_MS: u64 = 2_000;
/// Maximum shadow IDs tracked in the per-shadow edge-echo skip map.
const MAX_ECHO_SHADOWS: usize = 2048;

/// Faster first-strike cooldown for `Kind::Soft` bans under split mode (1 s vs 4 s legacy).
pub(crate) const SPLIT_SOFT_BASE_MS: u64 = 1000;
/// Faster first-strike cooldown for `Kind::Soft` on never-CPU-touched indirect-args ranges.
pub(crate) const SPLIT_GPU_ARGS_BASE_MS: u64 = 500;
/// Quiet duration after ban expiry before decaying a non-`Hard` strike count by 1.
pub(crate) const SPLIT_DECAY_QUIET_MS: u64 = 20_000;
/// Adaptive calm threshold (ms) matching 18-25 fps GPU frame times.
pub(crate) const SPLIT_CALM_MS: u64 = 55;
/// Fast search cap (ms) once consecutive give-ups show the GPU is continuously busy.
pub(crate) const SPLIT_FAST_MOST_MS: u64 = 20;
/// Consecutive give-ups before entering fast calm search mode.
pub(crate) const SPLIT_FAST_AFTER_GIVEN_UP: u32 = 2;
/// Extra-hold cap (frames) for `pcie_slim_v3::cap_until_hold` when split mode is also on.
pub(crate) const SPLIT_EXTRA_HOLD_CAP: u64 = 16;
/// Maximum consecutive equal-to-shadow edge baseline refreshes per shadow ID.
pub(crate) const MAX_ECHO_SKIPS_PER_SHADOW: u64 = 64;

/// How a byte range relates to tracked `indirect_args` byte spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Overlap {
    /// Neither overlaps any indirect-args bytes nor shares a 64 KiB granule with one.
    Clear,
    /// Shares a 64 KiB granule with an indirect-args range, but exact bytes are disjoint.
    PageMateDisjoint,
    /// Overlaps exact indirect-args bytes.
    ExactArgs,
}

static TRACKER: RwLock<Tracker> = RwLock::new(Tracker::new());
static NONEMPTY: AtomicBool = AtomicBool::new(false);
static ECHO_SKIPS: RwLock<Option<FxHashMap<u64, u64>>> = RwLock::new(None);
static CALM_GIVEN_UP_STREAK: AtomicU32 = AtomicU32::new(0);

static C_RANGES_NOTED: AtomicU64 = AtomicU64::new(0);
static C_RANGES_EXPIRED: AtomicU64 = AtomicU64::new(0);
static C_RANGES_EVICTED: AtomicU64 = AtomicU64::new(0);
static C_CLASSIFY_CLEAR: AtomicU64 = AtomicU64::new(0);
static C_CLASSIFY_MATE: AtomicU64 = AtomicU64::new(0);
static C_CLASSIFY_SUBMATE: AtomicU64 = AtomicU64::new(0);
static C_CLASSIFY_EXACT: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_PAGE_MATE: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_SUBPAGE_MATE: AtomicU64 = AtomicU64::new(0);
static C_BLOCK_EXACT_ARGS: AtomicU64 = AtomicU64::new(0);
static C_ARGS_ARENA_LARGE_EXEMPT: AtomicU64 = AtomicU64::new(0);
static C_SEAL_MATCHED: AtomicU64 = AtomicU64::new(0);
static C_SEAL_SKIPPED_NON_ARGS: AtomicU64 = AtomicU64::new(0);
static C_SEAL_SKIPPED_DISJOINT: AtomicU64 = AtomicU64::new(0);
static C_NAMED_ARGS: AtomicU64 = AtomicU64::new(0);
static C_NAMED_PLACE: AtomicU64 = AtomicU64::new(0);
static C_BAN_SPLIT_REMAINDERS: AtomicU64 = AtomicU64::new(0);
static C_BAN_STRIKES_DECAYED: AtomicU64 = AtomicU64::new(0);
static C_BAN_FAST_COOLDOWN: AtomicU64 = AtomicU64::new(0);
static C_BAN_CPU_TOUCHED_ARGS: AtomicU64 = AtomicU64::new(0);
static C_BAN_PAGE_MATE: AtomicU64 = AtomicU64::new(0);
static C_BAN_SUBPAGE_MATE: AtomicU64 = AtomicU64::new(0);
static C_BAN_EXACT_ARGS: AtomicU64 = AtomicU64::new(0);
static C_VERDICT_DISJOINT: AtomicU64 = AtomicU64::new(0);
static C_VERDICT_EXACT_ARGS: AtomicU64 = AtomicU64::new(0);
static C_CALM_FAST_WAITS: AtomicU64 = AtomicU64::new(0);
static C_CALM_MS_SAVED_EST: AtomicU64 = AtomicU64::new(0);
static C_EDGE_ECHO_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_EDGE_ECHO_BYTES: AtomicU64 = AtomicU64::new(0);
static C_EDGE_ARGS_OVERLAP: AtomicU64 = AtomicU64::new(0);
static C_EDGE_MATE_DISJOINT: AtomicU64 = AtomicU64::new(0);
static C_ARGS_VIEWS_DISJOINT: AtomicU64 = AtomicU64::new(0);
static C_ARGS_VIEWS_OVERLAP: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

/// Parses `VICTORY_ARGS_SHADOW_SPLIT`: default OFF; accepts trimmed ASCII case-insensitive `1|on|true`.
#[inline]
pub(crate) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_enabled(std::env::var("VICTORY_ARGS_SHADOW_SPLIT").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Release);
    on
}

/// Whether `VICTORY_ARGS_SHADOW_SPLIT` is enabled (cached `AtomicU8`, default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Acquire) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Records an exact `indirect_args` byte span `[address, address + len)`.
pub(crate) fn note_args_range(address: u64, len: u64, now_ms: u64) {
    if len == 0 {
        return;
    }
    let end = address.saturating_add(len);
    if NONEMPTY.load(Acquire) && TRACKER.read().contains_fresh(address, end, now_ms) {
        return;
    }
    let (added, expired, evicted) = TRACKER.write().insert(address, end, now_ms);
    NONEMPTY.store(true, Release);
    if added {
        C_RANGES_NOTED.fetch_add(1, Relaxed);
    }
    if expired != 0 {
        C_RANGES_EXPIRED.fetch_add(expired, Relaxed);
    }
    if evicted != 0 {
        C_RANGES_EVICTED.fetch_add(evicted, Relaxed);
    }
}

/// Classifies `[start, start + len)` at 4 KiB sub-page granularity against fresh tracked `indirect_args`.
pub(crate) fn classify_range_subpage(start: u64, len: u64) -> GranuleSplit {
    classify_range_subpage_at(start, len, super::bans::now_ms())
}

/// Deterministic variant of [`classify_range_subpage`] evaluated at `now_ms`.
pub(crate) fn classify_range_subpage_at(start: u64, len: u64, now_ms: u64) -> GranuleSplit {
    if len == 0 || !NONEMPTY.load(Acquire) {
        return GranuleSplit::Clear;
    }
    let gs = TRACKER.read().classify_granule(start, start.saturating_add(len), now_ms);
    match gs {
        GranuleSplit::Clear => C_CLASSIFY_CLEAR.fetch_add(1, Relaxed),
        GranuleSplit::PageMateDisjoint => C_CLASSIFY_MATE.fetch_add(1, Relaxed),
        GranuleSplit::SubpageMateDisjoint => C_CLASSIFY_SUBMATE.fetch_add(1, Relaxed),
        GranuleSplit::ExactArgs => C_CLASSIFY_EXACT.fetch_add(1, Relaxed),
    };
    gs
}

/// Returns the 16-bit mask of 4 KiB sub-pages containing fresh tracked `indirect_args` in `granule_va`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn args_subpage_mask(granule_va: u64) -> u16 {
    args_subpage_mask_at(granule_va, super::bans::now_ms())
}

/// Deterministic variant of [`args_subpage_mask`] evaluated at `now_ms`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn args_subpage_mask_at(granule_va: u64, now_ms: u64) -> u16 {
    if !NONEMPTY.load(Acquire) {
        return 0;
    }
    TRACKER.read().subpage_mask(granule_va, now_ms)
}

/// Classifies `[start, start + len)` against fresh tracked exact `indirect_args` byte spans.
pub(crate) fn classify_range(start: u64, len: u64) -> Overlap {
    match classify_range_subpage(start, len) {
        GranuleSplit::Clear => Overlap::Clear,
        GranuleSplit::PageMateDisjoint | GranuleSplit::SubpageMateDisjoint => Overlap::PageMateDisjoint,
        GranuleSplit::ExactArgs => Overlap::ExactArgs,
    }
}

/// Checks whether `[start, start + len)` is exempt from `args_arena` misclassification at `now_ms`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_args_arena_exempt_at(start: u64, len: u64, now_ms: u64) -> bool {
    if len < LARGE_BUFFER_EXEMPT_BYTES {
        return false;
    }
    let gs = classify_range_subpage_at(start, len, now_ms);
    let exempt = is_args_arena_exempt_classified(len, gs);
    if exempt {
        C_ARGS_ARENA_LARGE_EXEMPT.fetch_add(1, Relaxed);
    }
    exempt
}

/// Admission decision for `[start, start + len)` against tracked `indirect_args` spans.
pub(crate) fn admit_against_args(start: u64, len: u64) -> (GranuleSplit, AdmitDecision) {
    admit_against_args_at(start, len, super::bans::now_ms())
}

/// Deterministic admission decision for `[start, start + len)` evaluated at `now_ms`.
/// Disjoint 64 KiB page-mates, disjoint 4 KiB sub-page mates, and large buffers grazing a
/// 2 MiB `args_arena` without overlapping any exact `indirect_args` record are admitted;
/// exact overlapping `indirect_args` ranges stay strictly coherent.
pub(crate) fn admit_against_args_at(start: u64, len: u64, now_ms: u64) -> (GranuleSplit, AdmitDecision) {
    if len == 0 || !NONEMPTY.load(Acquire) {
        return (GranuleSplit::Clear, AdmitDecision::AdmitClear);
    }
    let end = start.saturating_add(len);
    let (gs, arena_mate) = {
        let t = TRACKER.read();
        let gs = t.classify_granule(start, end, now_ms);
        let arena_mate = len >= LARGE_BUFFER_EXEMPT_BYTES
            && gs != GranuleSplit::ExactArgs
            && t.has_arena_mate(start, end, now_ms);
        (gs, arena_mate)
    };
    let decision = match gs {
        GranuleSplit::ExactArgs => {
            C_CLASSIFY_EXACT.fetch_add(1, Relaxed);
            C_BLOCK_EXACT_ARGS.fetch_add(1, Relaxed);
            AdmitDecision::BlockExactArgs
        }
        GranuleSplit::Clear => {
            C_CLASSIFY_CLEAR.fetch_add(1, Relaxed);
            if arena_mate {
                C_ARGS_ARENA_LARGE_EXEMPT.fetch_add(1, Relaxed);
                AdmitDecision::AdmitLargeArenaEdge
            } else {
                AdmitDecision::AdmitClear
            }
        }
        GranuleSplit::PageMateDisjoint => {
            C_CLASSIFY_MATE.fetch_add(1, Relaxed);
            C_ADMIT_PAGE_MATE.fetch_add(1, Relaxed);
            if arena_mate {
                C_ARGS_ARENA_LARGE_EXEMPT.fetch_add(1, Relaxed);
                AdmitDecision::AdmitLargeArenaEdge
            } else {
                AdmitDecision::AdmitPageMateDisjoint
            }
        }
        GranuleSplit::SubpageMateDisjoint => {
            C_CLASSIFY_SUBMATE.fetch_add(1, Relaxed);
            C_ADMIT_SUBPAGE_MATE.fetch_add(1, Relaxed);
            if arena_mate {
                C_ARGS_ARENA_LARGE_EXEMPT.fetch_add(1, Relaxed);
                AdmitDecision::AdmitLargeArenaEdge
            } else {
                AdmitDecision::AdmitSubpageMateDisjoint
            }
        }
    };
    (gs, decision)
}

/// Fast O(1) seal check via the per-granule tracker for `args::inside`.
/// Returns `Some(true)` on exact overlap, `Some(false)` when no eviction occurred and the range
/// is clear or only a disjoint page-/sub-page-mate, and `None` when the caller must fall back
/// to scanning `NOTES` (evictions occurred or test override is active with empty tracker).
pub(crate) fn seal_via_tracker(start: u64, len: u64, now_ms: u64) -> Option<bool> {
    if !NONEMPTY.load(Acquire) {
        return None;
    }
    let (gs, evicted) = {
        let t = TRACKER.read();
        (t.classify_granule(start, start.saturating_add(len), now_ms), t.evicted)
    };
    match gs {
        GranuleSplit::ExactArgs => {
            C_CLASSIFY_EXACT.fetch_add(1, Relaxed);
            C_SEAL_MATCHED.fetch_add(1, Relaxed);
            Some(true)
        }
        GranuleSplit::PageMateDisjoint => {
            C_CLASSIFY_MATE.fetch_add(1, Relaxed);
            if evicted == 0 {
                C_SEAL_SKIPPED_DISJOINT.fetch_add(1, Relaxed);
                Some(false)
            } else {
                None
            }
        }
        GranuleSplit::SubpageMateDisjoint => {
            C_CLASSIFY_SUBMATE.fetch_add(1, Relaxed);
            if evicted == 0 {
                C_SEAL_SKIPPED_DISJOINT.fetch_add(1, Relaxed);
                Some(false)
            } else {
                None
            }
        }
        GranuleSplit::Clear => {
            C_CLASSIFY_CLEAR.fetch_add(1, Relaxed);
            if evicted == 0 { Some(false) } else { None }
        }
    }
}

#[inline]
pub(crate) fn note_ban_classification(gs: GranuleSplit) {
    match gs {
        GranuleSplit::PageMateDisjoint => {
            C_BAN_PAGE_MATE.fetch_add(1, Relaxed);
        }
        GranuleSplit::SubpageMateDisjoint => {
            C_BAN_SUBPAGE_MATE.fetch_add(1, Relaxed);
        }
        GranuleSplit::ExactArgs => {
            C_BAN_EXACT_ARGS.fetch_add(1, Relaxed);
        }
        GranuleSplit::Clear => {}
    }
}

#[inline]
pub(crate) fn note_verdict_classification(gs: GranuleSplit) {
    match gs {
        GranuleSplit::PageMateDisjoint | GranuleSplit::SubpageMateDisjoint => {
            C_VERDICT_DISJOINT.fetch_add(1, Relaxed);
        }
        GranuleSplit::ExactArgs => {
            C_VERDICT_EXACT_ARGS.fetch_add(1, Relaxed);
        }
        GranuleSplit::Clear => {}
    }
}

/// Whether `[start, end)` overlaps a fresh `indirect_args` range never marked CPU-touched.
pub(crate) fn is_gpu_only_args(start: u64, end: u64, now_ms: u64) -> bool {
    NONEMPTY.load(Acquire) && TRACKER.read().is_gpu_only_args(start, end, now_ms)
}

/// Marks tracked `indirect_args` spans overlapping `[start, end)` as CPU-touched.
pub(crate) fn mark_cpu_touched(start: u64, end: u64) {
    if !NONEMPTY.load(Acquire) {
        return;
    }
    let n = TRACKER.write().mark_cpu_touched(start, end);
    if n != 0 {
        C_BAN_CPU_TOUCHED_ARGS.fetch_add(n, Relaxed);
    }
}

/// Pure `args::inside` predicate under split mode: ignores non-args (`note_args == 0`) copy/IB
/// entries and checks exact byte overlap including straddling argument records.
#[inline]
pub(crate) fn seal_needed(range_start: u64, range_end: u64, note_addr: u64, note_args: u64) -> bool {
    if note_args == 0 {
        C_SEAL_SKIPPED_NON_ARGS.fetch_add(1, Relaxed);
        return false;
    }
    let hit = note_addr < range_end && range_start < note_addr.saturating_add(note_args);
    if hit {
        C_SEAL_MATCHED.fetch_add(1, Relaxed);
    }
    hit
}

#[inline]
pub(crate) fn note_named_kind(is_args: bool) {
    if is_args {
        C_NAMED_ARGS.fetch_add(1, Relaxed);
    } else {
        C_NAMED_PLACE.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(crate) fn note_ban_split_remainders(n: u64) {
    if n != 0 {
        C_BAN_SPLIT_REMAINDERS.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(crate) fn note_ban_strike_decayed() {
    C_BAN_STRIKES_DECAYED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_ban_fast_cooldown() {
    C_BAN_FAST_COOLDOWN.fetch_add(1, Relaxed);
}

/// Updates consecutive give-up streak for `calm.rs` and returns `(calm_ms, most_ms, fast_mode)`.
pub(crate) fn calm_budget(given_up_streak: u32) -> (u64, u64, bool) {
    if given_up_streak >= SPLIT_FAST_AFTER_GIVEN_UP {
        (SPLIT_CALM_MS, SPLIT_FAST_MOST_MS, true)
    } else {
        (SPLIT_CALM_MS, 100, false)
    }
}

/// Reads the live calm budget and records fast-mode telemetry.
pub(crate) fn current_calm_budget() -> (u64, u64, bool) {
    let (calm_ms, most_ms, fast) = calm_budget(CALM_GIVEN_UP_STREAK.load(Relaxed));
    if fast {
        C_CALM_FAST_WAITS.fetch_add(1, Relaxed);
        C_CALM_MS_SAVED_EST.fetch_add(100u64.saturating_sub(most_ms), Relaxed);
    }
    (calm_ms, most_ms, fast)
}

/// Records the result of a calm wait (`clear && !calm` increments streak; `calm` resets it).
pub(crate) fn record_calm_outcome(clear: bool, calm: bool) {
    if calm {
        CALM_GIVEN_UP_STREAK.store(0, Relaxed);
    } else if clear {
        let mut cur = CALM_GIVEN_UP_STREAK.load(Relaxed);
        while cur < u32::MAX {
            match CALM_GIVEN_UP_STREAK.compare_exchange_weak(cur, cur + 1, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }
}

/// Allows an equal-to-shadow edge baseline refresh (bounded per shadow ID).
pub(crate) fn allow_edge_echo_skip(shadow_id: u64, bytes: u64) -> bool {
    let mut guard = ECHO_SKIPS.write();
    let map = guard.get_or_insert_with(FxHashMap::default);
    if map.len() >= MAX_ECHO_SHADOWS && !map.contains_key(&shadow_id) {
        map.clear();
    }
    let count = map.entry(shadow_id).or_default();
    if *count >= MAX_ECHO_SKIPS_PER_SHADOW {
        return false;
    }
    *count += 1;
    C_EDGE_ECHO_SKIPPED.fetch_add(1, Relaxed);
    C_EDGE_ECHO_BYTES.fetch_add(bytes, Relaxed);
    true
}

/// Classifies a changed shadow edge range against tracked `indirect_args` byte spans.
pub(crate) fn note_edge_classification(start: u64, len: u64) {
    match classify_range(start, len) {
        Overlap::ExactArgs => {
            C_EDGE_ARGS_OVERLAP.fetch_add(1, Relaxed);
        }
        Overlap::PageMateDisjoint => {
            C_EDGE_MATE_DISJOINT.fetch_add(1, Relaxed);
        }
        Overlap::Clear => {}
    }
}

/// Records `pcie_slim_v3::note_args_view` overlap vs disjoint page-mate classification.
pub(crate) fn note_args_view_classification(overlaps: bool) {
    if overlaps {
        C_ARGS_VIEWS_OVERLAP.fetch_add(1, Relaxed);
    } else {
        C_ARGS_VIEWS_DISJOINT.fetch_add(1, Relaxed);
    }
}

/// Exports `vram_shadow.args_split.*` counters.
pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let (tracked, granules) = if NONEMPTY.load(Acquire) {
        let t = TRACKER.read();
        (t.count as u64, t.granules())
    } else {
        (0, 0)
    };
    out.push(("vram_shadow.args_split.on".into(), u64::from(enabled())));
    out.push(("vram_shadow.args_split.args_ranges_tracked".into(), tracked));
    out.push(("vram_shadow.args_split.args_granules_tracked".into(), granules));
    for (name, v) in [
        ("args_ranges_noted", &C_RANGES_NOTED),
        ("args_ranges_expired", &C_RANGES_EXPIRED),
        ("args_ranges_evicted", &C_RANGES_EVICTED),
        ("classify_clear", &C_CLASSIFY_CLEAR),
        ("classify_page_mate_disjoint", &C_CLASSIFY_MATE),
        ("classify_subpage_mate_disjoint", &C_CLASSIFY_SUBMATE),
        ("classify_exact_args", &C_CLASSIFY_EXACT),
        ("admitted_page_mate_disjoint", &C_ADMIT_PAGE_MATE),
        ("admitted_subpage_mate_disjoint", &C_ADMIT_SUBPAGE_MATE),
        ("blocked_exact_args", &C_BLOCK_EXACT_ARGS),
        ("args_arena_large_exempt", &C_ARGS_ARENA_LARGE_EXEMPT),
        ("seal_matched_args", &C_SEAL_MATCHED),
        ("seal_skipped_non_args", &C_SEAL_SKIPPED_NON_ARGS),
        ("seal_skipped_disjoint", &C_SEAL_SKIPPED_DISJOINT),
        ("named_args_only", &C_NAMED_ARGS),
        ("named_place_only", &C_NAMED_PLACE),
        ("ban_split_remainders", &C_BAN_SPLIT_REMAINDERS),
        ("ban_strikes_decayed", &C_BAN_STRIKES_DECAYED),
        ("ban_fast_cooldown", &C_BAN_FAST_COOLDOWN),
        ("ban_cpu_touched_args", &C_BAN_CPU_TOUCHED_ARGS),
        ("ban_page_mate_disjoint", &C_BAN_PAGE_MATE),
        ("ban_subpage_mate_disjoint", &C_BAN_SUBPAGE_MATE),
        ("ban_exact_args", &C_BAN_EXACT_ARGS),
        ("verdict_disjoint", &C_VERDICT_DISJOINT),
        ("verdict_exact_args", &C_VERDICT_EXACT_ARGS),
        ("calm_fast_waits", &C_CALM_FAST_WAITS),
        ("calm_ms_saved_est", &C_CALM_MS_SAVED_EST),
        ("edge_echo_skipped", &C_EDGE_ECHO_SKIPPED),
        ("edge_echo_bytes", &C_EDGE_ECHO_BYTES),
        ("edge_args_overlap", &C_EDGE_ARGS_OVERLAP),
        ("edge_page_mate_disjoint", &C_EDGE_MATE_DISJOINT),
        ("args_views_disjoint", &C_ARGS_VIEWS_DISJOINT),
        ("args_views_overlap", &C_ARGS_VIEWS_OVERLAP),
    ] {
        out.push((format!("vram_shadow.args_split.{name}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
pub(crate) fn test_reset() {
    TRACKER.write().clear();
    NONEMPTY.store(false, Release);
    *ECHO_SKIPS.write() = None;
    CALM_GIVEN_UP_STREAK.store(0, Relaxed);
}

#[cfg(test)]
#[path = "tests_args_split.rs"]
mod tests;
