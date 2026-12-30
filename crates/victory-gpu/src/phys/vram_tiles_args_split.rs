//! Wiring between `vram_tiles::{written::args, written::no_hitch}`, `placement_kernels`, and
//! `vram_shadow::args::split` (`VICTORY_ARGS_SHADOW_SPLIT=1`, default OFF).
//!
//! When `VICTORY_ARGS_SHADOW_SPLIT` is off, every decision stays on the legacy paths unchanged.
//! When it is on:
//! - [`admit_range`] delegates to `vram_shadow::args::split::admit_against_args` (using
//!   `vram_shadow`'s own monotonic clock to avoid skew) and tracks `vram_tiles.args_host.split_*`
//!   counters.
//! - [`is_args_arena_exempt`] uses `is_args_arena_exempt_classified` so large buffers
//!   (`>= 256 KiB`) grazing a 2 MiB `args_arena` without exact `indirect_args` overlap are exempt.
//! - [`arena_blocks_page`] / [`arena_blocks_range`] prevent `vram_tiles_no_hitch`'s speculative
//!   2 MiB `args_arena` from blocking disjoint pages or large non-overlapping buffers.
//! - [`subpage_mask`] / [`overlaps_subpage`] expose 4 KiB sub-page precision inside 64 KiB granules.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::GRANULE;

use crate::phys::vram_shadow::args::split::{
    self, AdmitDecision, GranuleSplit, LARGE_BUFFER_EXEMPT_BYTES, is_args_arena_exempt_classified,
    subpage_mask_in_granule,
};

static C_ADMIT_CLEAR: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_PAGE_MATE: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_SUBPAGE_MATE: AtomicU64 = AtomicU64::new(0);
static C_ADMIT_LARGE_EXEMPT: AtomicU64 = AtomicU64::new(0);
static C_BLOCK_EXACT: AtomicU64 = AtomicU64::new(0);
static C_STALE_LOCAL_IGNORED: AtomicU64 = AtomicU64::new(0);
static C_STALE_PAGE_GUARD: AtomicU64 = AtomicU64::new(0);
static C_PERM_PAGE_GUARD: AtomicU64 = AtomicU64::new(0);

/// Whether `vram_shadow::args::split` (`VICTORY_ARGS_SHADOW_SPLIT=1`) is enabled.
#[inline]
pub(crate) fn enabled() -> bool {
    split::enabled()
}

/// Minimum byte length exempt from speculative `args_arena` blocks when no exact overlap exists.
#[inline]
pub(crate) const fn large_buffer_exempt_bytes() -> u64 {
    LARGE_BUFFER_EXEMPT_BYTES
}

/// Classifies `[start, start + len)` against live exact `indirect_args` spans under split mode,
/// falling back to `vram_tiles_args`'s exact `BYTE_RANGES` if `vram_shadow::args::split` has no
/// live hit (for example when `vram_shadow::args::note` was not armed).
#[inline]
pub(crate) fn admit_range(start: u64, len: u64) -> (GranuleSplit, AdmitDecision) {
    admit_range_at(start, len, super::local_now_ms())
}

#[inline]
fn admit_range_at(start: u64, len: u64, now_ms: u64) -> (GranuleSplit, AdmitDecision) {
    if len == 0 {
        return (GranuleSplit::Clear, AdmitDecision::AdmitClear);
    }
    if !enabled() {
        return if super::overlaps_bytes(start, len) {
            (GranuleSplit::ExactArgs, AdmitDecision::BlockExactArgs)
        } else if super::edge_only_disjoint(start, len) {
            (GranuleSplit::PageMateDisjoint, AdmitDecision::AdmitPageMateDisjoint)
        } else {
            (GranuleSplit::Clear, AdmitDecision::AdmitClear)
        };
    }
    let (gs, decision) = split::admit_against_args(start, len);
    let (gs, decision) = if gs == GranuleSplit::ExactArgs {
        (gs, decision)
    } else if let Some(local_gs) = classify_local_byte_ranges_at(start, len, now_ms) {
        match local_gs {
            GranuleSplit::ExactArgs => (GranuleSplit::ExactArgs, AdmitDecision::BlockExactArgs),
            GranuleSplit::SubpageMateDisjoint if gs != GranuleSplit::SubpageMateDisjoint => {
                if len >= LARGE_BUFFER_EXEMPT_BYTES {
                    (GranuleSplit::SubpageMateDisjoint, AdmitDecision::AdmitLargeArenaEdge)
                } else {
                    (GranuleSplit::SubpageMateDisjoint, AdmitDecision::AdmitSubpageMateDisjoint)
                }
            }
            GranuleSplit::PageMateDisjoint if gs == GranuleSplit::Clear => {
                if len >= LARGE_BUFFER_EXEMPT_BYTES {
                    (GranuleSplit::PageMateDisjoint, AdmitDecision::AdmitLargeArenaEdge)
                } else {
                    (GranuleSplit::PageMateDisjoint, AdmitDecision::AdmitPageMateDisjoint)
                }
            }
            _ => (gs, decision),
        }
    } else {
        (gs, decision)
    };
    record_decision(decision);
    (gs, decision)
}

#[inline]
fn record_decision(decision: AdmitDecision) {
    match decision {
        AdmitDecision::AdmitClear => C_ADMIT_CLEAR.fetch_add(1, Relaxed),
        AdmitDecision::AdmitPageMateDisjoint => C_ADMIT_PAGE_MATE.fetch_add(1, Relaxed),
        AdmitDecision::AdmitSubpageMateDisjoint => C_ADMIT_SUBPAGE_MATE.fetch_add(1, Relaxed),
        AdmitDecision::AdmitLargeArenaEdge => C_ADMIT_LARGE_EXEMPT.fetch_add(1, Relaxed),
        AdmitDecision::BlockExactArgs => C_BLOCK_EXACT.fetch_add(1, Relaxed),
    };
}

/// Classifies `[start, start + len)` against `vram_tiles_args::BYTE_RANGES` at 4 KiB sub-page
/// precision, ignoring entries older than `BYTE_RANGES_KEEP_MS` so ranges already expired in
/// `vram_shadow::args::split` do not permanently downgrade `Clear` back to mate/exact blocks.
/// Returns `None` if no fresh recorded byte range touches any overlapping 64 KiB granule.
fn classify_local_byte_ranges_at(start: u64, len: u64, now_ms: u64) -> Option<GranuleSplit> {
    if len == 0 {
        return None;
    }
    let end = start.saturating_add(len);
    let lo_page = start / GRANULE;
    let hi_page = end.saturating_sub(1) / GRANULE;
    super::with_timed_byte_ranges(|ranges| {
        if ranges.is_empty() {
            return None;
        }
        let mut mate = false;
        let mut sub_mate = false;
        let mut stale_skipped = 0u64;
        for &(a, b, last_ms) in ranges {
            if a >= b {
                continue;
            }
            let r_lo = a / GRANULE;
            let r_hi = b.saturating_sub(1) / GRANULE;
            if r_hi < lo_page || r_lo > hi_page {
                continue;
            }
            if now_ms.saturating_sub(last_ms) > super::BYTE_RANGES_KEEP_MS {
                stale_skipped += 1;
                continue;
            }
            mate = true;
            if a < end && start < b {
                return Some(GranuleSplit::ExactArgs);
            }
            let ov_lo = lo_page.max(r_lo);
            let ov_hi = hi_page.min(r_hi);
            for p in ov_lo..=ov_hi {
                let q_mask = subpage_mask_in_granule(p, start, end);
                let r_mask = subpage_mask_in_granule(p, a, b);
                if (q_mask & r_mask) != 0 {
                    sub_mate = true;
                }
            }
        }
        if stale_skipped != 0 {
            C_STALE_LOCAL_IGNORED.fetch_add(stale_skipped, Relaxed);
        }
        if sub_mate {
            Some(GranuleSplit::SubpageMateDisjoint)
        } else if mate {
            Some(GranuleSplit::PageMateDisjoint)
        } else {
            None
        }
    })
}

/// Whether `[start, start + len)` is a large buffer exempt from `args_arena` misclassification
/// under `VICTORY_ARGS_SHADOW_SPLIT=1` (always `false` when disabled).
#[inline]
pub(crate) fn is_args_arena_exempt(start: u64, len: u64) -> bool {
    if !enabled() || len < LARGE_BUFFER_EXEMPT_BYTES {
        return false;
    }
    let (gs, _) = admit_range(start, len);
    is_args_arena_exempt_classified(len, gs)
}

/// 16-bit mask of 4 KiB sub-pages containing exact `indirect_args` ranges in `va / GRANULE`.
pub(crate) fn subpage_mask(va: u64) -> u16 {
    let page = va / GRANULE;
    let now_ms = super::local_now_ms();
    let check_fresh = enabled();
    let mut mask = if check_fresh { split::args_subpage_mask(va) } else { 0 };
    super::with_timed_byte_ranges(|ranges| {
        for &(a, b, last_ms) in ranges {
            if a < b && (!check_fresh || now_ms.saturating_sub(last_ms) <= super::BYTE_RANGES_KEEP_MS) {
                mask |= subpage_mask_in_granule(page, a, b);
            }
        }
    });
    mask
}

/// Whether `[start, start + len)` shares at least one 4 KiB sub-page with an exact `indirect_args`
/// range (either in `vram_shadow::args::split` or `vram_tiles_args::BYTE_RANGES`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn overlaps_subpage(start: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let end = start.saturating_add(len);
    let lo_page = start / GRANULE;
    let hi_page = end.saturating_sub(1) / GRANULE;
    let check_fresh = enabled();
    let now_ms = super::local_now_ms();
    if check_fresh {
        let gs = split::classify_range_subpage(start, len);
        if matches!(gs, GranuleSplit::ExactArgs | GranuleSplit::SubpageMateDisjoint) {
            return true;
        }
    }
    super::with_timed_byte_ranges(|ranges| {
        ranges.iter().any(|&(a, b, last_ms)| {
            if a >= b || (check_fresh && now_ms.saturating_sub(last_ms) > super::BYTE_RANGES_KEEP_MS) {
                return false;
            }
            let r_lo = a / GRANULE;
            let r_hi = b.saturating_sub(1) / GRANULE;
            let ov_lo = lo_page.max(r_lo);
            let ov_hi = hi_page.min(r_hi);
            (ov_lo..=ov_hi).any(|p| (subpage_mask_in_granule(p, start, end) & subpage_mask_in_granule(p, a, b)) != 0)
        })
    })
}

/// Under `VICTORY_ARGS_SHADOW_SPLIT=1`, whether a classified 2 MiB `args_arena` should still block
/// the 64 KiB page at `va`. Only pages with an exact live `indirect_args` overlap stay blocked;
/// speculative untouched neighbor pages inside the 2 MiB arena are spared.
#[inline]
pub(crate) fn arena_blocks_page(va: u64) -> bool {
    let page_base = va & !(GRANULE - 1);
    let (_, decision) = admit_range(page_base, GRANULE);
    !decision.allows_shadow()
}

/// Under `VICTORY_ARGS_SHADOW_SPLIT=1`, whether a range `[start, start + len)` intersecting a
/// classified 2 MiB `args_arena` is genuinely blocked by exact `indirect_args` bytes (not a
/// disjoint page-/sub-page mate or an exempt large buffer grazing the arena).
#[inline]
pub(crate) fn arena_blocks_range(start: u64, len: u64) -> bool {
    let (_, decision) = admit_range(start, len);
    !decision.allows_shadow()
}

/// Whether any 64 KiB page of `[start, start + len)` is held in `vram_tiles_args::PAGES`
/// (bounded scan for diagnostic accuracy; large ranges short-circuit on `edge_only_disjoint`).
fn any_page_in_args(start: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let (lo, hi) = super::pages_of(start, len);
    if hi.saturating_sub(lo) < 64 {
        (lo..=hi).any(|p| super::contains(p.saturating_mul(GRANULE)))
    } else {
        super::edge_only_disjoint(start, len)
    }
}

/// Whether a stale (older than `BYTE_RANGES_KEEP_MS`) local byte range touches any granule of `[start, start + len)`.
fn has_stale_local_on_granule_at(start: u64, len: u64, now_ms: u64) -> bool {
    if len == 0 {
        return false;
    }
    let (lo_page, hi_page) = super::pages_of(start, len);
    super::with_timed_byte_ranges(|ranges| {
        ranges.iter().any(|&(a, b, last_ms)| {
            if a >= b || now_ms.saturating_sub(last_ms) <= super::BYTE_RANGES_KEEP_MS {
                return false;
            }
            let (r_lo, r_hi) = super::pages_of(a, b.saturating_sub(a));
            r_hi >= lo_page && r_lo <= hi_page
        })
    })
}

/// Diagnostic `(decision_label, args_exempt_flag)` for `placement_kernels.rs` when split mode is on.
/// When `admit_range` reports `AdmitClear` because `BYTE_RANGES` expired/is absent while permanent
/// `args::PAGES` still blocks sparse 64 KiB tiles, reports `stale_page_guard` or `perm_page_guard`
/// instead of misleadingly printing `clear`.
#[inline]
pub(crate) fn split_diag(start: u64, len: u64) -> Option<(&'static str, u8)> {
    split_diag_at(start, len, super::local_now_ms())
}

fn split_diag_at(start: u64, len: u64, now_ms: u64) -> Option<(&'static str, u8)> {
    if !enabled() || len == 0 {
        return None;
    }
    let (gs, decision) = admit_range_at(start, len, now_ms);
    let exempt = u8::from(is_args_arena_exempt_classified(len, gs));
    if decision == AdmitDecision::AdmitClear && any_page_in_args(start, len) {
        if has_stale_local_on_granule_at(start, len, now_ms) {
            C_STALE_PAGE_GUARD.fetch_add(1, Relaxed);
            return Some(("stale_page_guard", exempt));
        }
        C_PERM_PAGE_GUARD.fetch_add(1, Relaxed);
        return Some(("perm_page_guard", exempt));
    }
    Some((decision.label(), exempt))
}

/// Exports `vram_tiles.args_host.split_*` counters.
pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("split_on", u64::from(enabled())),
        ("split_admit_clear", C_ADMIT_CLEAR.load(Relaxed)),
        ("split_admit_page_mate", C_ADMIT_PAGE_MATE.load(Relaxed)),
        ("split_admit_subpage_mate", C_ADMIT_SUBPAGE_MATE.load(Relaxed)),
        ("split_admit_large_exempt", C_ADMIT_LARGE_EXEMPT.load(Relaxed)),
        ("split_block_exact", C_BLOCK_EXACT.load(Relaxed)),
        ("split_stale_local_ignored", C_STALE_LOCAL_IGNORED.load(Relaxed)),
        ("split_stale_page_guarded", C_STALE_PAGE_GUARD.load(Relaxed)),
        ("split_perm_page_guarded", C_PERM_PAGE_GUARD.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.args_host.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_args_split_tests.rs"]
mod tests;
