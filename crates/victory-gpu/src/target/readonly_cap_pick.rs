//! Which cold textures the read-only cap evicts, how old they must be and how many per sweep.

use rustc_hash::FxHashMap;

use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct ColdCandidate {
    pub(super) key: usize,
    pub(super) last_used: u64,
    pub(super) vram_bytes: u64,
    pub(super) tracked_ptr: usize,
    pub(super) strong_count: usize,
}

/// Textures at or below this size are "tiny": each eviction costs the same `vkDestroyImage`, create
/// and detile as a large one and frees next to nothing (w250: 7,936 evictions freed 583 MiB).
pub(super) const TINY_BYTES: u64 = 64 << 10;

/// Whether this sweep may evict tiny textures at all: only at >= 10 % over the cap. They still go
/// after every larger cold texture (the order of [`pick_cold_victims_mode`]).
pub(super) fn tiny_allowed(live_bytes: u64, effective_cap: u64) -> bool {
    live_bytes.saturating_sub(effective_cap) >= effective_cap / 10
}

/// Picks up to `max_evict` cold candidates: unpinned first, then images this set can actually free,
/// then the **largest** first (oldest first among equals), so `need_free` is met with the fewest
/// evictions. Every candidate is already past the minimum age. Shared `TrackedImage` bytes are
/// credited toward `need_free` only when the last referencing alias in `strong_count` is selected.
#[cfg(test)]
pub(super) fn pick_cold_victims(
    candidates: Vec<ColdCandidate>,
    need_free: u64,
    max_evict: usize,
    pinned: &dyn Fn(usize) -> bool,
) -> (Vec<usize>, u64) {
    pick_cold_victims_mode(candidates, need_free, max_evict, true, pinned).0
}

/// [`pick_cold_victims`]; with `allow_pinned` false (soft-cap eviction with the thrash guard on)
/// pinned/reopened candidates are strictly excluded so active bindless textures never thrash even
/// if `freed < need_free`. Also returns how many were excluded.
pub(super) fn pick_cold_victims_mode(
    mut candidates: Vec<ColdCandidate>,
    need_free: u64,
    max_evict: usize,
    allow_pinned: bool,
    pinned: &dyn Fn(usize) -> bool,
) -> ((Vec<usize>, u64), u64) {
    if need_free == 0 || max_evict == 0 || candidates.is_empty() {
        return ((Vec::new(), 0), 0);
    }
    let mut pinned_skipped = 0u64;
    if !allow_pinned {
        let before = candidates.len();
        candidates.retain(|c| !pinned(c.key));
        pinned_skipped = before.saturating_sub(candidates.len()) as u64;
    }
    // Per shared image: (references left, youngest candidate's `last_used`).
    let mut images: FxHashMap<usize, (usize, u64)> = FxHashMap::default();
    let mut selected: FxHashMap<usize, usize> = FxHashMap::default();
    for c in &candidates {
        let entry = images.entry(c.tracked_ptr).or_insert((c.strong_count.max(1), c.last_used));
        entry.0 = entry.0.max(c.strong_count.max(1));
        entry.1 = entry.1.max(c.last_used);
        *selected.entry(c.tracked_ptr).or_insert(0) += 1;
    }
    candidates.sort_by_cached_key(|c| {
        let (refs, youngest) = images[&c.tracked_ptr];
        (
            allow_pinned && pinned(c.key),
            selected[&c.tracked_ptr] < refs,
            std::cmp::Reverse(c.vram_bytes),
            youngest,
            c.tracked_ptr,
            c.last_used,
            c.key,
        )
    });
    let mut out = Vec::new();
    let mut freed = 0u64;
    for c in candidates {
        if out.len() >= max_evict || freed >= need_free {
            break;
        }
        out.push(c.key);
        if let Some(rem) = images.get_mut(&c.tracked_ptr) {
            rem.0 = rem.0.saturating_sub(1);
            if rem.0 == 0 {
                freed = freed.saturating_add(c.vram_bytes);
            }
        }
    }
    ((out, freed), pinned_skipped)
}

/// Pressure-scaled minimum age floor (frames) based on recent reopen thrash %.
pub(super) fn pressure_age_floor(base_min_age: u64, reopen_pct: u64) -> u64 {
    let floor = if reopen_pct <= THRASH_LOW_PCT {
        MIN_AGE_PRESSURE_LOW_REOPEN
    } else if reopen_pct <= 10 {
        MIN_AGE_PRESSURE_MED_REOPEN
    } else {
        MIN_AGE_PRESSURE_HIGH_REOPEN
    };
    floor.min(base_min_age)
}

/// Scales minimum eviction age linearly from `base_min_age` at 0% overshoot down
/// to `pressure_age_floor(base_min_age, reopen_pct)` at >= 25% overshoot above `effective_cap`.
pub(super) fn effective_min_age(
    base_min_age: u64,
    live_bytes: u64,
    effective_cap: u64,
    reopen_pct: u64,
) -> u64 {
    if effective_cap == 0 || live_bytes <= effective_cap {
        return base_min_age;
    }
    let floor = pressure_age_floor(base_min_age, reopen_pct);
    if base_min_age <= floor {
        return base_min_age;
    }
    let overshoot = live_bytes - effective_cap;
    let full_scale = (effective_cap / 4).max(1);
    if overshoot >= full_scale {
        return floor;
    }
    let reduction = ((base_min_age - floor) as u128 * overshoot as u128 / full_scale as u128) as u64;
    base_min_age - reduction
}

/// Scales per-sweep victim limit with overshoot above `effective_cap` so large
/// overshoots drain promptly under `COOLDOWN_PRESSURE_FRAMES`.
pub(super) fn effective_max_evict(live_bytes: u64, effective_cap: u64) -> usize {
    if effective_cap == 0 || live_bytes <= effective_cap {
        return MAX_EVICT_PER_SWEEP;
    }
    let overshoot_pct = (live_bytes - effective_cap).saturating_mul(100) / effective_cap;
    if overshoot_pct >= 50 {
        2048
    } else if overshoot_pct >= 25 {
        1024
    } else if overshoot_pct >= 10 {
        512
    } else {
        MAX_EVICT_PER_SWEEP
    }
}

