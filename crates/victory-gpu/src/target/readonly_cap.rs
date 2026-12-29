//! Cold read-only placed-texture VRAM cap (`VICTORY_TEX_READONLY_CAP_MIB`).
//!
//! On large-VRAM GPUs (e.g. 24 GiB RTX 4090), driver-budget eviction (85% of
//! budget ~= 20.4 GiB) never triggers even when read-only title textures grow
//! past 6 GiB (duplicated with host memfd pages). This cap periodically scans
//! live read-only placed textures and retires only cold (`last_used <= frame -
//! min_age`), provably re-creatable (`!gpu_writable`, `!gpu_written`, in
//! `UPLOADED`, `!is_general`, no writable image usage, `!is_mapped`,
//! `prep::quiet`, source pages not released) textures via `made::retire` +
//! `heap_owners::reopen_for`.
//! Victims are taken largest first (`readonly_cap_pick.rs`); textures of 64 KiB or less only at
//! 10 % or more over the cap and after every larger one.
//!
//! Env switches:
//! - `VICTORY_TEX_READONLY_CAP_MIB` (default `3840` MiB; `0` = disabled)
//! - `VICTORY_TEX_READONLY_MAX_CAP_MIB` (default `4608` MiB; ceiling for adaptive thrash growth)
//! - `VICTORY_TEX_READONLY_MIN_AGE` (default `450` frames)
//! - `VICTORY_TEX_READONLY_THRASH_GUARD` (default `1`; `0` = disable adaptive reopen-thrash guard)

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Relaxed}};

use parking_lot::Mutex;

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

#[path = "readonly_cap_guard.rs"]
mod guard;
#[path = "readonly_cap_pick.rs"]
mod pick;
#[path = "readonly_cap_settings.rs"]
mod settings;
#[path = "rt_reuse.rs"]
mod rt_reuse;

#[cfg(test)]
use settings::{parse_settings, parse_settings_full};
use settings::settings;

#[cfg(test)]
use guard::adaptive_ceiling;
use guard::{SweepDecision, ThrashGuard};
use pick::*;

pub(super) const DEFAULT_CAP_MIB: u64 = 3840;
pub(super) const DEFAULT_MAX_CAP_MIB: u64 = 4608;
pub(super) const DEFAULT_MIN_AGE_FRAMES: u64 = 450;
const COOLDOWN_IDLE_FRAMES: u64 = 64;
const COOLDOWN_PRESSURE_FRAMES: u64 = 16;
const HYSTERESIS_PCT: u64 = 90;
const MAX_EVICT_PER_SWEEP: usize = 256;
const MIN_AGE_PRESSURE_LOW_REOPEN: u64 = 120;
const MIN_AGE_PRESSURE_MED_REOPEN: u64 = 180;
const MIN_AGE_PRESSURE_HIGH_REOPEN: u64 = 300;
const SHRINK_INTERVAL_FRAMES: u64 = 64;
const CAP_STEP_BYTES: u64 = 256 << 20;
const CAP_DECAY_BYTES: u64 = 256 << 20;
const REOPEN_WINDOW_FRAMES: u64 = 2400;
const REOPEN_PIN_BASE_FRAMES: u64 = 1800;
const THRASH_HIGH_PCT: u64 = 20;
const THRASH_LOW_PCT: u64 = 2;
const MIN_SAMPLE_EVICTIONS: u64 = 16;
const MIN_SAMPLE_REOPENS: u64 = 8;
const THRASH_SWEEPS_TO_RAISE: u32 = 2;
const CAP_BUMP_COOLDOWN_FRAMES: u64 = 1200;
const QUIET_SWEEPS_TO_DECAY: u32 = 4;
const BACKOFF_BASE_FRAMES: u64 = 256;
const MAX_TRACKED_KEYS: usize = 65_536;
const MAX_ADAPTIVE_BUDGET_PCT: u64 = 60;
/// `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT`.
///
/// Do NOT include `STORAGE_BIT (0x8)` or `COLOR_ATTACHMENT_BIT (0x10)`:
/// `victory_vulkan::translate::image_usage` unconditionally adds both to every
/// color image (and `gpu_detile` writes read-only placed textures via `STORAGE`
/// before transitioning them to `SHADER_READ_ONLY_OPTIMAL`). Rely on
/// `ResourceDesc::gpu_writable()`, `hazard::gpu_written()`, and `!is_general()`
/// for color images instead.
pub(super) const DEPTH_USAGE_BIT: u32 = 0x20;

static LAST_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
static LAST_SHRINK_FRAME: AtomicU64 = AtomicU64::new(0);
static LAST_HIT_LIMIT: AtomicU64 = AtomicU64::new(0);
static LIVE_READONLY_BYTES: AtomicU64 = AtomicU64::new(0);
static EFFECTIVE_CAP_BYTES: AtomicU64 = AtomicU64::new(0);
static EFFECTIVE_MIN_AGE_FRAMES: AtomicU64 = AtomicU64::new(DEFAULT_MIN_AGE_FRAMES);
static EVICTED_TOTAL: AtomicU64 = AtomicU64::new(0);
static FREED_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);
static SWEEPS_TOTAL: AtomicU64 = AtomicU64::new(0);
static REOPEN_SLOTS_TOTAL: AtomicU64 = AtomicU64::new(0);
static REOPENED_TOTAL: AtomicU64 = AtomicU64::new(0);
static LAST_REOPEN_PCT: AtomicU64 = AtomicU64::new(0);
static THRASH_EVENTS_TOTAL: AtomicU64 = AtomicU64::new(0);
static BACKOFF_ACTIVE: AtomicU64 = AtomicU64::new(0);
static RECENT_EVICTED_COUNT: AtomicUsize = AtomicUsize::new(0);

static SKIP_NOT_UPLOADED: AtomicU64 = AtomicU64::new(0);
static SKIP_WRITABLE_DESC: AtomicU64 = AtomicU64::new(0);
static SKIP_GENERAL: AtomicU64 = AtomicU64::new(0);
static SKIP_DEPTH: AtomicU64 = AtomicU64::new(0);
static SKIP_HAZARD: AtomicU64 = AtomicU64::new(0);
static SKIP_MAPPED: AtomicU64 = AtomicU64::new(0);
static SKIP_NOT_QUIET: AtomicU64 = AtomicU64::new(0);
static SKIP_RELEASED: AtomicU64 = AtomicU64::new(0);
static SKIP_YOUNG: AtomicU64 = AtomicU64::new(0);
static SKIP_PINNED: AtomicU64 = AtomicU64::new(0);
static SKIP_TINY: AtomicU64 = AtomicU64::new(0);

static THRASH_GUARD: Mutex<Option<ThrashGuard>> = Mutex::new(None);

/// Lock-free fast-path hook called by `made::note_shown` when a
/// read-only placed texture is created/rebuilt.
#[inline]
pub(super) fn note_reopened(key: usize, frame: u64) {
    if RECENT_EVICTED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let mut guard = THRASH_GUARD.lock();
    if let Some(tg) = guard.as_mut()
        && tg.note_reopened(key, frame)
    {
        RECENT_EVICTED_COUNT.store(tg.pending_evicted(), Relaxed);
        REOPENED_TOTAL.fetch_add(1, Relaxed);
    }
}

fn note_evicted_batch(keys: &[usize], frame: u64) {
    let mut guard = THRASH_GUARD.lock();
    let tg = guard.get_or_insert_with(ThrashGuard::default);
    for &key in keys {
        tg.note_evicted(key, frame);
    }
    RECENT_EVICTED_COUNT.store(tg.pending_evicted(), Relaxed);
}

/// Pure safety predicate for whether a texture may be evicted by the cold
/// read-only cap (or driver-budget P6 LRU eviction).
///
/// Only `DEPTH_USAGE_BIT` (`0x20`) is checked in `usage_flags`; `STORAGE_BIT`
/// and `COLOR_ATTACHMENT_BIT` are unconditionally set on every color image by
/// `victory_vulkan::translate::image_usage`.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_evictable_readonly(
    in_uploaded: bool,
    gpu_writable_desc: bool,
    gpu_written_hazard: bool,
    is_general: bool,
    usage_flags: u32,
    is_mapped: bool,
    is_quiet: bool,
    released_overlaps: bool,
    last_used: u64,
    min_frame: u64,
) -> bool {
    in_uploaded
        && !gpu_writable_desc
        && !gpu_written_hazard
        && !is_general
        && (usage_flags & DEPTH_USAGE_BIT) == 0
        && !is_mapped
        && is_quiet
        && !released_overlaps
        && last_used <= min_frame
}

/// Asked again right before a victim goes: a GPU write or a copy may have come in since it was picked.
pub(super) fn still_evictable(key: usize) -> bool {
    UPLOADED.contains(key) && !DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable()) && !super::made::copied::must_stay(key)
}

#[derive(Default)]
struct SkipCounts {
    not_uploaded: u64,
    writable_desc: u64,
    general: u64,
    depth: u64,
    hazard: u64,
    mapped: u64,
    not_quiet: u64,
    released: u64,
    young: u64,
    pinned: u64,
}

impl SkipCounts {
    fn store(&self) {
        SKIP_NOT_UPLOADED.store(self.not_uploaded, Relaxed);
        SKIP_WRITABLE_DESC.store(self.writable_desc, Relaxed);
        SKIP_GENERAL.store(self.general, Relaxed);
        SKIP_DEPTH.store(self.depth, Relaxed);
        SKIP_HAZARD.store(self.hazard, Relaxed);
        SKIP_MAPPED.store(self.mapped, Relaxed);
        SKIP_NOT_QUIET.store(self.not_quiet, Relaxed);
        SKIP_RELEASED.store(self.released, Relaxed);
        SKIP_YOUNG.store(self.young, Relaxed);
        SKIP_PINNED.store(self.pinned, Relaxed);
        SKIP_TINY.store(0, Relaxed);
    }
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    let s = settings();
    let eff = EFFECTIVE_CAP_BYTES.load(Relaxed);
    out.push(("residency.readonly_cap_bytes".into(), s.cap_bytes));
    out.push(("residency.readonly_cap_max_bytes".into(), s.max_cap_bytes));
    out.push(("residency.readonly_cap_effective_bytes".into(), if eff != 0 { eff } else { s.cap_bytes }));
    out.push(("residency.readonly_cap_effective_min_age".into(), EFFECTIVE_MIN_AGE_FRAMES.load(Relaxed)));
    out.push(("residency.readonly_live_bytes".into(), LIVE_READONLY_BYTES.load(Relaxed)));
    out.push(("residency.readonly_cap_evicted".into(), EVICTED_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_freed_bytes".into(), FREED_BYTES_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_sweeps".into(), SWEEPS_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_reopened".into(), REOPENED_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_reopen_pct".into(), LAST_REOPEN_PCT.load(Relaxed)));
    out.push(("residency.readonly_cap_reopen_slots_total".into(), REOPEN_SLOTS_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_thrash_events".into(), THRASH_EVENTS_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_backoff_active".into(), BACKOFF_ACTIVE.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_not_uploaded".into(), SKIP_NOT_UPLOADED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_writable_desc".into(), SKIP_WRITABLE_DESC.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_general".into(), SKIP_GENERAL.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_depth".into(), SKIP_DEPTH.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_hazard".into(), SKIP_HAZARD.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_mapped".into(), SKIP_MAPPED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_not_quiet".into(), SKIP_NOT_QUIET.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_released".into(), SKIP_RELEASED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_young".into(), SKIP_YOUNG.load(Relaxed)));
    out.push(("residency.readonly_cap_pinned_skipped".into(), SKIP_PINNED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_tiny".into(), SKIP_TINY.load(Relaxed)));
    let eff_cap = if eff != 0 { eff } else { s.cap_bytes };
    out.push(("mem_budget_v2.readonly_cap_bytes".into(), eff_cap));
    out.push(("mem_budget_v2.readonly_live_bytes".into(), LIVE_READONLY_BYTES.load(Relaxed)));
    out.push(("mem_budget_v2.readonly_freed_bytes".into(), FREED_BYTES_TOTAL.load(Relaxed)));
    out.push(("mem_budget_v2.readonly_evicted".into(), EVICTED_TOTAL.load(Relaxed)));
    out.push(("mem_budget_v2.readonly_reopened".into(), REOPENED_TOTAL.load(Relaxed)));
    out.push(("mem_budget_v2.readonly_reopen_pct".into(), LAST_REOPEN_PCT.load(Relaxed)));
    out.push(("mem_budget_v2.readonly_thrash_events".into(), THRASH_EVENTS_TOTAL.load(Relaxed)));
    rt_reuse::fields(out);
}

/// Runs the cold read-only placed-texture cap sweep on a frame cooldown.
/// Returns `(evicted_count, estimated_unique_freed_bytes)`.
pub(super) fn maintain(current_frame: u64) -> (u64, u64) {
    rt_reuse::maintain(current_frame);
    let s = settings();
    let min_possible_age = MIN_AGE_PRESSURE_LOW_REOPEN.min(s.min_age_frames);
    if s.cap_bytes == 0 || current_frame == 0 || current_frame <= min_possible_age {
        return (0, 0);
    }
    let cooldown = if LAST_HIT_LIMIT.load(Relaxed) != 0 {
        COOLDOWN_PRESSURE_FRAMES
    } else {
        COOLDOWN_IDLE_FRAMES
    };
    let prev = LAST_SWEEP_FRAME.load(Relaxed);
    if prev != 0 && current_frame < prev.saturating_add(cooldown) {
        return (0, 0);
    }
    if LAST_SWEEP_FRAME
        .compare_exchange(prev, current_frame, AcqRel, Relaxed)
        .is_err()
    {
        return (0, 0);
    }
    SWEEPS_TOTAL.fetch_add(1, Relaxed);

    let (effective_cap, reopen_pct) = if s.thrash_guard {
        let vram_budget = victory_vulkan::budget::current()
            .filter(|b| b.budget > 0)
            .map(|b| b.budget);
        let decision = {
            let mut guard = THRASH_GUARD.lock();
            let tg = guard.get_or_insert_with(ThrashGuard::default);
            let d = tg.evaluate(current_frame, s.cap_bytes, s.max_cap_bytes, vram_budget);
            RECENT_EVICTED_COUNT.store(tg.pending_evicted(), Relaxed);
            d
        };
        match decision {
            SweepDecision::Allow { effective_cap_bytes, reopen_pct } => {
                EFFECTIVE_CAP_BYTES.store(effective_cap_bytes, Relaxed);
                LAST_REOPEN_PCT.store(reopen_pct, Relaxed);
                BACKOFF_ACTIVE.store(0, Relaxed);
                (effective_cap_bytes, reopen_pct)
            }
            SweepDecision::Backoff {
                effective_cap_bytes,
                reopen_pct,
                backoff_until_frame,
                thrash_triggered,
                cap_raised,
            } => {
                EFFECTIVE_CAP_BYTES.store(effective_cap_bytes, Relaxed);
                LAST_REOPEN_PCT.store(reopen_pct, Relaxed);
                BACKOFF_ACTIVE.store(1, Relaxed);
                if thrash_triggered {
                    let events = THRASH_EVENTS_TOTAL.fetch_add(1, Relaxed) + 1;
                    if cap_raised {
                        tracing::warn!(
                            events,
                            reopen_pct,
                            cap_raised,
                            new_cap_mib = effective_cap_bytes >> 20,
                            base_cap_mib = s.cap_bytes >> 20,
                            max_cap_mib = s.max_cap_bytes >> 20,
                            backoff_until_frame,
                            frame = current_frame,
                            "cold read-only cap: sustained reopen thrash, raising adaptive cap and backing off"
                        );
                    } else {
                        tracing::warn!(
                            events,
                            reopen_pct,
                            cap_raised,
                            new_cap_mib = effective_cap_bytes >> 20,
                            base_cap_mib = s.cap_bytes >> 20,
                            max_cap_mib = s.max_cap_bytes >> 20,
                            backoff_until_frame,
                            frame = current_frame,
                            "cold read-only cap: reopen thrash detected, pinning and backing off without raising cap"
                        );
                    }
                }
                LAST_HIT_LIMIT.store(0, Relaxed);
                return (0, 0);
            }
        }
    } else {
        EFFECTIVE_CAP_BYTES.store(s.cap_bytes, Relaxed);
        BACKOFF_ACTIVE.store(0, Relaxed);
        (s.cap_bytes, 0)
    };

    let age_floor = pressure_age_floor(s.min_age_frames, reopen_pct);
    let floor_frame = current_frame.checked_sub(age_floor);
    let placed_keys = super::made::placed_readonly_keys();
    let mut skips = SkipCounts::default();
    if placed_keys.is_empty() {
        LIVE_READONLY_BYTES.store(0, Relaxed);
        EFFECTIVE_MIN_AGE_FRAMES.store(s.min_age_frames, Relaxed);
        LAST_HIT_LIMIT.store(0, Relaxed);
        skips.store();
        return (0, 0);
    }

    // Measure unique live read-only VRAM across placed `UPLOADED` non-writable
    // non-depth non-GENERAL targets (the exact pool evictable via
    // `heap_owners::reopen_for`), and gather cold candidates down to
    // `age_floor` in one shard-at-a-time pass.
    let feedback_active = super::feedback::active();
    let mut seen_tracked: rustc_hash::FxHashSet<usize> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(placed_keys.len(), Default::default());
    let mut unique_bytes = 0u64;
    let mut candidates = Vec::new();
    for key in placed_keys {
        if !UPLOADED.contains(key) {
            skips.not_uploaded += 1;
            continue;
        }
        let probed = TARGETS.with_ref(key, |t| {
            let tracked_ptr = Arc::as_ptr(&t._tracked) as usize;
            let strong_count = Arc::strong_count(&t._tracked);
            let vram = t.vram_bytes.max(4096);
            let is_general = t.image.is_general();
            let usage = t.image.description().usage.as_raw();
            let raw_last = t.last_used_frame.load(Relaxed);
            let last_used = if feedback_active {
                super::feedback::effective_last_used(raw_last, &t.bound_slots)
            } else {
                raw_last
            };
            (tracked_ptr, strong_count, vram, is_general, usage, last_used)
        });
        let Some((tracked_ptr, strong_count, vram, is_general, usage, last_used)) = probed else {
            continue;
        };
        if is_general {
            skips.general += 1;
            continue;
        }
        if (usage & DEPTH_USAGE_BIT) != 0 {
            skips.depth += 1;
            continue;
        }
        if seen_tracked.insert(tracked_ptr) {
            unique_bytes = unique_bytes.saturating_add(vram);
        }
        if floor_frame.is_some_and(|ff| last_used <= ff) {
            candidates.push((key, last_used, vram, tracked_ptr, strong_count, is_general, usage));
        } else {
            skips.young += 1;
        }
    }
    LIVE_READONLY_BYTES.store(unique_bytes, Relaxed);
    if unique_bytes <= effective_cap {
        EFFECTIVE_MIN_AGE_FRAMES.store(s.min_age_frames, Relaxed);
        let base_min_frame = current_frame.checked_sub(s.min_age_frames);
        skips.young += candidates
            .iter()
            .filter(|c| base_min_frame.is_none_or(|mf| c.1 > mf))
            .count() as u64;
        LAST_HIT_LIMIT.store(0, Relaxed);
        skips.store();
        return (0, 0);
    }

    let eff_min_age = effective_min_age(s.min_age_frames, unique_bytes, effective_cap, reopen_pct);
    let eff_max_evict = effective_max_evict(unique_bytes, effective_cap);
    EFFECTIVE_MIN_AGE_FRAMES.store(eff_min_age, Relaxed);
    let Some(min_frame) = current_frame.checked_sub(eff_min_age) else {
        skips.young += candidates.len() as u64;
        LAST_HIT_LIMIT.store(0, Relaxed);
        skips.store();
        return (0, 0);
    };

    // Apply all remaining safety guards only when actually over the cap.
    let cold: Vec<ColdCandidate> = candidates
        .into_iter()
        .filter_map(|(key, last_used, vram_bytes, tracked_ptr, strong_count, is_general, usage)| {
            if last_used > min_frame {
                skips.young += 1;
                return None;
            }
            if DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable()) {
                skips.writable_desc += 1;
                return None;
            }
            if super::made::copied::must_stay(key) {
                skips.hazard += 1;
                return None;
            }
            if super::mapped::is_mapped(key) {
                skips.mapped += 1;
                return None;
            }
            if !super::prep::quiet(key) {
                skips.not_quiet += 1;
                return None;
            }
            let released = super::made::span_of(key)
                .is_some_and(|(start, end)| crate::devmem::released_overlaps(start, end));
            if released {
                skips.released += 1;
                return None;
            }
            let ok = is_evictable_readonly(
                true,
                false,
                false,
                is_general,
                usage,
                false,
                true,
                false,
                last_used,
                min_frame,
            );
            ok.then_some(ColdCandidate {
                key,
                last_used,
                vram_bytes,
                tracked_ptr,
                strong_count,
            })
        })
        .collect();

    let tiny_ok = tiny_allowed(unique_bytes, effective_cap);
    let mut cold = cold;
    let before_tiny = cold.len();
    if !tiny_ok {
        cold.retain(|c| c.vram_bytes > TINY_BYTES);
    }
    SKIP_TINY.store((before_tiny - cold.len()) as u64, Relaxed);
    let target_bytes = effective_cap.saturating_mul(HYSTERESIS_PCT) / 100;
    let need_free = unique_bytes.saturating_sub(target_bytes);
    let allow_pinned = !s.thrash_guard;
    let mut pre_pinned_skipped = 0u64;
    let cold = if s.thrash_guard {
        let mut filtered = cold;
        let guard = THRASH_GUARD.lock();
        if let Some(tg) = guard.as_ref() {
            let before = filtered.len();
            filtered.retain(|c| !tg.is_pinned(c.key, current_frame));
            pre_pinned_skipped = before.saturating_sub(filtered.len()) as u64;
        }
        filtered
    } else {
        cold
    };
    let ((victims, freed), fb_pinned_skipped) = pick_cold_victims_mode(
        cold,
        need_free,
        eff_max_evict,
        allow_pinned,
        &|k| super::feedback::pinned(k, current_frame),
    );
    let pinned_skipped = pre_pinned_skipped.saturating_add(fb_pinned_skipped);
    skips.pinned = pinned_skipped;
    skips.store();

    let hit_limit = victims.len() >= eff_max_evict && freed < need_free;
    LAST_HIT_LIMIT.store(u64::from(hit_limit), Relaxed);

    if victims.is_empty() {
        return (0, 0);
    }
    let mut evicted_keys = Vec::with_capacity(victims.len());
    let mut reopen_slots = 0u64;
    for key in victims {
        if !still_evictable(key) {
            continue;
        }
        super::feedback::note_evicted(key, current_frame);
        super::made::retire(key);
        reopen_slots =
            reopen_slots.saturating_add(crate::list::heap_owners::reopen_for(key as u64) as u64);
        evicted_keys.push(key);
    }
    let evicted = evicted_keys.len() as u64;
    if evicted > 0 {
        if s.thrash_guard {
            note_evicted_batch(&evicted_keys, current_frame);
        }
        REOPEN_SLOTS_TOTAL.fetch_add(reopen_slots, Relaxed);
        super::residency::add_reopened_slots(reopen_slots);
        let prev_shrink = LAST_SHRINK_FRAME.load(Relaxed);
        if current_frame >= prev_shrink.saturating_add(SHRINK_INTERVAL_FRAMES)
            && LAST_SHRINK_FRAME
                .compare_exchange(prev_shrink, current_frame, AcqRel, Relaxed)
                .is_ok()
        {
            super::residency::shrink_maps();
        }
        let total = EVICTED_TOTAL.fetch_add(evicted, Relaxed) + evicted;
        FREED_BYTES_TOTAL.fetch_add(freed, Relaxed);
        tracing::info!(
            evicted,
            total_evicted = total,
            freed_mib = freed >> 20,
            live_mib = unique_bytes >> 20,
            cap_mib = effective_cap >> 20,
            base_cap_mib = s.cap_bytes >> 20,
            eff_min_age,
            eff_max_evict,
            reopen_pct,
            reopen_slots,
            pinned_skipped,
            hit_limit,
            frame = current_frame,
            "cold read-only cap: evicted LRU placed textures"
        );
    }
    (evicted, freed)
}

#[cfg(test)]
#[path = "readonly_cap_tests.rs"]
mod tests;
