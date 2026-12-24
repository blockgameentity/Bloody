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
//!
//! Env switches:
//! - `VICTORY_TEX_READONLY_CAP_MIB` (default `3840` MiB; `0` = disabled)
//! - `VICTORY_TEX_READONLY_MAX_CAP_MIB` (default `4608` MiB; ceiling for adaptive thrash growth)
//! - `VICTORY_TEX_READONLY_MIN_AGE` (default `450` frames)
//! - `VICTORY_TEX_READONLY_THRASH_GUARD` (default `1`; `0` = disable adaptive reopen-thrash guard)

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

pub(super) const DEFAULT_CAP_MIB: u64 = 3840;
pub(super) const DEFAULT_MAX_CAP_MIB: u64 = 4608;
pub(super) const DEFAULT_MIN_AGE_FRAMES: u64 = 450;
const COOLDOWN_IDLE_FRAMES: u64 = 64;
const COOLDOWN_PRESSURE_FRAMES: u64 = 16;
const HYSTERESIS_PCT: u64 = 90;
const MAX_EVICT_PER_SWEEP: usize = 256;
const MIN_AGE_PRESSURE_LOW_REOPEN: u64 = 30;
const MIN_AGE_PRESSURE_MED_REOPEN: u64 = 90;
const MIN_AGE_PRESSURE_HIGH_REOPEN: u64 = 180;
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

static THRASH_GUARD: Mutex<Option<ThrashGuard>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    pub(super) cap_bytes: u64,
    pub(super) max_cap_bytes: u64,
    pub(super) min_age_frames: u64,
    pub(super) thrash_guard: bool,
}

fn parse_mib(val: Option<&str>, default_mib: u64) -> u64 {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => match s.parse::<u64>() {
            Ok(0) => 0,
            Ok(mib) => mib.checked_mul(1 << 20).unwrap_or(default_mib << 20),
            Err(_) => default_mib << 20,
        },
        None => default_mib << 20,
    }
}

pub(super) fn parse_settings(cap_mib: Option<&str>, min_age: Option<&str>) -> Settings {
    parse_settings_full(cap_mib, None, min_age, None)
}

pub(super) fn parse_settings_full(
    cap_mib: Option<&str>,
    max_cap_mib: Option<&str>,
    min_age: Option<&str>,
    thrash_guard: Option<&str>,
) -> Settings {
    let cap_bytes = parse_mib(cap_mib, DEFAULT_CAP_MIB);
    let parsed_max = match max_cap_mib.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => s
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .and_then(|mib| mib.checked_mul(1 << 20))
            .unwrap_or(DEFAULT_MAX_CAP_MIB << 20),
        None => DEFAULT_MAX_CAP_MIB << 20,
    };
    let max_cap_bytes = parsed_max.max(cap_bytes);
    let min_age_frames = min_age
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MIN_AGE_FRAMES);
    let thrash_guard = thrash_guard
        .map(str::trim)
        .is_none_or(|s| s != "0");
    Settings {
        cap_bytes,
        max_cap_bytes,
        min_age_frames,
        thrash_guard,
    }
}

#[cold]
fn init_settings(
    cap_slot: &AtomicU64,
    max_cap_slot: &AtomicU64,
    age_slot: &AtomicU64,
    guard_slot: &AtomicU64,
) -> Settings {
    let s = parse_settings_full(
        std::env::var("VICTORY_TEX_READONLY_CAP_MIB").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_MAX_CAP_MIB").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_MIN_AGE").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_THRASH_GUARD").ok().as_deref(),
    );
    cap_slot.store(s.cap_bytes, Relaxed);
    max_cap_slot.store(s.max_cap_bytes, Relaxed);
    guard_slot.store(u64::from(s.thrash_guard), Relaxed);
    age_slot.store(s.min_age_frames, Release);
    tracing::info!(
        cap_mib = s.cap_bytes >> 20,
        max_cap_mib = s.max_cap_bytes >> 20,
        min_age_frames = s.min_age_frames,
        thrash_guard = s.thrash_guard,
        "cold read-only texture cap configured (VICTORY_TEX_READONLY_CAP_MIB=0 to disable)"
    );
    s
}

#[inline]
pub(super) fn settings() -> Settings {
    static CAP: AtomicU64 = AtomicU64::new(0);
    static MAX_CAP: AtomicU64 = AtomicU64::new(0);
    static AGE: AtomicU64 = AtomicU64::new(0);
    static GUARD: AtomicU64 = AtomicU64::new(1);
    let age = AGE.load(Acquire);
    if age == 0 {
        return init_settings(&CAP, &MAX_CAP, &AGE, &GUARD);
    }
    Settings {
        cap_bytes: CAP.load(Relaxed),
        max_cap_bytes: MAX_CAP.load(Relaxed),
        min_age_frames: age,
        thrash_guard: GUARD.load(Relaxed) != 0,
    }
}

/// Computes the ceiling for adaptive soft-cap growth without exceeding either
/// `max_cap` or `MAX_ADAPTIVE_BUDGET_PCT` of reported device-local VRAM budget.
/// Never lowers the ceiling below `base_cap`.
pub(super) fn adaptive_ceiling(base_cap: u64, max_cap: u64, vram_budget: Option<u64>) -> u64 {
    let hard_max = max_cap.max(base_cap);
    match vram_budget.filter(|&b| b > 0) {
        Some(budget) => hard_max
            .min(budget.saturating_mul(MAX_ADAPTIVE_BUDGET_PCT) / 100)
            .max(base_cap),
        None => hard_max,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SweepDecision {
    Allow {
        effective_cap_bytes: u64,
        reopen_pct: u64,
    },
    Backoff {
        effective_cap_bytes: u64,
        reopen_pct: u64,
        backoff_until_frame: u64,
        thrash_triggered: bool,
        cap_raised: bool,
    },
}

/// Tracks recently evicted read-only placed textures vs textures subsequently
/// recreated by `made::uploaded_with_phys` so active bindless textures never
/// cycle in an evict-reopen thrash loop.
#[derive(Default)]
pub(super) struct ThrashGuard {
    evicted_at: FxHashMap<usize, u64>,
    reopen_strikes: FxHashMap<usize, (u64, u32)>,
    window_evicted: u64,
    window_reopened: u64,
    window_start_frame: u64,
    effective_cap_bytes: u64,
    last_cap_bump_frame: u64,
    backoff_until_frame: u64,
    consecutive_thrash: u32,
    quiet_sweeps: u32,
    thrash_events: u64,
    reopened_total: u64,
}

impl ThrashGuard {
    fn pin_for(strikes: u32) -> u64 {
        REOPEN_PIN_BASE_FRAMES << strikes.saturating_sub(1).min(4)
    }

    pub(super) fn pending_evicted(&self) -> usize {
        self.evicted_at.len()
    }

    pub(super) fn effective_cap(&self, base_cap: u64) -> u64 {
        self.effective_cap_bytes.max(base_cap)
    }

    pub(super) fn note_evicted(&mut self, key: usize, frame: u64) {
        self.evicted_at.insert(key, frame);
        self.window_evicted = self.window_evicted.saturating_add(1);
        if self.evicted_at.len() > MAX_TRACKED_KEYS {
            self.evicted_at
                .retain(|_, &mut f| frame.saturating_sub(f) <= REOPEN_WINDOW_FRAMES);
        }
    }

    /// Records that `key` was recreated via `made::uploaded_with_phys`.
    /// Returns `true` if `key` had been evicted by `readonly_cap` within `REOPEN_WINDOW_FRAMES`.
    pub(super) fn note_reopened(&mut self, key: usize, frame: u64) -> bool {
        let Some(evicted_frame) = self.evicted_at.remove(&key) else {
            return false;
        };
        if frame.saturating_sub(evicted_frame) > REOPEN_WINDOW_FRAMES {
            return false;
        }
        // Always pin and count live reopened textures, even if they were
        // evicted before the current measurement window started.
        self.reopened_total = self.reopened_total.saturating_add(1);
        if evicted_frame >= self.window_start_frame {
            self.window_reopened = self.window_reopened.saturating_add(1);
        }
        let entry = self.reopen_strikes.entry(key).or_insert((frame, 0));
        if frame.saturating_sub(entry.0) > Self::pin_for(entry.1).saturating_mul(4) {
            entry.1 = 0;
        }
        *entry = (frame, entry.1.saturating_add(1));
        if self.reopen_strikes.len() > MAX_TRACKED_KEYS {
            self.reopen_strikes
                .retain(|_, &mut (f, c)| frame.saturating_sub(f) <= Self::pin_for(c).saturating_mul(4));
        }
        true
    }

    pub(super) fn is_pinned(&self, key: usize, frame: u64) -> bool {
        self.reopen_strikes
            .get(&key)
            .is_some_and(|&(f, c)| frame < f.saturating_add(Self::pin_for(c)))
    }

    pub(super) fn evaluate(
        &mut self,
        frame: u64,
        base_cap: u64,
        max_cap: u64,
        vram_budget: Option<u64>,
    ) -> SweepDecision {
        let ceiling = adaptive_ceiling(base_cap, max_cap, vram_budget);
        if self.effective_cap_bytes < base_cap {
            self.effective_cap_bytes = base_cap;
        } else if self.effective_cap_bytes > ceiling {
            self.effective_cap_bytes = ceiling;
        }
        if !self.evicted_at.is_empty() && frame >= REOPEN_WINDOW_FRAMES {
            self.evicted_at
                .retain(|_, &mut f| frame.saturating_sub(f) <= REOPEN_WINDOW_FRAMES);
        }

        let reopen_pct = if self.window_evicted > 0 {
            self.window_reopened
                .saturating_mul(100)
                .checked_div(self.window_evicted)
                .unwrap_or(0)
        } else if self.window_reopened > 0 {
            100
        } else {
            0
        };

        // Respect active backoff before re-evaluating thrash so a single
        // early discovery batch cannot double-trigger during its own backoff.
        if frame < self.backoff_until_frame {
            return SweepDecision::Backoff {
                effective_cap_bytes: self.effective_cap_bytes,
                reopen_pct,
                backoff_until_frame: self.backoff_until_frame,
                thrash_triggered: false,
                cap_raised: false,
            };
        }

        let enough_samples =
            self.window_evicted >= MIN_SAMPLE_EVICTIONS || self.window_reopened >= MIN_SAMPLE_REOPENS;
        if enough_samples && reopen_pct >= THRASH_HIGH_PCT {
            self.thrash_events = self.thrash_events.saturating_add(1);
            self.consecutive_thrash = self.consecutive_thrash.saturating_add(1);
            self.quiet_sweeps = 0;
            // Let pinning absorb the first sweep that discovers live bindless
            // textures with stale `last_used_frame`; only raise the adaptive
            // cap on sustained thrash across 2+ windows with bump cooldown.
            let cooldown_ready = self.last_cap_bump_frame == 0
                || frame >= self.last_cap_bump_frame.saturating_add(CAP_BUMP_COOLDOWN_FRAMES);
            let old_cap = self.effective_cap_bytes;
            let mut cap_raised = false;
            if self.consecutive_thrash >= THRASH_SWEEPS_TO_RAISE && cooldown_ready {
                let next_cap = old_cap.saturating_add(CAP_STEP_BYTES).min(ceiling);
                if next_cap > old_cap {
                    self.effective_cap_bytes = next_cap;
                    self.last_cap_bump_frame = frame;
                    cap_raised = true;
                }
            }
            let backoff = BACKOFF_BASE_FRAMES << self.consecutive_thrash.saturating_sub(1).min(3);
            self.backoff_until_frame = frame.saturating_add(backoff);
            self.window_evicted = 0;
            self.window_reopened = 0;
            self.window_start_frame = frame;
            return SweepDecision::Backoff {
                effective_cap_bytes: self.effective_cap_bytes,
                reopen_pct,
                backoff_until_frame: self.backoff_until_frame,
                thrash_triggered: true,
                cap_raised,
            };
        }

        if self.window_evicted >= MIN_SAMPLE_EVICTIONS && reopen_pct <= THRASH_LOW_PCT {
            self.quiet_sweeps = self.quiet_sweeps.saturating_add(1);
            self.window_evicted = 0;
            self.window_reopened = 0;
            self.window_start_frame = frame;
            if self.quiet_sweeps >= QUIET_SWEEPS_TO_DECAY {
                self.quiet_sweeps = 0;
                self.consecutive_thrash = 0;
                self.effective_cap_bytes = self
                    .effective_cap_bytes
                    .saturating_sub(CAP_DECAY_BYTES)
                    .max(base_cap);
            }
        }

        SweepDecision::Allow {
            effective_cap_bytes: self.effective_cap_bytes,
            reopen_pct,
        }
    }
}

/// Lock-free fast-path hook called by `made::uploaded_with_phys` when a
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

#[derive(Clone, Copy, Debug)]
pub(super) struct ColdCandidate {
    pub(super) key: usize,
    pub(super) last_used: u64,
    pub(super) vram_bytes: u64,
    pub(super) tracked_ptr: usize,
    pub(super) strong_count: usize,
}

/// Picks up to `max_evict` coldest candidates (unpinned first, oldest
/// `last_used` first, tie-break by `key`). Shared `TrackedImage` bytes are
/// credited toward `need_free` only when the last referencing alias in
/// `strong_count` is selected.
///
/// When `allow_pinned` is `false` (soft-cap eviction with thrash guard on),
/// pinned/reopened candidates are strictly excluded so active bindless textures
/// never thrash even if `freed < need_free`.
pub(super) fn pick_cold_victims(
    candidates: Vec<ColdCandidate>,
    need_free: u64,
    max_evict: usize,
    pinned: &dyn Fn(usize) -> bool,
) -> (Vec<usize>, u64) {
    pick_cold_victims_mode(candidates, need_free, max_evict, true, pinned).0
}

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
    let mut remaining: FxHashMap<usize, usize> = FxHashMap::default();
    for c in &candidates {
        let entry = remaining.entry(c.tracked_ptr).or_insert(c.strong_count.max(1));
        *entry = (*entry).max(c.strong_count.max(1));
    }
    let mut pinned_skipped = 0u64;
    if !allow_pinned {
        let before = candidates.len();
        candidates.retain(|c| !pinned(c.key));
        pinned_skipped = before.saturating_sub(candidates.len()) as u64;
        if candidates.is_empty() {
            return ((Vec::new(), 0), pinned_skipped);
        }
        candidates.sort_unstable_by_key(|c| (c.last_used, c.key));
    } else {
        candidates.sort_unstable_by_key(|c| (pinned(c.key), c.last_used, c.key));
    }
    let mut out = Vec::new();
    let mut freed = 0u64;
    for c in candidates {
        if out.len() >= max_evict || freed >= need_free {
            break;
        }
        out.push(c.key);
        if let Some(rem) = remaining.get_mut(&c.tracked_ptr) {
            *rem = rem.saturating_sub(1);
            if *rem == 0 {
                freed = freed.saturating_add(c.vram_bytes);
            }
        }
    }
    ((out, freed), pinned_skipped)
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
    }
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
}

/// Runs the cold read-only placed-texture cap sweep on a frame cooldown.
/// Returns `(evicted_count, estimated_unique_freed_bytes)`.
pub(super) fn maintain(current_frame: u64) -> (u64, u64) {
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
            if crate::hazard::gpu_written(key) {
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
        if crate::hazard::gpu_written(key)
            || DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable())
            || !UPLOADED.contains(key)
        {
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
mod tests {
    use super::*;

    #[test]
    fn settings_default_disable_and_validate() {
        assert_eq!(DEFAULT_CAP_MIB, 3840);
        assert_eq!(DEFAULT_MAX_CAP_MIB, 4608);
        assert_eq!(DEFAULT_MIN_AGE_FRAMES, 450);
        assert_eq!(CAP_STEP_BYTES, 256 << 20);

        let d = parse_settings(None, None);
        assert_eq!(d.cap_bytes, DEFAULT_CAP_MIB << 20);
        assert_eq!(d.max_cap_bytes, DEFAULT_MAX_CAP_MIB << 20);
        assert_eq!(d.min_age_frames, DEFAULT_MIN_AGE_FRAMES);
        assert!(d.thrash_guard);

        let off = parse_settings(Some("0"), None);
        assert_eq!(off.cap_bytes, 0, "VICTORY_TEX_READONLY_CAP_MIB=0 disables the cap");

        let custom = parse_settings_full(Some("4096"), Some("8192"), Some("900"), Some("0"));
        assert_eq!(custom.cap_bytes, 4096 << 20);
        assert_eq!(custom.max_cap_bytes, 8192 << 20);
        assert_eq!(custom.min_age_frames, 900);
        assert!(!custom.thrash_guard);

        // max_cap below cap is raised to cap so adaptive ceiling never undercuts base cap.
        let clamped = parse_settings_full(Some("5120"), Some("2048"), Some("400"), Some("1"));
        assert_eq!(clamped.cap_bytes, 5120 << 20);
        assert_eq!(clamped.max_cap_bytes, 5120 << 20);
        assert!(clamped.thrash_guard);

        let bad = parse_settings_full(Some("nope"), Some("bad"), Some("0"), None);
        assert_eq!(bad, d);

        let overflow = parse_settings(Some("18446744073709551615"), None);
        assert_eq!(overflow.cap_bytes, DEFAULT_CAP_MIB << 20);
    }

    #[test]
    fn adaptive_ceiling_respects_max_cap_and_vram_budget() {
        let base = 3072 << 20;
        let max_cap = 6144 << 20;
        // 24 GiB card: 60% = 14.4 GiB -> capped at max_cap (6 GiB).
        assert_eq!(adaptive_ceiling(base, max_cap, Some(24 << 30)), max_cap);
        // 8 GiB card: 60% = 4.8 GiB -> below max_cap, above base.
        assert_eq!(adaptive_ceiling(base, max_cap, Some(8 << 30)), (8u64 << 30) * 60 / 100);
        // 4 GiB card: 60% = 2.4 GiB -> never drops below base_cap.
        assert_eq!(adaptive_ceiling(base, max_cap, Some(4 << 30)), base);
        // Unknown budget -> hard max_cap.
        assert_eq!(adaptive_ceiling(base, max_cap, None), max_cap);
    }

    #[test]
    fn safety_predicate_rejects_every_unsafe_class() {
        // Color images unconditionally carry STORAGE (0x8) | COLOR_ATTACHMENT (0x10)
        // from `victory_vulkan::translate::image_usage`.
        assert!(is_evictable_readonly(
            true, false, false, false, 0, false, true, false, 100, 200
        ));
        assert!(is_evictable_readonly(
            true, false, false, false, 0x8 | 0x10, false, true, false, 100, 200
        ));
        // Each safety flag independently blocks eviction.
        assert!(!is_evictable_readonly(false, false, false, false, 0, false, true, false, 100, 200));
        assert!(!is_evictable_readonly(true, true, false, false, 0, false, true, false, 100, 200));
        assert!(!is_evictable_readonly(true, false, true, false, 0, false, true, false, 100, 200));
        assert!(!is_evictable_readonly(true, false, false, true, 0, false, true, false, 100, 200));
        assert!(!is_evictable_readonly(true, false, false, false, 0x20, false, true, false, 100, 200));
        assert!(!is_evictable_readonly(true, false, false, false, 0, true, true, false, 100, 200));
        assert!(!is_evictable_readonly(true, false, false, false, 0, false, false, false, 100, 200));
        assert!(!is_evictable_readonly(true, false, false, false, 0, false, true, true, 100, 200));
        assert!(!is_evictable_readonly(true, false, false, false, 0, false, true, false, 201, 200));

        let mut out = Vec::new();
        fields(&mut out);
        for name in [
            "residency.readonly_cap_bytes",
            "residency.readonly_cap_max_bytes",
            "residency.readonly_cap_effective_bytes",
            "residency.readonly_cap_reopened",
            "residency.readonly_cap_reopen_pct",
            "residency.readonly_cap_reopen_slots_total",
            "residency.readonly_cap_thrash_events",
            "residency.readonly_cap_backoff_active",
            "residency.readonly_cap_pinned_skipped",
            "residency.readonly_cap_skip_not_uploaded",
            "residency.readonly_cap_skip_writable_desc",
            "residency.readonly_cap_skip_general",
            "residency.readonly_cap_skip_depth",
            "residency.readonly_cap_skip_hazard",
            "residency.readonly_cap_skip_mapped",
            "residency.readonly_cap_skip_not_quiet",
            "residency.readonly_cap_skip_released",
            "residency.readonly_cap_skip_young",
        ] {
            assert!(out.iter().any(|(k, _)| k == name), "missing counter {name}");
        }
    }

    #[test]
    fn pick_cold_victims_credits_shared_image_only_on_last_alias_and_caps_batch() {
        let c = vec![
            // Shared image (ptr 0xA, 2 aliases, 100 bytes).
            ColdCandidate { key: 1, last_used: 10, vram_bytes: 100, tracked_ptr: 0xA, strong_count: 2 },
            ColdCandidate { key: 2, last_used: 20, vram_bytes: 100, tracked_ptr: 0xA, strong_count: 2 },
            // Unique cold image (ptr 0xB, 50 bytes).
            ColdCandidate { key: 3, last_used: 30, vram_bytes: 50, tracked_ptr: 0xB, strong_count: 1 },
            // Pinned old image (key 0).
            ColdCandidate { key: 0, last_used: 1, vram_bytes: 200, tracked_ptr: 0xC, strong_count: 1 },
        ];
        // Need 100 bytes: key 1 alone leaves alias 2 holding 0xA (0 freed), so key 2 is also picked (100 freed).
        let (victims, freed) = pick_cold_victims(c.clone(), 100, 10, &|k| k == 0);
        assert_eq!(victims, vec![1, 2]);
        assert_eq!(freed, 100);

        // Need 120 bytes: picks 1, 2 (100), then 3 (50) = 150.
        let (victims, freed) = pick_cold_victims(c.clone(), 120, 10, &|k| k == 0);
        assert_eq!(victims, vec![1, 2, 3]);
        assert_eq!(freed, 150);

        // Batch cap limits to 1 victim.
        let (victims, freed) = pick_cold_victims(c.clone(), 500, 1, &|k| k == 0);
        assert_eq!(victims, vec![1]);
        assert_eq!(freed, 0);

        // Soft-cap mode (`allow_pinned = false`) never evicts pinned/reopened textures even when short.
        let ((victims, freed), skipped) =
            pick_cold_victims_mode(c.clone(), 1000, 10, false, &|k| k == 0);
        assert_eq!(victims, vec![1, 2, 3]);
        assert_eq!(freed, 150);
        assert_eq!(skipped, 1);

        // If every candidate is pinned, soft-cap mode evicts nothing.
        let ((victims, freed), skipped) = pick_cold_victims_mode(c, 1000, 10, false, &|_| true);
        assert!(victims.is_empty());
        assert_eq!(freed, 0);
        assert_eq!(skipped, 4);
    }

    #[test]
    fn thrash_guard_pins_first_holds_cap_then_raises_on_sustained_thrash_and_decays() {
        let base = 3840 << 20;
        let max_cap = 4608 << 20;
        let budget = Some(24u64 << 30);
        let mut tg = ThrashGuard::default();

        // Simulate evicting 20 textures at frame 1000; 10 reopen immediately (50% thrash).
        for k in 0..20 {
            tg.note_evicted(0xA000 + k, 1000);
        }
        assert_eq!(tg.pending_evicted(), 20);
        for k in 0..10 {
            assert!(tg.note_reopened(0xA000 + k, 1010));
            // Re-notifying the same key is ignored once consumed.
            assert!(!tg.note_reopened(0xA000 + k, 1011));
            assert!(tg.is_pinned(0xA000 + k, 1010 + REOPEN_PIN_BASE_FRAMES - 1));
            assert!(!tg.is_pinned(0xA000 + k, 1010 + REOPEN_PIN_BASE_FRAMES));
        }
        // Un-reopened keys remain unpinned.
        assert!(!tg.is_pinned(0xA010, 1010));

        // First thrash sweep pins + backs off WITHOUT raising effective_cap yet.
        let d = tg.evaluate(1064, base, max_cap, budget);
        assert_eq!(
            d,
            SweepDecision::Backoff {
                effective_cap_bytes: base,
                reopen_pct: 50,
                backoff_until_frame: 1064 + BACKOFF_BASE_FRAMES,
                thrash_triggered: true,
                cap_raised: false,
            }
        );

        // Late reopens from the pre-backoff batch (keys 10..20) still get pinned
        // during backoff, and MUST NOT double-trigger thrash or poison the next window.
        for k in 10..20 {
            assert!(tg.note_reopened(0xA000 + k, 1100));
            assert!(tg.is_pinned(0xA000 + k, 1100 + REOPEN_PIN_BASE_FRAMES - 1));
        }
        let d2 = tg.evaluate(1120, base, max_cap, budget);
        assert_eq!(
            d2,
            SweepDecision::Backoff {
                effective_cap_bytes: base,
                reopen_pct: 0,
                backoff_until_frame: 1064 + BACKOFF_BASE_FRAMES,
                thrash_triggered: false,
                cap_raised: false,
            }
        );

        // After backoff expires, the next window is clean (stale-batch reopens were ignored).
        let f2 = 1064 + BACKOFF_BASE_FRAMES;
        assert_eq!(
            tg.evaluate(f2, base, max_cap, budget),
            SweepDecision::Allow {
                effective_cap_bytes: base,
                reopen_pct: 0,
            }
        );

        // Sustained second thrash window raises effective_cap by +256 MiB and escalates backoff.
        for k in 0..20 {
            tg.note_evicted(0xC000 + k, f2);
        }
        for k in 0..10 {
            assert!(tg.note_reopened(0xC000 + k, f2 + 10));
        }
        let d3 = tg.evaluate(f2 + 64, base, max_cap, budget);
        assert_eq!(
            d3,
            SweepDecision::Backoff {
                effective_cap_bytes: base + CAP_STEP_BYTES,
                reopen_pct: 50,
                backoff_until_frame: f2 + 64 + BACKOFF_BASE_FRAMES * 2,
                thrash_triggered: true,
                cap_raised: true,
            }
        );

        // After backoff expires, cold unreferenced evictions (0% reopen) are allowed and eventually decay cap.
        let mut frame = f2 + 64 + BACKOFF_BASE_FRAMES * 2;
        for step in 0..QUIET_SWEEPS_TO_DECAY {
            for k in 0..20 {
                tg.note_evicted(0xB000 + step as usize * 100 + k, frame);
            }
            let d_ok = tg.evaluate(frame + 64, base, max_cap, budget);
            let expected_cap = if step + 1 == QUIET_SWEEPS_TO_DECAY {
                base
            } else {
                base + CAP_STEP_BYTES
            };
            assert_eq!(
                d_ok,
                SweepDecision::Allow {
                    effective_cap_bytes: expected_cap,
                    reopen_pct: 0,
                }
            );
            frame += 128;
        }
        assert_eq!(tg.effective_cap(base), base);
    }

    #[test]
    fn thrash_guard_escalates_pin_duration_respects_cooldown_and_caps_growth() {
        let base = 3840 << 20;
        let max_cap = 4352 << 20; // +512 MiB headroom (2 steps of 256 MiB).
        let mut tg = ThrashGuard::default();

        // First eviction+reopen pins for 1x REOPEN_PIN_BASE_FRAMES.
        tg.note_evicted(42, 100);
        assert!(tg.note_reopened(42, 120));
        assert!(tg.is_pinned(42, 120 + REOPEN_PIN_BASE_FRAMES - 1));
        assert!(!tg.is_pinned(42, 120 + REOPEN_PIN_BASE_FRAMES));

        // Second eviction+reopen within 4x window doubles pin to 2x.
        let f2 = 120 + REOPEN_PIN_BASE_FRAMES + 10;
        tg.note_evicted(42, f2);
        assert!(tg.note_reopened(42, f2 + 5));
        assert!(tg.is_pinned(42, f2 + 5 + REOPEN_PIN_BASE_FRAMES * 2 - 1));
        assert!(!tg.is_pinned(42, f2 + 5 + REOPEN_PIN_BASE_FRAMES * 2));

        // Thrash #1 (frame 200): pins + backs off, holds cap at base.
        for k in 0..10 {
            tg.note_evicted(1000 + k, 100);
            assert!(tg.note_reopened(1000 + k, 110));
        }
        match tg.evaluate(200, base, max_cap, Some(24u64 << 30)) {
            SweepDecision::Backoff { effective_cap_bytes, backoff_until_frame, thrash_triggered, cap_raised, .. } => {
                assert!(thrash_triggered);
                assert!(!cap_raised);
                assert_eq!(effective_cap_bytes, base);
                assert_eq!(backoff_until_frame, 200 + BACKOFF_BASE_FRAMES);
            }
            other => panic!("expected backoff, got {other:?}"),
        }

        // Thrash #2 (frame 600, after backoff): sustained thrash raises cap by +256 MiB.
        for k in 0..10 {
            tg.note_evicted(2000 + k, 500);
            assert!(tg.note_reopened(2000 + k, 510));
        }
        match tg.evaluate(600, base, max_cap, Some(24u64 << 30)) {
            SweepDecision::Backoff { effective_cap_bytes, backoff_until_frame, thrash_triggered, cap_raised, .. } => {
                assert!(thrash_triggered);
                assert!(cap_raised);
                assert_eq!(effective_cap_bytes, base + CAP_STEP_BYTES);
                assert_eq!(backoff_until_frame, 600 + BACKOFF_BASE_FRAMES * 2);
            }
            other => panic!("expected escalated backoff, got {other:?}"),
        }

        // Thrash #3 (frame 1200, inside CAP_BUMP_COOLDOWN_FRAMES=1200 from frame 600):
        // backs off without bumping cap again.
        for k in 0..10 {
            tg.note_evicted(3000 + k, 1150);
            assert!(tg.note_reopened(3000 + k, 1160));
        }
        match tg.evaluate(1200, base, max_cap, Some(24u64 << 30)) {
            SweepDecision::Backoff { effective_cap_bytes, thrash_triggered, cap_raised, .. } => {
                assert!(thrash_triggered);
                assert!(!cap_raised);
                assert_eq!(effective_cap_bytes, base + CAP_STEP_BYTES);
            }
            other => panic!("expected cooldown backoff, got {other:?}"),
        }

        // Thrash #4 (frame 2300, after backoff and after cooldown from frame 600):
        // raises cap to max_cap, never exceeding it.
        for k in 0..10 {
            tg.note_evicted(4000 + k, 2250);
            assert!(tg.note_reopened(4000 + k, 2260));
        }
        match tg.evaluate(2300, base, max_cap, Some(24u64 << 30)) {
            SweepDecision::Backoff { effective_cap_bytes, thrash_triggered, cap_raised, .. } => {
                assert!(thrash_triggered);
                assert!(cap_raised);
                assert_eq!(effective_cap_bytes, max_cap);
            }
            other => panic!("expected capped backoff, got {other:?}"),
        }
    }

    #[test]
    fn placed_readonly_keys_excludes_writable_and_committed_and_rebinds_after_retire() {
        let _serial = crate::test_serial::lock();
        let desc_ro = crate::resource::ResourceDesc::sampled(71, 64, 64);
        let desc_rw = desc_ro.with_mips_and_flags(1, 1);
        let k_placed_ro = 0xCAFE_1000usize;
        let k_committed_ro = 0xCAFE_2000usize;
        let k_writable = 0xCAFE_3000usize;

        super::super::made::uploaded_with_phys(k_placed_ro, 0x6_0000_0000, 0x1000, &desc_ro, None, true);
        super::super::made::uploaded_with_phys(k_committed_ro, 0x6_0001_0000, 0x1000, &desc_ro, None, false);
        super::super::made::uploaded_with_phys(k_writable, 0x6_0002_0000, 0x1000, &desc_rw, None, true);
        crate::list::heap_owners::note(0x8800_0000, k_placed_ro as u64);

        let keys = super::super::made::placed_readonly_keys();
        assert!(keys.contains(&k_placed_ro));
        assert!(!keys.contains(&k_committed_ro));
        assert!(!keys.contains(&k_writable));

        // Retire & reopen simulating eviction; slot is scheduled for re-stamp and key leaves maps.
        let before_reopened = REOPENED_TOTAL.load(Relaxed);
        let frame = crate::frame::current();
        note_evicted_batch(&[k_placed_ro], frame);
        super::super::made::retire(k_placed_ro);
        assert_eq!(crate::list::heap_owners::reopen_for(k_placed_ro as u64), 1);
        assert!(!super::super::made::placed_readonly_keys().contains(&k_placed_ro));
        assert!(!UPLOADED.contains(k_placed_ro));

        // Re-bind recreates cleanly and notifies the thrash guard hook automatically.
        super::super::made::uploaded_with_phys(k_placed_ro, 0x6_0000_0000, 0x1000, &desc_ro, None, true);
        assert!(super::super::made::placed_readonly_keys().contains(&k_placed_ro));
        assert!(UPLOADED.contains(k_placed_ro));
        assert_eq!(REOPENED_TOTAL.load(Relaxed), before_reopened + 1);

        // Cleanup global state so subsequent tests start clean.
        {
            let mut guard = THRASH_GUARD.lock();
            *guard = None;
            RECENT_EVICTED_COUNT.store(0, Relaxed);
        }
        super::super::made::retire(k_placed_ro);
        super::super::made::retire(k_committed_ro);
        super::super::made::retire(k_writable);
    }

    #[test]
    fn pressure_scaled_min_age_and_max_evict_drain_large_overshoots_without_thrash() {
        let cap = 3840u64 << 20;
        let base_age = DEFAULT_MIN_AGE_FRAMES;

        // At or below cap: unchanged base_min_age and default 256 limit.
        assert_eq!(effective_min_age(base_age, cap, cap, 0), base_age);
        assert_eq!(effective_min_age(base_age, cap - (100 << 20), cap, 0), base_age);
        assert_eq!(effective_max_evict(cap, cap), MAX_EVICT_PER_SWEEP);

        // 12.5% overshoot at 0% reopen scales age halfway toward 30f floor and raises batch to 512.
        let over_125 = cap + cap / 8;
        assert_eq!(effective_min_age(base_age, over_125, cap, 0), (base_age + MIN_AGE_PRESSURE_LOW_REOPEN) / 2);
        assert_eq!(effective_max_evict(over_125, cap), 512);

        // >= 25% overshoot hits floor (30f when reopen_pct <= 2%, 90f <= 10%, 180f > 10%) and 1024 batch.
        let over_25 = cap + cap / 4;
        assert_eq!(effective_min_age(base_age, over_25, cap, 0), MIN_AGE_PRESSURE_LOW_REOPEN);
        assert_eq!(effective_min_age(base_age, over_25, cap, 2), MIN_AGE_PRESSURE_LOW_REOPEN);
        assert_eq!(effective_min_age(base_age, over_25, cap, 5), MIN_AGE_PRESSURE_MED_REOPEN);
        assert_eq!(effective_min_age(base_age, over_25, cap, 15), MIN_AGE_PRESSURE_HIGH_REOPEN);
        assert_eq!(effective_max_evict(over_25, cap), 1024);

        // w248 scenario (5.70 GiB vs 3.75 GiB cap, ~52% overshoot, 0% reopen): 30f age, 2048 batch.
        let w248_live = 5837u64 << 20;
        let w248_cap = 3840u64 << 20;
        assert_eq!(effective_min_age(base_age, w248_live, w248_cap, 0), 30);
        assert_eq!(effective_max_evict(w248_live, w248_cap), 2048);

        // Custom smaller base_min_age is never raised by pressure floor.
        assert_eq!(pressure_age_floor(20, 0), 20);
        assert_eq!(effective_min_age(20, w248_live, w248_cap, 0), 20);
    }
}
