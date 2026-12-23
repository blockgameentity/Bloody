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
//! - `VICTORY_TEX_READONLY_CAP_MIB` (default `3072` MiB; `0` = disabled)
//! - `VICTORY_TEX_READONLY_MIN_AGE` (default `300` frames)

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use rustc_hash::FxHashMap;

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

pub(super) const DEFAULT_CAP_MIB: u64 = 3072;
pub(super) const DEFAULT_MIN_AGE_FRAMES: u64 = 300;
const COOLDOWN_IDLE_FRAMES: u64 = 64;
const COOLDOWN_PRESSURE_FRAMES: u64 = 32;
const HYSTERESIS_PCT: u64 = 90;
const MAX_EVICT_PER_SWEEP: usize = 1024;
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
static LAST_HIT_LIMIT: AtomicU64 = AtomicU64::new(0);
static LIVE_READONLY_BYTES: AtomicU64 = AtomicU64::new(0);
static EVICTED_TOTAL: AtomicU64 = AtomicU64::new(0);
static FREED_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);
static SWEEPS_TOTAL: AtomicU64 = AtomicU64::new(0);

static SKIP_NOT_UPLOADED: AtomicU64 = AtomicU64::new(0);
static SKIP_WRITABLE_DESC: AtomicU64 = AtomicU64::new(0);
static SKIP_GENERAL: AtomicU64 = AtomicU64::new(0);
static SKIP_DEPTH: AtomicU64 = AtomicU64::new(0);
static SKIP_HAZARD: AtomicU64 = AtomicU64::new(0);
static SKIP_MAPPED: AtomicU64 = AtomicU64::new(0);
static SKIP_NOT_QUIET: AtomicU64 = AtomicU64::new(0);
static SKIP_RELEASED: AtomicU64 = AtomicU64::new(0);
static SKIP_YOUNG: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    pub(super) cap_bytes: u64,
    pub(super) min_age_frames: u64,
}

pub(super) fn parse_settings(cap_mib: Option<&str>, min_age: Option<&str>) -> Settings {
    let cap_bytes = match cap_mib.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => match s.parse::<u64>() {
            Ok(0) => 0,
            Ok(mib) => mib.checked_mul(1 << 20).unwrap_or(DEFAULT_CAP_MIB << 20),
            Err(_) => DEFAULT_CAP_MIB << 20,
        },
        None => DEFAULT_CAP_MIB << 20,
    };
    let min_age_frames = min_age
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MIN_AGE_FRAMES);
    Settings {
        cap_bytes,
        min_age_frames,
    }
}

#[cold]
fn init_settings(cap_slot: &AtomicU64, age_slot: &AtomicU64) -> Settings {
    let s = parse_settings(
        std::env::var("VICTORY_TEX_READONLY_CAP_MIB").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_MIN_AGE").ok().as_deref(),
    );
    cap_slot.store(s.cap_bytes, Relaxed);
    age_slot.store(s.min_age_frames, Release);
    tracing::info!(
        cap_mib = s.cap_bytes >> 20,
        min_age_frames = s.min_age_frames,
        "cold read-only texture cap configured (VICTORY_TEX_READONLY_CAP_MIB=0 to disable)"
    );
    s
}

#[inline]
pub(super) fn settings() -> Settings {
    static CAP: AtomicU64 = AtomicU64::new(0);
    static AGE: AtomicU64 = AtomicU64::new(0);
    let age = AGE.load(Acquire);
    if age == 0 {
        return init_settings(&CAP, &AGE);
    }
    Settings {
        cap_bytes: CAP.load(Relaxed),
        min_age_frames: age,
    }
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
pub(super) fn pick_cold_victims(
    mut candidates: Vec<ColdCandidate>,
    need_free: u64,
    max_evict: usize,
    pinned: &dyn Fn(usize) -> bool,
) -> (Vec<usize>, u64) {
    if need_free == 0 || max_evict == 0 || candidates.is_empty() {
        return (Vec::new(), 0);
    }
    let mut remaining: FxHashMap<usize, usize> = FxHashMap::default();
    for c in &candidates {
        let entry = remaining.entry(c.tracked_ptr).or_insert(c.strong_count.max(1));
        *entry = (*entry).max(c.strong_count.max(1));
    }
    candidates.sort_unstable_by_key(|c| (pinned(c.key), c.last_used, c.key));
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
    (out, freed)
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
    }
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    let s = settings();
    out.push(("residency.readonly_cap_bytes".into(), s.cap_bytes));
    out.push(("residency.readonly_live_bytes".into(), LIVE_READONLY_BYTES.load(Relaxed)));
    out.push(("residency.readonly_cap_evicted".into(), EVICTED_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_freed_bytes".into(), FREED_BYTES_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_sweeps".into(), SWEEPS_TOTAL.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_not_uploaded".into(), SKIP_NOT_UPLOADED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_writable_desc".into(), SKIP_WRITABLE_DESC.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_general".into(), SKIP_GENERAL.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_depth".into(), SKIP_DEPTH.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_hazard".into(), SKIP_HAZARD.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_mapped".into(), SKIP_MAPPED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_not_quiet".into(), SKIP_NOT_QUIET.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_released".into(), SKIP_RELEASED.load(Relaxed)));
    out.push(("residency.readonly_cap_skip_young".into(), SKIP_YOUNG.load(Relaxed)));
}

/// Runs the cold read-only placed-texture cap sweep on a frame cooldown.
/// Returns `(evicted_count, estimated_unique_freed_bytes)`.
pub(super) fn maintain(current_frame: u64) -> (u64, u64) {
    let s = settings();
    if s.cap_bytes == 0 || current_frame == 0 || current_frame <= s.min_age_frames {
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

    let min_frame = current_frame - s.min_age_frames;
    let placed_keys = super::made::placed_readonly_keys();
    let mut skips = SkipCounts::default();
    if placed_keys.is_empty() {
        LIVE_READONLY_BYTES.store(0, Relaxed);
        LAST_HIT_LIMIT.store(0, Relaxed);
        skips.store();
        return (0, 0);
    }

    // Measure unique live read-only VRAM across placed `UPLOADED` non-writable
    // non-depth non-GENERAL targets (the exact pool evictable via
    // `heap_owners::reopen_for`), and gather cold candidates in one
    // shard-at-a-time pass.
    let mut seen_tracked: rustc_hash::FxHashSet<usize> = rustc_hash::FxHashSet::default();
    let mut unique_bytes = 0u64;
    let mut candidates = Vec::new();
    for key in placed_keys {
        if !UPLOADED.contains(key) {
            skips.not_uploaded += 1;
            continue;
        }
        if DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable()) {
            skips.writable_desc += 1;
            continue;
        }
        let probed = TARGETS.with_ref(key, |t| {
            let tracked_ptr = Arc::as_ptr(&t._tracked) as usize;
            let strong_count = Arc::strong_count(&t._tracked);
            let vram = t.vram_bytes.max(4096);
            let is_general = t.image.is_general();
            let usage = t.image.description().usage.as_raw();
            let last_used = super::feedback::effective_last_used(
                t.last_used_frame.load(Relaxed),
                &t.bound_slots,
            );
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
        if last_used <= min_frame {
            candidates.push((key, last_used, vram, tracked_ptr, strong_count, is_general, usage));
        } else {
            skips.young += 1;
        }
    }
    LIVE_READONLY_BYTES.store(unique_bytes, Relaxed);
    if unique_bytes <= s.cap_bytes {
        LAST_HIT_LIMIT.store(0, Relaxed);
        skips.store();
        return (0, 0);
    }

    // Apply all remaining safety guards only when actually over the cap.
    let cold: Vec<ColdCandidate> = candidates
        .into_iter()
        .filter_map(|(key, last_used, vram_bytes, tracked_ptr, strong_count, is_general, usage)| {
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
    skips.store();

    let target_bytes = s.cap_bytes.saturating_mul(HYSTERESIS_PCT) / 100;
    let need_free = unique_bytes.saturating_sub(target_bytes);
    let (victims, freed) = pick_cold_victims(
        cold,
        need_free,
        MAX_EVICT_PER_SWEEP,
        &|k| super::feedback::pinned(k, current_frame),
    );
    let hit_limit = victims.len() >= MAX_EVICT_PER_SWEEP && freed < need_free;
    LAST_HIT_LIMIT.store(u64::from(hit_limit), Relaxed);

    if victims.is_empty() {
        return (0, 0);
    }
    let mut evicted = 0u64;
    let mut reopened = 0u64;
    for key in victims {
        if crate::hazard::gpu_written(key)
            || DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable())
            || !UPLOADED.contains(key)
        {
            continue;
        }
        super::feedback::note_evicted(key, current_frame);
        super::made::retire(key);
        reopened = reopened.saturating_add(crate::list::heap_owners::reopen_for(key as u64) as u64);
        evicted += 1;
    }
    if evicted > 0 {
        super::residency::add_reopened_slots(reopened);
        super::residency::shrink_maps();
        let total = EVICTED_TOTAL.fetch_add(evicted, Relaxed) + evicted;
        FREED_BYTES_TOTAL.fetch_add(freed, Relaxed);
        tracing::info!(
            evicted,
            total_evicted = total,
            freed_mib = freed >> 20,
            live_mib = unique_bytes >> 20,
            cap_mib = s.cap_bytes >> 20,
            reopened,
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
        assert_eq!(DEFAULT_CAP_MIB, 3072);
        assert_eq!(DEFAULT_MIN_AGE_FRAMES, 300);

        let d = parse_settings(None, None);
        assert_eq!(d.cap_bytes, DEFAULT_CAP_MIB << 20);
        assert_eq!(d.min_age_frames, DEFAULT_MIN_AGE_FRAMES);

        let off = parse_settings(Some("0"), None);
        assert_eq!(off.cap_bytes, 0, "VICTORY_TEX_READONLY_CAP_MIB=0 disables the cap");

        let custom = parse_settings(Some("4096"), Some("900"));
        assert_eq!(custom.cap_bytes, 4096 << 20);
        assert_eq!(custom.min_age_frames, 900);

        let bad = parse_settings(Some("nope"), Some("0"));
        assert_eq!(bad, d);

        let overflow = parse_settings(Some("18446744073709551615"), None);
        assert_eq!(overflow.cap_bytes, DEFAULT_CAP_MIB << 20);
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
        let (victims, freed) = pick_cold_victims(c, 500, 1, &|k| k == 0);
        assert_eq!(victims, vec![1]);
        assert_eq!(freed, 0);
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
        super::super::made::retire(k_placed_ro);
        assert_eq!(crate::list::heap_owners::reopen_for(k_placed_ro as u64), 1);
        assert!(!super::super::made::placed_readonly_keys().contains(&k_placed_ro));
        assert!(!UPLOADED.contains(k_placed_ro));

        // Re-bind recreates cleanly.
        super::super::made::uploaded_with_phys(k_placed_ro, 0x6_0000_0000, 0x1000, &desc_ro, None, true);
        assert!(super::super::made::placed_readonly_keys().contains(&k_placed_ro));
        assert!(UPLOADED.contains(k_placed_ro));

        // Cleanup.
        super::super::made::retire(k_placed_ro);
        super::super::made::retire(k_committed_ro);
        super::super::made::retire(k_writable);
    }
}
