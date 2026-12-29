//! P5(c) Residency Feedback Bitmap (152 KiB) & P6 VRAM Budget LRU Eviction.
//!
//! - **P5(c):** Two lock-free 152 KiB atomic bitmaps (`1,245,184` heap slots,
//!   1 bit per slot): `RESIDENT` tracks which heap descriptors currently have
//!   a live GPU image, and `WANTED` collects per-frame misses (`mark_wanted`)
//!   drained in O(active words) after frame completion (`drain_wanted`).
//! - **P6:** When `VK_EXT_memory_budget` (`victory_vulkan::budget::current()`)
//!   reports usage above the eviction watermark (default 85% of budget),
//!   `evict_lru_if_over_budget` retires least-recently-used read-only uploaded
//!   textures (unused for >= 16 frames) via `made::retire` (safe deferred
//!   destruction; source bytes remain in title memory for automatic re-detile
//!   on next use).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

/// 152 KiB = 19,456 `u64` words = 1,245,184 slots (covers > 1,045,552 heap slots).
pub const BITMAP_WORDS: usize = 19_456;
pub const MAX_SLOTS: u32 = (BITMAP_WORDS * 64) as u32;

const EVICT_WATERMARK_PCT: u64 = 85;
const EVICT_HEADROOM_BYTES: u64 = 128 << 20;
const EVICT_MIN_AGE_FRAMES: u64 = 16;
const EVICT_COOLDOWN_FRAMES: u64 = 4;
const DEAD_SWEEP_INTERVAL_FRAMES: u64 = 16;
const DEAD_DIRTY_AGE_FRAMES: u64 = 16;
const DEAD_WINDOW_SIZE: usize = 2048;

static RESIDENT: [AtomicU64; BITMAP_WORDS] = [const { AtomicU64::new(0) }; BITMAP_WORDS];
static WANTED: [AtomicU64; BITMAP_WORDS] = [const { AtomicU64::new(0) }; BITMAP_WORDS];
static EVICTED_TOTAL: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_DEAD_TOTAL: AtomicU64 = AtomicU64::new(0);
static LAST_EVICT_FRAME: AtomicU64 = AtomicU64::new(0);
static LAST_DEAD_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
static DEAD_SWEEP_CURSOR: AtomicUsize = AtomicUsize::new(0);

/// Whether heap slot `slot` currently has a resident GPU texture.
pub fn is_resident(slot: u32) -> bool {
    if slot >= MAX_SLOTS {
        return false;
    }
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    (RESIDENT[word].load(Ordering::Acquire) & bit) != 0
}

/// Marks heap slot `slot` as resident (clears any pending wanted bit).
pub fn mark_resident(slot: u32) {
    if slot >= MAX_SLOTS {
        return;
    }
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    if (RESIDENT[word].load(Ordering::Relaxed) & bit) == 0 {
        RESIDENT[word].fetch_or(bit, Ordering::Release);
    }
    if (WANTED[word].load(Ordering::Relaxed) & bit) != 0 {
        WANTED[word].fetch_and(!bit, Ordering::Relaxed);
    }
}

/// Marks heap slot `slot` as evicted (no longer resident).
pub fn mark_evicted(slot: u32) {
    if slot >= MAX_SLOTS {
        return;
    }
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    if (RESIDENT[word].load(Ordering::Relaxed) & bit) != 0 {
        RESIDENT[word].fetch_and(!bit, Ordering::Release);
    }
}

/// Records a residency miss for `slot` into the per-frame wanted bitmap
/// (no-op if `slot` is already resident or already marked wanted).
pub fn mark_wanted(slot: u32) {
    if slot >= MAX_SLOTS || is_resident(slot) {
        return;
    }
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    if (WANTED[word].load(Ordering::Relaxed) & bit) == 0 {
        WANTED[word].fetch_or(bit, Ordering::Relaxed);
    }
}

/// Atomically drains every wanted slot index set since the last drain.
pub fn drain_wanted() -> Vec<u32> {
    let mut out = Vec::new();
    let mut drain_word = |w: usize| {
        let mut bits = WANTED[w].swap(0, Ordering::AcqRel);
        let base = (w as u32) * 64;
        while bits != 0 {
            out.push(base + bits.trailing_zeros());
            bits &= bits - 1;
        }
    };
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `WANTED` is a static `[AtomicU64; BITMAP_WORDS]`; on x86-64 aligned 64-bit loads are
    // atomic and `drain_word` uses `swap(0, AcqRel)` on each reported index so no bit is lost.
    if victory_blood::placed_fast::enabled()
        && unsafe {
            victory_blood::placed_fast::find_nz_u64_collect_raw(
                WANTED.as_ptr().cast::<u64>(),
                BITMAP_WORDS,
                &mut drain_word,
            )
        }
    {
        return out;
    }
    for (w, cell) in WANTED.iter().enumerate() {
        if cell.load(Ordering::Relaxed) != 0 {
            drain_word(w);
        }
    }
    out
}

/// Heap descriptor slots asked to be stamped again after their texture was evicted.
static REOPENED_SLOTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn reopened_slots() -> u64 {
    REOPENED_SLOTS.load(Ordering::Relaxed)
}

pub(super) fn add_reopened_slots(n: u64) {
    REOPENED_SLOTS.fetch_add(n, Ordering::Relaxed);
}

/// Least recently used first, until `need_free` bytes are covered (`(last_used, bytes, key)` in,
/// `(key, bytes)` out; the oldest `last_used` goes first, ties by key for determinism).
pub(crate) fn pick_victims(mut candidates: Vec<(u64, u64, usize)>, need_free: u64, pinned: &dyn Fn(usize) -> bool) -> Vec<(usize, u64)> {
    // Unpinned first (least recently used), pinned ones (recently evicted) only when that is not enough.
    candidates.sort_unstable_by_key(|&(frame, _, key)| (pinned(key), frame, key));
    let mut freed = 0u64;
    let mut out = Vec::new();
    for (_, bytes, key) in candidates {
        out.push((key, bytes));
        freed = freed.saturating_add(bytes);
        if freed >= need_free {
            break;
        }
    }
    out
}

/// Total number of textures evicted by P6 LRU eviction in this process.
pub fn evicted_total() -> u64 {
    EVICTED_TOTAL.load(Ordering::Relaxed)
}

/// Total number of dead/unmapped/abandoned textures reclaimed in this process.
pub fn reclaimed_dead_total() -> u64 {
    RECLAIMED_DEAD_TOTAL.load(Ordering::Relaxed)
}

static LAST_MAINTAIN_FRAME: AtomicU64 = AtomicU64::new(0);

/// Runs periodic dead-texture reclamation, cold read-only VRAM cap eviction,
/// and P6 driver-budget LRU eviction.
pub(crate) fn maintain(current_frame: u64) {
    super::footprint::register();
    super::alias_census::register();
    if current_frame != 0 {
        let prev = LAST_MAINTAIN_FRAME.load(Ordering::Relaxed);
        if prev >= current_frame {
            return;
        }
        if LAST_MAINTAIN_FRAME
            .compare_exchange(prev, current_frame, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
    }
    #[cfg(target_os = "linux")]
    crate::phys::clip::maintain();
    super::feedback::pump(current_frame);
    reclaim_dead_targets(current_frame);
    super::readonly_cap::maintain(current_frame);
    evict_lru_if_over_budget(current_frame);
}

fn under_vram_pressure() -> bool {
    victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && s.budget > 0 && s.usage > evict_limit(s.budget, evict_settings()))
}

fn span_is_mapped(key: usize) -> bool {
    super::made::span_of(key)
        .is_some_and(|(start, end)| crate::resource::readable_end(start).is_some_and(|r| end <= r))
}

/// Reclaims read-only textures that are provably dead:
/// 1) Rolling window of placed `MADE_FROM` entries whose VA span is no longer
///    readable (plus unmapped dirty entries);
/// 2) When under VRAM pressure (`under_vram_pressure()`), abandoned dirty entries
///    untouched for >= `DEAD_DIRTY_AGE_FRAMES` whose content changed. When VRAM
///    is within budget, mapped live dirty targets keep their image and dirty mark
///    for lazy in-place refresh / `Hold::Unchanged` on next bind without thrashing
///    `reopen_dead`.
///
/// Triggered every `DEAD_SWEEP_INTERVAL_FRAMES` frames (never on a wall-clock
/// interval, so slow GPU frames cannot trigger per-frame sweeps).
pub(crate) fn reclaim_dead_targets(current_frame: u64) -> u64 {
    if current_frame == 0 {
        return 0;
    }
    let prev_frame = LAST_DEAD_SWEEP_FRAME.load(Ordering::Relaxed);
    if current_frame < prev_frame.saturating_add(DEAD_SWEEP_INTERVAL_FRAMES) {
        return 0;
    }
    if LAST_DEAD_SWEEP_FRAME
        .compare_exchange(prev_frame, current_frame, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return 0;
    }

    let mut retired = 0u64;
    let max_dirty_frame = current_frame.saturating_sub(DEAD_DIRTY_AGE_FRAMES);
    let abandoned = super::made::abandoned_dirty(max_dirty_frame);
    let mut live_dirty = Vec::new();
    for entry in abandoned {
        if span_is_mapped(entry.0) {
            live_dirty.push(entry);
        } else {
            super::made::retire(entry.0);
            retired += 1;
        }
    }
    if !live_dirty.is_empty() && under_vram_pressure() {
        let evict = super::made::sweep_abandoned(live_dirty, current_frame);
        for &key in &evict {
            super::made::retire(key);
            retired += 1;
        }
        super::reopen_dead::reopen(&evict);
    }
    let cursor = DEAD_SWEEP_CURSOR.load(Ordering::Relaxed);
    let (next_cursor, sample) = super::made::sample_made_window(cursor, DEAD_WINDOW_SIZE);
    DEAD_SWEEP_CURSOR.store(next_cursor, Ordering::Relaxed);
    for (key, start, end) in sample {
        let mapped = crate::resource::readable_end(start).is_some_and(|r| end <= r);
        if !mapped {
            super::made::retire(key);
            retired += 1;
        }
    }
    if retired > 0 {
        shrink_maps();
        let total = RECLAIMED_DEAD_TOTAL.fetch_add(retired, Ordering::Relaxed) + retired;
        if total == retired || total.is_power_of_two() || retired >= 64 {
            tracing::info!(
                reclaimed = retired,
                total_reclaimed = total,
                frame = current_frame,
                "reclaimed unmapped or abandoned dirty textures"
            );
        }
    }
    retired
}

pub(super) fn shrink_maps() {
    TARGETS.shrink();
    UPLOADED.shrink();
    DESCRIPTIONS.shrink();
    super::made::shrink();
    super::phys_cache::prune_dead();
}

/// Eviction watermark knobs: `VICTORY_EVICT_PCT` (percent of the budget,
/// default 85) and `VICTORY_EVICT_TARGET_MB` (absolute usage above which
/// read-only textures are evicted; wins over the percentage). Setting an
/// explicit target MB is useful on small VRAM cards, e.g. 5000 on a 6 GB card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EvictSettings {
    pub pct: u64,
    pub target_bytes: Option<u64>,
}

pub(crate) fn parse_evict(pct: Option<&str>, target_mb: Option<&str>) -> EvictSettings {
    let pct = pct
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|p| (1..=100).contains(p))
        .unwrap_or(EVICT_WATERMARK_PCT);
    let target_bytes = target_mb
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .and_then(|mb| mb.checked_mul(1 << 20));
    EvictSettings { pct, target_bytes }
}

#[cold]
fn init_evict_settings(
    pct_slot: &std::sync::atomic::AtomicU64,
    target_slot: &std::sync::atomic::AtomicU64,
) -> EvictSettings {
    let s = parse_evict(
        std::env::var("VICTORY_EVICT_PCT").ok().as_deref(),
        std::env::var("VICTORY_EVICT_TARGET_MB").ok().as_deref(),
    );
    target_slot.store(s.target_bytes.unwrap_or(0), Ordering::Relaxed);
    pct_slot.store(s.pct, Ordering::Release);
    s
}

#[inline]
fn evict_settings() -> EvictSettings {
    static PCT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TARGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pct = PCT.load(Ordering::Acquire);
    if pct == 0 {
        return init_evict_settings(&PCT, &TARGET);
    }
    let target = TARGET.load(Ordering::Relaxed);
    EvictSettings { pct, target_bytes: (target != 0).then_some(target) }
}

/// The usage above which eviction starts.
pub(crate) fn evict_limit(budget: u64, s: EvictSettings) -> u64 {
    s.target_bytes.unwrap_or_else(|| budget.saturating_mul(s.pct) / 100)
}

/// P6: Checks `VK_EXT_memory_budget` at most once every [`EVICT_COOLDOWN_FRAMES`]
/// frames and evicts least-recently-used read-only uploaded textures when VRAM
/// usage exceeds the watermark. Returns `(evicted_count, freed_bytes_est)`.
pub(crate) fn evict_lru_if_over_budget(current_frame: u64) -> (u64, u64) {
    if current_frame == 0 {
        return (0, 0);
    }
    let prev = LAST_EVICT_FRAME.load(Ordering::Relaxed);
    if prev != 0 && current_frame < prev.saturating_add(EVICT_COOLDOWN_FRAMES) {
        return (0, 0);
    }
    let Some(sample) = victory_vulkan::budget::current() else {
        return (0, 0);
    };
    if !sample.exact || sample.budget == 0 {
        return (0, 0);
    }
    let limit = evict_limit(sample.budget, evict_settings());
    if sample.usage <= limit {
        return (0, 0);
    }
    if LAST_EVICT_FRAME
        .compare_exchange(prev, current_frame, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return (0, 0);
    }

    let need_free = sample
        .usage
        .saturating_sub(limit)
        .saturating_add(EVICT_HEADROOM_BYTES);
    let min_frame = current_frame.saturating_sub(EVICT_MIN_AGE_FRAMES);

    let candidate_keys: Vec<usize> = UPLOADED
        .snapshot()
        .into_iter()
        .filter(|&key| !DESCRIPTIONS.get(key).is_some_and(|desc| desc.gpu_writable()))
        .collect();
    let feedback_active = super::feedback::active();
    let candidates: Vec<(u64, u64, usize)> = candidate_keys
        .into_iter()
        .filter_map(|key| {
            let info = TARGETS.with_ref(key, |t| {
                let is_general = t.image.is_general();
                let usage_flags = t.image.description().usage.as_raw();
                if is_general || (usage_flags & super::readonly_cap::DEPTH_USAGE_BIT) != 0 {
                    return None;
                }
                let raw_last = t.last_used_frame.load(Ordering::Relaxed);
                let last_used = if feedback_active {
                    super::feedback::effective_last_used(raw_last, &t.bound_slots)
                } else {
                    raw_last
                };
                if last_used > min_frame {
                    return None;
                }
                Some((last_used, t.vram_bytes.max(4096), is_general, usage_flags))
            })??;
            let (last_used, vram_bytes, is_general, usage_flags) = info;
            // Release after migrate: a texture whose source pages are released has its only
            // copy of the texels in VRAM (design 4.3): evicting the image would lose them.
            let released = super::made::span_of(key)
                .is_some_and(|(s, e)| crate::devmem::released_overlaps(s, e));
            super::readonly_cap::is_evictable_readonly(
                true,
                false,
                super::made::copied::must_stay(key),
                is_general,
                usage_flags,
                super::mapped::is_mapped(key),
                super::prep::quiet(key),
                released,
                last_used,
                min_frame,
            )
            .then_some((last_used, vram_bytes, key))
        })
        .collect();

    if candidates.is_empty() {
        return (0, 0);
    }
    let mut freed = 0u64;
    let mut count = 0u64;
    for (key, bytes) in pick_victims(candidates, need_free, &|k| super::feedback::pinned(k, current_frame)) {
        if !super::readonly_cap::still_evictable(key) {
            continue;
        }
        super::feedback::note_evicted(key, current_frame);
        super::made::retire(key);
        // Bindless descriptors stamped for it would stay on the stand-in for good: stamp them again.
        REOPENED_SLOTS.fetch_add(crate::list::heap_owners::reopen_for(key as u64) as u64, Ordering::Relaxed);
        freed = freed.saturating_add(bytes);
        count += 1;
    }
    if count > 0 {
        shrink_maps();
        let total = EVICTED_TOTAL.fetch_add(count, Ordering::Relaxed) + count;
        tracing::info!(
            evicted = count,
            total_evicted = total,
            freed_mib = freed >> 20,
            usage_mib = sample.usage >> 20,
            budget_mib = sample.budget >> 20,
            "P6 VRAM budget: evicted LRU read-only textures"
        );
    }
    (count, freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn victims_are_least_recently_used_first_and_stop_when_enough_is_freed() {
        let _serial = crate::test_serial::lock();
        let c = vec![(50, 10, 3), (10, 10, 1), (30, 10, 2), (10, 10, 0), (90, 10, 4)];
        assert_eq!(pick_victims(c.clone(), 25, &|_| false), vec![(0, 10), (1, 10), (2, 10)]);
        assert_eq!(pick_victims(c.clone(), 1, &|_| false), vec![(0, 10)]);
        assert_eq!(pick_victims(c.clone(), 1000, &|_| false).len(), 5, "everything when that is not enough");
        assert!(pick_victims(Vec::new(), 5, &|_| false).is_empty());
        // A pinned (recently evicted) texture goes last even when it is the oldest.
        assert_eq!(pick_victims(c.clone(), 25, &|k| k == 0), vec![(1, 10), (2, 10), (3, 10)]);
        assert_eq!(pick_victims(c, 1000, &|k| k == 0 || k == 1).iter().map(|v| v.0).collect::<Vec<_>>(), vec![2, 3, 4, 0, 1]);
    }

    #[test]
    fn evict_limit_defaults_pct_and_target_wins() {
        let _serial = crate::test_serial::lock();
        let d = parse_evict(None, None);
        assert_eq!(d, EvictSettings { pct: 85, target_bytes: None });
        assert_eq!(evict_limit(100 << 30, d), 85 << 30);
        let t = parse_evict(Some("90"), Some("5000"));
        assert_eq!(evict_limit(100 << 30, t), 5000 << 20);
        assert_eq!(parse_evict(Some("0"), Some("x")), d);
        assert_eq!(parse_evict(Some("101"), Some("0")), d);
        assert_eq!(evict_limit(1000, parse_evict(Some("90"), None)), 900);
    }

    #[test]
    fn residency_and_wanted_bitmaps_track_slots_cleanly() {
        let _serial = crate::test_serial::lock();
        let s0 = 42u32;
        let s1 = 1_045_551u32;
        mark_evicted(s0);
        mark_evicted(s1);
        assert!(!is_resident(s0));
        assert!(!is_resident(s1));

        mark_wanted(s0);
        mark_wanted(s1);
        mark_wanted(MAX_SLOTS + 5); // out-of-bounds ignored safely
        let drained = drain_wanted();
        assert!(drained.contains(&s0));
        assert!(drained.contains(&s1));
        assert!(drain_wanted().is_empty(), "second drain is empty");

        mark_resident(s0);
        assert!(is_resident(s0));
        mark_wanted(s0); // already resident -> ignored
        assert!(drain_wanted().is_empty());

        mark_evicted(s0);
        assert!(!is_resident(s0));
    }

    #[test]
    fn reclaim_dead_targets_clears_abandoned_dirty_after_age_limit() {
        let _serial = crate::test_serial::lock();
        let seed_frame = LAST_DEAD_SWEEP_FRAME.load(Ordering::Relaxed).max(crate::frame::current());
        let _ = reclaim_dead_targets(seed_frame + DEAD_SWEEP_INTERVAL_FRAMES);

        let key = 0xDEAD_1000usize;
        let start = 0x5_0000_0000u64;
        let desc = crate::resource::ResourceDesc::sampled(71, 64, 64);
        super::super::made::uploaded(key, start, 0x1000, &desc);
        let marked_frame = crate::frame::current();
        assert_eq!(super::super::made::memory_changed_kind(start, start + 0x1000, false), 1);

        // Before reaching DEAD_SWEEP_INTERVAL_FRAMES / DEAD_DIRTY_AGE_FRAMES, nothing reclaims.
        let base_frame = LAST_DEAD_SWEEP_FRAME.load(Ordering::Relaxed);
        assert_eq!(reclaim_dead_targets(base_frame + 1), 0);
        assert!(super::super::made::abandoned_dirty(marked_frame).iter().any(|m| m.0 == key));

        let before = reclaimed_dead_total();
        let retired = reclaim_dead_targets(base_frame.max(marked_frame) + DEAD_SWEEP_INTERVAL_FRAMES + DEAD_DIRTY_AGE_FRAMES);
        assert!(retired >= 1);
        assert_eq!(reclaimed_dead_total(), before + retired);
        assert_eq!(
            super::super::made::memory_changed_kind(start, start + 0x1000, false),
            0,
            "reclaimed target is removed from MADE_FROM"
        );
    }

    #[test]
    fn reclaim_dead_targets_keeps_mapped_dirty_targets_without_vram_pressure() {
        let _serial = crate::test_serial::lock();
        let buf = vec![7u8; 0x2000];
        let start = buf.as_ptr() as u64;
        let key = 0xDEAD_2000usize;
        let desc = crate::resource::ResourceDesc::sampled(71, 64, 64);
        super::super::made::uploaded(key, start, 0x2000, &desc);
        let marked_frame = crate::frame::current();
        assert_eq!(super::super::made::memory_changed_kind(start, start + 0x100, true), 1);
        assert!(span_is_mapped(key));

        let base_frame = LAST_DEAD_SWEEP_FRAME.load(Ordering::Relaxed).max(marked_frame);
        let retired = reclaim_dead_targets(base_frame + DEAD_SWEEP_INTERVAL_FRAMES + DEAD_DIRTY_AGE_FRAMES);
        assert_eq!(retired, 0, "mapped live dirty targets must not retire without VRAM pressure");
        assert!(
            super::super::dirty::is_dirty(key),
            "dirty mark remains for lazy in-place refresh on next bind"
        );
        super::super::made::retire(key);
    }
}
