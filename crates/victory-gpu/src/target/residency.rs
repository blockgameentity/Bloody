//! P5(c) Residency Feedback Bitmap (152 KiB) & P6 VRAM Budget LRU Eviction.
//!
//! - **P5(c):** Two lock-free 152 KiB atomic bitmaps (`1,245,184` heap slots,
//!   1 bit per slot): `RESIDENT` tracks which heap descriptors currently have
//!   a live GPU image, and `WANTED` collects per-frame misses (`mark_wanted`)
//!   drained in O(active words) after frame completion (`drain_wanted`).
//! - **P6:** When `VK_EXT_memory_budget` (`victory_vulkan::budget::current()`)
//!   reports usage above 90% of budget, `evict_lru_if_over_budget` retires
//!   least-recently-used read-only uploaded textures (unused for >= 16 frames)
//!   via `made::retire` (safe deferred destruction; source bytes remain in
//!   title memory for automatic re-detile on next use).

use std::sync::atomic::{AtomicU64, Ordering};

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

/// 152 KiB = 19,456 `u64` words = 1,245,184 slots (covers > 1,045,552 heap slots).
pub const BITMAP_WORDS: usize = 19_456;
pub const MAX_SLOTS: u32 = (BITMAP_WORDS * 64) as u32;

const EVICT_WATERMARK_PCT: u64 = 55;
const EVICT_HEADROOM_BYTES: u64 = 128 << 20;
const EVICT_MIN_AGE_FRAMES: u64 = 16;

static RESIDENT: [AtomicU64; BITMAP_WORDS] = [const { AtomicU64::new(0) }; BITMAP_WORDS];
static WANTED: [AtomicU64; BITMAP_WORDS] = [const { AtomicU64::new(0) }; BITMAP_WORDS];
static EVICTED_TOTAL: AtomicU64 = AtomicU64::new(0);
static LAST_EVICT_FRAME: AtomicU64 = AtomicU64::new(0);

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
    RESIDENT[word].fetch_or(bit, Ordering::Release);
    WANTED[word].fetch_and(!bit, Ordering::Relaxed);
}

/// Marks heap slot `slot` as evicted (no longer resident).
pub fn mark_evicted(slot: u32) {
    if slot >= MAX_SLOTS {
        return;
    }
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    RESIDENT[word].fetch_and(!bit, Ordering::Release);
}

/// Records a residency miss for `slot` into the per-frame wanted bitmap
/// (no-op if `slot` is already resident).
pub fn mark_wanted(slot: u32) {
    if slot >= MAX_SLOTS || is_resident(slot) {
        return;
    }
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    WANTED[word].fetch_or(bit, Ordering::Relaxed);
}

/// Atomically drains every wanted slot index set since the last drain.
pub fn drain_wanted() -> Vec<u32> {
    let mut out = Vec::new();
    for (w, cell) in WANTED.iter().enumerate() {
        let mut bits = cell.swap(0, Ordering::AcqRel);
        let base = (w as u32) * 64;
        while bits != 0 {
            let tz = bits.trailing_zeros();
            out.push(base + tz);
            bits &= bits - 1;
        }
    }
    out
}

/// Total number of textures evicted by P6 LRU eviction in this process.
pub fn evicted_total() -> u64 {
    EVICTED_TOTAL.load(Ordering::Relaxed)
}

/// P6: Checks `VK_EXT_memory_budget` at most once per frame and evicts
/// least-recently-used read-only uploaded textures when VRAM usage exceeds
/// 90% of budget. Returns `(evicted_count, freed_bytes_est)`.
pub(crate) fn evict_lru_if_over_budget(current_frame: u64) -> (u64, u64) {
    if current_frame == 0 {
        return (0, 0);
    }
    let prev = LAST_EVICT_FRAME.load(Ordering::Relaxed);
    if current_frame <= prev {
        return (0, 0);
    }
    let Some(sample) = victory_vulkan::budget::current() else {
        return (0, 0);
    };
    if !sample.exact || sample.budget == 0 {
        return (0, 0);
    }
    let limit = sample.budget.saturating_mul(EVICT_WATERMARK_PCT) / 100;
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

    // Collect read-only uploaded candidates older than `EVICT_MIN_AGE_FRAMES`.
    let mut candidates: Vec<(u64, u64, usize)> = {
        let targets = TARGETS.lock();
        let uploaded = UPLOADED.lock();
        let descs = DESCRIPTIONS.lock();
        let (Some(targets), Some(uploaded)) = (targets.as_ref(), uploaded.as_ref()) else {
            return (0, 0);
        };
        let descs = descs.as_ref();
        uploaded
            .iter()
            .filter_map(|&key| {
                if descs
                    .and_then(|d| d.get(&key))
                    .is_some_and(|desc| desc.gpu_writable())
                {
                    return None;
                }
                let t = targets.get(&key)?;
                if t.last_used_frame > min_frame {
                    return None;
                }
                Some((t.last_used_frame, t.vram_bytes.max(4096), key))
            })
            .collect()
    };

    if candidates.is_empty() {
        return (0, 0);
    }
    candidates.sort_unstable_by_key(|&(frame, _, _)| frame);

    let mut freed = 0u64;
    let mut count = 0u64;
    for (_, bytes, key) in candidates {
        super::made::retire(key);
        freed = freed.saturating_add(bytes);
        count += 1;
        if freed >= need_free {
            break;
        }
    }
    if count > 0 {
        // Reclaim excess host HashMap/HashSet capacity after large LRU evictions
        // so `other.mimalloc` shrinks alongside VRAM.
        if let Some(targets) = TARGETS.lock().as_mut()
            && targets.capacity() > targets.len().saturating_mul(4).max(4096)
        {
            targets.shrink_to(targets.len().saturating_mul(2).max(2048));
        }
        if let Some(uploaded) = UPLOADED.lock().as_mut()
            && uploaded.capacity() > uploaded.len().saturating_mul(4).max(4096)
        {
            uploaded.shrink_to(uploaded.len().saturating_mul(2).max(2048));
        }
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
    fn residency_and_wanted_bitmaps_track_slots_cleanly() {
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
}
