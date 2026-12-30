//! Safe, non-blocking reclamation of orphaned, idle, and oversized `target::mapped` shadow buffers.
//!
//! Strictly obeys `mapped.rs`'s lock order: `SHADOWS`, individual `Shadow`, and `TARGETS` are
//! never held at the same time. Uses `try_lock` so background sweeps never stall a draw/bind.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use parking_lot::Mutex;

use super::{MAPPED, SHADOWS, Shadow, TARGETS, bucket, gpu_owns, readable};

/// Minimum slack above `Vec::len()` before shrinking an active shadow buffer's capacity.
const MIN_SLACK_SHRINK_BYTES: usize = 64 << 10;
/// Minimum table capacity before shrinking an oversized `SHADOWS` or `MAPPED` hash container.
const MIN_TABLE_SHRINK_CAP: usize = 32;
/// Grace period before a shadow absent from `TARGETS` or over released memory is reclaimed as dead.
const ORPHAN_GRACE: Duration = Duration::from_secs(5);

/// Result of one non-blocking shadow reclamation sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReclaimStats {
    pub(crate) orphans_freed: u64,
    pub(crate) orphan_bytes: u64,
    pub(crate) idle_freed: u64,
    pub(crate) idle_bytes: u64,
    pub(crate) slack_bytes: u64,
    pub(crate) maps_shrunk: u64,
    pub(crate) skipped_busy: u64,
}

/// Whether a hash table/set holding `len` entries with capacity `cap` has enough excess slack
/// to justify `shrink_to_fit()` on a background maintenance tick.
#[inline]
pub(crate) fn should_shrink_capacity(len: usize, cap: usize, min_cap: usize) -> bool {
    cap > min_cap && cap > len.saturating_mul(2)
}

/// Removes `key` from `SHADOWS` only if the current entry is the exact `expected` `Arc`.
/// Returns `true` when removed (and decrements `bucket(key)`).
fn forget_shadow_if_eq(key: usize, expected: &Arc<Mutex<Shadow>>) -> bool {
    if bucket(key).load(Ordering::Acquire) == 0 {
        return false;
    }
    let mut guard = SHADOWS.lock();
    let Some(map) = guard.as_mut() else {
        return false;
    };
    let matches = map.get(&key).is_some_and(|cur| Arc::ptr_eq(cur, expected));
    if matches && map.remove(&key).is_some() {
        bucket(key).fetch_sub(1, Ordering::Release);
        return true;
    }
    false
}

/// Releases an owned shadow byte buffer immediately through `pipeline_binary::release_vec_pages`
/// when `VICTORY_MEM_SERIESX_V4=1`, returning allocated capacity bytes.
#[inline]
fn release_buffer(buf: Vec<u8>) -> u64 {
    let cap = buf.capacity() as u64;
    if victory_vulkan::pipeline_binary::mem_seriesx_v4() {
        let _ = victory_vulkan::pipeline_binary::release_vec_pages(buf);
    } else {
        drop(buf);
    }
    cap
}

/// Runs a non-blocking sweep over `SHADOWS` and `MAPPED`:
/// 1. Drops orphaned shadows (absent from `TARGETS` past `ORPHAN_GRACE`, or over released memory).
/// 2. Drops `Shadow::bytes` on idle live shadows (`elapsed >= idle_after`, not writing, not
///    GPU-owned, still readable) while keeping the `Shadow` metadata entry intact so the next bind
///    resyncs cleanly from title memory (zero data loss, zero missed writes).
/// 3. Shrinks oversized slack capacity (`> 64 KiB` above `len`) in active shadow buffers.
/// 4. Shrinks oversized `SHADOWS` / `MAPPED` hash container capacities.
pub(crate) fn reclaim_shadows(idle_after: Duration, max_idle_per_sweep: usize) -> ReclaimStats {
    reclaim_shadows_with_grace(idle_after, ORPHAN_GRACE, max_idle_per_sweep)
}

pub(crate) fn reclaim_shadows_with_grace(
    idle_after: Duration,
    orphan_grace: Duration,
    max_idle_per_sweep: usize,
) -> ReclaimStats {
    let mut stats = ReclaimStats::default();
    let candidates: Vec<(usize, Arc<Mutex<Shadow>>)> = {
        let guard = SHADOWS.lock();
        let Some(map) = guard.as_ref() else {
            return stats;
        };
        if map.is_empty() {
            return stats;
        }
        map.iter().map(|(&k, v)| (k, Arc::clone(v))).collect()
    };

    for (key, shadow_arc) in candidates {
        let (start, len, writing, has_bytes, cap_bytes, slack_bytes, elapsed) = {
            let Some(mut s) = shadow_arc.try_lock() else {
                stats.skipped_busy += 1;
                continue;
            };
            if s.writing {
                stats.skipped_busy += 1;
                continue;
            }
            let elapsed = s.checked.elapsed();
            let (has_bytes, cap_bytes, slack) = match s.bytes.as_mut() {
                Some(b) => {
                    let cap = b.capacity();
                    let extra = cap.saturating_sub(b.len());
                    if elapsed < idle_after && extra >= MIN_SLACK_SHRINK_BYTES {
                        b.shrink_to_fit();
                        let shrunk = cap.saturating_sub(b.capacity());
                        (true, b.capacity() as u64, shrunk as u64)
                    } else {
                        (true, cap as u64, 0)
                    }
                }
                None => (false, 0, 0),
            };
            (s.start, s.len, s.writing, has_bytes, cap_bytes, slack, elapsed)
        };
        stats.slack_bytes = stats.slack_bytes.saturating_add(slack_bytes);
        if writing {
            continue;
        }

        // Orphaned check: absent from TARGETS past grace, or backing memory was released.
        let in_targets = TARGETS.contains(key);
        let released = crate::devmem::released_overlaps(start, start.saturating_add(len as u64));
        if elapsed >= orphan_grace && (!in_targets || released) {
            if forget_shadow_if_eq(key, &shadow_arc) {
                stats.orphans_freed += 1;
                stats.orphan_bytes = stats.orphan_bytes.saturating_add(cap_bytes);
            }
            continue;
        }

        // Idle live shadow check: drop cached byte snapshot only, preserving the Shadow entry.
        if has_bytes
            && stats.idle_freed < max_idle_per_sweep as u64
            && elapsed >= idle_after
            && in_targets
            && !gpu_owns(key)
            && readable(start, len)
            && let Some(mut s) = shadow_arc.try_lock()
            && !s.writing
            && s.checked.elapsed() >= idle_after
            && let Some(buf) = s.bytes.take()
        {
            drop(s);
            let freed = release_buffer(buf);
            stats.idle_freed += 1;
            stats.idle_bytes = stats.idle_bytes.saturating_add(freed);
        }
    }

    // Shrink oversized hash containers (never drops any live entry).
    if let Some(map) = SHADOWS.lock().as_mut()
        && should_shrink_capacity(map.len(), map.capacity(), MIN_TABLE_SHRINK_CAP)
    {
        map.shrink_to_fit();
        stats.maps_shrunk += 1;
    }
    if let Some(set) = MAPPED.lock().as_mut()
        && should_shrink_capacity(set.len(), set.capacity(), MIN_TABLE_SHRINK_CAP)
    {
        set.shrink_to_fit();
        stats.maps_shrunk += 1;
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceDesc;
    use std::time::Instant;

    fn desc() -> ResourceDesc {
        ResourceDesc::sampled(41, 64, 64).with_layout(1)
    }

    #[test]
    fn capacity_shrink_predicate_respects_floor_and_hysteresis() {
        assert!(!should_shrink_capacity(0, 16, 32));
        assert!(!should_shrink_capacity(16, 32, 32));
        assert!(!should_shrink_capacity(20, 40, 32));
        assert!(should_shrink_capacity(10, 64, 32));
        assert!(should_shrink_capacity(0, 64, 32));
    }

    #[test]
    fn orphan_sweep_drops_dead_shadow_and_restores_filter_bucket() {
        let _serial = crate::test_serial::lock();
        let key = 0x7100_9910usize;
        let before = bucket(key).load(Ordering::Relaxed);
        let bytes = vec![5u8; 32 << 10];
        let mut s = Shadow::new(0x1000_0000, bytes.len(), &desc(), Some(bytes));
        s.checked = Instant::now() - Duration::from_secs(10);
        super::super::note_mapped(key);
        {
            let mut guard = SHADOWS.lock();
            super::super::insert(guard.get_or_insert_with(Default::default), key, s);
        }
        assert_eq!(bucket(key).load(Ordering::Relaxed), before + 1);

        // Within grace: must NOT drop yet (guards against concurrent upload inserting into TARGETS).
        let early = reclaim_shadows_with_grace(Duration::from_secs(15), Duration::from_secs(30), 8);
        assert_eq!(early.orphans_freed, 0);
        assert!(super::super::shadow_of(key).is_some());

        // Past grace and absent from TARGETS: safely forgotten, bucket restored.
        let stats = reclaim_shadows_with_grace(Duration::from_secs(15), Duration::from_secs(1), 8);
        assert!(stats.orphans_freed >= 1);
        assert!(stats.orphan_bytes >= (32 << 10));
        assert!(super::super::shadow_of(key).is_none());
        assert_eq!(bucket(key).load(Ordering::Relaxed), before);
        super::super::forget_mapped(key);
    }

    #[test]
    fn forget_shadow_if_eq_never_evicts_a_newer_shadow() {
        let _serial = crate::test_serial::lock();
        let key = 0x7100_9920usize;
        let old_arc = Arc::new(Mutex::new(Shadow::new(0x1000, 16, &desc(), Some(vec![1u8; 16]))));
        let new_arc = Arc::new(Mutex::new(Shadow::new(0x1000, 16, &desc(), Some(vec![2u8; 16]))));
        let before = bucket(key).load(Ordering::Relaxed);
        {
            let mut guard = SHADOWS.lock();
            let map = guard.get_or_insert_with(Default::default);
            map.insert(key, Arc::clone(&new_arc));
            bucket(key).fetch_add(1, Ordering::Release);
        }
        assert!(!forget_shadow_if_eq(key, &old_arc));
        assert!(super::super::shadow_of(key).is_some());
        assert!(forget_shadow_if_eq(key, &new_arc));
        assert!(super::super::shadow_of(key).is_none());
        assert_eq!(bucket(key).load(Ordering::Relaxed), before);
    }
}
