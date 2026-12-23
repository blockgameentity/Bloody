//! 64-shard `TARGETS` table: breaks the single global `TARGETS` mutex
//! (`188,696` waits = `29.08 s` across recording & texture worker threads) into
//! 64 cache-line-aligned `RwLock` shards backed by `FxHashMap`, keyed by
//! `(key * phi) >> 58`.
//!
//! Each multi-key or full-table caller locks one shard at a time and drops it
//! before touching any other table (`UPLOADED`, `DESCRIPTIONS`, or another
//! shard), preserving deadlock-free lock ordering.

use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Release}};

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use rustc_hash::FxHashMap;

use crate::counters::lockstat::LockStat;

use super::Target;

pub(crate) const SHARDS: usize = 256;

type ShardMap = Option<FxHashMap<usize, Target>>;

#[repr(align(64))]
struct Shard {
    map: RwLock<ShardMap>,
    count: AtomicUsize,
}

pub(crate) struct ShardedTargets {
    shards: [Shard; SHARDS],
    stat: LockStat,
}

impl ShardedTargets {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            shards: [const { Shard { map: RwLock::new(None), count: AtomicUsize::new(0) } }; SHARDS],
            stat: LockStat::new(name),
        }
    }

    #[inline]
    pub(crate) const fn shard_idx(key: usize) -> usize {
        ((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize
    }

    #[inline]
    pub(crate) fn read_shard(&'static self, key: usize) -> RwLockReadGuard<'static, ShardMap> {
        self.stat.read(&self.shards[Self::shard_idx(key)].map)
    }

    #[inline]
    pub(crate) fn write_shard(&'static self, key: usize) -> RwLockWriteGuard<'static, ShardMap> {
        self.stat.write(&self.shards[Self::shard_idx(key)].map)
    }

    #[inline]
    pub(crate) fn contains(&'static self, key: usize) -> bool {
        let shard = &self.shards[Self::shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return false;
        }
        self.stat
            .read(&shard.map)
            .as_ref()
            .is_some_and(|map| map.contains_key(&key))
    }

    #[inline]
    pub(crate) fn with_ref<R>(&'static self, key: usize, f: impl FnOnce(&Target) -> R) -> Option<R> {
        let shard = &self.shards[Self::shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return None;
        }
        let guard = self.stat.read(&shard.map);
        let target = guard.as_ref()?.get(&key)?;
        Some(f(target))
    }

    #[inline]
    pub(crate) fn with_mut<R>(
        &'static self,
        key: usize,
        f: impl FnOnce(&mut Target) -> R,
    ) -> Option<R> {
        let shard = &self.shards[Self::shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return None;
        }
        let mut guard = self.stat.write(&shard.map);
        let target = guard.as_mut()?.get_mut(&key)?;
        Some(f(target))
    }

    /// Inserts `candidate` at `key` unless already present; never replaces.
    /// Returns `Some(candidate)` if it lost the race.
    pub(crate) fn insert_first(&'static self, key: usize, candidate: Target) -> Option<Target> {
        let shard = &self.shards[Self::shard_idx(key)];
        let mut guard = self.stat.write(&shard.map);
        let map = guard.get_or_insert_with(FxHashMap::default);
        let lost = super::keep::keep_first(map, key, candidate);
        if lost.is_none() {
            shard.count.store(map.len(), Release);
        }
        lost
    }

    pub(crate) fn remove(&'static self, key: usize) -> Option<Target> {
        let shard = &self.shards[Self::shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return None;
        }
        let mut guard = self.stat.write(&shard.map);
        let map = guard.as_mut()?;
        let removed = map.remove(&key);
        if removed.is_some() {
            shard.count.store(map.len(), Release);
        }
        removed
    }

    /// Visits every live `(key, &Target)` across all shards, locking one shard
    /// at a time. Callers must NOT acquire `UPLOADED`/`DESCRIPTIONS` or another
    /// shard inside `f`.
    pub(crate) fn for_each(&'static self, mut f: impl FnMut(usize, &Target)) {
        for shard in &self.shards {
            if shard.count.load(Acquire) == 0 {
                continue;
            }
            let guard = self.stat.read(&shard.map);
            if let Some(map) = guard.as_ref() {
                for (&key, target) in map {
                    f(key, target);
                }
            }
        }
    }

    /// Finds the first `Some(r)` across all shards, locking one shard at a time.
    pub(crate) fn find_map<R>(&'static self, mut f: impl FnMut(usize, &Target) -> Option<R>) -> Option<R> {
        for shard in &self.shards {
            if shard.count.load(Acquire) == 0 {
                continue;
            }
            let guard = self.stat.read(&shard.map);
            if let Some(map) = guard.as_ref() {
                for (&key, target) in map {
                    if let Some(found) = f(key, target) {
                        return Some(found);
                    }
                }
            }
        }
        None
    }

    pub(crate) fn shrink(&'static self) {
        for shard in &self.shards {
            if shard.count.load(Acquire) == 0 {
                continue;
            }
            let mut guard = self.stat.write(&shard.map);
            if let Some(map) = guard.as_mut()
                && map.capacity() > map.len().saturating_mul(4).max(64)
            {
                map.shrink_to(map.len().saturating_mul(2).max(32));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    #[test]
    fn shards_are_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<Shard>(), 64);
        assert_eq!(std::mem::size_of::<Shard>() % 64, 0);
    }

    #[test]
    fn sharding_distributes_strided_addresses_across_all_256_shards() {
        let mut hit = [false; SHARDS];
        // 4 KiB and 64 KiB strided console addresses should hit every shard.
        for i in 0..1024usize {
            let addr = 0x2000_0000_0000usize + i * 0x1_0000;
            hit[ShardedTargets::shard_idx(addr)] = true;
        }
        let distinct = hit.iter().filter(|&&h| h).count();
        assert_eq!(distinct, SHARDS, "expected all {SHARDS} shards covered, got {distinct}");
    }

    #[test]
    fn sharded_map_concurrent_shard_access_never_blocks_disjoint_keys() {
        // Pick two keys landing on distinct shards.
        let k0 = 0x1000_0000usize;
        let k1 = (1usize..1024)
            .map(|i| k0 + i * 0x1000)
            .find(|&k| ShardedTargets::shard_idx(k) != ShardedTargets::shard_idx(k0))
            .unwrap();
        // Holding k0's shard exclusively must allow try_write on k1's shard.
        let _g0 = super::super::TARGETS.write_shard(k0);
        let idx1 = ShardedTargets::shard_idx(k1);
        let g1 = super::super::TARGETS.shards[idx1].map.try_write();
        assert!(g1.is_some(), "disjoint shard must remain unlocked while another shard is held");
    }

    #[test]
    fn concurrent_readers_share_same_shard_and_exclude_writers() {
        let key = 0x3000_0000usize;
        let idx = ShardedTargets::shard_idx(key);
        let readers = 4;
        let barrier = Barrier::new(readers);

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..readers {
                handles.push(s.spawn(|| {
                    let g = super::super::TARGETS.read_shard(key);
                    barrier.wait();
                    assert!(
                        super::super::TARGETS.shards[idx].map.try_write().is_none(),
                        "writer must wait while readers hold the shard"
                    );
                    drop(g);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });

        let w = super::super::TARGETS.shards[idx].map.try_write();
        assert!(w.is_some(), "writer must acquire once readers finish");
    }

    #[test]
    fn fx_shard_map_insert_with_mut_and_remove_semantics() {
        #[repr(align(64))]
        struct TestShard(RwLock<Option<FxHashMap<usize, u64>>>);

        let shards = [const { TestShard(RwLock::new(None)) }; SHARDS];
        std::thread::scope(|s| {
            for t in 0..8usize {
                let shards_ref = &shards;
                s.spawn(move || {
                    for i in 0..256usize {
                        let key = 0x4000_0000usize + (t * 256 + i) * 0x1000;
                        let idx = ShardedTargets::shard_idx(key);
                        {
                            let mut w = shards_ref[idx].0.write();
                            let map = w.get_or_insert_with(FxHashMap::default);
                            assert!(super::super::keep::keep_first(map, key, i as u64).is_none());
                            assert_eq!(super::super::keep::keep_first(map, key, 999), Some(999));
                        }
                        {
                            let r = shards_ref[idx].0.read();
                            assert_eq!(r.as_ref().and_then(|m| m.get(&key)).copied(), Some(i as u64));
                        }
                        {
                            let mut w = shards_ref[idx].0.write();
                            if let Some(v) = w.as_mut().and_then(|m| m.get_mut(&key)) {
                                *v += 1000;
                            }
                        }
                        {
                            let r = shards_ref[idx].0.read();
                            assert_eq!(
                                r.as_ref().and_then(|m| m.get(&key)).copied(),
                                Some(i as u64 + 1000)
                            );
                        }
                        {
                            let mut w = shards_ref[idx].0.write();
                            assert_eq!(w.as_mut().and_then(|m| m.remove(&key)), Some(i as u64 + 1000));
                            assert_eq!(w.as_mut().and_then(|m| m.remove(&key)), None);
                        }
                    }
                });
            }
        });
    }
}
