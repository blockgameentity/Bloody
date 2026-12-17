//! 64-shard `TARGETS` table: breaks the single global `TARGETS` mutex
//! (`188,696` waits = `29.08 s` across recording & texture worker threads) into
//! 64 independent mutex shards keyed by `(key * phi) >> 58`.
//!
//! Each multi-key or full-table caller locks one shard at a time and drops it
//! before touching any other table (`UPLOADED`, `DESCRIPTIONS`, or another
//! shard), preserving deadlock-free lock ordering.

use std::collections::HashMap;

use parking_lot::{Mutex, MutexGuard};

use crate::counters::lockstat::LockStat;

use super::Target;

pub(crate) const SHARDS: usize = 64;

type ShardMap = Option<HashMap<usize, Target>>;

pub(crate) struct ShardedTargets {
    shards: [Mutex<ShardMap>; SHARDS],
    stat: LockStat,
}

impl ShardedTargets {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            shards: [const { Mutex::new(None) }; SHARDS],
            stat: LockStat::new(name),
        }
    }

    #[inline]
    pub(crate) const fn shard_idx(key: usize) -> usize {
        ((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
    }

    #[inline]
    pub(crate) fn shard(&'static self, key: usize) -> MutexGuard<'static, ShardMap> {
        self.stat.lock(&self.shards[Self::shard_idx(key)])
    }

    #[inline]
    pub(crate) fn contains(&'static self, key: usize) -> bool {
        self.shard(key)
            .as_ref()
            .is_some_and(|map| map.contains_key(&key))
    }

    #[inline]
    pub(crate) fn with_ref<R>(&'static self, key: usize, f: impl FnOnce(&Target) -> R) -> Option<R> {
        let guard = self.shard(key);
        let target = guard.as_ref()?.get(&key)?;
        Some(f(target))
    }

    #[inline]
    pub(crate) fn with_mut<R>(
        &'static self,
        key: usize,
        f: impl FnOnce(&mut Target) -> R,
    ) -> Option<R> {
        let mut guard = self.shard(key);
        let target = guard.as_mut()?.get_mut(&key)?;
        Some(f(target))
    }

    /// Inserts `candidate` at `key` unless already present; never replaces.
    /// Returns `Some(candidate)` if it lost the race.
    pub(crate) fn insert_first(&'static self, key: usize, candidate: Target) -> Option<Target> {
        let mut guard = self.shard(key);
        super::keep::keep_first(guard.get_or_insert_with(HashMap::new), key, candidate)
    }

    pub(crate) fn remove(&'static self, key: usize) -> Option<Target> {
        let mut guard = self.shard(key);
        guard.as_mut()?.remove(&key)
    }

    /// Visits every live `(key, &Target)` across all shards, locking one shard
    /// at a time. Callers must NOT acquire `UPLOADED`/`DESCRIPTIONS` or another
    /// shard inside `f`.
    pub(crate) fn for_each(&'static self, mut f: impl FnMut(usize, &Target)) {
        for shard in &self.shards {
            let guard = self.stat.lock(shard);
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
            let guard = self.stat.lock(shard);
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
            let mut guard = self.stat.lock(shard);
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
    use super::*;

    #[test]
    fn sharding_distributes_strided_addresses_across_all_64_shards() {
        let mut hit = [false; SHARDS];
        // 4 KiB and 64 KiB strided console addresses should hit every shard.
        for i in 0..512usize {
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
        // Holding k0's shard must allow try_lock on k1's shard.
        let _g0 = super::super::TARGETS.shard(k0);
        let idx1 = ShardedTargets::shard_idx(k1);
        let g1 = super::super::TARGETS.shards[idx1].try_lock();
        assert!(g1.is_some(), "disjoint shard must remain unlocked while another shard is held");
    }
}
