//! 64-shard `DESCRIPTIONS` and `UPLOADED` tables: breaks the two global
//! SipHash `Mutex`es that contended across recording, `tex-make`, `tex-prep`,
//! `footprint`, and `residency` sweeps into cache-line-aligned `RwLock` shards
//! backed by `FxHashMap` / `FxHashSet`.
//!
//! Lock ordering stays strictly acyclic: lock one shard at a time and drop it
//! before acquiring another table (`TARGETS`, `MADE_FROM`, etc.). When a
//! caller needs both `UPLOADED` and `DESCRIPTIONS` for a key, always lock
//! `UPLOADED` first (or query them sequentially).

use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Release}};

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::counters::lockstat::LockStat;
use crate::resource::ResourceDesc;

pub(super) const SHARDS: usize = 64;

#[inline]
const fn shard_idx(key: usize) -> usize {
    ((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

#[repr(align(64))]
struct DescShard {
    map: RwLock<Option<FxHashMap<usize, ResourceDesc>>>,
    count: AtomicUsize,
}

/// Sharded `usize -> ResourceDesc` metadata table.
pub(super) struct ShardedDescs {
    shards: [DescShard; SHARDS],
    stat: LockStat,
}

impl ShardedDescs {
    pub(super) const fn new(name: &'static str) -> Self {
        Self {
            shards: [const {
                DescShard {
                    map: RwLock::new(None),
                    count: AtomicUsize::new(0),
                }
            }; SHARDS],
            stat: LockStat::new(name),
        }
    }

    #[inline]
    pub(super) fn get(&'static self, key: usize) -> Option<ResourceDesc> {
        let shard = &self.shards[shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return None;
        }
        self.stat.read(&shard.map).as_ref()?.get(&key).copied()
    }

    #[inline]
    pub(super) fn contains(&'static self, key: usize) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    pub(super) fn insert(&'static self, key: usize, desc: ResourceDesc) {
        let shard = &self.shards[shard_idx(key)];
        let mut guard = self.stat.write(&shard.map);
        let map = guard.get_or_insert_with(FxHashMap::default);
        map.insert(key, desc);
        shard.count.store(map.len(), Release);
    }

    #[inline]
    pub(super) fn remove(&'static self, key: usize) -> Option<ResourceDesc> {
        let shard = &self.shards[shard_idx(key)];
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

    pub(super) fn shrink(&'static self) {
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

#[repr(align(64))]
struct KeyShard {
    set: RwLock<Option<FxHashSet<usize>>>,
    count: AtomicUsize,
}

/// Sharded `usize` membership set for images populated from title memory.
pub(super) struct ShardedKeys {
    shards: [KeyShard; SHARDS],
    stat: LockStat,
}

impl ShardedKeys {
    pub(super) const fn new(name: &'static str) -> Self {
        Self {
            shards: [const {
                KeyShard {
                    set: RwLock::new(None),
                    count: AtomicUsize::new(0),
                }
            }; SHARDS],
            stat: LockStat::new(name),
        }
    }

    #[inline]
    pub(super) fn contains(&'static self, key: usize) -> bool {
        let shard = &self.shards[shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return false;
        }
        self.stat
            .read(&shard.set)
            .as_ref()
            .is_some_and(|s| s.contains(&key))
    }

    #[inline]
    pub(super) fn insert(&'static self, key: usize) {
        let shard = &self.shards[shard_idx(key)];
        let mut guard = self.stat.write(&shard.set);
        let set = guard.get_or_insert_with(FxHashSet::default);
        if set.insert(key) {
            shard.count.store(set.len(), Release);
        }
    }

    #[inline]
    pub(super) fn remove(&'static self, key: usize) -> bool {
        let shard = &self.shards[shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return false;
        }
        let mut guard = self.stat.write(&shard.set);
        let Some(set) = guard.as_mut() else {
            return false;
        };
        let removed = set.remove(&key);
        if removed {
            shard.count.store(set.len(), Release);
        }
        removed
    }

    /// Collects all keys across shards, locking one shard at a time.
    pub(super) fn snapshot(&'static self) -> Vec<usize> {
        let mut out = Vec::new();
        for shard in &self.shards {
            if shard.count.load(Acquire) == 0 {
                continue;
            }
            let guard = self.stat.read(&shard.set);
            if let Some(set) = guard.as_ref() {
                out.extend(set.iter().copied());
            }
        }
        out
    }

    pub(super) fn shrink(&'static self) {
        for shard in &self.shards {
            if shard.count.load(Acquire) == 0 {
                continue;
            }
            let mut guard = self.stat.write(&shard.set);
            if let Some(set) = guard.as_mut()
                && set.capacity() > set.len().saturating_mul(4).max(64)
            {
                set.shrink_to(set.len().saturating_mul(2).max(32));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_DESCS: ShardedDescs = ShardedDescs::new("test_descs");
    static TEST_KEYS: ShardedKeys = ShardedKeys::new("test_keys");

    #[test]
    fn shards_are_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<DescShard>(), 64);
        assert_eq!(std::mem::size_of::<DescShard>() % 64, 0);
        assert_eq!(std::mem::align_of::<KeyShard>(), 64);
        assert_eq!(std::mem::size_of::<KeyShard>() % 64, 0);
    }

    #[test]
    fn sharded_descs_and_keys_round_trip_concurrently() {
        let _serial = crate::test_serial::lock();
        let threads = 4usize;
        let per_thread = 256usize;
        let base = 0x7000_0000usize;
        std::thread::scope(|s| {
            for t in 0..threads {
                s.spawn(move || {
                    let desc = ResourceDesc::sampled(71, 64 + t as u64, 64);
                    for i in 0..per_thread {
                        let k = base + (t * per_thread + i) * 0x1000;
                        assert!(!TEST_KEYS.contains(k));
                        assert_eq!(TEST_DESCS.get(k), None);
                        TEST_KEYS.insert(k);
                        TEST_DESCS.insert(k, desc);
                        assert!(TEST_KEYS.contains(k));
                        assert_eq!(TEST_DESCS.get(k), Some(desc));
                    }
                });
            }
        });
        assert_eq!(TEST_KEYS.snapshot().len(), threads * per_thread);
        for t in 0..threads {
            for i in 0..per_thread {
                let k = base + (t * per_thread + i) * 0x1000;
                assert!(TEST_KEYS.remove(k));
                assert!(!TEST_KEYS.remove(k));
                assert!(TEST_DESCS.remove(k).is_some());
                assert!(TEST_DESCS.remove(k).is_none());
            }
        }
        assert!(TEST_KEYS.snapshot().is_empty());
    }
}
