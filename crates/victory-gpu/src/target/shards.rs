//! 64-shard `TARGETS` table: breaks the single global `TARGETS` mutex
//! (`188,696` waits = `29.08 s` across recording & texture worker threads) into
//! 64 cache-line-aligned `RwLock` shards backed by `FxHashMap`, keyed by
//! `(key * phi) >> 58`.
//!
//! A second set of shards maps an image's raw handle back to the keys holding
//! it ([`ImageIndex`]), so `key_of_image` does not scan the table. It is changed
//! under the key shard's write lock (lock order: key shard, then image shard;
//! a lookup takes the image shard alone).
//!
//! Each multi-key or full-table caller locks one shard at a time and drops it
//! before touching any other table (`UPLOADED`, `DESCRIPTIONS`, or another
//! shard), preserving deadlock-free lock ordering.

use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Release}};

#[cfg(test)]
use parking_lot::RwLockWriteGuard;
use parking_lot::{RwLock, RwLockReadGuard};
use rustc_hash::FxHashMap;

use crate::counters::lockstat::LockStat;

use super::Target;

pub(crate) const SHARDS: usize = 256;

type ShardMap<V> = Option<FxHashMap<usize, V>>;

/// What the table needs of a value: the raw handle of the image it holds. The
/// same image may be held under several keys.
pub(crate) trait HasImage {
    fn image_raw(&self) -> u64;
}

impl HasImage for Target {
    #[inline]
    fn image_raw(&self) -> u64 {
        victory_vulkan::stream::handles::image_raw(self.image.handle())
    }
}

/// The keys holding one image. `rest` allocates only for a shared image.
struct Keys {
    first: usize,
    rest: Option<Box<Vec<usize>>>,
}

#[repr(align(64))]
struct ImageShard(RwLock<Option<FxHashMap<u64, Keys>>>);

/// Image raw handle -> the keys whose value holds it.
struct ImageIndex {
    shards: [ImageShard; SHARDS],
}

impl ImageIndex {
    const fn new() -> Self {
        Self { shards: [const { ImageShard(RwLock::new(None)) }; SHARDS] }
    }

    fn add(&self, raw: u64, key: usize) {
        let mut guard = self.shards[shard_of(raw)].0.write();
        match guard.get_or_insert_with(FxHashMap::default).entry(raw) {
            Entry::Vacant(slot) => {
                slot.insert(Keys { first: key, rest: None });
            }
            Entry::Occupied(mut slot) => slot.get_mut().rest.get_or_insert_with(Default::default).push(key),
        }
    }

    fn drop_key(&self, raw: u64, key: usize) {
        let mut guard = self.shards[shard_of(raw)].0.write();
        let Some(map) = guard.as_mut() else { return };
        let Entry::Occupied(mut slot) = map.entry(raw) else { return };
        let keys = slot.get_mut();
        if keys.first != key {
            if let Some(rest) = keys.rest.as_mut() {
                rest.retain(|&other| other != key);
                if rest.is_empty() {
                    keys.rest = None;
                }
            }
        } else if let Some(next) = keys.rest.as_deref_mut().and_then(Vec::pop) {
            keys.first = next;
            if keys.rest.as_deref().is_some_and(Vec::is_empty) {
                keys.rest = None;
            }
        } else {
            slot.remove();
        }
    }

    /// The key of lowest `(shard, key)` holding `raw`: a table scan visits the
    /// shards in that order, and a shared image has no other order to keep.
    fn get(&self, raw: u64) -> Option<usize> {
        let guard = self.shards[shard_of(raw)].0.read();
        let keys = guard.as_ref()?.get(&raw)?;
        std::iter::once(keys.first)
            .chain(keys.rest.iter().flat_map(|v| v.iter().copied()))
            .min_by_key(|&key| (shard_of(key as u64), key))
    }

    fn shrink(&self) {
        for shard in &self.shards {
            if let Some(map) = shard.0.write().as_mut()
                && map.capacity() > map.len().saturating_mul(4).max(64)
            {
                map.shrink_to(map.len().saturating_mul(2).max(32));
            }
        }
    }
}

#[inline]
const fn shard_of(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize
}

#[repr(align(64))]
struct Shard<V> {
    map: RwLock<ShardMap<V>>,
    count: AtomicUsize,
}

pub(crate) struct ShardedTargets<V = Target> {
    shards: [Shard<V>; SHARDS],
    images: ImageIndex,
    stat: LockStat,
}

impl<V: HasImage + 'static> ShardedTargets<V> {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            shards: [const { Shard { map: RwLock::new(None), count: AtomicUsize::new(0) } }; SHARDS],
            images: ImageIndex::new(),
            stat: LockStat::new(name),
        }
    }

    /// The key holding the image `raw`, without touching the key shards.
    pub(crate) fn key_of_image(&self, raw: u64) -> Option<usize> {
        self.images.get(raw)
    }

    #[inline]
    pub(crate) const fn shard_idx(key: usize) -> usize {
        shard_of(key as u64)
    }

    #[inline]
    pub(crate) fn read_shard(&'static self, key: usize) -> RwLockReadGuard<'static, ShardMap<V>> {
        self.stat.read(&self.shards[Self::shard_idx(key)].map)
    }

    /// Tests hold a shard with this. Nothing else may: a change made through
    /// the guard would miss the image index.
    #[cfg(test)]
    pub(crate) fn write_shard(&'static self, key: usize) -> RwLockWriteGuard<'static, ShardMap<V>> {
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
    pub(crate) fn with_ref<R>(&'static self, key: usize, f: impl FnOnce(&V) -> R) -> Option<R> {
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
        f: impl FnOnce(&mut V) -> R,
    ) -> Option<R> {
        let shard = &self.shards[Self::shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return None;
        }
        let mut guard = self.stat.write(&shard.map);
        let target = guard.as_mut()?.get_mut(&key)?;
        let before = target.image_raw();
        let out = f(target);
        let after = target.image_raw();
        if after != before {
            self.images.drop_key(before, key);
            self.images.add(after, key);
        }
        Some(out)
    }

    /// Inserts `candidate` at `key` unless already present; never replaces.
    /// Returns `Some(candidate)` if it lost the race.
    pub(crate) fn insert_first(&'static self, key: usize, candidate: V) -> Option<V> {
        let shard = &self.shards[Self::shard_idx(key)];
        let mut guard = self.stat.write(&shard.map);
        let map = guard.get_or_insert_with(FxHashMap::default);
        let raw = candidate.image_raw();
        let lost = super::keep::keep_first(map, key, candidate);
        if lost.is_none() {
            self.images.add(raw, key);
            shard.count.store(map.len(), Release);
        }
        lost
    }

    pub(crate) fn remove(&'static self, key: usize) -> Option<V> {
        let shard = &self.shards[Self::shard_idx(key)];
        if shard.count.load(Acquire) == 0 {
            return None;
        }
        let mut guard = self.stat.write(&shard.map);
        let map = guard.as_mut()?;
        let removed = map.remove(&key);
        if let Some(value) = &removed {
            self.images.drop_key(value.image_raw(), key);
            shard.count.store(map.len(), Release);
        }
        removed
    }

    /// Visits every live `(key, &Target)` across all shards, locking one shard
    /// at a time. Callers must NOT acquire `UPLOADED`/`DESCRIPTIONS` or another
    /// shard inside `f`.
    pub(crate) fn for_each(&'static self, mut f: impl FnMut(usize, &V)) {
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

    pub(crate) fn shrink(&'static self) {
        self.images.shrink();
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
        assert_eq!(std::mem::align_of::<Shard<Target>>(), 64);
        assert_eq!(std::mem::size_of::<Shard<Target>>() % 64, 0);
    }

    #[test]
    fn sharding_distributes_strided_addresses_across_all_256_shards() {
        let mut hit = [false; SHARDS];
        // 4 KiB and 64 KiB strided console addresses should hit every shard.
        for i in 0..1024usize {
            let addr = 0x2000_0000_0000usize + i * 0x1_0000;
            hit[<ShardedTargets>::shard_idx(addr)] = true;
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
            .find(|&k| <ShardedTargets>::shard_idx(k) != <ShardedTargets>::shard_idx(k0))
            .unwrap();
        // Holding k0's shard exclusively must allow try_write on k1's shard.
        let _g0 = super::super::TARGETS.write_shard(k0);
        let idx1 = <ShardedTargets>::shard_idx(k1);
        let g1 = super::super::TARGETS.shards[idx1].map.try_write();
        assert!(g1.is_some(), "disjoint shard must remain unlocked while another shard is held");
    }

    #[test]
    fn concurrent_readers_share_same_shard_and_exclude_writers() {
        let key = 0x3000_0000usize;
        let idx = <ShardedTargets>::shard_idx(key);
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
                        let idx = <ShardedTargets>::shard_idx(key);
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

#[cfg(test)]
mod image_index_tests {
    use super::*;

    struct Fake(u64);

    impl HasImage for Fake {
        fn image_raw(&self) -> u64 {
            self.0
        }
    }

    #[test]
    fn insert_replace_and_remove_keep_the_index_exact() {
        static T: ShardedTargets<Fake> = ShardedTargets::new("test_images");
        assert!(T.insert_first(1, Fake(0x10)).is_none());
        assert_eq!(T.key_of_image(0x10), Some(1));
        // A lost race indexes nothing.
        assert!(T.insert_first(1, Fake(0x20)).is_some());
        assert_eq!((T.key_of_image(0x10), T.key_of_image(0x20)), (Some(1), None));
        // A new image under the same key drops the old handle.
        T.with_mut(1, |v| v.0 = 0x30).unwrap();
        assert_eq!((T.key_of_image(0x10), T.key_of_image(0x30)), (None, Some(1)));
        assert!(T.remove(1).is_some());
        assert_eq!(T.key_of_image(0x30), None);
        // Removed and inserted again (retire, then remake).
        assert!(T.insert_first(1, Fake(0x40)).is_none());
        T.shrink();
        assert_eq!(T.key_of_image(0x40), Some(1));
    }

    #[test]
    fn a_shared_image_stays_found_until_its_last_key_goes() {
        static T: ShardedTargets<Fake> = ShardedTargets::new("test_shared");
        let keys = [0x1000usize, 0x2000, 0x3000, 0x4000];
        for &key in &keys {
            T.insert_first(key, Fake(0x99));
        }
        let mut live = keys.to_vec();
        live.sort_by_key(|&k| (shard_of(k as u64), k));
        // The answer is what a scan in shard order would meet first; removing it
        // hands over to the next holder.
        for &key in &live {
            assert_eq!(T.key_of_image(0x99), Some(key));
            T.remove(key);
        }
        assert_eq!(T.key_of_image(0x99), None);
        assert!(T.images.shards.iter().all(|s| s.0.read().as_ref().is_none_or(|m| m.is_empty())));
    }

    /// Prints the cost of one lookup by scan and by index at 36,000 entries:
    /// `cargo nextest run -p victory-gpu scan_against_index --release --no-capture`.
    #[test]
    fn scan_against_index_at_36k_entries() {
        static T: ShardedTargets<Fake> = ShardedTargets::new("test_bench");
        const N: usize = 36_000;
        for i in 0..N {
            T.insert_first(0x2000_0000 + i * 0x1000, Fake(0x7000_0000 + i as u64 * 0x40));
        }
        let wanted: Vec<u64> = (0..200).map(|i| 0x7000_0000 + (i * 179 % N) as u64 * 0x40).collect();
        let scan = std::time::Instant::now();
        let by_scan: Vec<usize> = wanted
            .iter()
            .map(|&raw| {
                let mut found = None;
                T.for_each(|key, v| {
                    if found.is_none() && v.0 == raw {
                        found = Some(key);
                    }
                });
                found.unwrap()
            })
            .collect();
        let scan = scan.elapsed();
        let index = std::time::Instant::now();
        let by_index: Vec<usize> = wanted.iter().map(|&raw| T.key_of_image(raw).unwrap()).collect();
        let index = index.elapsed();
        assert_eq!(by_scan, by_index);
        println!("36k entries, per lookup: scan {:?}, index {:?}", scan / 200, index / 200);
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;

    /// Down from 624 B (inline depth twins) -> 272 B (boxed depth twins) -> 112 B (boxed `ExtraViews`).
    #[test]
    fn a_target_is_compact_and_keys_are_16_bytes() {
        assert_eq!(size_of::<Target>(), 112);
        assert_eq!(size_of::<Keys>(), 16);
        let vs_old_272 = 47_978 * (272 - size_of::<Target>());
        assert_eq!(vs_old_272, 7_676_480, "bytes saved vs 272 B Target across 47,978 live images (full slots alone)");
        let vs_old_624 = 48_314 * (624 - size_of::<Target>());
        assert_eq!(vs_old_624, 24_736_768, "total bytes saved vs original 624 B Target");
    }
}
