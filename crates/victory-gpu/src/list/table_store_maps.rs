//! The map shards of the root-table store ([`super`]): entries with more textures than a slot holds.
//!
//! Once a shard holds anything, a look-up that misses the slots has to ask it, and in a run all eight do (w245:
//! 8106 entries, 29k map hits against ~1.1M misses of the store), so every miss took a shard lock: 60 ns a miss
//! on one thread, 235 ns on five (`bench_table_store_lookup`). Each shard therefore counts its tables by bucket
//! ([`Shard::seen`], exact: written only under the shard's lock), and a miss whose bucket is empty takes no lock.
//! A look-up that runs beside an insert may not see the count yet: a miss, so a restamp, as before the insert.

use std::sync::atomic::{AtomicU16, AtomicU32, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::super::table_shared::Entry;

pub(super) const MAP_SHARDS: usize = 8;
/// Entries a map shard keeps before it starts over.
pub(super) const MAP_MOST: usize = 4096;
const BUCKETS_LOG2: u32 = 13;

pub(super) type Map = FxHashMap<u64, (Entry, u64)>;

pub(super) struct Shard {
    pub(super) map: Mutex<Option<Map>>,
    /// Entries in `map`, stored under its lock (for the counters).
    pub(super) len: AtomicU32,
    /// Hooked (`fill_gen != 0`) entries in `map`, stored under its lock so hooked
    /// `miss_new` probes skip cold `seen[bucket]` cache lines when zero.
    hooked_len: AtomicU32,
    /// Tables in `map` per bucket (at most [`MAP_MOST`], so it cannot wrap).
    seen: [AtomicU16; 1 << BUCKETS_LOG2],
}

pub(super) static SHARDS: [Shard; MAP_SHARDS] = [const {
    Shard {
        map: Mutex::new(None),
        len: AtomicU32::new(0),
        hooked_len: AtomicU32::new(0),
        seen: [const { AtomicU16::new(0) }; 1 << BUCKETS_LOG2],
    }
}; MAP_SHARDS];

pub(super) fn shard(table: u64) -> usize {
    ((table >> 5).wrapping_mul(0x9E37_79B1) >> 7) as usize % MAP_SHARDS
}

/// (Another multiplier than [`shard`]'s, so a shard's tables spread over all its buckets.)
fn bucket(table: u64) -> usize {
    ((table >> 5).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> (64 - BUCKETS_LOG2)) as usize
}

/// `None` = `table` is in no map (no lock taken); otherwise its shard, which may hold it.
#[inline]
pub(super) fn maybe(table: u64) -> Option<&'static Shard> {
    let s = &SHARDS[shard(table)];
    (s.seen[bucket(table)].load(Relaxed) != 0).then_some(s)
}

/// Like [`maybe`], but skips the cold `seen[bucket]` load when the shard holds no hooked (`fill_gen != 0`) entry.
#[inline]
pub(super) fn maybe_hooked(table: u64) -> Option<&'static Shard> {
    let s = &SHARDS[shard(table)];
    if s.hooked_len.load(Relaxed) == 0 {
        return None;
    }
    (s.seen[bucket(table)].load(Relaxed) != 0).then_some(s)
}

/// Adds `d` to `hooked_len`. The caller holds the shard's lock, the only writer.
fn hooked_delta(s: &Shard, d: i32) {
    let cur = s.hooked_len.load(Relaxed);
    s.hooked_len.store(cur.wrapping_add_signed(d), Relaxed);
}

/// Adds `d` to the count of `table`'s bucket. The caller holds the shard's lock, the only writer.
fn count(s: &Shard, table: u64, d: i16) {
    let c = &s.seen[bucket(table)];
    c.store(c.load(Relaxed).wrapping_add_signed(d), Relaxed);
}

fn forget_all(s: &Shard) {
    for c in &s.seen {
        c.store(0, Relaxed);
    }
}

/// Stores the entry, starting the shard over when it is full. Returns whether it did.
pub(super) fn insert(table: u64, value: (Entry, u64)) -> bool {
    let s = &SHARDS[shard(table)];
    let mut g = s.map.lock();
    let m = g.get_or_insert_with(Map::default);
    let full = m.len() >= MAP_MOST;
    if full {
        m.clear();
        forget_all(s);
        s.hooked_len.store(0, Relaxed);
    }
    let new_hooked = value.1 != 0;
    match m.insert(table, value) {
        None => {
            count(s, table, 1);
            if new_hooked {
                hooked_delta(s, 1);
            }
        }
        Some((_, old_fg)) => {
            let old_hooked = old_fg != 0;
            if new_hooked != old_hooked {
                hooked_delta(s, if new_hooked { 1 } else { -1 });
            }
        }
    }
    s.len.store(m.len() as u32, Relaxed);
    full
}

pub(super) fn remove(table: u64) {
    let Some(s) = maybe(table) else { return };
    let mut g = s.map.lock();
    let Some(m) = g.as_mut() else { return };
    if let Some((_, old_fg)) = m.remove(&table) {
        count(s, table, -1);
        if old_fg != 0 {
            hooked_delta(s, -1);
        }
        s.len.store(m.len() as u32, Relaxed);
    }
}

/// Empties every shard (tests).
#[cfg(test)]
pub(super) fn clear() {
    for s in &SHARDS {
        let mut g = s.map.lock();
        *g = None;
        forget_all(s);
        s.len.store(0, Relaxed);
        s.hooked_len.store(0, Relaxed);
    }
}
