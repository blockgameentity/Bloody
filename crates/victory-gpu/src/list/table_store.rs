//! Storage of the shared root-table cache ([`super::table_shared`]): a
//! direct-mapped array of seqlocked slots, so the hit path takes no lock and
//! writes no shared line (the five Subrender job threads read the same tables).
//!
//! A slot holds one table's entry with up to [`INLINE_TEX`] textures. Readers
//! copy it between two reads of the slot's sequence word and retry nothing: a
//! torn or busy slot is a miss (a restamp, never a wrong hit). Writers take
//! the slot by making the sequence odd with a compare-exchange and give it up
//! if it is taken. An entry with more textures goes to a sharded mutex map
//! (rare, and the old structure). A slot is replaced by a table that maps onto
//! it: the cost of a collision is one restamp.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::table_shared::{Entry, Tex};

/// Default slots, log2 (192 B each): 2^17 = 25 MiB. b17: 8.5k root tables published per frame against 2^14
/// slots (direct-mapped, so ~40% of tables lost their entry to another table before the next frame) and
/// `table_shared.miss_new` 716k of 1.03M asks; `VICTORY_TABLE_STORE_LOG2=14` = the old size.
const DEFAULT_LOG2: u32 = 17;

fn log2_slots() -> u32 {
    static L: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var("VICTORY_TABLE_STORE_LOG2").ok().and_then(|v| v.trim().parse().ok()).map_or(DEFAULT_LOG2, |n: u32| n.clamp(8, 22)))
}

/// Slots replaced by another table (a collision of the direct-mapped array), and map shards started over.
static EVICTED: AtomicU64 = AtomicU64::new(0);
static MAP_CLEARED: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("table_store.slots".to_owned(), 1u64 << log2_slots()));
    out.push(("table_store.evicted".to_owned(), EVICTED.load(Relaxed)));
    out.push(("table_store.map_cleared".to_owned(), MAP_CLEARED.load(Relaxed)));
}
/// Textures a slot holds.
pub(super) const INLINE_TEX: usize = 8;
const MAP_SHARDS: usize = 8;
/// Entries a map shard keeps before it starts over.
const MAP_MOST: usize = 4096;

#[repr(align(64))]
struct Slot {
    seq: AtomicU32,
    table: AtomicU64,
    hash: AtomicU64,
    /// `len | max << 16 | n_tex << 32`.
    meta: AtomicU64,
    meaning_gen: AtomicU64,
    frame: AtomicU64,
    /// Per texture: key, then `epoch | volatile << 32`.
    tex: [AtomicU64; INLINE_TEX * 2],
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            seq: AtomicU32::new(0),
            table: AtomicU64::new(0),
            hash: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            meaning_gen: AtomicU64::new(0),
            frame: AtomicU64::new(0),
            tex: [const { AtomicU64::new(0) }; INLINE_TEX * 2],
        }
    }

    fn write(&self, table: u64, e: &Entry) {
        self.table.store(table, Relaxed);
        self.hash.store(e.hash, Relaxed);
        self.meta.store(u64::from(e.len) | u64::from(e.max) << 16 | (e.tex.len() as u64) << 32, Relaxed);
        self.meaning_gen.store(e.meaning_gen, Relaxed);
        self.frame.store(e.frame, Relaxed);
        for (i, t) in e.tex.iter().enumerate() {
            self.tex[2 * i].store(t.key as u64, Relaxed);
            self.tex[2 * i + 1].store(u64::from(t.epoch) | u64::from(t.volatile) << 32, Relaxed);
        }
    }

    /// Takes the slot if nobody holds it; returns the sequence to release with.
    fn lock(&self) -> Option<u32> {
        let s = self.seq.load(Relaxed);
        (s & 1 == 0 && self.seq.compare_exchange(s, s.wrapping_add(1), Acquire, Relaxed).is_ok()).then_some(s)
    }

    fn unlock(&self, s: u32) {
        self.seq.store(s.wrapping_add(2), Release);
    }
}

static SLOT_ARRAY: std::sync::OnceLock<Box<[Slot]>> = std::sync::OnceLock::new();

fn slots() -> &'static [Slot] {
    SLOT_ARRAY.get_or_init(|| (0..1usize << log2_slots()).map(|_| Slot::new()).collect())
}

fn index(table: u64) -> usize {
    (((table >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 40) as usize & ((1usize << log2_slots()) - 1)
}

static MAPS: [Mutex<Option<FxHashMap<u64, Entry>>>; MAP_SHARDS] = [const { Mutex::new(None) }; MAP_SHARDS];
/// Entries living in the maps (a lookup that misses its slot asks the maps only when nonzero).
static IN_MAPS: AtomicU64 = AtomicU64::new(0);

fn map(table: u64) -> &'static Mutex<Option<FxHashMap<u64, Entry>>> {
    &MAPS[((table >> 5).wrapping_mul(0x9E37_79B1) >> 7) as usize % MAP_SHARDS]
}

/// Where an entry was read from (to refresh or drop exactly that one).
#[derive(Clone, Copy)]
pub(super) enum Home {
    Slot(usize, u32),
    Map,
}

/// The entry of `table`, if one is stored and was read whole.
pub(super) fn get(table: u64) -> Option<(Entry, Home)> {
    let i = index(table);
    let s = &slots()[i];
    let s1 = s.seq.load(Acquire);
    if s1 & 1 == 0 && s.table.load(Relaxed) == table {
        let meta = s.meta.load(Relaxed);
        let n = ((meta >> 32) as usize).min(INLINE_TEX);
        let mut e = Entry {
            hash: s.hash.load(Relaxed),
            len: meta as u16,
            max: (meta >> 16) as u16,
            meaning_gen: s.meaning_gen.load(Relaxed),
            frame: s.frame.load(Relaxed),
            tex: Default::default(),
        };
        for k in 0..n {
            let v = s.tex[2 * k + 1].load(Relaxed);
            e.tex.push(Tex { key: s.tex[2 * k].load(Relaxed) as usize, epoch: v as u32, volatile: v >> 32 != 0 });
        }
        std::sync::atomic::fence(Acquire);
        return (s.seq.load(Relaxed) == s1).then_some((e, Home::Slot(i, s1)));
    }
    if IN_MAPS.load(Relaxed) != 0 {
        return map(table).lock().as_ref()?.get(&table).map(|e| (e.clone(), Home::Map));
    }
    None
}

/// Stores the (already checked) `frame` and `meaning_gen` of an entry read
/// from `home`; skipped when the slot moved on or is busy.
pub(super) fn refresh(table: u64, home: Home, e: &Entry) {
    match home {
        Home::Slot(i, s1) => {
            let s = &slots()[i];
            if s.seq.compare_exchange(s1, s1.wrapping_add(1), Acquire, Relaxed).is_ok() {
                s.meaning_gen.store(e.meaning_gen, Relaxed);
                s.frame.store(e.frame, Relaxed);
                s.unlock(s1);
            }
        }
        Home::Map => {
            if let Some(m) = map(table).lock().as_mut().and_then(|m| m.get_mut(&table)) {
                m.meaning_gen = e.meaning_gen;
                m.frame = e.frame;
            }
        }
    }
}

/// Drops the entry read from `home`.
pub(super) fn remove(table: u64, home: Home) {
    match home {
        Home::Slot(i, s1) => {
            let s = &slots()[i];
            if s.seq.compare_exchange(s1, s1.wrapping_add(1), Acquire, Relaxed).is_ok() {
                s.table.store(0, Relaxed);
                s.unlock(s1);
            }
        }
        Home::Map => {
            if let Some(m) = map(table).lock().as_mut() {
                if m.remove(&table).is_some() {
                    IN_MAPS.fetch_sub(1, Relaxed);
                }
            }
        }
    }
}

/// Stores `e` for `table` (replacing what is there).
pub(super) fn put(table: u64, e: Entry) {
    if e.tex.len() > INLINE_TEX {
        let mut g = map(table).lock();
        let m = g.get_or_insert_with(FxHashMap::default);
        if m.len() >= MAP_MOST {
            IN_MAPS.fetch_sub(m.len() as u64, Relaxed);
            MAP_CLEARED.fetch_add(1, Relaxed);
            m.clear();
        }
        if m.insert(table, e).is_none() {
            IN_MAPS.fetch_add(1, Relaxed);
        }
        return;
    }
    let s = &slots()[index(table)];
    if let Some(k) = s.lock() {
        let was = s.table.load(Relaxed);
        if was != 0 && was != table {
            EVICTED.fetch_add(1, Relaxed);
        }
        s.write(table, &e);
        s.unlock(k);
    }
}

/// Empties the store (tests).
#[cfg(test)]
pub(super) fn clear() {
    for s in slots() {
        if let Some(k) = s.lock() {
            s.table.store(0, Relaxed);
            s.unlock(k);
        }
    }
    for m in &MAPS {
        *m.lock() = None;
    }
    IN_MAPS.store(0, Relaxed);
}

#[cfg(test)]
#[path = "table_store_tests.rs"]
mod tests;
