//! Storage of the shared root-table cache ([`super::table_shared`]): a
//! 4-way set-associative array of seqlocked slots, so the hit path takes no
//! lock and writes no shared line while eliminating direct-mapped conflicts.
//!
//! A slot holds one table's entry with up to [`INLINE_TEX`] textures and its
//! `fill_gen`. Readers copy it between two reads of the slot's sequence word
//! and retry nothing: a torn or busy slot is a miss (a restamp, never a wrong
//! hit). Writers take an empty, matching, or oldest-frame slot in the 4-way set
//! by making the sequence odd with a compare-exchange.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::table_shared::{Entry, Tex};

/// 4-way set associativity over `2^19` total slots (131,072 sets).
const WAYS: usize = 4;
const DEFAULT_LOG2: u32 = 19;

fn log2_slots() -> u32 {
    static L: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var("VICTORY_TABLE_STORE_LOG2").ok().and_then(|v| v.trim().parse().ok()).map_or(DEFAULT_LOG2, |n: u32| n.clamp(8, 22)))
}

/// Slots replaced by another table, and map shards started over.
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
    fill_gen: AtomicU64,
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
            fill_gen: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            meaning_gen: AtomicU64::new(0),
            frame: AtomicU64::new(0),
            tex: [const { AtomicU64::new(0) }; INLINE_TEX * 2],
        }
    }

    fn write(&self, table: u64, e: &Entry, fill_gen: u64) {
        self.table.store(table, Relaxed);
        self.hash.store(e.hash, Relaxed);
        self.fill_gen.store(fill_gen, Relaxed);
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

fn set_index(table: u64) -> usize {
    let sets = slots().len() / WAYS;
    let mixed = (table >> 5) ^ (table >> 22);
    ((mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 38) as usize & (sets - 1)
}

static MAPS: [Mutex<Option<FxHashMap<u64, (Entry, u64)>>>; MAP_SHARDS] = [const { Mutex::new(None) }; MAP_SHARDS];
/// Entries living in the maps (a lookup that misses its slot asks the maps only when nonzero).
static IN_MAPS: AtomicU64 = AtomicU64::new(0);

fn map(table: u64) -> &'static Mutex<Option<FxHashMap<u64, (Entry, u64)>>> {
    &MAPS[((table >> 5).wrapping_mul(0x9E37_79B1) >> 7) as usize % MAP_SHARDS]
}

/// Where an entry was read from (to refresh or drop exactly that one).
#[derive(Clone, Copy)]
pub(super) enum Home {
    Slot(usize, u32),
    Map,
}

/// The entry and `fill_gen` of `table`, if stored and read whole.
pub(super) fn get_with_fill(table: u64) -> Option<(Entry, u64, Home)> {
    let base = set_index(table) * WAYS;
    let arr = slots();
    for way in 0..WAYS {
        let i = base + way;
        let s = &arr[i];
        let s1 = s.seq.load(Acquire);
        if s1 & 1 == 0 && s.table.load(Relaxed) == table {
            let fill_gen = s.fill_gen.load(Relaxed);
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
            if s.seq.load(Relaxed) == s1 {
                return Some((e, fill_gen, Home::Slot(i, s1)));
            }
        }
    }
    if IN_MAPS.load(Relaxed) != 0 {
        return map(table).lock().as_ref()?.get(&table).map(|(e, fg)| (e.clone(), *fg, Home::Map));
    }
    None
}

/// Compatibility helper without `fill_gen`.
#[cfg(test)]
pub(super) fn get(table: u64) -> Option<(Entry, Home)> {
    get_with_fill(table).map(|(e, _, home)| (e, home))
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
            if let Some((m, _)) = map(table).lock().as_mut().and_then(|m| m.get_mut(&table)) {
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

/// Stores `e` and `fill_gen` for `table` into the 4-way set (or map shard).
pub(super) fn put_with_fill(table: u64, e: Entry, fill_gen: u64) {
    let base = set_index(table) * WAYS;
    let arr = slots();
    if e.tex.len() > INLINE_TEX {
        // Clear any inline slot for this table before spilling into the map.
        for way in 0..WAYS {
            let s = &arr[base + way];
            if s.table.load(Relaxed) == table
                && let Some(k) = s.lock()
            {
                if s.table.load(Relaxed) == table {
                    s.table.store(0, Relaxed);
                }
                s.unlock(k);
            }
        }
        let mut g = map(table).lock();
        let m = g.get_or_insert_with(FxHashMap::default);
        if m.len() >= MAP_MOST {
            IN_MAPS.fetch_sub(m.len() as u64, Relaxed);
            MAP_CLEARED.fetch_add(1, Relaxed);
            m.clear();
        }
        if m.insert(table, (e, fill_gen)).is_none() {
            IN_MAPS.fetch_add(1, Relaxed);
        }
        return;
    }
    let mut victim: Option<(usize, u64)> = None;
    for way in 0..WAYS {
        let i = base + way;
        let s = &arr[i];
        if s.seq.load(Relaxed) & 1 != 0 {
            continue;
        }
        let was = s.table.load(Relaxed);
        let key = if was == table {
            0
        } else if was == 0 {
            1
        } else {
            s.frame.load(Relaxed).saturating_add(2)
        };
        if victim.is_none_or(|(_, best)| key < best) {
            victim = Some((i, key));
        }
    }
    if let Some((i, _)) = victim {
        let s = &arr[i];
        if let Some(k) = s.lock() {
            let was = s.table.load(Relaxed);
            if was != 0 && was != table {
                EVICTED.fetch_add(1, Relaxed);
            }
            s.write(table, &e, fill_gen);
            s.unlock(k);
        }
    }
}

#[cfg(test)]
pub(super) fn put(table: u64, e: Entry) {
    put_with_fill(table, e, 0);
}

/// Empties the store (tests).
#[cfg(test)]
pub(super) fn clear() {
    for s in slots() {
        if let Some(k) = s.lock() {
            s.table.store(0, Relaxed);
            s.fill_gen.store(0, Relaxed);
            s.unlock(k);
        }
    }
    for m in &MAPS {
        *m.lock() = None;
    }
    IN_MAPS.store(0, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::super::table_shared::{counts_for_tests as counts, ensure, Entry, Tex};
    use super::*;
    use crate::descriptor::View;

    struct Tables {
        mem: Vec<[u32; 8]>,
        slots: usize,
    }

    impl Tables {
        fn new(n: usize, slots: usize) -> Self {
            let stride = slots + 2;
            let t = Tables { mem: vec![[0u32; 8]; n * stride + 2], slots };
            for k in 0..n {
                for i in 0..slots {
                    crate::descriptor::test_record(t.slot(k, i), View::Constant(0x100 * (i as u64 + 1), 0x40 + i as u32));
                }
                t.word(k, slots + 1)[0] = 0x3f80_0000;
            }
            t
        }
        fn table(&self, k: usize) -> u64 {
            ((self.mem.as_ptr() as u64 + 31) & !31) + (k * (self.slots + 2) * 32) as u64
        }
        fn slot(&self, k: usize, i: usize) -> u64 {
            self.table(k) + i as u64 * 32
        }
        fn word(&self, k: usize, i: usize) -> &mut [u32; 8] {
            unsafe { &mut *(self.slot(k, i) as *mut [u32; 8]) }
        }
    }

    fn delta(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]]
    }

    #[test]
    fn store_invalidates_precisely_and_survives_threads() {
        let _serial = crate::test_serial::lock();
        clear();
        let t = Tables::new(64, 6);
        for k in 0..64 {
            ensure(t.table(k));
        }
        t.word(3, 2)[3] = 0;
        let c = counts();
        for k in 0..64 {
            ensure(t.table(k));
        }
        assert_eq!(delta(c, counts()), [63, 0, 1, 0]);
        assert_ne!(t.word(3, 2)[3], 0, "restamped");
        super::super::table_cache::bump_range(t.table(9), t.table(9) + 64);
        let c = counts();
        ensure(t.table(3));
        assert_eq!(delta(c, counts()), [1, 0, 0, 0]);
        super::super::table_cache::bump_generation();
        let c = counts();
        for k in 0..64 {
            ensure(t.table(k));
        }
        assert_eq!(delta(c, counts()), [0, 0, 0, 64]);
        let c = counts();
        std::thread::scope(|s| {
            for _ in 0..5 {
                s.spawn(|| {
                    for _ in 0..50 {
                        for k in 0..64 {
                            ensure(t.table(k));
                        }
                    }
                });
            }
        });
        assert_eq!(delta(c, counts())[0], 5 * 50 * 64);
    }

    #[test]
    fn store_big_entries_and_stale_homes() {
        let _serial = crate::test_serial::lock();
        clear();
        let big = |n: usize| Entry {
            hash: 7,
            len: 3,
            max: 9,
            meaning_gen: 5,
            frame: 2,
            tex: (0..n).map(|i| Tex { key: 0x1000 * (i + 1), epoch: i as u32, volatile: i % 2 == 0 }).collect(),
        };
        for n in [0usize, 3, INLINE_TEX, INLINE_TEX + 5] {
            put_with_fill(0x7000_0000, big(n), 42);
            let (e, fg, home) = get_with_fill(0x7000_0000).expect("stored");
            assert_eq!((e.hash, e.len, e.max, e.meaning_gen, e.frame, e.tex.len(), fg), (7, 3, 9, 5, 2, n, 42));
            let mut f = e.clone();
            f.frame = 9;
            refresh(0x7000_0000, home, &f);
            let (e, _, home) = get_with_fill(0x7000_0000).unwrap();
            assert_eq!(e.frame, 9);
            remove(0x7000_0000, home);
            assert!(get_with_fill(0x7000_0000).is_none());
        }
        put(0x7100_0000, big(1));
        let (_, old) = get(0x7100_0000).unwrap();
        put(0x7100_0000, big(2));
        remove(0x7100_0000, old);
        assert_eq!(get(0x7100_0000).unwrap().0.tex.len(), 2);
    }

    #[test]
    fn four_way_sets_absorb_collisions_and_evict_oldest_fifth() {
        let _serial = crate::test_serial::lock();
        clear();
        let entry = |frame| Entry { hash: 1, len: 4, max: 8, meaning_gen: 0, frame, tex: Default::default() };
        let tables: Vec<u64> = (0..8500u64).map(|k| 0x7f00_0000_0000 + k * 0x340 + 0x20).collect();
        for &t in &tables {
            put(t, entry(1));
        }
        let kept = tables.iter().filter(|&&t| get(t).is_some()).count();
        assert!(kept >= 8450, "4-way kept {kept} of {}", tables.len());
        clear();
        let target_set = set_index(0x7f10_0000_0000);
        let colliding: Vec<u64> = (0u64..).map(|k| 0x7f10_0000_0000 + k * 0x20).filter(|&t| set_index(t) == target_set).take(5).collect();
        let before = EVICTED.load(Relaxed);
        for (idx, &t) in colliding[..4].iter().enumerate() {
            put(t, entry(10 + idx as u64));
        }
        assert_eq!(EVICTED.load(Relaxed), before, "4 colliding entries fit in one 4-way set without eviction");
        assert!(colliding[..4].iter().all(|&t| get(t).is_some()));
        // 5th colliding key evicts the oldest-frame entry (colliding[0] with frame=10).
        put(colliding[4], entry(20));
        assert_eq!(EVICTED.load(Relaxed), before + 1);
        assert!(get(colliding[0]).is_none());
        assert!(colliding[1..].iter().all(|&t| get(t).is_some()));
    }
}
