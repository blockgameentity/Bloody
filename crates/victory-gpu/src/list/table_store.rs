//! Storage of the shared root-table cache ([`super::table_shared`]): a
//! 4-way set-associative array of seqlocked slots, so the hit path takes no
//! lock and writes no shared line while eliminating direct-mapped conflicts.
//!
//! A slot holds one table's entry with up to [`INLINE_TEX`] textures and its
//! `fill_gen`. Readers copy it between two reads of the slot's sequence word
//! and retry nothing: a torn or busy slot is a miss (a restamp, never a wrong
//! hit). Writers take an empty, matching, or oldest-frame slot in the 4-way set
//! by making the sequence odd with a compare-exchange.

use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::*, fence};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::table_shared::{Entry, Tex};

/// 4-way set associativity over `2^19` total slots (131,072 sets).
const WAYS: usize = 4;
const DEFAULT_LOG2: u32 = 19;

#[inline]
fn log2_slots() -> u32 {
    static L: AtomicU32 = AtomicU32::new(0);
    let v = L.load(Relaxed);
    if v != 0 {
        return v;
    }
    init_log2_slots(&L)
}

#[cold]
fn init_log2_slots(slot: &AtomicU32) -> u32 {
    let v = std::env::var("VICTORY_TABLE_STORE_LOG2")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .map_or(DEFAULT_LOG2, |n: u32| n.clamp(8, 22));
    slot.store(v, Relaxed);
    v
}

/// Slots replaced by another table, and map shards started over.
static EVICTED: AtomicU64 = AtomicU64::new(0);
static MAP_CLEARED: AtomicU64 = AtomicU64::new(0);
/// Lookups answered by a map shard (a clone of the entry, a heap copy when it spilled).
static MAP_HITS: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("table_store.slots".to_owned(), 1u64 << log2_slots()));
    out.push(("table_store.evicted".to_owned(), EVICTED.load(Relaxed)));
    out.push(("table_store.map_cleared".to_owned(), MAP_CLEARED.load(Relaxed)));
    out.push(("table_store.map_hit".to_owned(), MAP_HITS.load(Relaxed)));
    out.push(("table_store.in_maps".to_owned(), SHARD_LEN.iter().map(|n| u64::from(n.load(Relaxed))).sum()));
    if ghost().is_some() {
        out.push(("table_store.ghost_set".to_owned(), GHOST_SET.load(Relaxed)));
        out.push(("table_store.ghost_hit".to_owned(), GHOST_HIT.load(Relaxed)));
    }
}

/// `VICTORY_TABLE_STORE_GHOST=1` (diagnostic, off): remembers, in a 4 MiB Bloom bit set, every table whose slot
/// another table took, and counts the misses that ask for one of them again (`ghost_hit`, over `ghost_set` evictions).
/// A `ghost_hit` near zero says the evicted entries were dead (the address space moved on: more slots would buy
/// nothing); near `ghost_set` says capacity or the replacement choice costs a restamp each. One false yes per
/// ~100 misses is the filter's own noise.
const GHOST_BITS_LOG2: u32 = 25;
static GHOST_SET: AtomicU64 = AtomicU64::new(0);
static GHOST_HIT: AtomicU64 = AtomicU64::new(0);

struct Ghost(Box<[AtomicU64]>);

impl Ghost {
    fn new() -> Ghost {
        Ghost((0..1usize << (GHOST_BITS_LOG2 - 6)).map(|_| AtomicU64::new(0)).collect())
    }

    fn pos(table: u64) -> (usize, u64) {
        let bit = ((table >> 5).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) >> (64 - GHOST_BITS_LOG2)) as usize;
        (bit >> 6, 1u64 << (bit & 63))
    }

    fn insert(&self, table: u64) {
        let (w, m) = Ghost::pos(table);
        self.0[w].fetch_or(m, Relaxed);
    }

    /// Whether `table` was inserted and not taken since; takes it.
    fn take(&self, table: u64) -> bool {
        let (w, m) = Ghost::pos(table);
        self.0[w].load(Relaxed) & m != 0 && self.0[w].fetch_and(!m, Relaxed) & m != 0
    }
}

static GHOST_STATE: AtomicU8 = AtomicU8::new(0);
static GHOST_DATA: std::sync::OnceLock<Ghost> = std::sync::OnceLock::new();

#[inline]
fn ghost() -> Option<&'static Ghost> {
    match GHOST_STATE.load(Acquire) {
        1 => None,
        2 => GHOST_DATA.get(),
        _ => init_ghost(),
    }
}

#[cold]
fn init_ghost() -> Option<&'static Ghost> {
    if std::env::var("VICTORY_TABLE_STORE_GHOST").is_ok_and(|v| v.trim() == "1") {
        let g = GHOST_DATA.get_or_init(Ghost::new);
        GHOST_STATE.store(2, Release);
        Some(g)
    } else {
        GHOST_STATE.store(1, Release);
        None
    }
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
    /// The empty slot. Every field is zero and [`zeroed_slots`] relies on it: a field that starts non-zero must
    /// be given its value there too (the `zeroed_slots_are_empty_slots` test reads every field).
    #[cfg(test)]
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

    /// Takes the slot if its sequence is still the even `s` (what a reader saw).
    fn try_lock_at(&self, s: u32) -> bool {
        let taken = self.seq.compare_exchange(s, s.wrapping_add(1), Acquire, Relaxed).is_ok();
        if taken {
            // The field stores that follow must not become visible before the odd sequence does: an Acquire
            // compare-exchange alone lets them pass it on a weakly ordered host (free on x86).
            fence(Release);
        }
        taken
    }

    /// Takes the slot if nobody holds it; returns the sequence to release with.
    fn lock(&self) -> Option<u32> {
        let s = self.seq.load(Relaxed);
        (s & 1 == 0 && self.try_lock_at(s)).then_some(s)
    }

    fn unlock(&self, s: u32) {
        self.seq.store(s.wrapping_add(2), Release);
    }
}

static SLOT_ARRAY: std::sync::OnceLock<Box<[Slot]>> = std::sync::OnceLock::new();
static SLOT_PTR: AtomicPtr<Slot> = AtomicPtr::new(std::ptr::null_mut());
static SLOT_LEN: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn slots() -> &'static [Slot] {
    let p = SLOT_PTR.load(Acquire);
    if !p.is_null() {
        let len = SLOT_LEN.load(Relaxed);
        // SAFETY: `SLOT_ARRAY` lives forever and is initialized before `SLOT_PTR` is released.
        return unsafe { std::slice::from_raw_parts(p, len) };
    }
    init_slots()
}

#[cold]
fn init_slots() -> &'static [Slot] {
    let arr = SLOT_ARRAY.get_or_init(|| zeroed_slots(1usize << log2_slots()));
    SLOT_LEN.store(arr.len(), Relaxed);
    SLOT_PTR.store(arr.as_ptr().cast_mut(), Release);
    arr
}

/// `n` empty slots from the allocator's zeroed pages. Building them one by one wrote all 96 MiB at the first
/// `ensure` while every other title thread waited on this `OnceLock`; zeroed pages cost nothing until a slot is used.
fn zeroed_slots(n: usize) -> Box<[Slot]> {
    let layout = std::alloc::Layout::array::<Slot>(n).expect("slot array layout");
    // SAFETY: `n >= 1` so the layout is not zero-sized; the block comes from the global allocator with the layout
    // `Box<[Slot]>` frees it with; all-zero bytes are a valid `Slot` (atomic integers that start at 0, tested).
    unsafe {
        let p = std::alloc::alloc_zeroed(layout).cast::<Slot>();
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n))
    }
}

fn set_index(table: u64) -> usize {
    let sets = slots().len() / WAYS;
    let mixed = (table >> 5) ^ (table >> 22);
    ((mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 38) as usize & (sets - 1)
}

static MAPS: [Mutex<Option<FxHashMap<u64, (Entry, u64)>>>; MAP_SHARDS] = [const { Mutex::new(None) }; MAP_SHARDS];
/// Entries living in each map shard, stored under the shard's lock (a lookup that misses its slots takes the lock
/// of its own shard only when that shard is not empty).
static SHARD_LEN: [AtomicU32; MAP_SHARDS] = [const { AtomicU32::new(0) }; MAP_SHARDS];

fn shard(table: u64) -> usize {
    ((table >> 5).wrapping_mul(0x9E37_79B1) >> 7) as usize % MAP_SHARDS
}

fn map(table: u64) -> &'static Mutex<Option<FxHashMap<u64, (Entry, u64)>>> {
    &MAPS[shard(table)]
}

fn publish_len(table: u64, m: &FxHashMap<u64, (Entry, u64)>) {
    SHARD_LEN[shard(table)].store(m.len() as u32, Relaxed);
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
            fence(Acquire);
            if s.seq.load(Relaxed) == s1 {
                return Some((e, fill_gen, Home::Slot(i, s1)));
            }
        }
    }
    if SHARD_LEN[shard(table)].load(Relaxed) != 0 {
        let found = map(table).lock().as_ref().and_then(|m| m.get(&table)).map(|(e, fg)| {
            let mut tex = super::table_shared::take_tex_buf(e.tex.len());
            tex.extend_from_slice(&e.tex);
            (
                Entry {
                    hash: e.hash,
                    len: e.len,
                    max: e.max,
                    meaning_gen: e.meaning_gen,
                    frame: e.frame,
                    tex,
                },
                *fg,
                Home::Map,
            )
        });
        if found.is_some() {
            MAP_HITS.fetch_add(1, Relaxed);
            return found;
        }
    }
    if let Some(g) = ghost()
        && g.take(table)
    {
        GHOST_HIT.fetch_add(1, Relaxed);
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
            if s.try_lock_at(s1) {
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
            if s.try_lock_at(s1) {
                s.table.store(0, Relaxed);
                s.unlock(s1);
            }
        }
        Home::Map => {
            if let Some(m) = map(table).lock().as_mut()
                && m.remove(&table).is_some()
            {
                publish_len(table, m);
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
            MAP_CLEARED.fetch_add(1, Relaxed);
            m.clear();
        }
        m.insert(table, (e, fill_gen));
        publish_len(table, m);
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
                if let Some(g) = ghost() {
                    g.insert(was);
                    GHOST_SET.fetch_add(1, Relaxed);
                }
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
    for (m, n) in MAPS.iter().zip(&SHARD_LEN) {
        *m.lock() = None;
        n.store(0, Relaxed);
    }
    super::table_shared_blood::on_clear();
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

#[cfg(test)]
#[path = "table_store_tests.rs"]
mod store_tests;
