//! Storage of the shared root-table cache ([`super::table_shared`]): a
//! 4-way set-associative array of seqlocked slots, so the hit path takes no
//! lock and writes no shared line while eliminating direct-mapped conflicts.
//!
//! A slot holds one table's entry with up to [`INLINE_TEX`] textures and its
//! `fill_gen`. Readers copy it between two reads of the slot's sequence word
//! and retry nothing: a torn or busy slot is a miss (a restamp, never a wrong
//! hit). Writers take an empty, matching, or oldest-frame slot in the 4-way set
//! by making the sequence odd with a compare-exchange.

use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering::*, fence};


use super::table_shared::{Entry, Tex};

#[path = "table_store_maps.rs"]
mod maps;
#[cfg(test)]
use maps::{MAP_MOST, SHARDS, shard};
#[path = "table_store_tags.rs"]
mod tags;
#[path = "table_store_recent.rs"]
pub(super) mod recent;

/// `VICTORY_TABLE_STORE_AHEAD=1` (runtime, off by default; turns the tag probe on too): a look-up that misses asks
/// for the way the put after its stamp will take, and that put finds the oldest way in way 0's line ([`Slot::ages`]).
/// Without it an evicting put reads the first lines of all four ways, cold unless the look-up just read them.
///
/// Neither changes a stamped byte: the prefetch is a hint, and which entry a put replaces only decides whether a
/// later look-up is a hit (checked as before) or a miss (stamped again).
#[inline]
fn ahead() -> bool {
    #[cfg(test)]
    if let Some(on) = tags_tests::TEST_AHEAD.with(std::cell::Cell::get) {
        return on;
    }
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        0 => init_ahead(&STATE),
        s => s == 2,
    }
}

#[cold]
fn init_ahead(state: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_TABLE_STORE_AHEAD").is_ok_and(|v| v.trim() == "1");
    state.store(1 + u8::from(on), Relaxed);
    on
}

#[inline]
fn tagged() -> bool {
    ahead() || tags::enabled()
}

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
static EVICTED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static MAP_CLEARED: crate::sharded::Sharded = crate::sharded::Sharded::new();
/// Lookups answered by a map shard (a clone of the entry, a heap copy when it spilled).
static MAP_HITS: crate::sharded::Sharded = crate::sharded::Sharded::new();

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("table_store.slots".to_owned(), 1u64 << log2_slots()));
    out.push(("table_store.tags".to_owned(), u64::from(tagged())));
    out.push(("table_store.ahead".to_owned(), u64::from(ahead())));
    out.push(("table_store.evicted".to_owned(), EVICTED.get()));
    out.push(("table_store.map_cleared".to_owned(), MAP_CLEARED.get()));
    out.push(("table_store.map_hit".to_owned(), MAP_HITS.get()));
    out.push(("table_store.in_maps".to_owned(), maps::SHARDS.iter().map(|m| u64::from(m.len.load(Relaxed))).sum()));
    recent::fields(out);
    if ghost().is_some() {
        out.push(("table_store.ghost_set".to_owned(), GHOST_SET.get()));
        out.push(("table_store.ghost_hit".to_owned(), GHOST_HIT.get()));
    }
}

/// `VICTORY_TABLE_STORE_GHOST=1` (diagnostic, off): remembers, in a 4 MiB Bloom bit set, every table whose slot
/// another table took, and counts the misses that ask for one of them again (`ghost_hit`, over `ghost_set` evictions).
/// A `ghost_hit` near zero says the evicted entries were dead (the address space moved on: more slots would buy
/// nothing); near `ghost_set` says capacity or the replacement choice costs a restamp each. One false yes per
/// ~100 misses is the filter's own noise.
const GHOST_BITS_LOG2: u32 = 25;
static GHOST_SET: crate::sharded::Sharded = crate::sharded::Sharded::new();
static GHOST_HIT: crate::sharded::Sharded = crate::sharded::Sharded::new();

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

/// The first line holds everything but the textures.
#[repr(C, align(64))]
struct Slot {
    seq: AtomicU32,
    /// Way 0 only: a tag for each way of the set ([`tags`]).
    tags: [AtomicU16; WAYS],
    /// Way 0 only: the low byte of each way's `frame`, stored with it by the holder of that way's sequence.
    ages: [AtomicU8; WAYS],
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

const _: () = assert!(std::mem::size_of::<Slot>() == 192 && std::mem::offset_of!(Slot, tex) == 64);

impl Slot {
    /// The empty slot. Every field is zero and [`zeroed_slots`] relies on it: a field that starts non-zero must
    /// be given its value there too (the `zeroed_slots_are_empty_slots` test reads every field).
    #[cfg(test)]
    const fn new() -> Slot {
        Slot {
            seq: AtomicU32::new(0),
            tags: [const { AtomicU16::new(tags::EMPTY) }; WAYS],
            ages: [const { AtomicU8::new(0) }; WAYS],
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
    #[cfg(test)]
    if let n @ 1.. = tags_tests::TEST_SETS.with(std::cell::Cell::get) {
        return &all_slots()[..n * WAYS];
    }
    all_slots()
}

#[inline]
fn all_slots() -> &'static [Slot] {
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

#[cfg(test)]
fn set_index(table: u64) -> usize {
    set_in(slots(), table)
}

#[inline]
fn set_in(arr: &[Slot], table: u64) -> usize {
    let sets = arr.len() / WAYS;
    let mixed = (table >> 5) ^ (table >> 22);
    ((mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 38) as usize & (sets - 1)
}

/// The tag of slot `i`; stored only while slot `i` is locked.
#[inline]
fn tag_at(arr: &[Slot], i: usize) -> &AtomicU16 {
    &arr[i & !(WAYS - 1)].tags[i & (WAYS - 1)]
}

/// The low byte of slot `i`'s frame; stored only while slot `i` is locked.
#[inline]
fn age_at(arr: &[Slot], i: usize) -> &AtomicU8 {
    &arr[i & !(WAYS - 1)].ages[i & (WAYS - 1)]
}

/// Frames a way may be newer than the put that looks at it (a stamp that waited) and still count as new.
const NEWER: u8 = 16;

/// The way of the oldest frame, from way 0's line alone: the choice of [`victim`] in a full set while the ways'
/// frames lie within `frame - 239..=frame + 16`. Past that an old way can pass for a new one and be kept longer.
#[inline]
fn oldest_way(arr: &[Slot], base: usize, frame: u64) -> usize {
    let now = (frame as u8).wrapping_add(NEWER);
    let mut oldest = (base, 0);
    for i in base..base + WAYS {
        let age = now.wrapping_sub(age_at(arr, i).load(Relaxed));
        if age > oldest.1 {
            oldest = (i, age);
        }
    }
    oldest.0
}

/// Asks for the way a put of a table that is not in the set will take: an empty one, else the oldest.
#[inline]
fn pull_victim(arr: &[Slot], table: u64, frame: u64) {
    let base = set_in(arr, table) * WAYS;
    let empty = (base..base + WAYS).find(|&i| tag_at(arr, i).load(Relaxed) == tags::EMPTY);
    crate::list::prefetch_line(&arr[empty.unwrap_or_else(|| oldest_way(arr, base, frame))]);
}

/// Where an entry was read from (to refresh or drop exactly that one).
#[derive(Clone, Copy)]
pub(super) enum Home {
    Slot(usize, u32),
    /// In the array of filled tables ([`recent`]).
    Recent(usize, u32),
    Map,
}

/// What a look-up found.
pub(super) enum Found {
    Entry(Entry, u64, Home),
    /// The table's entry is of an earlier fill, so of no use: a content miss.
    Refilled,
    Absent,
}

/// Whether tables the fill hook tells of live in [`recent`]. Not with the two switches that compare a refilled table
/// with its old entry, which is gone there.
#[inline]
pub(super) fn recent_on() -> bool {
    recent::enabled() && !super::table_slots::enabled() && !super::table_shared::refill_enabled()
}

/// The entry of `table`, whose fill record says `fill` (`None` = the hook knows nothing of it) in frame `frame`.
#[inline]
pub(super) fn find(table: u64, fill: Option<u64>, frame: u64) -> Found {
    if let Some(fill) = fill
        && recent_on()
    {
        let miss = match recent::array().get(table, fill, frame) {
            recent::Got::Entry(e, fill_gen, i, s1) => return Found::Entry(e, fill_gen, Home::Recent(i, s1)),
            recent::Got::Refilled => Found::Refilled,
            recent::Got::Absent => Found::Absent,
        };
        return get_in_maps(table).map_or(miss, |(e, fg, home)| Found::Entry(e, fg, home));
    }
    get_with_fill_big(table).map_or(Found::Absent, |(e, fg, home)| Found::Entry(e, fg, home))
}

/// The entry of `table` in the slots of `arr`; `tagged` looks only at ways whose tag matches.
#[inline]
fn get_slot(arr: &[Slot], table: u64, tagged: bool) -> Option<(Entry, u64, Home)> {
    let base = set_in(arr, table) * WAYS;
    let tag = tags::of(table);
    for i in base..base + WAYS {
        if tagged && tag_at(arr, i).load(Relaxed) != tag {
            continue;
        }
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
    None
}

/// The entry and `fill_gen` of `table`, wherever a look-up now would find it (tests).
#[cfg(test)]
pub(super) fn get_with_fill(table: u64) -> Option<(Entry, u64, Home)> {
    match find(table, super::table_fill::fill_gen_at(table), crate::frame::current()) {
        Found::Entry(e, fg, home) => Some((e, fg, home)),
        _ => None,
    }
}

/// The entry of `table` in the map shards.
#[inline]
fn get_in_maps(table: u64) -> Option<(Entry, u64, Home)> {
    if let Some(shard) = maps::maybe(table) {
        let found = shard.map.lock().as_ref().and_then(|m| m.get(&table)).map(|(e, fg)| {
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
            MAP_HITS.add(1);
            return found;
        }
    }
    None
}

/// The entry and `fill_gen` of `table` in the big array or the maps, if read whole.
fn get_with_fill_big(table: u64) -> Option<(Entry, u64, Home)> {
    if let found @ Some(_) = get_slot(slots(), table, tagged()) {
        return found;
    }
    if let found @ Some(_) = get_in_maps(table) {
        return found;
    }
    if let Some(g) = ghost()
        && g.take(table)
    {
        GHOST_HIT.add(1);
    }
    if ahead() {
        pull_victim(slots(), table, crate::frame::current());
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
        Home::Slot(i, s1) => refresh_slot(slots(), i, s1, e, ahead()),
        Home::Recent(i, s1) => recent::array().refresh(i, s1, e),
        Home::Map => {
            if let Some(shard) = maps::maybe(table)
                && let Some((m, _)) = shard.map.lock().as_mut().and_then(|m| m.get_mut(&table))
            {
                m.meaning_gen = e.meaning_gen;
                m.frame = e.frame;
            }
        }
    }
}

fn refresh_slot(arr: &[Slot], i: usize, s1: u32, e: &Entry, aged: bool) {
    let s = &arr[i];
    if s.try_lock_at(s1) {
        s.meaning_gen.store(e.meaning_gen, Relaxed);
        s.frame.store(e.frame, Relaxed);
        if aged {
            age_at(arr, i).store(e.frame as u8, Relaxed);
        }
        s.unlock(s1);
    }
}

/// Drops the entry read from `home`.
pub(super) fn remove(table: u64, home: Home) {
    match home {
        Home::Slot(i, s1) => remove_slot(slots(), i, s1, tagged()),
        Home::Recent(i, s1) => recent::array().remove(i, s1),
        Home::Map => maps::remove(table),
    }
}

fn remove_slot(arr: &[Slot], i: usize, s1: u32, tagged: bool) {
    let s = &arr[i];
    if s.try_lock_at(s1) {
        s.table.store(0, Relaxed);
        if tagged {
            tag_at(arr, i).store(tags::EMPTY, Relaxed);
        }
        s.unlock(s1);
    }
}

/// Stores `e` and `fill_gen` for `table` into the 4-way set (or map shard).
pub(super) fn put_with_fill(table: u64, e: Entry, fill_gen: u64) {
    if fill_gen != 0 && recent_on() && recent::array().put(table, &e, fill_gen) {
        return;
    }
    if e.tex.len() > INLINE_TEX {
        // Clear any inline slot for this table before spilling into the map.
        forget_slots(slots(), table, tagged());
        if maps::insert(table, (e, fill_gen)) {
            MAP_CLEARED.add(1);
        }
        return;
    }
    put_slot_aged(slots(), table, &e, fill_gen, tagged(), ahead());
}

fn forget_slots(arr: &[Slot], table: u64, tagged: bool) {
    let base = set_in(arr, table) * WAYS;
    for i in base..base + WAYS {
        if tagged && tag_at(arr, i).load(Relaxed) != tags::of(table) {
            continue;
        }
        let s = &arr[i];
        if s.table.load(Relaxed) == table
            && let Some(k) = s.lock()
        {
            if s.table.load(Relaxed) == table {
                s.table.store(0, Relaxed);
                if tagged {
                    tag_at(arr, i).store(tags::EMPTY, Relaxed);
                }
            }
            s.unlock(k);
        }
    }
}

/// What [`victim`] answers when the set holds `table` or has an empty way, reading only the ways the tags name;
/// `None` = the frames must be compared.
fn tagged_victim(arr: &[Slot], base: usize, table: u64) -> Option<usize> {
    let tag = tags::of(table);
    let mut empty = None;
    for i in base..base + WAYS {
        let t = tag_at(arr, i).load(Relaxed);
        let s = &arr[i];
        if t == tag {
            if s.seq.load(Relaxed) & 1 == 0 && s.table.load(Relaxed) == table {
                return Some(i);
            }
        } else if t == tags::EMPTY && empty.is_none() && s.seq.load(Relaxed) & 1 == 0 {
            empty = Some(i);
        }
    }
    empty
}

/// The way of the set that holds `table`, else an empty one, else the one of the oldest frame.
fn victim(arr: &[Slot], base: usize, table: u64) -> Option<usize> {
    let mut victim: Option<(usize, u64)> = None;
    for i in base..base + WAYS {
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
    victim.map(|(i, _)| i)
}

/// `aged` (with `tagged` only): a full set gives up its [`oldest_way`]; a busy one falls back to [`victim`].
#[inline]
fn put_slot_aged(arr: &[Slot], table: u64, e: &Entry, fill_gen: u64, tagged: bool, aged: bool) {
    let base = set_in(arr, table) * WAYS;
    let mut chosen = if tagged { tagged_victim(arr, base, table) } else { None };
    if aged && chosen.is_none() {
        chosen = Some(oldest_way(arr, base, e.frame)).filter(|&i| arr[i].seq.load(Relaxed) & 1 == 0);
    }
    let Some(i) = chosen.or_else(|| victim(arr, base, table)) else { return };
    let s = &arr[i];
    if let Some(k) = s.lock() {
        let was = s.table.load(Relaxed);
        if was != 0 && was != table {
            EVICTED.add(1);
            if let Some(g) = ghost() {
                g.insert(was);
                GHOST_SET.add(1);
            }
        }
        s.write(table, e, fill_gen);
        if tagged {
            tag_at(arr, i).store(tags::of(table), Relaxed);
            age_at(arr, i).store(e.frame as u8, Relaxed);
        }
        s.unlock(k);
    }
}

#[cfg(test)]
pub(super) fn put(table: u64, e: Entry) {
    put_with_fill(table, e, 0);
}

/// Empties the store (tests).
#[cfg(test)]
pub(super) fn clear() {
    let arr = slots();
    for (i, s) in arr.iter().enumerate() {
        if let Some(k) = s.lock() {
            s.table.store(0, Relaxed);
            tag_at(arr, i).store(tags::EMPTY, Relaxed);
            s.fill_gen.store(0, Relaxed);
            s.unlock(k);
        }
    }
    maps::clear();
    recent::array().clear();
    super::table_shared_blood::on_clear();
}

#[cfg(test)]
#[path = "table_store_ensure_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "table_store_tests.rs"]
mod store_tests;
#[cfg(test)]
#[path = "table_store_tags_tests.rs"]
mod tags_tests;
#[cfg(test)]
pub(in crate::list) use tags_tests::{test_evicted, test_mode};
