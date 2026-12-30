//! Per-thread level for the root tables the Blood level (`table_shared_blood`) cannot take (default on;
//! `VICTORY_TABLE_SHARED_WIDE=0` = the shared store every time): those the title's fill hook does not tell of, and those with
//! more than four textures.
//!
//! These are the tables that really are bound again and again. Of the 731k `table_shared.hit` of w239-vis, 611k were tables
//! without a fill generation, for which the Blood level (checked against that generation) was never even asked, and 111k had more
//! textures than its entry holds. 9k were left for it, hence its handful of hits against millions of look-ups (nearly all the
//! others are ring-buffer tables, filled once and bound once). 693k of the hits came from the store's overflow maps: a map lock, a
//! copy of the entry with its textures (on the heap over 16), then how far the table is readable, its bytes' hash and every
//! texture's retire count.
//!
//! A hit here makes every check the shared store's hit makes (`table_shared::check`, `check_fast`), on an entry of this thread, no
//! lock and no copy:
//! - a table with a fill generation: that and its write generation. Any other:
//!   - the bytes, by the same Blood AVX2 hash (`hash_avx2_lite`);
//!   - how far the table is readable: only asked again when one of the generations behind that answer moved;
//! - the meaning log;
//! - the textures' retire counts: only read again when any texture was retired since;
//! - once a frame, whether a texture is CPU-rewritten or dirty, and the residency touch. The first thread to do it for a table
//!   leaves a word for the others ([`CHECKED`]), as the shared entry's frame does.
//!
//! Only a table the shared store answered is put here, so a table bound once leaves no trace.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Entry, Tex};
use crate::sharded::Sharded;

/// Sets of 16 entries (1,024 total per thread; 64 B `tags_lo` cache line per set).
/// 4x capacity and 8x associativity over the original 128x2 layout cuts conflict evictions
/// to `table_store::maps` (77k-100k `map_hit`s per run).
const SETS: usize = 64;
const WAYS: usize = 16;

static HITS: Sharded = Sharded::new();
static STALE: Sharded = Sharded::new();
static PUTS: Sharded = Sharded::new();

/// Per table (hashed): the mix of the table, its bytes and the frame its textures were last looked at and touched in.
static CHECKED: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];

#[cfg(test)]
thread_local! {
    pub(super) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_TABLE_SHARED_WIDE").is_none_or(|v| v != "0"));
    *ON
}

type Gens = (u64, u64, u64, u64);

struct Wide {
    /// `0` = the fill hook knows nothing of the table: its bytes are hashed.
    fill_gen: u64,
    hash: u64,
    len: u16,
    max: u16,
    volatile: bool,
    meaning_gen: u64,
    /// `KEYS_GEN` before the textures' retire counts were last found unchanged; `u64::MAX` = not looked at here yet.
    keys_gen: u64,
    /// The generations `max` was read under.
    readable: Option<Gens>,
    frame: u64,
    tex: Vec<Tex>,
}

struct Level {
    /// Split bijective 64-bit tags (`rot = table.rotate_right(5)`), apart from the entries:
    /// `tags_lo[set..set+16]` fits in a single 64-byte cache line for AVX2 `vmovmskps` probing.
    tags_lo: [u32; SETS * WAYS],
    tags_hi: [u32; SETS * WAYS],
    /// Round-robin eviction cursor per set (zero swaps on hit).
    next_victim: [u8; SETS],
    entries: Vec<Wide>,
}

thread_local! {
    static LEVEL: RefCell<Option<Box<Level>>> = const { RefCell::new(None) };
}

#[inline]
fn mix(table: u64) -> u64 {
    (table >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn set_of(table: u64) -> usize {
    (mix(table) >> 58) as usize * WAYS
}

#[inline]
fn find_slot(level: &Level, set: usize, table: u64) -> Option<usize> {
    if victory_blood::table_store_v2::enabled() {
        return victory_blood::table_store_v2::wide16_find(&level.tags_lo, &level.tags_hi, set, table);
    }
    if table == 0 {
        return None;
    }
    let (lo, hi) = victory_blood::table_store_v2::split_tag(table);
    (set..set + WAYS).find(|&i| level.tags_lo[i] == lo && level.tags_hi[i] == hi)
}

#[inline]
fn pick_put_slot(level: &mut Level, set: usize, table: u64) -> usize {
    let set_idx = set / WAYS;
    let rr = u32::from(level.next_victim[set_idx]);
    if victory_blood::table_store_v2::enabled()
        && let Some(slot) = victory_blood::table_store_v2::wide16_put_slot(
            &level.tags_lo,
            &level.tags_hi,
            set,
            table,
            rr,
        )
    {
        return match slot {
            victory_blood::table_store_v2::WideSlot::Existing(i)
            | victory_blood::table_store_v2::WideSlot::Empty(i) => i,
            victory_blood::table_store_v2::WideSlot::Evict(i) => {
                level.next_victim[set_idx] = level.next_victim[set_idx].wrapping_add(1) & (WAYS as u8 - 1);
                i
            }
        };
    }
    let (lo, hi) = victory_blood::table_store_v2::split_tag(table);
    if let Some(i) = (set..set + WAYS).find(|&i| level.tags_lo[i] == lo && level.tags_hi[i] == hi) {
        return i;
    }
    if let Some(i) = (set..set + WAYS).find(|&i| level.tags_lo[i] == 0 && level.tags_hi[i] == 0) {
        return i;
    }
    let i = set + (rr as usize & (WAYS - 1));
    level.next_victim[set_idx] = level.next_victim[set_idx].wrapping_add(1) & (WAYS as u8 - 1);
    i
}

/// Outcome of probing the per-thread wide cache.
pub(super) enum WideProbe {
    Hit,
    Absent,
    /// Tag matched, entry invalidated; carries `(len, hash)` when `content_hash` already ran.
    Stale { known_hash: Option<(u16, u64)> },
}

/// Whether `table` still holds the stamp this thread remembers.
#[inline]
pub(super) fn try_hit(table: u64, frame: u64) -> bool {
    matches!(try_hit_probe(table, None, None, frame), WideProbe::Hit)
}

/// Like [`try_hit`], reusing an already-fetched `table_fill::fill_gen_at(table)` when `known_fg`
/// is `Some(fg)` so filled-table hits skip a second `table_fill` shard lookup.
#[inline]
pub(super) fn try_hit_with_fill(table: u64, known_fg: Option<Option<u64>>, frame: u64) -> bool {
    matches!(try_hit_probe(table, known_fg, None, frame), WideProbe::Hit)
}

/// Probes `wide`, reusing `known_fg` and `known_hash` (from `coalesce_v6`) and returning any
/// computed `(len, hash)` on a stale miss so downstream `table_shared::check` never re-hashes.
#[inline]
pub(super) fn try_hit_probe(
    table: u64,
    known_fg: Option<Option<u64>>,
    known_hash: Option<(u16, u64)>,
    frame: u64,
) -> WideProbe {
    if !enabled() {
        return WideProbe::Absent;
    }
    let v6 = super::coalesce_v6::enabled();
    let res = LEVEL.with(|level| {
        let mut level = level.borrow_mut();
        let Some(level) = level.as_deref_mut() else {
            return Err(None);
        };
        let set = set_of(table);
        let Some(at) = find_slot(level, set, table) else {
            return Err(None);
        };
        let (ok, out_hash) = holds(&mut level.entries[at], table, known_fg, known_hash, frame);
        if ok {
            HITS.add(1);
            let put_v6 = (v6 && !level.entries[at].volatile).then(|| {
                let e = &level.entries[at];
                super::coalesce_v6::TablePut {
                    table,
                    fill_gen: e.fill_gen,
                    hash: e.hash,
                    len: e.len,
                    max: e.max,
                    readable: e.readable,
                    meaning_gen: e.meaning_gen,
                    keys_gen: e.keys_gen,
                    frame: e.frame,
                    has_volatile: false,
                }
            });
            return Ok(put_v6);
        }
        STALE.add(1);
        level.tags_lo[at] = 0;
        level.tags_hi[at] = 0;
        Err(Some(out_hash))
    });
    match res {
        Ok(put_v6) => {
            // Insert outside the `LEVEL` borrow to keep TLS borrows disjoint and shallow.
            if let Some(p) = put_v6 {
                super::coalesce_v6::table_put_any(p);
            }
            WideProbe::Hit
        }
        Err(None) => WideProbe::Absent,
        Err(Some(out_hash)) => WideProbe::Stale { known_hash: out_hash },
    }
}

fn holds(
    e: &mut Wide,
    table: u64,
    known_fg: Option<Option<u64>>,
    known_hash: Option<(u16, u64)>,
    frame: u64,
) -> (bool, Option<(u16, u64)>) {
    let (same, out_hash) = if e.fill_gen != 0 {
        let cur = match known_fg {
            Some(fg) => super::current_fill_gen_with(fg, table, u64::from(e.len)),
            None => super::current_fill_gen(table, u64::from(e.len)),
        };
        (cur == e.fill_gen, None)
    } else {
        same_bytes(e, table, known_hash)
    };
    if !same {
        return (false, out_hash);
    }
    (unmoved(e, table, frame), out_hash)
}

fn same_bytes(e: &mut Wide, table: u64, known_hash: Option<(u16, u64)>) -> (bool, Option<(u16, u64)>) {
    let gens = crate::list::indirect_stats::readable_gens_quiescent();
    if gens.is_none() || gens != e.readable {
        if crate::list::table_cache::max_slots_at(table) != Some(u64::from(e.max)) {
            return (false, None);
        }
        e.readable = gens.filter(|_| crate::list::indirect_stats::readable_gens_quiescent() == gens);
    }
    let h = match known_hash {
        Some((len, h)) if len == e.len => h,
        _ => super::content_hash(table, u64::from(e.len)),
    };
    (h == e.hash, Some((e.len, h)))
}

/// What neither the bytes nor the fill generation show (`table_shared::validate`).
fn unmoved(e: &mut Wide, table: u64, frame: u64) -> bool {
    // Both generations are read before what they stand for, so an event in between is looked for again next time.
    let meaning_gen = crate::list::table_cache::meaning_generation();
    if meaning_gen != e.meaning_gen && !crate::list::table_cache::meaning_untouched(table, u64::from(e.len) * 32, e.meaning_gen) {
        return false;
    }
    let keys_gen = super::keys_generation();
    if keys_gen != e.keys_gen {
        let valid = if victory_blood::table_store_v2::enabled() || crate::list::table_stamp_v2::v5::enabled() {
            crate::list::table_shared_ops::epochs_valid(&e.tex)
        } else {
            !e.tex.iter().any(|t| super::key_epoch(t.key) != t.epoch)
        };
        if !valid {
            return false;
        }
    }
    if e.frame != frame {
        // (Never vouched for by another thread: a CPU-rewritten image is stamped again every frame.)
        if e.volatile {
            return false;
        }
        let checked = &CHECKED[(mix(table) >> 40) as usize % CHECKED.len()];
        let word = (mix(table) ^ e.hash ^ e.fill_gen).rotate_left(23).wrapping_add(frame).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        if checked.load(Ordering::Acquire) != word {
            if e.tex.iter().any(|t| crate::target::is_dirty(t.key)) {
                return false;
            }
            for t in &e.tex {
                super::coalesce_v6::touch_coalesced(t.key, t.epoch, frame);
            }
            checked.store(word, Ordering::Release);
        }
        e.frame = frame;
    }
    e.meaning_gen = meaning_gen;
    e.keys_gen = keys_gen;
    true
}

/// Keeps `e`, which the shared store just answered `table` with (its checks passed in `e.frame`).
pub(super) fn put(table: u64, e: &Entry, fill_gen: u64) {
    // `hash == 0`: an entry whose bytes were not hashed.
    if !enabled() || (fill_gen == 0 && e.hash == 0) || e.len == 0 {
        return;
    }
    LEVEL.with(|level| {
        let mut level = level.borrow_mut();
        let level = level.get_or_insert_with(|| {
            let blank = || Wide {
                fill_gen: 0, hash: 0, len: 0, max: 0, volatile: false, meaning_gen: 0, keys_gen: 0, readable: None, frame: 0,
                tex: Vec::new(),
            };
            Box::new(Level {
                tags_lo: [0; SETS * WAYS],
                tags_hi: [0; SETS * WAYS],
                next_victim: [0; SETS],
                entries: std::iter::repeat_with(blank).take(SETS * WAYS).collect(),
            })
        });
        let set = set_of(table);
        let at = pick_put_slot(level, set, table);
        let (lo, hi) = victory_blood::table_store_v2::split_tag(table);
        level.tags_lo[at] = lo;
        level.tags_hi[at] = hi;
        let w = &mut level.entries[at];
        (w.fill_gen, w.hash, w.len, w.max, w.meaning_gen, w.frame) = (fill_gen, e.hash, e.len, e.max, e.meaning_gen, e.frame);
        w.volatile = e.tex.iter().any(|t| t.volatile);
        // Neither was read before the store's checks: the first hit makes them itself.
        (w.keys_gen, w.readable) = (u64::MAX, None);
        w.tex.clear();
        w.tex.extend_from_slice(&e.tex);
    });
    PUTS.add(1);
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("hit", &HITS), ("stale", &STALE), ("put", &PUTS)] {
        out.push((format!("table_shared.wide_{name}"), v.get()));
    }
}

#[cfg(test)]
pub(super) fn counts() -> (u64, u64, u64) {
    (HITS.get(), STALE.get(), PUTS.get())
}

#[cfg(test)]
pub(super) fn clear_here() {
    LEVEL.with(|l| *l.borrow_mut() = None);
}

#[cfg(all(test, target_os = "linux"))]
#[path = "table_shared_wide_tests.rs"]
mod tests;
