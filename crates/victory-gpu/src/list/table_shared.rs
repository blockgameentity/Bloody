//! One root-table stamp cache for every command list, checked by content
//! (`VICTORY_TABLE_SHARED=1`, off by default).
//!
//! The per-list cache ([`super::table_cache::TableStampCache`]) misses almost
//! always on a world frame: `dl1` counted 247k hits against 676k `miss_new`,
//! and one title thread (`guest-32`) made 37M of the run's 39M `stamp_slot`
//! calls (1.3 us each, mostly off-CPU) through `Set*RootDescriptorTable`. A list
//! starts empty, a barrier or copy empties it, and every image retire (~400 a
//! second while the title streams) logs a whole-address-space bump that makes
//! every cached table stale.
//!
//! Here an entry is keyed by the table's address and holds the XXH3 of the
//! bytes the stamp decided on (every slot up to the one the scan stopped at,
//! stamped words included), so any write to them -- a create, a copy, the
//! title's own memcpy of descriptors, a worker storing an owed texture slot --
//! is a miss without anyone announcing it. What the bytes do not show is
//! checked apart:
//! - an import retired or moved, a heap released: the meaning log
//!   ([`super::table_cache::meaning_untouched`], low rate, no descriptor writes);
//! - a texture's image retired: each texture key the stamp used is remembered
//!   with its retire count ([`bump_key`], 64k buckets: a collision only costs a
//!   restamp);
//! - once a frame an entry is looked at more closely, as a stamp would: its
//!   textures are touched (residency LRU), and one with a CPU-rewritten or
//!   dirty texture is stamped again.
//!
//! Counters: `table_shared.*` in `counters-*.json`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

const SHARDS: usize = 32;
/// Tables a shard keeps before it starts over (64k tables over all shards).
const PER_SHARD: usize = 2048;
const KEY_BUCKETS: usize = 1 << 16;

/// Whether the shared cache replaces the per-list one.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ON.with(Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TABLE_SHARED").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: Cell<bool> = const { Cell::new(false) };
}

/// Retire count per texture-key bucket.
static KEY_EPOCH: [AtomicU32; KEY_BUCKETS] = [const { AtomicU32::new(0) }; KEY_BUCKETS];
/// One step per retire of any key: a stamp that saw one is not cached.
static KEYS_GEN: AtomicU64 = AtomicU64::new(0);

fn bucket(key: usize) -> usize {
    (((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & (KEY_BUCKETS - 1)
}

/// The image of texture `key` was retired: tables stamped with it go stale.
pub(crate) fn bump_key(key: usize) {
    KEY_EPOCH[bucket(key)].fetch_add(1, Ordering::AcqRel);
    KEYS_GEN.fetch_add(1, Ordering::AcqRel);
}

/// The retire count of texture `key`'s bucket (the stamp memo keeps it beside
/// a texture slot it remembers).
#[inline]
pub(super) fn key_epoch(key: usize) -> u32 {
    KEY_EPOCH[bucket(key)].load(Ordering::Acquire)
}

/// One step per retire of any texture key (read before a stamp looks one up).
#[inline]
pub(super) fn keys_generation() -> u64 {
    KEYS_GEN.load(Ordering::Acquire)
}

/// A texture a stamp used: its key (and alias owner), and whether its image
/// is one the CPU may rewrite in place (checked once a frame by a stamp).
#[derive(Clone, Copy)]
struct Tex {
    key: usize,
    epoch: u32,
    volatile: bool,
}

thread_local! {
    /// While a table is stamped for this cache: the textures its slots used.
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    static USED: RefCell<SmallVec<[Tex; 16]>> = RefCell::new(SmallVec::new());
}

/// Whether a table is being stamped for this cache on this thread.
#[inline]
pub(super) fn recording() -> bool {
    RECORDING.with(Cell::get)
}

/// Called by the stamp for every texture key a slot's stamp depends on.
#[inline]
pub(super) fn note_texture(key: usize, volatile: bool) {
    if key == 0 || !RECORDING.with(Cell::get) {
        return;
    }
    let epoch = KEY_EPOCH[bucket(key)].load(Ordering::Acquire);
    USED.with(|u| {
        let mut u = u.borrow_mut();
        if !u.iter().any(|t| t.key == key) {
            u.push(Tex { key, epoch, volatile });
        }
    });
}

struct Entry {
    hash: u64,
    len: u16,
    max: u16,
    meaning_gen: u64,
    frame: u64,
    tex: SmallVec<[Tex; 4]>,
}

static TABLES: [Mutex<Option<FxHashMap<u64, Entry>>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];

fn shard(table: u64) -> &'static Mutex<Option<FxHashMap<u64, Entry>>> {
    &TABLES[((table >> 5).wrapping_mul(0x9E37_79B1) >> 7) as usize % SHARDS]
}

fn content_hash(table: u64, slots: u64) -> u64 {
    // SAFETY: `table..table + slots * 32` is readable (`max_slots_at`); the
    // title may write it meanwhile, which only makes the hash a miss.
    let bytes = unsafe { std::slice::from_raw_parts(table as *const u8, (slots * 32) as usize) };
    xxhash_rust::xxh3::xxh3_64(bytes)
}

static HITS: AtomicU64 = AtomicU64::new(0);
static MISS_NEW: AtomicU64 = AtomicU64::new(0);
static MISS_CONTENT: AtomicU64 = AtomicU64::new(0);
static MISS_MEANING: AtomicU64 = AtomicU64::new(0);
static MISS_TEXTURE: AtomicU64 = AtomicU64::new(0);
static MISS_FRAME: AtomicU64 = AtomicU64::new(0);
static UNCACHED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("hit", &HITS),
        ("miss_new", &MISS_NEW),
        ("miss_content", &MISS_CONTENT),
        ("miss_meaning", &MISS_MEANING),
        ("miss_texture", &MISS_TEXTURE),
        ("miss_frame", &MISS_FRAME),
        ("uncached", &UNCACHED),
    ] {
        out.push((format!("table_shared.{name}"), v.load(Ordering::Relaxed)));
    }
}

/// What a cached entry says about the table now.
fn check(e: &mut Entry, table: u64, max: u64, frame: u64) -> Result<(), &'static AtomicU64> {
    if u64::from(e.max) != max || content_hash(table, u64::from(e.len)) != e.hash {
        return Err(&MISS_CONTENT);
    }
    if !super::table_cache::meaning_untouched(table, u64::from(e.len) * 32, e.meaning_gen) {
        return Err(&MISS_MEANING);
    }
    if e.tex.iter().any(|t| KEY_EPOCH[bucket(t.key)].load(Ordering::Acquire) != t.epoch) {
        return Err(&MISS_TEXTURE);
    }
    if e.frame != frame {
        // What a stamp does once a frame per texture: a CPU-rewritten or dirty
        // image is made again (so stamped again), the rest are touched.
        if e.tex.iter().any(|t| t.volatile || crate::target::is_dirty(t.key)) {
            return Err(&MISS_FRAME);
        }
        for t in &e.tex {
            crate::target::touch(t.key);
        }
        e.frame = frame;
    }
    e.meaning_gen = super::table_cache::meaning_generation();
    Ok(())
}

/// Stamps the root table at `table` unless the shared cache says its stamp
/// still holds.
pub(crate) fn ensure(table: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    if table < 0x10000 {
        return;
    }
    let Some(max) = super::table_cache::max_slots_at(table) else {
        return;
    };
    let frame = crate::frame::current();
    {
        let mut guard = shard(table).lock();
        let map = guard.get_or_insert_with(FxHashMap::default);
        match map.get_mut(&table) {
            Some(e) => match check(e, table, max, frame) {
                Ok(()) => {
                    HITS.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(why) => {
                    why.fetch_add(1, Ordering::Relaxed);
                    map.remove(&table);
                }
            },
            None => {
                MISS_NEW.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let meaning_gen = super::table_cache::meaning_generation();
    let keys_gen = KEYS_GEN.load(Ordering::Acquire);
    USED.with(|u| u.borrow_mut().clear());
    RECORDING.with(|r| r.set(true));
    let scanned = super::table_cache::stamp_table(table, max);
    RECORDING.with(|r| r.set(false));
    let tex: SmallVec<[Tex; 4]> = USED.with(|u| u.borrow_mut().drain(..).collect());
    // A retire during the stamp may have come between a slot's lookup and its
    // epoch's read: such a stamp is used once and not kept.
    if !scanned.settled || KEYS_GEN.load(Ordering::Acquire) != keys_gen {
        UNCACHED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let entry = Entry {
        hash: content_hash(table, scanned.len),
        len: scanned.len as u16,
        max: max as u16,
        meaning_gen,
        frame,
        tex,
    };
    let mut guard = shard(table).lock();
    let map = guard.get_or_insert_with(FxHashMap::default);
    if map.len() >= PER_SHARD {
        map.clear();
    }
    map.insert(table, entry);
}

#[cfg(test)]
#[path = "table_shared_tests.rs"]
mod tests;
