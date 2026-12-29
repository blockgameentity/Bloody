//! One root-table stamp cache for every command list, checked by content
//! (default; `VICTORY_TABLE_SHARED=0` = the per-list caches).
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

use smallvec::SmallVec;

#[path = "stamp_coalesce_v6.rs"]
pub(in crate::list) mod coalesce_v6;

#[path = "table_shared_wide.rs"]
mod wide;

const KEY_BUCKETS: usize = 1 << 16;

/// Whether the shared cache replaces the per-list one.
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ON.with(Cell::get) {
        return true;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // Default on (0eb80eda said so, the `== "1"` test had become `!= "0"` on an unset variable: off). Unit tests
            // keep the per-list cache unless they ask (`TEST_ON`).
            let on = std::env::var("VICTORY_TABLE_SHARED").map_or(!cfg!(test), |v| v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: Cell<bool> = const { Cell::new(false) };
}

/// Tests: this thread runs with the shared cache on, as a run does by default.
#[cfg(test)]
pub(crate) fn test_on(on: bool) {
    TEST_ON.with(|t| t.set(on));
}

/// Retire count per texture-key bucket.
pub(super) static KEY_EPOCH: [AtomicU32; KEY_BUCKETS] = [const { AtomicU32::new(0) }; KEY_BUCKETS];
/// One step per retire of any key: a stamp that saw one is not cached.
static KEYS_GEN: crate::padded::Padded<AtomicU64> = crate::padded::Padded(AtomicU64::new(0));

pub(super) fn bucket(key: usize) -> usize {
    (((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & (KEY_BUCKETS - 1)
}

/// The image of texture `key` was retired: tables stamped with it go stale. The generation steps before the count as well:
/// who reads the new count sees a new generation after it (`Fill::keep` would keep the old slot beside the new count).
pub(crate) fn bump_key(key: usize) {
    KEYS_GEN.fetch_add(1, Ordering::AcqRel);
    KEY_EPOCH[bucket(key)].fetch_add(1, Ordering::AcqRel);
    KEYS_GEN.fetch_add(1, Ordering::AcqRel);
    super::stamp_late::queue::order::retired();
}

/// The retire count of texture `key`'s bucket (the stamp memo keeps it beside
/// a texture slot it remembers).
#[inline]
pub(super) fn key_epoch(key: usize) -> u32 {
    KEY_EPOCH[bucket(key)].load(Ordering::Acquire)
}

/// Raw pointer to `KEY_EPOCH` (`65536` `u32`s) for read-only Blood SIMD checks.
#[inline]
pub(super) fn key_epochs_ptr() -> *const u32 {
    KEY_EPOCH.as_ptr().cast::<u32>()
}

/// Pulls in the retire count of texture `key`'s bucket (a table scan's prefetch).
#[inline]
pub(super) fn prefetch_epoch(key: usize) {
    super::prefetch_line(&KEY_EPOCH[bucket(key)]);
}

/// One step per retire of any texture key (read before a stamp looks one up).
#[inline]
pub(super) fn keys_generation() -> u64 {
    KEYS_GEN.load(Ordering::Acquire)
}

/// A texture a stamp used: its key (and alias owner), and whether its image
/// is one the CPU may rewrite in place (checked once a frame by a stamp).
/// `bucket` occupies the 2 previously-wasted padding bytes after `volatile` (0 extra bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Tex {
    pub(super) key: usize,
    pub(super) epoch: u32,
    pub(super) volatile: bool,
    pub(super) _pad: u8,
    pub(super) bucket: u16,
}

impl Tex {
    #[inline]
    pub(super) fn new(key: usize, epoch: u32, volatile: bool) -> Self {
        Self { key, epoch, volatile, _pad: 0, bucket: bucket(key) as u16 }
    }
}

const RECYCLE_MAX: usize = 16;
const RECYCLE_CAP_MAX: usize = 256;

/// Thread-local scratch buffer for texture dependencies of the table being stamped.
/// Uses linear scan while `items.len() < BLOOM_AT` and activates a stack 1024-bit Bloom filter
/// beyond that to avoid O(N*M) scans on wide tables.
const BLOOM_AT: usize = 16;

pub(super) struct UsedBuf {
    pub(super) items: Vec<Tex>,
    pub(super) keys: Vec<u64>,
    bloom: TexBloom,
    pub(super) bloom_active: bool,
}

impl UsedBuf {
    const fn new() -> Self {
        Self { items: Vec::new(), keys: Vec::new(), bloom: TexBloom([0; 16]), bloom_active: false }
    }

    #[inline]
    fn clear(&mut self) {
        self.items.clear();
        self.keys.clear();
        self.bloom_active = false;
    }

    #[inline]
    fn push(&mut self, t: Tex) {
        if self.keys.len() == self.items.len() {
            self.keys.push(t.key as u64);
        }
        self.items.push(t);
    }

    #[inline]
    fn ensure_bloom(&mut self) {
        if !self.bloom_active {
            self.bloom = TexBloom::new();
            for t in &self.items {
                self.bloom.insert(t.key);
            }
            self.bloom_active = true;
        }
    }

    #[inline]
    fn is_new(&mut self, key: usize) -> bool {
        if self.items.len() < BLOOM_AT {
            return !self.items.iter().any(|t| t.key == key);
        }
        self.ensure_bloom();
        self.bloom.should_push(&self.items, key)
    }
}

thread_local! {
    /// While a table is stamped for this cache: the textures its slots used.
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    /// Heap-backed scratch vector with lazy Bloom dedup (tiny `PT_TLS`).
    static USED: RefCell<UsedBuf> = const { RefCell::new(UsedBuf::new()) };
    /// Lazy per-thread generation-stamped 128-slot flat dedup table (0 B until `total > 8`).
    static DEDUP_SCRATCH: RefCell<victory_blood::table_shared_ops::DedupScratch> =
        const { RefCell::new(victory_blood::table_shared_ops::DedupScratch::new()) };
    /// Bounded pool of spilled `SmallVec<[Tex; 16]>` buffers recycled across misses/hits.
    static RECYCLED_TEX: RefCell<Vec<SmallVec<[Tex; 16]>>> = const { RefCell::new(Vec::new()) };
}

/// Takes a `SmallVec<[Tex; 16]>` sized for `need` entries without heap allocation on the
/// inline path (`<= 16`) and without `try_grow` when a recycled heap buffer fits.
#[inline]
pub(super) fn take_tex_buf(need: usize) -> SmallVec<[Tex; 16]> {
    if need <= 16 {
        return SmallVec::new();
    }
    let reused = RECYCLED_TEX.with(|pool| {
        let mut pool = pool.borrow_mut();
        let pos = pool.iter().position(|b| b.capacity() >= need).or_else(|| pool.len().checked_sub(1))?;
        Some(pool.swap_remove(pos))
    });
    let mut buf = reused.unwrap_or_default();
    buf.clear();
    if buf.capacity() < need {
        buf.reserve(need - buf.len());
    }
    buf
}

/// Returns a spilled `SmallVec<[Tex; 16]>` to the thread-local recycle pool.
#[inline]
pub(super) fn recycle_tex_buf(mut buf: SmallVec<[Tex; 16]>) {
    if !buf.spilled() || buf.capacity() > RECYCLE_CAP_MAX {
        return;
    }
    buf.clear();
    let _ = RECYCLED_TEX.try_with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.len() < RECYCLE_MAX {
            pool.push(buf);
        }
    });
}

/// Whether a table is being stamped for this cache on this thread.
#[inline]
pub(super) fn recording() -> bool {
    RECORDING.with(Cell::get)
}

#[cfg(test)]
pub(super) fn set_recording_for_test(on: bool) {
    RECORDING.with(|r| r.set(on));
    if !on {
        USED.with(|u| u.borrow_mut().clear());
    }
}

/// The keys told since recording began.
#[cfg(test)]
pub(super) fn used_for_test() -> Vec<usize> {
    USED.with(|u| u.borrow().items.iter().map(|t| t.key).collect())
}

/// Called by the stamp for every texture key a slot's stamp depends on.
#[inline]
pub(super) fn note_texture(key: usize, volatile: bool) {
    if key == 0 || !RECORDING.with(Cell::get) {
        return;
    }
    USED.with(|u| {
        let mut u = u.borrow_mut();
        if u.is_new(key) {
            let epoch = KEY_EPOCH[bucket(key)].load(Ordering::Acquire);
            u.push(Tex::new(key, epoch, volatile));
        }
    });
}

/// Batched [`note_texture`] for a slice of `(key, volatile)` pairs under one TLS borrow.
#[inline]
pub(super) fn note_texture_keys(keys: &[(usize, bool)]) {
    if keys.is_empty() || !RECORDING.with(Cell::get) {
        return;
    }
    USED.with(|u| {
        let mut u = u.borrow_mut();
        let avail = u.items.capacity().saturating_sub(u.items.len());
        if avail < keys.len() {
            u.items.reserve(keys.len() - avail);
        }
        for &(key, volatile) in keys {
            if key != 0 && u.is_new(key) {
                let epoch = KEY_EPOCH[bucket(key)].load(Ordering::Acquire);
                u.push(Tex::new(key, epoch, volatile));
            }
        }
    });
}

/// Stack 1024-bit Bloom filter (2 probes, zero heap alloc, zero TLS) to avoid
/// O(N*M) linear scans when deduplicating wide texture dependency batches.
struct TexBloom([u64; 16]);

impl TexBloom {
    #[inline]
    fn new() -> Self {
        Self([0; 16])
    }

    #[inline]
    fn hash(key: usize) -> (usize, u64, usize, u64) {
        let h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h2 = h.rotate_left(31).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let b0 = (h >> 54) as usize; // 10 bits: 0..1024
        let b1 = (h2 >> 54) as usize;
        (b0 >> 6, 1u64 << (b0 & 63), b1 >> 6, 1u64 << (b1 & 63))
    }

    #[inline]
    fn insert(&mut self, key: usize) {
        let (w0, m0, w1, m1) = Self::hash(key);
        self.0[w0] |= m0;
        self.0[w1] |= m1;
    }

    /// Returns `true` if `key` is definitely absent (and records it in the filter).
    #[inline]
    fn test_and_set_absent(&mut self, key: usize) -> bool {
        let (w0, m0, w1, m1) = Self::hash(key);
        let absent = (self.0[w0] & m0) == 0 || (self.0[w1] & m1) == 0;
        if absent {
            self.0[w0] |= m0;
            self.0[w1] |= m1;
        }
        absent
    }
    /// Returns `true` if `key` is absent from `existing` (and records it in the filter).
    #[inline]
    fn should_push(&mut self, existing: &[Tex], key: usize) -> bool {
        self.test_and_set_absent(key) || !existing.iter().any(|t| t.key == key)
    }
}

/// Appends a batch of already-validated texture dependencies emitted by `scan_batch_record_raw`
/// under a single TLS borrow of `USED`.
#[inline]
pub(super) fn note_texture_batch(items: &[victory_blood::stamp_memo::RecordedTex]) {
    if items.is_empty() {
        return;
    }
    USED.with(|u| {
        let mut u = u.borrow_mut();
        let handled = DEDUP_SCRATCH.with(|ds| {
            let mut ds = ds.borrow_mut();
            super::table_shared_ops::try_note_batch(&mut u, items, &mut ds)
        });
        if handled {
            return;
        }
        if u.items.len() + items.len() <= 8 {
            for item in items {
                let key = item.key as usize;
                if key != 0 && !u.items.iter().any(|t| t.key == key) {
                    u.push(Tex::new(key, item.epoch, item.volatile != 0));
                }
            }
            return;
        }
        u.ensure_bloom();
        let UsedBuf { items: u_items, keys: u_keys, bloom, .. } = &mut *u;
        let sync_keys = u_keys.len() == u_items.len();
        for item in items {
            let key = item.key as usize;
            if key != 0 && bloom.should_push(u_items, key) {
                if sync_keys {
                    u_keys.push(key as u64);
                }
                u_items.push(Tex::new(key, item.epoch, item.volatile != 0));
            }
        }
    });
}

#[derive(Clone)]
pub(super) struct Entry {
    pub(super) hash: u64,
    pub(super) len: u16,
    pub(super) max: u16,
    pub(super) meaning_gen: u64,
    pub(super) frame: u64,
    pub(super) tex: SmallVec<[Tex; 16]>,
}

#[inline]
fn blood_table_hash_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_BLOOD_TABLE_HASH").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

pub(super) fn content_hash(table: u64, slots: u64) -> u64 {
    // SAFETY: `table..table + slots * 32` is readable (`max_slots_at`); the
    // title may write it meanwhile, which only makes the hash a miss.
    let bytes = unsafe { std::slice::from_raw_parts(table as *const u8, (slots * 32) as usize) };
    if blood_table_hash_enabled() {
        victory_blood::table_hash::hash_avx2_lite(bytes)
    } else {
        xxhash_rust::xxh3::xxh3_64(bytes)
    }
}

use crate::sharded::Sharded;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MissKind {
    Content,
    Meaning,
    Texture,
    Frame,
}

impl MissKind {
    #[inline]
    fn counter(self) -> &'static Sharded {
        match self { Self::Content => &MISS_CONTENT, Self::Meaning => &MISS_MEANING, Self::Texture => &MISS_TEXTURE, Self::Frame => &MISS_FRAME }
    }
}

static HITS: Sharded = Sharded::new();
static FILL_HITS: Sharded = Sharded::new();
static MISS_NEW: Sharded = Sharded::new();
static MISS_CONTENT: Sharded = Sharded::new();
static MISS_MEANING: Sharded = Sharded::new();
static MISS_TEXTURE: Sharded = Sharded::new();
static MISS_FRAME: Sharded = Sharded::new();
static UNCACHED: Sharded = Sharded::new();
/// A table the title filled again: its bytes were the stamped ones (a hit) or not.
static REFILL_SAME: Sharded = Sharded::new();
static REFILL_DIFF: Sharded = Sharded::new();
/// A content miss that asked for its old entry's slot digests ([`partial`]) and got none: the digest store held
/// another table or hash (`table_slots`' direct-mapped array thrashing against the entry store), or never had them
/// (a table the fill hook does not tell of). w181: 1.07M content misses, 22.8k slot-skipping stamps.
static SLOT_NO_DIGESTS: Sharded = Sharded::new();
/// ... and one that got them but whose entry failed [`validate`] (meaning log, texture epoch, once-a-frame rule).
static SLOT_INVALID: Sharded = Sharded::new();
/// ... and a deferred stamp that dropped its old entry's digests (`stamp_defer`): stamped whole.
static SLOT_LATE: Sharded = Sharded::new();

fn fields(out: &mut Vec<(String, u64)>) {
    super::table_store::fields(out);
    super::table_slots::fields(out);
    super::table_shared_blood::fields(out);
    wide::fields(out);
    for (name, v) in [
        ("hit", &HITS),
        ("fill_hit", &FILL_HITS),
        ("miss_new", &MISS_NEW),
        ("miss_content", &MISS_CONTENT),
        ("miss_meaning", &MISS_MEANING),
        ("miss_texture", &MISS_TEXTURE),
        ("miss_frame", &MISS_FRAME),
        ("uncached", &UNCACHED),
        ("refill_same", &REFILL_SAME),
        ("refill_diff", &REFILL_DIFF),
        ("slot_no_digests", &SLOT_NO_DIGESTS),
        ("slot_invalid", &SLOT_INVALID),
        ("slot_late", &SLOT_LATE),
    ] {
        out.push((format!("table_shared.{name}"), v.get()));
    }
}

#[cold]
fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[inline]
fn current_fill_gen_with(fg: Option<u64>, table: u64, len: u64) -> u64 {
    match fg {
        Some(fg) => (fg << 32) | u64::from(super::table_cache::write_gen_for(table, len * 32)),
        None => 0,
    }
}

#[inline]
fn current_fill_gen(table: u64, len: u64) -> u64 {
    current_fill_gen_with(super::table_fill::fill_gen_at(table), table, len)
}

/// Fast O(1) check when `fill_gen` is known: avoids `max_slots_at` and WC `content_hash`.
#[inline]
fn check_fast(e: &mut Entry, fill_gen: u64, fg_now: Option<u64>, table: u64, frame: u64) -> Result<(), MissKind> {
    if current_fill_gen_with(fg_now, table, u64::from(e.len)) != fill_gen {
        return Err(MissKind::Content);
    }
    validate(e, table, frame)
}

/// What a cached entry says about the table now (WC `content_hash` fallback), reusing `known_hash` when computed.
fn check_with_hash(e: &mut Entry, table: u64, max: u64, frame: u64, known_hash: Option<(u16, u64)>) -> Result<(), MissKind> {
    let h = match known_hash {
        Some((len, h)) if len == e.len => h,
        _ => content_hash(table, u64::from(e.len)),
    };
    if u64::from(e.max) != max || h != e.hash {
        return Err(MissKind::Content);
    }
    validate(e, table, frame)
}
#[cfg(test)]
fn check(e: &mut Entry, table: u64, max: u64, frame: u64) -> Result<(), MissKind> { check_with_hash(e, table, max, frame, None) }

/// What the bytes do not show, for every way an entry is found again: no import under the table retired or moved
/// (the meaning log), no texture it used retired, and once a frame what a stamp does per texture (a CPU-rewritten
/// or dirty image is made again, so the table is stamped again; the rest are touched).
fn validate(e: &mut Entry, table: u64, frame: u64) -> Result<(), MissKind> {
    // Read before the log is: an event between the two is looked for again next time, not vouched for.
    let meaning_gen = super::table_cache::meaning_generation();
    if !super::table_cache::meaning_untouched(table, u64::from(e.len) * 32, e.meaning_gen) { return Err(MissKind::Meaning); }
    use victory_blood::table_shared_v2::{EpochsVol, enabled as v2_on, validate_epochs_vol_raw};
    let v2_vol = if !e.tex.is_empty() && v2_on() && super::table_shared_ops::enabled() {
        // SAFETY: `Tex` and `TsoTex` share `#[repr(C)]` layout (asserted in `table_shared_ops`).
        match unsafe { validate_epochs_vol_raw(e.tex.as_ptr().cast(), e.tex.len(), key_epochs_ptr()) } {
            EpochsVol::Stale => return Err(MissKind::Texture),
            EpochsVol::ValidClean => Some(false),
            EpochsVol::ValidVolatile => Some(true),
        }
    } else if !super::table_shared_ops::epochs_valid(&e.tex) {
        return Err(MissKind::Texture);
    } else {
        None
    };
    if e.frame != frame {
        if v2_vol == Some(true) || (v2_vol.is_none() && e.tex.iter().any(|t| t.volatile)) || e.tex.iter().any(|t| crate::target::is_dirty(t.key)) { return Err(MissKind::Frame); }
        for t in &e.tex { coalesce_v6::touch_coalesced(t.key, t.epoch, frame); }
        e.frame = frame;
    }
    e.meaning_gen = meaning_gen;
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_TABLE_REFILL_SAME` on this thread.
    pub(super) static TEST_REFILL: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether a table the title filled again is compared with what was stamped, whole (`VICTORY_TABLE_REFILL_SAME=1`).
/// Off since w116: 63 `refill_same` against 921k `refill_diff` in 70 s. `table_slots` compares slot by slot instead.
#[inline]
pub(super) fn refill_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_REFILL.with(Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_TABLE_REFILL_SAME").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// The title filled the table again (a new fill generation, or a descriptor write over it), which is every
/// published table of a frame (`table_fill.noted` 1.63M = `miss_new` + `miss_content`, w103). When the bytes it
/// left are the bytes this entry's stamp left, the stamp still holds: the new fill generation is the entry's now.
/// Returns it.
///
/// The scan of `e.len` slots depends on those bytes and on the count the fill told: it stopped either at the end
/// of the count (so the count must be the same) or at a slot that is neither a record nor zero (so the count
/// must reach it), and a table is told from a non-table by its first four slots, which the prefix must cover
/// (`stamp_table`). The generations are read before the bytes are hashed and again after: a write the hooks saw
/// meanwhile is a miss. What the bytes do not show is [`validate`]'s, as for any entry.
fn refill_same(e: &mut Entry, table: u64, frame: u64) -> Option<u64> {
    let max = super::table_cache::max_slots_at(table)?;
    let len = u64::from(e.len);
    if e.hash == 0 || len == 0 || u64::from(e.max) != max {
        return None;
    }
    let fg = super::table_fill::fill_gen_at(table)?;
    let eff = super::table_fill::count_at(table).map_or(max, |n| n.min(max));
    // SAFETY: `len <= e.max == max`, so slot `len - 1` is readable (`max_slots_at`).
    let last = unsafe { ((table + (len - 1) * 32) as *const [u32; 3]).read_unaligned() };
    let stopped_at_foreign = last[0] != 0x4549_5676 && last != [0; 3];
    let covered = if stopped_at_foreign { eff >= len && len >= eff.min(4) } else { eff == len };
    if !covered {
        return None;
    }
    let (full, prefix) = (super::table_cache::write_gen_for(table, eff * 32), super::table_cache::write_gen_for(table, len * 32));
    if content_hash(table, len) != e.hash {
        return None;
    }
    if super::table_fill::fill_gen_at(table) != Some(fg)
        || super::table_cache::write_gen_for(table, eff * 32) != full
        || super::table_cache::write_gen_for(table, len * 32) != prefix
    {
        return None;
    }
    validate(e, table, frame).ok()?;
    Some((fg << 32) | u64::from(prefix))
}

/// Stamps the root table at `table` unless the shared cache says its stamp
/// still holds.
pub(crate) fn ensure(table: u64) {
    if table < 0x10000 {
        return;
    }
    let frame = crate::frame::current();
    if let Lookup::Stamp(miss) = lookup(table, frame) {
        stamp_miss(table, frame, miss);
    }
}

/// [`ensure`] with the stamp of a miss handed to the deferred pool (`stamp_defer`, `VICTORY_STAMP_DEFER=1`): the
/// lookup (the hit path, the old entry's slot digests) stays on this thread, the stamp itself does not.
pub(crate) fn ensure_deferred(table: u64) {
    if table < 0x10000 {
        return;
    }
    let frame = crate::frame::current();
    if let Lookup::Stamp(miss) = lookup(table, frame) {
        super::stamp_defer::submit(table, frame, miss);
    }
}

/// What [`lookup`] found.
pub(super) enum Lookup {
    /// A cached entry still holds (or the table has no readable slots).
    Done,
    /// The table must be stamped.
    Stamp(Miss),
}

/// What a missed lookup carries to [`stamp_miss`].
enum PrevState {
    None,
    /// A spilled `Entry::tex` buffer kept across a miss so `stamp_miss` can clear and reuse it in place.
    Reuse(SmallVec<[Tex; 16]>),
    /// The digests and textures of a content miss whose old entry passed [`validate`] (`table_slots`).
    Partial(Prev),
}

/// What a missed lookup hands to [`stamp_miss`]: the slot count it read and the old entry's digests or buffer.
pub(super) struct Miss {
    max_opt: Option<u64>,
    prev: PrevState,
    /// Stamped later than it was looked up (`stamp_defer`): the old entry's digests are checked again first.
    late: bool,
    /// The fill generation the table had when it was set, of a stamp that must not touch a later fill (`stamp_late`).
    noted: Option<Option<u64>>,
    /// Leaves no entry: the title may still be writing the table (`stamp_late`).
    once: bool,
    /// `table_fill::record_at` fetched by `lookup` (reused on inline `stamp_miss` when V6 is on).
    fill_rec: Option<Option<(u64, u64)>>,
}

impl Miss {
    pub(super) fn late_of(mut self, noted: Option<u64>) -> Self {
        self.noted = Some(noted);
        self.late()
    }

    pub(super) fn once(mut self) -> Self {
        self.once = true;
        self.late()
    }

    pub(super) fn late(mut self) -> Self {
        self.late = true;
        self
    }
}

/// The cache half of [`ensure`]: a hit is answered here, a miss returns what the stamp needs.
pub(super) fn lookup(table: u64, frame: u64) -> Lookup {
    static REGISTERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REGISTERED.load(Ordering::Relaxed) {
        register_counters();
        REGISTERED.store(true, Ordering::Relaxed);
    }
    let v6 = coalesce_v6::enabled();
    let fill_rec = if v6 { Some(super::table_fill::record_at(table)) } else { None };
    let fg = match fill_rec {
        Some(r) => r.map(|(fg, _)| fg),
        None => super::table_fill::fill_gen_at(table),
    };
    let hooked = fg.is_some();
    let mut known_hash = None;
    if v6 {
        match coalesce_v6::table_hit_any(table, fg, frame) {
            coalesce_v6::TableHit::Hit => {
                HITS.add(1);
                if hooked { FILL_HITS.add(1); }
                return Lookup::Done;
            }
            coalesce_v6::TableHit::StaleHash { len, hash } => known_hash = Some((len, hash)),
            coalesce_v6::TableHit::Miss => {}
        }
    }
    let blood = !super::table_store::recent_on() || super::table_shared_blood::admit_first();
    let wide_hit = if v6 {
        match wide::try_hit_probe(table, Some(fg), known_hash, frame) {
            wide::WideProbe::Hit => true,
            wide::WideProbe::Stale { known_hash: h } => { known_hash = h.or(known_hash); false }
            wide::WideProbe::Absent => false,
        }
    } else if victory_vulkan::pipeline::root_dispatch_fast() || super::table_stamp_v2::v5::enabled() {
        wide::try_hit_with_fill(table, Some(fg), frame)
    } else {
        wide::try_hit(table, frame)
    };
    if wide_hit || (blood && fg.is_some_and(|fg| super::table_shared_blood::try_hit_with_fill(table, fg, frame))) {
        HITS.add(1);
        if hooked { FILL_HITS.add(1); }
        return Lookup::Done;
    }
    let mut max_opt: Option<u64> = None;
    let mut prev = PrevState::None;
    let found = super::table_store::find_with_gate(table, fg, frame, v6);
    let refilled = matches!(found, super::table_store::Found::Refilled);
    if let super::table_store::Found::Entry(mut e, fill_gen, home) = found {
        let (frame_before, gen_before) = (e.frame, e.meaning_gen);
        let fast = fill_gen != 0;
        let kg_before = if v6 { keys_generation() } else { 0 };
        let mut readable = None;
        let res = if fast {
            check_fast(&mut e, fill_gen, fg, table, frame)
        } else {
            let max_info = if v6 { coalesce_v6::max_slots_verified(table) } else { super::table_cache::max_slots_at(table).map(|m| (m, None)) };
            let Some((max, r)) = max_info else {
                recycle_tex_buf(e.tex);
                return Lookup::Done;
            };
            readable = r;
            max_opt = Some(max);
            check_with_hash(&mut e, table, max, frame, known_hash)
        };
        match res {
            Ok(()) => {
                HITS.add(1);
                if fast { FILL_HITS.add(1); }
                if e.frame != frame_before || e.meaning_gen != gen_before {
                    super::table_store::refresh(table, home, &e);
                }
                if v6 {
                    coalesce_v6::table_put_any(coalesce_v6::TablePut {
                        table, fill_gen, hash: e.hash, len: e.len, max: e.max, readable,
                        meaning_gen: e.meaning_gen, keys_gen: kg_before, frame: e.frame,
                        has_volatile: e.tex.iter().any(|t| t.volatile),
                    });
                }
                if fast && e.tex.len() <= super::table_shared_blood::MOST_TEXTURES {
                    if blood {
                        super::table_shared_blood::put(table, fill_gen, e.meaning_gen, e.frame, e.len, &e.tex);
                    }
                } else {
                    wide::put(table, &e, fill_gen);
                }
                recycle_tex_buf(e.tex);
                return Lookup::Done;
            }
            Err(why) => {
                if why == MissKind::Content {
                    if fast && refill_enabled() {
                        if let Some(new_fill) = refill_same(&mut e, table, frame) {
                            REFILL_SAME.add(1);
                            HITS.add(1);
                            FILL_HITS.add(1);
                            super::table_store::put_with_fill(table, e, new_fill);
                            return Lookup::Done;
                        }
                        REFILL_DIFF.add(1);
                    }
                    if super::table_slots::enabled()
                        && let Some(p) = partial(&mut e, table, frame)
                    {
                        prev = PrevState::Partial(p);
                    }
                }
                if matches!(prev, PrevState::None) && e.tex.spilled() {
                    prev = PrevState::Reuse(e.tex);
                }
                why.counter().add(1);
                super::table_store::remove(table, home);
            }
        }
    } else if refilled {
        MISS_CONTENT.add(1);
    } else {
        MISS_NEW.add(1);
    }
    Lookup::Stamp(Miss { max_opt, prev, late: false, noted: None, once: false, fill_rec })
}

struct RecordGuard;

impl RecordGuard {
    #[inline]
    fn enter() -> Self {
        RECORDING.with(|r| r.set(true));
        Self
    }
}

impl Drop for RecordGuard {
    #[inline]
    fn drop(&mut self) {
        RECORDING.with(|r| r.set(false));
        if std::thread::panicking() {
            USED.with(|u| u.borrow_mut().clear());
        }
    }
}

/// The stamp half of [`ensure`]: stamps the table a [`lookup`] missed and keeps the entry. Reads the table's bytes
/// and the generations now, whichever thread this is, so a table the title rewrote since is stamped as it is.
/// `false`: left alone, the title filled it again ([`Miss::late_of`]).
pub(super) fn stamp_miss(table: u64, frame: u64, miss: Miss) -> bool {
    let Miss { max_opt, prev, late, noted, once, fill_rec: cached_fill } = miss;
    // A stamp that waited in a queue (`stamp_defer`) neither uses nor leaves slot digests: the title may fill the table
    // while it runs, and a digest read from a slot that is not stamped yet (a write whose bump has not come) would
    // make a later stamp leave that slot alone (found by `stamp_defer_tests`: 8 of 25 streams).
    let prev = match prev {
        PrevState::Partial(p) if late => {
            SLOT_LATE.add(1);
            if p.tex.spilled() { PrevState::Reuse(p.tex) } else { PrevState::None }
        }
        other => other,
    };
    let (partial_prev, reuse_tex) = match prev {
        PrevState::Partial(p) => (Some(p), None),
        PrevState::Reuse(t) => (None, Some(t)),
        PrevState::None => (None, None),
    };
    let had_prev = partial_prev.is_some();
    let fill_rec = match cached_fill {
        Some(r) if !late && noted.is_none() => {
            coalesce_v6::note_fill_rec_reused();
            r
        }
        _ => super::table_fill::record_at(table),
    };
    // Filled again since the caller looked: an entry made now could hold for slots the title has yet to write.
    if noted.is_some_and(|n| super::stamp_late::refilled(n, fill_rec.map(|(fg, _)| fg))) {
        UNCACHED.add(1);
        for tex in partial_prev.map(|p| p.tex).into_iter().chain(reuse_tex) {
            recycle_tex_buf(tex);
        }
        return false;
    }
    let max = match max_opt {
        Some(m) => m,
        // (A refill compares the entry's readable length with the table's.)
        None => match fill_rec
            .filter(|_| !refill_enabled())
            .and_then(|(_, n)| super::table_fill::filled_slots_for(table, n))
            .or_else(|| super::table_cache::max_slots_at(table))
        {
            Some(m) => m,
            None => {
                if let Some(p) = partial_prev { recycle_tex_buf(p.tex); }
                if let Some(t) = reuse_tex { recycle_tex_buf(t); }
                return true;
            }
        },
    };
    // Read before the old entry was validated, when there is one: what it vouches for, it vouches for up to there.
    let meaning_gen = partial_prev.as_ref().map_or_else(super::table_cache::meaning_generation, |p| p.meaning_gen);
    let keys_gen = KEYS_GEN.load(Ordering::Acquire);
    let fg_before = fill_rec.map(|(fg, _)| fg);
    let eff_max = match fill_rec {
        Some((_, n)) => n.min(max),
        None => max,
    };
    let wg_before = fg_before.map(|_| super::table_cache::write_gen_for(table, eff_max * 32));
    let scanned = {
        let _rec = RecordGuard::enter();
        super::table_cache::stamp_table_with_fill(
            table,
            eff_max,
            // (No record: a fill in flight, whose count still bounds the scan.)
            fill_rec.is_some(),
            partial_prev.as_ref().map(|p| &p.digests[..]),
        )
    };
    if had_prev {
        super::table_slots::TABLES.fetch_add(1, Ordering::Relaxed);
        super::table_slots::SKIPPED.fetch_add(scanned.skipped, Ordering::Relaxed);
        super::table_slots::STAMPED.fetch_add(scanned.len.saturating_sub(scanned.skipped), Ordering::Relaxed);
    }
    let hash = if needs_hash(fg_before.is_some()) { content_hash(table, scanned.len) } else { 0 };
    // Only a table the title's fill hook tells of leaves digests (its writes are verified below).
    let digests = (fg_before.is_some() && !late && super::table_slots::enabled()).then(|| super::table_slots::digests(table, scanned.len));
    // A retire during the stamp may have come between a slot's lookup and its
    // epoch's read: such a stamp is used once and not kept.
    if once || !scanned.settled || KEYS_GEN.load(Ordering::Acquire) != keys_gen {
        UNCACHED.add(1);
        coalesce_v6::clear_used();
        for t in partial_prev.map(|p| p.tex).into_iter().chain(reuse_tex) { recycle_tex_buf(t); }
        return true;
    }
    let fill_gen = if let (Some(fg), Some(wb)) = (fg_before, wg_before) {
        let digest = if scanned.len == eff_max { wb } else { super::table_cache::write_gen_for(table, scanned.len * 32) };
        if scanned.len > eff_max || super::table_fill::fill_gen_at(table) != Some(fg) || super::table_cache::write_gen_for(table, eff_max * 32) != wb {
            UNCACHED.add(1);
            coalesce_v6::clear_used();
            for t in partial_prev.map(|p| p.tex).into_iter().chain(reuse_tex) { recycle_tex_buf(t); }
            return true;
        }
        (fg << 32) | u64::from(digest)
    } else {
        0
    };
    if fill_gen != 0 && let Some(d) = digests {
        super::table_slots::put(table, hash, d);
    }
    if cached_fill.is_some() && fill_gen != 0 && !had_prev && reuse_tex.is_none() && !super::table_shared_blood::admit_first()
        && coalesce_v6::try_put_recent_from_used(table, scanned.len as u16, meaning_gen, frame, fill_gen)
    {
        return true;
    }
    let tex = used_textures(partial_prev, reuse_tex);
    let entry = Entry { hash, len: scanned.len as u16, max: max as u16, meaning_gen, frame, tex };
    if super::table_shared_blood::admit_first() {
        super::table_shared_blood::put(table, fill_gen, entry.meaning_gen, entry.frame, entry.len, &entry.tex);
    }
    super::table_store::put_with_fill(table, entry, fill_gen);
    true
}

/// Whether anything will read the content hash of the entry a stamp leaves (`VICTORY_TABLE_HASH_LAZY=0` = always hashed).
/// w238: 9.8M tables the hook tells of were hashed after their stamp and none of those hashes was read.
fn needs_hash(hooked: bool) -> bool {
    static LAZY: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !std::env::var_os("VICTORY_TABLE_HASH_LAZY").is_some_and(|v| v == "0"));
    !hooked || refill_enabled() || super::table_slots::enabled() || !*LAZY
}

/// What a stamp that leaves some slots alone keeps of the entry it found.
struct Prev {
    digests: Vec<u64>,
    tex: SmallVec<[Tex; 16]>,
    meaning_gen: u64,
}

/// The digests and textures of `e`, a content miss, when its stamp still holds for the slots a refill left alone:
/// the entry's own checks pass ([`validate`]: meaning log, texture epochs, the once-a-frame rule) and the digests
/// are those of its stamp (`table_slots`).
fn partial(e: &mut Entry, table: u64, frame: u64) -> Option<Prev> {
    let Some(digests) = super::table_slots::take(table, e.hash, usize::from(e.len)) else {
        SLOT_NO_DIGESTS.add(1);
        return None;
    };
    let meaning_gen = super::table_cache::meaning_generation();
    if validate(e, table, frame).is_err() {
        SLOT_INVALID.add(1);
        return None;
    }
    Some(Prev { digests, tex: std::mem::take(&mut e.tex), meaning_gen })
}

/// The textures the slots of this stamp used, after those of the slots it left alone (their epochs are the old
/// entry's, which `validate` just found current: a retire since still shows at the next hit).
fn used_textures(prev: Option<Prev>, reuse: Option<SmallVec<[Tex; 16]>>) -> SmallVec<[Tex; 16]> {
    USED.with(|u| {
        let mut u = u.borrow_mut();
        let mut all = match prev {
            Some(p) => {
                if u.items.is_empty() {
                    u.bloom_active = false;
                    return p.tex;
                }
                p.tex
            }
            None => {
                if u.items.is_empty() {
                    u.bloom_active = false;
                    return reuse.map(|mut b| { b.clear(); b }).unwrap_or_default();
                }
                let mut buf = match reuse {
                    Some(mut b) => { b.clear(); b }
                    None => take_tex_buf(u.items.len()),
                };
                buf.extend_from_slice(&u.items);
                u.clear();
                return buf;
            }
        };
        if all.capacity() < all.len() + u.items.len() {
            all.reserve(u.items.len());
        }
        if all.len() + u.items.len() <= 8 {
            for t in u.items.iter().copied() {
                if !all.iter().any(|o| o.key == t.key) {
                    all.push(t);
                }
            }
        } else {
            let mut bloom = TexBloom::new();
            for o in all.iter() {
                bloom.insert(o.key);
            }
            for t in u.items.iter().copied() {
                if bloom.should_push(&all, t.key) {
                    all.push(t);
                }
            }
        }
        u.clear();
        all
    })
}

#[test]
fn note_texture_batch_dedups_small_and_large_batches() {
    use victory_blood::stamp_memo::RecordedTex;
    USED.with(|u| u.borrow_mut().clear());
    let small = [
        RecordedTex { key: 0, epoch: 1, volatile: 0 },
        RecordedTex { key: 10, epoch: 2, volatile: 0 },
        RecordedTex { key: 20, epoch: 3, volatile: 1 },
        RecordedTex { key: 10, epoch: 9, volatile: 1 },
    ];
    note_texture_batch(&small);
    let after_small: Vec<(usize, u32, bool)> =
        USED.with(|u| u.borrow().items.iter().map(|t| (t.key, t.epoch, t.volatile)).collect());
    assert_eq!(after_small, vec![(10, 2, false), (20, 3, true)]);

    // Wide batch (>8) with zeros, existing keys, internal duplicates, and 150 distinct keys.
    let mut large = Vec::new();
    large.push(RecordedTex { key: 0, epoch: 0, volatile: 0 });
    large.push(RecordedTex { key: 10, epoch: 99, volatile: 1 });
    for k in 100usize..250 {
        large.push(RecordedTex { key: k as u64, epoch: k as u32, volatile: (k & 1) as u32 });
        if k % 5 == 0 {
            large.push(RecordedTex { key: k as u64, epoch: 999, volatile: 1 });
        }
    }
    note_texture_batch(&large);
    let got: Vec<(usize, u32, bool)> =
        USED.with(|u| u.borrow().items.iter().map(|t| (t.key, t.epoch, t.volatile)).collect());
    assert_eq!(got.len(), 2 + 150);
    assert_eq!(got[0], (10, 2, false));
    assert_eq!(got[1], (20, 3, true));
    for (i, k) in (100usize..250).enumerate() {
        assert_eq!(got[2 + i], (k, k as u32, (k & 1) != 0));
    }
    USED.with(|u| u.borrow_mut().clear());
}

#[test]
fn note_texture_bloom_dedups_and_empty_used_textures_resets() {
    let _serial = crate::test_serial::lock();
    USED.with(|u| u.borrow_mut().clear());

    // Empty fast path returns empty SmallVec and clears bloom_active.
    USED.with(|u| u.borrow_mut().bloom_active = true);
    let empty = used_textures(None, None);
    assert!(empty.is_empty());
    assert!(!USED.with(|u| u.borrow().bloom_active));

    // Push past BLOOM_AT (16) via note_texture and verify duplicates are rejected.
    RECORDING.with(|r| r.set(true));
    for i in 0..40usize {
        note_texture(0x4000_0000 + i * 0x40, (i & 1) != 0);
    }
    for i in 0..40usize {
        note_texture(0x4000_0000 + i * 0x40, false);
    }
    RECORDING.with(|r| r.set(false));
    assert!(USED.with(|u| u.borrow().bloom_active));

    let collected = used_textures(None, None);
    assert_eq!(collected.len(), 40);
    for (i, t) in collected.iter().enumerate() {
        assert_eq!(t.key, 0x4000_0000 + i * 0x40);
        assert_eq!(t.volatile, (i & 1) != 0);
    }
    assert!(!USED.with(|u| u.borrow().bloom_active));
    assert!(USED.with(|u| u.borrow().items.is_empty()));
}

#[cfg(test)]
#[path = "table_shared_tests.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "table_shared_fill_tests.rs"]
mod fill_gen_tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "table_shared_refill_tests.rs"]
mod refill_tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "table_slots_tests.rs"]
mod slot_tests;

/// The store was cleared (tests): this thread remembers nothing either.
#[cfg(test)]
pub(super) fn clear_wide_here() {
    wide::clear_here();
    coalesce_v6::clear_all();
}

/// Hits, new, content and meaning misses (tests of the store read them).
#[cfg(test)]
pub(super) fn counts_for_tests() -> [u64; 4] {
    [HITS.get(), MISS_NEW.get(), MISS_CONTENT.get(), MISS_MEANING.get()]
}
