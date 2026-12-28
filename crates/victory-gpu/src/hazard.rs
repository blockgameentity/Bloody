//! Resource hazard detector, always on and cheap: only image bind events
//! (never draws) touch it.
//!
//! Hazard 1: a GPU-written texture read through a different Vulkan image. The
//! title's texture memory is the common identity, but images are keyed by
//! resource pointer (committed) or by address (placed), so a UAV and an SRV of
//! one texture can land on two images; the reader then sees what the CPU copy
//! held, not what the GPU wrote. This tracks every title-texture image that
//! was bound (key, memory range, shape, whether a storage bind made it
//! GPU-written, frame of the last storage bind) in an interval map by
//! address, and counts:
//!
//! - `hazard.stale_image_read`: an SRV (or a later UAV) bind for memory that
//!   overlaps an image of a different key that was written through storage
//!   (or is being sampled, for the UAV-after-SRV order);
//! - `hazard.gpu_written_retired`: a GPU-written image retired and so made
//!   again from title memory, with the reason (`stale`, `desc`, `mip_base`).
//!
//! The first few of each are logged with `hazard:` so the soak report lists
//! them; the counters go to the counters file through a provider.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::resource::ResourceDesc;

/// Examples logged per class.
const LOG_FIRST: u64 = 24;

type Shape = (u32, u32, u64, u32, u16, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Sampled = 0,
    Storage = 1,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    key: usize,
    end: u64,
    shape: Shape,
    written: bool,
    last_storage_frame: u64,
}

/// One overlap finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Found {
    pub(crate) other_key: usize,
    pub(crate) other_start: u64,
    pub(crate) other_end: u64,
    pub(crate) other_written: bool,
    pub(crate) other_storage_frame: u64,
}

/// The interval map. `by_start` holds every tracked image by start address;
/// `starts` finds a key's entry again.
#[derive(Default)]
pub(crate) struct Tracker {
    by_start: BTreeMap<u64, SmallVec<[Entry; 2]>>,
    starts: FxHashMap<usize, u64>,
    // High-water mark, including retired images. An overestimate only
    // widens the search. No deletion needs to rescan the interval map.
    max_span: u64,
}

impl Tracker {
    /// Records a bind; returns images of other keys that overlap the range and
    /// make this bind a hazard (`Sampled`: they were GPU-written; `Storage`:
    /// they exist at all, so something may read them while this one writes).
    #[cfg(test)]
    pub(crate) fn bind(&mut self, side: Side, key: usize, start: u64, size: u64, shape: Shape, frame: u64) -> SmallVec<[Found; 2]> {
        self.bind_inner(side, key, start, size, shape, frame).0
    }

    fn find_overlaps(&self, side: Side, key: usize, start: u64, end: u64) -> SmallVec<[Found; 2]> {
        let mut found: SmallVec<[Found; 2]> = SmallVec::new();
        let lower = start.saturating_sub(self.max_span.saturating_sub(1));
        for (&s, list) in self.by_start.range(lower..end) {
            for e in list {
                if e.key != key && e.end > start && (side == Side::Storage || e.written) {
                    found.push(Found {
                        other_key: e.key,
                        other_start: s,
                        other_end: e.end,
                        other_written: e.written,
                        other_storage_frame: e.last_storage_frame,
                    });
                }
            }
        }
        found
    }

    /// [`Self::bind`], also returning `(prev_written, now_written)` so `note_bind` avoids two extra lookups.
    fn bind_inner(&mut self, side: Side, key: usize, start: u64, size: u64, shape: Shape, frame: u64) -> (SmallVec<[Found; 2]>, bool, bool) {
        let end = start.saturating_add(size.max(1));
        let found = self.find_overlaps(side, key, start, end);
        self.max_span = self.max_span.max(end - start);
        let old_start = self.starts.get(&key).copied();
        if old_start == Some(start)
            && let Some(list) = self.by_start.get_mut(&start)
            && let Some(e) = list.iter_mut().find(|e| e.key == key)
        {
            let prev_written = e.written;
            e.end = end;
            e.shape = shape;
            if side == Side::Storage {
                e.written = true;
                e.last_storage_frame = frame;
            }
            return (found, prev_written, e.written);
        }
        let mut prev_written = false;
        if let Some(old) = old_start
            && let Some(list) = self.by_start.get_mut(&old)
            && let Some(i) = list.iter().position(|e| e.key == key)
        {
            prev_written = list.swap_remove(i).written;
            if list.is_empty() {
                self.by_start.remove(&old);
            }
        }
        let (written, last) = if side == Side::Storage { (true, frame) } else { (false, 0) };
        self.by_start.entry(start).or_default().push(Entry { key, end, shape, written, last_storage_frame: last });
        self.starts.insert(key, start);
        (found, prev_written, written)
    }

    /// Forgets `key`; returns whether it was GPU-written, with its range.
    pub(crate) fn forget(&mut self, key: usize) -> Option<(bool, u64, u64)> {
        let start = self.starts.remove(&key)?;
        let list = self.by_start.get_mut(&start)?;
        let i = list.iter().position(|e| e.key == key)?;
        let e = list.swap_remove(i);
        if list.is_empty() {
            self.by_start.remove(&start);
        }
        Some((e.written, start, e.end))
    }

    fn entry(&self, key: usize) -> Option<&Entry> {
        self.by_start.get(self.starts.get(&key)?)?.iter().find(|e| e.key == key)
    }

    pub(crate) fn is_written(&self, key: usize) -> bool {
        self.entry(key).is_some_and(|e| e.written)
    }

    /// True when `bind(side, key, start, end - start, shape, frame)` would leave the tracker
    /// unchanged and return no overlap hazards.
    fn bind_is_noop(&self, side: Side, key: usize, start: u64, end: u64, shape: Shape, frame: u64) -> bool {
        let Some(&old_start) = self.starts.get(&key) else { return false; };
        if old_start != start {
            return false;
        }
        let Some(e) = self.by_start.get(&start).and_then(|list| list.iter().find(|e| e.key == key)) else {
            return false;
        };
        if e.end != end || e.shape != shape {
            return false;
        }
        if side == Side::Storage && (!e.written || e.last_storage_frame != frame) {
            return false;
        }
        let lower = start.saturating_sub(self.max_span.saturating_sub(1));
        for list in self.by_start.range(lower..end).map(|(_, list)| list) {
            for other in list {
                if other.key != key && other.end > start && (side == Side::Storage || other.written) {
                    return false;
                }
            }
        }
        true
    }

    /// The GPU-written image of another key that starts exactly at `addr` with
    /// the same dimension and mip-0 size: the image a placed view of that
    /// memory must show (the title's texels are the GPU's, not memory's).
    ///
    /// The title packs transient textures into shared heap memory, so several
    /// images of one start and size can be GPU-written. Only one whose texel
    /// has the view's byte size holds the view's texels (`R32_UINT` under an
    /// `R32_FLOAT` view, yes; an `R32_UINT` pick list under an RGBA16F colour
    /// view, no: sampled as colour it is `(bits, 0, 0, 1)`, the red-only lit
    /// target); of those, the last one written, then the view's own format.
    /// `VICTORY_ALIAS_FORMAT=0`: the first of any format, as before.
    pub(crate) fn written_alias(&self, addr: u64, shape: Shape) -> Option<usize> {
        let same_size = |e: &&Entry| e.written && e.key != addr as usize && (e.shape.0, e.shape.2, e.shape.3) == (shape.0, shape.2, shape.3);
        let list = self.by_start.get(&addr)?;
        if !alias_format() {
            return list.iter().find(same_size).map(|e| e.key);
        }
        list.iter()
            .filter(same_size)
            .filter(|e| texels_alike(e.shape.1, shape.1))
            .max_by_key(|e| (e.last_storage_frame, e.shape.1 == shape.1))
            .map(|e| e.key)
    }
}

/// Whether texels of DXGI formats `a` and `b` can be one memory's: the same
/// format, or the same bytes per element (a typeless family, `R32_UINT` and
/// `R32_FLOAT`). A format of unknown size is taken as alike (as before).
fn texels_alike(a: u32, b: u32) -> bool {
    a == b
        || match (crate::resource::element(a), crate::resource::element(b)) {
            (Some(x), Some(y)) => x == y,
            _ => true,
        }
}

static ALIAS_FORMAT_STATE: AtomicU8 = AtomicU8::new(0);
static REGISTERED: AtomicBool = AtomicBool::new(false);

/// `VICTORY_ALIAS_FORMAT=0` takes a written alias of any texel size (the old pick).
#[inline]
fn alias_format() -> bool {
    #[cfg(test)]
    if let Some(on) = ALIAS_FORMAT_TEST.with(std::cell::Cell::get) {
        return on;
    }
    match ALIAS_FORMAT_STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => alias_format_cold(),
    }
}

#[cold]
fn alias_format_cold() -> bool {
    let on = std::env::var_os("VICTORY_ALIAS_FORMAT").is_none_or(|v| v != "0");
    ALIAS_FORMAT_STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[cfg(test)]
thread_local! {
    static ALIAS_FORMAT_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// GPU-written (`Side::Storage`) entries (~hundreds) isolated from the tens of thousands of
/// read-only `Side::Sampled` placed textures so `Sampled` binds and `retire` never contend on
/// a single global write lock.
static TRACKER: crate::target::counted::CountedRwLock<Option<Tracker>> = crate::target::counted::CountedRwLock::new(None, "hazard");
static STALE_READ: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static KEPT: AtomicU64 = AtomicU64::new(0);
static ALIASED: AtomicU64 = AtomicU64::new(0);
static ALIAS_REFUSED: AtomicU64 = AtomicU64::new(0);
static SUPERSEDED: AtomicU64 = AtomicU64::new(0);
static BINDS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// 64-way sharded read-only `Side::Sampled` state (same lock order as `target::made`:
/// `SAMPLED_KEYS[k]` -> `SAMPLED_BUCKETS[b]`).
const SAMPLED_BUCKET_SHIFT: u32 = 22;
const SAMPLED_KEY_SHARDS: usize = 64;
const SAMPLED_BUCKET_SHARDS: usize = 64;

#[derive(Clone, Copy)]
struct SampledEntry {
    start: u64,
    end: u64,
    shape: Shape,
}

#[repr(align(64))]
struct SampledKeyShard {
    map: RwLock<Option<FxHashMap<usize, SampledEntry>>>,
    count: AtomicUsize,
}

impl SampledKeyShard {
    const fn new() -> Self {
        Self {
            map: RwLock::new(None),
            count: AtomicUsize::new(0),
        }
    }
}

#[repr(align(64))]
struct SampledBucketShard {
    map: RwLock<Option<FxHashMap<u64, crate::hazard_scan::BucketList>>>,
    count: AtomicUsize,
}

impl SampledBucketShard {
    const fn new() -> Self {
        Self {
            map: RwLock::new(None),
            count: AtomicUsize::new(0),
        }
    }
}

static SAMPLED_KEYS: [SampledKeyShard; SAMPLED_KEY_SHARDS] = [const { SampledKeyShard::new() }; SAMPLED_KEY_SHARDS];
static SAMPLED_BUCKETS: [SampledBucketShard; SAMPLED_BUCKET_SHARDS] = [const { SampledBucketShard::new() }; SAMPLED_BUCKET_SHARDS];
static SAMPLED_COUNT: AtomicU64 = AtomicU64::new(0);

#[inline]
fn sampled_key_shard_idx(key: usize) -> usize {
    let mut x = key as u64 >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    ((x ^ (x >> 33)) as usize) & (SAMPLED_KEY_SHARDS - 1)
}

#[inline]
fn sampled_bucket_shard_idx(bucket: u64) -> usize {
    (bucket.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize & (SAMPLED_BUCKET_SHARDS - 1)
}

fn sampled_buckets_add(key: usize, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let b0 = start >> SAMPLED_BUCKET_SHIFT;
    let b1 = (end - 1) >> SAMPLED_BUCKET_SHIFT;
    for b in b0..=b1 {
        let shard = &SAMPLED_BUCKETS[sampled_bucket_shard_idx(b)];
        let mut guard = shard.map.write();
        let map = guard.get_or_insert_with(FxHashMap::default);
        map.entry(b).or_default().push(key, start, end);
        shard.count.store(map.len(), std::sync::atomic::Ordering::Release);
    }
}

fn sampled_buckets_remove(key: usize, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let b0 = start >> SAMPLED_BUCKET_SHIFT;
    let b1 = (end - 1) >> SAMPLED_BUCKET_SHIFT;
    for b in b0..=b1 {
        let shard = &SAMPLED_BUCKETS[sampled_bucket_shard_idx(b)];
        if shard.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            continue;
        }
        let mut guard = shard.map.write();
        if let Some(map) = guard.as_mut()
            && let Some(list) = map.get_mut(&b)
        {
            list.retain_not(key, start, end);
            if list.is_empty() {
                map.remove(&b);
                shard.count.store(map.len(), std::sync::atomic::Ordering::Release);
            }
        }
    }
}

fn sampled_upsert(key: usize, start: u64, end: u64, shape: Shape) -> bool {
    let shard = &SAMPLED_KEYS[sampled_key_shard_idx(key)];
    if shard.count.load(std::sync::atomic::Ordering::Acquire) > 0
        && shard
            .map
            .read()
            .as_ref()
            .and_then(|m| m.get(&key))
            .is_some_and(|e| e.start == start && e.end == end && e.shape == shape)
    {
        return false;
    }
    let mut guard = shard.map.write();
    let map = guard.get_or_insert_with(FxHashMap::default);
    let prev = map.insert(key, SampledEntry { start, end, shape });
    if let Some(old) = prev {
        if old.start != start || old.end != end {
            sampled_buckets_remove(key, old.start, old.end);
            sampled_buckets_add(key, start, end);
            true
        } else {
            old.shape != shape
        }
    } else {
        shard.count.fetch_add(1, std::sync::atomic::Ordering::Release);
        SAMPLED_COUNT.fetch_add(1, Relaxed);
        sampled_buckets_add(key, start, end);
        true
    }
}

fn sampled_remove(key: usize) -> bool {
    let shard = &SAMPLED_KEYS[sampled_key_shard_idx(key)];
    if shard.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let mut guard = shard.map.write();
    let Some(old) = guard.as_mut().and_then(|m| m.remove(&key)) else {
        return false;
    };
    shard.count.fetch_sub(1, std::sync::atomic::Ordering::Release);
    SAMPLED_COUNT.fetch_sub(1, Relaxed);
    sampled_buckets_remove(key, old.start, old.end);
    true
}

fn sampled_overlaps(start: u64, end: u64, exclude_key: usize) -> SmallVec<[Found; 2]> {
    let mut out = SmallVec::new();
    if end <= start || SAMPLED_COUNT.load(Relaxed) == 0 {
        return out;
    }
    let b0 = start >> SAMPLED_BUCKET_SHIFT;
    let b1 = (end - 1) >> SAMPLED_BUCKET_SHIFT;
    let mut candidates: SmallVec<[usize; 8]> = SmallVec::new();
    let mut seen: Option<FxHashSet<usize>> = (b1 > b0).then(FxHashSet::default);
    for b in b0..=b1 {
        let shard = &SAMPLED_BUCKETS[sampled_bucket_shard_idx(b)];
        if shard.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(list) = guard.as_ref().and_then(|m| m.get(&b)) {
            if let Some(set) = seen.as_mut() {
                let mut hits: SmallVec<[usize; 8]> = SmallVec::new();
                list.collect_overlaps(exclude_key, start, end, &mut hits);
                for k in hits {
                    if set.insert(k) {
                        candidates.push(k);
                    }
                }
            } else {
                list.collect_overlaps(exclude_key, start, end, &mut candidates);
            }
        }
    }
    for k in candidates {
        let shard = &SAMPLED_KEYS[sampled_key_shard_idx(k)];
        if shard.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(e) = guard.as_ref().and_then(|m| m.get(&k))
            && e.start < end
            && e.end > start
        {
            out.push(Found {
                other_key: k,
                other_start: e.start,
                other_end: e.end,
                other_written: false,
                other_storage_frame: 0,
            });
        }
    }
    out
}

fn sampled_has_overlap(start: u64, end: u64, exclude_key: usize) -> bool {
    if end <= start || SAMPLED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let b0 = start >> SAMPLED_BUCKET_SHIFT;
    let b1 = (end - 1) >> SAMPLED_BUCKET_SHIFT;
    for b in b0..=b1 {
        let shard = &SAMPLED_BUCKETS[sampled_bucket_shard_idx(b)];
        if shard.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(list) = guard.as_ref().and_then(|m| m.get(&b))
            && list.has_overlap(exclude_key, start, end)
        {
            return true;
        }
    }
    false
}

/// Returns `true` if `key` is currently tracked as an unwritten `Sampled` image.
pub(crate) fn has_unwritten_sampled(key: usize) -> bool {
    let shard = &SAMPLED_KEYS[sampled_key_shard_idx(key)];
    if shard.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    shard
        .map
        .read()
        .as_ref()
        .is_some_and(|m| m.contains_key(&key))
}

/// Returns all unwritten placed `Sampled` keys (`other_key as u64 == other_start`)
/// overlapping `[start, start + size.max(1))` other than `exclude_key`.
pub(crate) fn unwritten_placed_overlaps(start: u64, size: u64, exclude_key: usize) -> Vec<usize> {
    if start < 0x10000 {
        return Vec::new();
    }
    let end = start.saturating_add(size.max(1));
    sampled_overlaps(start, end, exclude_key)
        .into_iter()
        .filter(|f| f.other_key as u64 == f.other_start)
        .map(|f| f.other_key)
        .collect()
}

#[inline]
fn register() {
    if !REGISTERED.load(Relaxed) {
        register_cold();
    }
}

#[cold]
fn register_cold() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(fields);
        REGISTERED.store(true, Relaxed);
    });
}

/// Why a GPU-written image was retired.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Reason {
    Stale = 0,
    DescChanged = 1,
    MipBase = 2,
    Remap = 3,
}

const REASONS: [Reason; 4] = [Reason::Stale, Reason::DescChanged, Reason::MipBase, Reason::Remap];

impl Reason {
    fn name(self) -> &'static str {
        ["stale", "desc_changed", "mip_base", "remap"][self as usize]
    }
}

pub(crate) fn span(desc: &ResourceDesc) -> u64 {
    crate::resource::texture_layout(desc).map_or(1, |t| t.size.max(1))
}

const BLOOM_WORDS: usize = 256;
static WRITTEN_COUNT: AtomicU64 = AtomicU64::new(0);
static WRITTEN_GEN: AtomicU64 = AtomicU64::new(0);
static WRITTEN_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static WRITTEN_MAX: AtomicU64 = AtomicU64::new(0);
static WRITTEN_BLOOM: [AtomicU64; BLOOM_WORDS] = [const { AtomicU64::new(0) }; BLOOM_WORDS];

#[inline]
fn bloom_bit(v: u64) -> (usize, u64) {
    let bit = ((v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize) & (BLOOM_WORDS * 64 - 1);
    (bit >> 6, 1u64 << (bit & 63))
}

#[inline]
fn bloom_insert(v: u64) {
    let (w, b) = bloom_bit(v);
    if WRITTEN_BLOOM[w].load(Relaxed) & b == 0 {
        WRITTEN_BLOOM[w].fetch_or(b, std::sync::atomic::Ordering::Release);
    }
}

fn note_written_span(start: u64, end: u64) {
    if start < WRITTEN_MIN.load(std::sync::atomic::Ordering::Acquire) {
        WRITTEN_MIN.fetch_min(start, std::sync::atomic::Ordering::Release);
    }
    if end > WRITTEN_MAX.load(std::sync::atomic::Ordering::Acquire) {
        WRITTEN_MAX.fetch_max(end, std::sync::atomic::Ordering::Release);
    }
}

fn rebuild_written_bloom(t: &Tracker) {
    let g = WRITTEN_GEN.load(Relaxed);
    WRITTEN_GEN.store(g.wrapping_add(1), std::sync::atomic::Ordering::SeqCst);
    WRITTEN_BLOOM.iter().for_each(|w| w.store(0, Relaxed));
    let mut count = 0u64;
    let mut min_s = u64::MAX;
    let mut max_e = 0u64;
    for (&start, list) in &t.by_start {
        for e in list.iter().filter(|e| e.written) {
            count += 1;
            min_s = min_s.min(start);
            max_e = max_e.max(e.end);
            bloom_insert(start);
            bloom_insert(e.key as u64);
        }
    }
    WRITTEN_MIN.store(min_s, std::sync::atomic::Ordering::Release);
    WRITTEN_MAX.store(max_e, std::sync::atomic::Ordering::Release);
    WRITTEN_COUNT.store(count, std::sync::atomic::Ordering::Release);
    WRITTEN_GEN.store(g.wrapping_add(2), std::sync::atomic::Ordering::Release);
}

/// Raw pointer to `WRITTEN_GEN` for read-only Blood low-arena checks.
#[inline]
pub(crate) fn written_gen_ptr() -> *const u64 {
    WRITTEN_GEN.as_ptr()
}

/// Raw pointer to `WRITTEN_COUNT` for read-only Blood low-arena checks.
#[inline]
pub(crate) fn written_count_ptr() -> *const u64 {
    WRITTEN_COUNT.as_ptr()
}

#[inline]
pub(crate) fn maybe_written(v: u64) -> bool {
    let g1 = WRITTEN_GEN.load(std::sync::atomic::Ordering::Acquire);
    if g1 & 1 != 0 { return true; }
    if WRITTEN_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 { return false; }
    let (w, b) = bloom_bit(v);
    let hit = WRITTEN_BLOOM[w].load(std::sync::atomic::Ordering::Acquire) & b != 0;
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    WRITTEN_GEN.load(Relaxed) != g1 || hit
}

#[inline]
fn maybe_written_range(start: u64, end: u64) -> bool {
    let g1 = WRITTEN_GEN.load(std::sync::atomic::Ordering::Acquire);
    if g1 & 1 != 0 { return true; }
    if WRITTEN_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 { return false; }
    let min = WRITTEN_MIN.load(std::sync::atomic::Ordering::Acquire);
    let max = WRITTEN_MAX.load(std::sync::atomic::Ordering::Acquire);
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    WRITTEN_GEN.load(Relaxed) != g1 || (end > min && start < max)
}

/// A title-texture image was bound as `side` (a Set 1 sampled view or a Set 2
/// storage view). `key` is the target key, `addr` the title memory it shows.
pub(crate) fn note_bind(side: Side, key: usize, addr: u64, desc: &ResourceDesc, via: &str) {
    note_bind_inner(side, key, addr, None, desc, via, false);
}

/// Like [`note_bind`], reusing a precomputed byte `span` when the caller already
/// resolved `texture_layout(desc)` (skips a duplicate layout lookup).
pub(crate) fn note_bind_with_span(
    side: Side,
    key: usize,
    addr: u64,
    desc: &ResourceDesc,
    known_span: Option<u64>,
    via: &str,
) {
    note_bind_inner(side, key, addr, known_span, desc, via, false);
}

/// Records a committed `STORAGE_IMAGE` bind (`uav_committed`) and cleanly
/// retires + reopens any overlapping unwritten placed SRVs without raising a
/// false `uav_after_srv` hazard.
pub(crate) fn note_committed_storage_bind(key: usize, addr: u64, desc: &ResourceDesc, via: &str) {
    note_bind_inner(Side::Storage, key, addr, None, desc, via, true);
}

fn log_stale_reads(found: SmallVec<[Found; 2]>, side: Side, key: usize, addr: u64, size: u64, frame: u64, shape: Shape, via: &str) {
    for f in found.into_iter().take(4) {
        let n = STALE_READ[side as usize].fetch_add(1, Relaxed);
        if n < LOG_FIRST {
            let (dim, fmt, w, h, mips, flags) = shape;
            let order = if side == Side::Sampled { "srv_after_uav" } else { "uav_after_srv" };
            tracing::warn!(
                "hazard: stale_image_read order={order} via={via} frame={frame} this_key={key:#x} this=[{addr:#x},{:#x}) \
                 other_key={:#x} other=[{:#x},{:#x}) other_gpu_written={} other_last_storage_frame={} \
                 dim={dim} fmt={fmt} {w}x{h} mips={mips} flags={flags:#x}",
                addr + size,
                f.other_key,
                f.other_start,
                f.other_end,
                f.other_written,
                f.other_storage_frame,
            );
        }
    }
}

fn note_bind_inner(
    side: Side,
    key: usize,
    addr: u64,
    known_span: Option<u64>,
    desc: &ResourceDesc,
    via: &str,
    committed_storage: bool,
) {
    if addr < 0x10000 { return; }
    register();
    BINDS[side as usize].fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let shape = desc.shape_summary();

    if side == Side::Sampled {
        let key_maybe_written = maybe_written(key as u64);
        if !key_maybe_written {
            let shard = &SAMPLED_KEYS[sampled_key_shard_idx(key)];
            if shard.count.load(std::sync::atomic::Ordering::Acquire) > 0 {
                let fast_hit = shard.map.read().as_ref().and_then(|m| m.get(&key).copied());
                if let Some(e) = fast_hit
                    && e.start == addr
                    && e.shape == shape
                    && known_span.is_none_or(|s| e.end == addr.saturating_add(s.max(1)))
                    && !maybe_written_range(addr, e.end)
                {
                    return;
                }
            }
        }
        let size = known_span.unwrap_or_else(|| span(desc));
        let end = addr.saturating_add(size.max(1));
        if key_maybe_written
            && let Some(found_in_written) = {
                let r = TRACKER.read();
                r.as_ref().and_then(|t| {
                    t.entry(key)?;
                    if t.bind_is_noop(Side::Sampled, key, addr, end, shape, frame) {
                        Some(None)
                    } else {
                        Some(Some(()))
                    }
                })
            }
        {
            match found_in_written {
                None => return,
                Some(()) => {
                    let found = {
                        let mut g = TRACKER.write();
                        let t = g.get_or_insert_with(Tracker::default);
                        let (found, prev, now_written) = t.bind_inner(Side::Sampled, key, addr, size, shape, frame);
                        if now_written {
                            note_written_span(addr, end);
                            bloom_insert(addr);
                            bloom_insert(key as u64);
                            if !prev { WRITTEN_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release); }
                        } else if prev {
                            rebuild_written_bloom(t);
                        }
                        found
                    };
                    sampled_remove(key);
                    log_stale_reads(found, side, key, addr, size, frame, shape, via);
                    return;
                }
            }
        }

        if sampled_upsert(key, addr, end, shape) {
            // Publish SAMPLED entry before checking WRITTEN_MIN/MAX/COUNT so concurrent
            // Side::Storage writes cannot miss both directions.
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        if !maybe_written_range(addr, end) {
            return;
        }
        let found = TRACKER
            .read()
            .as_ref()
            .map_or_else(SmallVec::new, |t| t.find_overlaps(Side::Sampled, key, addr, end));
        log_stale_reads(found, side, key, addr, size, frame, shape, via);
        return;
    }

    let size = known_span.unwrap_or_else(|| span(desc));
    let end = addr.saturating_add(size.max(1));
    if !sampled_has_overlap(addr, end, key)
        && TRACKER.read().as_ref().is_some_and(|t| t.bind_is_noop(Side::Storage, key, addr, end, shape, frame))
    {
        return;
    }
    sampled_remove(key);
    let mut found = {
        let mut g = TRACKER.write();
        let t = g.get_or_insert_with(Tracker::default);
        let (found, prev, _) = t.bind_inner(Side::Storage, key, addr, size, shape, frame);
        note_written_span(addr, end);
        bloom_insert(addr);
        bloom_insert(key as u64);
        if !prev {
            WRITTEN_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        found
    };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let sampled_hits = sampled_overlaps(addr, end, key);
    if committed_storage && key as u64 != addr {
        let mut reopen_keys = Vec::new();
        for f in sampled_hits {
            if f.other_key as u64 == f.other_start {
                if sampled_remove(f.other_key) {
                    SUPERSEDED.fetch_add(1, Relaxed);
                    crate::target::retire(f.other_key);
                    reopen_keys.push(f.other_key);
                }
            } else {
                found.push(f);
            }
        }
        if !reopen_keys.is_empty() {
            crate::target::reopen_dead::reopen(&reopen_keys);
        }
    } else {
        found.extend(sampled_hits);
        if key as u64 != addr {
            supersede(&found);
        }
    }
    log_stale_reads(found, side, key, addr, size, frame, shape, via);
}

/// The key of a GPU-written image (of another key) a placed SRV of `desc` at
/// `addr` must show instead of an image made from title memory; counted once
/// per placed view made through it (`hazard.placed_view_aliased`).
pub(crate) fn written_alias(addr: u64, desc: &ResourceDesc) -> Option<usize> {
    if !maybe_written(addr) { return None; }
    let shape = desc.shape_summary();
    let (key, refused) = {
        let tracker = TRACKER.read();
        let t = tracker.as_ref()?;
        let key = t.written_alias(addr, shape);
        let refused = t.by_start.get(&addr).filter(|_| alias_format()).and_then(|list| {
            list.iter().find(|e| {
                e.written && e.key != addr as usize && (e.shape.0, e.shape.2, e.shape.3) == (shape.0, shape.2, shape.3) && !texels_alike(e.shape.1, shape.1)
            })
        });
        (key, refused.map(|e| (e.key, e.shape.1)))
    };
    register();
    if let Some((other, format)) = refused {
        let n = ALIAS_REFUSED.fetch_add(1, Relaxed) + 1;
        if n <= LOG_FIRST || n.is_power_of_two() {
            tracing::info!(
                n, addr = format_args!("{addr:#x}"), view = ?shape, refused = format_args!("{other:#x}"),
                refused_format = format, shown = ?key.map(|k| format_args!("{k:#x}").to_string()),
                "hazard: a placed view's GPU-written alias has another texel size; not shown (VICTORY_ALIAS_FORMAT=0 shows it)"
            );
        }
    }
    let key = key?;
    ALIASED.fetch_add(1, Relaxed);
    Some(key)
}

/// The key whose image backs a placed view at `addr` (an alias, or `addr`), without counting.
pub(crate) fn placed_owner(addr: u64, desc: &ResourceDesc) -> usize {
    if !maybe_written(addr) { return addr as usize; }
    TRACKER.read().as_ref().and_then(|t| t.written_alias(addr, desc.shape_summary())).unwrap_or(addr as usize)
}

/// [`placed_owner`] and whether `addr`'s own image was written through a
/// storage bind ([`gpu_written`]), under one lock: a placed-texture stamp hit
/// asked the tracker three times, from every recording thread.
pub(crate) fn placed_owner_written(addr: u64, desc: &ResourceDesc) -> (usize, bool) {
    if !maybe_written(addr) { return (addr as usize, false); }
    let tracker = TRACKER.read();
    let Some(t) = tracker.as_ref() else { return (addr as usize, false); };
    (t.written_alias(addr, desc.shape_summary()).unwrap_or(addr as usize), t.is_written(addr as usize))
}

fn supersede(found: &[Found]) {
    for f in found {
        if f.other_key as u64 == f.other_start && !f.other_written {
            SUPERSEDED.fetch_add(1, Relaxed);
            crate::target::retire(f.other_key);
        } else if !f.other_written && crate::list::stamp_late::queued_any() {
            // Its image stays; tables that name it, maybe stamped before their turn, ask for the written one.
            crate::list::table_shared::bump_key(f.other_key);
        }
    }
}

/// `key` is about to be retired (and made again from title memory); counts it
/// when the image was GPU-written. The caller still retires.
pub(crate) fn retiring(key: usize, reason: Reason) {
    if !maybe_written(key as u64) { return; }
    let (written, shape) = TRACKER.read().as_ref().and_then(|t| t.entry(key)).map_or((false, None), |e| (e.written, Some(e.shape)));
    if !written { return; }
    register();
    let n = RETIRED[reason as usize].fetch_add(1, Relaxed);
    if n < LOG_FIRST {
        tracing::warn!("hazard: gpu_written_retired reason={} key={key:#x} frame={} shape={shape:?}", reason.name(), crate::frame::current());
    }
}

/// `key` has no image any more.
pub(crate) fn forget(key: usize) {
    let _ = sampled_remove(key);
    if !maybe_written(key as u64) {
        return;
    }
    if let Some(t) = TRACKER.write().as_mut() && let Some((true, _, _)) = t.forget(key) {
        rebuild_written_bloom(t);
    }
}

/// `target::stale(key)`, except that an image the GPU wrote is not stale because
/// title memory changed: its content is the GPU's, and making it again from
/// memory would hand every reader zeros (counted as `hazard.gpu_written_stale_kept`).
pub(crate) fn stale(key: usize) -> bool {
    let stale = crate::target::stale(key);
    if stale && gpu_written(key) {
        KEPT.fetch_add(1, Relaxed);
        return false;
    }
    stale
}

/// Whether `key`'s image was written through a storage bind.
pub(crate) fn gpu_written(key: usize) -> bool {
    maybe_written(key as u64) && TRACKER.read().as_ref().is_some_and(|t| t.is_written(key))
}

/// The frame of the last storage bind on `key`, if it was GPU-written.
pub(crate) fn last_storage_frame(key: usize) -> Option<u64> {
    if !maybe_written(key as u64) {
        return None;
    }
    TRACKER.read().as_ref()?.entry(key).filter(|e| e.written).map(|e| e.last_storage_frame)
}

fn fields(out: &mut Vec<(String, u64)>) {
    let (a, b) = (STALE_READ[0].load(Relaxed), STALE_READ[1].load(Relaxed));
    out.push(("hazard.stale_image_read".into(), a + b));
    out.push(("hazard.stale_image_read.srv_after_uav".into(), a));
    out.push(("hazard.stale_image_read.uav_after_srv".into(), b));
    out.push(("hazard.gpu_written_retired".into(), RETIRED.iter().map(|c| c.load(Relaxed)).sum()));
    for r in REASONS {
        out.push((format!("hazard.gpu_written_retired.{}", r.name()), RETIRED[r as usize].load(Relaxed)));
    }
    out.push(("hazard.gpu_written_stale_kept".into(), KEPT.load(Relaxed)));
    out.push(("hazard.placed_view_aliased".into(), ALIASED.load(Relaxed)));
    out.push(("hazard.placed_alias_other_texel_refused".into(), ALIAS_REFUSED.load(Relaxed)));
    out.push(("hazard.placed_image_superseded".into(), SUPERSEDED.load(Relaxed)));
    out.push(("hazard.binds.sampled".into(), BINDS[0].load(Relaxed)));
    out.push(("hazard.binds.storage".into(), BINDS[1].load(Relaxed)));
    let written = TRACKER.read().as_ref().map_or(0, |t| {
        t.by_start.values().flatten().filter(|e| e.written).count() as u64
    });
    let images = written.saturating_add(SAMPLED_COUNT.load(Relaxed));
    out.push(("hazard.images".into(), images));
    out.push(("hazard.images_gpu_written".into(), written));
}

#[cfg(test)]
mod tests {
    use super::*;

    const SH: Shape = (3, 42, 64, 64, 1, 0x4);

    #[test]
    fn bounded_overlap_search_matches_a_full_scan_after_rebinds() {
        let mut t = Tracker::default();
        let mut seed = 41_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        for frame in 0..2048 {
            let key = (next() % 128) as usize;
            if next() % 7 == 0 {
                t.forget(key);
                continue;
            }
            let start = next() % 1024;
            let size = next() % 128;
            let side = if next() & 1 == 0 { Side::Sampled } else { Side::Storage };
            let mut expected = Vec::new();
            for (&s, list) in &t.by_start {
                for e in list {
                    if e.key != key && s < start + size.max(1) && e.end > start
                        && (side == Side::Storage || e.written)
                    {
                        expected.push(e.key);
                    }
                }
            }
            let hits = t.bind(side, key, start, size, SH, frame);
            assert_eq!(hits.iter().map(|h| h.other_key).collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn storage_finds_all_placed_images_beyond_the_diagnostic_limit() {
        let mut t = Tracker::default();
        for i in 0..7 {
            let addr = 0x10000 + i * 0x1000;
            t.bind(Side::Sampled, addr as usize, addr, 0x1000, SH, 1);
        }
        let hits = t.bind(Side::Storage, 1, 0x10fff, 0x5001, SH, 2);
        assert_eq!(hits.len(), 6);
        assert_eq!(hits[0].other_start, 0x10000);
        assert_eq!(hits[5].other_start, 0x15000);
    }

    #[test]
    fn moving_the_longest_image_keeps_exact_overlap_boundaries() {
        let mut t = Tracker::default();
        t.bind(Side::Storage, 1, 0, 0x10000, SH, 1);
        t.bind(Side::Storage, 1, 0x100, 4, SH, 2);
        assert!(t.bind(Side::Sampled, 2, 0x104, 0, SH, 3).is_empty());
        assert_eq!(t.bind(Side::Sampled, 2, 0x103, 0, SH, 4).len(), 1);
        t.bind(Side::Storage, 3, u64::MAX - 2, 32, SH, 5);
        assert_eq!(t.bind(Side::Sampled, 4, u64::MAX - 1, 1, SH, 6).len(), 1);
    }

    #[test]
    fn an_srv_over_a_uav_written_range_of_another_key_is_found() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::default();
        assert!(t.bind(Side::Storage, 1, 0x10000, 0x4000, SH, 5).is_empty());
        let found = t.bind(Side::Sampled, 2, 0x10000, 0x4000, SH, 6);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].other_key, 1);
        assert!(found[0].other_written);
        assert_eq!(found[0].other_storage_frame, 5);
    }

    #[test]
    fn the_same_key_or_a_disjoint_range_is_not_a_hazard() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::default();
        t.bind(Side::Storage, 1, 0x10000, 0x4000, SH, 5);
        assert!(t.bind(Side::Sampled, 1, 0x10000, 0x4000, SH, 6).is_empty());
        assert!(t.bind(Side::Sampled, 2, 0x14000, 0x4000, SH, 6).is_empty());
        assert!(t.is_written(1), "a sampled bind keeps the written flag");
    }

    #[test]
    fn a_sampled_image_nobody_wrote_is_no_hazard_for_an_srv() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::default();
        t.bind(Side::Sampled, 1, 0x10000, 0x4000, SH, 5);
        assert!(t.bind(Side::Sampled, 2, 0x10000, 0x4000, SH, 6).is_empty());
        let found = t.bind(Side::Storage, 3, 0x12000, 0x1000, SH, 7);
        assert_eq!(found.len(), 2, "a uav over two sampled images");
    }

    #[test]
    fn forget_returns_the_written_flag_and_removes_the_range() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::default();
        t.bind(Side::Storage, 1, 0x10000, 0x4000, SH, 5);
        assert_eq!(t.forget(1), Some((true, 0x10000, 0x14000)));
        assert!(t.bind(Side::Sampled, 2, 0x10000, 0x4000, SH, 6).is_empty());
        assert_eq!(t.forget(1), None);
    }

    #[test]
    fn a_placed_view_of_uav_written_memory_aliases_the_writer() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::default();
        // The tile classifier's committed UAV (key = resource pointer) at 0xf38a200000.
        t.bind(Side::Storage, 0x2004_43fc_800, 0xf3_8a20_0000, 0xf0_0000, SH, 9);
        // Same start, same 2D size, another format and mip count: the SRV's view.
        assert_eq!(t.written_alias(0xf3_8a20_0000, (3, 41, 64, 64, 6, 0)), Some(0x2004_43fc_800));
        // Another size, another start, or a writer that only sampled: no alias.
        assert_eq!(t.written_alias(0xf3_8a20_0000, (3, 42, 128, 64, 1, 0)), None);
        assert_eq!(t.written_alias(0xf3_8a21_0000, SH), None);
        t.bind(Side::Sampled, 0x2000_0000_100, 0xf3_9000_0000, 0x4000, SH, 9);
        assert_eq!(t.written_alias(0xf3_9000_0000, SH), None);
        // A placed key never aliases itself.
        t.bind(Side::Storage, 0xf3_a000_0000, 0xf3_a000_0000, 0x4000, SH, 9);
        assert_eq!(t.written_alias(0xf3_a000_0000, SH), None);
    }

    /// `bs3`'s capture: the downsample before depth of field samples an RGBA16F 1280x720 placed
    /// view at 0xf158ba0000, where the title also keeps an `R32_UINT` 1280x720 UAV (image key
    /// 0x20054cc2000, 5,095 non-zero words of packed flags). The old pick handed it that
    /// image: `(bits as float, 0, 0, 1)`, 4,591 pixels at f16 max in red and G = B = 0 in
    /// every image after it.
    #[test]
    fn a_colour_view_never_aliases_a_writer_of_another_texel_size() {
        let _serial = crate::test_serial::lock();
        const R32_UINT: u32 = 42;
        const RGBA16_FLOAT: u32 = 10;
        let addr = 0xf1_58ba_0000;
        let view = (3, RGBA16_FLOAT, 1280, 720, 1, 0x1);
        let mut t = Tracker::default();
        t.bind(Side::Storage, 0x2005_4cc2_000, addr, 0x38_4000, (3, R32_UINT, 1280, 720, 1, 0x4), 7);
        assert_eq!(t.written_alias(addr, view), None, "an 8-byte view over a 4-byte writer");
        ALIAS_FORMAT_TEST.with(|c| c.set(Some(false)));
        assert_eq!(t.written_alias(addr, view), Some(0x2005_4cc2_000), "VICTORY_ALIAS_FORMAT=0 keeps the old pick");
        ALIAS_FORMAT_TEST.with(|c| c.set(None));
        // An RGBA16 writer of the same memory (typeless or float) is the one.
        t.bind(Side::Storage, 0x2005_4cc4_800, addr, 0x70_8000, (3, 9, 1280, 720, 1, 0x4), 6);
        assert_eq!(t.written_alias(addr, view), Some(0x2005_4cc4_800));
        // Of two alike writers, the later one owns the memory; on a tie, the view's own format.
        t.bind(Side::Storage, 0x2005_4cc8_000, addr, 0x70_8000, (3, RGBA16_FLOAT, 1280, 720, 1, 0x4), 6);
        assert_eq!(t.written_alias(addr, view), Some(0x2005_4cc8_000));
        t.bind(Side::Storage, 0x2005_4cc4_800, addr, 0x70_8000, (3, 9, 1280, 720, 1, 0x4), 8);
        assert_eq!(t.written_alias(addr, view), Some(0x2005_4cc4_800));
    }

    #[test]
    fn written_bloom_fast_path_tracks_storage_bind_and_forget() {
        let _serial = crate::test_serial::lock();
        let desc = ResourceDesc::sampled(42, 64, 64);
        let (ro_key, rw_key, addr) = (0x2000_0010, 0x2000_0020, 0xf4_1000_0000);
        note_bind(Side::Sampled, ro_key, addr, &desc, "ro");
        assert!(!maybe_written(addr) && !gpu_written(ro_key));
        assert_eq!(placed_owner_written(addr, &desc), (addr as usize, false));
        note_bind(Side::Storage, rw_key, addr, &desc, "rw");
        assert!(maybe_written(addr) && maybe_written(rw_key as u64) && gpu_written(rw_key));
        assert_eq!(placed_owner_written(addr, &desc), (rw_key, false));
        assert_eq!(placed_owner(addr, &desc), rw_key);
        forget(rw_key);
        forget(ro_key);
        assert!(!gpu_written(rw_key) && !maybe_written(addr));
        assert_eq!(placed_owner_written(addr, &desc), (addr as usize, false));
    }

    #[test]
    fn bind_is_noop_matches_bind_semantics_for_sampled_and_storage() {
        let mut t = Tracker::default();
        let start = 0xf4_2000_0000;
        let size = 0x4000;
        let end = start + size;
        // Absent key is never a no-op.
        assert!(!t.bind_is_noop(Side::Sampled, 1, start, end, SH, 1));
        assert!(t.bind(Side::Sampled, 1, start, size, SH, 1).is_empty());
        // Same sampled bind with no overlapping writer is a no-op.
        assert!(t.bind_is_noop(Side::Sampled, 1, start, end, SH, 2));
        // Changed shape/start/end is not a no-op.
        assert!(!t.bind_is_noop(Side::Sampled, 1, start, end + 1, SH, 2));
        assert!(!t.bind_is_noop(Side::Sampled, 1, start + 1, end + 1, SH, 2));
        assert!(!t.bind_is_noop(Side::Sampled, 1, start, end, (3, 41, 64, 64, 1, 0x4), 2));
        // Promoting sampled -> storage is not a no-op.
        assert!(!t.bind_is_noop(Side::Storage, 1, start, end, SH, 2));
        assert!(t.bind(Side::Storage, 1, start, size, SH, 2).is_empty());
        // Same storage bind in the same frame is a no-op; next frame updates last_storage_frame.
        assert!(t.bind_is_noop(Side::Storage, 1, start, end, SH, 2));
        assert!(!t.bind_is_noop(Side::Storage, 1, start, end, SH, 3));
        // Sampled repeat on a written key keeps written=true and is a no-op when no other writer overlaps.
        assert!(t.bind_is_noop(Side::Sampled, 1, start, end, SH, 3));
        // Disjoint other image does not block the no-op.
        assert!(t.bind(Side::Sampled, 2, end, size, SH, 3).is_empty());
        assert!(t.bind_is_noop(Side::Storage, 1, start, end, SH, 2));
        // Overlapping sampled image blocks Storage no-op, not Sampled no-op.
        assert_eq!(t.bind(Side::Sampled, 3, start + 0x1000, size, SH, 3).len(), 1);
        assert!(t.bind_is_noop(Side::Sampled, 1, start, end, SH, 3));
        assert!(!t.bind_is_noop(Side::Storage, 1, start, end, SH, 2));
        // Overlapping written image (overlaps both key 1 and key 2) blocks Sampled no-op too.
        assert_eq!(t.bind(Side::Storage, 3, start + 0x1000, size, SH, 3).len(), 2);
        assert!(!t.bind_is_noop(Side::Sampled, 1, start, end, SH, 3));
    }

    #[test]
    fn concurrent_rwlock_reads_and_noop_binds_preserve_hazard_and_bloom_state() {
        let _serial = crate::test_serial::lock();
        let desc = ResourceDesc::sampled(42, 64, 64);
        let base = 0xf4_3000_0000u64;
        let stride = 0x10_0000u64;
        let rw_key = 0x2000_1001usize;
        let ro_key = 0x2000_1002usize;
        let frame = crate::frame::current();
        note_bind(Side::Storage, rw_key, base, &desc, "rw-init");
        note_bind(Side::Sampled, ro_key, base + stride, &desc, "ro-init");

        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for i in 0..2000usize {
                        assert_eq!(placed_owner_written(base, &desc), (rw_key, false));
                        assert_eq!(placed_owner(base, &desc), rw_key);
                        assert!(gpu_written(rw_key));
                        assert!(!gpu_written(ro_key));
                        if (t + i) % 3 == 0 {
                            // Repeat binds hit the read-lock fast path while frame is unchanged.
                            note_bind(Side::Sampled, ro_key, base + stride, &desc, "ro-rep");
                            if crate::frame::current() == frame {
                                note_bind(Side::Storage, rw_key, base, &desc, "rw-rep");
                            }
                        }
                    }
                });
            }
            s.spawn(|| {
                for k in 0..200usize {
                    let temp = 0x2000_2000 + k;
                    let addr = base + (2 + (k as u64 % 4)) * stride;
                    note_bind(Side::Storage, temp, addr, &desc, "temp");
                    assert!(gpu_written(temp));
                    forget(temp);
                }
            });
        });

        assert!(maybe_written(base) && gpu_written(rw_key));
        assert_eq!(placed_owner_written(base, &desc), (rw_key, false));
        forget(rw_key);
        forget(ro_key);
        assert!(!gpu_written(rw_key) && !maybe_written(base));
    }
}
