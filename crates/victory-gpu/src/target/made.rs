//! What a sampled image is made from: its title memory, detiled when the
//! description says it is tiled, and the book of which memory each image came
//! from, so a remap or a streamed write into that memory makes it again
//! (`crate::remap`).

use std::sync::atomic::Ordering;

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};

use super::phys_cache::{self, PhysKey};
use super::{TARGETS, UPLOADED};
use crate::resource::ResourceDesc;

mod retire;
pub(crate) use retire::{missed, missed_count, note_bound_slot, note_bound_storage_slot, retire, retire_resource, span_of, touch};
mod sweep;
pub(super) use sweep::{abandoned_dirty, placed_readonly_keys, sample_made_window, shrink, sweep_abandoned};

/// Mip 0 of a texture in title memory at `ptr`, as packed rows: the
/// description's swizzle detiled ([`crate::resource::texture_layout`]), or
/// `None` when the memory already starts with those rows (or the layout is one this
/// cannot walk), in which case the bytes are uploaded as they are.
///
/// A texture the title streams into its tiled heap is in the console's
/// swizzle (`SW_4KB_S` unless the description says otherwise); uploaded as
/// linear rows its icons were streaks of every fourth texel.
pub(super) fn linear_mip0(ptr: *const u8, desc: &ResourceDesc, needed: u64) -> Option<Vec<u8>> {
    let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1)?;
    let layout = &texture.planes[0].layout;
    let mip = layout.mips.first()?;
    if layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
        && super::detile::starts_packed(layout)
    {
        return None;
    }
    let end = crate::resource::readable_end(ptr as u64)?;
    if (ptr as u64).saturating_add(texture.size) > end {
        return None;
    }
    crate::counters::memory::read(
        crate::counters::memory::Reader::Detile,
        ptr as u64,
        texture.size,
    );
    let row = mip.width as usize * layout.desc.element_bytes as usize;
    let depth_pitch = row * mip.height as usize;
    let total = depth_pitch * mip.depth as usize;
    if total as u64 != needed {
        return None;
    }
    // SAFETY: the texture's whole layout lies in readable memory (checked).
    let raw_tiled = unsafe { std::slice::from_raw_parts(ptr, texture.size as usize) };
    // Pull WC/UC source sequentially via AVX2 MOVNTDQA before random tiled reads.
    let tiled = super::detile::pull_if_wc(ptr as u64, raw_tiled);
    let mut linear = vec![0u8; total];
    super::detile::detile_into(layout, tiled.as_ref(), 0, 0, &mut linear, row, depth_pitch)
        .inspect_err(|_| super::tex_modes::detile_failed(desc))
        .ok()?;
    Some(linear)
}

#[path = "made_fill.rs"]
mod fill;
#[path = "made_copied.rs"]
pub(super) mod copied;
#[cfg(test)]
pub(super) use fill::uploaded_with_phys;
pub(super) use fill::{detach_if_rewritten, filled_with_phys, filling, reused_with_phys};

/// 4 MiB address buckets for O(1) overlap queries in [`memory_changed`].
const BUCKET_SHIFT: u32 = 22;
const KEY_SHARDS: usize = 64;
const BUCKET_SHARDS: usize = 64;

#[inline]
fn key_shard_idx(key: usize) -> usize {
    let mut x = key as u64 >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    ((x ^ (x >> 33)) as usize) & (KEY_SHARDS - 1)
}

#[inline]
fn bucket_shard_idx(bucket: u64) -> usize {
    (bucket.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize & (BUCKET_SHARDS - 1)
}

#[derive(Clone)]
struct MadeRecord {
    start: u64,
    end: u64,
    phys: Option<PhysKey>,
    is_placed: bool,
    writable: bool,
    /// xxh3 of `start..end` when the image was made (`content_hash`).
    hash: Option<u64>,
    /// The upload that is filling the image now (`fill`), `0` = none.
    filling: u64,
    /// The GPU copied into the image since it was filled (`copied`).
    copied: bool,
}

#[repr(align(64))]
struct KeyShard {
    map: RwLock<Option<FxHashMap<usize, MadeRecord>>>,
    count: std::sync::atomic::AtomicUsize,
}

impl KeyShard {
    const fn new() -> Self {
        Self {
            map: RwLock::new(None),
            count: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

#[repr(align(64))]
struct BucketShard {
    map: RwLock<Option<FxHashMap<u64, Vec<(usize, u64, u64)>>>>,
    count: std::sync::atomic::AtomicUsize,
}

impl BucketShard {
    const fn new() -> Self {
        Self {
            map: RwLock::new(None),
            count: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

/// The title memory each image in [`UPLOADED`] was made from, split into 64
/// key shards and 64 4-MiB-bucket shards so concurrent `tex-make` uploads,
/// `retire` calls, and `memory_changed` queries never contend on one global
/// write lock or nest `MADE_FROM` -> `PHYS_IMAGES` locks.
static BY_KEY: [KeyShard; KEY_SHARDS] = [const { KeyShard::new() }; KEY_SHARDS];
static BUCKETS: [BucketShard; BUCKET_SHARDS] = [const { BucketShard::new() }; BUCKET_SHARDS];

/// Lock-free bounding box of all ranges in [`BY_KEY`] / [`BUCKETS`].
static MADE_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static MADE_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn add_to_buckets(key: usize, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let b0 = start >> BUCKET_SHIFT;
    let b1 = (end - 1) >> BUCKET_SHIFT;
    for b in b0..=b1 {
        let shard = &BUCKETS[bucket_shard_idx(b)];
        let mut guard = shard.map.write();
        let map = guard.get_or_insert_with(FxHashMap::default);
        let list = map.entry(b).or_default();
        list.push((key, start, end));
        shard.count.store(map.len(), Ordering::Release);
    }
}

fn remove_exact_from_buckets(key: usize, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let b0 = start >> BUCKET_SHIFT;
    let b1 = (end - 1) >> BUCKET_SHIFT;
    for b in b0..=b1 {
        let shard = &BUCKETS[bucket_shard_idx(b)];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut guard = shard.map.write();
        if let Some(map) = guard.as_mut()
            && let Some(list) = map.get_mut(&b)
        {
            list.retain(|&(k, s, e)| !(k == key && s == start && e == end));
            if list.is_empty() {
                map.remove(&b);
                shard.count.store(map.len(), Ordering::Release);
            }
        }
    }
}

fn insert_made(
    key: usize,
    start: u64,
    end: u64,
    phys: Option<PhysKey>,
    is_placed: bool,
    writable: bool,
    hash: Option<u64>,
) {
    insert_made_with(key, start, end, phys, is_placed, writable, |_| (hash, 0));
}

/// [`insert_made`] with the hash and the running upload chosen from the record that was there.
fn insert_made_with(
    key: usize,
    start: u64,
    end: u64,
    phys: Option<PhysKey>,
    is_placed: bool,
    writable: bool,
    state: impl FnOnce(Option<&MadeRecord>) -> (Option<u64>, u64),
) {
    // Update the lock-free bounding box before publishing into `BY_KEY`/`BUCKETS`
    // so concurrent `memory_changed` queries never skip a newly inserted span.
    if start < MADE_MIN.load(Ordering::Acquire) {
        MADE_MIN.fetch_min(start, Ordering::Release);
    }
    if end > MADE_MAX.load(Ordering::Acquire) {
        MADE_MAX.fetch_max(end, Ordering::Release);
    }
    let detach_old = {
        let shard = &BY_KEY[key_shard_idx(key)];
        let mut guard = shard.map.write();
        let map = guard.get_or_insert_with(FxHashMap::default);
        let (hash, filling) = state(map.get(&key));
        // A record made anew without a fill is of the same image: `reused_with_phys` found the key's own again.
        let copied = filling == 0 && map.get(&key).is_some_and(|r| r.copied && r.start == start && r.end == end);
        let prev = map.insert(
            key,
            MadeRecord {
                start,
                end,
                phys: phys.clone(),
                is_placed,
                writable,
                hash,
                filling,
                copied,
            },
        );
        if prev.is_none() {
            shard.count.fetch_add(1, Ordering::Release);
        }
        // Strict lock order: `BY_KEY[key]` -> `BUCKETS[bucket]`.
        // Holding `BY_KEY` across bucket updates prevents races where a
        // concurrent `remove_made` runs between `BY_KEY` and `BUCKETS` updates.
        if let Some(old_rec) = prev {
            if old_rec.start != start || old_rec.end != end {
                remove_exact_from_buckets(key, old_rec.start, old_rec.end);
                add_to_buckets(key, start, end);
            }
            old_rec.phys.filter(|old_pk| Some(old_pk) != phys.as_ref())
        } else {
            add_to_buckets(key, start, end);
            None
        }
    };
    // Always detach outside `BY_KEY` and `BUCKETS` locks.
    if let Some(old_pk) = detach_old {
        phys_cache::detach_va(&old_pk, key, false);
    }
}

fn remove_made(key: usize) -> Option<PhysKey> {
    let shard = &BY_KEY[key_shard_idx(key)];
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let old = {
        let mut guard = shard.map.write();
        let prev = guard.as_mut().and_then(|m| m.remove(&key))?;
        shard.count.fetch_sub(1, Ordering::Release);
        // Strict lock order: `BY_KEY[key]` -> `BUCKETS[bucket]`.
        remove_exact_from_buckets(key, prev.start, prev.end);
        prev
    };
    old.phys
}

fn overlapping_made(start: u64, end: u64) -> Vec<(usize, Option<PhysKey>, bool, u64, u64)> {
    if end <= start {
        return Vec::new();
    }
    let b0 = start >> BUCKET_SHIFT;
    let b1 = (end - 1) >> BUCKET_SHIFT;
    let mut candidates = Vec::new();
    let mut seen: Option<FxHashSet<usize>> = (b1 > b0).then(FxHashSet::default);
    for b in b0..=b1 {
        let shard = &BUCKETS[bucket_shard_idx(b)];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(list) = guard.as_ref().and_then(|m| m.get(&b)) {
            for &(key, s, e) in list {
                if s < end && start < e {
                    if let Some(set) = seen.as_mut()
                        && !set.insert(key)
                    {
                        continue;
                    }
                    candidates.push(key);
                }
            }
        }
    }
    // All `BUCKETS` guards are dropped before acquiring any `BY_KEY` guard.
    let mut hit = Vec::with_capacity(candidates.len());
    for key in candidates {
        let shard = &BY_KEY[key_shard_idx(key)];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        let Some(rec) = guard.as_ref().and_then(|m| m.get(&key)) else {
            continue;
        };
        if rec.start < end && start < rec.end {
            hit.push((key, rec.phys.clone(), rec.writable, rec.start, rec.end));
        }
    }
    hit
}

fn hash_of_made(key: usize) -> Option<(u64, u64, Option<u64>)> {
    let shard = &BY_KEY[key_shard_idx(key)];
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    shard
        .map
        .read()
        .as_ref()
        .and_then(|m| m.get(&key).map(|r| (r.start, r.end, r.hash)))
}

/// The `phys_cache` key the image of `key` was noted under.
pub(super) fn phys_of_made(key: usize) -> Option<PhysKey> {
    let shard = &BY_KEY[key_shard_idx(key)];
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    shard.map.read().as_ref().and_then(|m| m.get(&key).and_then(|r| r.phys.clone()))
}

pub(super) fn span_of_made(key: usize) -> Option<(u64, u64)> {
    let shard = &BY_KEY[key_shard_idx(key)];
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    shard
        .map
        .read()
        .as_ref()
        .and_then(|m| m.get(&key).map(|r| (r.start, r.end)))
}

/// Notes that the image for `key` was just filled from `start..start + len`.
#[cfg(test)]
pub(crate) fn uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    uploaded_with_phys(key, start, len, desc, None, true);
}

/// The books of an image that shows memory `start..start + len`, but for its record
/// ([`insert_made`]): `false` when the GPU writes it and it gets none.
fn note_shown(key: usize, start: u64, len: u64, desc: &ResourceDesc, is_placed: bool) -> bool {
    UPLOADED.insert(key);
    super::dirty::note_made(key);
    // A texture the GPU writes is the GPU's: its memory is not what it
    // shows, and making it again from there would undo what was drawn (an
    // R8 target remade from memory every frame turned the picture black).
    if desc.gpu_writable() {
        return false;
    }
    if is_placed {
        super::readonly_cap::note_reopened(key, crate::frame::current());
    }
    crate::phys::census_use::note(start, len, crate::phys::census_use::TEXTURE);
    if !crate::pipeline::placed_volatile::ordered() {
        super::mapped::keep_shadow(key, start, len, desc);
    }
    true
}

/// Tracks a `gpu_writable` title-address resource (`0x2000...` RT/UAV/DSV) in
/// [`BY_KEY`] / [`BUCKETS`] solely for VA-remap detachment of its `PhysCache`
/// entry and `Target` retirement (never marks it `DIRTY` for CPU re-upload).
pub(super) fn track_writable_phys(key: usize, start: u64, len: u64, phys: PhysKey) {
    let end = start.saturating_add(len);
    #[cfg(target_os = "linux")]
    crate::phys::clip::rt_backed(start, len);
    crate::phys::census_use::note(start, len, crate::phys::census_use::TARGET);
    insert_made(key, start, end, Some(phys), false, true, None);
}

/// The bytes a texture's image is read from: its whole layout when it is
/// tiled (detiling walks all of it), else mip 0.
pub(super) fn span(desc: &ResourceDesc, needed: u64) -> u64 {
    crate::resource::texture_layout(desc).map_or(needed, |t| t.size.max(needed))
}

/// Marks every image made from memory overlapping `start..end`, so its next
/// bind makes it again; answers how many were marked.
pub(crate) fn memory_changed(start: u64, end: u64) -> u64 {
    memory_changed_kind(start, end, true)
}

/// Like [`memory_changed`], distinguishing content writes (`content_changed = true`,
/// which also invalidates shared physical-backing cache entries) from VA remaps.
pub(crate) fn memory_changed_kind(start: u64, end: u64, content_changed: bool) -> u64 {
    if end <= MADE_MIN.load(Ordering::Acquire) || start >= MADE_MAX.load(Ordering::Acquire) {
        return 0;
    }
    let hit = overlapping_made(start, end);
    if hit.is_empty() {
        return 0;
    }
    let frame = crate::frame::current();
    let mut writable_remapped = Vec::new();
    let mut detach = Vec::new();
    let mut dirty_keys = Vec::new();
    for (key, phys, writable, s, e) in hit {
        if writable {
            if !content_changed {
                if let Some(ref pk) = phys {
                    phys_cache::detach_va(pk, key, false);
                }
                writable_remapped.push(key);
            }
            continue;
        }
        if let Some(pk) = phys {
            detach.push((pk, key));
        }
        super::content_hash::cause(content_changed, start, end, s, e);
        dirty_keys.push(key);
    }
    let added = if dirty_keys.is_empty() {
        0
    } else {
        super::dirty::mark_at(dirty_keys, frame, super::dirty::now_ms())
    };
    // After the marks: a maker records its image, then looks for a mark (`fill::detach_if_rewritten`),
    // so either it sees the mark or this sees its entry.
    for (pk, key) in detach {
        phys_cache::detach_va(&pk, key, content_changed);
    }
    if !writable_remapped.is_empty() {
        writable_remapped.sort_unstable();
        writable_remapped.dedup();
        for key in writable_remapped {
            crate::hazard::retiring(key, crate::hazard::Reason::Remap);
            retire(key);
        }
    }
    added
}

/// [`stale`] without taking the mark (the shared table cache asks once a frame).
pub(crate) fn is_dirty(key: usize) -> bool {
    super::dirty::is_dirty(key)
}

/// Snapshot of the lock-free dirty filter for read-only Blood SIMD checks: `(any, filter_on, bits_ptr)`.
#[inline]
pub(crate) fn dirty_snapshot() -> (bool, bool, *const u64) {
    super::dirty::snapshot()
}

/// Pulls in the filter word [`is_dirty`] reads for `key` (a table scan's prefetch).
#[inline]
pub(crate) fn prefetch_dirty(key: usize) {
    super::dirty::prefetch(key);
}

/// Whether the image for `key` has to be made again: its memory changed
/// ([`memory_changed`]). Taken: answering yes clears the mark.
pub(crate) fn stale(key: usize) -> bool {
    stale_at(key, super::dirty::now_ms())
}

/// [`stale`] however young the write is: a program is about to read the image that will not ask again.
pub(super) fn stale_now(key: usize) -> bool {
    stale_at(key, u64::MAX)
}

fn stale_at(key: usize, now: u64) -> bool {
    // A mark set during the upload is judged once the upload is over.
    if super::dirty::is_dirty(key) && fill::running(key) {
        return false;
    }
    let stale = super::dirty::take_at(key, now) && !same_content(key);
    if stale {
        copied::note_stale(key);
    }
    stale
}

/// Whether an upload into the image of `key` is running.
pub(super) fn is_filling(key: usize) -> bool {
    fill::running(key)
}

/// Whether the memory of `key` is known to hold other bytes than its image was made from.
pub(super) fn differs(key: usize) -> bool {
    super::content_hash::enabled() && hash_of_made(key).is_some_and(|(s, e, h)| super::content_hash::unchanged(s, e, h) == Some(false))
}

/// Whether `key`'s image is known to show its memory as it is now.
pub(crate) fn shows_memory(key: usize) -> bool {
    let same = || hash_of_made(key).is_some_and(|(s, e, h)| super::content_hash::unchanged(s, e, h) == Some(true));
    super::content_hash::enabled() && !is_filling(key) && !super::dirty::is_dirty(key) && same() && !super::dirty::is_dirty(key)
}

/// Whether the memory image `key` was made from still holds the bytes it was made from
/// (`content_hash`); the caller already cleared the mark.
fn same_content(key: usize) -> bool {
    use super::content_hash as ch;
    if !ch::enabled() {
        return false;
    }
    let Some((s, e, h)) = hash_of_made(key) else { return false };
    let same = ch::unchanged(s, e, h);
    match same {
        Some(true) => ch::SAME.fetch_add(1, Ordering::Relaxed),
        Some(false) => ch::DIFF.fetch_add(1, Ordering::Relaxed),
        None => ch::UNHASHED.fetch_add(1, Ordering::Relaxed),
    };
    same == Some(true)
}

#[cfg(test)]
mod tests;
