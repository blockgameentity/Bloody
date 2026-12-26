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

fn span_of_made(key: usize) -> Option<(u64, u64)> {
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
pub(super) fn uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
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
    // A mark set during the upload is judged once the upload is over.
    if super::dirty::is_dirty(key) && fill::running(key) {
        return false;
    }
    super::dirty::take_at(key, super::dirty::now_ms()) && !same_content(key)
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

/// The abandoned-dirty sweep: of the marks `abandoned` (key, last write frame) those whose memory
/// still holds what the image was made from are dropped (the image stays); the rest are answered
/// for retiring. A check costs a hash of the span, so at most [`ch::SWEEP_BUDGET_US`] is spent; a
/// mark not checked in time waits for the next sweep unless it is older than `FORCE_AGE_FRAMES`.
pub(super) fn sweep_abandoned(abandoned: Vec<(usize, u64, u64)>, frame: u64) -> Vec<usize> {
    use super::content_hash as ch;
    if !ch::enabled() {
        return abandoned.into_iter().map(|(k, _, _)| k).collect();
    }
    let t = std::time::Instant::now();
    let mut retire = Vec::new();
    for (key, last, seq) in abandoned {
        let over = t.elapsed().as_micros() as u64 >= ch::SWEEP_BUDGET_US;
        if over {
            if frame.saturating_sub(last) >= ch::FORCE_AGE_FRAMES {
                retire.push(key);
            } else {
                ch::ABANDONED_WAITING.fetch_add(1, Ordering::Relaxed);
            }
            continue;
        }
        let rec = hash_of_made(key);
        match rec.and_then(|(s, e, h)| ch::unchanged(s, e, h)) {
            Some(true) => {
                if !super::dirty::forget_if_quiet(key, seq) {
                    continue;
                }
                ch::ABANDONED_SAME.fetch_add(1, Ordering::Relaxed);
            }
            Some(false) => {
                ch::ABANDONED_DIFF.fetch_add(1, Ordering::Relaxed);
                retire.push(key);
            }
            None => retire.push(key),
        }
    }
    ch::ABANDONED_RETIRED.fetch_add(retire.len() as u64, Ordering::Relaxed);
    retire
}

/// Returns all dirty keys marked on or before `max_dirty_frame`
/// (abandoned remapped/overwritten textures).
pub(super) fn abandoned_dirty(max_dirty_frame: u64) -> Vec<(usize, u64, u64)> {
    super::dirty::abandoned_marks(max_dirty_frame)
}

/// Samples placed entries across `BY_KEY` shards starting at `cursor` until
/// at least `limit` entries are visited (or all shards are walked), returning
/// `(next_cursor, entries)` for unmapped-memory reclamation.
pub(super) fn sample_made_window(cursor: usize, limit: usize) -> (usize, Vec<(usize, u64, u64)>) {
    if limit == 0 {
        return (cursor % KEY_SHARDS, Vec::new());
    }
    let start_shard = cursor % KEY_SHARDS;
    let mut visited = 0usize;
    let mut out = Vec::with_capacity(limit.min(2048));
    let mut next_shard = start_shard;
    for step in 0..KEY_SHARDS {
        let idx = (start_shard + step) % KEY_SHARDS;
        next_shard = (idx + 1) % KEY_SHARDS;
        let shard = &BY_KEY[idx];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(map) = guard.as_ref() {
            visited = visited.saturating_add(map.len());
            for (&key, rec) in map {
                if rec.is_placed {
                    out.push((key, rec.start, rec.end));
                }
            }
        }
        if visited >= limit {
            break;
        }
    }
    (next_shard, out)
}

/// Returns all placed read-only keys tracked in `BY_KEY`.
pub(super) fn placed_readonly_keys() -> Vec<usize> {
    let est: usize = BY_KEY
        .iter()
        .map(|s| s.count.load(Ordering::Acquire))
        .sum();
    let mut out = Vec::with_capacity(est);
    for shard in &BY_KEY {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(map) = guard.as_ref() {
            for (&key, rec) in map {
                if rec.is_placed && !rec.writable {
                    out.push(key);
                }
            }
        }
    }
    out
}

/// Shrinks `BY_KEY` and `BUCKETS` shard backing maps if capacity far exceeds live entries.
pub(super) fn shrink() {
    for shard in &BY_KEY {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        if let Some(map) = shard.map.write().as_mut()
            && map.capacity() > map.len().saturating_mul(4).max(64)
        {
            map.shrink_to(map.len().saturating_mul(2).max(32));
        }
    }
    for shard in &BUCKETS {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        if let Some(map) = shard.map.write().as_mut()
            && map.capacity() > map.len().saturating_mul(4).max(16)
        {
            map.shrink_to(map.len().saturating_mul(2).max(8));
        }
    }
}

static MISSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a target handle that named no view record and logs the first few.
pub(crate) fn missed(handle: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let seen = MISSED.fetch_add(1, Relaxed) + 1;
    if seen <= 4 {
        let mut words = [0u32; 8];
        // SAFETY: the handle is a descriptor slot the title passed back (>= 128 bytes).
        if handle != 0 {
            unsafe { std::ptr::copy_nonoverlapping(handle as *const u32, words.as_mut_ptr(), 8) };
        }
        tracing::warn!(
            handle = format_args!("{handle:x}"),
            words = format_args!("{words:x?}"),
            "a target handle names no view record"
        );
    }
}

/// How many target handles resolved to no view record at all.
pub(crate) fn missed_count() -> u64 {
    MISSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Wrapper dropped after GPU retirement margin: clears Set 1 slots back to
/// the stand-in texture immediately before destroying `Target`'s `ImageView`s.
struct RetiredTarget(super::Target);

impl Drop for RetiredTarget {
    fn drop(&mut self) {
        super::twin_stencil::plane_gone(&self.0.image);
        let whole_raw = self.0.view.raw();
        let depth_raw = self.0.depth_view.as_ref().map(|v| v.raw());
        let stencil_raw = self.0.stencil_view.as_ref().map(|v| v.raw());
        for &slot in &self.0.bound_slots {
            crate::pipeline::vulkan::clear_sampled_slot_if(slot, whole_raw);
            if let Some(raw) = depth_raw {
                crate::pipeline::vulkan::clear_sampled_slot_if(slot, raw);
            }
            if let Some(raw) = stencil_raw {
                crate::pipeline::vulkan::clear_sampled_slot_if(slot, raw);
            }
            for &(_, _, ref view) in &self.0.firsts {
                crate::pipeline::vulkan::clear_sampled_slot_if(slot, view.raw());
            }
            for (key, view) in &self.0.shaped {
                if !key.2 {
                    crate::pipeline::vulkan::clear_sampled_slot_if(slot, view.raw());
                }
            }
            for &(_, storage, _, ref view) in &self.0.format_views {
                if !storage {
                    crate::pipeline::vulkan::clear_sampled_slot_if(slot, view.raw());
                }
            }
            for (_, view) in self.0.stencil_uav_twin.iter().flat_map(|t| &t.sampled) {
                crate::pipeline::vulkan::clear_sampled_slot_if(slot, view.raw());
            }
        }
        for &slot in &self.0.bound_storage_slots {
            crate::pipeline::vulkan::clear_storage_slot_if(slot, whole_raw);
            for &(_, _, ref view) in &self.0.firsts {
                crate::pipeline::vulkan::clear_storage_slot_if(slot, view.raw());
            }
            for (key, view) in &self.0.shaped {
                if key.2 {
                    crate::pipeline::vulkan::clear_storage_slot_if(slot, view.raw());
                }
            }
            for &(_, storage, _, ref view) in &self.0.format_views {
                if storage {
                    crate::pipeline::vulkan::clear_storage_slot_if(slot, view.raw());
                }
            }
            for twin in [&self.0.depth_uav_twin, &self.0.stencil_uav_twin].into_iter().flatten() {
                crate::pipeline::vulkan::clear_storage_slot_if(slot, twin.storage_float_view.raw());
                crate::pipeline::vulkan::clear_storage_slot_if(slot, twin.storage_uint_view.raw());
            }
        }
    }
}

/// Forgets the image for `key`, so the next bind makes a new one from the
/// memory as it is now. The old image may still be named by a list in flight,
/// so it is handed to `crate::remap` and freed once the GPU is past it.
pub(crate) fn span_of(key: usize) -> Option<(u64, u64)> {
    span_of_made(key)
}

pub(crate) fn retire(key: usize) {
    super::gpu_detile::wait_if_pending_owner(key);
    crate::hazard::forget(key);
    super::depth_twin::unregister_depth_uav_twin(key);
    UPLOADED.remove(key);
    if let Some(pk) = remove_made(key) {
        phys_cache::detach_va(&pk, key, false);
    }
    super::dirty::forget(key);
    super::DESCRIPTIONS.remove(key);
    super::mapped::forget_shadow(key);
    let target = TARGETS.remove(key);
    if let Some(target) = target {
        crate::pipeline::vulkan::forget_texture_slots(key);
        // Cached root tables may hold this texture's slots: stamp them again.
        crate::list::table_cache::bump_texture(key);
        crate::remap::retire(Box::new(RetiredTarget(target)));
    }
}

/// Updates `last_used_frame` on `key` when a cached descriptor or image is reused.
/// Returns whether `key` still has an image.
pub(crate) fn touch(key: usize) -> bool {
    let frame = crate::frame::current();
    TARGETS
        .with_ref(key, |target| {
            target.touch_frame(frame);
        })
        .is_some()
}

/// Records that Set 1 `slot` now holds `view_raw` belonging to `key`.
/// Returns `false` if `key` was already retired or replaced before binding.
pub(crate) fn note_bound_slot(key: usize, slot: u32, view_raw: u64) -> bool {
    match TARGETS.with_ref(key, |target| {
        if !target.owns_view(view_raw) {
            Some(false)
        } else if target.bound_slots.contains(&slot) {
            Some(true)
        } else {
            None
        }
    }) {
        Some(Some(res)) => return res,
        None => return false,
        Some(None) => {}
    }
    TARGETS
        .with_mut(key, |target| {
            if !target.owns_view(view_raw) {
                return false;
            }
            if !target.bound_slots.contains(&slot) {
                target.bound_slots.push(slot);
            }
            true
        })
        .unwrap_or(false)
}

/// Records that Set 2 `slot` now holds storage `view_raw` belonging to `key`.
/// Returns `false` if `key` was already retired or replaced before binding.
pub(crate) fn note_bound_storage_slot(key: usize, slot: u32, view_raw: u64) -> bool {
    match TARGETS.with_ref(key, |target| {
        if !target.owns_view(view_raw) {
            Some(false)
        } else if target.bound_storage_slots.contains(&slot) {
            Some(true)
        } else {
            None
        }
    }) {
        Some(Some(res)) => return res,
        None => return false,
        Some(None) => {}
    }
    TARGETS
        .with_mut(key, |target| {
            if !target.owns_view(view_raw) {
                return false;
            }
            if !target.bound_storage_slots.contains(&slot) {
                target.bound_storage_slots.push(slot);
            }
            true
        })
        .unwrap_or(false)
}

/// Retires all GPU/target state for a released `Resource` (`Box<Resource>`).
pub(crate) fn retire_resource(key: usize) {
    retire(key);
    super::shown::forget(key);
    super::mapped::forget_mapped(key);
    crate::list::map_readback::forget(key);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image a storage bind made GPU-written is not stale because title
    /// memory changed (its content is the GPU's); a plain one still is.
    #[test]
    fn a_gpu_written_image_is_not_stale_because_memory_changed() {
        let _serial = crate::test_serial::lock();
        use crate::hazard::{Side, note_bind, stale as hazard_stale};
        let desc = ResourceDesc::sampled(41, 64, 64);
        let (written, plain) = (0x7101usize, 0x7102usize);
        uploaded(written, 0x70_0000, 0x4000, &desc);
        uploaded(plain, 0x71_0000, 0x4000, &desc);
        note_bind(Side::Storage, written, 0x70_0000, &desc, "test");
        note_bind(Side::Sampled, written, 0x70_0000, &desc, "test");
        assert_eq!(memory_changed(0x70_0000, 0x70_0100), 1);
        assert_eq!(memory_changed(0x71_0000, 0x71_0100), 1);
        // Past the dirty quiet time (`target::dirty`, 40 ms): a mark is taken only once writes stop.
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(!hazard_stale(written), "the GPU wrote it: keep the image");
        assert!(hazard_stale(plain), "a CPU-made image is remade");
        crate::hazard::forget(written);
    }

    /// A change to memory an image was made from marks it once; a change
    /// beside it does not; a retired key is forgotten.
    #[test]
    fn a_change_marks_the_images_made_from_it_once() {
        let _serial = crate::test_serial::lock();
        let plain = ResourceDesc::sampled(41, 64, 64);
        uploaded(7, 0x1000, 0x1000, &plain);
        uploaded(8, 0x4000, 0x1000, &plain);
        assert_eq!(memory_changed(0x2000, 0x3000), 0, "beside both");
        assert!(!stale(7));
        assert_eq!(memory_changed(0x1800, 0x1900), 1);
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(stale(7), "marked");
        assert!(!stale(7), "taken once");
        assert!(!stale(8));
        retire(8);
        assert_eq!(
            memory_changed(0x4000, 0x5000),
            0,
            "retired: no longer made from it"
        );
    }

    /// A write that leaves the bytes as they were costs no remake; one that changes them does; a write
    /// landing after the check keeps its mark.
    #[test]
    fn a_rewrite_of_the_same_bytes_keeps_the_image() {
        let _serial = crate::test_serial::lock();
        let mut buf = vec![3u8; 0x4000];
        let start = buf.as_ptr() as u64;
        let end = start + 0x4000;
        let Some(hash) = crate::target::content_hash::of(start, end) else { return };
        let desc = ResourceDesc::sampled(41, 64, 64);
        let key = 0xC0DE_0001usize;
        uploaded(key, start, 0x4000, &desc);
        insert_made(key, start, end, None, true, false, Some(hash));
        assert_eq!(memory_changed(start, start + 0x100), 1);
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(!stale(key), "same bytes: the image stays");
        assert!(!crate::target::dirty::is_dirty(key), "and the mark is gone");
        buf[0x2000] = 9;
        assert_eq!(memory_changed(start, start + 0x3000), 1);
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(stale(key), "different bytes: made again");
        retire(key);
    }

    #[test]
    fn the_abandoned_sweep_drops_unchanged_marks_and_retires_changed_ones() {
        let _serial = crate::test_serial::lock();
        let mut buf = vec![5u8; 0x2000];
        let start = buf.as_ptr() as u64;
        let end = start + 0x2000;
        let Some(hash) = crate::target::content_hash::of(start, end) else { return };
        let (same, diff) = (0xC0DE_0002usize, 0xC0DE_0003usize);
        insert_made(same, start, end, None, true, false, Some(hash));
        insert_made(diff, start, end, None, true, false, Some(hash ^ 1));
        crate::target::dirty::mark_at([same, diff], 1, 1);
        let marks = abandoned_dirty(1);
        // A sweep spends a bounded time and leaves the rest of the marks for the next one, so on a loaded
        // machine one call may decide only one of the two: sweep until both are decided.
        let mut kept = Vec::new();
        while crate::target::dirty::is_dirty(same) || !kept.contains(&diff) {
            let left = marks.iter().filter(|m| !kept.contains(&m.0) && crate::target::dirty::is_dirty(m.0)).copied().collect::<Vec<_>>();
            assert!(!left.is_empty(), "a mark was dropped that should have been retired: {kept:?}");
            kept.extend(sweep_abandoned(left, 2));
        }
        assert!(kept.contains(&diff) && !kept.contains(&same));
        assert!(!crate::target::dirty::is_dirty(same));
        // A write between the read of the marks and the drop keeps the mark.
        crate::target::dirty::mark_at([diff], 3, 3);
        let (k, _, seq) = marks.into_iter().find(|m| m.0 == diff).unwrap();
        assert!(!crate::target::dirty::forget_if_quiet(k, seq));
        assert!(crate::target::dirty::is_dirty(diff));
        buf[0] = 0;
        retire(same);
        retire(diff);
        crate::target::dirty::forget(diff);
    }

    #[test]
    fn writable_phys_targets_ignore_writes_and_retire_on_remap() {
        let _serial = crate::test_serial::lock();
        let pk = PhysKey {
            backing: crate::phys::PhysBacking::Contiguous {
                backing: 9,
                offset: 0x20000,
            },
            desc: super::phys_cache::PhysDescKey::from_desc(&ResourceDesc::sampled(28, 128, 128).with_mips_and_flags(1, 1)),
        };
        track_writable_phys(99, 0x9000_0000, 0x1_0000, pk);
        // Content write does not mark writable target dirty for CPU re-upload.
        assert_eq!(memory_changed_kind(0x9000_0000, 0x9000_1000, true), 0);
        assert!(!stale(99));
        // Remap detaches/retires the writable entry cleanly without marking dirty.
        assert_eq!(memory_changed_kind(0x9000_0000, 0x9000_1000, false), 0);
        assert!(span_of_made(99).is_none());
    }

    #[test]
    fn overlapping_deduplicates_multi_bucket_textures() {
        let _serial = crate::test_serial::lock();
        let key = 0xBEEF_0042usize;
        // Spans 3 consecutive 4 MiB buckets (0x0040_0000..0x00C0_0000).
        insert_made(key, 0x0030_0000, 0x00D0_0000, None, true, false, None);
        // Re-inserting the exact same span must not duplicate bucket entries.
        insert_made(key, 0x0030_0000, 0x00D0_0000, None, true, false, Some(7));
        let hits = overlapping_made(0x0020_0000, 0x00E0_0000);
        assert_eq!(hits.iter().filter(|h| h.0 == key).count(), 1);
        assert_eq!(hash_of_made(key), Some((0x0030_0000, 0x00D0_0000, Some(7))));
        // Moving the span removes the old bucket entries cleanly.
        insert_made(key, 0x0130_0000, 0x0140_0000, None, true, false, Some(8));
        assert!(overlapping_made(0x0020_0000, 0x00E0_0000).iter().all(|h| h.0 != key));
        assert_eq!(overlapping_made(0x0130_0000, 0x0140_0000).iter().filter(|h| h.0 == key).count(), 1);
        retire(key);
        assert!(overlapping_made(0x0130_0000, 0x0140_0000).iter().all(|h| h.0 != key));
    }
}
