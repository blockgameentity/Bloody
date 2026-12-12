//! What a sampled image is made from: its title memory, detiled when the
//! description says it is tiled, and the book of which memory each image came
//! from, so a remap or a streamed write into that memory makes it again
//! (`crate::remap`).

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use parking_lot::{Mutex, RwLock};

use super::phys_cache::{self, PhysKey};
use super::{TARGETS, UPLOADED};
use crate::resource::ResourceDesc;

/// Mip 0 of a texture in title memory at `ptr`, as packed rows: the
/// description's swizzle detiled ([`crate::resource::texture_layout`]), or
/// `None` when the memory is already linear (or the layout is one this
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
        && mip.pitch == mip.width
        && mip.rows == mip.height
        && mip.depth <= 1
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
    layout
        .detile(tiled.as_ref(), 0, 0, &mut linear, row, depth_pitch)
        .inspect_err(|_| super::tex_modes::detile_failed(desc))
        .ok()?;
    Some(linear)
}

/// 4 MiB address buckets for O(1) overlap queries in [`memory_changed`].
const BUCKET_SHIFT: u32 = 22;

#[derive(Clone)]
struct MadeRecord {
    start: u64,
    end: u64,
    phys: Option<PhysKey>,
    is_placed: bool,
    writable: bool,
}

#[derive(Default)]
struct MadeIndex {
    by_key: HashMap<usize, MadeRecord>,
    buckets: HashMap<u64, Vec<(usize, u64, u64)>>,
}

impl MadeIndex {
    fn insert(
        &mut self,
        key: usize,
        start: u64,
        end: u64,
        phys: Option<PhysKey>,
        is_placed: bool,
        writable: bool,
    ) {
        if let Some(old) = self.by_key.insert(
            key,
            MadeRecord {
                start,
                end,
                phys: phys.clone(),
                is_placed,
                writable,
            },
        ) {
            self.remove_from_buckets(key, old.start, old.end);
            if let Some(old_pk) = old.phys
                && Some(&old_pk) != phys.as_ref()
            {
                phys_cache::detach_va(&old_pk, key, false);
            }
        }
        if end <= start {
            return;
        }
        let b0 = start >> BUCKET_SHIFT;
        let b1 = (end - 1) >> BUCKET_SHIFT;
        for b in b0..=b1 {
            self.buckets.entry(b).or_default().push((key, start, end));
        }
    }

    fn remove(&mut self, key: usize) -> Option<PhysKey> {
        if let Some(old) = self.by_key.remove(&key) {
            self.remove_from_buckets(key, old.start, old.end);
            return old.phys;
        }
        None
    }

    fn remove_from_buckets(&mut self, key: usize, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let b0 = start >> BUCKET_SHIFT;
        let b1 = (end - 1) >> BUCKET_SHIFT;
        for b in b0..=b1 {
            if let Some(list) = self.buckets.get_mut(&b) {
                list.retain(|&(k, _, _)| k != key);
                if list.is_empty() {
                    self.buckets.remove(&b);
                }
            }
        }
    }

    fn overlapping(&self, start: u64, end: u64) -> Vec<(usize, Option<PhysKey>, bool)> {
        if end <= start {
            return Vec::new();
        }
        let b0 = start >> BUCKET_SHIFT;
        let b1 = (end - 1) >> BUCKET_SHIFT;
        let mut hit = Vec::new();
        for b in b0..=b1 {
            if let Some(list) = self.buckets.get(&b) {
                for &(key, s, e) in list {
                    if s < end && start < e {
                        let rec = self.by_key.get(&key);
                        let phys = rec.and_then(|v| v.phys.clone());
                        let writable = rec.is_some_and(|v| v.writable);
                        hit.push((key, phys, writable));
                    }
                }
            }
        }
        hit
    }

    fn span_of(&self, key: usize) -> Option<(u64, u64)> {
        self.by_key.get(&key).map(|r| (r.start, r.end))
    }

    fn sample_window(&self, cursor: usize, limit: usize) -> (usize, Vec<(usize, u64, u64)>) {
        let len = self.by_key.len();
        if len == 0 || limit == 0 {
            return (0, Vec::new());
        }
        let start_idx = cursor % len;
        let take = limit.min(len);
        let mut out = Vec::with_capacity(take);
        for (&key, rec) in self.by_key.iter().skip(start_idx).take(take) {
            if rec.is_placed {
                out.push((key, rec.start, rec.end));
            }
        }
        if start_idx + take > len {
            let wrap = (start_idx + take) - len;
            for (&key, rec) in self.by_key.iter().take(wrap) {
                if rec.is_placed {
                    out.push((key, rec.start, rec.end));
                }
            }
        }
        ((start_idx + take) % len, out)
    }

    fn shrink(&mut self) {
        if self.by_key.capacity() > self.by_key.len().saturating_mul(4).max(4096) {
            self.by_key
                .shrink_to(self.by_key.len().saturating_mul(2).max(2048));
        }
        if self.buckets.capacity() > self.buckets.len().saturating_mul(4).max(1024) {
            self.buckets
                .shrink_to(self.buckets.len().saturating_mul(2).max(512));
        }
    }
}

/// The title memory each image in [`UPLOADED`] was made from, indexed by 4 MiB
/// buckets behind an `RwLock` so concurrent DirectStorage workers never
/// contend or O(N)-scan 40k textures in [`memory_changed`].
static MADE_FROM: std::sync::OnceLock<RwLock<MadeIndex>> = std::sync::OnceLock::new();

fn made_from() -> &'static RwLock<MadeIndex> {
    MADE_FROM.get_or_init(|| RwLock::new(MadeIndex::default()))
}

/// Keys whose memory changed since their image was made ([`stale`]), mapped to
/// the frame they were marked dirty.
static DIRTY: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// Whether [`DIRTY`] may hold anything: the bind path asks every time.
static ANY_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Lock-free bounding box of all ranges in [`MADE_FROM`].
static MADE_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static MADE_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes that the image for `key` was just filled from `start..start + len`.
#[cfg(test)]
pub(super) fn uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    uploaded_with_phys(key, start, len, desc, None, true);
}

/// Notes that the image for `key` was filled from `start..start + len`,
/// optionally backed by `phys` in `phys_cache`.
pub(super) fn uploaded_with_phys(
    key: usize,
    start: u64,
    len: u64,
    desc: &ResourceDesc,
    phys: Option<PhysKey>,
    is_placed: bool,
) {
    UPLOADED
        .lock()
        .get_or_insert_with(Default::default)
        .insert(key);
    // A texture the GPU writes is the GPU's: its memory is not what it
    // shows, and making it again from there would undo what was drawn (an
    // R8 target remade from memory every frame turned the picture black).
    if desc.gpu_writable() {
        return;
    }
    super::mapped::keep_shadow(key, start, len);
    let end = start.saturating_add(len);
    made_from()
        .write()
        .insert(key, start, end, phys, is_placed, false);
    MADE_MIN.fetch_min(start, Ordering::Release);
    MADE_MAX.fetch_max(end, Ordering::Release);
}

/// Tracks a `gpu_writable` title-address resource (`0x2000...` RT/UAV/DSV) in
/// [`MADE_FROM`] solely for VA-remap detachment of its `PhysCache` entry and
/// `Target` retirement (never marks it `DIRTY` for CPU re-upload).
pub(super) fn track_writable_phys(key: usize, start: u64, len: u64, phys: PhysKey) {
    let end = start.saturating_add(len);
    #[cfg(target_os = "linux")]
    crate::phys::clip::rt_backed(start, len);
    made_from()
        .write()
        .insert(key, start, end, Some(phys), false, true);
    MADE_MIN.fetch_min(start, Ordering::Release);
    MADE_MAX.fetch_max(end, Ordering::Release);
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
    let hit = made_from().read().overlapping(start, end);
    if hit.is_empty() {
        return 0;
    }
    let frame = crate::frame::current();
    let mut writable_remapped = Vec::new();
    let mut dirty_keys = Vec::new();
    for (key, phys, writable) in hit {
        if writable {
            if !content_changed {
                if let Some(ref pk) = phys {
                    phys_cache::detach_va(pk, key, false);
                }
                writable_remapped.push(key);
            }
            continue;
        }
        if let Some(ref pk) = phys {
            phys_cache::detach_va(pk, key, content_changed);
        }
        dirty_keys.push(key);
    }
    let added = if dirty_keys.is_empty() {
        0
    } else {
        let mut dirty = DIRTY.lock();
        let dirty = dirty.get_or_insert_with(Default::default);
        let before = dirty.len();
        for key in dirty_keys {
            dirty.entry(key).or_insert(frame);
        }
        ANY_DIRTY.store(true, Ordering::Release);
        (dirty.len() - before) as u64
    };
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
    ANY_DIRTY.load(Ordering::Acquire) && DIRTY.lock().as_ref().is_some_and(|s| s.contains_key(&key))
}

/// Whether the image for `key` has to be made again: its memory changed
/// ([`memory_changed`]). Taken: answering yes clears the mark.
pub(crate) fn stale(key: usize) -> bool {
    if !ANY_DIRTY.load(Ordering::Acquire) {
        return false;
    }
    let mut dirty = DIRTY.lock();
    let Some(set) = dirty.as_mut() else {
        return false;
    };
    let was = set.remove(&key).is_some();
    if set.is_empty() {
        ANY_DIRTY.store(false, Ordering::Release);
    }
    was
}

/// Returns all dirty keys marked on or before `max_dirty_frame`
/// (abandoned remapped/overwritten textures).
pub(super) fn abandoned_dirty(max_dirty_frame: u64) -> Vec<usize> {
    if !ANY_DIRTY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let dirty = DIRTY.lock();
    let Some(map) = dirty.as_ref() else {
        return Vec::new();
    };
    map.iter()
        .filter(|&(_, &marked_at)| marked_at <= max_dirty_frame)
        .map(|(&k, _)| k)
        .collect()
}

/// Samples up to `limit` placed entries in `MADE_FROM` starting at `cursor`
/// and returns `(next_cursor, entries)` for unmapped-memory reclamation.
pub(super) fn sample_made_window(cursor: usize, limit: usize) -> (usize, Vec<(usize, u64, u64)>) {
    made_from().read().sample_window(cursor, limit)
}

/// Shrinks `MADE_FROM` backing maps if their capacity far exceeds live entries.
pub(super) fn shrink() {
    made_from().write().shrink();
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
    made_from().read().span_of(key)
}

pub(crate) fn retire(key: usize) {
    crate::hazard::forget(key);
    super::depth_twin::unregister_depth_uav_twin(key);
    UPLOADED.lock().as_mut().map(|set| set.remove(&key));
    if let Some(pk) = made_from().write().remove(key) {
        phys_cache::detach_va(&pk, key, false);
    }
    if ANY_DIRTY.load(Ordering::Acquire)
        && let Some(dirty) = DIRTY.lock().as_mut()
    {
        dirty.remove(&key);
        if dirty.is_empty() {
            ANY_DIRTY.store(false, Ordering::Release);
        }
    }
    if let Some(descriptions) = super::DESCRIPTIONS.lock().as_mut() {
        descriptions.remove(&key);
    }
    super::mapped::forget_shadow(key);
    let target = TARGETS
        .lock()
        .as_mut()
        .and_then(|targets| targets.remove(&key));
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
    if let Some(target) = TARGETS.lock().as_ref().and_then(|t| t.get(&key)) {
        target.last_used_frame.store(crate::frame::current(), Ordering::Relaxed);
        return true;
    }
    false
}

/// Records that Set 1 `slot` now holds `view_raw` belonging to `key`.
/// Returns `false` if `key` was already retired or replaced before binding.
pub(crate) fn note_bound_slot(key: usize, slot: u32, view_raw: u64) -> bool {
    let mut targets = TARGETS.lock();
    let Some(target) = targets.as_mut().and_then(|t| t.get_mut(&key)) else {
        return false;
    };
    if !target.owns_view(view_raw) {
        return false;
    }
    if !target.bound_slots.contains(&slot) {
        target.bound_slots.push(slot);
    }
    true
}

/// Records that Set 2 `slot` now holds storage `view_raw` belonging to `key`.
/// Returns `false` if `key` was already retired or replaced before binding.
pub(crate) fn note_bound_storage_slot(key: usize, slot: u32, view_raw: u64) -> bool {
    let mut targets = TARGETS.lock();
    let Some(target) = targets.as_mut().and_then(|t| t.get_mut(&key)) else {
        return false;
    };
    if !target.owns_view(view_raw) {
        return false;
    }
    if !target.bound_storage_slots.contains(&slot) {
        target.bound_storage_slots.push(slot);
    }
    true
}

/// Retires all GPU/target state for a released `Resource` (`Box<Resource>`).
pub(crate) fn retire_resource(key: usize) {
    retire(key);
    super::shown::forget(key);
    super::mapped::forget_mapped(key);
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
        assert!(made_from().read().by_key.get(&99).is_none());
    }
}
