//! Physical-backing deduplication for aliased title textures.
//!
//! The title maps the same physical pages (`memfd` backing + offset) at
//! multiple virtual addresses (`XMemMapPhysicalPages`, `CopyPageMappingsBatchX`).
//! Sharing the underlying `VkImage` (`Arc<TrackedImage>`) across active or
//! sequentially remapped aliases avoids duplicate VRAM allocations, detile
//! dispatches, and staging uploads for both `View::Placed` and `Resource`
//! textures.

use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Once, Weak};

use parking_lot::RwLock;
use rustc_hash::FxHashMap as HashMap;
use smallvec::SmallVec;
use victory_vulkan::image::{Image, Memory};

use crate::resource::ResourceDesc;

/// A reference-counted `Image` whose lifetime drives `image.live` counters.
pub(crate) struct TrackedImage {
    pub(crate) image: Arc<Image>,
    pub(crate) mip0_bytes: u64,
    pub(crate) vram_bytes: u64,
    /// Hash of the title memory it was filled from, `0` = not noted (`shared_bytes`).
    pub(super) bytes: AtomicU64,
    /// A copy on the GPU wrote it since it was last filled from memory (`mapped::gpu_writes`).
    pub(super) gpu_wrote: AtomicBool,
}

impl TrackedImage {
    pub(crate) fn new(image: Image, mip0_bytes: u64) -> Arc<Self> {
        let vram_bytes = estimate_vram_bytes(&image, mip0_bytes);
        crate::counters::image_made(mip0_bytes);
        Arc::new(Self {
            image: Arc::new(image),
            mip0_bytes,
            vram_bytes,
            bytes: AtomicU64::new(0),
            gpu_wrote: AtomicBool::new(false),
        })
    }
}

impl Deref for TrackedImage {
    type Target = Image;
    fn deref(&self) -> &Self::Target {
        &self.image
    }
}

impl Drop for TrackedImage {
    fn drop(&mut self) {
        crate::counters::image_gone(self.mip0_bytes);
    }
}

/// Estimates actual VRAM footprint: exact block placement size when in a shared
/// 256 MiB block, or full mip-chain * layers size for dedicated allocations.
pub(crate) fn estimate_vram_bytes(image: &Image, mip0_bytes: u64) -> u64 {
    match image.memory() {
        Memory::Block(placed) => placed.size,
        Memory::Dedicated(_) => {
            let d = image.description();
            let mut total = 0u64;
            for m in 0..d.mip_levels() {
                let w = (d.width >> m).max(1);
                let h = (d.height >> m).max(1);
                let depth = d.mip_depth(m);
                total = total.saturating_add(
                    victory_vulkan::upload::byte_size_3d(d.format, w, h, depth).unwrap_or(0),
                );
            }
            total.saturating_mul(u64::from(d.array_layers())).max(mip0_bytes)
        }
    }
}

/// Canonical texture-shaping description for [`PhysKey`], ignoring `alignment`,
/// `sample_quality`, and console metadata flags that do not affect the Vulkan
/// image or tiled layout.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PhysDescKey {
    pub(crate) dimension: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth_or_array_size: u16,
    pub(crate) mip_levels: u16,
    pub(crate) format: u32,
    pub(crate) sample_count: u32,
    pub(crate) layout: u32,
    pub(crate) writable_flags: u32,
}

impl PhysDescKey {
    pub(crate) fn from_desc(desc: &ResourceDesc) -> Self {
        let (dimension, width, height, depth_or_array_size, mip_levels, format, sample_count, layout, writable_flags) =
            desc.phys_signature();
        Self {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            format,
            sample_count,
            layout,
            writable_flags,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PhysKey {
    pub(crate) backing: crate::phys::PhysBacking,
    pub(crate) desc: PhysDescKey,
}

struct Entry<T> {
    item: Weak<T>,
    from: u32,
    mip_shift: u32,
    shader_read_only: bool,
    span: u64,
}

pub(crate) struct PhysCache<T> {
    // Weak ownership alone decides liveness. A VA set never governed eviction:
    // an unmapped image may still serve a remap until GPU retirement.
    entries: HashMap<Arc<PhysKey>, Entry<T>>,
    // One shared key per entry. Most pages have just one texture.
    by_page: HashMap<(u64, u64), SmallVec<[Arc<PhysKey>; 1]>>,
}

impl<T> Default for PhysCache<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            by_page: HashMap::default(),
        }
    }
}

impl<T> PhysCache<T> {
    fn index_key(&mut self, key: &Arc<PhysKey>, span: u64) {
        key.backing.for_each_page(span, |page| {
            let list = self.by_page.entry(page).or_default();
            if !list.iter().any(|k| Arc::ptr_eq(k, key)) {
                list.push(key.clone());
            }
        });
    }

    fn unindex_key(&mut self, key: &Arc<PhysKey>, span: u64) {
        key.backing.for_each_page(span, |page| {
            if let Some(list) = self.by_page.get_mut(&page) {
                list.retain(|k| !Arc::ptr_eq(k, key));
                if list.is_empty() {
                    self.by_page.remove(&page);
                }
            }
        });
    }

    fn remove_entry(&mut self, key: &PhysKey) -> Option<bool> {
        let (stored, old) = self.entries.remove_entry(key)?;
        self.unindex_key(&stored, old.span);
        Some(old.shader_read_only)
    }

    // Ok(None) is the common miss. Only a dead weak reference needs a writer.
    #[cfg(test)]
    fn probe(
        &self,
        key: &PhysKey,
        base: u32,
        want_read_only: Option<bool>,
    ) -> Result<Option<(Arc<T>, u32, u32, bool)>, ()> {
        match self.probe_detailed(key, base, want_read_only) {
            ProbeResult::Hit(h) => Ok(Some(h)),
            ProbeResult::Dead => Err(()),
            ProbeResult::Absent | ProbeResult::RoMismatch | ProbeResult::FromTooHigh => Ok(None),
        }
    }

    fn probe_detailed(
        &self,
        key: &PhysKey,
        base: u32,
        want_read_only: Option<bool>,
    ) -> ProbeResult<T> {
        let Some(entry) = self.entries.get(key) else {
            return ProbeResult::Absent;
        };
        if want_read_only.is_some_and(|w| w != entry.shader_read_only) {
            return ProbeResult::RoMismatch;
        }
        if entry.from > base {
            return ProbeResult::FromTooHigh;
        }
        match entry.item.upgrade() {
            Some(item) => ProbeResult::Hit((item, entry.from, entry.mip_shift, entry.shader_read_only)),
            None => ProbeResult::Dead,
        }
    }

    #[inline]
    fn would_skip_record(&self, key: &PhysKey, from: u32, shader_read_only: bool) -> bool {
        self.entries.get(key).is_some_and(|existing| {
            existing.from <= from
                && existing.shader_read_only == shader_read_only
                && existing.item.strong_count() > 0
        })
    }

    #[inline]
    fn would_detach(&self, key: &PhysKey, content_changed: bool) -> bool {
        self.entries
            .get(key)
            .is_some_and(|e| content_changed || e.item.strong_count() == 0)
    }

    #[inline]
    fn has_any_page(&self, pages: &[(u64, u64)]) -> bool {
        pages.iter().any(|p| self.by_page.contains_key(p))
    }

    pub(crate) fn record(
        &mut self,
        key: PhysKey,
        item: &Arc<T>,
        from: u32,
        mip_shift: u32,
        _va_key: usize,
        shader_read_only: bool,
        span: u64,
    ) {
        if let Some(existing) = self.entries.get(&key) {
            if existing.from <= from
                && existing.shader_read_only == shader_read_only
                && existing.item.strong_count() > 0
            {
                return;
            }
            self.remove_entry(&key);
        }
        let key = Arc::new(key);
        self.entries.insert(
            key.clone(),
            Entry {
                item: Arc::downgrade(item),
                from,
                mip_shift,
                shader_read_only,
                span,
            },
        );
        self.index_key(&key, span);
    }

    pub(crate) fn detach_va(&mut self, key: &PhysKey, _va_key: usize, content_changed: bool) {
        if self.would_detach(key, content_changed) {
            let _ = self.remove_entry(key);
        }
    }

    fn names(&self, key: &PhysKey, item: &Arc<T>) -> bool {
        self.entries.get(key).is_some_and(|e| std::ptr::eq(e.item.as_ptr(), Arc::as_ptr(item)))
    }

    /// Removes `key`'s entry if it still names `item`, not an image another address made since.
    fn drop_image(&mut self, key: &PhysKey, item: &Arc<T>) {
        if self.names(key, item) {
            let _ = self.remove_entry(key);
        }
    }

    pub(crate) fn invalidate_pages(&mut self, pages: &[(u64, u64)]) -> (u64, u64) {
        // Drain each page once. Removing an entry unlinks it from all
        // remaining pages, including aliases later in this same write.
        let mut removed_ro = 0u64;
        let mut removed_rw = 0u64;
        for page in pages {
            if let Some(keys) = self.by_page.remove(page) {
                for key in keys {
                    if let Some(is_ro) = self.remove_entry(&key) {
                        if is_ro {
                            removed_ro += 1;
                        } else {
                            removed_rw += 1;
                        }
                    }
                }
            }
        }
        (removed_ro, removed_rw)
    }

    pub(crate) fn prune_dead(&mut self) {
        let dead: Vec<Arc<PhysKey>> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.item.strong_count() == 0)
            .map(|(k, _)| k.clone())
            .collect();
        for k in dead {
            let _ = self.remove_entry(&k);
        }
        if self.entries.capacity() > self.entries.len().saturating_mul(4).max(1024) {
            self.entries
                .shrink_to(self.entries.len().saturating_mul(2).max(512));
        }
        if self.by_page.capacity() > self.by_page.len().saturating_mul(4).max(1024) {
            self.by_page
                .shrink_to(self.by_page.len().saturating_mul(2).max(512));
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

enum ProbeResult<T> {
    Hit((Arc<T>, u32, u32, bool)),
    Absent,
    RoMismatch,
    FromTooHigh,
    Dead,
}

static PHYS_IMAGES: RwLock<Option<PhysCache<TrackedImage>>> = RwLock::new(None);
static HAS_ENTRIES: AtomicBool = AtomicBool::new(false);
static STATS_REGISTERED: AtomicBool = AtomicBool::new(false);
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const ST_HITS_PLACED: usize = 0;
const ST_HITS_TARGET: usize = 1;
const ST_SAVED_MIP0: usize = 2;
const ST_SAVED_VRAM: usize = 3;
const ST_WRITTEN_EVICTS: usize = 4;
const ST_WRITTEN_EVICTS_RO: usize = 5;
const ST_WRITTEN_EVICTS_RW: usize = 6;

// High-frequency lookup/miss/record counters are sharded across cache lines so
// concurrent texture threads never contend on shared atomics.
static LOOKUPS_PLACED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static LOOKUPS_TARGET: crate::sharded::Sharded = crate::sharded::Sharded::new();
static MISS_ABSENT_TARGET: crate::sharded::Sharded = crate::sharded::Sharded::new();
static MISS_RO_TARGET: crate::sharded::Sharded = crate::sharded::Sharded::new();
static MISS_FROM_TARGET: crate::sharded::Sharded = crate::sharded::Sharded::new();
static MISS_DEAD_TARGET: crate::sharded::Sharded = crate::sharded::Sharded::new();
static RECORDS_RO: crate::sharded::Sharded = crate::sharded::Sharded::new();
static RECORDS_RW: crate::sharded::Sharded = crate::sharded::Sharded::new();

#[cold]
fn init_fast_write(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_PHYS_CACHE_FAST_WRITE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `record`, `detach_va`, and `invalidate_written_range` probe under
/// `PHYS_IMAGES.read()` before taking the global write lock (default ON;
/// `VICTORY_PHYS_CACHE_FAST_WRITE=0` disables).
#[inline]
fn fast_write_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_fast_write(&ON),
    }
}

#[cold]
fn register_counters_slow() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        crate::counters::register_provider(fields);
        STATS_REGISTERED.store(true, Relaxed);
    });
}

#[inline]
fn register_counters() {
    if !STATS_REGISTERED.load(Relaxed) {
        register_counters_slow();
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    let entries = PHYS_IMAGES.read().as_ref().map_or(0, |c| c.len() as u64);
    out.push(("phys_cache.hits_placed".into(), STATS[ST_HITS_PLACED].load(Relaxed)));
    out.push(("phys_cache.hits_target".into(), STATS[ST_HITS_TARGET].load(Relaxed)));
    out.push(("phys_cache.saved_mip0_bytes".into(), STATS[ST_SAVED_MIP0].load(Relaxed)));
    out.push(("phys_cache.saved_vram_bytes".into(), STATS[ST_SAVED_VRAM].load(Relaxed)));
    out.push(("phys_cache.written_evicts".into(), STATS[ST_WRITTEN_EVICTS].load(Relaxed)));
    out.push(("phys_cache.written_evicts_ro".into(), STATS[ST_WRITTEN_EVICTS_RO].load(Relaxed)));
    out.push(("phys_cache.written_evicts_rw".into(), STATS[ST_WRITTEN_EVICTS_RW].load(Relaxed)));
    out.push(("phys_cache.lookups_placed".into(), LOOKUPS_PLACED.get()));
    out.push(("phys_cache.lookups_target".into(), LOOKUPS_TARGET.get()));
    out.push(("phys_cache.miss_absent_target".into(), MISS_ABSENT_TARGET.get()));
    out.push(("phys_cache.miss_ro_target".into(), MISS_RO_TARGET.get()));
    out.push(("phys_cache.miss_from_target".into(), MISS_FROM_TARGET.get()));
    out.push(("phys_cache.miss_dead_target".into(), MISS_DEAD_TARGET.get()));
    out.push(("phys_cache.records_ro".into(), RECORDS_RO.get()));
    out.push(("phys_cache.records_rw".into(), RECORDS_RW.get()));
    out.push(("phys_cache.entries".into(), entries));
}

pub(crate) fn lookup_for(
    key: &PhysKey,
    base: u32,
    want_read_only: Option<bool>,
    va_key: usize,
    is_placed: bool,
) -> Option<(Arc<TrackedImage>, u32, u32, bool)> {
    register_counters();
    if is_placed {
        LOOKUPS_PLACED.add(1);
    } else {
        LOOKUPS_TARGET.add(1);
    }
    if !HAS_ENTRIES.load(Relaxed) {
        if !is_placed {
            MISS_ABSENT_TARGET.add(1);
        }
        return None;
    }
    let probe = {
        let guard = PHYS_IMAGES.read();
        let Some(cache) = guard.as_ref() else {
            if !is_placed {
                MISS_ABSENT_TARGET.add(1);
            }
            return None;
        };
        cache.probe_detailed(key, base, want_read_only)
    };
    match probe {
        ProbeResult::Hit(hit) => Some(hit),
        ProbeResult::Absent => {
            if !is_placed {
                MISS_ABSENT_TARGET.add(1);
            }
            None
        }
        ProbeResult::RoMismatch => {
            if !is_placed {
                MISS_RO_TARGET.add(1);
            }
            None
        }
        ProbeResult::FromTooHigh => {
            if !is_placed {
                MISS_FROM_TARGET.add(1);
            }
            None
        }
        ProbeResult::Dead => {
            if !is_placed {
                MISS_DEAD_TARGET.add(1);
            }
            // Recheck liveness under the write lock: a concurrent upload
            // may have replaced this expired entry since the read.
            detach_va(key, va_key, false);
            None
        }
    }
}

pub(crate) fn note_hit(is_placed: bool, tracked: &TrackedImage, key: &PhysKey) {
    register_counters();
    let idx = if is_placed { ST_HITS_PLACED } else { ST_HITS_TARGET };
    STATS[idx].fetch_add(1, Relaxed);
    STATS[ST_SAVED_MIP0].fetch_add(tracked.mip0_bytes, Relaxed);
    STATS[ST_SAVED_VRAM].fetch_add(tracked.vram_bytes, Relaxed);
    let total = STATS[ST_HITS_PLACED].load(Relaxed) + STATS[ST_HITS_TARGET].load(Relaxed);
    if total == 1 || total.is_power_of_two() {
        tracing::info!(
            hits = total,
            placed_hits = STATS[ST_HITS_PLACED].load(Relaxed),
            target_hits = STATS[ST_HITS_TARGET].load(Relaxed),
            saved_vram_mib = STATS[ST_SAVED_VRAM].load(Relaxed) >> 20,
            width = key.desc.width,
            height = key.desc.height,
            writable = key.desc.writable_flags != 0,
            "reused existing VkImage for aliased physical texture backing"
        );
    }
}

pub(crate) fn record(
    key: PhysKey,
    tracked: &Arc<TrackedImage>,
    from: u32,
    mip_shift: u32,
    va_key: usize,
    shader_read_only: bool,
    span: u64,
) {
    register_counters();
    if shader_read_only {
        RECORDS_RO.add(1);
    } else {
        RECORDS_RW.add(1);
    }
    if fast_write_enabled()
        && HAS_ENTRIES.load(Relaxed)
        && PHYS_IMAGES
            .read()
            .as_ref()
            .is_some_and(|c| c.would_skip_record(&key, from, shader_read_only))
    {
        return;
    }
    let mut guard = PHYS_IMAGES.write();
    let cache = guard.get_or_insert_with(PhysCache::default);
    cache.record(key, tracked, from, mip_shift, va_key, shader_read_only, span);
    HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
}

pub(crate) fn detach_va(key: &PhysKey, va_key: usize, content_changed: bool) {
    if !HAS_ENTRIES.load(Relaxed) {
        return;
    }
    if fast_write_enabled()
        && !PHYS_IMAGES
            .read()
            .as_ref()
            .is_some_and(|c| c.would_detach(key, content_changed))
    {
        return;
    }
    let mut guard = PHYS_IMAGES.write();
    if let Some(cache) = guard.as_mut() {
        cache.detach_va(key, va_key, content_changed);
        HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
    }
}

/// Whether `key` still finds `tracked`.
pub(super) fn names(key: &PhysKey, tracked: &Arc<TrackedImage>) -> bool {
    HAS_ENTRIES.load(Relaxed) && PHYS_IMAGES.read().as_ref().is_some_and(|c| c.names(key, tracked))
}

/// `tracked` shows old bytes: `key` no longer finds it.
pub(super) fn drop_image(key: &PhysKey, tracked: &Arc<TrackedImage>) {
    if !HAS_ENTRIES.load(Relaxed) {
        return;
    }
    if let Some(cache) = PHYS_IMAGES.write().as_mut() {
        cache.drop_image(key, tracked);
        HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
    }
}

pub(crate) fn invalidate_written_range(start: u64, end: u64) {
    if !HAS_ENTRIES.load(Relaxed) || end <= start {
        return;
    }
    let pages = crate::phys::pages_in_range(start, end);
    if pages.is_empty() {
        return;
    }
    if fast_write_enabled()
        && !PHYS_IMAGES
            .read()
            .as_ref()
            .is_some_and(|c| c.has_any_page(&pages))
    {
        return;
    }
    let mut guard = PHYS_IMAGES.write();
    if let Some(cache) = guard.as_mut() {
        let (removed_ro, removed_rw) = cache.invalidate_pages(&pages);
        let removed = removed_ro + removed_rw;
        if removed > 0 {
            STATS[ST_WRITTEN_EVICTS].fetch_add(removed, Relaxed);
            if removed_ro > 0 {
                STATS[ST_WRITTEN_EVICTS_RO].fetch_add(removed_ro, Relaxed);
            }
            if removed_rw > 0 {
                STATS[ST_WRITTEN_EVICTS_RW].fetch_add(removed_rw, Relaxed);
            }
        }
        HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
    }
}

pub(super) fn prune_dead() {
    if !HAS_ENTRIES.load(Relaxed) {
        return;
    }
    let mut guard = PHYS_IMAGES.write();
    if let Some(cache) = guard.as_mut() {
        cache.prune_dead();
        HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(offset: u64) -> PhysKey {
        PhysKey {
            backing: crate::phys::PhysBacking::Contiguous { backing: 1, offset },
            desc: PhysDescKey::from_desc(&ResourceDesc::sampled(28, 256, 256)),
        }
    }

    #[test]
    fn readers_share_hits_and_expiry_cleanup_spares_a_new_upload() {
        let cache = RwLock::new(PhysCache::default());
        let img = Arc::new(1);
        let k = key(0);
        cache.write().record(k.clone(), &img, 0, 0, 1, true, 65536);
        {
            let reader = cache.read();
            assert!(reader.probe(&k, 0, Some(true)).unwrap().is_some());
            assert!(cache.try_read().unwrap().probe(&key(65536), 0, None).unwrap().is_none());
            drop(img);
            assert!(reader.probe(&k, 0, None).is_err());
        }
        let replacement = Arc::new(2);
        let mut writer = cache.write();
        writer.record(k.clone(), &replacement, 0, 0, 2, true, 65536);
        writer.detach_va(&k, 1, false);
        assert_eq!(*writer.probe(&k, 0, None).unwrap().unwrap().0, 2);
        drop(replacement);
        writer.detach_va(&k, 2, false);
        assert!(writer.by_page.is_empty());
    }

    /// An image of old bytes leaves the cache though another address holds it; one made since stays.
    #[test]
    fn only_the_image_named_is_dropped() {
        let mut cache = PhysCache::default();
        let (old, new) = (Arc::new(1), Arc::new(2));
        let k = key(0);
        cache.record(k.clone(), &old, 0, 0, 1, true, 65536);
        cache.detach_va(&k, 1, false);
        assert!(cache.probe(&k, 0, None).unwrap().is_some(), "a plain retire leaves it for the remake to find");
        cache.drop_image(&k, &old);
        assert!(cache.probe(&k, 0, None).unwrap().is_none());
        cache.record(k.clone(), &new, 0, 0, 2, true, 65536);
        cache.drop_image(&k, &old);
        assert!(cache.names(&k, &new) && !cache.names(&k, &old));
        assert_eq!(*cache.probe(&k, 0, None).unwrap().unwrap().0, 2);
    }

    #[test]
    fn page_index_shares_one_key_and_unlinks_equal_replacements() {
        let mut cache = PhysCache::default();
        let image = Arc::new(1);
        let mut k = key(0);
        k.backing = crate::phys::PhysBacking::Scatter {
            first_offset: 0,
            pages: Arc::from([(1, 0), (1, 65536), (1, 0)]),
        };
        cache.record(k.clone(), &image, 1, 1, 1, true, 3 << 16);
        let old = cache.by_page[&(1, 0)][0].clone();
        assert!(!cache.by_page[&(1, 0)].spilled());
        assert!(Arc::ptr_eq(&old, &cache.by_page[&(1, 65536)][0]));
        // A more detailed upload replaces an equal key, even with live aliases.
        let replacement = Arc::new(2);
        cache.record(k.clone(), &replacement, 0, 0, 2, true, 3 << 16);
        assert_eq!(cache.by_page[&(1, 0)].len(), 1);
        assert_eq!(Arc::strong_count(&old), 1);
        for va in 3..100 {
            assert_eq!(*cache.probe(&k, 0, Some(true)).unwrap().unwrap().0, 2);
            cache.detach_va(&k, va, false);
        }
        assert_eq!(cache.invalidate_pages(&[(1, 65536)]), (1, 0));
        assert!(cache.by_page.is_empty());
    }

    #[test]
    fn overlapping_pages_invalidate_each_image_once() {
        let mut cache = PhysCache::default();
        let image = Arc::new(1);
        for page in 1..=4 {
            cache.record(key(page << 16), &image, 0, 0, page as usize, true, 2 << 16);
        }
        assert!(!cache.has_any_page(&[(1, 99 << 16)]));
        assert!(cache.has_any_page(&[(1, 2 << 16)]));
        assert_eq!(cache.invalidate_pages(&[(1, 2 << 16), (1, 3 << 16), (1, 2 << 16)]), (3, 0));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.by_page.len(), 2);
        assert!(cache.probe(&key(4 << 16), 0, Some(true)).unwrap().is_some());
    }

    #[test]
    fn shares_alias_while_live_and_respects_base_and_invalidation() {
        let _serial = crate::test_serial::lock();
        let mut cache = PhysCache::default();
        let img = Arc::new(42u32);
        let k = key(0x10000);
        cache.record(k.clone(), &img, 1, 1, 0xA000, true, 64 << 10);

        assert!(cache.would_skip_record(&k, 1, true));
        assert!(!cache.would_skip_record(&k, 0, true));
        assert!(!cache.would_skip_record(&k, 1, false));
        assert!(!cache.would_detach(&k, false));
        assert!(cache.would_detach(&k, true));

        // Alias with same or higher base hits.
        let (got, from, shift, sro) = cache.probe(&k, 2, Some(true)).unwrap().expect("alias hit");
        assert_eq!((*got, from, shift, sro), (42, 1, 1, true));
        assert!(Arc::ptr_eq(&got, &img));
        drop(got);

        // Layout-mismatched lookup (wanting GENERAL when cached is SHADER_READ_ONLY_OPTIMAL) misses.
        assert!(matches!(cache.probe_detailed(&k, 1, Some(false)), ProbeResult::RoMismatch));

        // Higher-detail request (`base = 0 < from = 1`) misses.
        assert!(matches!(cache.probe_detailed(&k, 0, Some(true)), ProbeResult::FromTooHigh));

        // Unmapping both VAs (`content_changed = false`) retains the entry while `img` lives.
        cache.detach_va(&k, 0xA000, false);
        cache.detach_va(&k, 0xB000, false);
        assert!(cache.probe(&k, 1, Some(true)).unwrap().is_some());

        // Physical page write invalidates even after VAs were unmapped.
        assert_eq!(cache.invalidate_pages(&[(1, 0x10000)]), (1, 0));
        assert_eq!(cache.len(), 0);
        assert!(matches!(cache.probe_detailed(&k, 1, Some(true)), ProbeResult::Absent));

        // Content overwrite (`content_changed = true`) evicts immediately even with live VAs.
        cache.record(k.clone(), &img, 0, 0, 0xA000, true, 64 << 10);
        cache.detach_va(&k, 0xA000, true);
        assert_eq!(cache.len(), 0);

        // Weak expiration cleans up on prune_dead once strong refs drop.
        cache.record(k.clone(), &img, 0, 0, 0xA000, true, 64 << 10);
        drop(img);
        cache.prune_dead();
        assert_eq!(cache.len(), 0);
        assert!(cache.probe(&k, 0, Some(true)).unwrap().is_none());
    }

    #[test]
    fn canonical_desc_ignores_alignment_for_aliasing() {
        let _serial = crate::test_serial::lock();
        let a = ResourceDesc::sampled(28, 512, 512);
        let b = a.with_alignment(65536);
        assert_eq!(PhysDescKey::from_desc(&a), PhysDescKey::from_desc(&b));
        let writable = a.with_mips_and_flags(1, 1);
        assert_ne!(PhysDescKey::from_desc(&a), PhysDescKey::from_desc(&writable));
    }
}
