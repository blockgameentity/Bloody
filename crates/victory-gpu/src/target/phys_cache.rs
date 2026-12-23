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

use parking_lot::Mutex;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use victory_vulkan::image::{Image, Memory};

use crate::resource::ResourceDesc;

/// A reference-counted `Image` whose lifetime drives `image.live` counters.
pub(crate) struct TrackedImage {
    pub(crate) image: Arc<Image>,
    pub(crate) mip0_bytes: u64,
    pub(crate) vram_bytes: u64,
}

impl TrackedImage {
    pub(crate) fn new(image: Image, mip0_bytes: u64) -> Arc<Self> {
        let vram_bytes = estimate_vram_bytes(&image, mip0_bytes);
        crate::counters::image_made(mip0_bytes);
        Arc::new(Self {
            image: Arc::new(image),
            mip0_bytes,
            vram_bytes,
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
    vas: HashSet<usize>,
}

pub(crate) struct PhysCache<T> {
    entries: HashMap<PhysKey, Entry<T>>,
    by_page: HashMap<(u64, u64), Vec<PhysKey>>,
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
    fn index_key(&mut self, key: &PhysKey, span: u64) {
        key.backing.for_each_page(span, |page| {
            let list = self.by_page.entry(page).or_default();
            if !list.contains(key) {
                list.push(key.clone());
            }
        });
    }

    fn unindex_key(&mut self, key: &PhysKey, span: u64) {
        key.backing.for_each_page(span, |page| {
            if let Some(list) = self.by_page.get_mut(&page) {
                list.retain(|k| k != key);
                if list.is_empty() {
                    self.by_page.remove(&page);
                }
            }
        });
    }

    fn remove_entry(&mut self, key: &PhysKey) -> bool {
        let Some(old) = self.entries.remove(key) else {
            return false;
        };
        self.unindex_key(key, old.span);
        true
    }

    pub(crate) fn lookup(
        &mut self,
        key: &PhysKey,
        base: u32,
        want_read_only: Option<bool>,
        va_key: usize,
    ) -> Option<(Arc<T>, u32, u32, bool)> {
        let entry = self.entries.get_mut(key)?;
        if entry.from > base || want_read_only.is_some_and(|w| w != entry.shader_read_only) {
            return None;
        }
        if let Some(item) = entry.item.upgrade() {
            entry.vas.insert(va_key);
            return Some((item, entry.from, entry.mip_shift, entry.shader_read_only));
        }
        self.remove_entry(key);
        None
    }

    pub(crate) fn record(
        &mut self,
        key: PhysKey,
        item: &Arc<T>,
        from: u32,
        mip_shift: u32,
        va_key: usize,
        shader_read_only: bool,
        span: u64,
    ) {
        if let Some(existing) = self.entries.get_mut(&key)
            && existing.from <= from
            && existing.shader_read_only == shader_read_only
            && existing.item.strong_count() > 0
        {
            existing.vas.insert(va_key);
            return;
        }
        self.remove_entry(&key);
        let mut vas = HashSet::default();
        vas.insert(va_key);
        self.entries.insert(
            key.clone(),
            Entry {
                item: Arc::downgrade(item),
                from,
                mip_shift,
                shader_read_only,
                span,
                vas,
            },
        );
        self.index_key(&key, span);
    }

    pub(crate) fn detach_va(&mut self, key: &PhysKey, va_key: usize, content_changed: bool) {
        if content_changed {
            self.remove_entry(key);
            return;
        }
        let dead = match self.entries.get_mut(key) {
            Some(entry) => {
                entry.vas.remove(&va_key);
                entry.item.strong_count() == 0
            }
            None => false,
        };
        if dead {
            self.remove_entry(key);
        }
    }

    pub(crate) fn invalidate_pages(&mut self, pages: &[(u64, u64)]) -> u64 {
        // Drain each page once. Removing an entry unlinks it from all
        // remaining pages, including aliases later in this same write.
        let mut removed = 0;
        for page in pages {
            if let Some(keys) = self.by_page.remove(page) {
                for key in keys {
                    removed += u64::from(self.remove_entry(&key));
                }
            }
        }
        removed
    }

    pub(crate) fn prune_dead(&mut self) {
        let dead: Vec<PhysKey> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.item.strong_count() == 0)
            .map(|(k, _)| k.clone())
            .collect();
        for k in dead {
            self.remove_entry(&k);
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

static PHYS_IMAGES: Mutex<Option<PhysCache<TrackedImage>>> = Mutex::new(None);
static HAS_ENTRIES: AtomicBool = AtomicBool::new(false);
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const ST_HITS_PLACED: usize = 0;
const ST_HITS_TARGET: usize = 1;
const ST_SAVED_MIP0: usize = 2;
const ST_SAVED_VRAM: usize = 3;
const ST_WRITTEN_EVICTS: usize = 4;

fn register_counters() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    let entries = PHYS_IMAGES.lock().as_ref().map_or(0, |c| c.len() as u64);
    out.push(("phys_cache.hits_placed".into(), STATS[ST_HITS_PLACED].load(Relaxed)));
    out.push(("phys_cache.hits_target".into(), STATS[ST_HITS_TARGET].load(Relaxed)));
    out.push(("phys_cache.saved_mip0_bytes".into(), STATS[ST_SAVED_MIP0].load(Relaxed)));
    out.push(("phys_cache.saved_vram_bytes".into(), STATS[ST_SAVED_VRAM].load(Relaxed)));
    out.push(("phys_cache.written_evicts".into(), STATS[ST_WRITTEN_EVICTS].load(Relaxed)));
    out.push(("phys_cache.entries".into(), entries));
}

pub(crate) fn lookup(
    key: &PhysKey,
    base: u32,
    want_read_only: Option<bool>,
    va_key: usize,
) -> Option<(Arc<TrackedImage>, u32, u32, bool)> {
    if !HAS_ENTRIES.load(Relaxed) {
        return None;
    }
    let mut guard = PHYS_IMAGES.lock();
    let cache = guard.as_mut()?;
    let hit = cache.lookup(key, base, want_read_only, va_key);
    HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
    hit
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
    let mut guard = PHYS_IMAGES.lock();
    let cache = guard.get_or_insert_with(PhysCache::default);
    cache.record(key, tracked, from, mip_shift, va_key, shader_read_only, span);
    HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
}

pub(crate) fn detach_va(key: &PhysKey, va_key: usize, content_changed: bool) {
    if !HAS_ENTRIES.load(Relaxed) {
        return;
    }
    let mut guard = PHYS_IMAGES.lock();
    if let Some(cache) = guard.as_mut() {
        cache.detach_va(key, va_key, content_changed);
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
    let mut guard = PHYS_IMAGES.lock();
    if let Some(cache) = guard.as_mut() {
        let removed = cache.invalidate_pages(&pages);
        if removed > 0 {
            STATS[ST_WRITTEN_EVICTS].fetch_add(removed, Relaxed);
        }
        HAS_ENTRIES.store(!cache.entries.is_empty(), Relaxed);
    }
}

pub(super) fn prune_dead() {
    if !HAS_ENTRIES.load(Relaxed) {
        return;
    }
    let mut guard = PHYS_IMAGES.lock();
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
    fn overlapping_pages_invalidate_each_image_once() {
        let mut cache = PhysCache::default();
        let image = Arc::new(1);
        for page in 1..=4 {
            cache.record(key(page << 16), &image, 0, 0, page as usize, true, 2 << 16);
        }
        assert_eq!(cache.invalidate_pages(&[(1, 2 << 16), (1, 3 << 16), (1, 2 << 16)]), 3);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.by_page.len(), 2);
        assert!(cache.lookup(&key(4 << 16), 0, Some(true), 4).is_some());
    }

    #[test]
    fn shares_alias_while_live_and_respects_base_and_invalidation() {
        let _serial = crate::test_serial::lock();
        let mut cache = PhysCache::default();
        let img = Arc::new(42u32);
        let k = key(0x10000);
        cache.record(k.clone(), &img, 1, 1, 0xA000, true, 64 << 10);

        // Alias with same or higher base hits.
        let (got, from, shift, sro) = cache.lookup(&k, 2, Some(true), 0xB000).expect("alias hit");
        assert_eq!((*got, from, shift, sro), (42, 1, 1, true));
        assert!(Arc::ptr_eq(&got, &img));
        drop(got);

        // Layout-mismatched lookup (wanting GENERAL when cached is SHADER_READ_ONLY_OPTIMAL) misses.
        assert!(cache.lookup(&k, 1, Some(false), 0xB000).is_none());

        // Higher-detail request (`base = 0 < from = 1`) misses.
        assert!(cache.lookup(&k, 0, Some(true), 0xC000).is_none());

        // Unmapping both VAs (`content_changed = false`) retains the entry while `img` lives.
        cache.detach_va(&k, 0xA000, false);
        cache.detach_va(&k, 0xB000, false);
        assert!(cache.lookup(&k, 1, Some(true), 0xD000).is_some());

        // Physical page write invalidates even after VAs were unmapped.
        assert_eq!(cache.invalidate_pages(&[(1, 0x10000)]), 1);
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(&k, 1, Some(true), 0xE000).is_none());

        // Content overwrite (`content_changed = true`) evicts immediately even with live VAs.
        cache.record(k.clone(), &img, 0, 0, 0xA000, true, 64 << 10);
        cache.detach_va(&k, 0xA000, true);
        assert_eq!(cache.len(), 0);

        // Weak expiration cleans up on prune_dead once strong refs drop.
        cache.record(k.clone(), &img, 0, 0, 0xA000, true, 64 << 10);
        drop(img);
        cache.prune_dead();
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(&k, 0, Some(true), 0xB000).is_none());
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
