//! Physical-backing deduplication for aliased `View::Placed` textures.
//!
//! The title maps the same physical pages (`memfd` backing + offset) at
//! multiple virtual addresses (`XMemMapPhysicalPages`, `CopyPageMappingsBatchX`).
//! Sharing the underlying `VkImage` (`Arc<TrackedImage>`) across active aliases
//! avoids duplicate VRAM allocations, detile dispatches, and staging uploads.

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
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
                total = total.saturating_add(
                    victory_vulkan::upload::byte_size(d.format, w, h).unwrap_or(0),
                );
            }
            total.saturating_mul(u64::from(d.array_layers())).max(mip0_bytes)
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PhysKey {
    pub(crate) backing: crate::phys::PhysBacking,
    pub(crate) desc: ResourceDesc,
}

struct Entry<T> {
    item: Weak<T>,
    from: u32,
    mip_shift: u32,
    vas: HashSet<usize>,
}

pub(crate) struct PhysCache<T> {
    entries: HashMap<PhysKey, Entry<T>>,
}

impl<T> Default for PhysCache<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<T> PhysCache<T> {
    pub(crate) fn lookup(
        &mut self,
        key: &PhysKey,
        base: u32,
        va_key: usize,
    ) -> Option<(Arc<T>, u32, u32)> {
        let entry = self.entries.get_mut(key)?;
        if entry.from > base {
            return None;
        }
        if let Some(item) = entry.item.upgrade() {
            entry.vas.insert(va_key);
            return Some((item, entry.from, entry.mip_shift));
        }
        self.entries.remove(key);
        None
    }

    pub(crate) fn record(
        &mut self,
        key: PhysKey,
        item: &Arc<T>,
        from: u32,
        mip_shift: u32,
        va_key: usize,
    ) {
        if let Some(existing) = self.entries.get_mut(&key) {
            if existing.from <= from && existing.item.strong_count() > 0 {
                existing.vas.insert(va_key);
                return;
            }
        }
        let mut vas = HashSet::new();
        vas.insert(va_key);
        self.entries.insert(
            key,
            Entry {
                item: Arc::downgrade(item),
                from,
                mip_shift,
                vas,
            },
        );
    }

    pub(crate) fn detach_va(&mut self, key: &PhysKey, va_key: usize, content_changed: bool) {
        if content_changed {
            self.entries.remove(key);
            return;
        }
        let remove = match self.entries.get_mut(key) {
            Some(entry) => {
                entry.vas.remove(&va_key);
                entry.vas.is_empty() || entry.item.strong_count() == 0
            }
            None => false,
        };
        if remove {
            self.entries.remove(key);
        }
    }

    pub(crate) fn prune_dead(&mut self) {
        self.entries
            .retain(|_, entry| entry.item.strong_count() > 0 && !entry.vas.is_empty());
        if self.entries.capacity() > self.entries.len().saturating_mul(4).max(1024) {
            self.entries
                .shrink_to(self.entries.len().saturating_mul(2).max(512));
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

static PHYS_IMAGES: Mutex<Option<PhysCache<TrackedImage>>> = Mutex::new(None);
static HITS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn lookup(
    key: &PhysKey,
    base: u32,
    va_key: usize,
) -> Option<(Arc<TrackedImage>, u32, u32)> {
    let mut guard = PHYS_IMAGES.lock();
    let hit = guard.as_mut()?.lookup(key, base, va_key);
    if hit.is_some() {
        let n = HITS.fetch_add(1, Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::info!(
                hits = n,
                width = key.desc.vulkan_image().map_or(0, |d| d.width),
                height = key.desc.vulkan_image().map_or(0, |d| d.height),
                "reused existing VkImage for aliased physical texture backing"
            );
        }
    }
    hit
}

pub(crate) fn record(
    key: PhysKey,
    tracked: &Arc<TrackedImage>,
    from: u32,
    mip_shift: u32,
    va_key: usize,
) {
    PHYS_IMAGES
        .lock()
        .get_or_insert_with(PhysCache::default)
        .record(key, tracked, from, mip_shift, va_key);
}

pub(crate) fn detach_va(key: &PhysKey, va_key: usize, content_changed: bool) {
    if let Some(cache) = PHYS_IMAGES.lock().as_mut() {
        cache.detach_va(key, va_key, content_changed);
    }
}

pub(super) fn prune_dead() {
    if let Some(cache) = PHYS_IMAGES.lock().as_mut() {
        cache.prune_dead();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(offset: u64) -> PhysKey {
        PhysKey {
            backing: crate::phys::PhysBacking::Contiguous { backing: 1, offset },
            desc: ResourceDesc::sampled(28, 256, 256),
        }
    }

    #[test]
    fn shares_alias_while_live_and_respects_base_and_invalidation() {
        let mut cache = PhysCache::default();
        let img = Arc::new(42u32);
        let k = key(0x1000);
        cache.record(k.clone(), &img, 1, 1, 0xA000);

        // Alias with same or higher base hits.
        let (got, from, shift) = cache.lookup(&k, 2, 0xB000).expect("alias hit");
        assert_eq!((*got, from, shift), (42, 1, 1));
        assert!(Arc::ptr_eq(&got, &img));
        drop(got);

        // Higher-detail request (`base = 0 < from = 1`) misses.
        assert!(cache.lookup(&k, 0, 0xC000).is_none());

        // Unmapping one VA (`content_changed = false`) preserves entry for remaining VA.
        cache.detach_va(&k, 0xA000, false);
        assert!(cache.lookup(&k, 1, 0xD000).is_some());

        // Content overwrite (`content_changed = true`) evicts immediately even with live VAs.
        cache.detach_va(&k, 0xB000, true);
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(&k, 1, 0xE000).is_none());

        // Weak expiration cleans up on prune_dead once strong refs drop.
        cache.record(k.clone(), &img, 0, 0, 0xA000);
        drop(img);
        cache.prune_dead();
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(&k, 0, 0xB000).is_none());
    }
}
