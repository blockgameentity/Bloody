//! Title UAV textures into Descriptor Set 2 (`STORAGE_IMAGE`): paired
//! sampled views for image loads, keeping
//! slot 0 reserved for unbound/skipped `OpImageWrite`s.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::vulkan::BOUND;
use super::textures::slots;
use crate::resource::ResourceDesc;
use victory_vulkan::view_shape::ViewShape;

/// Set 2 is split into two disjoint rings matching Set 1:
/// ordinary UAVs (`View::Unordered`) take `1..STORAGE_PLACED_BASE`,
/// placed UAVs (`View::Placed(true, ...)`) take `STORAGE_PLACED_BASE..SAMPLED_COUNT`.
pub(crate) const STORAGE_PLACED_BASE: u32 = victory_vulkan::pipeline::SAMPLED_COUNT / 2;

/// By resource handle: `(view_dxgi, set2_slot, desc)` entries.
type StorageEntries = SmallVec<[(u64, u32, Option<ResourceDesc>); 2]>;
static STORAGE_SLOTS: RwLock<Option<FxHashMap<usize, StorageEntries>>> = RwLock::new(None);

/// By placed address: `(first_mip, view_dxgi, set2_slot, desc)` entries.
type StoragePlacedEntries = SmallVec<[(u32, u64, u32, ResourceDesc); 2]>;

#[repr(align(64))]
struct StoragePlacedShard(RwLock<Option<FxHashMap<u64, StoragePlacedEntries>>>);

// 64 cache-line-aligned RwLock shards matching `textures::placed_slots`:
// concurrent hits share read locks without false sharing across threads.
#[inline]
fn storage_placed_slots(addr: u64) -> &'static RwLock<Option<FxHashMap<u64, StoragePlacedEntries>>> {
    static SHARDS: [StoragePlacedShard; 64] = [const { StoragePlacedShard(RwLock::new(None)) }; 64];
    &SHARDS[(addr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize].0
}

/// Raw `VkImageView` currently stored in each Set 2 slot (`1..SAMPLED_COUNT`).
/// Direct `.bss` array avoids `OnceLock` and heap indirection on slot updates/clears.
static STORAGE_SLOT_VIEWS: [AtomicU64; victory_vulkan::pipeline::SAMPLED_COUNT as usize] =
    [const { AtomicU64::new(0) }; victory_vulkan::pipeline::SAMPLED_COUNT as usize];

#[inline]
fn storage_slot_views() -> &'static [AtomicU64] {
    &STORAGE_SLOT_VIEWS
}

fn record_storage_slot_view(slot: u32, view_raw: u64) {
    if let Some(cell) = storage_slot_views().get(slot as usize) {
        let was = cell.swap(view_raw, Ordering::AcqRel);
        // A ring slot handed to another UAV: cached root tables naming it go stale.
        if was != 0 && was != view_raw {
            crate::list::table_cache::bump_generation();
        }
    }
}

/// Resets Set 2 `slot` back to the storage stand-in if it still holds `view_raw`.
pub(crate) fn clear_storage_slot_if(slot: u32, view_raw: u64) {
    clear_storage_slot_inner(slot, view_raw, false);
}

/// [`clear_storage_slot_if`] for `RetiredTarget::drop`, which already waited
/// `remap::MARGIN` + compute + `xqueue` gate.
pub(crate) fn clear_storage_slot_retired_if(slot: u32, view_raw: u64) {
    clear_storage_slot_inner(slot, view_raw, true);
}

fn clear_storage_slot_inner(slot: u32, view_raw: u64, retired: bool) {
    if slot == 0 || view_raw == 0 {
        return;
    }
    let Some(cell) = STORAGE_SLOT_VIEWS.get(slot as usize) else {
        return;
    };
    if cell
        .compare_exchange(view_raw, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
        && let Some(bound) = BOUND.get().and_then(|b| b.as_ref())
    {
        bound.clear_storage(slot);
        if slot >= STORAGE_PLACED_BASE && super::placed_slot_pool::enabled() {
            if slots::enabled() {
                bound.clear_sampled(slot);
            }
            if retired {
                super::placed_slot_pool::release_ready(slot);
            } else {
                super::placed_slot_pool::release_deferred(slot);
            }
        } else if slots::enabled() {
            bound.clear_sampled(slot);
            slots::release(slot);
        }
    }
}

/// Removes cached Set 2 slot mappings for `key` (both ordinary and placed UAVs).
pub(crate) fn forget_storage_slots(key: usize) {
    if STORAGE_SLOTS.read().as_ref().is_some_and(|m| m.contains_key(&key))
        && let Some(m) = STORAGE_SLOTS.write().as_mut()
    {
        m.remove(&key);
    }
    let placed_key = key as u64;
    let shard = storage_placed_slots(placed_key);
    if shard.read().as_ref().is_some_and(|m| m.contains_key(&placed_key))
        && let Some(m) = shard.write().as_mut()
    {
        m.remove(&placed_key);
    }
}

/// Publish both halves before a descriptor can be stamped. The storage
/// view owns the pair, including cleanup if retirement won the race.
fn publish(
    bound: &victory_vulkan::pipeline::Bound,
    key: usize,
    view: u64,
    placed: bool,
    sampled: impl FnOnce() -> Option<u64>,
) -> Option<u32> {
    let slot = if placed && super::placed_slot_pool::enabled() {
        let read = if slots::enabled() { Some(sampled()?) } else { None };
        let slot = super::placed_slot_pool::reserve()?;
        if let Some(read) = read {
            victory_vulkan::stats::slot_rebound(slot);
            bound.update_sampled_raw(slot, read, false);
        }
        slot
    } else if slots::enabled() {
        let read = sampled()?;
        let slot = slots::reserve(placed)?;
        victory_vulkan::stats::slot_rebound(slot);
        bound.update_sampled_raw(slot, read, false);
        slot
    } else {
        static NEXT: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
        let offset = NEXT[usize::from(placed)].fetch_add(1, Ordering::Relaxed);
        if placed {
            STORAGE_PLACED_BASE + offset % (victory_vulkan::pipeline::SAMPLED_COUNT - STORAGE_PLACED_BASE)
        } else {
            1 + offset % (STORAGE_PLACED_BASE - 1)
        }
    };
    record_storage_slot_view(slot, view);
    bound.update_storage_raw(slot, view);
    if !crate::target::note_bound_storage_slot(key, slot, view) {
        clear_storage_slot_if(slot, view);
        return None;
    }
    Some(slot)
}

/// Binds a real title UAV texture (`resource`, `view_dxgi`) into Descriptor
/// Set 2 (`STORAGE_IMAGE`) and returns its slot (`1..STORAGE_PLACED_BASE`),
/// or `0` if the resource cannot be bound as a storage image.
pub(crate) fn bind_storage_texture(resource: usize, first: u32, view_dxgi: u32, shape: ViewShape) -> u32 {
    if resource == 0 {
        return 0;
    }
    // The view's mip (bits 28..31; DXGI formats are far below them).
    let view_key = shape.key(view_dxgi) | (u64::from(first.min(15)) << 28);
    let now = crate::resource::description_of(resource as crate::object::This);
    {
        let guard = STORAGE_SLOTS.read();
        if let Some(entries) = guard.as_ref().and_then(|m| m.get(&resource)) {
            let desc_matches = entries.iter().all(|(_, _, then)| *then == now);
            if !desc_matches || crate::hazard::stale(resource) {
                drop(guard);
                if let Some(m) = STORAGE_SLOTS.write().as_mut() {
                    m.remove(&resource);
                }
                crate::hazard::retiring(resource, if desc_matches { crate::hazard::Reason::Stale } else { crate::hazard::Reason::DescChanged });
                crate::target::retire(resource);
            } else if let Some(&(_, slot, _)) = entries.iter().find(|&&(f, _, _)| f == view_key) {
                drop(guard);
                crate::target::touch(resource);
                return slot;
            }
        }
    }
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return 0;
    };
    let Some(recorder) = crate::record::shared() else {
        return 0;
    };
    let Some(view_raw) =
        crate::target::storage_view(recorder.device(), resource as crate::object::This, first, view_dxgi, shape)
    else {
        return 0;
    };
    let Some(slot) = publish(bound, resource, view_raw, false, || {
        crate::target::storage_read_view(recorder.device(), resource, first, view_dxgi, shape, view_raw)
    }) else {
        return 0;
    };
    {
        let mut guard = STORAGE_SLOTS.write();
        let entries = guard.get_or_insert_with(FxHashMap::default).entry(resource).or_default();
        if let Some(existing) = entries.iter_mut().find(|(f, _, _)| *f == view_key) {
            *existing = (view_key, slot, now);
        } else {
            entries.push((view_key, slot, now));
        }
    }
    if said_storage_bind() {
        tracing::info!(
            resource = format_args!("{resource:#x}"),
            view_dxgi,
            slot,
            desc = ?now,
            "bound UAV texture into Descriptor Set 2"
        );
    }
    slot
}

/// Binds a `View::Placed(true, ...)` 2D UAV texture at `addr` into Descriptor
/// Set 2 (`STORAGE_IMAGE`) and returns its slot (`STORAGE_PLACED_BASE..`), or `0`.
pub(crate) fn bind_storage_placed(
    addr: u64,
    desc: &ResourceDesc,
    first: u32,
    view_dxgi: u32,
    shape: ViewShape,
) -> u32 {
    if addr < 0x10000 {
        return 0;
    }
    let view_key = shape.key(view_dxgi);
    let shard = storage_placed_slots(addr);
    {
        let guard = shard.read();
        if let Some(entries) = guard.as_ref().and_then(|m| m.get(&addr)) {
            let desc_matches = entries.iter().all(|(_, _, _, then)| then == desc);
            if !desc_matches || crate::hazard::stale(addr as usize) {
                drop(guard);
                if let Some(m) = shard.write().as_mut() {
                    m.remove(&addr);
                }
                crate::hazard::retiring(addr as usize, if desc_matches { crate::hazard::Reason::Stale } else { crate::hazard::Reason::DescChanged });
                crate::target::retire(addr as usize);
            } else if let Some(&(_, _, slot, _)) =
                entries.iter().find(|&&(f, v, _, _)| f == first && v == view_key)
            {
                drop(guard);
                crate::target::touch(addr as usize);
                return slot;
            }
        }
    }
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return 0;
    };
    let Some(recorder) = crate::record::shared() else {
        return 0;
    };
    let Some(view_raw) =
        crate::target::storage_placed_view(recorder.device(), addr, desc, first, view_dxgi, shape)
    else {
        return 0;
    };
    let Some(slot) = publish(bound, addr as usize, view_raw, true, || {
        crate::target::storage_read_view(recorder.device(), addr as usize, first, view_dxgi, shape, view_raw)
    }) else {
        return 0;
    };
    {
        let mut guard = shard.write();
        let entries = guard.get_or_insert_with(FxHashMap::default).entry(addr).or_default();
        if let Some(existing) = entries
            .iter_mut()
            .find(|(f, v, _, _)| *f == first && *v == view_key)
        {
            *existing = (first, view_key, slot, *desc);
        } else {
            entries.push((first, view_key, slot, *desc));
        }
    }
    if said_storage_bind() {
        tracing::info!(
            addr = format_args!("{addr:#x}"),
            first,
            view_dxgi,
            slot,
            desc = ?desc,
            "bound placed UAV texture into Descriptor Set 2"
        );
    }
    slot
}

fn said_storage_bind() -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    n <= 32 || n.is_power_of_two()
}

#[cfg(test)]
pub(super) fn test_has_slot(resource: usize) -> bool {
    STORAGE_SLOTS.read().as_ref().is_some_and(|m| m.contains_key(&resource))
}

#[cfg(test)]
pub(crate) fn test_seed_storage_slot(resource: usize, view_dxgi: u32, slot: u32, desc: Option<ResourceDesc>) {
    let mut guard = STORAGE_SLOTS.write();
    let entries = guard.get_or_insert_with(FxHashMap::default).entry(resource).or_default();
    entries.push((u64::from(view_dxgi), slot, desc));
}

#[cfg(test)]
pub(crate) fn test_seed_storage_placed_slot(addr: u64, first: u32, view_dxgi: u32, slot: u32, desc: ResourceDesc) {
    let mut guard = storage_placed_slots(addr).write();
    let entries = guard.get_or_insert_with(FxHashMap::default).entry(addr).or_default();
    entries.push((first, u64::from(view_dxgi), slot, desc));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_storage_slot_if_only_clears_matching_view_raw() {
        let _serial = crate::test_serial::lock();
        let slot = STORAGE_PLACED_BASE + 9;
        record_storage_slot_view(slot, 0xAAAA_BBBB);
        clear_storage_slot_if(slot, 0x1234_5678);
        assert_eq!(storage_slot_views()[slot as usize].load(Ordering::Acquire), 0xAAAA_BBBB);
        clear_storage_slot_if(slot, 0xAAAA_BBBB);
        assert_eq!(storage_slot_views()[slot as usize].load(Ordering::Acquire), 0);
    }

    #[test]
    fn storage_slot_view_replacement_bumps_table_cache_generation() {
        let _serial = crate::test_serial::lock();
        let slot = STORAGE_PLACED_BASE + 10;
        record_storage_slot_view(slot, 0x1111_0001);
        let mg_before = crate::list::table_cache::meaning_generation();
        record_storage_slot_view(slot, 0x2222_0002);
        let mg_after = crate::list::table_cache::meaning_generation();
        assert!(mg_after > mg_before, "overwriting a live storage slot must invalidate cached root tables");
        clear_storage_slot_if(slot, 0x2222_0002);
    }

    #[test]
    fn storage_slots_are_independent_of_sampled_slots_and_cleared_on_forget() {
        let _serial = crate::test_serial::lock();
        let res = 0x7777_0000usize;
        let desc = ResourceDesc::sampled(39, 240, 135).with_mips_and_flags(1, 0x4);
        {
            let mut guard = STORAGE_SLOTS.write();
            let entries = guard.get_or_insert_with(FxHashMap::default).entry(res).or_default();
            entries.push((42, 5, Some(desc)));
            entries.push((41, 6, Some(desc)));
        }
        {
            let mut guard = storage_placed_slots(res as u64).write();
            let entries = guard.get_or_insert_with(FxHashMap::default).entry(res as u64).or_default();
            entries.push((0, 42, STORAGE_PLACED_BASE + 3, desc));
        }
        assert_eq!(
            STORAGE_SLOTS
                .read()
                .as_ref()
                .unwrap()
                .get(&res)
                .map(|v| v.len()),
            Some(2)
        );
        // `forget_texture_slots` clears both Set 1 and Set 2 slot maps.
        super::super::textures::forget_texture_slots(res);
        assert!(STORAGE_SLOTS.read().as_ref().is_none_or(|m| !m.contains_key(&res)));
        assert!(
            storage_placed_slots(res as u64)
                .read()
                .as_ref()
                .is_none_or(|m| !m.contains_key(&(res as u64)))
        );
    }
}
