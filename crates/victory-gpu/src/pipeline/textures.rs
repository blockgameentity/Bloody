//! Title textures into Descriptor Set 1: one slot per image, made again in a
//! slot of its own when the texture at a key is another one (another
//! description, or memory a remap or streamed read changed: `crate::target`).

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::vulkan::BOUND;

use crate::target::Plane;
use super::textures_lookup_stats::{HITS, MISS_ABSENT, MISS_DESC, MISS_EVICTED, MISS_OWNER, MISS_PENDING, MISS_REWRITTEN, MISS_STALE, MISS_VIEW, cache_miss, pending_done};
use victory_vulkan::view_shape::ViewShape;

#[path = "texture_slots.rs"]
pub(super) mod slots;

/// Set 1 is split in two disjoint ranges: ordinary textures take `1..PLACED_BASE`,
/// `View::Placed` ones `PLACED_BASE..SAMPLED_COUNT`. They used to overlap on
/// 128..255 and wrap onto slots a recorded draw still named once more than
/// 255 textures were bound between submissions (`docs/vulkan-1.4.md` step 5;
/// `victory_vulkan::stats` counts any reuse in flight).
const PLACED_BASE: u32 = victory_vulkan::pipeline::SAMPLED_COUNT / 2;

type SlotEntries = SmallVec<[(Plane, u64, u32, Option<(usize, crate::resource::ResourceDesc)>); 2]>;
static SLOTS: RwLock<Option<FxHashMap<usize, SlotEntries>>> = RwLock::new(None);

/// By address: `(first_mip, plane, view_dxgi, set1_slot, desc)` pairs cached for
/// `addr`, so multiple mip-shifted, plane, or typed views share one `VkImage`.
type PlacedEntries = SmallVec<[(u32, Plane, u64, PlacedBinding, crate::resource::ResourceDesc); 2]>;

#[derive(Clone, Copy)]
struct PlacedBinding {
    slot: u32,
    owner: usize,
    view: u64,
}

impl PlacedBinding {
    #[inline]
    fn current(self, owner: usize) -> bool {
        self.owner == owner && slot_views().get(self.slot as usize)
            .is_some_and(|cell| cell.load(Ordering::Acquire) == self.view)
    }
}

#[repr(align(64))]
struct PlacedShard(RwLock<Option<FxHashMap<u64, PlacedEntries>>>);

// 64 cache-line-aligned RwLock shards: concurrent hits share read locks without
// false sharing or stalls across `tex-make` and recording threads.
fn placed_slots(addr: u64) -> &'static RwLock<Option<FxHashMap<u64, PlacedEntries>>> {
    static SHARDS: [PlacedShard; 64] = [const { PlacedShard(RwLock::new(None)) }; 64];
    // Mix high bits too, since title addresses are often 64 KiB aligned.
    &SHARDS[(addr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize].0
}

/// Raw `VkImageView` currently stored in each Set 1 slot (`1..SAMPLED_COUNT`).
/// Checked before resetting a retired slot back to the stand-in so a reused
/// ring slot is never clobbered. Kept as a direct `.bss` array to skip `OnceLock`
/// and heap indirection on every `placed_cache` hit.
static SLOT_VIEWS: [AtomicU64; victory_vulkan::pipeline::SAMPLED_COUNT as usize] =
    [const { AtomicU64::new(0) }; victory_vulkan::pipeline::SAMPLED_COUNT as usize];

#[inline]
fn slot_views() -> &'static [AtomicU64] {
    &SLOT_VIEWS
}

fn record_slot_view(slot: u32, view_raw: u64) {
    if let Some(cell) = slot_views().get(slot as usize) {
        let was = cell.swap(view_raw, Ordering::AcqRel);
        // A ring slot handed to another texture: cached root tables naming it go stale.
        if was != 0 && was != view_raw {
            crate::list::table_cache::bump_generation();
        }
    }
}

/// Resets Set 1 `slot` back to the stand-in texture if it still holds `view_raw`.
pub(crate) fn clear_sampled_slot_if(slot: u32, view_raw: u64) {
    if slot == 0 || view_raw == 0 {
        return;
    }
    let Some(cell) = SLOT_VIEWS.get(slot as usize) else {
        return;
    };
    if cell
        .compare_exchange(view_raw, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
        && let Some(bound) = BOUND.get().and_then(|b| b.as_ref())
    {
        bound.clear_sampled(slot);
        slots::release(slot);
    }
}

/// Removes cached Set 1 and Set 2 slot mappings for `key` (ordinary and placed)
/// so retired or evicted textures are never handed out again.
pub(crate) fn forget_texture_slots(key: usize) {
    if SLOTS.read().as_ref().is_some_and(|m| m.contains_key(&key))
        && let Some(m) = SLOTS.write().as_mut()
    {
        m.remove(&key);
    }
    let shard = placed_slots(key as u64);
    if shard.read().as_ref().is_some_and(|m| m.contains_key(&(key as u64)))
        && let Some(m) = shard.write().as_mut()
    {
        m.remove(&(key as u64));
    }
    super::storage_textures::forget_storage_slots(key);
}

/// Binds a real title texture (`resource`, `plane`, `view_dxgi`) into Descriptor
/// Set 1 and returns its Set 1 slot index (`1..PLACED_BASE`), or `0` (stand-in
/// white texture) if the resource cannot be bound.
pub(crate) fn bind_sampled_texture(resource: usize, first: u32, plane: Plane, view_dxgi: u32, shape: ViewShape) -> u32 {
    if resource == 0 {
        return 0;
    }
    let cache_dxgi = if plane == Plane::Default { view_dxgi } else { 0 };
    // The view's first mip (bits 28..31; DXGI formats are far below them).
    let view_key = shape.key(cache_dxgi) | (u64::from(first.min(15)) << 28);
    let now = crate::resource::texture_memory(resource as crate::object::This)
        .map(|(ptr, desc)| (ptr as usize, desc));
    {
        let guard = SLOTS.read();
        if let Some(entries) = guard.as_ref().and_then(|m| m.get(&resource)) {
            let mem_matches = entries.iter().all(|(_, _, _, then)| *then == now);
            let stale = mem_matches && crate::hazard::stale(resource);
            // The same description over rewritten memory: the image is written
            // again in place (`VICTORY_REMAKE_IN_PLACE=1`) and its slots stay.
            let slot_now = entries.iter().find(|&&(p, f, _, _)| p == plane && f == view_key).map(|e| e.2);
            if stale && crate::target::remake_in_place_enabled() {
                // Not under the lock: it submits GPU work.
                drop(guard);
                let remade = now.as_ref().is_some_and(|(addr, desc)| {
                    crate::record::shared().is_some_and(|r| {
                        crate::target::remake_in_place(r.device(), resource, *addr as u64, desc, 0, 0, false)
                    })
                });
                if remade {
                    if let Some(slot) = slot_now {
                        crate::target::touch(resource);
                        victory_vulkan::stats::slot_named(slot);
                        return slot;
                    }
                } else {
                    if let Some(m) = SLOTS.write().as_mut() {
                        m.remove(&resource);
                    }
                    crate::hazard::retiring(resource, crate::hazard::Reason::Stale);
                    crate::target::retire(resource);
                }
            } else if !mem_matches || stale {
                drop(guard);
                if let Some(m) = SLOTS.write().as_mut() {
                    m.remove(&resource);
                }
                crate::hazard::retiring(resource, if mem_matches { crate::hazard::Reason::Stale } else { crate::hazard::Reason::DescChanged });
                crate::target::retire(resource);
            } else if let Some(&(_, _, slot, _)) =
                entries.iter().find(|&&(p, f, _, _)| p == plane && f == view_key)
            {
                drop(guard);
                crate::target::touch(resource);
                // Glyphs the CPU wrote since go into the same image.
                if let Some(recorder) = crate::record::shared() {
                    crate::target::refresh_mapped(recorder.device(), resource);
                }
                victory_vulkan::stats::slot_named(slot);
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
    let Some((view_raw, shader_read_only)) = crate::target::sampled_view(
        recorder.device(),
        resource as crate::object::This,
        first,
        plane,
        cache_dxgi,
        shape,
    ) else {
        return 0;
    };
    crate::counters::SAMPLED_RING.bind();
    let slot = if slots::enabled() {
        let Some(slot) = slots::reserve(false) else { return 0 };
        slot
    } else {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        1 + NEXT.fetch_add(1, Ordering::Relaxed) % (PLACED_BASE - 1)
    };
    crate::target::probe_dump(resource);
    victory_vulkan::stats::slot_rebound(slot);
    record_slot_view(slot, view_raw);
    bound.update_sampled_raw(slot, view_raw, shader_read_only);
    if !crate::target::note_bound_slot(resource, slot, view_raw) {
        clear_sampled_slot_if(slot, view_raw);
        return 0;
    }
    {
        let mut guard = SLOTS.write();
        let entries = guard.get_or_insert_with(FxHashMap::default).entry(resource).or_default();
        if let Some(existing) = entries
            .iter_mut()
            .find(|(p, f, _, _)| *p == plane && *f == view_key)
        {
            *existing = (plane, view_key, slot, now);
        } else {
            entries.push((plane, view_key, slot, now));
        }
    }
    if said_bind() {
        tracing::info!(
            resource = format_args!("{resource:#x}"),
            ?plane,
            view_dxgi = cache_dxgi,
            slot,
            shader_read_only,
            at = format_args!("{:#x}", now.map_or(0, |(p, _)| p)),
            desc = ?now.map(|(_, d)| d),
            "bound real title texture into Descriptor Set 1"
        );
    }
    slot
}

fn reserve_placed_slot() -> Option<u32> {
    static NEXT_PLACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(PLACED_BASE);
    if slots::enabled() {
        slots::reserve(true)
    } else {
        let raw_slot = NEXT_PLACED.fetch_add(1, Ordering::Relaxed);
        Some(PLACED_BASE + ((raw_slot - PLACED_BASE) % (victory_vulkan::pipeline::SAMPLED_COUNT - PLACED_BASE)))
    }
}

/// The slot of the placed texture at `addr` if its image exists and is still
/// what the title has there. A stale or description-changed one is retired and
/// forgotten, so the next [`make_placed_texture`] makes it again and nobody is
/// handed the retired image's slot meanwhile. Never detiles or uploads an image:
/// if only a secondary `(first, plane, view_key)` view is missing on an already
/// live image, that view is cached inline under the shard lock so `MISS_VIEW`
/// never bounces to `tex_lazy`.
pub(crate) fn placed_texture_cached(
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u32> {
    placed_texture_lookup(addr, desc, first, plane, view_dxgi, shape, false)
}

/// [`placed_texture_cached`] for a stamp on a job thread: an image pending in another thread's
/// detile batch is waited for `VICTORY_PENDING_JOB_WAIT_US` (default 1500, `0` = unbounded),
/// then `None` (`MISS_PENDING`): the stamp owes it to a worker. Never hands out an unsubmitted upload.
pub(crate) fn placed_texture_cached_job(
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u32> {
    placed_texture_lookup(addr, desc, first, plane, view_dxgi, shape, true)
}

#[allow(clippy::too_many_arguments)]
fn placed_texture_lookup(
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
    job: bool,
) -> Option<u32> {
    if addr < 0x10000 {
        return None;
    }
    let cache_dxgi = if plane == Plane::Default { view_dxgi } else { 0 };
    let view_key = shape.key(cache_dxgi);
    let map = placed_slots(addr).read();
    let Some(entries) = map.as_ref().and_then(|m| m.get(&addr)) else {
        cache_miss(&MISS_ABSENT);
        return None;
    };
    let phys_sig = desc.phys_signature();
    let desc_matches = entries.iter().all(|(_, _, _, _, then)| then.phys_signature() == phys_sig);
    // A small texture the CPU rewrote in place since its image was made (the CPU
    // occlusion buffer, `placed_volatile`) is stale too; one the GPU wrote never is.
    let stale = desc_matches && crate::hazard::stale(addr as usize);
    let (owner, written) =
        if desc_matches && !stale { crate::hazard::placed_owner_written(addr, desc) } else { (addr as usize, false) };
    let pending_remake = desc_matches && !stale && crate::target::is_remake_pending(addr as usize);
    let dirty_volatile = desc_matches
        && !stale
        && !pending_remake
        && owner == addr as usize
        && !written
        && super::placed_volatile::rewritten(addr, desc);
    if desc_matches && (stale || dirty_volatile || pending_remake) && crate::target::remake_in_place_enabled() {
        // The image and Set 1 slots stay; `make_placed_texture` writes the
        // image again in place and, when it cannot, retires it then.
        drop(map);
        if !pending_remake {
            crate::target::mark_remake_pending(addr as usize);
        }
        return None;
    }
    if !desc_matches || stale || dirty_volatile || pending_remake {
        let sentinel = entries.first().map(|e| (e.3.slot, e.3.owner, e.3.view));
        drop(map);
        let removed = {
            let mut write = placed_slots(addr).write();
            write.as_mut().is_some_and(|m| {
                m.get(&addr).is_some_and(|e| e.first().map(|x| (x.3.slot, x.3.owner, x.3.view)) == sentinel)
                    && m.remove(&addr).is_some()
            })
        };
        if removed {
            cache_miss(if !desc_matches { &MISS_DESC } else if stale || pending_remake { &MISS_STALE } else { &MISS_REWRITTEN });
            super::placed_volatile::forget(addr);
            crate::hazard::retiring(addr as usize, if desc_matches { crate::hazard::Reason::Stale } else { crate::hazard::Reason::DescChanged });
            crate::target::retire(addr as usize);
            // Retiring set every Set 1 slot of the old image to the stand-in: the texture's
            // other descriptors are stamped again too (this one is making its own).
            crate::target::reopen_dead::reopen(&[addr as usize]);
        }
        return None;
    }
    if let Some(&(_, _, _, binding, _)) = entries.iter().find(|&&(f, p, v, _, _)| f == first && p == plane && v == view_key) {
        drop(map);
        // Retirement forgets slots under the image key, but placed views are
        // indexed by address. Another live alias at that address is not proof
        // that this particular slot still points to the selected image.
        if !binding.current(owner) {
            cache_miss(&MISS_OWNER);
            return None;
        }
        if !crate::target::touch(owner) && owner != addr as usize {
            cache_miss(&MISS_EVICTED);
            return None;
        }
        if !pending_done(owner, job) {
            cache_miss(&MISS_PENDING);
            return None;
        }
        let slot = binding.slot;
        cache_miss(&HITS);
        victory_vulkan::stats::slot_named(slot);
        return Some(slot);
    }
    // Secondary view miss on an already-live image: drop the shard lock before
    // waiting on any pending GPU detile or creating the view, then re-acquire to record.
    drop(map);
    if !pending_done(owner, job) {
        cache_miss(&MISS_PENDING);
        return None;
    }
    if let Some(bound) = BOUND.get().and_then(|b| b.as_ref())
        && let Some(recorder) = crate::record::shared()
        && let Some((view_raw, sro)) = crate::target::view_for_placed_existing(
            recorder.device(), owner, owner != addr as usize, desc, first, plane, cache_dxgi, shape,
        )
        && let Some(slot) = reserve_placed_slot()
    {
        record_slot_view(slot, view_raw);
        bound.update_sampled_raw(slot, view_raw, sro);
        if crate::target::note_bound_slot(owner, slot, view_raw) {
            let mut map = placed_slots(addr).write();
            if let Some(entries) = map.as_mut().and_then(|m| m.get_mut(&addr)) {
                if let Some(&(_, _, _, existing, _)) = entries.iter().find(|&&(f, p, v, _, _)| f == first && p == plane && v == view_key) {
                    drop(map);
                    clear_sampled_slot_if(slot, view_raw);
                    cache_miss(if existing.current(owner) { &HITS } else { &MISS_OWNER });
                    return existing.current(owner).then_some(existing.slot);
                }
                entries.push((first, plane, view_key, PlacedBinding { slot, owner, view: view_raw }, *desc));
                drop(map);
                crate::counters::PLACED_RING.bind();
                victory_vulkan::stats::slot_rebound(slot);
                cache_miss(&HITS);
                return Some(slot);
            }
            drop(map);
        }
        clear_sampled_slot_if(slot, view_raw);
    }
    cache_miss(&MISS_VIEW);
    None
}

/// Binds a `View::Placed` 2D texture at `addr` into Descriptor Set 1 via
/// Vulkan 1.4 `hostImageCopy` and returns its slot (`PLACED_BASE..`), or `0`.
pub(crate) fn bind_placed_texture(
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> u32 {
    let _t = crate::counters::time(crate::counters::Stage::BindPlaced);
    let cached = crate::counters::time(crate::counters::Stage::PlacedCached);
    let hit = placed_texture_cached(addr, desc, first, plane, view_dxgi, shape);
    cached.done();
    hit.unwrap_or_else(|| make_placed_texture(addr, desc, first, plane, view_dxgi, shape))
}

/// The image and the slot of [`bind_placed_texture`] when there is none yet:
/// the slow part (readability, image, detile, upload). Worker threads call it.
pub(crate) fn make_placed_texture(
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> u32 {
    if addr < 0x10000 {
        return 0;
    }
    let cache_dxgi = if plane == Plane::Default { view_dxgi } else { 0 };
    let view_key = shape.key(cache_dxgi);
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return 0;
    };
    let Some(recorder) = crate::record::shared() else {
        return 0;
    };
    // A stale or volatile texture whose image is written again (`VICTORY_REMAKE_IN_PLACE=1`):
    // its slots are still the cached ones.
    if crate::target::take_remake_pending(addr as usize) {
        let in_batch = crate::target::gpu_detile::in_batch();
        if in_batch { crate::target::gpu_detile::mark_pending_owner(addr as usize, 0); }
        let remade = crate::target::remake_in_place(recorder.device(), addr as usize, addr, desc, 0, 0, true);
        if remade {
            super::placed_volatile::made(addr, desc);
            let slot_now = placed_slots(addr).read().as_ref().and_then(|m| m.get(&addr)).and_then(|entries| {
                entries.iter().find(|&&(f, p, v, _, _)| f == first && p == plane && v == view_key).map(|e| e.3).filter(|b| b.current(addr as usize)).map(|b| b.slot)
            });
            if let Some(slot) = slot_now {
                crate::target::touch(addr as usize);
                victory_vulkan::stats::slot_named(slot);
                return slot;
            }
        } else {
            if in_batch { crate::target::gpu_detile::unmark_pending_owner(addr as usize, 0); }
            super::placed_volatile::forget(addr);
            if let Some(m) = placed_slots(addr).write().as_mut() {
                m.remove(&addr);
            }
            crate::hazard::retiring(addr as usize, crate::hazard::Reason::Stale);
            crate::target::retire(addr as usize);
            crate::target::reopen_dead::reopen(&[addr as usize]);
        }
    }
    let view_timer = crate::counters::time(crate::counters::Stage::PlacedView);
    let view_made = crate::target::sampled_placed_view(recorder.device(), addr, desc, first, plane, cache_dxgi, shape);
    view_timer.done();
    let Some((view_raw, shader_read_only)) = view_made else { return 0; };
    crate::counters::PLACED_RING.bind();
    let Some(slot) = reserve_placed_slot() else { return 0; };
    victory_vulkan::stats::slot_rebound(slot);
    let slot_timer = crate::counters::time(crate::counters::Stage::SlotBind);
    record_slot_view(slot, view_raw);
    bound.update_sampled_raw(slot, view_raw, shader_read_only);
    slot_timer.done();
    let note_timer = crate::counters::time(crate::counters::Stage::NoteBound);
    let owner = crate::hazard::placed_owner(addr, desc);
    let noted = crate::target::note_bound_slot(owner, slot, view_raw);
    note_timer.done();
    if !noted {
        clear_sampled_slot_if(slot, view_raw);
        return 0;
    }
    let binding = PlacedBinding { slot, owner, view: view_raw };
    let _map_timer = crate::counters::time(crate::counters::Stage::PlacedMap);
    {
        let mut guard = placed_slots(addr).write();
        let entries = guard.get_or_insert_with(FxHashMap::default).entry(addr).or_default();
        if let Some(existing) = entries.iter_mut().find(|(f, p, v, _, _)| *f == first && *p == plane && *v == view_key) {
            *existing = (first, plane, view_key, binding, *desc);
        } else {
            entries.push((first, plane, view_key, binding, *desc));
        }
    }
    super::placed_volatile::made(addr, desc);
    if said_bind() {
        tracing::info!(addr = format_args!("{addr:#x}"), slot, "bound placed title texture into Descriptor Set 1 via hostImageCopy");
    }
    slot
}

/// Whether a texture bind is logged: the first 32, then at powers of two.
fn said_bind() -> bool {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    n <= 32 || n.is_power_of_two()
}

#[cfg(test)]
pub(crate) fn test_seed_sampled_slot_with(
    resource: usize,
    plane: Plane,
    view_dxgi: u32,
    slot: u32,
    mem_key: Option<(usize, crate::resource::ResourceDesc)>,
) {
    let mut guard = SLOTS.write();
    guard.get_or_insert_with(FxHashMap::default).entry(resource).or_default().push((plane, u64::from(view_dxgi), slot, mem_key));
}

/// Seeds a placed texture's cached slot (what [`make_placed_texture`] leaves), for benches.
#[cfg(test)]
pub(crate) fn test_seed_placed_slot(addr: u64, desc: &crate::resource::ResourceDesc, first: u32, view_dxgi: u32, slot: u32) {
    let view_key = ViewShape::PLAIN.key(view_dxgi);
    let binding = PlacedBinding { slot, owner: addr as usize, view: slot_views()[slot as usize].load(Ordering::Acquire) };
    let mut guard = placed_slots(addr).write();
    guard.get_or_insert_with(FxHashMap::default).entry(addr).or_default().push((first, Plane::Default, view_key, binding, *desc));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placed_cache_rejects_another_live_alias_and_recycled_slots() {
        let _serial = crate::test_serial::lock();
        let slot = PLACED_BASE + 12;
        let binding = PlacedBinding { slot, owner: 111, view: 222 };
        record_slot_view(slot, 222);
        assert!(binding.current(111));
        assert!(!binding.current(333));
        record_slot_view(slot, 444);
        assert!(!binding.current(111));
        clear_sampled_slot_if(slot, 444);
        assert!(!binding.current(111));
    }

    #[test]
    fn clear_sampled_slot_if_only_clears_matching_view_raw() {
        let _serial = crate::test_serial::lock();
        let slot = PLACED_BASE + 7;
        record_slot_view(slot, 0x1111_2222);
        clear_sampled_slot_if(slot, 0x9999_0000);
        assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0x1111_2222);
        clear_sampled_slot_if(slot, 0x1111_2222);
        assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0);
    }

    #[test]
    fn placed_slots_hold_multiple_first_views_and_forget_clears_them() {
        let _serial = crate::test_serial::lock();
        let addr = 0x4000_0000u64;
        let desc = crate::resource::ResourceDesc::sampled(71, 256, 256);
        {
            let mut guard = placed_slots(addr).write();
            let entries = guard.get_or_insert_with(FxHashMap::default).entry(addr).or_default();
            entries.push((0, Plane::Default, 0, PlacedBinding { slot: PLACED_BASE + 1, owner: addr as usize, view: 0 }, desc));
            entries.push((2, Plane::Default, 0, PlacedBinding { slot: PLACED_BASE + 2, owner: addr as usize, view: 0 }, desc));
        }
        let guard = placed_slots(addr).read();
        let entries = guard.as_ref().unwrap().get(&addr).unwrap();
        assert_eq!(entries.len(), 2);
        drop(guard);

        forget_texture_slots(addr as usize);
        assert!(placed_slots(addr).read().as_ref().is_none_or(|m| !m.contains_key(&addr)));
    }

    #[test]
    fn sampled_slots_separate_planes_and_view_formats_for_same_resource() {
        let _serial = crate::test_serial::lock();
        let res = 0x5555_0000usize;
        {
            let mut guard = SLOTS.write();
            let entries = guard.get_or_insert_with(FxHashMap::default).entry(res).or_default();
            entries.push((Plane::Depth, 0, 11, None));
            entries.push((Plane::Stencil, 0, 12, None));
            entries.push((Plane::Default, 42, 13, None));
            entries.push((Plane::Default, 41, 14, None));
        }
        {
            let guard = SLOTS.read();
            let entries = guard.as_ref().unwrap().get(&res).unwrap();
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Depth).map(|e| e.2), Some(11));
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Stencil).map(|e| e.2), Some(12));
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Default && e.1 == 42).map(|e| e.2), Some(13));
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Default && e.1 == 41).map(|e| e.2), Some(14));
        }
        forget_texture_slots(res);
        assert!(SLOTS.read().as_ref().is_none_or(|m| !m.contains_key(&res)));
    }

    #[test]
    fn placed_cache_concurrent_hits_and_sharded_counters_agree() {
        let _serial = crate::test_serial::lock();
        let addr = 0x6000_0000u64;
        let slot = PLACED_BASE + 33;
        let desc = crate::resource::ResourceDesc::sampled(71, 128, 128);
        record_slot_view(slot, 0xABCD_EF01);
        test_seed_placed_slot(addr, &desc, 0, 0, slot);
        let hits_before = HITS.get();
        let absent_before = MISS_ABSENT.get();
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || {
                    for _ in 0..64 {
                        assert_eq!(placed_texture_cached(addr, &desc, 0, Plane::Default, 0, ViewShape::PLAIN), Some(slot));
                    }
                    assert_eq!(placed_texture_cached(addr + 0x10000, &desc, 0, Plane::Default, 0, ViewShape::PLAIN), None);
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(HITS.get() - hits_before, 4 * 64);
        assert_eq!(MISS_ABSENT.get() - absent_before, 4);
        forget_texture_slots(addr as usize);
        clear_sampled_slot_if(slot, 0xABCD_EF01);
    }
}
