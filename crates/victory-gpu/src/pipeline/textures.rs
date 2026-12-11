//! Title textures into Descriptor Set 1: one slot per image, made again in a
//! slot of its own when the texture at a key is another one (another
//! description, or memory a remap or streamed read changed: `crate::target`).

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use smallvec::SmallVec;

use super::vulkan::BOUND;
use crate::target::Plane;
use victory_vulkan::view_shape::ViewShape;

/// Set 1 is split in two disjoint rings: ordinary textures take `1..PLACED_BASE`,
/// `View::Placed` ones `PLACED_BASE..SAMPLED_COUNT`. They used to overlap on
/// 128..255 and wrap onto slots a recorded draw still named once more than
/// 255 textures were bound between submissions (`docs/vulkan-1.4.md` step 5;
/// `victory_vulkan::stats` counts any reuse in flight).
const PLACED_BASE: u32 = victory_vulkan::pipeline::SAMPLED_COUNT / 2;

type SlotEntries = SmallVec<[(Plane, u64, u32, Option<(usize, crate::resource::ResourceDesc)>); 2]>;
static SLOTS: Mutex<Option<HashMap<usize, SlotEntries>>> = Mutex::new(None);

/// By address: `(first_mip, plane, view_dxgi, set1_slot, desc)` pairs cached for
/// `addr`, so multiple mip-shifted, plane, or typed views share one `VkImage`.
type PlacedEntries = SmallVec<[(u32, Plane, u64, u32, crate::resource::ResourceDesc); 2]>;
static PLACED_SLOTS: Mutex<Option<HashMap<u64, PlacedEntries>>> = Mutex::new(None);

/// Raw `VkImageView` currently stored in each Set 1 slot (`1..SAMPLED_COUNT`).
/// Checked before resetting a retired slot back to the stand-in so a reused
/// ring slot is never clobbered.
static SLOT_VIEWS: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn slot_views() -> &'static [AtomicU64] {
    SLOT_VIEWS.get_or_init(|| {
        (0..victory_vulkan::pipeline::SAMPLED_COUNT)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

fn record_slot_view(slot: u32, view_raw: u64) {
    if let Some(cell) = slot_views().get(slot as usize) {
        cell.store(view_raw, Ordering::Release);
    }
}

/// Resets Set 1 `slot` back to the stand-in texture if it still holds `view_raw`.
pub(crate) fn clear_sampled_slot_if(slot: u32, view_raw: u64) {
    if slot == 0 || view_raw == 0 {
        return;
    }
    let Some(views) = SLOT_VIEWS.get() else {
        return;
    };
    let Some(cell) = views.get(slot as usize) else {
        return;
    };
    if cell
        .compare_exchange(view_raw, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
        && let Some(bound) = BOUND.get().and_then(|b| b.as_ref())
    {
        bound.clear_sampled(slot);
    }
}

/// Removes cached Set 1 and Set 2 slot mappings for `key` (ordinary and placed)
/// so retired or evicted textures are never handed out again.
pub(crate) fn forget_texture_slots(key: usize) {
    if let Some(m) = SLOTS.lock().as_mut() {
        m.remove(&key);
    }
    if let Some(m) = PLACED_SLOTS.lock().as_mut() {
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
        let mut guard = SLOTS.lock();
        if let Some(entries) = guard.as_ref().and_then(|m| m.get(&resource)) {
            let mem_matches = entries.iter().all(|(_, _, _, then)| *then == now);
            if !mem_matches || crate::hazard::stale(resource) {
                if let Some(m) = guard.as_mut() {
                    m.remove(&resource);
                }
                drop(guard);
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
    let raw_slot = {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    };
    crate::counters::SAMPLED_RING.bind();
    let slot = 1 + ((raw_slot - 1) % (PLACED_BASE - 1));
    crate::target::probe_dump(resource);
    victory_vulkan::stats::slot_rebound(slot);
    record_slot_view(slot, view_raw);
    bound.update_sampled_raw(slot, view_raw, shader_read_only);
    if !crate::target::note_bound_slot(resource, slot, view_raw) {
        clear_sampled_slot_if(slot, view_raw);
        return 0;
    }
    {
        let mut guard = SLOTS.lock();
        let entries = guard.get_or_insert_with(HashMap::new).entry(resource).or_default();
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

/// The slot of the placed texture at `addr` if its image exists and is still
/// what the title has there. A stale or description-changed one is retired and
/// forgotten, so the next [`make_placed_texture`] makes it again and nobody is
/// handed the retired image's slot meanwhile. Never makes an image: this is the
/// part a guest thread may do.
pub(crate) fn placed_texture_cached(
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u32> {
    if addr < 0x10000 {
        return None;
    }
    let cache_dxgi = if plane == Plane::Default { view_dxgi } else { 0 };
    let view_key = shape.key(cache_dxgi);
    let mut map = PLACED_SLOTS.lock();
    let entries = map.as_ref()?.get(&addr)?;
    let desc_matches = entries.iter().all(|(_, _, _, _, then)| then == desc);
    // A small texture the CPU rewrote in place since its image was made (the CPU
    // occlusion buffer, `placed_volatile`) is stale too; one the GPU wrote never is.
    let rewritten = || {
        crate::hazard::placed_owner(addr, desc) == addr as usize
            && !crate::hazard::gpu_written(addr as usize)
            && super::placed_volatile::rewritten(addr, desc)
    };
    if !desc_matches || crate::hazard::stale(addr as usize) || rewritten() {
        super::placed_volatile::forget(addr);
        if let Some(m) = map.as_mut() {
            m.remove(&addr);
        }
        drop(map);
        crate::hazard::retiring(addr as usize, if desc_matches { crate::hazard::Reason::Stale } else { crate::hazard::Reason::DescChanged });
        crate::target::retire(addr as usize);
        return None;
    }
    let &(_, _, _, slot, _) = entries
        .iter()
        .find(|&&(f, p, v, _, _)| f == first && p == plane && v == view_key)?;
    drop(map);
    // A slot made through a GPU-written alias (`hazard::written_alias`) lives
    // as long as that image; its retire forgets the alias's slots, not these.
    let owner = crate::hazard::placed_owner(addr, desc);
    if !crate::target::touch(owner) && owner != addr as usize {
        if let Some(m) = PLACED_SLOTS.lock().as_mut() {
            m.remove(&addr);
        }
        return None;
    }
    victory_vulkan::stats::slot_named(slot);
    Some(slot)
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
    placed_texture_cached(addr, desc, first, plane, view_dxgi, shape)
        .unwrap_or_else(|| make_placed_texture(addr, desc, first, plane, view_dxgi, shape))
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
    static NEXT_PLACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(PLACED_BASE);
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return 0;
    };
    let Some(recorder) = crate::record::shared() else {
        return 0;
    };
    let Some((view_raw, shader_read_only)) = crate::target::sampled_placed_view(
        recorder.device(),
        addr,
        desc,
        first,
        plane,
        cache_dxgi,
        shape,
    ) else {
        return 0;
    };
    let raw_slot = NEXT_PLACED.fetch_add(1, Ordering::Relaxed);
    crate::counters::PLACED_RING.bind();
    let slot =
        PLACED_BASE + ((raw_slot - PLACED_BASE) % (victory_vulkan::pipeline::SAMPLED_COUNT - PLACED_BASE));
    victory_vulkan::stats::slot_rebound(slot);
    record_slot_view(slot, view_raw);
    bound.update_sampled_raw(slot, view_raw, shader_read_only);
    if !crate::target::note_bound_slot(crate::hazard::placed_owner(addr, desc), slot, view_raw) {
        clear_sampled_slot_if(slot, view_raw);
        return 0;
    }
    {
        let mut guard = PLACED_SLOTS.lock();
        let entries = guard.get_or_insert_with(HashMap::new).entry(addr).or_default();
        if let Some(existing) = entries
            .iter_mut()
            .find(|(f, p, v, _, _)| *f == first && *p == plane && *v == view_key)
        {
            *existing = (first, plane, view_key, slot, *desc);
        } else {
            entries.push((first, plane, view_key, slot, *desc));
        }
    }
    super::placed_volatile::made(addr, desc);
    if said_bind() {
        tracing::info!(
            addr = format_args!("{addr:#x}"),
            slot,
            "bound placed title texture into Descriptor Set 1 via hostImageCopy"
        );
    }
    slot
}

/// Whether a texture bind is logged: the first 32, then at powers of two (a
/// texture made again after a remap binds again, and streaming does that a lot).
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
    let mut guard = SLOTS.lock();
    let entries = guard.get_or_insert_with(HashMap::new).entry(resource).or_default();
    entries.push((plane, u64::from(view_dxgi), slot, mem_key));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_sampled_slot_if_only_clears_matching_view_raw() {
        let _serial = crate::test_serial::lock();
        let slot = PLACED_BASE + 7;
        record_slot_view(slot, 0x1111_2222);
        // Mismatched view must leave the slot untouched.
        clear_sampled_slot_if(slot, 0x9999_0000);
        assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0x1111_2222);
        // Matching view clears the cell back to 0.
        clear_sampled_slot_if(slot, 0x1111_2222);
        assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0);
    }

    #[test]
    fn placed_slots_hold_multiple_first_views_and_forget_clears_them() {
        let _serial = crate::test_serial::lock();
        let addr = 0x4000_0000u64;
        let desc = crate::resource::ResourceDesc::sampled(71, 256, 256);
        {
            let mut guard = PLACED_SLOTS.lock();
            let entries = guard.get_or_insert_with(HashMap::new).entry(addr).or_default();
            entries.push((0, Plane::Default, 0, PLACED_BASE + 1, desc));
            entries.push((2, Plane::Default, 0, PLACED_BASE + 2, desc));
        }
        let guard = PLACED_SLOTS.lock();
        let entries = guard.as_ref().unwrap().get(&addr).unwrap();
        assert_eq!(entries.len(), 2);
        drop(guard);

        forget_texture_slots(addr as usize);
        assert!(
            PLACED_SLOTS
                .lock()
                .as_ref()
                .is_none_or(|m| !m.contains_key(&addr))
        );
    }

    #[test]
    fn sampled_slots_separate_planes_and_view_formats_for_same_resource() {
        let _serial = crate::test_serial::lock();
        let res = 0x5555_0000usize;
        {
            let mut guard = SLOTS.lock();
            let entries = guard.get_or_insert_with(HashMap::new).entry(res).or_default();
            entries.push((Plane::Depth, 0, 11, None));
            entries.push((Plane::Stencil, 0, 12, None));
            entries.push((Plane::Default, 42, 13, None));
            entries.push((Plane::Default, 41, 14, None));
        }
        {
            let guard = SLOTS.lock();
            let entries = guard.as_ref().unwrap().get(&res).unwrap();
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Depth).map(|e| e.2), Some(11));
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Stencil).map(|e| e.2), Some(12));
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Default && e.1 == 42).map(|e| e.2), Some(13));
            assert_eq!(entries.iter().find(|e| e.0 == Plane::Default && e.1 == 41).map(|e| e.2), Some(14));
        }
        forget_texture_slots(res);
        assert!(SLOTS.lock().as_ref().is_none_or(|m| !m.contains_key(&res)));
    }
}
