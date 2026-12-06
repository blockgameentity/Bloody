//! Title textures into Descriptor Set 1: one slot per image, made again in a
//! slot of its own when the texture at a key is another one (another
//! description, or memory a remap or streamed read changed: `crate::target`).

use std::collections::HashMap;

use parking_lot::Mutex;

use super::vulkan::BOUND;

/// Set 1 is split in two disjoint rings: ordinary textures take `1..PLACED_BASE`,
/// `View::Placed` ones `PLACED_BASE..SAMPLED_COUNT`. They used to overlap on
/// 128..255 and wrap onto slots a recorded draw still named once more than
/// 255 textures were bound between submissions (`docs/vulkan-1.4.md` step 5;
/// `victory_vulkan::stats` counts any reuse in flight).
const PLACED_BASE: u32 = victory_vulkan::pipeline::SAMPLED_COUNT / 2;

/// Binds a real title texture (`resource`) into Descriptor Set 1 and returns
/// its Set 1 slot index (`1..PLACED_BASE`), or `0` (stand-in white texture) if the
/// resource cannot be bound.
pub(crate) fn bind_sampled_texture(resource: usize) -> u32 {
    if resource == 0 {
        return 0;
    }
    // By the resource, with what it was when bound: a resource object freed
    // and another made at the same address is another texture, and so is one
    // whose memory a remap or a streamed read changed (`target::stale`).
    static SLOTS: Mutex<Option<HashMap<usize, (u32, Option<(usize, crate::resource::ResourceDesc)>)>>> =
        Mutex::new(None);
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    let now = crate::resource::texture_memory(resource as crate::object::This)
        .map(|(ptr, desc)| (ptr as usize, desc));
    {
        let kept = SLOTS.lock().as_ref().and_then(|m| m.get(&resource)).copied();
        if let Some((slot, then)) = kept {
            if then == now && !crate::target::stale(resource) {
                // Glyphs the CPU wrote since go into the same image.
                if let Some(recorder) = crate::record::shared() {
                    crate::target::refresh_mapped(recorder.device(), resource);
                }
                victory_vulkan::stats::slot_named(slot);
                return slot;
            }
            crate::target::retire(resource);
        }
    }
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return 0;
    };
    let Some(recorder) = crate::record::shared() else {
        return 0;
    };
    let Some((view_raw, shader_read_only)) =
        crate::target::sampled_view(recorder.device(), resource as crate::object::This)
    else {
        return 0;
    };
    let raw_slot = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::counters::SAMPLED_RING.bind();
    let slot = 1 + ((raw_slot - 1) % (PLACED_BASE - 1));
    crate::target::probe_dump(resource);
    victory_vulkan::stats::slot_rebound(slot);
    bound.update_sampled_raw(slot, view_raw, shader_read_only);
    SLOTS
        .lock()
        .get_or_insert_with(HashMap::new)
        .insert(resource, (slot, now));
    if said_bind() {
        tracing::info!(
            resource = format_args!("{resource:#x}"),
            slot,
            shader_read_only,
            at = format_args!("{:#x}", now.map_or(0, |(p, _)| p)),
            desc = ?now.map(|(_, d)| d),
            "bound real title texture into Descriptor Set 1"
        );
    }
    slot
}

/// By the address and the description: the title places another texture
/// where one was, and maps other pages under the same one (`target::stale`).
static PLACED_SLOTS: Mutex<Option<HashMap<u64, (u32, crate::resource::ResourceDesc, u32)>>> = Mutex::new(None);

/// The slot of the placed texture at `addr` if its image exists and is still
/// what the title has there. A stale one is retired and forgotten, so the next
/// [`make_placed_texture`] makes it again and nobody is handed the retired
/// image's slot meanwhile. Never makes an image: this is the part a guest
/// thread may do.
pub(crate) fn placed_texture_cached(addr: u64, desc: &crate::resource::ResourceDesc, first: u32) -> Option<u32> {
    if addr < 0x10000 {
        return None;
    }
    let mut map = PLACED_SLOTS.lock();
    let &(slot, then, then_first) = map.as_ref()?.get(&addr)?;
    if then == *desc && then_first == first && !crate::target::stale(addr as usize) {
        victory_vulkan::stats::slot_named(slot);
        return Some(slot);
    }
    crate::target::retire(addr as usize);
    if let Some(m) = map.as_mut() {
        m.remove(&addr);
    }
    None
}

/// Binds a `View::Placed` 2D texture at `addr` into Descriptor Set 1 via
/// Vulkan 1.4 `hostImageCopy` and returns its slot (`PLACED_BASE..`), or `0`.
pub(crate) fn bind_placed_texture(addr: u64, desc: &crate::resource::ResourceDesc, first: u32) -> u32 {
    placed_texture_cached(addr, desc, first).unwrap_or_else(|| make_placed_texture(addr, desc, first))
}

/// The image and the slot of [`bind_placed_texture`] when there is none yet:
/// the slow part (readability, image, detile, upload). Worker threads call it.
pub(crate) fn make_placed_texture(addr: u64, desc: &crate::resource::ResourceDesc, first: u32) -> u32 {
    if addr < 0x10000 {
        return 0;
    }
    static NEXT_PLACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(PLACED_BASE);
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return 0;
    };
    let Some(recorder) = crate::record::shared() else {
        return 0;
    };
    let Some((view_raw, shader_read_only)) =
        crate::target::sampled_placed_view(recorder.device(), addr, desc, first)
    else {
        return 0;
    };
    let raw_slot = NEXT_PLACED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::counters::PLACED_RING.bind();
    let slot = PLACED_BASE + ((raw_slot - PLACED_BASE) % (victory_vulkan::pipeline::SAMPLED_COUNT - PLACED_BASE));
    victory_vulkan::stats::slot_rebound(slot);
    bound.update_sampled_raw(slot, view_raw, shader_read_only);
    PLACED_SLOTS
        .lock()
        .get_or_insert_with(HashMap::new)
        .insert(addr, (slot, *desc, first));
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
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    n <= 32 || n.is_power_of_two()
}
