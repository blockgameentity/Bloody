//! Which memory types an image may live in, read from the adapter's table.

use ash::vk;

/// The bytes of the heap memory type `index` lives in, or zero for a type the
/// adapter does not report.
pub fn heap_bytes(properties: &vk::PhysicalDeviceMemoryProperties, index: u32) -> u64 {
    if index >= properties.memory_type_count {
        return 0;
    }
    let Some(ty) = properties.memory_types.get(index as usize) else {
        return 0;
    };
    properties
        .memory_heaps
        .get(ty.heap_index as usize)
        .map_or(0, |heap| heap.size)
}

/// Whether memory type `index` is a large BAR: device-local and CPU-visible,
/// inside a heap at least 90% of the largest device-local heap (`PLAN.md`
/// §2.1 rule 1).
pub fn is_large_bar(properties: &vk::PhysicalDeviceMemoryProperties, index: u32) -> bool {
    let Some(ty) = properties.memory_types.get(index as usize) else {
        return false;
    };
    let both = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    if !ty.property_flags.contains(both) {
        return false;
    }
    let largest = properties
        .memory_types
        .iter()
        .filter(|ty| {
            ty.property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .map(|ty| {
            properties
                .memory_heaps
                .get(ty.heap_index as usize)
                .map_or(0, |heap| heap.size)
        })
        .max()
        .unwrap_or(0);
    heap_bytes(properties, index) * 10 >= largest * 9
}

/// Whether the adapter has unified memory (an APU such as the Steam Deck's
/// Van Gogh under RADV): a `DEVICE_LOCAL | HOST_VISIBLE` type exists and every
/// device-local type shares its heap with such a type (RADV lists a plain
/// `DEVICE_LOCAL` type on the same heap as the visible one when there is no
/// dedicated VRAM). Then "VRAM placement" copies RAM to RAM and should stay
/// off, and title memory should be imported or aliased rather than copied.
/// Detection only (`docs/design/steamdeck.md`); nothing consumes it yet.
pub fn is_uma(properties: &vk::PhysicalDeviceMemoryProperties) -> bool {
    let types = &properties.memory_types[..properties.memory_type_count as usize];
    let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let visible_heaps: Vec<u32> = types
        .iter()
        .filter(|t| t.property_flags.contains(dl | hv))
        .map(|t| t.heap_index)
        .collect();
    !visible_heaps.is_empty()
        && types
            .iter()
            .filter(|t| t.property_flags.contains(dl))
            .all(|t| visible_heaps.contains(&t.heap_index))
}

/// Whether a texture may be homed in memory type `index`.
///
/// A `DEVICE_LOCAL | HOST_VISIBLE` type that is *not* a large BAR is the
/// 256 MiB window of an old card (a GTX 1060's BAR1), which `PLAN.md` §2.1
/// rule 1 says is never where a title's memory goes. Every other type is
/// judged by the driver's own requirement bits, which is all a fallback card
/// can be judged by.
pub fn homes_images(properties: &vk::PhysicalDeviceMemoryProperties, index: u32) -> bool {
    let Some(ty) = properties.memory_types.get(index as usize) else {
        return false;
    };
    let host_visible = ty
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
    !host_visible || is_large_bar(properties, index)
}
