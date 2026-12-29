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

/// Minimum size of a `DEVICE_LOCAL` heap (when paired with a separate host
/// heap) that indicates a discrete GPU with ReBAR / Large BAR rather than an
/// APU carveout. Steam Deck / AMD APUs expose <= 4 GiB carveouts, whereas
/// discrete ReBAR cards (e.g. RTX 4090 24 GiB, GTX 1060 6 GiB) are larger.
const DISCRETE_REBAR_MIN_DL_BYTES: u64 = 4 * (1 << 30) + 1;

/// Whether the adapter has unified memory given its Vulkan device type and
/// memory properties.
///
/// Discrete GPUs (`PhysicalDeviceType::DISCRETE_GPU`) are never UMA even when
/// ReBAR / Large BAR exposes the entire VRAM heap as `DEVICE_LOCAL | HOST_VISIBLE`.
/// Integrated GPUs (`PhysicalDeviceType::INTEGRATED_GPU`, e.g. Steam Deck Van
/// Gogh APU under RADV) are always UMA. Any other device type falls back to
/// [`is_uma`].
pub fn is_uma_for_device(
    device_type: vk::PhysicalDeviceType,
    properties: &vk::PhysicalDeviceMemoryProperties,
) -> bool {
    match device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => false,
        vk::PhysicalDeviceType::INTEGRATED_GPU => true,
        _ => is_uma(properties),
    }
}

/// Whether the adapter has unified memory (an APU such as the Steam Deck's
/// Van Gogh under RADV), inferred from `VkPhysicalDeviceMemoryProperties`
/// alone when `VkPhysicalDeviceType` is unavailable.
///
/// Returns `false` if:
/// - there is no `DEVICE_LOCAL | HOST_VISIBLE` memory type;
/// - any `DEVICE_LOCAL` memory type or non-zero-sized `DEVICE_LOCAL` heap
///   does not share its heap with a `DEVICE_LOCAL | HOST_VISIBLE` type; or
/// - a large `DEVICE_LOCAL` heap (`> 4 GiB`) coexists with a separate
///   non-`DEVICE_LOCAL` host-visible heap (the ReBAR / Large-BAR signature of
///   discrete cards like the RTX 4090 24 GiB).
///
/// Prefer [`is_uma_for_device`] when `VkPhysicalDeviceType` is known so APUs
/// with > 4 GiB carveouts stay classified as UMA and small discrete ReBAR
/// cards stay classified as discrete.
pub fn is_uma(properties: &vk::PhysicalDeviceMemoryProperties) -> bool {
    let type_count = (properties.memory_type_count as usize).min(properties.memory_types.len());
    let heap_count = (properties.memory_heap_count as usize).min(properties.memory_heaps.len());
    let types = &properties.memory_types[..type_count];
    let heaps = &properties.memory_heaps[..heap_count];
    let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let visible_heaps: Vec<u32> = types
        .iter()
        .filter(|t| t.property_flags.contains(dl | hv))
        .map(|t| t.heap_index)
        .collect();
    if visible_heaps.is_empty() {
        return false;
    }
    if !types
        .iter()
        .filter(|t| t.property_flags.contains(dl))
        .all(|t| visible_heaps.contains(&t.heap_index))
    {
        return false;
    }
    let is_dl_heap = |idx: usize, h: &vk::MemoryHeap| {
        h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            || types
                .iter()
                .any(|t| t.heap_index as usize == idx && t.property_flags.contains(dl))
    };
    for (idx, heap) in heaps.iter().enumerate() {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            && heap.size > 0
            && !visible_heaps.contains(&(idx as u32))
        {
            return false;
        }
    }
    let max_dl_heap = heaps
        .iter()
        .enumerate()
        .filter(|(idx, h)| is_dl_heap(*idx, h))
        .map(|(_, h)| h.size)
        .max()
        .unwrap_or(0);
    let has_separate_host_heap = heaps.iter().enumerate().any(|(idx, h)| {
        !is_dl_heap(idx, h)
            && h.size > 0
            && types
                .iter()
                .any(|t| t.heap_index as usize == idx && t.property_flags.contains(hv))
    });
    !(has_separate_host_heap && max_dl_heap >= DISCRETE_REBAR_MIN_DL_BYTES)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::policy::{BudgetProfile, GpuClass};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// RTX 4090 24 GiB with ReBAR / Large BAR enabled (Linux NVIDIA layout):
    /// heap 0 (24 GiB `DEVICE_LOCAL`) holds both a `DEVICE_LOCAL`-only type and
    /// a `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` type; heap 1 (31 GiB)
    /// is separate system RAM.
    fn rtx_4090_rebar() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            memory_type_count: 4,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 24 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 31 * GIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        };
        p.memory_types[2] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 1,
        };
        p.memory_types[3] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        p
    }

    /// Steam Deck Van Gogh APU (16 GB LPDDR5, RADV): small visible VRAM
    /// carveout (1 GiB or 4 GiB) sharing its heap with `DEVICE_LOCAL`, plus GTT.
    fn steam_deck_apu(carveout_gib: u64) -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            memory_type_count: 3,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: carveout_gib * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: (16 - carveout_gib) * GIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        };
        p.memory_types[2] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        p
    }

    #[test]
    fn rtx_4090_large_bar_is_always_discrete() {
        let props = rtx_4090_rebar();
        assert!(!is_uma(&props), "24 GiB ReBAR + 31 GiB system heap must not be UMA");
        assert!(!is_uma_for_device(vk::PhysicalDeviceType::DISCRETE_GPU, &props));
        let profile = BudgetProfile::from_memory_properties(&props, true);
        assert_eq!(profile.class, GpuClass::LargeDiscrete);
        assert_eq!(profile.vram_bytes, 24 * GIB);

        // Even with a 3-heap layout where a separate non-visible heap exists.
        let mut three = props;
        three.memory_heap_count = 3;
        three.memory_heaps[2] = vk::MemoryHeap {
            size: 214 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        three.memory_types[3].heap_index = 2;
        assert!(!is_uma(&three));
        assert!(!is_uma_for_device(vk::PhysicalDeviceType::DISCRETE_GPU, &three));
    }

    #[test]
    fn steam_deck_apu_is_uma() {
        for carveout in [1, 4] {
            let props = steam_deck_apu(carveout);
            assert!(is_uma(&props), "Steam Deck {carveout} GiB carveout must be UMA");
            assert!(is_uma_for_device(vk::PhysicalDeviceType::INTEGRATED_GPU, &props));
            let profile = BudgetProfile::from_memory_properties(&props, true);
            assert_eq!(profile.class, GpuClass::Uma);
        }
        // Large APU carveout (> 4 GiB) relies on PhysicalDeviceType::INTEGRATED_GPU.
        let big_apu = steam_deck_apu(8);
        assert!(is_uma_for_device(vk::PhysicalDeviceType::INTEGRATED_GPU, &big_apu));
        // Discrete GPU with an 8 GiB ReBAR heap is always discrete.
        assert!(!is_uma_for_device(vk::PhysicalDeviceType::DISCRETE_GPU, &big_apu));
        assert!(!is_uma(&big_apu));

        // Single unified heap with no separate host heap is UMA.
        let mut single = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 1,
            memory_type_count: 1,
            ..Default::default()
        };
        single.memory_heaps[0] = vk::MemoryHeap {
            size: 14 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        single.memory_types[0] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        assert!(is_uma(&single));
    }
}
