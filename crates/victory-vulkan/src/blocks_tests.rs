//! Where an image's memory comes from (`PLAN.md` §10), with no device in
//! sight: the size classes, the best fit over blocks, the dedicated rules,
//! the `bufferImageGranularity` page, a free that is reused, and the memory
//! table of a GTX 1060 so PLAN §2.1's fallback is a path and not a crash.

use std::collections::BTreeMap;

use ash::vk;

use super::blocks::policy::Order::Tightest;
use super::blocks::{
    BLOCK, Block, CLASS, DEDICATED_ABOVE, Key, Kind, Request, best_fit, heap_bytes, homes_images,
    is_large_bar, is_uma, size_class,
};
use super::{MemoryMode, image_mode};

/// A request of `size` bytes at `alignment`, optimal-tiled, on a card whose
/// `bufferImageGranularity` is `granularity`.
fn request(size: u64, alignment: u64, granularity: u64) -> Request {
    Request {
        size,
        alignment,
        granularity,
        kind: Kind::Optimal,
        prefers_dedicated: false,
        dedicated_allocation: false,
    }
}

/// A block of `size` bytes: what the pool holds, without a driver behind it.
fn block(size: u64) -> Block {
    Block::new(vk::DeviceMemory::null(), size)
}

fn key(memory_type: u32, id: u64) -> Key {
    Key { memory_type, id }
}

#[test]
fn a_request_rounds_up_to_a_64_kib_class_and_never_to_zero() {
    assert_eq!(
        size_class(0, CLASS),
        CLASS,
        "a zero-byte image is one class"
    );
    assert_eq!(size_class(1, CLASS), CLASS);
    assert_eq!(size_class(CLASS, CLASS), CLASS, "a class is its own class");
    assert_eq!(size_class(CLASS + 1, CLASS), 2 * CLASS);
    assert_eq!(
        size_class(u64::MAX, CLASS),
        u64::MAX,
        "no wrapping to nothing"
    );
}

#[test]
fn the_block_with_the_least_room_left_is_chosen_first() {
    // Three blocks of type 0, holding three, two and one class free.
    let mut blocks = BTreeMap::new();
    for (id, free) in [(0u64, 3u64), (1, 2), (2, 1)] {
        let mut held = block(4 * CLASS);
        let taken = (4 - free) * CLASS;
        assert!(held.place(&request(taken, CLASS, 1)).is_some());
        blocks.insert(key(0, id), held);
    }
    assert_eq!(
        best_fit(&blocks, 0, CLASS, Tightest),
        vec![key(0, 2), key(0, 1), key(0, 0)],
        "the fullest block first, so the holes that are left stay whole"
    );
    assert_eq!(best_fit(&blocks, 0, 2 * CLASS, Tightest), vec![key(0, 1), key(0, 0)]);
    assert_eq!(
        best_fit(&blocks, 0, 4 * CLASS, Tightest),
        Vec::<Key>::new(),
        "no block has a big enough hole"
    );
    assert_eq!(
        best_fit(&blocks, 1, CLASS, Tightest),
        Vec::<Key>::new(),
        "and another memory type is another heap"
    );
}

#[test]
fn a_request_bigger_than_a_block_is_an_allocation_of_its_own() {
    assert!(
        !request(DEDICATED_ABOVE, 1, 1).dedicated(),
        "at 64 MiB it shares"
    );
    assert!(
        request(DEDICATED_ABOVE + 1, 1, 1).dedicated(),
        "above 64 MiB it does not"
    );
    // A block-sized image is already above 64 MiB, so it owns its memory and
    // a block of that size is never made for it.
    assert!(request(BLOCK, 1, 1).dedicated());
    assert!(request(BLOCK + 1, 1, 1).dedicated());
    assert!(request(2 * BLOCK, 1, 1).dedicated());
    assert_eq!(size_class(DEDICATED_ABOVE, CLASS), DEDICATED_ABOVE);
    assert_eq!(
        BLOCK / DEDICATED_ABOVE,
        4,
        "four 64 MiB images made a block"
    );
}

#[test]
fn prefers_dedicated_and_a_driver_that_requires_it_win_over_a_block() {
    let small = request(CLASS, 1, 1);
    assert!(!small.dedicated(), "a small image shares by default");
    assert!(
        Request {
            prefers_dedicated: true,
            ..small
        }
        .dedicated(),
        "the caller asks"
    );
    assert!(
        Request {
            dedicated_allocation: true,
            ..small
        }
        .dedicated(),
        "`requiresDedicatedAllocation` is a rule, not a hint"
    );
}

#[test]
fn a_page_of_another_tiling_is_left_alone() {
    // A card whose granularity is four size classes.
    let granularity = 4 * CLASS;
    let mut one = block(8 * CLASS);
    let linear = Request {
        kind: Kind::Linear,
        ..request(1, 1, granularity)
    };
    assert_eq!(one.place(&linear), Some(0), "a buffer takes the bottom");
    assert_eq!(
        one.place(&request(1, 1, granularity)),
        Some(granularity),
        "an image may not share the buffer's page"
    );
    assert_eq!(
        one.place(&request(1, 1, granularity)),
        Some(granularity + CLASS),
        "two images share an image's page"
    );
    // A granularity of one byte keeps nothing apart.
    let mut flat = block(8 * CLASS);
    let linear = Request {
        kind: Kind::Linear,
        ..request(1, 1, 1)
    };
    assert_eq!(flat.place(&linear), Some(0));
    assert_eq!(flat.place(&request(1, 1, 1)), Some(CLASS));
}

#[test]
fn a_freed_range_is_reused_and_an_empty_block_is_one_hole() {
    let mut one = block(4 * CLASS);
    let a = one.place(&request(CLASS, 1, 1)).expect("the first image");
    let b = one.place(&request(CLASS, 1, 1)).expect("the second");
    assert_eq!((a, b), (0, CLASS));
    assert!(
        one.place(&request(4 * CLASS, 1, 1)).is_none(),
        "two classes free is not four"
    );
    assert!(one.free(a, CLASS), "the first goes back");
    assert_eq!(
        one.place(&request(4 * CLASS, 1, 1)),
        None,
        "and the hole is one class, not four"
    );
    assert_eq!(
        one.place(&request(CLASS, 1, 1)),
        Some(0),
        "the next image lands there"
    );
    assert!(
        !one.free(3 * CLASS, CLASS),
        "a range never handed out is no free"
    );
    assert!(!one.is_empty(), "two ranges are live");
    assert!(one.free(0, CLASS));
    assert!(one.free(CLASS, CLASS));
    assert!(one.is_empty(), "an empty block goes back to the driver");
    assert_eq!(
        one.place(&request(4 * CLASS, 1, 1)),
        Some(0),
        "and its frees joined into the whole block"
    );
}

/// A GTX 1060's memory table: 6 GiB of device-local memory, a 256 MiB BAR
/// window that is *also* device-local and CPU-visible, and 8 GiB of host
/// memory. No ReBAR (`PLAN.md` §2.1).
fn pascal_bus() -> vk::PhysicalDeviceMemoryProperties {
    let device = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED;
    let mut properties = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 3,
        ..Default::default()
    };
    properties.memory_heaps[0] = vk::MemoryHeap {
        size: 6 * GIB,
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    properties.memory_heaps[1] = vk::MemoryHeap {
        size: 256 * MIB,
        flags: vk::MemoryHeapFlags::empty(),
    };
    properties.memory_heaps[2] = vk::MemoryHeap {
        size: 8 * GIB,
        flags: vk::MemoryHeapFlags::empty(),
    };
    properties.memory_type_count = 3;
    properties.memory_types[0] = vk::MemoryType {
        property_flags: device,
        heap_index: 0,
    };
    properties.memory_types[1] = vk::MemoryType {
        property_flags: device | vk::MemoryPropertyFlags::HOST_VISIBLE,
        heap_index: 1,
    };
    properties.memory_types[2] = vk::MemoryType {
        property_flags: host,
        heap_index: 2,
    };
    properties
}

/// The same shape with ReBAR: the visible type is the whole 24 GiB heap.
fn ampere_bus() -> vk::PhysicalDeviceMemoryProperties {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED;
    let mut properties = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    properties.memory_heaps[0] = vk::MemoryHeap {
        size: 24 * GIB,
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    properties.memory_heaps[1] = vk::MemoryHeap {
        size: 32 * GIB,
        flags: vk::MemoryHeapFlags::empty(),
    };
    properties.memory_type_count = 2;
    properties.memory_types[0] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE,
        heap_index: 0,
    };
    properties.memory_types[1] = vk::MemoryType {
        property_flags: host,
        heap_index: 1,
    };
    properties
}

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[test]
fn a_pascals_256_mib_window_is_not_where_a_texture_lives() {
    let bus = pascal_bus();
    assert_eq!(heap_bytes(&bus, 0), 6 * GIB);
    assert_eq!(heap_bytes(&bus, 9), 0, "a type the adapter does not report");
    // The 256 MiB window is device-local *and* CPU-visible, which is what a
    // naive chooser takes; 256 MiB of a 6 GiB heap is not a large BAR.
    assert!(
        bus.memory_types[1].property_flags.contains(
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE
        )
    );
    assert!(!is_large_bar(&bus, 1), "a 256 MiB window is not ReBAR");
    assert!(
        !homes_images(&bus, 1),
        "so no title memory goes in it (§2.1)"
    );
    // The plain device-local type is where the image goes instead, and that
    // is a path: a block of it places images.
    assert!(homes_images(&bus, 0));
    assert!(
        !is_large_bar(&bus, 0),
        "not CPU-visible, so not a BAR at all"
    );
    let mut fallback = block(BLOCK);
    assert_eq!(fallback.place(&request(CLASS, 1, 1)), Some(0));
    assert_eq!(fallback.place(&request(CLASS, 1, 1)), Some(CLASS));
    assert!(
        fallback.place(&request(BLOCK, 1, 1)).is_none(),
        "a 6 GiB card's block is finite"
    );
}

#[test]
fn a_rebar_card_homes_images_in_its_visible_heap() {
    let bus = ampere_bus();
    assert!(is_large_bar(&bus, 0), "the whole heap is visible");
    assert!(homes_images(&bus, 0));
    assert!(!is_large_bar(&bus, 1), "host memory is not device-local");
}

#[test]
fn image_blocks_are_on_unless_the_switch_says_off() {
    assert_eq!(
        image_mode(None),
        MemoryMode::Blocks,
        "PLAN §10 is the default"
    );
    assert_eq!(image_mode(Some("1")), MemoryMode::Blocks);
    assert_eq!(
        image_mode(Some("")),
        MemoryMode::Blocks,
        "an empty value is unset"
    );
    for off in ["0", "off", "false", "no"] {
        assert_eq!(image_mode(Some(off)), MemoryMode::Dedicated, "{off}");
    }
}

#[test]
fn uma_means_every_device_local_type_shares_a_heap_with_a_visible_one() {
    use vk::MemoryPropertyFlags as F;
    let props = |types: &[(F, u32)]| {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            ..Default::default()
        };
        for (i, (f, h)) in types.iter().enumerate() {
            p.memory_types[i].property_flags = *f;
            p.memory_types[i].heap_index = *h;
        }
        p
    };
    let hv = F::HOST_VISIBLE | F::HOST_COHERENT;
    // RADV on an APU: one visible-VRAM heap (0) and GTT (1).
    assert!(is_uma(&props(&[(F::DEVICE_LOCAL, 0), (hv, 1), (F::DEVICE_LOCAL | hv, 0)])));
    // Discrete with ReBAR: a VRAM-only heap 0 apart from the BAR heap 2.
    assert!(!is_uma(&props(&[(F::DEVICE_LOCAL, 0), (hv, 1), (F::DEVICE_LOCAL | hv, 2)])));
    // Discrete without a BAR type.
    assert!(!is_uma(&props(&[(F::DEVICE_LOCAL, 0), (hv, 1)])));
}
