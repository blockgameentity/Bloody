//! The mirror heap's CPU half: index arithmetic, the 32 MiB accounting against
//! the reserved range, the switch, and the staleness record. None of it needs a
//! driver; the one test that does skips cleanly when `VK_EXT_descriptor_heap`
//! is not there.

use super::record::{Record, Want};
use super::*;

use ash::vk;
use ash::vk::Handle as _;

#[test]
fn an_index_is_its_byte_offset() {
    assert_eq!(index_offset(0), 0);
    assert_eq!(index_offset(1), 32);
    assert_eq!(index_offset(TITLE_HIGHEST), 10_925_120);
    // Strictly increasing, so two indices can never share a slot.
    for i in [0, 1, 2, 1000, TITLE_HIGHEST - 1, TITLE_HIGHEST] {
        assert!(index_offset(i) < index_offset(i + 1), "index {i}");
    }
}

#[test]
fn the_heap_leaves_the_reserved_range_alone() {
    // G4's numbers on this card: 32 MiB, 96,768 B reserved, 256-byte alignment.
    let layout = Layout::new(MAX_HEAP_BYTES, 96_768, 256);
    assert_eq!(layout.size, 32 * 1024 * 1024);
    assert_eq!(layout.reserved_size, 96_768);
    assert_eq!(layout.reserved_offset, 33_457_664);
    assert_eq!(layout.user_bytes() + layout.reserved_size, layout.size);
    assert_eq!(layout.slots(), 1_045_552);
    assert_eq!(layout.reserved_offset % layout.alignment, 0);
    // The title's high-water index fits; its whole heap does not, which is the
    // whole reason §8.2 chose (a).
    assert!(layout.holds_title());
    assert_eq!(layout.slot(TITLE_HIGHEST), Some(10_925_120));
    assert_eq!(layout.slot(TITLE_HIGHEST + 1), Some(10_925_152));
    assert_eq!(layout.slot(1_045_552), None);
    assert_eq!(layout.slot(u32::MAX), None);
    assert!(
        u64::from(TITLE_COUNT) * STRIDE > layout.user_bytes(),
        "the title's whole heap is over the user range"
    );
}

#[test]
fn a_reserved_range_that_is_not_aligned_is_rounded() {
    let layout = Layout::new(MAX_HEAP_BYTES, 100_000, 256);
    assert_eq!(layout.reserved_size, 100_096, "rounded up");
    assert_eq!(layout.reserved_offset % 256, 0);
    assert_eq!(layout.reserved_size % 256, 0);
    assert_eq!(layout.user_bytes() + layout.reserved_size, layout.size);
    assert!(layout.holds_title());
}

#[test]
fn a_heap_with_no_alignment_and_no_room_is_still_a_value() {
    // A driver that reports no alignment must not divide by zero...
    let layout = Layout::new(1024, 100, 0);
    assert_eq!(layout.alignment, 1);
    assert_eq!(layout.slots(), 28);
    assert_eq!(layout.slot(27), Some(864));
    assert_eq!(layout.slot(28), None);
    // ...and one that reserves everything leaves no index rather than a range
    // that reaches into the driver's own.
    let nothing = Layout::new(1024, 1024, 256);
    assert_eq!(nothing.user_bytes(), 0);
    assert_eq!(nothing.slots(), 0);
    assert_eq!(nothing.slot(0), None);
    assert!(!nothing.holds_title());
    let over = Layout::new(1024, 4096, 1);
    assert_eq!(over.user_bytes(), 0);
    assert!(over.reserved_size <= over.size);
}

#[test]
fn the_switch_defaults_off() {
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("off"),
        Some("false"),
        Some("no"),
        Some("on!"),
        Some("2"),
    ] {
        assert!(!on(off), "{off:?} must leave today's path alone");
    }
    for value in ["1", "on", "yes", "true", " ON ", "heap"] {
        assert!(on(Some(value)), "{value:?} asks for the mirror");
    }
}

#[test]
fn a_masked_or_absent_extension_is_inert() {
    // The switch alone is not enough: the extension, the address and the
    // switch all have to agree.
    assert!(worth_asking(true, true, true));
    assert!(!worth_asking(true, true, false), "no device address");
    assert!(!worth_asking(true, false, true), "VICTORY_CAPS_MASK hid it");
    assert!(!worth_asking(false, true, true), "VICTORY_DESC_HEAP is off");
    assert!(!worth_asking(false, false, false));
}

#[test]
fn the_record_remembers_what_an_index_wants() {
    let mut record = Record::new();
    assert!(record.is_empty());
    assert_eq!(record.want(7), Want::Nothing);

    let first = Want::buffer(0x7f00_0000, 4096);
    assert_eq!(record.note(7, first), Want::Nothing);
    assert_eq!(record.want(7), first);
    assert!(record.wants(7, first));
    assert!(
        !record.wants(7, Want::buffer(0x7f00_0000, 2048)),
        "a different size is a different want"
    );
    assert_eq!(record.len(), 8, "grown to the highest index written");
    assert_eq!(record.changed(), 1);

    // Rewriting the same want is what P5 must be able to skip.
    assert_eq!(record.note(7, first), first);
    assert_eq!(record.changed(), 1, "an unchanged slot is not a rewrite");

    // A revisit that names something else is a rewrite.
    let second = Want::buffer(0x7f00_1000, 64);
    assert_eq!(record.note(7, second), first);
    assert_eq!(record.changed(), 2);
    assert!(record.wants(7, second));
}

#[test]
fn an_image_want_is_the_create_info_it_was_written_from() {
    let image = vk::Image::from_raw(0xbeef);
    let view = || {
        vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            )
    };
    let mut record = Record::new();
    record.note(3, Want::image(&view()));
    assert!(record.wants(3, Want::image(&view())));
    // Every field is part of the identity: a mip, a layer, a format.
    let other_mip = view().subresource_range(
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(1)
            .level_count(1)
            .layer_count(1),
    );
    assert!(!record.wants(3, Want::image(&other_mip)));
    let other_format = view().format(vk::Format::R32_UINT);
    assert!(!record.wants(3, Want::image(&other_format)));
    let other_image = Want::image(&view().image(vk::Image::from_raw(0xcafe)));
    assert!(!record.wants(3, other_image), "a different VkImage");
    assert!(record.wants(3, Want::image(&view())));
    assert!(Want::Nothing.is_nothing());
}

#[test]
fn the_writers_refuse_an_index_past_the_last_slot() {
    // The bound the writers check, without a device: `Layout::slot` is what
    // `Mirror::resource_dest` asks.
    let layout = Layout::new(MAX_HEAP_BYTES, 96_768, 256);
    let last = layout.slots() - 1;
    assert_eq!(layout.slot(last as u32), Some(last * STRIDE));
    assert_eq!(
        layout.slot(last as u32 + 1),
        None,
        "the reserved range is not a slot"
    );
}

/// The device half: a mirror is opened when the extension is there, a buffer
/// descriptor is written at the title's high-water index, and the record says
/// so. Skips when the machine offers neither the extension nor a device.
#[test]
fn a_mirror_takes_a_descriptor_at_the_titles_high_water_index() {
    let Ok(Some(device)) = crate::device::create(c"victory-desc-heap-test", &[]) else {
        return; // no Vulkan here
    };
    if !worth_asking(
        true,
        device.extensions.descriptor_heap,
        device.extensions.buffer_device_address,
    ) {
        eprintln!("no VK_EXT_descriptor_heap here; skipping");
        return;
    }
    // `Mirror::open` reads the switch from the environment, and the switch is
    // off by default (`PLAN.md` §19): the test has to ask for it the way a run
    // would, or it asserts against the shipped default and fails everywhere.
    // SAFETY: this test is alone in its process (nextest runs one test per
    // process), so no other thread reads the variable while it is set.
    unsafe { std::env::set_var("VICTORY_DESC_HEAP", "1") };
    let opened = Mirror::open(&device);
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_DESC_HEAP") };
    let mut mirror = opened
        .expect("the mirror heap")
        .expect("asked for and offered");
    let layout = mirror.layout();
    assert!(
        layout.reserved_offset + layout.reserved_size == layout.size,
        "{layout:?}"
    );
    let address = mirror.address();
    assert_eq!(
        address % layout.alignment,
        0,
        "aligned to resourceHeapAlignment"
    );

    // A buffer to name, from the title-memory heap the backend already has.
    // SAFETY: destroyed below, before the device.
    let mut heap =
        unsafe { device.heap(crate::resource::Class::Upload, 4096) }.expect("a 4 KiB heap");
    let (Some(buffer), Some(target)) = (heap.buffer(), heap.address()) else {
        panic!("an upload heap carries a buffer and an address");
    };
    assert_ne!(buffer, vk::Buffer::null());

    let want = Want::buffer(target, 4096);
    assert!(mirror.is_stale(TITLE_HIGHEST, want), "nothing written yet");
    mirror
        .write_buffer(
            TITLE_HIGHEST,
            vk::DescriptorType::STORAGE_BUFFER,
            target,
            4096,
        )
        .expect("a descriptor at the title's high-water index");
    assert_eq!(mirror.want(TITLE_HIGHEST), want);
    assert!(
        !mirror.is_stale(TITLE_HIGHEST, want),
        "the same want is not stale"
    );
    assert!(mirror.is_stale(TITLE_HIGHEST, Want::buffer(target, 2048)));
    assert_eq!(mirror.written(), 1);

    // Past the last slot is refused rather than written into the reserved
    // range.
    let past = u32::try_from(layout.slots()).unwrap_or(u32::MAX);
    assert!(
        mirror
            .write_buffer(past, vk::DescriptorType::STORAGE_BUFFER, target, 4096)
            .is_err()
    );
    assert_eq!(mirror.written(), 1);

    // SAFETY: nothing is recording against the heap, and it is dropped before
    // the device.
    unsafe { heap.destroy(device.device()) };
}

#[test]
fn pipeline_is_heap_tracks_register_and_unregister_without_double_counting() {
    let a = vk::Pipeline::from_raw(0x1110);
    let b = vk::Pipeline::from_raw(0x2220);
    assert!(!pipeline::is_heap(a));
    pipeline::register(a);
    pipeline::register(a); // duplicate insert must not double-count
    pipeline::register(b);
    assert!(pipeline::is_heap(a));
    assert!(pipeline::is_heap(b));
    pipeline::unregister(a);
    pipeline::unregister(a); // duplicate remove must not underflow
    assert!(!pipeline::is_heap(a));
    assert!(pipeline::is_heap(b));
    pipeline::unregister(b);
    assert!(!pipeline::is_heap(b));
}
