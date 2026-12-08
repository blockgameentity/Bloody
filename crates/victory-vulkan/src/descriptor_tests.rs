//! The descriptor heap tests. Pure data, so they need no Vulkan driver.

use crate::descriptor::*;
use ash::vk;

/// An entry whose format word carries `tag`, with a plausible format
/// selector in the bits above it.
fn tagged(tag: u32, selector: u32) -> Entry {
    let mut entry = Entry::default();
    entry.0[0] = tag | (selector << 8);
    entry
}

#[test]
fn a_zeroed_entry_is_unknown() {
    assert_eq!(Kind::of(&Entry::default()), Kind::Unknown);
    assert_eq!(Kind::of(&Entry([0; 8])), Kind::Unknown);
}

#[test]
fn each_tag_classifies_to_its_kind() {
    for kind in [
        Kind::SampledImage,
        Kind::StorageImage,
        Kind::UniformBuffer,
        Kind::StorageBuffer,
        Kind::InlineUniform,
    ] {
        assert_eq!(Kind::of(&tagged(kind.tag(), 0)), kind);
        assert_eq!(Kind::of(&tagged(kind.tag(), 0xff)), kind);
        assert_ne!(kind, Kind::Unknown);
    }
}

#[test]
fn reserved_tags_are_unknown() {
    for tag in [6u32, 7, 0x7f, 0xfe, 0xff] {
        assert_eq!(Kind::of(&tagged(tag, 0)), Kind::Unknown, "tag {tag}");
    }
}

#[test]
fn only_the_format_word_decides_the_kind() {
    let mut entry = tagged(Kind::StorageBuffer.tag(), 0);
    entry.0[1..].fill(u32::MAX);
    assert_eq!(Kind::of(&entry), Kind::StorageBuffer);
    assert_eq!(format_word(&entry), entry.0[0]);
}

#[test]
fn entries_are_comparable_and_copyable() {
    let a = tagged(3, 0);
    let b = a;
    assert_eq!(a, b);
    assert_eq!(Entry::default(), Entry([0; 8]));
    assert_ne!(tagged(3, 0), tagged(3, 1));
}

#[test]
fn every_known_kind_has_a_binding() {
    let every = vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::COMPUTE;
    for kind in [
        Kind::SampledImage,
        Kind::StorageImage,
        Kind::UniformBuffer,
        Kind::StorageBuffer,
        Kind::InlineUniform,
    ] {
        let b = binding(kind, 7).expect("a known kind has a binding");
        assert_eq!(b.binding, 7);
        assert_eq!(b.descriptor_count, 1);
        assert_eq!(b.descriptor_type, kind.descriptor_type().unwrap());
        assert_eq!(b.stage_flags, every);
    }
}

#[test]
fn the_binding_types_are_distinct_per_kind() {
    let mut types: Vec<vk::DescriptorType> = [
        Kind::SampledImage,
        Kind::StorageImage,
        Kind::UniformBuffer,
        Kind::StorageBuffer,
        Kind::InlineUniform,
    ]
    .into_iter()
    .map(|k| binding(k, 0).unwrap().descriptor_type)
    .collect();
    types.sort_by_key(|t| t.as_raw());
    types.dedup();
    assert_eq!(types.len(), 5);
}

#[test]
fn unknown_has_no_binding() {
    assert!(binding(Kind::Unknown, 0).is_none());
    assert!(Kind::Unknown.descriptor_type().is_none());
}

#[test]
fn a_new_heap_is_empty_and_keeps_its_limit() {
    let heap = Heap::new(8);
    assert_eq!(heap.len(), 0);
    assert!(heap.is_empty());
    assert_eq!(heap.capacity(), 8);
    assert!(heap.get(0).is_none());
    assert_eq!(Heap::default(), Heap::new(0));
}

#[test]
fn set_grows_the_heap_with_zeroed_entries() {
    let mut heap = Heap::new(4);
    heap.set(2, tagged(1, 0)).unwrap();
    assert_eq!(heap.len(), 3);
    assert_eq!(heap.get(0), Some(&Entry::default()));
    assert_eq!(heap.get(1), Some(&Entry::default()));
    assert_eq!(heap.get(2), Some(&tagged(1, 0)));
    assert!(heap.get(3).is_none());
    // Writing inside the used prefix does not grow the heap again.
    heap.set(0, tagged(2, 0)).unwrap();
    assert_eq!(heap.len(), 3);
    assert_eq!(Kind::of(heap.get(0).unwrap()), Kind::StorageImage);
}

#[test]
fn the_last_slot_at_capacity_is_writable() {
    let mut heap = Heap::new(1);
    heap.set(0, tagged(4, 0)).unwrap();
    assert_eq!(heap.len(), 1);
    assert_eq!(heap.capacity(), 1);
    assert!(heap.get(1).is_none());
    assert_eq!(
        binding(Kind::of(heap.get(0).unwrap()), 0).unwrap().binding,
        0
    );
}

#[test]
fn writing_past_capacity_errors_and_changes_nothing() {
    let mut heap = Heap::new(2);
    heap.set(1, tagged(1, 0)).unwrap();
    let err = heap.set(2, tagged(5, 0)).unwrap_err();
    assert!(err.contains("capacity"), "{err}");
    assert_eq!(heap.len(), 2);
    assert!(heap.get(2).is_none());

    let mut none = Heap::new(0);
    assert!(none.set(0, Entry::default()).is_err());
    assert_eq!(none.len(), 0);
}

#[test]
fn addresses_step_by_the_console_stride() {
    let base = 0x1_0000;
    assert_eq!(STRIDE, 32);
    assert_eq!(address_of(base, 0), base);
    assert_eq!(address_of(base, 1), base + 32);
    assert_eq!(address_of(base, 3) - address_of(base, 2), STRIDE);
    assert_eq!(address_of(base, 100) - base, 100 * STRIDE);
}

#[test]
fn addresses_round_trip_through_their_index() {
    let base = 0xffff_0000;
    for index in [0u32, 1, 2, 255, 1 << 20] {
        assert_eq!(index_of(base, address_of(base, index)), Some(index));
    }
    assert_eq!(index_of(0, address_of(0, u32::MAX)), Some(u32::MAX));
}

#[test]
fn addresses_off_the_grid_have_no_index() {
    let base = 0x1000;
    assert_eq!(index_of(base, base - 1), None);
    assert_eq!(index_of(base, base - STRIDE), None);
    assert_eq!(index_of(base, base + 1), None);
    assert_eq!(index_of(base, base + STRIDE - 1), None);
    assert_eq!(index_of(base, base + STRIDE + 1), None);
    // Past the last index a u32 handle can name.
    assert_eq!(index_of(0, (u64::from(u32::MAX) + 1) * STRIDE), None);
}

fn rtx4090_props() -> crate::descriptor::bound::Properties {
    crate::descriptor::bound::Properties {
        offset_alignment: 256,
        storage_buffer_size: 16,
        combined_image_sampler_size: 8,
        storage_image_size: 4,
        max_descriptor_buffer_bindings: 8,
        max_resource_descriptor_buffer_bindings: 8,
        max_sampler_descriptor_buffer_bindings: 1,
        max_resource_descriptor_buffer_range: 1 << 32,
        max_sampler_descriptor_buffer_range: 1 << 30,
        descriptor_buffer_address_space_size: 1 << 32,
        resource_descriptor_buffer_address_space_size: 1 << 32,
        sampler_descriptor_buffer_address_space_size: 1 << 30,
        combined_image_sampler_single_array: true,
    }
}

#[test]
fn descriptor_buffer_align_up_handles_powers_non_powers_and_overflow() {
    use crate::descriptor::bound::align_up;
    assert_eq!(align_up(0, 256), Some(0));
    assert_eq!(align_up(1, 256), Some(256));
    assert_eq!(align_up(256, 256), Some(256));
    assert_eq!(align_up(257, 256), Some(512));
    assert_eq!(align_up(17, 64), Some(64));
    assert_eq!(align_up(13, 0), Some(13));
    assert_eq!(align_up(13, 1), Some(13));
    assert_eq!(align_up(10, 6), Some(12));
    assert_eq!(align_up(u64::MAX, 256), None);
}

#[test]
fn descriptor_buffer_fallback_toggle_respects_env_and_device_caps() {
    use crate::descriptor::bound::{enabled_for, env_enabled_for};
    assert!(env_enabled_for(None));
    assert!(env_enabled_for(Some("1")));
    assert!(env_enabled_for(Some("true")));
    assert!(!env_enabled_for(Some("0")));
    assert!(!env_enabled_for(Some("off")));
    assert!(!env_enabled_for(Some("false")));
    assert!(!env_enabled_for(Some("no")));

    assert!(enabled_for(true, true, None));
    assert!(enabled_for(true, true, Some("1")));
    assert!(!enabled_for(true, true, Some("0")));
    assert!(!enabled_for(false, true, None));
    assert!(!enabled_for(true, false, None));
}

#[test]
fn descriptor_buffer_split2_plan_aligns_set0_set1_set2_offsets() {
    use crate::descriptor::bound::{BufferLayoutMode, SetBufferPlan};
    use crate::pipeline::{PARAMETERS_SLICE_BYTES, PARAMETERS_SLICES, SAMPLED_COUNT};

    let props = rtx4090_props();
    let plan = SetBufferPlan::compute(
        props,
        16,
        0,
        u64::from(SAMPLED_COUNT) * 8,
        0,
        u64::from(SAMPLED_COUNT) * 4,
        0,
        PARAMETERS_SLICES,
        SAMPLED_COUNT,
    )
    .expect("RTX 4090 properties produce a valid Split2 plan");

    assert_eq!(plan.mode, BufferLayoutMode::Split2);
    assert_eq!(plan.buffer_count(), 2);
    assert_eq!(plan.set_buffer_indices(), [0, 1, 0]);
    assert_eq!(plan.set0_stride, 256);
    assert_eq!(plan.set0_base_offset, 0);
    assert_eq!(plan.set1_base_offset, 0);
    assert_eq!(plan.set2_base_offset, PARAMETERS_SLICES * 256);
    assert_eq!(plan.set2_base_offset % props.offset_alignment, 0);
    assert_eq!(plan.set1_size, u64::from(SAMPLED_COUNT) * 8);
    assert_eq!(plan.set2_size, u64::from(SAMPLED_COUNT) * 4);
    assert_eq!(
        plan.resource_buffer_bytes,
        PARAMETERS_SLICES * 256 + u64::from(SAMPLED_COUNT) * 4
    );
    assert_eq!(plan.sampled_buffer_bytes, u64::from(SAMPLED_COUNT) * 8);

    // Every parameter slice offset is aligned to descriptorBufferOffsetAlignment.
    for slice in [0u64, 1, 7, 1024, PARAMETERS_SLICES - 1] {
        let param_bytes = slice * PARAMETERS_SLICE_BYTES;
        let off = plan.set0_offset_for_param_bytes(param_bytes, PARAMETERS_SLICE_BYTES);
        assert_eq!(off, slice * 256);
        assert_eq!(off % props.offset_alignment, 0);
        assert_eq!(plan.set0_descriptor_write_offset(slice), Some(slice * 256));
    }
    // Out-of-range parameter byte offset clamps to the last valid slice.
    assert_eq!(
        plan.set0_offset_for_param_bytes(
            (PARAMETERS_SLICES + 99) * PARAMETERS_SLICE_BYTES,
            PARAMETERS_SLICE_BYTES,
        ),
        (PARAMETERS_SLICES - 1) * 256
    );
    assert_eq!(plan.set0_descriptor_write_offset(PARAMETERS_SLICES), None);

    // Set 1 & Set 2 slot arithmetic and bounds.
    assert_eq!(plan.sampled_slot_write_offset(0), Some(0));
    assert_eq!(plan.sampled_slot_write_offset(42), Some(42 * 8));
    assert_eq!(plan.sampled_slot_write_offset(SAMPLED_COUNT), None);
    assert_eq!(
        plan.storage_slot_write_offset(1),
        Some(plan.set2_base_offset + 4)
    );
    assert_eq!(plan.storage_slot_write_offset(SAMPLED_COUNT), None);

    let offsets = plan.set_offsets(3 * PARAMETERS_SLICE_BYTES, PARAMETERS_SLICE_BYTES);
    assert_eq!(offsets, [3 * 256, 0, plan.set2_base_offset]);
}

#[test]
fn descriptor_buffer_unified1_plan_falls_back_on_single_resource_binding() {
    use crate::descriptor::bound::{BufferLayoutMode, SetBufferPlan};

    let mut props = rtx4090_props();
    props.max_resource_descriptor_buffer_bindings = 1;
    props.offset_alignment = 64;
    props.storage_buffer_size = 32;
    props.combined_image_sampler_size = 64;
    props.storage_image_size = 32;

    let plan = SetBufferPlan::compute(props, 48, 16, 0, 32, 0, 16, 16, 64)
        .expect("single resource binding uses Unified1");
    assert_eq!(plan.mode, BufferLayoutMode::Unified1);
    assert_eq!(plan.buffer_count(), 1);
    assert_eq!(plan.set_buffer_indices(), [0, 0, 0]);
    assert_eq!(plan.set0_stride, 64);
    assert_eq!(plan.set0_base_offset, 0);
    assert_eq!(plan.set1_base_offset, 16 * 64);
    assert_eq!(plan.set1_base_offset % 64, 0);
    assert_eq!(plan.set2_base_offset, plan.set1_base_offset + plan.set1_size);
    assert_eq!(plan.set2_base_offset % 64, 0);
    assert_eq!(plan.sampled_buffer_bytes, 0);
    assert_eq!(plan.set0_descriptor_write_offset(2), Some(2 * 64 + 16));
    assert_eq!(
        plan.sampled_slot_write_offset(3),
        Some(plan.set1_base_offset + 32 + 3 * 64)
    );
    assert_eq!(
        plan.storage_slot_write_offset(5),
        Some(plan.set2_base_offset + 16 + 5 * 32)
    );
}

#[test]
fn descriptor_buffer_plan_rejects_insufficient_driver_limits() {
    use crate::descriptor::bound::SetBufferPlan;

    let mut no_single_array = rtx4090_props();
    no_single_array.combined_image_sampler_single_array = false;
    assert!(SetBufferPlan::estimate(no_single_array, 64, 64).is_err());

    let mut tiny_sampler_range = rtx4090_props();
    tiny_sampler_range.max_sampler_descriptor_buffer_range = 1024;
    assert!(SetBufferPlan::estimate(tiny_sampler_range, 64, 1024).is_err());

    let mut zero_size = rtx4090_props();
    zero_size.storage_image_size = 0;
    assert!(SetBufferPlan::estimate(zero_size, 64, 64).is_err());

    let mut zero_bindings = rtx4090_props();
    zero_bindings.max_sampler_descriptor_buffer_bindings = 0;
    assert!(SetBufferPlan::estimate(zero_bindings, 64, 64).is_err());
}

#[test]
fn descriptor_buffer_layout_flags_and_types_satisfy_vulkan_vuids() {
    use crate::pipeline::{
        PARAMETERS_SET, SAMPLED_SET, STORAGE_SET, set0_descriptor_type, set_binding_flags,
        set_layout_create_flags,
    };

    // Descriptor-buffer mode:
    // - VUID-VkDescriptorSetLayoutCreateInfo-flags-08005: Set 0 is STORAGE_BUFFER (not _DYNAMIC).
    assert_eq!(
        set0_descriptor_type(true, false),
        vk::DescriptorType::STORAGE_BUFFER
    );
    // - VUID-VkPipelineLayoutCreateInfo-pSetLayouts-08008: ALL 3 sets have DESCRIPTOR_BUFFER_EXT.
    // - VUID-...-08001/-08002: NO PUSH_DESCRIPTOR and NO UPDATE_AFTER_BIND_POOL.
    for set in [PARAMETERS_SET, SAMPLED_SET, STORAGE_SET] {
        let flags = set_layout_create_flags(set, true, false, true);
        assert_eq!(flags, vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT);
        assert!(!flags.contains(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL));
        assert!(!flags.contains(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR));
    }
    // - VUID-...-08003: NO UPDATE_AFTER_BIND binding flag; PARTIALLY_BOUND only on Set 1 & Set 2.
    assert_eq!(set_binding_flags(PARAMETERS_SET, true, true), None);
    assert_eq!(
        set_binding_flags(SAMPLED_SET, true, true),
        Some(vk::DescriptorBindingFlags::PARTIALLY_BOUND)
    );
    assert_eq!(
        set_binding_flags(STORAGE_SET, true, true),
        Some(vk::DescriptorBindingFlags::PARTIALLY_BOUND)
    );

    // Fallback (push descriptor) mode:
    assert_eq!(
        set0_descriptor_type(false, true),
        vk::DescriptorType::STORAGE_BUFFER
    );
    assert_eq!(
        set_layout_create_flags(PARAMETERS_SET, false, true, true),
        vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR
    );
    assert_eq!(
        set_layout_create_flags(SAMPLED_SET, false, true, true),
        vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
    );
    assert_eq!(
        set_binding_flags(SAMPLED_SET, false, true),
        Some(
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        )
    );

    // Fallback (pooled STORAGE_BUFFER_DYNAMIC) mode:
    assert_eq!(
        set0_descriptor_type(false, false),
        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
    );
    assert_eq!(
        set_layout_create_flags(PARAMETERS_SET, false, false, true),
        vk::DescriptorSetLayoutCreateFlags::empty()
    );
}
