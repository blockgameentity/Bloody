use super::*;

/// The layout must describe exactly what the emitter declares, or a
/// shader this pipeline was built for binds nothing.
#[test]
fn the_layout_offers_the_parameter_block_the_emitter_declares() {
    let bindings = bindings();
    assert_eq!(
        bindings.len(),
        3,
        "the parameter block, sampled images and storage images"
    );
    let binding = &bindings[0];
    assert_eq!(binding.binding, PARAMETERS_BINDING);
    assert_eq!(
        binding.descriptor_type,
        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        "root parameters are addresses in a dynamic dword array"
    );
    assert_eq!(binding.descriptor_count, 1);
    assert_eq!(binding.stage_flags, vk::ShaderStageFlags::ALL);
    assert_eq!(PARAMETERS_SET, 0);
    // A texture is not an address, so it is not in the parameter block:
    // the second set carries combined image samplers, and its length is
    // the largest index a shader can name.
    let sampled = &bindings[1];
    assert_eq!(sampled.binding, SAMPLED_BINDING);
    assert_eq!(
        sampled.descriptor_type,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        "a shader samples through a combined image sampler"
    );
    assert_eq!(sampled.descriptor_count, SAMPLED_COUNT);
    assert_eq!(sampled.stage_flags, vk::ShaderStageFlags::ALL);
    assert_eq!(SAMPLED_SET, 1);
    let storage = &bindings[2];
    assert_eq!(storage.binding, STORAGE_BINDING);
    assert_eq!(storage.descriptor_type, vk::DescriptorType::STORAGE_IMAGE);
    assert_eq!(storage.descriptor_count, SAMPLED_COUNT);
    assert_eq!(storage.stage_flags, vk::ShaderStageFlags::ALL);
    assert_eq!(STORAGE_SET, 2);
}

#[test]
fn a_graphics_description_defaults_to_a_triangle_list_and_no_depth() {
    let plain = Graphics::default();
    assert_eq!(plain.topology(), vk::PrimitiveTopology::TRIANGLE_LIST);
    let depth = plain.depth_stencil();
    assert_eq!(depth.depth_test_enable, vk::FALSE);
    assert_eq!(depth.depth_write_enable, vk::FALSE);
}

#[test]
fn a_depth_comparison_turns_the_test_and_the_write_on() {
    let tested = Graphics {
        topology: Some(vk::PrimitiveTopology::TRIANGLE_STRIP),
        depth: Some(vk::CompareOp::GREATER_OR_EQUAL),
        ..Graphics::default()
    };
    assert_eq!(tested.topology(), vk::PrimitiveTopology::TRIANGLE_STRIP);
    let depth = tested.depth_stencil();
    assert_eq!(depth.depth_test_enable, vk::TRUE);
    assert_eq!(depth.depth_write_enable, vk::TRUE);
    assert_eq!(depth.depth_compare_op, vk::CompareOp::GREATER_OR_EQUAL);
    assert_eq!(depth.min_depth_bounds, 0.0);
    assert_eq!(depth.max_depth_bounds, 1.0);
}

/// A translated signature becomes a set layout with the bindings its
/// parameters named, and its inline constants become the push-constant
/// range — checked here without a device, because the numbers are the
/// whole of what a caller can get wrong.
#[test]
fn a_signature_lowers_to_the_layout_a_pipeline_takes() {
    use crate::signature::{Parameter, Shape, Signature};

    let direct = Signature::new(vec![
        Parameter::Constant {
            entry: 0,
            offset: 0,
            size: 256,
        },
        Parameter::Buffer {
            entry: 1,
            offset: 0,
            size: 4096,
        },
        Parameter::Constants { dwords: 4 },
    ])
    .lower(false)
    .expect("a direct signature");
    assert!(matches!(direct.shape, Shape::Direct { bindings: 2 }));
    assert_eq!(direct.bindings.len(), 2);
    assert_eq!(direct.push_constants, 16);

    let heap = Signature::new(vec![
        Parameter::Constant {
            entry: 0,
            offset: 0,
            size: 256,
        },
        Parameter::Sampled {
            entry: 2,
            sampler: Some(3),
        },
    ])
    .lower(true)
    .expect("a heap signature");
    assert!(matches!(heap.shape, Shape::Heap { parameters: 2 }));
    assert_eq!(
        heap.bindings.len(),
        1,
        "one array, not one binding per parameter"
    );
    assert_eq!(heap.push_constants, 0, "no inline block, so no range");
}

/// An opaque target is one with blending off, and a blending one carries
/// the factors and the operation the console's numbers translated to.
#[test]
fn a_targets_blend_is_the_translated_state() {
    let blend = super::Blend {
        src: super::super::translate::blend_factor(5).unwrap(),
        dst: super::super::translate::blend_factor(6).unwrap(),
        op: super::super::translate::blend_op(1).unwrap(),
        alpha: None,
    };
    let attachment = blend.attachment();
    assert_eq!(attachment.blend_enable, vk::TRUE);
    assert_eq!(
        attachment.src_color_blend_factor,
        vk::BlendFactor::SRC_ALPHA
    );
    assert_eq!(
        attachment.dst_color_blend_factor,
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA
    );
    assert_eq!(attachment.color_blend_op, vk::BlendOp::ADD);
    assert_eq!(attachment.color_write_mask, vk::ColorComponentFlags::RGBA);
}

/// The stage name is the one the emitter gives its entry point; a
/// different one would be a pipeline Vulkan refuses with no useful reason.
#[test]
fn the_entry_point_is_the_name_the_emitter_uses() {
    assert_eq!(ENTRY_POINT.to_str(), Ok("main"));
}

#[test]
fn sets_template_builds_push_descriptor_command_only_when_enabled() {
    use ash::vk::Handle as _;
    let layout = vk::PipelineLayout::from_raw(0x111);
    let buffer = vk::Buffer::from_raw(0x222);
    let sampled = vk::DescriptorSet::from_raw(0x333);
    let storage = vk::DescriptorSet::from_raw(0x444);

    let push = SetsTemplate {
        uses_push_descriptor: true,
        layout,
        buffer,
        sampled_set: Some(sampled),
        storage_set: Some(storage),
    };
    assert!(push.uses_push_descriptor());
    match push.push_command(2048, vk::PipelineBindPoint::COMPUTE) {
        Some(crate::stream::Command::PushDescriptorBuffer {
            point,
            layout: got_layout,
            set,
            binding,
            buffer: got_buffer,
            offset,
            range,
            sampled_set,
            storage_set,
        }) => {
            assert_eq!(point, vk::PipelineBindPoint::COMPUTE);
            assert_eq!(got_layout, layout);
            assert_eq!(set, PARAMETERS_SET);
            assert_eq!(binding, PARAMETERS_BINDING);
            assert_eq!(got_buffer, buffer);
            assert_eq!(offset, 2048);
            assert_eq!(range, PARAMETERS_SLICE_BYTES);
            assert_eq!(sampled_set, Some(sampled));
            assert_eq!(storage_set, Some(storage));
        }
        _ => panic!("expected PushDescriptorBuffer"),
    }

    let sets = SetsTemplate {
        uses_push_descriptor: false,
        ..push
    };
    assert!(!sets.uses_push_descriptor());
    assert!(sets.push_command(2048, vk::PipelineBindPoint::GRAPHICS).is_none());
}

#[test]
fn cached_flag_and_publish_serial_fast_paths() {
    use std::sync::atomic::{AtomicU8, Ordering};
    let off = AtomicU8::new(0);
    assert!(!cached_flag(&off, || false));
    assert_eq!(off.load(Ordering::Relaxed), 1);
    assert!(!cached_flag(&off, || panic!("init must run once")));

    let on = AtomicU8::new(0);
    assert!(cached_flag(&on, || true));
    assert_eq!(on.load(Ordering::Relaxed), 2);
    assert!(cached_flag(&on, || panic!("init must run once")));

    assert!(std::mem::align_of::<CacheAligned<std::sync::atomic::AtomicU64>>() >= 64);
    assert!(std::mem::align_of::<CacheAligned<std::sync::atomic::AtomicU32>>() >= 64);
    let before = PUBLISH_SERIAL.0.load(Ordering::Relaxed);
    assert_eq!(next_publish_serial(false), 0);
    assert_eq!(PUBLISH_SERIAL.0.load(Ordering::Relaxed), before);
    assert!(next_publish_serial(true) > before);
}

#[test]
fn mesh_pipeline_states_match_filtered_pipeline_states() {
    let expected: Vec<vk::DynamicState> = crate::dynamic::PIPELINE_STATES
        .iter()
        .copied()
        .filter(|s| {
            !matches!(
                *s,
                vk::DynamicState::VERTEX_INPUT_EXT
                    | vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                    | vk::DynamicState::PRIMITIVE_TOPOLOGY
                    | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
            )
        })
        .collect();
    assert_eq!(MESH_PIPELINE_STATES.as_slice(), expected.as_slice());
}

#[test]
fn sharded_mesh_registry_tracks_register_unregister_and_spreads_aligned_handles() {
    use ash::vk::Handle as _;
    let mut shards_hit = 0u32;
    for i in 1..=64u64 {
        let h = i << 12; // page-aligned handle pattern
        shards_hit |= 1u32 << ((hash_u64(h) as usize) & (MESH_SHARDS - 1));
    }
    assert!(shards_hit.count_ones() >= 12, "expected good shard spread: {shards_hit:#x}");

    let p1 = vk::Pipeline::from_raw(0x1000_0001_0000);
    let p2 = vk::Pipeline::from_raw(0x1000_0002_0000);
    assert!(!is_mesh_pipeline(vk::Pipeline::null()));
    assert!(!is_mesh_pipeline(p1));
    register_mesh_pipeline(p1);
    register_mesh_pipeline(p1); // idempotent duplicate
    register_mesh_pipeline(p2);
    assert!(is_mesh_pipeline(p1));
    assert!(is_mesh_pipeline(p2));
    unregister_mesh_pipeline(p1);
    assert!(!is_mesh_pipeline(p1));
    assert!(is_mesh_pipeline(p2));
    unregister_mesh_pipeline(p1); // idempotent remove
    unregister_mesh_pipeline(p2);
    assert!(!is_mesh_pipeline(p2));
    assert!(std::mem::align_of::<MeshShard>() >= 64);
}

#[test]
fn mark_slice_bits_marks_only_requested_unique_in_range_slices() {
    let bits = mark_slice_bits([
        (0, 16),
        (5 * PARAMETERS_SLICE_BYTES, PARAMETERS_SLICE_BYTES),
        (5 * PARAMETERS_SLICE_BYTES + 128, 32), // duplicate slice 5
        (63 * PARAMETERS_SLICE_BYTES + 1000, 100), // spans slice 63 and 64
        ((PARAMETERS_SLICES - 1) * PARAMETERS_SLICE_BYTES, 8),
        (PARAMETERS_SLICES * PARAMETERS_SLICE_BYTES, 16), // out of range, skipped
        (0, 0), // zero span still touches first slice
    ]);

    let expected = [0usize, 5, 63, 64, PARAMETERS_SLICES as usize - 1];
    let mut got = Vec::new();
    for (word_idx, mut word) in bits.into_iter().enumerate() {
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            got.push(word_idx * 64 + bit);
        }
    }
    assert_eq!(got, expected);
}
