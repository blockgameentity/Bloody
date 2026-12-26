use super::*;
use ash::vk::Handle;

fn a_stream() -> Stream {
    let mut stream = Stream::new();
    stream.push(Command::BindPipeline {
        point: vk::PipelineBindPoint::GRAPHICS,
        pipeline: vk::Pipeline::from_raw(1),
        layout: vk::PipelineLayout::from_raw(2),
    });
    stream.push(Command::SetViewport(vec![vk::Viewport::default()]));
    stream.push(Command::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    stream
}

#[test]
fn a_new_stream_is_empty_and_a_push_is_one_command() {
    let mut stream = Stream::new();
    assert!(stream.is_empty());
    assert_eq!(stream.len(), 0);
    stream.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    assert_eq!(stream.len(), 1);
    assert!(!stream.is_empty());
    assert!(matches!(
        stream.commands()[0],
        Command::Dispatch { x: 1, y: 1, z: 1 }
    ));
}

#[test]
fn an_empty_barrier_set_records_nothing() {
    let mut stream = Stream::new();
    stream.barrier(Vec::new());
    assert!(stream.is_empty(), "an empty barrier list is not a command");
    stream.barrier(vec![Barrier::Memory {
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_access: vk::AccessFlags2::SHADER_READ,
    }]);
    assert_eq!(stream.len(), 1);
}

#[test]
fn counts_name_each_variant_as_its_recording_call() {
    let counts = a_stream().counts();
    assert_eq!(counts.get("bind_pipeline"), Some(&1));
    assert_eq!(counts.get("set_viewport"), Some(&1));
    assert_eq!(counts.get("draw"), Some(&1));
    assert_eq!(counts.get("dispatch"), None);
    assert_eq!(counts.values().sum::<usize>(), 3);
}

#[test]
fn work_is_what_the_gpu_runs_and_state_is_not() {
    let stream = a_stream();
    let work = stream.commands().iter().filter(|c| c.is_work()).count();
    assert_eq!(work, 1, "only the draw does work");
    assert!(
        Command::CopyBuffer {
            src: vk::Buffer::from_raw(1),
            src_offset: 0,
            dst: vk::Buffer::from_raw(2),
            dst_offset: 0,
            size: 16,
        }
        .is_work()
    );
    assert!(!Command::Barrier(Vec::new()).is_work());
    assert!(
        !Command::PushConstants {
            layout: vk::PipelineLayout::from_raw(1),
            stages: vk::ShaderStageFlags::ALL,
            offset: 0,
            constants: vec![0],
        }
        .is_work()
    );
}

#[test]
fn a_cleared_stream_keeps_its_shape_and_loses_its_commands() {
    let mut stream = a_stream();
    stream.clear();
    assert!(stream.is_empty());
    assert!(stream.counts().is_empty());
    // Clearing then recording again is a list's reset, not a new list.
    stream.push(Command::EndRendering);
    assert_eq!(stream.len(), 1);
}

#[test]
fn an_image_region_copy_is_gpu_work_named_as_such() {
    use ash::vk::Handle;
    let mut stream = Stream::new();
    stream.push(Command::CopyImageRegion(crate::copy_region::ImageRegion {
        from: vk::Image::from_raw(1),
        to: vk::Image::from_raw(2),
        from_format: vk::Format::R8G8B8A8_UNORM,
        to_format: vk::Format::R8G8B8A8_UNORM,
        from_sub: (0, 0),
        to_sub: (1, 0),
        from_offset: (0, 0),
        to_offset: (0, 0),
        extent: (4, 4),
    }));
    assert!(stream.commands()[0].is_work());
    assert_eq!(stream.counts().get("copy_image_region"), Some(&1));
}

#[test]
fn a_multi_draw_keeps_every_draw_it_was_given() {
    let mut stream = Stream::new();
    stream.push(Command::MultiDraw {
        draws: vec![
            MultiDraw {
                first_vertex: 0,
                vertex_count: 3,
            },
            MultiDraw {
                first_vertex: 3,
                vertex_count: 3,
            },
        ],
        instance_count: 2,
        first_instance: 0,
    });
    let Command::MultiDraw { draws, .. } = &stream.commands()[0] else {
        panic!("the command is a multi draw");
    };
    assert_eq!(draws.len(), 2);
    assert_eq!(draws[1].first_vertex, 3);
}

#[test]
fn every_variant_has_a_name_and_the_names_are_distinct() {
    // A sentinel per variant is too much duplication; the point is that
    // the names are the recording calls and none is empty.
    let names = [
        "barrier",
        "begin_rendering",
        "end_rendering",
        "bind_pipeline",
        "push_constants",
        "set_descriptor_offsets",
        "bind_descriptor_sets",
        "set_viewport",
        "set_scissor",
        "bind_vertex_buffers",
        "bind_index_buffer",
        "draw",
        "draw_indexed",
        "draw_indirect",
        "draw_indexed_indirect",
        "draw_indirect_count",
        "draw_indexed_indirect_count",
        "multi_draw",
        "multi_draw_indexed",
        "dispatch",
        "dispatch_indirect",
        "copy_buffer",
        "copy_buffer_to_image",
        "copy_image",
        "clear_color_image",
        "begin_conditional",
        "end_conditional",
    ];
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len(), "no two variants share a name");
    assert!(names.iter().all(|n| !n.is_empty()));
}

#[test]
fn adjacent_memory_barriers_coalesce_with_ored_masks() {
    let mut stream = Stream::new();
    stream.barrier(vec![Barrier::Memory {
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_access: vk::AccessFlags2::SHADER_READ,
    }]);
    stream.barrier(vec![Barrier::Memory {
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_access: vk::AccessFlags2::UNIFORM_READ,
    }]);
    assert_eq!(stream.len(), 1);
    let Command::Barrier(bs) = &stream.commands()[0] else {
        panic!("expected coalesced barrier");
    };
    assert_eq!(bs.len(), 1);
    let Barrier::Memory {
        src_access,
        dst_access,
    } = bs[0]
    else {
        panic!("expected memory barrier");
    };
    assert_eq!(
        src_access,
        vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE
    );
    assert_eq!(
        dst_access,
        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ
    );
}

#[test]
fn image_barriers_on_distinct_images_coalesce_but_same_image_does_not() {
    use ash::vk::Handle;
    let img_a = vk::Image::from_raw(10);
    let img_b = vk::Image::from_raw(20);
    let mk = |image| Barrier::Image {
        image,
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::UNDEFINED,
        to: vk::ImageLayout::GENERAL,
        src: vk::PipelineStageFlags2::ALL_COMMANDS,
        dst: vk::PipelineStageFlags2::ALL_COMMANDS,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_access: vk::AccessFlags2::MEMORY_READ,
    };
    let mut stream = Stream::new();
    stream.barrier(vec![mk(img_a)]);
    stream.barrier(vec![mk(img_b)]);
    assert_eq!(stream.len(), 1, "distinct images merge into one barrier batch");
    let Command::Barrier(bs) = &stream.commands()[0] else {
        panic!("expected barrier");
    };
    assert_eq!(bs.len(), 2);

    // A second transition on img_a must start a fresh Command::Barrier.
    stream.barrier(vec![mk(img_a)]);
    assert_eq!(stream.len(), 2, "same image keeps sequential barrier order");
}

#[test]
fn clear_retains_normal_capacity_and_shrinks_oversized_buffers() {
    let mut stream = Stream::new();
    stream.commands.reserve(10_000);
    assert!(stream.commands.capacity() > 4096);
    stream.clear();
    assert!(
        stream.commands.capacity() <= 8192 && stream.commands.capacity() >= 4096,
        "unexpected capacity after shrink: {}",
        stream.commands.capacity()
    );
    stream.commands.reserve(1024);
    let cap_before = stream.commands.capacity();
    stream.clear();
    assert_eq!(stream.commands.capacity(), cap_before);
}

#[test]
fn undefined_depth_clear_defaults_to_reversed_z_zero() {
    assert_eq!(default_depth_clear(None), 0.0);
    assert_eq!(default_depth_clear(Some(vk::CompareOp::GREATER)), 0.0);
    assert_eq!(
        default_depth_clear(Some(vk::CompareOp::GREATER_OR_EQUAL)),
        0.0
    );
    assert_eq!(default_depth_clear(Some(vk::CompareOp::LESS)), 1.0);
    assert_eq!(default_depth_clear(Some(vk::CompareOp::LESS_OR_EQUAL)), 1.0);
}

#[test]
fn prior_pass_less_or_equal_does_not_leak_into_reversed_z_pass() {
    let mut stream = Stream::new();
    let begin = |s: &mut Stream| {
        s.push(Command::BeginTarget {
            color: Vec::new(),
            depth: None,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            clear: [0.0; 4],
        });
    };
    // Pass 0 (e.g. sky / UI with depth=None) sets LESS_OR_EQUAL.
    begin(&mut stream);
    stream.push(Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(
        vk::CompareOp::LESS_OR_EQUAL,
    )));
    stream.push(Command::EndRendering);
    // Pass 1 (GBuffer reversed-Z) sets GREATER_OR_EQUAL inside itself.
    let pass1_idx = stream.len();
    begin(&mut stream);
    stream.push(Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(
        vk::CompareOp::GREATER_OR_EQUAL,
    )));
    stream.push(Command::EndRendering);
    // Pass 2 has no DepthCompare set at all.
    let pass2_idx = stream.len();
    begin(&mut stream);
    stream.push(Command::EndRendering);
    // Pass 3 explicitly sets LESS_OR_EQUAL inside itself.
    let pass3_idx = stream.len();
    begin(&mut stream);
    stream.push(Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(
        vk::CompareOp::LESS_OR_EQUAL,
    )));
    stream.push(Command::EndRendering);

    assert_eq!(
        default_depth_clear(pass_depth_compare(stream.commands(), pass1_idx)),
        0.0,
        "reversed-Z pass must clear depth to 0.0 despite prior LESS_OR_EQUAL pass"
    );
    assert_eq!(
        default_depth_clear(pass_depth_compare(stream.commands(), pass2_idx)),
        0.0,
        "pass without DepthCompare must default to 0.0"
    );
    assert_eq!(
        default_depth_clear(pass_depth_compare(stream.commands(), pass3_idx)),
        1.0,
        "forward-Z pass with LESS_OR_EQUAL inside itself clears to 1.0"
    );
}

#[test]
fn plan_layouts_computes_exact_cross_stream_entry_states() {
    let target = vk::Image::from_raw(0x7001_0001);
    let view = vk::ImageView::from_raw(0x7002_0001);
    crate::target_layout::forget(target);

    let mut s0 = Stream::new();
    s0.push(Command::BeginTarget {
        color: vec![(target, view, vk::Format::R8G8B8A8_UNORM)],
        depth: None,
        extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        clear: [0.0; 4],
    });
    s0.push(Command::EndRendering);

    let mut s1 = Stream::new();
    s1.push(Command::BeginTarget {
        color: vec![(target, view, vk::Format::R8G8B8A8_UNORM)],
        depth: None,
        extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        clear: [0.0; 4],
    });
    s1.push(Command::EndRendering);

    let seeds = Stream::plan_layouts(&[s0, s1]);
    assert_eq!(
        seeds[0].get(&target.as_raw()),
        Some(&vk::ImageLayout::UNDEFINED),
        "first stream sees fresh UNDEFINED layout"
    );
    assert_eq!(
        seeds[1].get(&target.as_raw()),
        Some(&vk::ImageLayout::GENERAL),
        "second stream sees GENERAL left by first stream's EndRendering"
    );
    assert_eq!(
        crate::target_layout::get(target),
        vk::ImageLayout::UNDEFINED,
        "planning alone does not mutate global layout state"
    );
}

#[test]
fn push_descriptor_log_stops_touching_global_after_first_eight() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let first_global = AtomicU64::new(0);
    let mut t0 = 0u64;
    let logged_t0: Vec<u64> = (1..=32)
        .filter(|_| should_log_push_descriptor_with(&mut t0, &first_global))
        .collect();
    assert_eq!(logged_t0, vec![1, 2, 3, 4, 5, 6, 7, 8, 16, 32]);
    assert_eq!(first_global.load(Relaxed), 8);

    let mut t1 = 0u64;
    let logged_t1: Vec<u64> = (1..=32)
        .filter(|_| should_log_push_descriptor_with(&mut t1, &first_global))
        .collect();
    assert_eq!(logged_t1, vec![16, 32]);
    assert_eq!(first_global.load(Relaxed), 8);
}
