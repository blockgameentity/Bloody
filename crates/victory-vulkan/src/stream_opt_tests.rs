//! Unit tests for barrier coalescing, generic barrier narrowing, per-target
//! writer-stage transitions, and `LOAD_OP_CLEAR` fusion.

use ash::vk;
use ash::vk::Handle;

use crate::command::{ALL_READS, ALL_WRITES, Barrier};
use crate::stream::{ClearValue, Command, Stream};
use crate::stream_opt::{
    PendingBarriers, WorkStages, begin_target_barriers, coalesce_barriers, narrow_barriers,
    plan_fused_clears,
};
use crate::target_layout::{LayoutMap, TargetWriter, note_compute_dispatch, set_writer, with_local_layouts};

fn full_memory_barrier() -> Barrier {
    Barrier::Memory {
        src_access: ALL_WRITES,
        dst_access: ALL_READS | ALL_WRITES,
    }
}

#[test]
fn coalesce_barriers_subsumes_and_preserves_disjoint_scoped_stages() {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

    // Disjoint MemoryScoped stages stay separate inside one Command::Barrier
    // batch so they execute in a single vkCmdPipelineBarrier2 without false
    // cross-stage stalls.
    let mut batch = vec![Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    }];
    coalesce_barriers(
        &mut batch,
        vec![Barrier::MemoryScoped {
            src_stage: S::COLOR_ATTACHMENT_OUTPUT,
            dst_stage: S::FRAGMENT_SHADER,
            src_access: A::COLOR_ATTACHMENT_WRITE,
            dst_access: A::SHADER_SAMPLED_READ,
        }],
    );
    assert_eq!(batch.len(), 2, "disjoint scopes should not cross-pollinate");

    // Same (src_stage, dst_stage) merges access masks in place.
    coalesce_barriers(
        &mut batch,
        vec![Barrier::MemoryScoped {
            src_stage: S::COLOR_ATTACHMENT_OUTPUT,
            dst_stage: S::FRAGMENT_SHADER,
            src_access: A::COLOR_ATTACHMENT_WRITE,
            dst_access: A::SHADER_STORAGE_READ,
        }],
    );
    assert_eq!(batch.len(), 2);
    let Barrier::MemoryScoped { dst_access, .. } = batch[1] else {
        panic!("expected merged MemoryScoped");
    };
    assert_eq!(dst_access, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ);

    // A full Barrier::Memory subsumes all MemoryScoped entries.
    coalesce_barriers(&mut batch, vec![full_memory_barrier()]);
    assert_eq!(batch.len(), 1);
    assert!(matches!(batch[0], Barrier::Memory { .. }));

    // A subsequent MemoryScoped is dropped because Barrier::Memory covers it.
    coalesce_barriers(
        &mut batch,
        vec![Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::COMPUTE_SHADER,
            src_access: A::SHADER_WRITE,
            dst_access: A::SHADER_READ,
        }],
    );
    assert_eq!(batch.len(), 1);
}

#[test]
fn stream_extend_coalesces_adjacent_barriers() {
    let mut stream = Stream::new();
    stream.extend([
        Command::Barrier(vec![full_memory_barrier()]),
        Command::Barrier(vec![full_memory_barrier()]),
    ]);
    assert_eq!(stream.len(), 1);
}

#[test]
fn pending_barriers_collapse_roundtrip_layout_and_batch_distinct_images() {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let img_a = vk::Image::from_raw(0xA001);
    let img_b = vk::Image::from_raw(0xA002);
    let mut pending = PendingBarriers::default();
    let mut flushes = 0usize;

    // Pass 1 closes img_a: COLOR_ATTACHMENT -> GENERAL.
    pending.push_with_flusher(
        vec![Barrier::Image {
            image: img_a,
            aspect: vk::ImageAspectFlags::COLOR,
            from: L::COLOR_ATTACHMENT_OPTIMAL,
            to: L::GENERAL,
            src: S::COLOR_ATTACHMENT_OUTPUT,
            dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
            src_access: A::COLOR_ATTACHMENT_WRITE,
            dst_access: A::SHADER_READ | A::COLOR_ATTACHMENT_READ,
        }],
        |_| flushes += 1,
    );
    // Title memory barrier merges into the same pending batch.
    pending.push_with_flusher(
        vec![Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::ALL_GRAPHICS,
            src_access: A::SHADER_WRITE,
            dst_access: A::SHADER_READ,
        }],
        |_| flushes += 1,
    );
    // Pass 2 immediately re-opens img_a + img_b with ZERO work in between:
    // img_a collapses COLOR_ATTACHMENT -> GENERAL -> COLOR_ATTACHMENT into
    // COLOR_ATTACHMENT -> COLOR_ATTACHMENT, and img_b joins the same batch!
    pending.push_with_flusher(
        vec![
            Barrier::Image {
                image: img_a,
                aspect: vk::ImageAspectFlags::COLOR,
                from: L::GENERAL,
                to: L::COLOR_ATTACHMENT_OPTIMAL,
                src: S::COLOR_ATTACHMENT_OUTPUT,
                dst: S::COLOR_ATTACHMENT_OUTPUT,
                src_access: A::COLOR_ATTACHMENT_WRITE,
                dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            },
            Barrier::Image {
                image: img_b,
                aspect: vk::ImageAspectFlags::COLOR,
                from: L::UNDEFINED,
                to: L::COLOR_ATTACHMENT_OPTIMAL,
                src: S::NONE,
                dst: S::COLOR_ATTACHMENT_OUTPUT,
                src_access: A::NONE,
                dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            },
        ],
        |_| flushes += 1,
    );
    assert_eq!(flushes, 0, "all barriers stayed in one un-flushed batch");
    assert_eq!(pending.snapshot().len(), 3);
    let Barrier::Image {
        from,
        to,
        src,
        dst,
        ..
    } = pending.snapshot()[0]
    else {
        panic!("expected collapsed image barrier for img_a");
    };
    assert_eq!(from, L::COLOR_ATTACHMENT_OPTIMAL);
    assert_eq!(to, L::COLOR_ATTACHMENT_OPTIMAL);
    assert_eq!(src, S::COLOR_ATTACHMENT_OUTPUT);
    assert_eq!(dst, S::COLOR_ATTACHMENT_OUTPUT);
}

#[test]
fn narrow_barriers_scopes_compute_to_compute_and_drops_redundant_empty_barrier() {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let cmds = vec![
        Command::Dispatch { x: 8, y: 1, z: 1 },
        Command::Barrier(vec![full_memory_barrier()]),
        Command::DispatchIndirect {
            buffer: vk::Buffer::from_raw(1),
            offset: 0,
        },
        Command::Barrier(vec![full_memory_barrier()]),
        Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    let mut dirty = WorkStages::COMPUTE;
    let narrowed = narrow_barriers(&[full_memory_barrier()], &mut dirty, &cmds, 1, false);
    assert_eq!(dirty, WorkStages::EMPTY);
    assert_eq!(narrowed.len(), 1);
    let Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access,
        dst_access,
    } = narrowed[0]
    else {
        panic!("expected MemoryScoped");
    };
    assert_eq!(src_stage, S::COMPUTE_SHADER);
    assert_eq!(src_access, A::SHADER_WRITE);
    assert!(!dst_stage.contains(S::ALL_COMMANDS));
    assert!(dst_stage.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER | S::DRAW_INDIRECT));
    assert!(dst_access.contains(A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ));
    assert!(!dst_access.contains(A::MEMORY_READ | A::MEMORY_WRITE));

    // A second generic barrier with zero GPU work since the previous one is dropped.
    let dropped = narrow_barriers(&[full_memory_barrier()], &mut dirty, &cmds, 1, false);
    assert!(dropped.is_empty(), "redundant zero-work barrier must be dropped");

    // End-of-stream barrier uses full GPU consumer set without ALL_COMMANDS.
    let mut dirty_end = WorkStages::TRANSFER;
    let end = narrow_barriers(&[full_memory_barrier()], &mut dirty_end, &cmds, 3, false);
    let Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access,
        dst_access,
    } = end[0]
    else {
        panic!("expected MemoryScoped at end of stream");
    };
    assert_eq!(src_stage, S::ALL_TRANSFER);
    assert_eq!(src_access, A::TRANSFER_WRITE);
    assert!(!dst_stage.contains(S::ALL_COMMANDS));
    assert!(dst_stage.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER | S::DRAW_INDIRECT));
    assert!(dst_access.contains(A::INDIRECT_COMMAND_READ | A::DEPTH_STENCIL_ATTACHMENT_READ));
}

#[test]
fn narrow_barriers_falls_back_safely_for_conditional_rendering() {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![full_memory_barrier()]),
        Command::BeginConditional {
            buffer: vk::Buffer::from_raw(5),
            offset: 0,
            inverted: false,
        },
        Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        Command::EndConditional,
        Command::Barrier(vec![full_memory_barrier()]),
    ];
    let mut dirty = WorkStages::COMPUTE;
    let narrowed = narrow_barriers(&[full_memory_barrier()], &mut dirty, &cmds, 1, false);
    let Barrier::MemoryScoped {
        dst_stage,
        dst_access,
        ..
    } = narrowed[0]
    else {
        panic!("expected MemoryScoped");
    };
    assert_eq!(dst_stage, S::ALL_COMMANDS);
    assert_eq!(dst_access, A::MEMORY_READ | A::MEMORY_WRITE);
}

#[test]
fn begin_target_barriers_use_exact_per_target_writer_stages() {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let rt_fresh = vk::Image::from_raw(0xB001);
    let rt_color = vk::Image::from_raw(0xB002);
    let rt_xfer = vk::Image::from_raw(0xB003);
    let dsv = vk::Image::from_raw(0xB004);
    let view = vk::ImageView::from_raw(0xB100);

    let ((), _) = with_local_layouts(LayoutMap::default(), || {
        set_writer(rt_color, L::GENERAL, TargetWriter::COLOR);
        set_writer(rt_xfer, L::GENERAL, TargetWriter::TRANSFER);
        set_writer(
            dsv,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            TargetWriter::DEPTH_STENCIL,
        );

        let (bs, color_from, depth_from) = begin_target_barriers(
            &[
                (rt_fresh, view, vk::Format::R8G8B8A8_UNORM),
                (rt_color, view, vk::Format::R8G8B8A8_UNORM),
                (rt_xfer, view, vk::Format::R8G8B8A8_UNORM),
            ],
            Some((dsv, view, vk::Format::D32_SFLOAT_S8_UINT)),
        );
        assert_eq!(color_from, vec![L::UNDEFINED, L::GENERAL, L::GENERAL]);
        assert_eq!(depth_from, Some(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        assert_eq!(bs.len(), 4);

        // Fresh UNDEFINED target -> NONE / NONE (zero stall).
        assert!(matches!(
            bs[0],
            Barrier::Image { src: S::NONE, src_access: A::NONE, .. }
        ));
        // Color-written target -> COLOR_ATTACHMENT_OUTPUT / COLOR_ATTACHMENT_WRITE.
        assert!(matches!(
            bs[1],
            Barrier::Image {
                src: S::COLOR_ATTACHMENT_OUTPUT,
                src_access: A::COLOR_ATTACHMENT_WRITE,
                ..
            }
        ));
        // Transfer-written target -> ALL_TRANSFER / TRANSFER_WRITE.
        assert!(matches!(
            bs[2],
            Barrier::Image {
                src: S::ALL_TRANSFER,
                src_access: A::TRANSFER_WRITE,
                ..
            }
        ));
        // Depth target -> EARLY|LATE_FRAGMENT_TESTS / DEPTH_STENCIL_ATTACHMENT_WRITE.
        let Barrier::Image {
            src, src_access, ..
        } = bs[3]
        else {
            panic!("expected depth image barrier");
        };
        assert_eq!(src, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
        assert_eq!(src_access, A::DEPTH_STENCIL_ATTACHMENT_WRITE);

        // After a compute dispatch, GENERAL targets gain COMPUTE_SHADER while
        // DEPTH_STENCIL_ATTACHMENT_OPTIMAL stays exact.
        note_compute_dispatch();
        let (bs2, _, _) = begin_target_barriers(
            &[(rt_color, view, vk::Format::R8G8B8A8_UNORM)],
            Some((dsv, view, vk::Format::D32_SFLOAT_S8_UINT)),
        );
        let Barrier::Image {
            src: c_src,
            src_access: c_acc,
            ..
        } = bs2[0]
        else {
            panic!("expected color barrier");
        };
        assert_eq!(c_src, S::COLOR_ATTACHMENT_OUTPUT | S::COMPUTE_SHADER);
        assert_eq!(c_acc, A::COLOR_ATTACHMENT_WRITE | A::SHADER_WRITE);
        let Barrier::Image {
            src: d_src,
            src_access: d_acc,
            ..
        } = bs2[1]
        else {
            panic!("expected depth barrier");
        };
        assert_eq!(d_src, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
        assert_eq!(d_acc, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    });
}

#[test]
fn plan_fused_clears_fuses_color_and_split_depth_stencil_and_stops_at_draw() {
    let rt0 = vk::Image::from_raw(0xC001);
    let rt1 = vk::Image::from_raw(0xC002);
    let dsv = vk::Image::from_raw(0xC003);
    let other = vk::Image::from_raw(0xC004);
    let view = vk::ImageView::from_raw(0xC100);
    let color = vec![
        (rt0, view, vk::Format::R16G16B16A16_SFLOAT),
        (rt1, view, vk::Format::R8G8B8A8_UNORM),
    ];
    let depth = Some((dsv, view, vk::Format::D32_SFLOAT_S8_UINT));

    let cmds = vec![
        Command::BeginTarget {
            color: color.clone(),
            depth,
            extent: vk::Extent2D {
                width: 1920,
                height: 1080,
            },
            clear: [0.0; 4],
        },
        Command::SetViewport(vec![vk::Viewport::default()]),
        Command::ClearTarget {
            image: rt0,
            format: vk::Format::R16G16B16A16_SFLOAT,
            value: ClearValue::Color([0.25, 0.5, 0.75, 1.0]),
            area: None,
        },
        Command::BindPipeline {
            point: vk::PipelineBindPoint::GRAPHICS,
            pipeline: vk::Pipeline::from_raw(9),
            layout: vk::PipelineLayout::from_raw(10),
        },
        // Depth-only clear must leave stencil as LOAD!
        Command::ClearTarget {
            image: dsv,
            format: vk::Format::D32_SFLOAT_S8_UINT,
            value: ClearValue::DepthStencil {
                depth: Some(0.0),
                stencil: None,
            },
            area: None,
        },
        Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Clear after a Draw must NOT be fused!
        Command::ClearTarget {
            image: rt1,
            format: vk::Format::R8G8B8A8_UNORM,
            value: ClearValue::Color([1.0, 0.0, 0.0, 1.0]),
            area: None,
        },
    ];

    let fused = plan_fused_clears(
        &cmds,
        0,
        &color,
        depth,
        &[vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL],
        Some(vk::ImageLayout::GENERAL),
        [0.0; 4],
        1.0,
        true,
    );
    assert_eq!(fused.skipped_indices, vec![2, 4]);
    assert_eq!(fused.color[0].0, vk::AttachmentLoadOp::CLEAR);
    // SAFETY: initialized as float32 color clear.
    let c0 = unsafe { fused.color[0].1.color.float32 };
    assert_eq!(c0, [0.25, 0.5, 0.75, 1.0]);
    assert_eq!(
        fused.color[1].0,
        vk::AttachmentLoadOp::LOAD,
        "rt1 clear happened after Draw and must stay LOAD"
    );
    let (d_load, s_load, has_stencil, d_cv) = fused.depth.expect("depth plan");
    assert_eq!(d_load, vk::AttachmentLoadOp::CLEAR);
    assert_eq!(
        s_load,
        vk::AttachmentLoadOp::LOAD,
        "depth-only clear must preserve stencil plane"
    );
    assert!(has_stencil);
    // SAFETY: initialized as depth_stencil clear.
    let ds = unsafe { d_cv.depth_stencil };
    assert_eq!(ds.depth, 0.0);

    // Clear of an unrelated image stops fusion before touching later clears.
    let cmds_other = vec![
        cmds[0].clone(),
        Command::ClearTarget {
            image: other,
            format: vk::Format::R8G8B8A8_UNORM,
            value: ClearValue::Color([1.0; 4]),
            area: None,
        },
        Command::ClearTarget {
            image: rt0,
            format: vk::Format::R16G16B16A16_SFLOAT,
            value: ClearValue::Color([0.1; 4]),
            area: None,
        },
    ];
    let fused_other = plan_fused_clears(
        &cmds_other,
        0,
        &color,
        depth,
        &[vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL],
        Some(vk::ImageLayout::GENERAL),
        [0.0; 4],
        0.0,
        true,
    );
    assert!(fused_other.skipped_indices.is_empty());
    assert_eq!(fused_other.color[0].0, vk::AttachmentLoadOp::LOAD);
}

#[test]
fn plan_layouts_propagates_cross_stream_compute_epoch_and_lazy_reopen() {
    let rt = vk::Image::from_raw(0xD001);
    let view = vk::ImageView::from_raw(0xD100);
    crate::target_layout::forget(rt);

    // Stream 0 renders to rt, then runs a Barrier + Dispatch (no draws after).
    let mut s0 = Stream::new();
    s0.push(Command::BeginTarget {
        color: vec![(rt, view, vk::Format::R8G8B8A8_UNORM)],
        depth: None,
        extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        clear: [0.0; 4],
    });
    s0.push(Command::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    s0.barrier(vec![full_memory_barrier()]);
    s0.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    s0.push(Command::EndRendering);

    // Stream 1 re-opens rt: must see GENERAL + COLOR|COMPUTE writer!
    let mut s1 = Stream::new();
    s1.push(Command::BeginTarget {
        color: vec![(rt, view, vk::Format::R8G8B8A8_UNORM)],
        depth: None,
        extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        clear: [0.0; 4],
    });
    s1.push(Command::EndRendering);

    let seeds = Stream::plan_layouts(&[s0, s1]);
    assert_eq!(seeds[0].get(&rt.as_raw()), Some(&vk::ImageLayout::UNDEFINED));
    assert_eq!(seeds[1].get(&rt.as_raw()), Some(&vk::ImageLayout::GENERAL));
    assert_eq!(
        seeds[1].writer(&rt.as_raw()),
        Some(TargetWriter::COLOR.union(TargetWriter::COMPUTE))
    );
}

#[test]
fn stream_opt_v2_tag_fast_paths_and_pending_handles_match_fallback() {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let (img, view) = (vk::Image::from_raw(0xABCD), vk::ImageView::from_raw(0x1234));
    let begin = Command::BeginTarget {
        color: vec![(img, view, vk::Format::R8G8B8A8_UNORM)],
        depth: None, extent: vk::Extent2D { width: 64, height: 64 }, clear: [0.0; 4],
    };
    let mut s = Stream::new();
    s.push(begin.clone());
    for _ in 0..40 { s.push(Command::SetStencilReference(3)); }
    s.push(Command::ClearTarget { image: img, format: vk::Format::R8G8B8A8_UNORM, value: ClearValue::Color([1.0; 4]), area: None });
    s.push(Command::EndRendering);
    for _ in 0..35 { s.push(Command::SetStencilReference(1)); }
    s.push(begin.clone());
    s.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    s.barrier(vec![full_memory_barrier()]);
    s.barrier(vec![Barrier::MemoryScoped { src_stage: S::COMPUTE_SHADER, dst_stage: S::FRAGMENT_SHADER, src_access: A::SHADER_WRITE, dst_access: A::SHADER_READ }]);
    let tags = s.tags().expect("recorded stream maintains tags");
    assert_eq!(tags.len(), s.commands().len());
    assert!(!s.has_cond());
    assert_eq!(crate::stream_opt::last_conditional_index_with_tags(s.commands(), Some(tags), false), None);
    assert_eq!(
        crate::stream_opt::pass_lean::empty_with_tags(s.commands(), Some(tags), 0, |_, _| true),
        crate::stream_opt::pass_lean::empty(s.commands(), 0, |_, _| true)
    );
    assert_eq!(
        crate::stream_opt::pass_merge::mergeable_same_target_with_tags(s.commands(), Some(tags), 42, &begin, |_, _| true, |_| false),
        crate::stream_opt::pass_merge::mergeable_same_target(s.commands(), 42, &begin, |_, _| true, |_| false)
    );
    // `PendingBarriers` with >= 10 images + mixed memory barrier stays in lockstep.
    let (mut pending, mut flushed) = (PendingBarriers::default(), Vec::new());
    let batch: Vec<Barrier> = (0..10u64).map(|i| Barrier::Image {
        image: vk::Image::from_raw(0x1000 + i), aspect: vk::ImageAspectFlags::COLOR,
        from: L::UNDEFINED, to: L::GENERAL, src: S::NONE, dst: S::COMPUTE_SHADER, src_access: A::NONE, dst_access: A::SHADER_READ,
    }).collect();
    pending.push_with_flusher(batch, |b| flushed.push(b.len()));
    pending.push_with_flusher(vec![Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER, dst_stage: S::DRAW_INDIRECT, src_access: A::SHADER_WRITE, dst_access: A::INDIRECT_COMMAND_READ,
    }], |b| flushed.push(b.len()));
    pending.push_with_flusher(vec![Barrier::Image {
        image: vk::Image::from_raw(0x1009), aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL, to: L::COLOR_ATTACHMENT_OPTIMAL, src: S::COMPUTE_SHADER, dst: S::COLOR_ATTACHMENT_OUTPUT,
        src_access: A::SHADER_WRITE, dst_access: A::COLOR_ATTACHMENT_WRITE,
    }], |b| flushed.push(b.len()));
    assert!(flushed.is_empty(), "collapsible tail image merges in place");
    assert_eq!(pending.snapshot().len(), 11);
}
