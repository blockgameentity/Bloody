//! What a clamp batch waits for ([`super::ahead`]), and which indirect commands share one.

use ash::vk::{self, AccessFlags2 as A, Handle as _, PipelineStageFlags2 as S};

use super::ahead::Ahead;
use super::gpu::Replay;
use super::precise::{DispatchHint, Range, Record, WriteSet};
use super::{Barriers, Plan, plan_joined};
use crate::command::Barrier;
use crate::stream::Command;

const DIRECT: Command = Command::Dispatch { x: 1, y: 1, z: 1 };

fn uav() -> Command {
    let shaders = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
    let uav = A::SHADER_READ | A::SHADER_WRITE;
    Command::Barrier(vec![Barrier::MemoryScoped { src_stage: shaders, dst_stage: shaders, src_access: uav, dst_access: uav }])
}

fn hint(writes: &[Range], heap: bool, args: Option<Range>) -> Command {
    Command::DispatchHint(DispatchHint {
        writes: if heap { WriteSet::Heap(writes.into()) } else { WriteSet::Known(writes.into()) },
        args,
        args_in_uav: true,
        access: None,
    })
}

fn bind(pipeline: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(pipeline),
        layout: vk::PipelineLayout::from_raw(1),
    }
}

fn ind(offset: u64) -> Command {
    Command::DispatchIndirect { buffer: vk::Buffer::from_raw(3), offset }
}

fn record(at: u64) -> Record {
    Record { at: (at, 12), in_uav: true }
}

/// `commands` noted, then what a batch reading `at` waits for.
fn waits(a: &mut Ahead, commands: &[Command], at: &[Record]) -> Option<S> {
    for c in commands {
        if let Command::Barrier(b) = c {
            b.iter().for_each(|b| a.barrier(b));
        }
        a.work_with(c, &|_| true);
    }
    a.drain(Some(at), false).map(|b| match b {
        Barrier::MemoryScoped { src_stage, .. } => src_stage,
        b => panic!("{b:?}"),
    })
}

#[test]
fn work_from_before_the_stream_is_drained_once() {
    let mut a = Ahead::with(true, true);
    assert!(waits(&mut a, &[], &[record(0)]).is_some());
    assert_eq!(waits(&mut a, &[uav()], &[record(0)]), None);
    let mut old = Ahead::with(false, false);
    assert!(waits(&mut old, &[], &[record(0)]).is_some());
    assert!(waits(&mut old, &[uav()], &[record(0)]).is_some(), "no shader barrier ever covered the transfers");
}

#[test]
fn only_a_dispatch_that_may_write_the_records_is_waited_for() {
    let mut a = Ahead::with(true, true);
    a.drain(None, false);
    let beside = [bind(5), hint(&[(0x9000, 64)], false, None), DIRECT];
    assert_eq!(waits(&mut a, &beside, &[record(0x100)]), None);
    assert_eq!(waits(&mut a, &[], &[record(0x9000)]), Some(S::COMPUTE_SHADER), "it was not forgotten");
    let heap = [hint(&[], true, None), DIRECT];
    assert_eq!(waits(&mut a, &heap, &[record(0x100)]), Some(S::COMPUTE_SHADER));
    assert_eq!(waits(&mut a, &[DIRECT], &[record(0x100)]), Some(S::COMPUTE_SHADER), "no hint: anything");
    a.work_with(&hint(&[(0x9000, 64)], false, None), &|_| true);
    a.work_with(&DIRECT, &|_| true);
    assert!(a.drain(None, false).is_some(), "records that are not known may be anywhere");
}

#[test]
fn a_lapped_ring_waits_for_everything() {
    let mut a = Ahead::with(true, true);
    a.drain(None, false);
    let all = a.drain(Some(&[record(0)]), true);
    assert!(matches!(all, Some(Barrier::MemoryScoped { src_stage, .. }) if src_stage.contains(S::ALL_COMMANDS)));
}

/// Two indirect dispatches with `between`; the batches with and without joining.
fn batches(between: &[Command]) -> (usize, usize) {
    let mut c = vec![bind(5), hint(&[], false, Some((0x100, 12))), ind(0)];
    c.extend_from_slice(between);
    c.extend([hint(&[], false, Some((0x200, 12))), ind(0x100)]);
    let of = |join| plan_joined(&c, Barriers::Precise, &|_| true, crate::indirect_clamp::Rules { join: join, through_null: true }).batches.len();
    (of(false), of(true))
}

#[test]
fn a_barrier_with_no_writer_of_the_records_parts_no_batch() {
    assert_eq!(batches(&[uav()]), (2, 1));
    assert_eq!(batches(&[uav(), hint(&[(0x9000, 64)], false, None), DIRECT, uav()]), (2, 1));
    assert_eq!(batches(&[Command::EndRendering]), (2, 1), "nor does a pass edge");
    let draw = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
    assert_eq!(batches(&[draw]), (2, 2), "a draw may write anything");
}

#[test]
fn a_writer_of_the_later_record_parts_them() {
    assert_eq!(batches(&[hint(&[(0x200, 64)], false, None), DIRECT, uav()]), (2, 2));
    assert_eq!(batches(&[hint(&[], true, None), DIRECT, uav()]), (2, 2), "a heap write may be the record");
    assert_eq!(batches(&[DIRECT, uav()]), (2, 2), "no hint");
    assert_eq!(batches(&[bind(0), DIRECT, bind(5), uav()]), (2, 1), "a null pipeline writes nothing");
    let copy = Command::CopyBuffer { src: vk::Buffer::from_raw(1), src_offset: 0, dst: vk::Buffer::from_raw(3), dst_offset: 0, size: 12 };
    assert_eq!(batches(&[copy, uav()]), (2, 2));
}

/// Batches in front of one command need one barrier in front and one behind, not a pair each.
#[test]
fn batches_at_one_command_share_their_barriers() {
    let mesh = Command::DrawMeshTasksIndirect { buffer: vk::Buffer::from_raw(7), offset: 0, count: 1 };
    let draw = Command::DrawIndirect { buffer: vk::Buffer::from_raw(8), offset: 0, count: 1 };
    let plan: Plan = plan_joined(&[mesh, draw], Barriers::Precise, &|_| true, crate::indirect_clamp::Rules { join: true, through_null: true });
    let at: Vec<usize> = (0..2).filter(|&i| plan.batch_at(i).is_some()).collect();
    for share in [false, true] {
        let mut r = Replay::with(&plan, share, true, true);
        for &i in &at {
            let (passes, batches) = (r.pretend(i, false), plan.batches_at(i).count());
            assert_eq!(passes.len(), if share { 1 } else { batches });
            assert_eq!(passes.iter().map(|p| p.1.len()).sum::<usize>(), batches);
        }
    }
}

#[test]
fn a_read_only_graphics_draw_needs_no_clamp_pre_drain() {
    let draw = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
    let bind_gfx = |p: u64| Command::BindPipeline {
        point: vk::PipelineBindPoint::GRAPHICS,
        pipeline: vk::Pipeline::from_raw(p),
        layout: vk::PipelineLayout::from_raw(1),
    };
    let mut a = Ahead::with(true, true);
    a.drain(None, false);
    // Pipeline 10 is read-only; pipeline 20 may write.
    a.work_with(&bind_gfx(10), &|p| p != 10);
    a.work_with(&draw, &|p| p != 10);
    assert!(a.drain(Some(&[record(0x100)]), false).is_none());

    a.work_with(&bind_gfx(20), &|p| p != 10);
    a.work_with(&draw, &|p| p != 10);
    let pre = a.drain(Some(&[record(0x100)]), false).expect("writing draw must drain");
    assert!(matches!(pre, Barrier::MemoryScoped { src_stage, .. } if src_stage.contains(S::ALL_GRAPHICS)));

    // Unbound (0) graphics pipeline stays conservative.
    let mut b = Ahead::with(true, true);
    b.drain(None, false);
    b.work(&draw);
    assert!(b.drain(Some(&[record(0x100)]), false).is_some());
}

#[test]
fn pre_tight_skips_image_and_query_ops_but_keeps_buffer_writes() {
    let img = vk::Image::from_raw(11);
    let img2 = vk::Image::from_raw(12);
    let buf = vk::Buffer::from_raw(13);
    let pool = vk::QueryPool::from_raw(14);
    let no_write = [
        Command::BeginTarget { color: Vec::new(), depth: None, extent: vk::Extent2D { width: 1, height: 1 }, clear: [0.0; 4] },
        Command::BeginRendering { color: Vec::new(), depth: None, extent: vk::Extent2D { width: 1, height: 1 }, clears: Vec::new() },
        Command::EndRendering,
        Command::ClearTarget { image: img, format: vk::Format::R8G8B8A8_UNORM, value: crate::target_layout::ClearValue::Color([0.0; 4]), area: None },
        Command::CopyImageRegion(crate::copy_region::ImageRegion {
            from: img, to: img2,
            from_format: vk::Format::R8G8B8A8_UNORM, to_format: vk::Format::R8G8B8A8_UNORM,
            from_sub: (0, 0), to_sub: (0, 0), from_offset: (0, 0), to_offset: (0, 0), extent: (4, 4),
        }),
        Command::CopyDepthFromImage(crate::depth_copy::DepthCopy {
            src_image: img, src_view: vk::ImageView::from_raw(1), src_format: vk::Format::D32_SFLOAT,
            dst_image: img2, dst_view: vk::ImageView::from_raw(2), dst_format: vk::Format::D32_SFLOAT,
            src_offset: (0, 0), dst_offset: (0, 0), extent: (4, 4), mode: crate::depth_copy::DepthCopyMode::Float,
        }),
        Command::CopyBufferToImage { src: buf, src_offset: 0, image: img, extent: vk::Extent2D { width: 4, height: 4 } },
        Command::CopyImage { from: img, to: img2, extent: vk::Extent2D { width: 4, height: 4 } },
        Command::ClearColorImage { image: img, layout: vk::ImageLayout::GENERAL, color: [0.0; 4] },
        Command::BeginQuery { pool, index: 0, precise: false },
        Command::EndQuery { pool, index: 0 },
        Command::ResetQueries { pool, first: 0, count: 1 },
        Command::WriteTimestamp { pool, index: 0 },
    ];
    for cmd in &no_write {
        let mut tight = Ahead::with_tight(true, true, true);
        tight.drain(None, false);
        assert!(waits(&mut tight, std::slice::from_ref(cmd), &[record(0x100)]).is_none(), "{} must not drain with tight", cmd.name());

        let mut plain = Ahead::with_tight(true, true, false);
        plain.drain(None, false);
        assert!(waits(&mut plain, std::slice::from_ref(cmd), &[record(0x100)]).is_some(), "{} drains without tight", cmd.name());
    }

    let must_drain = [
        Command::CopyBuffer { src: buf, src_offset: 0, dst: buf, dst_offset: 16, size: 16 },
        Command::CopyMemory(crate::copy_memory::MemoryCopy { src: buf, src_offset: 0, dst: buf, dst_offset: 16, size: 16, note: 0 }),
        Command::CopyImageToBuffer(crate::copy_memory::ImageToBuffer::rect(img, vk::Format::R8G8B8A8_UNORM, (4, 4), buf, 0)),
        Command::CopyQueryResults { pool, first: 0, count: 1, buffer: buf, offset: 0, stride: 8 },
        Command::BeginConditional { buffer: buf, offset: 0, inverted: false },
        Command::EndConditional,
    ];
    for cmd in &must_drain {
        let mut tight = Ahead::with_tight(true, true, true);
        tight.drain(None, false);
        assert!(waits(&mut tight, std::slice::from_ref(cmd), &[record(0x100)]).is_some(), "{} must still drain with tight", cmd.name());
    }
}

#[test]
fn pre_tight_copy_post_clears_transfer_only() {
    let buf = vk::Buffer::from_raw(13);
    let copy_mem = Command::CopyMemory(crate::copy_memory::MemoryCopy {
        src: buf, src_offset: 0, dst: buf, dst_offset: 16, size: 16, note: 0,
    });

    // CopyMemory followed by copy_post leaves nothing dirty in tight mode.
    let mut tight = Ahead::with_tight(true, true, true);
    tight.drain(None, false);
    tight.work_with(&copy_mem, &|_| true);
    tight.copy_post();
    assert!(tight.drain(Some(&[record(0x100)]), false).is_none());

    // Without tight, copy_post is a no-op so TRANSFER remains dirty.
    let mut plain = Ahead::with_tight(true, true, false);
    plain.drain(None, false);
    plain.work_with(&copy_mem, &|_| true);
    plain.copy_post();
    assert_eq!(waits(&mut plain, &[], &[record(0x100)]), Some(S::ALL_TRANSFER));

    // copy_post must NOT clear dirty compute or graphics stages.
    let mut mixed = Ahead::with_tight(true, true, true);
    mixed.drain(None, false);
    mixed.work_with(&DIRECT, &|_| true);
    mixed.work_with(&copy_mem, &|_| true);
    mixed.copy_post();
    assert_eq!(waits(&mut mixed, &[], &[record(0x100)]), Some(S::COMPUTE_SHADER));
}

#[test]
fn pre_tight_merge_crosses_image_ops_and_stops_at_buffer_writes() {
    let img = vk::Image::from_raw(11);
    let img2 = vk::Image::from_raw(12);
    let buf = vk::Buffer::from_raw(13);
    let pool = vk::QueryPool::from_raw(14);
    let mesh = Command::DrawMeshTasksIndirect { buffer: vk::Buffer::from_raw(7), offset: 0, count: 1 };
    let begin = Command::BeginTarget { color: Vec::new(), depth: None, extent: vk::Extent2D { width: 1, height: 1 }, clear: [0.0; 4] };
    let bind_c = Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(10),
        layout: vk::PipelineLayout::null(),
    };

    let merge_across = [
        Command::CopyBufferToImage { src: buf, src_offset: 0, image: img, extent: vk::Extent2D { width: 4, height: 4 } },
        Command::CopyImage { from: img, to: img2, extent: vk::Extent2D { width: 4, height: 4 } },
        Command::ClearColorImage { image: img, layout: vk::ImageLayout::GENERAL, color: [0.0; 4] },
        Command::BeginRendering { color: Vec::new(), depth: None, extent: vk::Extent2D { width: 1, height: 1 }, clears: Vec::new() },
    ];
    for between in merge_across {
        let cmds = [bind_c.clone(), hint(&[], false, Some((0x100, 12))), ind(0), between, begin.clone(), mesh.clone()];
        let mut plain = crate::indirect_clamp::plan_unhoisted(&cmds, Barriers::Precise);
        super::hoist::apply(&mut plain, &cmds);
        super::hoist::merge_with(&mut plain, &cmds, Barriers::Precise, &|_| false, true, false);
        assert_ne!(plain.batches[0].start, plain.batches[1].start, "plain must not merge");
        assert_eq!(plain.tight_merged, 0);

        let mut tight = crate::indirect_clamp::plan_unhoisted(&cmds, Barriers::Precise);
        super::hoist::apply(&mut tight, &cmds);
        super::hoist::merge_with(&mut tight, &cmds, Barriers::Precise, &|_| false, true, true);
        assert_eq!(tight.batches[0].start, tight.batches[1].start, "tight merges across image/pass op");
        assert_eq!(tight.tight_merged, 1);
    }

    let walls = [
        Command::CopyMemory(crate::copy_memory::MemoryCopy { src: buf, src_offset: 0, dst: buf, dst_offset: 16, size: 16, note: 0 }),
        Command::CopyImageToBuffer(crate::copy_memory::ImageToBuffer::rect(img, vk::Format::R8G8B8A8_UNORM, (4, 4), buf, 0)),
        Command::CopyQueryResults { pool, first: 0, count: 1, buffer: buf, offset: 0, stride: 8 },
    ];
    for wall in walls {
        let cmds = [bind_c.clone(), hint(&[], false, Some((0x100, 12))), ind(0), wall, begin.clone(), mesh.clone()];
        let mut tight = crate::indirect_clamp::plan_unhoisted(&cmds, Barriers::Precise);
        super::hoist::apply(&mut tight, &cmds);
        super::hoist::merge_with(&mut tight, &cmds, Barriers::Precise, &|_| false, true, true);
        assert_ne!(tight.batches[0].start, tight.batches[1].start, "tight must stop at buffer writer");
        assert_eq!(tight.tight_merged, 0);
    }
}


