//! `VICTORY_DISPATCH_BARRIERS=title`: indirect dispatches between two of the title's barriers
//! share one clamp batch, and the batch adds no barrier the title did not ask for.

use ash::vk::{self, Handle as _};

use super::gpu::pre_barrier;
use super::{Barriers, Kind, plan_with};
use crate::command::Barrier;
use crate::stream::Command;
use crate::stream_opt::WorkStages;

fn buf(n: u64) -> vk::Buffer {
    vk::Buffer::from_raw(n)
}

fn ind(o: u64) -> Command {
    Command::DispatchIndirect { buffer: buf(3), offset: o }
}

fn direct() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn title_barrier() -> Command {
    Command::Barrier(vec![Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
    }])
}

#[test]
fn all_mode_keeps_one_batch_per_indirect_dispatch() {
    let p = plan_with(&[ind(0), direct(), ind(12), ind(24)], Barriers::All);
    assert_eq!(p.batches.len(), 3);
}

#[test]
fn a_span_without_a_title_barrier_is_one_batch_at_its_first_dispatch() {
    let cmds = [title_barrier(), direct(), ind(0), direct(), ind(12), ind(24), direct()];
    let p = plan_with(&cmds, Barriers::Title);
    assert_eq!(p.batches.len(), 1, "one batch for the whole span");
    let (_, b) = p.batch_at(2).expect("in front of the first indirect dispatch");
    assert_eq!(b.kind, Kind::Dispatch);
    // 3 adjacent records of one buffer merge into one copy.
    assert_eq!((b.groups.len(), b.groups[0].records), (1, 3));
    for (i, want) in [(2, 0), (4, 12), (5, 24)] {
        assert_eq!(p.redirect(i).unwrap().dst, b.groups[0].dst + want);
    }
    assert!(p.redirect(1).is_none() && p.redirect(3).is_none(), "direct dispatches are untouched");
}

#[test]
fn a_title_barrier_ends_the_span() {
    let cmds = [ind(0), title_barrier(), ind(12)];
    let p = plan_with(&cmds, Barriers::Title);
    assert_eq!(p.batches.len(), 2);
    assert_ne!(p.redirect(0).unwrap().batch, p.redirect(2).unwrap().batch);
}

#[test]
fn a_draw_a_copy_or_a_pass_edge_ends_the_span() {
    let draw = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
    let copy = Command::CopyBuffer { src: buf(1), src_offset: 0, dst: buf(3), dst_offset: 0, size: 12 };
    for end in [draw, copy, Command::EndRendering] {
        let p = plan_with(&[ind(0), end, ind(12)], Barriers::Title);
        assert_eq!(p.batches.len(), 2);
    }
}

#[test]
fn state_between_dispatches_does_not_end_the_span() {
    let cmds = [ind(0), Command::SetStencilReference(1), Command::PushConstants {
        layout: vk::PipelineLayout::null(),
        stages: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        constants: Vec::new(),
    }, ind(12)];
    assert_eq!(plan_with(&cmds, Barriers::Title).batches.len(), 1);
}

#[test]
fn a_mesh_run_is_still_ended_by_a_dispatch() {
    let mesh = |o| Command::DrawMeshTasksIndirect { buffer: buf(7), offset: o, count: 1 };
    let p = plan_with(&[mesh(0), direct(), mesh(12)], Barriers::Title);
    assert_eq!(p.batches.len(), 2);
}

#[test]
fn the_pre_barrier_is_what_the_mode_says() {
    // Default: everything, whatever was recorded.
    assert!(matches!(
        pre_barrier(Barriers::All, false, WorkStages::EMPTY),
        Some(Barrier::MemoryScoped { src_stage, .. }) if src_stage == vk::PipelineStageFlags2::ALL_COMMANDS
    ));
    // Title: the title's barrier was the previous command, so none.
    assert!(pre_barrier(Barriers::Title, false, WorkStages::EMPTY).is_none());
    // Title: only the work since that barrier, in its own stages.
    let Some(Barrier::MemoryScoped { src_stage, dst_stage, .. }) =
        pre_barrier(Barriers::Title, false, WorkStages::COMPUTE)
    else {
        panic!("compute work since the last barrier is waited for");
    };
    assert_eq!(src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
    assert_eq!(dst_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
    // Title: a ring that wrapped may still be read by the previous lap: everything.
    assert!(matches!(
        pre_barrier(Barriers::Title, true, WorkStages::EMPTY),
        Some(Barrier::MemoryScoped { src_stage, .. }) if src_stage == vk::PipelineStageFlags2::ALL_COMMANDS
    ));
}
