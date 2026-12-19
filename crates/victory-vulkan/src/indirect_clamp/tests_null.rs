//! `VICTORY_CLAMP_SKIP_NULL`: a command the recorder drops (its pipeline bind is null) gets no
//! clamp batch, and every other command's plan is what it was.

use ash::vk::{self, Handle as _};

use super::{Barriers, Kind, plan_with};
use crate::stream::Command;

fn buf(n: u64) -> vk::Buffer {
    vk::Buffer::from_raw(n)
}

fn bind(point: vk::PipelineBindPoint, raw: u64) -> Command {
    Command::BindPipeline {
        point,
        pipeline: vk::Pipeline::from_raw(raw),
        layout: vk::PipelineLayout::null(),
    }
}

fn cbind(raw: u64) -> Command {
    bind(vk::PipelineBindPoint::COMPUTE, raw)
}

fn gbind(raw: u64) -> Command {
    bind(vk::PipelineBindPoint::GRAPHICS, raw)
}

fn ind(o: u64) -> Command {
    Command::DispatchIndirect {
        buffer: buf(3),
        offset: o,
    }
}

fn mesh(o: u64) -> Command {
    Command::DrawMeshTasksIndirect {
        buffer: buf(5),
        offset: o,
        count: 1,
    }
}

#[test]
fn a_dispatch_after_a_null_bind_gets_no_batch_and_the_next_real_bind_gets_one() {
    let cmds = [cbind(0), ind(0), cbind(7), ind(12)];
    let p = plan_with(&cmds, Barriers::All);
    assert_eq!(p.skipped_null, 1);
    assert_eq!(p.batches.len(), 1);
    assert!(
        p.redirect(1).is_none(),
        "the dropped dispatch keeps its own record"
    );
    assert!(p.redirect(3).is_some());
    assert_eq!(p.batch_at(3).map(|(_, b)| b.kind), Some(Kind::Dispatch));
}

#[test]
fn a_list_that_has_bound_nothing_is_not_taken_for_null() {
    // The pipeline may be inherited from the list before: unchanged behaviour.
    let p = plan_with(&[ind(0), mesh(0)], Barriers::All);
    assert_eq!(p.skipped_null, 0);
    assert_eq!(p.batches.len(), 2);
}

#[test]
fn null_binds_are_per_bind_point() {
    // A null compute bind leaves graphics draws alone, and the other way round.
    let p = plan_with(&[gbind(0x51), cbind(0), mesh(0), ind(0)], Barriers::All);
    assert_eq!((p.skipped_null, p.batches.len()), (1, 1));
    assert!(
        p.redirect(2).is_some(),
        "the mesh draw still has its pipeline"
    );
    assert!(p.redirect(3).is_none());
    let q = plan_with(&[cbind(7), gbind(0), mesh(0), ind(0)], Barriers::All);
    assert_eq!((q.skipped_null, q.batches.len()), (1, 1));
    assert!(q.redirect(2).is_none());
    assert!(q.redirect(3).is_some());
}

#[test]
fn dropped_draws_leave_no_batch_and_no_consumer() {
    let cmds = [
        gbind(0),
        mesh(0),
        Command::DrawIndirect {
            buffer: buf(9),
            offset: 0,
            count: 1,
        },
        gbind(0x52),
        mesh(64),
    ];
    let p = plan_with(&cmds, Barriers::All);
    assert_eq!(p.skipped_null, 2);
    assert_eq!(p.batches.len(), 1);
    let (_, b) = p.batch_at(4).expect("the real draw has its batch");
    assert_eq!((b.kind, b.consumers.clone()), (Kind::Mesh, vec![0x52]));
    assert!(p.redirect(1).is_none() && p.redirect(2).is_none());
}

#[test]
fn a_dropped_dispatch_does_not_end_a_title_span() {
    let cmds = [cbind(9), ind(0), cbind(0), ind(12), cbind(9), ind(24)];
    let p = plan_with(&cmds, Barriers::Title);
    assert_eq!(p.skipped_null, 1);
    assert_eq!(
        p.batches.len(),
        1,
        "the two real dispatches still share a batch"
    );
    assert_eq!(
        p.redirect(1).map(|r| r.batch),
        p.redirect(5).map(|r| r.batch)
    );
    assert!(p.redirect(3).is_none());
}

#[test]
fn nothing_but_dropped_commands_plans_nothing() {
    let p = plan_with(
        &[cbind(0), ind(0), ind(12), gbind(0), mesh(0), mesh(12)],
        Barriers::Precise,
    );
    assert!(p.is_empty());
    assert_eq!(p.skipped_null, 4);
}
