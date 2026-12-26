//! `WriteSet::Deep`: planned as `Known`, and the clamp passes it saves against `Heap` are counted.

use ash::vk;
use ash::vk::Handle as _;

use super::precise::{DispatchHint, Range, Record, WriteSet, Writers};
use super::{Barriers, Plan, Rules, plan_joined};
use crate::stream::Command;

const RECORDS: u64 = 0x73_aaa4_7200;

fn record(k: u64) -> Range {
    (RECORDS + k * 32, 12)
}

/// `n` indirect dispatches of one program that writes `set(k)`, their records side by side.
fn run(n: u64, in_uav: bool, set: impl Fn(u64) -> WriteSet) -> Vec<Command> {
    let mut commands = vec![Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(1),
        layout: vk::PipelineLayout::null(),
    }];
    for k in 0..n {
        commands.push(Command::DispatchHint(DispatchHint {
            writes: set(k),
            args: Some(record(k)),
            args_in_uav: in_uav,
            access: None,
        }));
        commands.push(Command::DispatchIndirect { buffer: vk::Buffer::from_raw(9), offset: k * 32 });
    }
    commands
}

fn plan(commands: &[Command]) -> Plan {
    plan_joined(commands, Barriers::Precise, &|_| true, Rules { join: false, through_null: false })
}

const ELSEWHERE: Range = (0x74_0000_0000, 0x1_0000);

#[test]
fn the_sprite_run_is_one_clamp_pass_and_the_saved_ones_are_counted() {
    let heap = plan(&run(52, true, |_| WriteSet::Heap([ELSEWHERE].into())));
    let deep = plan(&run(52, true, |_| WriteSet::Deep([ELSEWHERE].into())));
    let known = plan(&run(52, true, |_| WriteSet::Known([ELSEWHERE].into())));
    assert_eq!((heap.batches.len(), heap.deep_spared), (52, 0));
    assert_eq!((deep.batches.len(), deep.deep_spared), (1, 51));
    assert_eq!((known.batches.len(), known.deep_spared), (1, 0), "not the switch's doing");
}

#[test]
fn a_deep_writer_of_a_later_record_still_ends_the_span() {
    let set = |k| if k == 20 { WriteSet::Deep([ELSEWHERE, record(21)].into()) } else { WriteSet::Deep([ELSEWHERE].into()) };
    let p = plan(&run(52, true, set));
    assert_eq!((p.batches.len(), p.deep_spared), (2, 50));
}

#[test]
fn nothing_is_spared_where_a_heap_writer_would_not_have_conflicted_or_still_does() {
    let p = plan(&run(52, false, |_| WriteSet::Deep([ELSEWHERE].into())));
    assert_eq!((p.batches.len(), p.deep_spared), (1, 0), "no UAV names the records");
    let mixed = |k| if k == 0 { WriteSet::Heap([ELSEWHERE].into()) } else { WriteSet::Deep([ELSEWHERE].into()) };
    let p = plan(&run(3, true, mixed));
    assert_eq!((p.batches.len(), p.deep_spared), (2, 1), "the heap writer ends its span, the deep one does not");
}

#[test]
fn a_saved_pass_is_counted_once_a_writer() {
    let mut w = Writers::default();
    let hint = |writes| DispatchHint { writes, args: None, args_in_uav: true, access: None };
    let at = Record { at: record(0), in_uav: true };
    assert!(!w.spared(Some(&at)));
    w.note(true, Some(&hint(WriteSet::Deep([ELSEWHERE].into()))));
    assert!(!w.spared(None), "an unresolved record conflicts");
    assert!(!w.spared(Some(&Record { at: ELSEWHERE, in_uav: true })), "an overlap conflicts");
    assert!(w.spared(Some(&at)));
    assert!(!w.spared(Some(&at)));
}
