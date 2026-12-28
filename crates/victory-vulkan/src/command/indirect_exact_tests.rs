//! CPU tests for `VICTORY_INDIRECT_READ_EXACT`, indirect widening follow-up
//! counters, clamp/pass interactions, and split command buffer ordering.

use ash::vk::{self, AccessFlags2 as A, Handle as _, PipelineStageFlags2 as S};

use super::super::indirect_exact::{
    IndirectExactTracker, WidenedFollowups, count_widened_followups, indirect_read_exact_enabled,
    needs_indirect_widening, omissions_possible,
};
use super::{Barrier, enhanced_memory_barrier_full};
use crate::stream::{Command, Stream};
use crate::title_barrier::ledger::Ledger;

const SYNC_VERTEX: u32 = 0x8;
const SYNC_COMPUTE: u32 = 0x80;
const SYNC_COPY: u32 = 0x200;
const SYNC_EXECUTE_INDIRECT: u32 = 0x800;

const ACC_UAV: u32 = 0x10;
const ACC_SRV: u32 = 0x80;
const ACC_INDIRECT: u32 = 0x200;
const ACC_COPY_DEST: u32 = 0x400;
const ACC_COPY_SRC: u32 = 0x800;
const NO_ACCESS: u32 = 0x8000_0000;

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn dispatch_indirect() -> Command {
    Command::DispatchIndirect { buffer: vk::Buffer::from_raw(1), offset: 0 }
}

fn draw() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn draw_indirect() -> Command {
    Command::DrawIndirect { buffer: vk::Buffer::from_raw(2), offset: 0, count: 1 }
}

fn begin_conditional() -> Command {
    Command::BeginConditional { buffer: vk::Buffer::from_raw(3), offset: 0, inverted: false }
}

fn begin_target() -> Command {
    Command::BeginTarget {
        color: vec![(
            vk::Image::from_raw(10),
            vk::ImageView::from_raw(11),
            vk::Format::R8G8B8A8_UNORM,
        )],
        depth: None,
        extent: vk::Extent2D { width: 64, height: 64 },
        clear: [0.0; 4],
    }
}

fn scoped(b: Option<Barrier>) -> (S, S, A, A) {
    match b {
        Some(Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }) => {
            (src_stage, dst_stage, src_access, dst_access)
        }
        other => panic!("expected MemoryScoped, got {other:?}"),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Barrier(S, S, A, A),
    Work(&'static str),
    BeginPass,
    EndPass,
}

/// Hands `commands` to the [`IndirectExactTracker`] as `Stream::record_with` does and lists what is
/// recorded, with every title barrier kept as it comes back. The rules that drop barriers and the
/// pass that a clear reopens are in `title_barrier/tests_indirect.rs`.
fn replay_exact(
    commands: &[Command],
    exact: bool,
    clamped: impl Fn(usize) -> bool,
) -> Vec<Event> {
    let mut tracker = IndirectExactTracker::new(exact);
    let mut ledger = Ledger::new(false);
    let mut out = Vec::new();
    let mut pass_open = false;
    let mut reopen = false;
    let push = |out: &mut Vec<Event>, barriers: &[Barrier]| {
        out.extend(barriers.iter().map(|&b| {
            let (ss, ds, sa, da) = scoped(Some(b));
            Event::Barrier(ss, ds, sa, da)
        }));
    };
    for (idx, cmd) in commands.iter().enumerate() {
        let tag = match cmd {
            Command::Barrier(barriers) => {
                let titled = tracker.title(commands, idx, barriers, pass_open);
                tracker.note_emitted_barriers(&titled);
                if pass_open {
                    pass_open = false;
                    reopen = true;
                    out.push(Event::EndPass);
                }
                push(&mut out, &titled);
                continue;
            }
            Command::BeginTarget { .. } => {
                push(&mut out, tracker.before_pass(commands, idx, &[], false, &mut ledger).as_slice());
                pass_open = true;
                reopen = false;
                out.push(Event::BeginPass);
                continue;
            }
            Command::EndRendering => {
                if pass_open {
                    pass_open = false;
                    out.push(Event::EndPass);
                }
                reopen = false;
                continue;
            }
            Command::Dispatch { .. } => "dispatch",
            Command::DispatchIndirect { .. } if clamped(idx) => "dispatch_ind_clamped",
            Command::DispatchIndirect { .. } => "dispatch_ind",
            Command::Draw { .. } => "draw",
            Command::DrawIndirect { .. } => "draw_ind",
            Command::BeginConditional { .. } => "cond",
            _ => unreachable!("not used by these tests"),
        };
        let in_pass = !matches!(cmd, Command::Dispatch { .. } | Command::DispatchIndirect { .. });
        if in_pass && !pass_open && reopen {
            push(&mut out, tracker.before_pass(commands, idx, &[], clamped(idx), &mut ledger).as_slice());
            pass_open = true;
            reopen = false;
            out.push(Event::BeginPass);
        }
        if !pass_open {
            push(&mut out, tracker.before_work(cmd, clamped(idx), &mut ledger).as_slice());
        }
        out.push(Event::Work(tag));
    }
    if pass_open {
        out.push(Event::EndPass);
    }
    push(&mut out, tracker.at_end().as_slice());
    out
}

#[test]
fn enhanced_barrier_widens_only_when_exact_is_off_or_title_asked_0x200() {
    let no_bit = [[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]];
    let (b_off, w_off) = enhanced_memory_barrier_full(&no_bit, true, false, false);
    assert!(w_off);
    let (_, ds_off, _, da_off) = scoped(b_off);
    assert!(ds_off.contains(S::DRAW_INDIRECT));
    assert!(da_off.contains(A::INDIRECT_COMMAND_READ));

    let (b_on, w_on) = enhanced_memory_barrier_full(&no_bit, true, false, true);
    assert!(!w_on);
    let (ss_on, ds_on, sa_on, da_on) = scoped(b_on);
    assert!(!ds_on.contains(S::DRAW_INDIRECT));
    assert!(!da_on.contains(A::INDIRECT_COMMAND_READ));
    assert!(needs_indirect_widening(ss_on, ds_on, sa_on, da_on));

    // COMMON (0) without 0x200 is widened when off, omitted when exact.
    let common = [[SYNC_COMPUTE, SYNC_COMPUTE, 0, 0]];
    let (c_off, cw_off) = enhanced_memory_barrier_full(&common, true, false, false);
    assert!(cw_off);
    assert!(scoped(c_off).1.contains(S::DRAW_INDIRECT));
    let (c_on, cw_on) = enhanced_memory_barrier_full(&common, true, false, true);
    assert!(!cw_on);
    let (cs, cd, csa, cda) = scoped(c_on);
    assert!(!cd.contains(S::DRAW_INDIRECT));
    assert!(needs_indirect_widening(cs, cd, csa, cda));

    // Explicit 0x200 keeps DRAW_INDIRECT | INDIRECT_COMMAND_READ even in exact mode,
    // including half-open entries whose AccessAfter carries 0x200.
    for entry in [
        [SYNC_COMPUTE, SYNC_VERTEX, ACC_UAV, ACC_INDIRECT],
        [SYNC_COMPUTE, SYNC_EXECUTE_INDIRECT, ACC_UAV, ACC_INDIRECT | ACC_SRV],
        [0, SYNC_COMPUTE, NO_ACCESS, ACC_INDIRECT],
    ] {
        let batch = [[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV], entry];
        let (b, w) = enhanced_memory_barrier_full(&batch, true, true, true);
        assert!(!w, "{entry:x?}");
        let (_, ds, _, da) = scoped(b);
        assert!(ds.contains(S::DRAW_INDIRECT), "{entry:x?}");
        assert!(da.contains(A::INDIRECT_COMMAND_READ), "{entry:x?}");
    }
}

#[test]
fn uav_write_without_0x200_injects_barrier_before_dispatch_indirect() {
    let b1 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    let cmds = [dispatch(), Command::Barrier(vec![b1]), dispatch_indirect()];
    let events = replay_exact(&cmds, true, |_| false);
    assert_eq!(events.len(), 4);
    assert_eq!(events[0], Event::Work("dispatch"));
    match events[1] {
        Event::Barrier(_, ds, _, da) => {
            assert!(!ds.contains(S::DRAW_INDIRECT));
            assert!(!da.contains(A::INDIRECT_COMMAND_READ));
        }
        ref other => panic!("expected narrowed title barrier, got {other:?}"),
    }
    match events[2] {
        Event::Barrier(ss, ds, sa, da) => {
            assert!(ss.contains(S::COMPUTE_SHADER));
            assert!(ds.contains(S::DRAW_INDIRECT));
            assert!(sa.contains(A::SHADER_WRITE));
            assert!(da.contains(A::INDIRECT_COMMAND_READ));
        }
        ref other => panic!("expected injected indirect barrier, got {other:?}"),
    }
    assert_eq!(events[3], Event::Work("dispatch_ind"));
}

#[test]
fn title_0x200_barrier_clears_pending_without_extra_barrier() {
    let b1 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    let b2 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_EXECUTE_INDIRECT, ACC_UAV, ACC_INDIRECT]], true, false, true).0.unwrap();
    let cmds = [dispatch(), Command::Barrier(vec![b1]), Command::Barrier(vec![b2]), dispatch_indirect()];
    let events = replay_exact(&cmds, true, |_| false);
    assert_eq!(events.iter().filter(|e| matches!(e, Event::Barrier(..))).count(), 2);
}

#[test]
fn multiple_omitted_barriers_accumulate_src_stage_and_access() {
    let copy_b = enhanced_memory_barrier_full(&[[SYNC_COPY, SYNC_COPY, ACC_COPY_DEST, ACC_COPY_SRC]], true, false, true).0.unwrap();
    let uav_b = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    let cmds = [Command::Barrier(vec![copy_b]), dispatch(), Command::Barrier(vec![uav_b]), dispatch_indirect()];
    let events = replay_exact(&cmds, true, |_| false);
    match events[3] {
        Event::Barrier(ss, ds, sa, da) => {
            assert!(ss.contains(S::ALL_TRANSFER | S::COMPUTE_SHADER));
            assert!(sa.contains(A::TRANSFER_WRITE | A::SHADER_WRITE));
            assert_eq!(ds, S::DRAW_INDIRECT);
            assert_eq!(da, A::INDIRECT_COMMAND_READ);
        }
        ref other => panic!("expected accumulated injected barrier, got {other:?}"),
    }
}

#[test]
fn clamped_dispatch_skips_injection_but_unclamped_draw_still_gets_it() {
    let b1 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    let cmds = [dispatch(), Command::Barrier(vec![b1]), dispatch_indirect()];
    let clamped_only = replay_exact(&cmds, true, |i| i == 2);
    // Nothing in front of the clamped dispatch (the clamp's own barriers order its record and the ring
    // copy); the end of the stream still hands the write on, for the next command buffer.
    assert_eq!(clamped_only.len(), 4);
    assert!(matches!(clamped_only[1], Event::Barrier(_, ds, _, _) if !ds.contains(S::DRAW_INDIRECT)));
    assert_eq!(clamped_only[2], Event::Work("dispatch_ind_clamped"));
    assert!(matches!(clamped_only[3], Event::Barrier(_, S::DRAW_INDIRECT, _, A::INDIRECT_COMMAND_READ)));

    let mixed = [dispatch(), Command::Barrier(vec![b1]), dispatch_indirect(), begin_target(), draw_indirect(), Command::EndRendering];
    let events = replay_exact(&mixed, true, |i| i == 2);
    let begin_pos = events.iter().position(|e| *e == Event::BeginPass).unwrap();
    assert!(matches!(
        events[begin_pos - 1],
        Event::Barrier(ss, ds, sa, da)
            if ss.contains(S::COMPUTE_SHADER)
                && ds.contains(S::DRAW_INDIRECT)
                && sa.contains(A::SHADER_WRITE)
                && da.contains(A::INDIRECT_COMMAND_READ)
    ));
}

#[test]
fn pass_with_indirect_draw_or_conditional_flushes_before_begin_pass() {
    let b1 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    for consumer in [draw_indirect(), begin_conditional()] {
        let cmds = [dispatch(), Command::Barrier(vec![b1]), begin_target(), draw(), consumer, Command::EndRendering];
        let events = replay_exact(&cmds, true, |_| false);
        let begin_pos = events.iter().position(|e| *e == Event::BeginPass).unwrap();
        let end_pos = events.iter().position(|e| *e == Event::EndPass).unwrap();
        // Injected barrier MUST sit outside the open dynamic render pass.
        assert!(matches!(
            events[begin_pos - 1],
            Event::Barrier(_, ds, _, da) if ds == S::DRAW_INDIRECT && da == A::INDIRECT_COMMAND_READ
        ));
        assert!(!events[begin_pos + 1..end_pos].iter().any(|e| matches!(e, Event::Barrier(..))));
    }
}

#[test]
fn reopen_after_in_pass_barrier_protects_later_draw_indirect() {
    let b1 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    let cmds = [begin_target(), draw(), Command::Barrier(vec![b1]), draw(), draw_indirect(), Command::EndRendering];
    let events = replay_exact(&cmds, true, |_| false);
    let second_begin = events.iter().rposition(|e| *e == Event::BeginPass).unwrap();
    // The title's own barrier, widened again: nothing is added beside it.
    assert!(matches!(
        events[second_begin - 1],
        Event::Barrier(ss, ds, _, da)
            if ss.contains(S::COMPUTE_SHADER)
                && ds.contains(S::DRAW_INDIRECT)
                && da.contains(A::INDIRECT_COMMAND_READ)
    ));
    assert_eq!(events.iter().filter(|e| matches!(e, Event::Barrier(..))).count(), 1);
}

#[test]
fn split_command_buffers_flush_pending_at_end_of_first_stream() {
    let b1 = enhanced_memory_barrier_full(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true, false, true).0.unwrap();
    let cb1 = [dispatch(), Command::Barrier(vec![b1])];
    let cb2 = [dispatch_indirect()];
    let mut e1 = replay_exact(&cb1, true, |_| false);
    let e2 = replay_exact(&cb2, true, |_| false);
    assert!(matches!(
        e1.last(),
        Some(Event::Barrier(ss, ds, sa, da))
            if ss.contains(S::COMPUTE_SHADER)
                && *ds == S::DRAW_INDIRECT
                && sa.contains(A::SHADER_WRITE)
                && *da == A::INDIRECT_COMMAND_READ
    ));
    e1.extend(e2);
    assert_eq!(e1.last(), Some(&Event::Work("dispatch_ind")));
}

#[test]
fn followup_counter_checks_before_next_barrier_only() {
    let b = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::INDIRECT_COMMAND_READ,
    };
    let cmds = [
        Command::Barrier(vec![b]), // ordinal 0 (widened): followed by DispatchIndirect + clamp at 1
        dispatch_indirect(),
        Command::Barrier(vec![b]), // ordinal 1 (not widened): indirect after it must not count
        draw_indirect(),
        Command::Barrier(vec![b]), // ordinal 2 (widened): direct draw then barrier -> none
        draw(),
        Command::Barrier(vec![b]), // ordinal 3 (widened): clamp only at 7
        draw(),
        Command::Barrier(vec![b]), // ordinal 4 (widened): indirect draw before EOS
        draw_indirect(),
    ];
    let fu = count_widened_followups(&cmds, &[0, 2, 3, 4], |i| i == 1 || i == 7);
    assert_eq!(fu, WidenedFollowups { indirect: 2, clamp: 2, either: 3 });
}

#[test]
fn stream_coalescing_and_clear_maintain_widened_ordinals() {
    let widened = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::INDIRECT_COMMAND_READ,
    };
    let explicit = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    };
    let mut s = Stream::new();
    s.barrier_with_indirect_mark(vec![widened], true);
    s.barrier_with_indirect_mark(vec![widened], true);
    assert_eq!(s.widened_indirect_ordinals(), &[0]);
    // Coalescing with an explicit title 0x200 barrier clears the widened mark.
    s.barrier_with_indirect_mark(vec![explicit], false);
    assert!(s.widened_indirect_ordinals().is_empty());

    s.push(dispatch());
    s.barrier_with_indirect_mark(vec![widened], true);
    assert_eq!(s.widened_indirect_ordinals(), &[1]);
    s.clear();
    assert!(s.widened_indirect_ordinals().is_empty());
}

/// The in-run A/B: a list recorded by the title under one arm may be replayed under the other, and one list may hold
/// barriers of both.
#[test]
fn a_flip_between_the_titles_recording_and_ours_loses_no_barrier() {
    use victory_core::ab::live::{self, Live};
    let _guard = crate::command::attach_general::test_guard();
    struct ResetLive;
    impl Drop for ResetLive {
        fn drop(&mut self) {
            live::set(Live::IndirectReadExact, None);
            live::latch();
        }
    }
    let _reset = ResetLive;
    let uav = [[SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]];
    let of = |exact| enhanced_memory_barrier_full(&uav, true, false, exact).0.unwrap();
    let made = |on: u8| {
        live::set(Live::IndirectReadExact, Some(on));
        live::latch();
        indirect_read_exact_enabled()
    };
    assert!(made(1));
    let omitted = of(true);
    assert!(!made(0));
    // The arm is off again when the stream is recorded.
    assert!(omissions_possible());
    let reaches = |events: &[Event]| {
        let at = events.iter().position(|e| *e == Event::Work("dispatch_ind")).unwrap();
        events[..at].iter().any(|e| matches!(e, Event::Barrier(_, ds, _, da) if ds.contains(S::DRAW_INDIRECT) && da.contains(A::INDIRECT_COMMAND_READ)))
    };
    for barriers in [vec![omitted], vec![of(false)], vec![omitted, of(false)]] {
        let cmds = [dispatch(), Command::Barrier(barriers), dispatch_indirect()];
        assert!(reaches(&replay_exact(&cmds, omissions_possible(), |_| false)));
    }
    assert!(!reaches(&replay_exact(&[dispatch(), Command::Barrier(vec![omitted]), dispatch_indirect()], false, |_| false)), "why it watches");
    // Over barriers that were widened, watching changes nothing.
    let old = [
        dispatch(), Command::Barrier(vec![of(false)]), dispatch_indirect(), begin_target(), draw(),
        Command::Barrier(vec![of(false)]), draw_indirect(), Command::EndRendering, Command::Barrier(vec![of(false)]),
    ];
    assert_eq!(replay_exact(&old, true, |_| false), replay_exact(&old, false, |_| false));
}
