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
fn only_a_barrier_a_compute_storage_read_waits_on_covers_the_clamp() {
    use super::covers_clamp_read;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let scoped = |dst_stage, dst_access| Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage,
        src_access: A::SHADER_WRITE,
        dst_access,
    };
    let generic = Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
    };
    assert!(covers_clamp_read(&generic));
    assert!(covers_clamp_read(&scoped(S::COMPUTE_SHADER | S::DRAW_INDIRECT, A::SHADER_READ)));
    assert!(covers_clamp_read(&scoped(S::ALL_COMMANDS, A::MEMORY_READ)));
    // A title barrier before an `ExecuteIndirect` names only the indirect stage (found on a real
    // capture, `capture_title_barrier_covers_clamp_read`): the clamp's compute read is not covered.
    assert!(!covers_clamp_read(&scoped(S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ)));
    assert!(!covers_clamp_read(&scoped(S::COMPUTE_SHADER, A::INDIRECT_COMMAND_READ)));
}

#[test]
fn an_uncovered_title_barrier_makes_the_batch_drain_everything() {
    // Title mode, nothing dirty, no wrap: no barrier when the title's barrier covers the read,
    // the full drain when it does not.
    assert!(pre_barrier(Barriers::Title, false, WorkStages::EMPTY, true).is_none());
    assert!(matches!(
        pre_barrier(Barriers::Title, false, WorkStages::EMPTY, false),
        Some(Barrier::MemoryScoped { src_stage, .. }) if src_stage == vk::PipelineStageFlags2::ALL_COMMANDS
    ));
}

#[test]
fn the_replay_tracks_which_title_barrier_covers() {
    use super::gpu::Replay;
    let plan = plan_with(&[], Barriers::Title);
    let mut r = Replay::new(&plan);
    let generic = Barrier::Memory { src_access: crate::command::ALL_WRITES, dst_access: crate::command::ALL_READS };
    let indirect_only = Barrier::MemoryScoped {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        dst_stage: vk::PipelineStageFlags2::DRAW_INDIRECT,
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_access: vk::AccessFlags2::INDIRECT_COMMAND_READ,
    };
    assert!(!r.covered());
    r.note_barriers(&[generic]);
    assert!(r.covered());
    r.note_barriers(&[indirect_only]);
    assert!(!r.covered(), "a later barrier that does not cover replaces the one before it");
}

#[test]
fn the_pre_barrier_is_what_the_mode_says() {
    // Default: everything, whatever was recorded.
    assert!(matches!(
        pre_barrier(Barriers::All, false, WorkStages::EMPTY, true),
        Some(Barrier::MemoryScoped { src_stage, .. }) if src_stage == vk::PipelineStageFlags2::ALL_COMMANDS
    ));
    // Title: the title's barrier was the previous command, so none.
    assert!(pre_barrier(Barriers::Title, false, WorkStages::EMPTY, true).is_none());
    // Title: only the work since that barrier, in its own stages.
    let Some(Barrier::MemoryScoped { src_stage, dst_stage, .. }) =
        pre_barrier(Barriers::Title, false, WorkStages::COMPUTE, true)
    else {
        panic!("compute work since the last barrier is waited for");
    };
    assert_eq!(src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
    assert_eq!(dst_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
    // Title: a ring that wrapped may still be read by the previous lap: everything.
    assert!(matches!(
        pre_barrier(Barriers::Title, true, WorkStages::EMPTY, true),
        Some(Barrier::MemoryScoped { src_stage, .. }) if src_stage == vk::PipelineStageFlags2::ALL_COMMANDS
    ));
}

fn bind(n: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(n),
        layout: vk::PipelineLayout::null(),
    }
}

/// Pipelines 1 and 2 write, pipeline 9 only reads.
fn oracle(p: u64) -> bool {
    p != 9
}

#[test]
fn exact_ends_the_span_in_front_of_a_dispatch_after_a_writer() {
    use super::plan_oracle;
    let cmds = [bind(1), ind(0), bind(2), ind(12), bind(9), ind(24), ind(36)];
    assert_eq!(plan_oracle(&cmds, Barriers::Title, &oracle).batches.len(), 1);
    // Pipeline 1 ran before ind(12), pipeline 2 before ind(24); 9 only reads, so ind(36) stays.
    let p = plan_oracle(&cmds, Barriers::Exact, &oracle);
    assert_eq!(p.batches.len(), 3);
    assert_eq!(p.redirect(5).unwrap().batch, p.redirect(6).unwrap().batch, "a reader does not end it");
    assert_ne!(p.redirect(1).unwrap().batch, p.redirect(3).unwrap().batch);
    assert_ne!(p.redirect(3).unwrap().batch, p.redirect(5).unwrap().batch);
}

#[test]
fn exact_counts_direct_dispatches_and_keeps_read_only_spans_whole() {
    use super::plan_oracle;
    let readers = [bind(9), ind(0), direct(), ind(12), direct(), ind(24)];
    assert_eq!(plan_oracle(&readers, Barriers::Exact, &oracle).batches.len(), 1);
    let writer_between = [bind(9), ind(0), bind(1), direct(), bind(9), ind(12)];
    assert_eq!(plan_oracle(&writer_between, Barriers::Exact, &oracle).batches.len(), 2);
    // A writer before the span's first indirect dispatch is not in the span.
    let before = [bind(1), direct(), bind(9), ind(0), ind(12)];
    assert_eq!(plan_oracle(&before, Barriers::Exact, &oracle).batches.len(), 1);
}

#[test]
fn exact_forgets_a_writer_at_the_title_barrier() {
    use super::plan_oracle;
    let cmds = [bind(1), ind(0), title_barrier(), bind(9), ind(12), ind(24)];
    assert_eq!(plan_oracle(&cmds, Barriers::Exact, &oracle).batches.len(), 2);
}

fn hint(writes: Option<&[(u64, u64)]>, args: Option<(u64, u64)>) -> Command {
    use super::precise::{DispatchHint, WriteSet};
    Command::DispatchHint(DispatchHint {
        writes: writes.map_or(WriteSet::Unknown, |w| WriteSet::Known(w.into())),
        args,
        access: None, args_in_uav: true,
    })
}

/// The `CS_BatchCull*Meshlets*` -> `CS_BatchCullInitArgs` shape: the cull kernel writes the buffer
/// the next indirect dispatch's record lives in.
#[test]
fn precise_ends_the_span_only_for_a_writer_of_the_record() {
    use super::plan_oracle;
    let cull = [(0x10_0000, 0x1000)];
    let cmds = [
        bind(1), hint(Some(&cull), Some((0x20_0000, 12))), ind(0), // reads 0x200000, writes the cull buffer
        bind(2), hint(Some(&[(0x30_0000, 64)]), Some((0x20_000c, 12))), ind(12), // disjoint record: same batch
        bind(3), hint(Some(&[]), Some((0x10_0040, 12))), ind(24), // its record is in the cull buffer: new batch
        bind(9), hint(Some(&[]), Some((0x40_0000, 12))), ind(36), // reader of an unrelated record
    ];
    let p = plan_oracle(&cmds, Barriers::Precise, &oracle);
    assert_eq!(p.batches.len(), 2);
    assert_eq!(p.redirect(2).unwrap().batch, p.redirect(5).unwrap().batch);
    assert_ne!(p.redirect(5).unwrap().batch, p.redirect(8).unwrap().batch);
    assert_eq!(p.redirect(8).unwrap().batch, p.redirect(11).unwrap().batch);
    // `exact` splits at every writer; `title` never.
    assert_eq!(plan_oracle(&cmds, Barriers::Exact, &oracle).batches.len(), 4);
    assert_eq!(plan_oracle(&cmds, Barriers::Title, &oracle).batches.len(), 1);
}

#[test]
fn precise_without_a_hint_is_exact() {
    use super::plan_oracle;
    let cmds = [bind(1), ind(0), bind(2), ind(12), bind(9), ind(24), ind(36)];
    let e = plan_oracle(&cmds, Barriers::Exact, &oracle).batches.len();
    assert_eq!(plan_oracle(&cmds, Barriers::Precise, &oracle).batches.len(), e);
    // An unknown write set, or an unresolved record, is conservative too.
    let unknown = [bind(1), hint(None, Some((0x10, 12))), ind(0), bind(2), hint(Some(&[]), Some((0x9000, 12))), ind(12)];
    assert_eq!(plan_oracle(&unknown, Barriers::Precise, &oracle).batches.len(), 2);
    let no_args = [bind(1), hint(Some(&[(0x10, 4)]), None), ind(0), bind(2), hint(Some(&[]), None), ind(12)];
    assert_eq!(plan_oracle(&no_args, Barriers::Precise, &oracle).batches.len(), 2);
}

#[test]
fn precise_counts_direct_dispatches_and_forgets_at_a_barrier() {
    use super::{plan_joined, plan_oracle};
    let w = [(0x500, 16)];
    let cmds = [
        bind(9), hint(Some(&[]), Some((0x500, 12))), ind(0),
        bind(1), hint(Some(&w), None), direct(), // a direct writer inside the span
        bind(9), hint(Some(&[]), Some((0x508, 12))), ind(12), // reads what it wrote
        title_barrier(),
        bind(9), hint(Some(&[]), Some((0x500, 12))), ind(24), // new span, writer forgotten
    ];
    assert_eq!(plan_joined(&cmds, Barriers::Precise, &oracle, crate::indirect_clamp::Rules { join: false, through_null: true }).batches.len(), 3);
    // Joined, the span behind the writer goes on over the barrier: nothing in it writes 0x500.
    let p = plan_joined(&cmds, Barriers::Precise, &oracle, crate::indirect_clamp::Rules { join: true, through_null: true });
    assert_eq!((p.batches.len(), p.joined), (2, 1));
    assert_eq!(p.redirect(8).unwrap().batch, p.redirect(12).unwrap().batch);
    // A pipeline that cannot write is ignored whatever the hint says.
    let ro = [bind(9), hint(None, Some((0, 12))), ind(0), bind(9), hint(None, Some((0, 12))), ind(12)];
    assert_eq!(plan_oracle(&ro, Barriers::Precise, &oracle).batches.len(), 1);
}

/// A heap-indexed writer (`WriteSet::Heap`) splits only in front of a record some UAV may cover.
#[test]
fn precise_bounds_a_heap_writer_by_uav_memory() {
    use super::plan_oracle;
    use super::precise::{DispatchHint, WriteSet};
    let heap_writer = Command::DispatchHint(DispatchHint { writes: WriteSet::Heap(Vec::new().into()), args: None, access: None, args_in_uav: true });
    let reader = |at: u64, in_uav: bool| {
        Command::DispatchHint(DispatchHint { writes: WriteSet::Known(Vec::new().into()), args: Some((at, 12)), access: None, args_in_uav: in_uav })
    };
    let free = [bind(1), heap_writer.clone(), direct(), bind(2), reader(0x9000, false), ind(0), bind(3), reader(0x9010, false), ind(12)];
    assert_eq!(plan_oracle(&free, Barriers::Precise, &oracle).batches.len(), 1);
    let covered = [bind(1), heap_writer, direct(), bind(2), reader(0x9000, true), ind(0)];
    assert_eq!(plan_oracle(&covered, Barriers::Precise, &oracle).batches.len(), 1, "the covered record ends the span in front of it (the span before it holds no indirect dispatch)");
}

#[test]
fn precise_keeps_repeated_uavs_together_until_a_real_dependency() {
    let writes = [(0x1000, 64), (0x2000, 64), (0x3000, 64), (0x4000, 64)];
    let mut cmds = vec![bind(1)];
    for i in 0..94 {
        cmds.push(hint(Some(&writes), Some((0x8000 + i * 12, 12))));
        cmds.push(ind(i * 12));
    }
    let last = cmds.len() - 1;
    cmds.push(hint(Some(&writes), Some((0x4020, 12))));
    cmds.push(ind(0x2000));
    let plan = super::plan_oracle(&cmds, Barriers::Precise, &oracle);
    assert_eq!(plan.batches.len(), 2);
    assert_eq!(plan.redirect(2).unwrap().batch, plan.redirect(last).unwrap().batch);
    assert_ne!(plan.redirect(last).unwrap().batch, plan.redirect(last + 2).unwrap().batch);
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn has_arg_dep(
    may_write: bool,
    writer: Option<&super::precise::DispatchHint>,
    reader: Option<&super::precise::DispatchHint>,
) -> bool {
    if !may_write {
        return false;
    }
    let reader_args = reader.and_then(|h| h.args);
    let reader_in_uav = reader.is_none_or(|h| h.args_in_uav);
    let overlap = |a: (u64, u64), b: (u64, u64)| {
        a.1 != 0 && b.1 != 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
    };
    match writer.map(|h| &h.writes) {
        Some(super::precise::WriteSet::Known(ranges)) => match reader_args {
            Some(args) => ranges.iter().any(|&r| overlap(r, args)),
            None => ranges.iter().any(|r| r.1 != 0),
        },
        Some(super::precise::WriteSet::Heap(ranges)) => {
            reader_args.is_none() || reader_in_uav || ranges.iter().any(|&r| overlap(r, reader_args.unwrap()))
        }
        _ => true,
    }
}

fn ends_span(cmd: &Command, join: bool) -> bool {
    matches!(cmd, Command::CopyBuffer { .. }) || !join && matches!(cmd, Command::Barrier(_) | Command::EndRendering)
}

fn ref_precise_batches(cmds: &[Command], join: bool) -> Vec<(usize, Vec<usize>)> {
    use super::precise::DispatchHint;
    let mut batches = Vec::new();
    let (mut cur_items, mut span_writers) = (Vec::<usize>::new(), Vec::<(bool, Option<DispatchHint>)>::new());
    let (mut compute, mut pending_hint) = (0u64, None::<DispatchHint>);
    for (idx, cmd) in cmds.iter().enumerate() {
        if let Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } = cmd {
            compute = pipeline.as_raw();
        }
        if !cur_items.is_empty() && ends_span(cmd, join) {
            batches.push((cur_items[0], std::mem::take(&mut cur_items)));
            span_writers.clear();
        }
        match cmd {
            Command::DispatchHint(h) => pending_hint = Some(h.clone()),
            Command::Dispatch { .. } => {
                let h = pending_hint.take();
                if !cur_items.is_empty() {
                    span_writers.push((oracle(compute), h));
                }
            }
            Command::DispatchIndirect { .. } => {
                let h = pending_hint.take();
                if !cur_items.is_empty() && span_writers.iter().any(|(mw, w)| has_arg_dep(*mw, w.as_ref(), h.as_ref())) {
                    batches.push((cur_items[0], std::mem::take(&mut cur_items)));
                    span_writers.clear();
                }
                span_writers.push((oracle(compute), h));
                cur_items.push(idx);
            }
            _ => {}
        }
    }
    if !cur_items.is_empty() {
        batches.push((cur_items[0], cur_items));
    }
    batches
}

fn assert_precise_differential(cmds: &[Command]) {
    assert_differential(cmds, false);
    assert_differential(cmds, true);
}

fn assert_differential(cmds: &[Command], join: bool) {
    use super::{plan_joined, plan_oracle};
    let precise = plan_joined(cmds, Barriers::Precise, &oracle, crate::indirect_clamp::Rules { join: join, through_null: true });
    let precise_again = plan_joined(cmds, Barriers::Precise, &oracle, crate::indirect_clamp::Rules { join: join, through_null: true });
    assert_eq!(precise.batches, precise_again.batches, "planner must be deterministic");
    for i in 0..cmds.len() {
        assert_eq!(precise.redirect(i), precise_again.redirect(i));
    }
    let expected = ref_precise_batches(cmds, join);
    assert_eq!(precise.batches.len(), expected.len());
    for (b_idx, (exp_start, exp_items)) in expected.iter().enumerate() {
        assert_eq!(precise.batches[b_idx].start, *exp_start);
        for &item_idx in exp_items {
            assert_eq!(precise.redirect(item_idx).unwrap().batch, b_idx);
        }
    }
    let (mut pipe_at, mut hint_at) = (vec![0u64; cmds.len()], vec![None; cmds.len()]);
    let (mut cur_pipe, mut cur_hint) = (0u64, None);
    for (i, cmd) in cmds.iter().enumerate() {
        match cmd {
            Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } => cur_pipe = pipeline.as_raw(),
            Command::DispatchHint(h) => cur_hint = Some(h),
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                pipe_at[i] = cur_pipe;
                hint_at[i] = cur_hint.take();
            }
            _ => {}
        }
    }
    for (j, cmd) in cmds.iter().enumerate() {
        if let Command::DispatchIndirect { buffer, offset } = *cmd {
            let r = precise.redirect(j).expect("every indirect dispatch is redirected");
            assert!(r.count_dst.is_none());
            let b = &precise.batches[r.batch];
            assert!(b.kind == Kind::Dispatch && b.start <= j);
            for i in b.start..j {
                assert!(!ends_span(&cmds[i], join));
                if matches!(cmds[i], Command::Dispatch { .. } | Command::DispatchIndirect { .. }) {
                    assert!(!has_arg_dep(oracle(pipe_at[i]), hint_at[i], hint_at[j]), "batch {} crossed real dependency {i}->{j}", r.batch);
                }
            }
            assert!(b.groups.iter().any(|g| {
                g.src == buffer
                    && offset >= g.src_offset
                    && offset + 12 <= g.src_offset + u64::from(g.records) * 12
                    && (offset - g.src_offset) % 12 == 0
                    && r.dst == g.dst + (offset - g.src_offset)
            }));
        }
    }
    for b in &precise.batches {
        let mut prev_end = 0u64;
        for g in &b.groups {
            assert!(g.dst % 16 == 0 && g.dst >= prev_end);
            prev_end = g.dst + u64::from(g.records) * 12;
            assert!(prev_end <= b.bytes);
        }
    }
    let title = plan_oracle(cmds, Barriers::Title, &oracle);
    let exact = plan_oracle(cmds, Barriers::Exact, &oracle);
    let all = plan_oracle(cmds, Barriers::All, &oracle);
    assert!((join || title.batches.len() <= precise.batches.len()) && exact.batches.len() <= all.batches.len());
    if !super::writes::same_pipeline_ok() {
        assert!(precise.batches.len() <= exact.batches.len());
    }
}

#[test]
fn precise_differential_planner_handles_repeated_writes_directs_and_overlapping_records() {
    use super::precise::{DispatchHint, WriteSet};
    let records: [(u64, u64); 11] = [
        (3, 0), (3, 0), (3, 4), (3, 8), (3, 12), (3, 16), (3, 24), (3, 48), (4, 0), (4, 4), (4, 12),
    ];
    let rec_addr = |b: u64, off: u64| if b == 3 { 0x20_0000 + off } else { 0x30_0000 + off };
    let disjoint = [(0x40_0000, 64), (0x40_1000, 64), (0x40_2000, 64), (0x40_3000, 64), (0x20_0000, 0)];
    let overlap_pool = [
        (0x20_0000, 12), (0x20_0004, 12), (0x20_000c, 12), (0x20_0010, 8),
        (0x20_0018, 12), (0x20_0030, 12), (0x30_0000, 12), (0x30_0004, 8), (0x30_000c, 12),
    ];

    // 150 alternating writers with >96 repeated write entries, direct dispatches, and overlapping records.
    let mut repeated = Vec::new();
    for step in 0..150usize {
        repeated.push(bind(if step % 2 == 0 { 1 } else { 2 }));
        let (b, off) = records[step % records.len()];
        let args = (step % 5 != 0).then(|| (rec_addr(b, off), 12));
        repeated.push(Command::DispatchHint(DispatchHint { writes: WriteSet::Known(disjoint.as_slice().into()), args, access: None, args_in_uav: true }));
        repeated.push(if step % 5 == 0 { direct() } else { Command::DispatchIndirect { buffer: buf(b), offset: off } });
    }
    assert_precise_differential(&repeated);
    assert_eq!(super::plan_oracle(&repeated, Barriers::Precise, &oracle).batches.len(), 1);
    assert_eq!(super::plan_oracle(&repeated, Barriers::Exact, &oracle).batches.len(), 120);

    // Deterministic randomized differential suite across repeated writes, directs, heaps, barriers, and overlaps.
    for seed in 1u64..=16 {
        let mut rng = seed.wrapping_mul(0x1234_5678_9abc_def1);
        let mut cmds = Vec::new();
        for _ in 0..140 {
            let roll = next_u64(&mut rng) % 100;
            if roll < 8 {
                cmds.push(match roll % 3 {
                    0 => title_barrier(),
                    1 => Command::CopyBuffer { src: buf(1), src_offset: 0, dst: buf(3), dst_offset: 0, size: 12 },
                    _ => Command::EndRendering,
                });
                continue;
            }
            cmds.push(bind([1, 2, 9][(next_u64(&mut rng) % 3) as usize]));
            let is_direct = next_u64(&mut rng) % 10 < 3;
            let (b, off) = records[(next_u64(&mut rng) as usize) % records.len()];
            if next_u64(&mut rng) % 20 != 0 {
                let writes = match next_u64(&mut rng) % 20 {
                    0..=12 => WriteSet::Known(disjoint.as_slice().into()),
                    13..=16 => WriteSet::Known(vec![disjoint[0], overlap_pool[(next_u64(&mut rng) as usize) % overlap_pool.len()]].into()),
                    17..=18 => WriteSet::Heap(vec![disjoint[1]].into()),
                    _ => WriteSet::Unknown,
                };
                let args = (!is_direct && next_u64(&mut rng) % 16 != 0).then(|| (rec_addr(b, off), 12));
                cmds.push(Command::DispatchHint(DispatchHint { writes, args, access: None, args_in_uav: next_u64(&mut rng) % 4 == 0 }));
            }
            cmds.push(if is_direct { direct() } else { Command::DispatchIndirect { buffer: buf(b), offset: off } });
        }
        assert_precise_differential(&cmds);
    }
}

#[test]
fn the_default_mode_is_precise_and_all_restores_the_drain() {
    use super::parse_barriers;
    assert_eq!(parse_barriers(None), Barriers::Precise);
    assert_eq!(parse_barriers(Some("")), Barriers::Precise);
    assert_eq!(parse_barriers(Some(" precise ")), Barriers::Precise);
    assert_eq!(parse_barriers(Some("all")), Barriers::All);
    assert_eq!(parse_barriers(Some("0")), Barriers::All);
    assert_eq!(parse_barriers(Some("title")), Barriers::Title);
    assert_eq!(parse_barriers(Some("exact")), Barriers::Exact);
}

/// The particle chain of a street frame (`w47-diag` #1773..#1850, `2f302729` / `88fdebee` / `7428c920`):
/// two direct producers, then 74 indirect dispatches of one pipeline whose four UAVs are the same
/// ranges every time (sizes and addresses from the frame dump) and whose records sit in a buffer none of
/// them write. `all` makes 74 serial clamp batches, `precise` one.
#[test]
fn the_particle_chain_of_a_street_frame_is_one_batch_under_precise() {
    use super::plan_oracle;
    let uavs = [
        (0x73d6138000, 14_336),
        (0x73a99bc000, 614_400),
        (0x73a905c000, 4_915_200),
        (0x73a48eb300, 2_048),
    ];
    let records = [0x73aa548860u64, 0x73aa548ac0, 0x73aa549380, 0x73aa5493a0];
    let mut cmds = vec![bind(2), hint(Some(&[(0x73aa548000, 0x1000)]), None), direct(), hint(Some(&[(0x73aa548000, 0x1000)]), None), direct(), bind(1)];
    for i in 0..74u64 {
        cmds.push(hint(Some(&uavs), Some((records[(i % 4) as usize] + (i / 4) * 0x40, 12))));
        cmds.push(ind(i * 12));
    }
    // The producers write the buffer the records live in, but they run before the first indirect dispatch,
    // so they are not part of its span: all 74 dispatches share one batch.
    let p = plan_oracle(&cmds, Barriers::Precise, &oracle);
    let all = plan_oracle(&cmds, Barriers::All, &oracle);
    assert_eq!(all.batches.len(), 74);
    assert_eq!(p.batches.len(), 1, "74 one-wave dispatches that write 4 shared ranges and read records elsewhere");
}
