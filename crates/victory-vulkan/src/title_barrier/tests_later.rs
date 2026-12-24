//! The rules over [`super::ledger`] one at a time: what a later barrier orders, barriers in a pass,
//! dropped dispatches, and what goes from list to list. `tests_live.rs` checks them over random streams.

use ash::vk::{AccessFlags2 as A, Handle as _, PipelineBindPoint as Point, PipelineStageFlags2 as S};

use super::hb::{ATTACHMENT, Item};
use super::hb_live::{Live, Rules, broken, record, record_lists};
use super::narrow::barrier_eq;
use super::tests_live::{SHADING, Title, UAV, barrier};
use crate::command::Barrier;

const ON: Rules = Rules::LEDGER;

fn uav(t: &mut Title) {
    t.barrier(SHADING, UAV, SHADING, UAV);
}

fn globals(live: &Live) -> Vec<Barrier> {
    live.calls.iter().flatten().filter(|b| matches!(b, Barrier::MemoryScoped { .. })).copied().collect()
}

fn same(got: &[Barrier], want: &[Barrier]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| barrier_eq(a, b))
}

fn title() -> Title {
    let mut t = Title::default();
    t.bind(Point::COMPUTE, 5);
    t.bind(Point::GRAPHICS, 8);
    t
}

#[test]
fn a_chain_of_dispatches_waits_for_compute_alone_until_graphics_comes() {
    let mut t = title();
    uav(&mut t);
    for _ in 0..3 {
        t.dispatch(&[0], &[0], false, None);
        uav(&mut t);
    }
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[0], &[], None, false);
    let cs = barrier(S::COMPUTE_SHADER, UAV, S::COMPUTE_SHADER, UAV);
    let got = globals(&record(&t.commands, Rules { later: true, ..ON }, usize::MAX));
    let first = barrier(SHADING, UAV, S::COMPUTE_SHADER, UAV);
    // The last one also hands the work from before the list to graphics, which the first left out.
    let last = barrier(SHADING, UAV, SHADING, UAV);
    assert!(same(&got, &[first, cs, cs, last]), "{got:#?}");
}

#[test]
fn a_barrier_that_gives_less_covers_nothing() {
    for (src, dst_access) in [(S::FRAGMENT_SHADER, UAV), (SHADING, A::SHADER_READ)] {
        let mut t = title();
        t.dispatch(&[], &[0], false, None);
        uav(&mut t);
        t.dispatch(&[0], &[1], false, None);
        t.barrier(src, UAV, SHADING, dst_access);
        t.begin(ATTACHMENT);
        t.draw(ATTACHMENT, &[], &[0], None, false);
        let live = record(&t.commands, Rules { later: true, ..ON }, usize::MAX);
        assert_eq!(broken(&t.commands, &t.accesses, &t.records, &live), Vec::<String>::new());
        let Barrier::MemoryScoped { dst_stage, .. } = globals(&live)[0] else { unreachable!() };
        assert!(dst_stage.contains(S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER), "{dst_stage:?}");
    }
}

fn begins(live: &Live) -> usize {
    live.calls.iter().flatten().filter(|b| matches!(b, Barrier::Image { .. })).count()
}

#[test]
fn a_barrier_that_adds_nothing_does_not_part_two_draws() {
    let mut t = title();
    t.dispatch(&[], &[0], false, None);
    let made = barrier(S::COMPUTE_SHADER, UAV, S::FRAGMENT_SHADER, A::SHADER_READ);
    t.push(crate::stream::Command::Barrier(vec![made]));
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[0], &[], None, false);
    t.push(crate::stream::Command::Barrier(vec![made]));
    t.draw(ATTACHMENT, &[0], &[], None, false);
    let of = |in_pass| begins(&record(&t.commands, Rules { later: true, in_pass, ..ON }, usize::MAX));
    assert_eq!((of(false), of(true)), (3, 2), "open, (reopen,) close");
}

#[test]
fn a_dropped_dispatch_parts_neither_a_pass_nor_barriers() {
    let mut t = title();
    t.dispatch(&[], &[0], false, None);
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[], &[], None, false);
    t.bind(Point::COMPUTE, 0);
    t.dispatch(&[], &[1], false, None);
    t.draw(ATTACHMENT, &[], &[], None, false);
    t.push(crate::stream::Command::EndRendering);
    uav(&mut t);
    t.dispatch(&[], &[1], false, None);
    t.barrier(SHADING, UAV, SHADING | S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ);
    t.bind(Point::COMPUTE, 5);
    t.dispatch(&[0], &[1], false, None);
    let of = |null| record(&t.commands, Rules { null, ..ON }, usize::MAX);
    let (before, after) = (of(false), of(true));
    assert_eq!((begins(&before), begins(&after)), (4, 2));
    assert!(after.calls.len() + 2 <= before.calls.len(), "{:#?} -> {:#?}", before.calls, after.calls);
}

/// Indirect dispatches on both sides of a dropped draw or dispatch take one batch.
#[test]
fn a_clamp_batch_goes_on_over_dropped_work() {
    let mut t = title();
    t.dispatch(&[0], &[1], false, Some(2));
    t.bind(Point::GRAPHICS, 0);
    t.draw(ATTACHMENT, &[], &[], None, true);
    t.dispatch(&[0], &[1], false, Some(2));
    let of = |null| record(&t.commands, Rules { null, ..ON }, usize::MAX).batches;
    assert_eq!((of(false), of(true)), (2, 1));
}

#[test]
fn the_barrier_at_the_head_of_a_list_repeats_nothing_of_the_list_before() {
    let mut a = title();
    a.dispatch(&[], &[0], false, None);
    uav(&mut a);
    let mut b = title();
    uav(&mut b);
    b.dispatch(&[0], &[], false, None);
    let of = |entry| {
        let live = record_lists(&[&a.commands, &b.commands], Rules { entry, ..ON }, usize::MAX);
        live.issued.items.iter().filter(|i| matches!(i, Item::Batch(_))).count()
    };
    assert_eq!((of(false), of(true)), (2, 1));
}

/// A batch cut in two would let its second half take on from what only its first half gives.
#[test]
fn the_steps_kept_from_list_to_list_never_start_inside_a_batch() {
    use super::entry::{Step, Tail};
    use crate::stream::Command;
    let of = |n: u32| barrier(S::from_raw(1 << (n % 12)), UAV, SHADING, UAV);
    let work = Command::Dispatch { x: 1, y: 1, z: 1 };
    for before in 0..12 {
        let mut tail = Tail::default();
        tail.note(&work);
        tail.note(&Command::Barrier((0..before).map(of).collect()));
        assert_eq!(tail.list().is_some(), (1..9).contains(&before), "{before}");
        tail.note(&work);
        tail.note(&Command::Barrier(vec![of(3), of(4)]));
        let steps = tail.list().expect("a whole batch");
        let batch = steps.iter().take_while(|s| matches!(s, Step::Barrier(_))).count();
        assert!(batch == 0 || steps[batch..].len() == 3, "{before}: {steps:?}");
        assert!(steps.len() <= 8, "{before}: {steps:?}");
    }
}

/// The batch of a run of draws can stand in front of the binds before the first of them.
#[test]
fn a_clamp_batch_in_front_of_a_bind_reads_behind_the_barrier() {
    let mut t = title();
    t.dispatch(&[], &[2], true, None);
    t.begin(ATTACHMENT);
    t.push(crate::stream::Command::Barrier(vec![Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
    }]));
    t.bind(Point::COMPUTE, 7);
    t.draw(ATTACHMENT, &[], &[], None, false);
    t.draw(ATTACHMENT, &[], &[], Some(2), false);
    t.push(crate::stream::Command::Barrier(vec![Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
    }]));
    let live = record(&t.commands, Rules::NEW, usize::MAX);
    assert_eq!(live.batches, 1);
    assert_eq!(broken(&t.commands, &t.accesses, &t.records, &live), Vec::<String>::new());
}

/// A clamp batch standing in front of a pure state command (e.g. `BindPipeline`) flushes pending
/// barriers before running, so it must part the barriers on either side in `Later::plan`.
#[test]
fn a_clamp_batch_on_a_state_command_parts_barriers() {
    use super::later::{Later, Lowering};
    use crate::stream::Command;
    let b0 = barrier(SHADING, UAV, SHADING, UAV);
    let b1 = barrier(S::COMPUTE_SHADER, UAV, SHADING, UAV);
    let commands = [
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![b0]),
        Command::BindPipeline {
            point: Point::COMPUTE,
            pipeline: ash::vk::Pipeline::from_raw(5),
            layout: ash::vk::PipelineLayout::from_raw(1),
        },
        Command::Barrier(vec![b1]),
        Command::Dispatch { x: 1, y: 1, z: 1 },
    ];
    let mut lowering = Lowering::default();
    let later = Later::plan_with(&commands, &mut lowering, |_, _| true, |i| i == 2, true)
        .expect("barriers planned");
    // The batch at index 2 is CS work and parts barriers: b0 must not be trimmed using b1
    // for CS (it must still wait for CS before the clamp batch).
    let cov = later.of(1);
    assert_eq!(cov.len(), 1);
    assert_eq!(cov[0] & super::columns::CS, 0, "b0 must not defer CS past clamp batch: {cov:#x?}");
}

/// When `VICTORY_BARRIER_NULL_WORK=0`, a null-bound dispatch is NOT skipped before flush/reopen
/// in `stream.rs`, so `Later::plan_with(..., false)` and `Tail::note_with(..., false)` must both
/// treat it as parting barriers rather than erasing it.
#[test]
fn through_null_false_keeps_null_dispatch_as_barrier_part() {
    use super::entry::{Step, Tail};
    use super::later::{Later, Lowering};
    use crate::stream::Command;
    let b = barrier(SHADING, UAV, SHADING, UAV);
    let null_bind = Command::BindPipeline {
        point: Point::COMPUTE,
        pipeline: ash::vk::Pipeline::null(),
        layout: ash::vk::PipelineLayout::from_raw(1),
    };
    let disp = Command::Dispatch { x: 1, y: 1, z: 1 };
    let commands = [
        null_bind.clone(),
        Command::Barrier(vec![b]),
        disp.clone(),
        Command::Barrier(vec![b]),
    ];
    let mut lowering = Lowering::default();
    // With through_null=true, the null dispatch is completely skipped (no CS work added, no part).
    let on = Later::plan_with(&commands, &mut lowering, |_, _| true, |_| false, true).unwrap();
    // With through_null=false, the null dispatch still flushes pending barriers (parts=true),
    // though it produces no GPU work.
    let off = Later::plan_with(&commands, &mut lowering, |_, _| true, |_| false, false).unwrap();
    assert_eq!(on.of(1).len(), 1);
    assert_eq!(off.of(1).len(), 1);
    // In `Tail::note_with(..., false)`, loose non-parting work before a null-bound dispatch is
    // flushed into a `Work` step because the dispatch flushes pending barriers.
    let clear = Command::ClearTarget {
        image: ash::vk::Image::from_raw(9),
        format: ash::vk::Format::R8G8B8A8_UNORM,
        value: crate::stream::ClearValue::Color([0.0; 4]),
        area: None,
    };
    let mut tail_off = Tail::default();
    tail_off.note_with(&null_bind, false);
    tail_off.note_with(&Command::Barrier(vec![b]), false);
    tail_off.note_with(&clear, false);
    tail_off.note_with(&disp, false);
    tail_off.note_with(&Command::Barrier(vec![b]), false);
    let steps = tail_off.list().unwrap();
    assert!(steps.iter().any(|s| matches!(s, Step::Work(_))), "expected loose clear flushed: {steps:?}");
}


/// A list of the usual size is planned without the heap; a spike of over a thousand barriers in one
/// (w245: 1,072 in a submit) spills and is planned the same way, chain by chain.
#[test]
fn a_plan_stays_off_the_heap_and_a_spike_is_planned_the_same() {
    use super::later::Later;
    use crate::stream::Command;
    let chain = |dispatches: usize| {
        let mut t = title();
        for _ in 0..dispatches {
            t.dispatch(&[0], &[0], false, None);
            uav(&mut t);
        }
        t.begin(ATTACHMENT);
        t.draw(ATTACHMENT, &[0], &[], None, false);
        let later = Later::plan(&t.commands, &mut Default::default(), |_, _| true, |_| false).unwrap();
        let cols: Vec<Vec<u16>> = (0..t.commands.len())
            .filter(|&i| matches!(t.commands[i], Command::Barrier(_)))
            .map(|i| later.of(i).to_vec())
            .collect();
        // The happens-before check is quadratic: the short chain is enough for it.
        if dispatches <= 8 {
            let live = record(&t.commands, Rules { later: true, ..ON }, usize::MAX);
            assert_eq!(broken(&t.commands, &t.accesses, &t.records, &live), Vec::<String>::new());
        }
        (later.on_heap(), cols)
    };
    let (heap, few) = chain(8);
    assert!(!heap);
    let (heap, many) = chain(1072);
    assert!(heap);
    // Every barrier but the last leaves the same columns to the one behind it.
    assert_eq!((few.len(), many.len()), (8, 1072));
    assert!(few[0][0] != 0 && few.last().unwrap()[0] == 0);
    assert!(many[..1071].iter().all(|c| *c == few[0]) && many[1071] == few[7]);
}

#[test]
fn all_graphics_is_exact_and_no_longer_blocks_later_or_ledger() {
    use super::columns::{GFX_EXT_BITS, lower_with};
    use super::later::Later;
    use super::ledger::{Ledger, Verdict};

    let gfx_cs = S::ALL_GRAPHICS | S::COMPUTE_SHADER;
    let dep_on = lower_with(gfx_cs, gfx_cs, UAV, UAV, true).unwrap();
    let dep_off = lower_with(gfx_cs, gfx_cs, UAV, UAV, false).unwrap();
    assert!(dep_on.exact && dep_on.fuzzy == 0, "{dep_on:?}");
    assert!(!dep_off.exact && dep_off.fuzzy != 0, "{dep_off:?}");

    // Bare CONDITIONAL_RENDERING_EXT and partial RT/AS stages stay inexact.
    assert!(!lower_with(S::CONDITIONAL_RENDERING_EXT, S::COMPUTE_SHADER, A::MEMORY_WRITE, UAV, true).unwrap().exact);
    assert!(!lower_with(S::RAY_TRACING_SHADER_KHR, S::COMPUTE_SHADER, A::MEMORY_WRITE, UAV, true).unwrap().exact);
    assert!(!lower_with(GFX_EXT_BITS & !S::TRANSFORM_FEEDBACK_EXT, S::COMPUTE_SHADER, A::MEMORY_WRITE, UAV, true).unwrap().exact);

    // ALL_GRAPHICS barriers are trimmed by `later` and do not clear `live` for earlier barriers.
    let mut t = title();
    t.dispatch(&[], &[0], false, None);
    t.barrier(gfx_cs, UAV, gfx_cs, UAV);
    t.dispatch(&[0], &[1], false, None);
    t.barrier(S::ALL_GRAPHICS | S::COMPUTE_SHADER, UAV, S::ALL_GRAPHICS | S::COMPUTE_SHADER, UAV);
    t.begin(ATTACHMENT);
    t.draw(ATTACHMENT, &[1], &[], None, false);
    let live = record(&t.commands, Rules { later: true, ..ON }, usize::MAX);
    assert_eq!(broken(&t.commands, &t.accesses, &t.records, &live), Vec::<String>::new());
    let g = globals(&live);
    assert_eq!(g.len(), 2, "{g:#?}");
    let Barrier::MemoryScoped { dst_stage: first_dst, .. } = g[0] else { unreachable!() };
    assert_eq!(first_dst, S::COMPUTE_SHADER, "first ALL_GRAPHICS barrier trimmed to COMPUTE_SHADER");

    // `ledger` drops a duplicate ALL_GRAPHICS barrier instead of unconditionally keeping it.
    let b = barrier(S::ALL_GRAPHICS, UAV, S::ALL_GRAPHICS, UAV);
    let mut l = Ledger::new(true);
    l.issued(&b);
    l.flush();
    assert!(matches!(l.judge(&b, 0), Verdict::Drop));

    // A stray EndConditional disables Later::plan conservatively.
    let mut cond_cmds = t.commands.clone();
    cond_cmds.push(crate::stream::Command::EndConditional);
    assert!(Later::plan(&cond_cmds, &mut Default::default(), |_, _| true, |_| false).is_none());
}
