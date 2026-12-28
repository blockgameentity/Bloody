//! The switch changes no call, no clamp answer and no ledger state.

use ash::vk;

use super::with;
use crate::command::{Ring, shapes};
use crate::device::mock;
use crate::indirect_clamp::{self, gpu::Replay};
use crate::stream::{Command, Stream};
use crate::target_layout::{self, commit_layouts, with_local_layouts};
use crate::title_barrier::ledger::Ledger;
use crate::title_barrier::tests_live::{Rng, random};

const LISTS: usize = 5;

fn submission(rng: &mut Rng) -> Vec<Stream> {
    let lists = 1 + rng.below(LISTS as u64);
    (0..lists)
        .map(|_| {
            let parts = if rng.below(3) == 0 { 8 } else { 1 };
            Stream::from_commands((0..parts).flat_map(|_| random(rng, lists).commands).collect())
        })
        .collect()
}

/// Every call of `streams` as one submission, planned and recorded with the switch at `on`.
fn calls(ring: &mut Ring, streams: &[Stream], on: bool) -> Vec<Vec<String>> {
    with(on, || {
        target_layout::reset();
        let mut ends = Vec::new();
        for (i, seed) in Stream::plan_layouts(streams).into_iter().enumerate() {
            let mut seed = [Some(seed)];
            let end = parking_lot::Mutex::new(None);
            ring.record_in_place_at(i, &mut seed, &[streams[i].len()], &|_, seed, c| {
                let (done, map) = with_local_layouts(seed.take().unwrap(), || streams[i].record_with(c, None));
                *end.lock() = Some(map);
                done
            })
            .unwrap();
            ends.push(end.into_inner().unwrap());
        }
        commit_layouts(&ends);
        (0..streams.len()).map(|i| mock::recorded(ring.raw(i))).collect()
    })
}

#[test]
fn random_submissions_are_recorded_call_for_call_the_same() {
    let _layout = crate::command::attach_general::test_guard();
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    let mut rng = Rng(0x1ea2_0001);
    let mut made = 0;
    for run in 0..400 {
        let streams = submission(&mut rng);
        let (want, got) = (calls(&mut ring, &streams, false), calls(&mut ring, &streams, true));
        for (i, (want, got)) in want.iter().zip(&got).enumerate() {
            assert_eq!(want, got, "run {run} list {i}");
        }
        made += want.iter().map(Vec::len).sum::<usize>();
    }
    assert!(made > 20_000, "the logs hold {made} calls");
}

#[test]
fn the_shapes_of_a_load_are_recorded_call_for_call_the_same() {
    let _layout = crate::command::attach_general::test_guard();
    let mut ring = Ring::new(mock::device(), 1).unwrap();
    for shape in shapes::shapes() {
        let streams = [Stream::from_commands((shape.make)())];
        let (want, got) = (calls(&mut ring, &streams, false), calls(&mut ring, &streams, true));
        assert_eq!(want, got, "{}", shape.name);
        assert!(want[0].len() > 2, "{}: {:?}", shape.name, want[0]);
    }
}

#[test]
fn the_flat_index_answers_as_the_maps_do() {
    let mut rng = Rng(0x1ea2_0002);
    let (mut starts, mut redirects) = (0, 0);
    for _ in 0..1500 {
        let commands: Vec<Command> = (0..1 + rng.below(4)).flat_map(|_| random(&mut rng, 1).commands).collect();
        let old = with(false, || indirect_clamp::plan_with(&commands, indirect_clamp::barriers()));
        let new = with(true, || indirect_clamp::plan_with(&commands, indirect_clamp::barriers()));
        assert_eq!(old.batches, new.batches);
        for i in 0..commands.len() + 70 {
            let (a, b) = (old.batch_at(i).map(|b| b.0), new.batch_at(i).map(|b| b.0));
            assert_eq!(a, b, "command {i}");
            assert_eq!(old.redirect(i), new.redirect(i), "command {i}");
            starts += usize::from(a.is_some());
            redirects += usize::from(old.redirect(i).is_some());
        }
    }
    assert!(starts > 500 && redirects > 1000, "{starts} batches, {redirects} redirects");
}

#[test]
fn the_clamp_drains_alike_with_hints_read_in_place() {
    let mut rng = Rng(0x1ea2_0003);
    let mut drains = 0;
    for _ in 0..1500 {
        let commands: Vec<Command> = (0..1 + rng.below(4)).flat_map(|_| random(&mut rng, 1).commands).collect();
        let plan = indirect_clamp::plan_with(&commands, indirect_clamp::barriers());
        let run = |on: bool| {
            with(on, || {
                let mut replay = Replay::new(&plan);
                let mut out = Vec::new();
                for (i, c) in commands.iter().enumerate() {
                    replay.note_work_upto(&commands, i);
                    if let Command::Barrier(b) = c {
                        replay.note_recorded(b);
                    }
                    if replay.starts_batch(i) {
                        out.push(format!("{i} {:?}", replay.pretend(i, false)));
                        replay.keep_all(&plan);
                    }
                    out.push(format!("{i} {:?}", replay.kept(&plan)));
                }
                out
            })
        };
        let (want, got) = (run(false), run(true));
        assert_eq!(want, got);
        drains += want.iter().filter(|l| l.contains("Some(")).count();
    }
    assert!(drains > 500, "{drains}");
}

#[test]
fn both_ledgers_go_through_the_same_states() {
    let mut rng = Rng(0x1ea2_0004);
    let mut verdicts = [0usize; 3];
    for _ in 0..1500 {
        let commands: Vec<Command> = (0..1 + rng.below(4)).flat_map(|_| random(&mut rng, 1).commands).collect();
        let (mut old, mut new) = (with(false, || Ledger::new(true)), with(true, || Ledger::new(true)));
        assert_eq!(old.state(), new.state(), "the start");
        for c in &commands {
            if let Command::Barrier(list) = c {
                for b in list {
                    let covered = if rng.below(3) == 0 { rng.below(1 << 12) as u16 } else { 0 };
                    let (a, z) = (old.judge(b, covered), new.judge(b, covered));
                    assert_eq!(format!("{a:?}"), format!("{z:?}"), "{b:?}");
                    use crate::title_barrier::ledger::Verdict;
                    let hand = match a {
                        Verdict::Keep => (0, *b),
                        Verdict::Drop => (1, *b),
                        Verdict::Narrow(n) => (2, n),
                    };
                    verdicts[hand.0] += 1;
                    if hand.0 != 1 {
                        old.issued(&hand.1);
                        new.issued(&hand.1);
                    }
                }
            } else {
                old.command(c, false);
                new.command(c, false);
            }
            if rng.below(40) == 0 {
                old.opaque(vk::PipelineStageFlags2::ALL_TRANSFER);
                new.opaque(vk::PipelineStageFlags2::ALL_TRANSFER);
            }
            assert_eq!(old.state(), new.state(), "behind {}", crate::stream::name_of(c));
        }
    }
    assert!(verdicts.iter().all(|&n| n > 100), "{verdicts:?}");
}
