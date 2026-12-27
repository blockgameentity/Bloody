//! `split` covers every list once, and recording in place makes the same calls as the pool, list for list
//! (`device::mock` writes every `vkCmd*` call down).

use super::*;
use crate::command::Ring;
use crate::device::mock;
use crate::stream::Stream;
use crate::target_layout::{self, LayoutMap, commit_layouts, with_local_layouts};
use crate::title_barrier::tests_live::{Rng, random};

const LISTS: usize = 6;

#[test]
fn every_list_is_recorded_once_and_the_longest_by_the_caller() {
    let mut rng = Rng(0x5e11_0520);
    for _ in 0..2000 {
        let lengths: Vec<usize> = (0..1 + rng.below(9)).map(|_| rng.below(400) as usize).collect();
        let (mine, spawned) = split(&lengths);
        let longest = *lengths.iter().max().unwrap();
        assert_eq!(lengths[mine[0]], longest);
        let mut all: Vec<usize> = mine.iter().copied().chain(spawned.iter().flatten().copied()).collect();
        all.sort_unstable();
        assert_eq!(all, (0..lengths.len()).collect::<Vec<_>>(), "{lengths:?}");
        for task in &spawned {
            let len: usize = task.iter().map(|&i| lengths[i]).sum();
            assert!(len >= OWN_TASK, "a wake-up for {len} commands: {lengths:?}");
        }
    }
    assert_eq!(split(&[]), (vec![], vec![]));
    assert_eq!(split(&[500, 3, 4]), (vec![0, 1, 2], vec![]));
    assert_eq!(split(&[500, 80, 3]), (vec![0, 2], vec![vec![1]]));
    assert_eq!(split(&[70, 60, 60, 60]), (vec![0], vec![vec![1, 2, 3]]));
    assert_eq!(split(&[90, 90]), (vec![0], vec![vec![1]]));
}

fn submission(rng: &mut Rng) -> Vec<Stream> {
    let lists = 2 + rng.below(LISTS as u64 - 1);
    (0..lists)
        .map(|_| {
            // Some lists a few commands, some well past a task of their own.
            let parts = if rng.below(3) == 0 { 8 } else { 1 };
            let commands = (0..parts).flat_map(|_| random(rng, lists).commands).collect();
            Stream::from_commands(commands)
        })
        .collect()
}

fn record_both(ring: &mut Ring, streams: &[Stream], in_place: bool) -> Vec<Vec<String>> {
    target_layout::reset();
    let mut tasks: Vec<_> = Stream::plan_layouts(streams).into_iter().map(Some).collect();
    let ends = Mutex::new(vec![LayoutMap::default(); streams.len()]);
    let f = |i: usize, seed: &mut Option<LayoutMap>, c: &mut CommandBuffer<'_>| {
        let (done, end) = with_local_layouts(seed.take().unwrap(), || streams[i].record_with(c, None));
        ends.lock()[i] = end;
        done
    };
    if in_place {
        let lengths: Vec<usize> = streams.iter().map(Stream::len).collect();
        ring.record_in_place(&mut tasks, &lengths, &f).unwrap();
    } else {
        ring.record_zipped_at(0, &mut tasks, f).unwrap();
    }
    commit_layouts(&ends.into_inner());
    (0..streams.len()).map(|i| mock::recorded(ring.raw(i))).collect()
}

#[test]
fn recorded_in_place_is_call_for_call_what_the_pool_records() {
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    let mut rng = Rng(0x0520_5eed);
    let mut spawned_at_all = false;
    let mut calls = 0;
    for run in 0..60 {
        let streams = submission(&mut rng);
        let lengths: Vec<usize> = streams.iter().map(Stream::len).collect();
        spawned_at_all |= !split(&lengths).1.is_empty();
        let want = record_both(&mut ring, &streams, false);
        let got = record_both(&mut ring, &streams, true);
        for (i, (want, got)) in want.iter().zip(&got).enumerate() {
            assert_eq!(want, got, "run {run} list {i} of {lengths:?}");
        }
        calls += want.iter().map(Vec::len).sum::<usize>();
    }
    assert!(spawned_at_all, "the spawning path never ran");
    assert!(calls > 1000, "the logs hold {calls} calls");
}

#[test]
fn a_list_that_fails_is_reported() {
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    for lengths in [[10, 10, 10], [500, 200, 200], [200, 500, 3]] {
        let mut tasks = [0u8; 3];
        let got = ring.record_in_place(&mut tasks, &lengths, &|i, _, _| if i == 1 { Err("no".to_owned()) } else { Ok(()) });
        assert_eq!(got, Err("no".to_owned()), "{lengths:?}");
    }
}
