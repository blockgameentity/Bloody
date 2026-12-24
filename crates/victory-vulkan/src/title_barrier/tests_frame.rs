//! What the rules leave of a frame of the title's shape: the kernels, their order, counts and write sets
//! follow the world frame's dump (13 culling streams, meshlet culling, hair, particles, passes); which
//! barrier stands between two of them is an assumption, the kinds are the ones the live census counted.
//! Run with `--no-capture` for the table.

use std::collections::BTreeMap;

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::hb_live::{Live, Rules, broken, record_lists};
use super::tests_live::{COPYING, SHADING, Title, UAV, joined, split};
use crate::barrier_census::{Class, class};
use crate::command::Barrier;

/// Buffers: every record lives in `ARGS`; `FAR` is written by kernels that never touch a record.
const LISTS: u64 = 0;
const ARGS: u64 = 1;
const COUNTS: u64 = 2;
const FAR: u64 = 3;
const FREE: u64 = 4;

fn uav(t: &mut Title) {
    t.barrier(SHADING, UAV, SHADING, UAV);
}

fn args(t: &mut Title) {
    t.barrier(SHADING, UAV, SHADING | S::DRAW_INDIRECT, A::SHADER_READ | A::INDIRECT_COMMAND_READ);
}

fn start() -> Title {
    let mut t = Title::default();
    t.bind(ash::vk::PipelineBindPoint::COMPUTE, 5);
    t.bind(ash::vk::PipelineBindPoint::GRAPHICS, 8);
    t
}

/// A dispatch whose pipeline is not made (54 a frame in the live run), with the title's barrier behind it.
fn missing(t: &mut Title) {
    t.bind(ash::vk::PipelineBindPoint::COMPUTE, 0);
    t.dispatch(&[LISTS], &[FAR], false, None);
    t.bind(ash::vk::PipelineBindPoint::COMPUTE, 5);
    uav(t);
}

fn culling(kernels: u64) -> Title {
    let mut t = start();
    uav(&mut t);
    t.dispatch(&[], &[COUNTS], false, None);
    t.dispatch(&[], &[ARGS], false, None);
    uav(&mut t);
    args(&mut t);
    for _ in 0..kernels {
        t.dispatch(&[COUNTS], &[LISTS], true, None);
        uav(&mut t);
        missing(&mut t);
    }
    t.dispatch(&[COUNTS], &[FAR], false, None);
    uav(&mut t);
    args(&mut t);
    t.dispatch(&[LISTS, FAR], &[FAR], false, Some(ARGS));
    uav(&mut t);
    t.dispatch(&[COUNTS], &[ARGS], false, None);
    args(&mut t);
    t.dispatch(&[FAR], &[LISTS], false, Some(ARGS));
    uav(&mut t);
    t
}

fn meshlets(rounds: u64) -> Title {
    let mut t = start();
    for _ in 0..rounds {
        t.dispatch(&[], &[ARGS], false, None);
        uav(&mut t);
        args(&mut t);
        for _ in 0..2 {
            t.dispatch(&[LISTS], &[FAR], false, Some(ARGS));
            uav(&mut t);
        }
        t.dispatch(&[FAR], &[FREE], false, Some(ARGS));
        uav(&mut t);
    }
    t
}

fn particles() -> Title {
    let mut t = start();
    t.dispatch(&[], &[ARGS], false, None);
    uav(&mut t);
    args(&mut t);
    for (n, heap) in [(20, false), (7, false), (8, true), (20, false), (20, false)] {
        for _ in 0..n {
            t.dispatch(&[LISTS], &[FAR], heap, Some(ARGS));
        }
        uav(&mut t);
        for _ in 0..3 {
            t.dispatch(&[FAR], &[FREE], false, None);
            uav(&mut t);
        }
    }
    t
}

fn hair() -> Title {
    let mut t = start();
    t.dispatch(&[], &[ARGS], false, None);
    args(&mut t);
    for _ in 0..8 {
        t.dispatch(&[LISTS], &[FAR], false, Some(ARGS));
        uav(&mut t);
        uav(&mut t);
    }
    t
}

fn passes(n: u64) -> Title {
    let mut t = start();
    for p in 0..n {
        let color = super::hb::ATTACHMENT + p;
        t.barrier(SHADING, UAV, SHADING, A::SHADER_READ);
        t.begin(color);
        for d in 0..6 {
            t.draw(color, &[LISTS], &[], (d % 2 == 0).then_some(ARGS), false);
            if d == 2 && p % 8 == 0 {
                t.bind(ash::vk::PipelineBindPoint::COMPUTE, 0);
                t.dispatch(&[LISTS], &[FAR], false, None);
                t.bind(ash::vk::PipelineBindPoint::COMPUTE, 5);
            }
        }
        t.push(crate::stream::Command::EndRendering);
        t.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, SHADING, A::SHADER_READ);
        if p % 3 == 0 {
            t.dispatch(&[color], &[FAR], false, None);
            uav(&mut t);
            uav(&mut t);
        }
        if p % 10 == 0 {
            t.copy(FREE, false);
            t.barrier(COPYING, A::TRANSFER_WRITE, SHADING, A::SHADER_READ);
        }
    }
    t
}

/// The submissions of a frame, each the lists of one.
fn frame() -> Vec<(Title, Vec<usize>)> {
    let mut lists: Vec<Title> = (0..13).map(|i| culling(1 + i % 5)).collect();
    lists.extend([meshlets(6), hair(), particles(), particles(), particles(), particles()]);
    lists.extend((0..4).map(|_| passes(25)));
    let mut lists = lists.into_iter().peekable();
    std::iter::from_fn(|| lists.peek().is_some().then(|| joined(lists.by_ref().take(4).collect()))).collect()
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Count {
    calls: usize,
    memory: usize,
    mixed: usize,
    batches: usize,
    drains: usize,
    /// `POST` barriers.
    posts: usize,
    /// Image barriers that change no layout.
    same: usize,
    classes: BTreeMap<String, usize>,
}

impl Count {
    fn add(&mut self, live: &Live) {
        self.calls += live.calls.len();
        self.batches += live.batches;
        for b in live.calls.iter().flatten() {
            if let Barrier::Image { from, to, .. } = *b {
                self.same += usize::from(from == to);
            }
            let Barrier::MemoryScoped { src_stage, dst_stage, dst_access, .. } = *b else { continue };
            self.memory += 1;
            let (from, to) = (class(src_stage), class(dst_stage));
            *self.classes.entry(format!("{from:?}->{to:?}")).or_default() += 1;
            self.mixed += usize::from(from == Class::Mixed && to == Class::Mixed);
            let clamp = dst_stage == S::COMPUTE_SHADER && dst_access == A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE;
            self.drains += usize::from(clamp);
            self.posts += usize::from(super::narrow::barrier_eq(b, &crate::indirect_clamp::POST));
        }
    }
}

fn count(rules: Rules) -> Count {
    let mut n = Count::default();
    for (t, ends) in frame() {
        let live = record_lists(&split(&t.commands, &ends), rules, usize::MAX);
        assert_eq!(broken(&t.commands, &t.accesses, &t.records, &live), Vec::<String>::new());
        n.add(&live);
    }
    n
}

#[test]
fn a_frame_of_the_titles_shape_keeps_under_half_of_its_mixed_drains() {
    let (off, on) = (Rules::OLD, Rules::LEDGER);
    let some = [
        ("ledger", Rules { ledger: true, ..off }),
        ("join", Rules { join: true, ..off }),
        ("pre once", Rules { once: true, ..off }),
        ("pre ranges", Rules { ranges: true, ..off }),
        ("share", Rules { share: true, ..off }),
        ("(these)", on),
        ("+later", Rules { later: true, ..on }),
        ("+in pass", Rules { later: true, in_pass: true, ..on }),
        ("+entry", Rules { entry: true, ..on }),
        ("+null", Rules { null: true, ..on }),
    ];
    let old = count(off);
    println!("{:<11}{old:?}", "old");
    for (name, rules) in some {
        println!("{name:<11}{:?}", count(rules));
    }
    let new = count(Rules::NEW);
    println!("{:<11}{new:?}", "all");
    assert!(new.mixed * 2 <= old.mixed, "{old:?} -> {new:?}");
    assert!(new.batches < old.batches && new.drains * 2 <= old.drains, "{old:?} -> {new:?}");
    assert!(new.calls < old.calls && new.memory < old.memory, "{old:?} -> {new:?}");
    let before = count(on);
    let to_mixed = |c: &Count| c.classes.get("Compute->Mixed").copied().unwrap_or(0);
    assert!(to_mixed(&new) * 10 <= to_mixed(&before), "{before:?} -> {new:?}");
    assert!(new.memory < before.memory && new.mixed < before.mixed && new.calls < before.calls, "{before:?} -> {new:?}");
    assert!(new.batches < before.batches && new.drains < before.drains, "{before:?} -> {new:?}");
}

/// CPU time of the model recorder per frame, rules taking turns. `--no-capture` for the numbers.
#[test]
fn the_plan_over_the_whole_stream_costs_no_more_than_the_look_ahead() {
    let frame = frame();
    let rules = [Rules::OLD, Rules::LEDGER, Rules { later: true, in_pass: true, ..Rules::LEDGER }, Rules::NEW];
    let mut best = [f64::MAX; 4];
    for _ in 0..200 {
        for (rules, best) in rules.iter().zip(&mut best) {
            let from = std::time::Instant::now();
            for (t, ends) in &frame {
                std::hint::black_box(record_lists(&split(&t.commands, ends), *rules, usize::MAX));
            }
            *best = best.min(from.elapsed().as_secs_f64() * 1e6);
        }
    }
    println!("us/frame: old {:.0}, ledger {:.0}, +later {:.0}, all {:.0}", best[0], best[1], best[2], best[3]);
    assert!(best[3] < best[1] * 1.5, "{best:?}");
}
