//! What the rules leave of a frame of the title's shape: the kernels, their order, counts and write sets
//! follow the world frame's dump (13 culling streams, meshlet culling, hair, particles, passes); which
//! barrier stands between two of them is an assumption, the kinds are the ones the live census counted.
//! Run with `--no-capture` for the table.

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::hb_live::{Live, Rules, broken, record};
use super::tests_live::{COPYING, SHADING, Title, UAV};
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

fn frame() -> Vec<Title> {
    let mut f: Vec<Title> = (0..13).map(|i| culling(1 + i % 5)).collect();
    f.extend([meshlets(6), hair(), particles(), particles(), particles(), particles()]);
    f.extend((0..4).map(|_| passes(25)));
    f
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Count {
    calls: usize,
    memory: usize,
    mixed: usize,
    batches: usize,
    drains: usize,
}

impl Count {
    fn add(&mut self, live: &Live) {
        self.calls += live.calls.len();
        self.batches += live.plan.batches.len();
        for b in live.calls.iter().flatten() {
            let Barrier::MemoryScoped { src_stage, dst_stage, dst_access, .. } = *b else { continue };
            self.memory += 1;
            self.mixed += usize::from(class(src_stage) == Class::Mixed && class(dst_stage) == Class::Mixed);
            let clamp = dst_stage == S::COMPUTE_SHADER && dst_access == A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE;
            self.drains += usize::from(clamp);
        }
    }
}

fn count(rules: Rules) -> Count {
    let mut n = Count::default();
    for t in frame() {
        let live = record(&t.commands, rules, usize::MAX);
        assert_eq!(broken(&t.commands, &t.accesses, &t.records, &live), Vec::<String>::new());
        n.add(&live);
    }
    n
}

#[test]
fn a_frame_of_the_titles_shape_keeps_under_half_of_its_mixed_drains() {
    let old = count(Rules::OLD);
    let alone = [
        ("ledger", Rules { ledger: true, ..Rules::OLD }),
        ("join", Rules { join: true, ..Rules::OLD }),
        ("pre once", Rules { once: true, ..Rules::OLD }),
        ("pre ranges", Rules { ranges: true, ..Rules::OLD }),
        ("share", Rules { share: true, ..Rules::OLD }),
    ];
    println!("{:<11}{old:?}", "old");
    for (name, rules) in alone {
        println!("{name:<11}{:?}", count(rules));
    }
    let new = count(Rules::NEW);
    println!("{:<11}{new:?}", "all");
    assert!(new.mixed * 2 <= old.mixed, "{old:?} -> {new:?}");
    assert!(new.batches < old.batches && new.drains * 2 <= old.drains, "{old:?} -> {new:?}");
    assert!(new.calls < old.calls && new.memory < old.memory, "{old:?} -> {new:?}");
}
