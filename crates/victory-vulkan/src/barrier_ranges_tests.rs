//! `VICTORY_BARRIER_RANGES`: the planner leaves no RAW / WAR / WAW hazard unguarded.

use std::sync::atomic::Ordering::Relaxed;

use ash::vk::{self, Handle as _};

use super::*;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};

fn generic() -> Command {
    Command::Barrier(vec![Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
    }])
}

fn scoped() -> Command {
    Command::Barrier(vec![Barrier::MemoryScoped {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
        dst_access: vk::AccessFlags2::SHADER_STORAGE_READ,
    }])
}

fn draw_cmd() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn hint(access: Option<Access>) -> Command {
    Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: None, args_in_uav: true, access })
}

/// A hint then a dispatch that reads `r` and writes `w`.
fn known(r: &[Range], w: &[Range]) -> [Command; 2] {
    [hint(Some(Access::new(r.to_vec(), w.to_vec()))), dispatch()]
}

/// A dispatch with no resolved access.
fn unknown() -> [Command; 2] {
    [hint(None), dispatch()]
}

fn run(parts: &[&[Command]]) -> Plan {
    let commands: Vec<Command> = parts.iter().flat_map(|p| p.iter().cloned()).collect();
    plan(&commands, |_, _| true)
}

/// A stream `D0 B D1 B D2 B D3`: three barriers (indexes 1*3 ...). Returns the verdict counts.
fn chain(d: &[[Command; 2]]) -> Plan {
    let mut commands = Vec::new();
    for (i, x) in d.iter().enumerate() {
        if i > 0 {
            commands.push(generic());
        }
        commands.extend(x.iter().cloned());
    }
    plan(&commands, |_, _| true)
}

const A: Range = (0x1000, 0x100);
const B: Range = (0x2000, 0x100);
const C: Range = (0x3000, 0x100);

#[test]
fn off_is_the_default_and_parse_reads_the_switch() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("")), Mode::Off);
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some("on")), Mode::On);
    assert_eq!(parse(Some("census")), Mode::Census);
}

#[test]
fn census_counts_and_does_not_apply() {
    let mut p = chain(&[known(&[], &[A]), known(&[], &[B]), known(&[], &[C]), known(&[], &[(0x4000, 8)])]);
    // Like `plan_for` in census mode: apply stays false.
    p.apply = false;
    assert!(!p.dropped.is_empty());
    assert!(p.dropped.iter().all(|&i| !p.drops(i)));
    p.apply = true;
    assert!(p.dropped.iter().all(|&i| p.drops(i)));
}

#[test]
fn the_first_barrier_stays_because_earlier_submissions_may_run() {
    // D0 (writes A) | D1 (writes B) | D2: the first barrier orders the unseen past.
    let p = chain(&[known(&[], &[A]), known(&[], &[B]), known(&[], &[C])]);
    // commands: 0 hint, 1 D0, 2 bar, 3 hint, 4 D1, 5 bar, 6 hint, 7 D2.
    assert_eq!(p.stats.count(Verdict::KeepOtherWork), 1, "first barrier: the initial item is opaque");
    assert!(!p.dropped.contains(&2));
}

#[test]
fn disjoint_dispatches_drop_the_middle_barrier() {
    // Leading opaque draw so the first barrier is kept for a visible reason; then D1..D3.
    let draw = [draw_cmd()];
    let k1 = known(&[], &[A]);
    let k2 = known(&[], &[B]);
    let k3 = known(&[B], &[C]);
    let p = run(&[&draw, &[generic()], &k1, &[generic()], &k2, &[generic()], &k3]);
    // 0 draw, 1 bar (kept: draw before), 2,3 D1, 4 bar, 5,6 D2, 7 bar, 8,9 D3.
    assert!(!p.dropped.contains(&1));
    assert!(p.dropped.contains(&4), "A vs B: disjoint");
    // D3 reads B, which D2 wrote and no kept barrier orders: the last barrier stays.
    assert!(!p.dropped.contains(&7));
    assert_eq!(p.stats.count(Verdict::KeepLast), 1);
}

#[test]
fn raw_war_waw_are_kept_and_read_after_read_is_dropped() {
    let draw = [draw_cmd()];
    let case = |first: [Command; 2], second: [Command; 2]| {
        // draw, bar(kept), first, bar(judged), second, bar(last, kept)
        run(&[&draw, &[generic()], &first, &[generic()], &second, &[generic()], &known(&[], &[(0x9000, 8)])])
    };
    let raw = case(known(&[], &[A]), known(&[A], &[]));
    assert_eq!(raw.stats.count(Verdict::KeepRaw), 1);
    let war = case(known(&[A], &[]), known(&[], &[A]));
    assert_eq!(war.stats.count(Verdict::KeepWar), 1);
    let waw = case(known(&[], &[A]), known(&[], &[(A.0 + 0x80, 0x10)]));
    assert_eq!(waw.stats.count(Verdict::KeepWaw), 1);
    let rar = case(known(&[A], &[]), known(&[A], &[]));
    assert_eq!(rar.stats.count(Verdict::DropDisjoint), 1, "read after read needs no barrier");
    let touching = case(known(&[], &[A]), known(&[(A.0 + A.1, 8)], &[]));
    assert_eq!(touching.stats.count(Verdict::DropDisjoint), 1, "adjacent, not overlapping");
}

#[test]
fn an_unresolved_dispatch_keeps_both_sides() {
    let draw = [draw_cmd()];
    for (first, second) in [(unknown(), known(&[], &[B])), (known(&[], &[A]), unknown())] {
        let p = run(&[&draw, &[generic()], &first, &[generic()], &second, &[generic()], &known(&[], &[C])]);
        assert_eq!(p.stats.count(Verdict::KeepUnknownDispatch), 1);
    }
}

#[test]
fn another_command_in_the_window_keeps_the_barrier() {
    let k1 = known(&[], &[A]);
    let k2 = known(&[], &[B]);
    let copy = [Command::CopyBuffer {
        src: vk::Buffer::from_raw(1),
        src_offset: 0,
        dst: vk::Buffer::from_raw(2),
        dst_offset: 0,
        size: 16,
    }];
    let p = run(&[&[draw_cmd()], &[generic()], &k1, &[generic()], &copy, &[generic()], &k2]);
    assert_eq!(p.stats.count(Verdict::KeepOtherWork), 2, "barrier after the draw and the one around the copy");
}

#[test]
fn a_hint_is_used_by_the_next_dispatch_only() {
    let draw = [draw_cmd()];
    // The second dispatch has no hint of its own: it must not inherit the first's access.
    let hinted = [hint(Some(Access::new(vec![], vec![A]))), dispatch(), dispatch()];
    let p = run(&[&draw, &[generic()], &hinted, &[generic()], &known(&[], &[C])]);
    assert_eq!(p.stats.known, 2);
    assert_eq!(p.stats.unknown, 1);
    // A hint followed by other work does not carry over a barrier either.
    let stale = [hint(Some(Access::new(vec![], vec![B]))), generic(), dispatch()];
    let p = run(&[&draw, &[generic()], &stale]);
    assert_eq!(p.stats.unknown, 1);
}

#[test]
fn a_chain_of_disjoint_dispatches_cannot_hide_a_hazard_between_the_ends() {
    // D1 writes A | D2 writes B | D3 reads A. Dropping the first barrier must not stop the
    // second from seeing D1's write.
    let draw = [draw_cmd()];
    let p = run(&[
        &draw,
        &[generic()],
        &known(&[], &[A]),
        &[generic()],
        &known(&[], &[B]),
        &[generic()],
        &known(&[A], &[]),
        &[generic()],
        &known(&[], &[C]),
    ]);
    // 0 draw, 1 bar, 2-3 D1, 4 bar, 5-6 D2, 7 bar, 8-9 D3, 10 bar, 11-12 D4.
    assert!(p.dropped.contains(&4));
    assert!(!p.dropped.contains(&7), "D1 -> D3 is a RAW across the dropped barrier");
    assert_eq!(p.stats.count(Verdict::KeepRaw), 1);
}

#[test]
fn scoped_and_image_barriers_are_never_dropped_and_count_as_opaque() {
    let draw = [draw_cmd()];
    let commands: Vec<Command> = [
        &draw[..],
        &[generic()],
        &known(&[], &[A]),
        &[scoped()],
        &known(&[], &[B]),
        &[generic()],
        &known(&[], &[C]),
        &[generic()],
        &known(&[], &[(0x4000, 8)]),
    ]
    .iter()
    .flat_map(|p| p.iter().cloned())
    .collect();
    let p = plan_with(&commands, |_, _| true, false);
    assert!(!p.dropped.contains(&4), "a scoped barrier is not judged");
    assert!(!is_judged_with(&scoped(), false));
    // The scoped barrier is an opaque item: the next generic barrier cannot be dropped across it.
    assert_eq!(p.stats.count(Verdict::KeepOtherWork), 2);
    assert_eq!(p.stats.count(Verdict::KeepLast), 1);
}

#[test]
fn an_empty_side_keeps_the_barrier_and_nothing_before_drops_it() {
    let draw = [draw_cmd()];
    // A barrier at the very end: nothing follows.
    let p = run(&[&draw, &[generic()]]);
    assert_eq!(p.stats.count(Verdict::KeepEmpty), 1);
    // Two barriers in a row: the second has nothing before it since the first.
    let p = run(&[&draw, &[generic()], &[generic()], &known(&[], &[A])]);
    assert_eq!(p.stats.count(Verdict::KeepEmpty), 1, "the first of the pair has an empty segment");
    // A leading barrier: only the unseen past precedes it, so it is kept.
    let p = run(&[&[generic()], &known(&[], &[A])]);
    assert!(p.dropped.is_empty());
}

#[test]
fn disabled_commands_are_skipped() {
    let draw = [draw_cmd()];
    let k1 = known(&[], &[A]);
    let k2 = known(&[], &[B]);
    let commands: Vec<Command> = [&draw[..], &[generic()], &k1, &[generic()], &k2, &[generic()], &known(&[], &[C])]
        .iter()
        .flat_map(|p| p.iter().cloned())
        .collect();
    // Without the draw (index 0) the first barrier has nothing but the unseen past: still kept.
    let p = plan(&commands, |_, i| i != 0);
    assert!(!p.dropped.contains(&1));
}

#[test]
fn set_adds_merges_and_intersects() {
    let mut s = Set::default();
    s.add((100, 50));
    s.add((200, 50));
    s.add((140, 70));
    assert_eq!(s.v, vec![(100, 150)]);
    let mut t = Set::default();
    t.add((250, 10));
    assert!(!s.intersects(&t), "touching ranges do not overlap");
    t.add((249, 1));
    assert!(s.intersects(&t));
    assert!(!Set::default().intersects(&s));
    let mut full = Set::default();
    for i in 0..(MAX_INTERVALS as u64 + 2) {
        full.add((i * 100, 10));
    }
    assert!(full.full && full.intersects(&s));
    assert!(!full.intersects(&Set::default()), "an empty side conflicts with nothing");
    let mut m = Set::default();
    m.merge(&full);
    assert!(m.full);
}

#[test]
fn normalize_sorts_merges_and_drops_empty() {
    assert_eq!(normalize(vec![(50, 10), (0, 0), (10, 10), (15, 10), (60, 5)]), vec![(10, 15), (50, 15)]);
    let a = Access::new(vec![(8, 8), (0, 8)], vec![]);
    assert_eq!(&*a.reads, &[(0, 16)]);
}

// ---- the oracle -------------------------------------------------------------------------------

/// xorshift64*: the tests need no dependency for a repeatable stream of choices.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// One work item of a random stream, as the oracle sees it.
#[derive(Clone, Debug)]
enum Item {
    Known { reads: Vec<Range>, writes: Vec<Range> },
    Opaque,
}

fn conflict(x: &Item, y: &Item) -> bool {
    let (Item::Known { reads: xr, writes: xw }, Item::Known { reads: yr, writes: yw }) = (x, y) else {
        return true;
    };
    let any = |a: &[Range], b: &[Range]| a.iter().any(|&p| b.iter().any(|&q| overlap(p, q)));
    any(xw, yr) || any(xr, yw) || any(xw, yw)
}

fn random_ranges(rng: &mut Rng, pool: u64, max: u64) -> Vec<Range> {
    (0..rng.below(max + 1)).map(|_| (0x10_000 + rng.below(pool) * 0x40, 0x40 * (1 + rng.below(3)))).collect()
}

/// A random stream: dispatches over a small pool of 64-byte cells (so ranges often collide),
/// the occasional unresolved dispatch, draw or scoped barrier, and generic barriers between.
/// Returns the commands, the items (with the command index of each) and the generic barrier indexes.
fn random_stream(rng: &mut Rng, len: usize) -> (Vec<Command>, Vec<(usize, Item)>, Vec<usize>) {
    let pool = 2 + rng.below(14);
    let mut commands = Vec::new();
    let mut items = Vec::new();
    let mut bars = Vec::new();
    for _ in 0..len {
        match rng.below(10) {
            0..=4 => {
                let (r, w) = (random_ranges(rng, pool, 2), random_ranges(rng, pool, 2));
                commands.push(hint(Some(Access::new(r.clone(), w.clone()))));
                items.push((commands.len(), Item::Known { reads: normalize(r), writes: normalize(w) }));
                commands.push(dispatch());
            }
            5..=7 => {
                bars.push(commands.len());
                commands.push(generic());
            }
            8 => match rng.below(4) {
                0 => {
                    items.push((commands.len(), Item::Opaque));
                    commands.push(draw_cmd());
                }
                1 => {
                    items.push((commands.len(), Item::Opaque));
                    commands.push(scoped());
                }
                2 => {
                    // A hint that resolved nothing, or a dispatch with no hint at all.
                    if rng.below(2) == 0 {
                        commands.push(hint(None));
                    }
                    items.push((commands.len(), Item::Opaque));
                    commands.push(dispatch());
                }
                _ => {
                    // A hint left dangling in front of other work.
                    commands.push(hint(Some(Access::new(vec![], vec![(0x10_000, 0x40)]))));
                    items.push((commands.len(), Item::Opaque));
                    commands.push(draw_cmd());
                }
            },
            _ => {}
        }
    }
    (commands, items, bars)
}

/// Whether every conflicting pair separated by an original generic barrier is still separated by
/// a kept one. The unseen past and future count as opaque items. Returns the first violation.
fn violation(commands: &[Command], items: &[(usize, Item)], bars: &[usize], plan: &Plan) -> Option<String> {
    let kept: Vec<usize> = bars.iter().copied().filter(|b| !plan.dropped.contains(b)).collect();
    let between = |set: &[usize], lo: usize, hi: usize| set.iter().any(|&b| b > lo && b < hi);
    let mut all: Vec<(usize, Item)> = vec![(0, Item::Opaque)];
    all.extend(items.iter().cloned().map(|(i, it)| (i + 1, it)));
    all.push((commands.len() + 2, Item::Opaque));
    // Command indexes shifted by one so the unseen past sits before command 0.
    let bars: Vec<usize> = bars.iter().map(|b| b + 1).collect();
    let kept: Vec<usize> = kept.iter().map(|b| b + 1).collect();
    for (xi, (x, xit)) in all.iter().enumerate() {
        for (y, yit) in &all[xi + 1..] {
            if conflict(xit, yit) && between(&bars, *x, *y) && !between(&kept, *x, *y) {
                return Some(format!("{xit:?} at {x} vs {yit:?} at {y}: barrier dropped between them"));
            }
        }
    }
    None
}

fn drops_over(seed: u64, rounds: usize) -> (usize, usize, Option<String>) {
    let mut rng = Rng(seed);
    let (mut total, mut dropped) = (0, 0);
    for _ in 0..rounds {
        let len = 4 + rng.below(60) as usize;
        let (commands, items, bars) = random_stream(&mut rng, len);
        let p = plan_with(&commands, |_, _| true, false);
        total += bars.len();
        dropped += p.dropped.len();
        if let Some(why) = violation(&commands, &items, &bars, &p) {
            return (total, dropped, Some(why));
        }
        // Only generic barriers are ever dropped.
        assert!(p.dropped.iter().all(|&i| is_judged_with(&commands[i], false)));
        // The last generic barrier is kept when anything follows it.
        if let Some(&last) = bars.last()
            && commands[last + 1..].iter().any(|c| !crate::stream_opt::is_pure_state(c))
        {
            assert!(!p.dropped.contains(&last));
        }
    }
    (total, dropped, None)
}

static BREAK_MERGE_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

struct BreakMergeGuard(#[allow(dead_code)] parking_lot::MutexGuard<'static, ()>);

impl BreakMergeGuard {
    fn new(on: bool) -> Self {
        let guard = BREAK_MERGE_LOCK.lock();
        BREAK_MERGE.store(on, Relaxed);
        Self(guard)
    }
}

impl Drop for BreakMergeGuard {
    fn drop(&mut self) {
        BREAK_MERGE.store(false, Relaxed);
    }
}

#[test]
fn random_streams_leave_no_hazard_unguarded() {
    let _g = BreakMergeGuard::new(false);
    let (total, dropped, why) = drops_over(0x9e37_79b9_7f4a_7c15, 4000);
    assert_eq!(why, None);
    assert!(total > 5000, "the generator makes barriers: {total}");
    assert!(dropped > 200, "the test is not vacuous: {dropped} of {total} dropped");
    assert!(dropped < total, "not everything is dropped: {dropped} of {total}");
}

#[test]
fn random_streams_with_wide_pools_drop_more() {
    // Many distinct cells: most windows are disjoint, so elision is frequent and still sound.
    let _g = BreakMergeGuard::new(false);
    for seed in 1..=8u64 {
        let (_, _, why) = drops_over(seed.wrapping_mul(0x1234_5678_9abc_def1) | 1, 1500);
        assert_eq!(why, None, "seed {seed}");
    }
}

/// The oracle has teeth: a planner that forgets what a dropped barrier's segment did (a chain of
/// disjoint dispatches then hides a hazard between its ends) is caught.
#[test]
fn the_oracle_catches_a_planner_that_forgets_dropped_segments() {
    let _g = BreakMergeGuard::new(true);
    let (_, _, why) = drops_over(0x9e37_79b9_7f4a_7c15, 4000);
    assert!(why.is_some(), "the broken planner must violate the oracle");
}
