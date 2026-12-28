//! Unit, adversarial hazard, oracle fuzz, and GTA-6-shaped mock workload tests
//! for `VICTORY_BARRIER_DISJOINT_ELIDE`.

use ash::vk::{self, AccessFlags2 as A, Handle as _, PipelineStageFlags2 as S};

use super::*;
use crate::barrier_ranges::{Access, Range, plan_v2};
use crate::command::Barrier;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::stream::Command;

const A_BUF: Range = (0x10_000, 0x100);
const B_BUF: Range = (0x20_000, 0x100);
const C_BUF: Range = (0x30_000, 0x100);
const D_BUF: Range = (0x40_000, 0x100);

fn full_fence() -> Command {
    Command::Barrier(vec![Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
    }])
}

fn wide_shading() -> Command {
    Command::Barrier(vec![Barrier::MemoryScoped {
        src_stage: S::VERTEX_ATTRIBUTE_INPUT
            | S::PRE_RASTERIZATION_SHADERS
            | S::FRAGMENT_SHADER
            | S::COMPUTE_SHADER,
        dst_stage: S::VERTEX_ATTRIBUTE_INPUT
            | S::PRE_RASTERIZATION_SHADERS
            | S::FRAGMENT_SHADER
            | S::COMPUTE_SHADER
            | S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ,
    }])
}

fn cs_uav() -> Command {
    Command::Barrier(vec![Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ,
    }])
}

fn cs_uav_no_indirect() -> Command {
    Command::Barrier(vec![Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE,
    }])
}

fn img_barrier() -> Command {
    Command::Barrier(vec![Barrier::Image {
        image: vk::Image::from_raw(0x777),
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::GENERAL,
        to: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        src: S::COMPUTE_SHADER,
        dst: S::FRAGMENT_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    }])
}

fn draw_cmd() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn dispatch_ind() -> Command {
    Command::DispatchIndirect { buffer: vk::Buffer::from_raw(1), offset: 0 }
}

fn hint(access: Option<Access>, args: Option<Range>) -> Command {
    Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args, args_in_uav: true, access })
}

fn known(r: &[Range], w: &[Range]) -> [Command; 2] {
    [hint(Some(Access::new(r.to_vec(), w.to_vec())), None), dispatch()]
}

fn known_ind(r: &[Range], w: &[Range], args: Option<Range>) -> [Command; 2] {
    [hint(Some(Access::new(r.to_vec(), w.to_vec())), args), dispatch_ind()]
}

fn ro_all() -> [Command; 2] {
    [hint(Some(Access::read_only_all()), None), dispatch()]
}

fn ro_all_ind(args: Option<Range>) -> [Command; 2] {
    [hint(Some(Access::read_only_all()), args), dispatch_ind()]
}

fn unknown() -> [Command; 2] {
    [hint(None, None), dispatch()]
}

fn run_plan(cmds: &[Command]) -> Plan {
    let mut lowering = crate::title_barrier::later::Lowering::default();
    let later = Later::plan(cmds, &mut lowering, |_, _| true, |_| false);
    plan_stream(cmds, |_, _| true, |_| false, later.as_ref(), true, true)
}

#[test]
fn switch_defaults_on_and_wide_shading_promoted_post_ledger() {
    if std::env::var_os("VICTORY_BARRIER_DISJOINT_ELIDE").is_none() {
        assert!(enabled());
    }
    // Old `barrier_ranges::plan_v2` cannot judge `ALL_SHADING -> ALL_SHADING` barriers at all!
    // Post-ledger `disjoint::plan_stream` sees `ledger`+`later` narrow them to `CS -> CS`
    // and drops the disjoint barrier between D1(writes A) and D2(writes B).
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    cmds.push(wide_shading()); // idx 3: promoted from wide -> dropped!
    cmds.extend(known(&[], &[B_BUF]));
    cmds.push(wide_shading()); // idx 6: last -> kept!
    cmds.extend(known(&[], &[C_BUF]));
    cmds.push(full_fence()); // idx 9: closing fence

    let old_plan = plan_v2(&cmds, |_, _| true, true, true);
    assert!(old_plan.dropped.is_empty(), "pre-ledger planner cannot see wide shading barriers");

    let new_plan = run_plan(&cmds);
    assert!(new_plan.stats.promoted_from_wide >= 1, "wide barrier promoted: {:?}", new_plan.stats);
    assert!(new_plan.drops(3), "disjoint wide barrier must be dropped: {:?}", new_plan.dropped);
    assert!(new_plan.drops(6), "disjoint second wide barrier must be dropped: {:?}", new_plan.dropped);
    assert!(!new_plan.drops(0), "initial fence stays");
    assert!(!new_plan.drops(9), "closing fence stays");
}

#[test]
fn read_only_bindless_dispatches_elide_rar_and_keep_raw_and_war() {
    // RO(ALL) -> RO(ALL) -> RO(ALL) -> W(A) -> RO(ALL):
    // B1 (RO->RO): DROP
    // B2 (RO->RO): DROP
    // B3 (RO->W):  KEEP (WAR)
    // B4 (W->RO):  KEEP (RAW)
    let mut cmds = vec![full_fence()];
    cmds.extend(ro_all());
    let b1 = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(ro_all());
    let b2 = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(ro_all());
    let b3 = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known(&[], &[A_BUF]));
    let b4 = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(ro_all());
    cmds.push(full_fence());

    let p = run_plan(&cmds);
    assert!(p.drops(b1), "RO->RO dropped");
    assert!(p.drops(b2), "RO->RO dropped");
    assert!(!p.drops(b3), "RO->W must stay (WAR)");
    assert!(!p.drops(b4), "W->RO must stay (RAW)");
    assert_eq!(p.stats.count(Verdict::KeepWar), 1);
    assert_eq!(p.stats.count(Verdict::KeepRaw), 1);
}

#[test]
fn adversarial_raw_war_waw_and_one_byte_overlap_are_kept() {
    let case = |first: [Command; 2], second: [Command; 2]| {
        let mut cmds = vec![full_fence()];
        cmds.extend(first);
        let b = cmds.len();
        cmds.push(cs_uav());
        cmds.extend(second);
        cmds.push(full_fence());
        (b, run_plan(&cmds))
    };
    let (b, raw) = case(known(&[], &[A_BUF]), known(&[(A_BUF.0 + 0xff, 1)], &[]));
    assert!(!raw.drops(b));
    assert_eq!(raw.stats.count(Verdict::KeepRaw), 1);

    let (b, war) = case(known(&[(A_BUF.0 + 0x10, 4)], &[]), known(&[], &[A_BUF]));
    assert!(!war.drops(b));
    assert_eq!(war.stats.count(Verdict::KeepWar), 1);

    let (b, waw) = case(known(&[], &[A_BUF]), known(&[], &[(A_BUF.0 + 0x80, 16)]));
    assert!(!waw.drops(b));
    assert_eq!(waw.stats.count(Verdict::KeepWaw), 1);

    // Adjacent non-overlapping bytes: safe to drop!
    let (b, adj) = case(known(&[], &[A_BUF]), known(&[(A_BUF.0 + A_BUF.1, 16)], &[]));
    assert!(adj.drops(b));
    assert_eq!(adj.stats.count(Verdict::DropDisjoint), 1);
}

#[test]
fn adversarial_chain_transitivity_unknown_image_and_indirect_args() {
    // 1. Chain: D1(W A) -> B1 -> D2(W B) -> B2 -> D3(R A): drop B1, KEEP B2!
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    let b1 = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known(&[], &[B_BUF]));
    let b2 = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known(&[A_BUF], &[]));
    cmds.push(full_fence());
    let p = run_plan(&cmds);
    assert!(p.drops(b1));
    assert!(!p.drops(b2));
    assert_eq!(p.stats.count(Verdict::KeepRaw), 1);

    // 2. Unknown dispatch keeps barrier.
    let mut cmds = vec![full_fence()];
    cmds.extend(unknown());
    let bu = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known(&[], &[B_BUF]));
    cmds.push(full_fence());
    assert!(!run_plan(&cmds).drops(bu));

    // 3. Image barrier is never dropped and keeps surrounding compute barrier.
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    let b_img = cmds.len();
    cmds.push(img_barrier());
    cmds.extend(known(&[], &[B_BUF]));
    cmds.push(full_fence());
    let p = run_plan(&cmds);
    assert!(!p.drops(b_img));

    // 4. Indirect dispatch whose args buffer overlaps prior write (even if access.reads omitted args!).
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    let b_args = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known_ind(&[C_BUF], &[D_BUF], Some((A_BUF.0 + 4, 12))));
    cmds.push(full_fence());
    assert!(!run_plan(&cmds).drops(b_args), "indirect args RAW must keep barrier");

    // 5. Indirect dispatch with args=None and finite reads is treated as opaque.
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    let b_noargs = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known_ind(&[C_BUF], &[D_BUF], None));
    cmds.push(full_fence());
    assert!(!run_plan(&cmds).drops(b_noargs), "indirect without args must stay opaque");

    // 6. Indirect read-only with args=None still drops against another read-only!
    let mut cmds = vec![full_fence()];
    cmds.extend(ro_all());
    let b_ro_ind = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(ro_all_ind(None));
    cmds.push(full_fence());
    assert!(run_plan(&cmds).drops(b_ro_ind));

    // 7. Uncovered closing barrier (missing DRAW_INDIRECT) keeps candidate.
    // Put a DispatchIndirect after `cs_uav_no_indirect` so `later` cannot trim
    // DRAW_INDIRECT from `b_uncov`, forcing `covers_barrier` to reject it.
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    let b_uncov = cmds.len();
    cmds.push(cs_uav());
    cmds.extend(known(&[], &[B_BUF]));
    cmds.push(cs_uav_no_indirect());
    cmds.extend(known_ind(&[], &[C_BUF], Some((0x50_000, 12))));
    cmds.push(full_fence());
    let p = run_plan(&cmds);
    assert!(!p.drops(b_uncov), "uncovered DRAW_INDIRECT must keep b_uncov: dropped={:?}", p.dropped);
    assert_eq!(p.stats.keep_uncovered, 1);

    // 8. Conditional rendering bails out completely.
    let mut cmds = vec![full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    cmds.push(cs_uav());
    cmds.extend(known(&[], &[B_BUF]));
    cmds.push(Command::BeginConditional { buffer: vk::Buffer::from_raw(1), offset: 0, inverted: false });
    cmds.push(Command::EndConditional);
    cmds.push(full_fence());
    assert!(run_plan(&cmds).dropped.is_empty());
}

#[test]
fn draw_followed_by_full_fence_allows_subsequent_compute_elision() {
    let mut cmds = vec![draw_cmd(), full_fence()];
    cmds.extend(known(&[], &[A_BUF]));
    let b1 = cmds.len();
    cmds.push(wide_shading());
    cmds.extend(known(&[], &[B_BUF]));
    cmds.push(full_fence());
    let p = run_plan(&cmds);
    assert!(p.drops(b1), "full fence resets opaque draw window");
    assert!(!p.drops(1), "fence after draw stays");
}

// ---- brute-force oracle fuzz ------------------------------------------------------------------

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

#[derive(Clone, Debug)]
enum Item {
    Known { reads: Vec<Range>, reads_all: bool, writes: Vec<Range> },
    Opaque,
}

fn overlaps(a: &[Range], b: &[Range]) -> bool {
    a.iter().any(|&p| b.iter().any(|&q| crate::indirect_clamp::precise::overlap(p, q)))
}

fn conflicts(x: &Item, y: &Item) -> bool {
    let (
        Item::Known { reads: xr, reads_all: xra, writes: xw },
        Item::Known { reads: yr, reads_all: yra, writes: yw },
    ) = (x, y)
    else {
        return true;
    };
    let raw = (*yra && !xw.is_empty()) || overlaps(xw, yr);
    let war = (*xra && !yw.is_empty()) || overlaps(xr, yw);
    let waw = overlaps(xw, yw);
    raw || war || waw
}

fn rand_ranges(rng: &mut Rng, pool: u64) -> Vec<Range> {
    (0..rng.below(3)).map(|_| (0x10_000 + rng.below(pool) * 0x40, 0x40 * (1 + rng.below(2)))).collect()
}

#[test]
fn random_streams_oracle_finds_zero_unguarded_hazards() {
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let (mut total_bars, mut total_dropped) = (0usize, 0usize);
    for _ in 0..3000 {
        let pool = 3 + rng.below(12);
        let len = 5 + rng.below(50) as usize;
        let mut cmds = Vec::new();
        let mut items = Vec::new();
        let mut bars = Vec::new();
        for _ in 0..len {
            match rng.below(12) {
                0..=4 => {
                    let r = rand_ranges(&mut rng, pool);
                    let w = rand_ranges(&mut rng, pool);
                    cmds.push(hint(Some(Access::new(r.clone(), w.clone())), None));
                    items.push((cmds.len(), Item::Known { reads: r, reads_all: false, writes: w }));
                    cmds.push(dispatch());
                }
                5..=6 => {
                    cmds.push(hint(Some(Access::read_only_all()), None));
                    items.push((cmds.len(), Item::Known { reads: vec![], reads_all: true, writes: vec![] }));
                    cmds.push(dispatch());
                }
                7..=9 => {
                    bars.push(cmds.len());
                    cmds.push(match rng.below(3) {
                        0 => wide_shading(),
                        1 => cs_uav(),
                        _ => full_fence(),
                    });
                }
                10 => {
                    items.push((cmds.len(), Item::Opaque));
                    cmds.push(match rng.below(3) {
                        0 => draw_cmd(),
                        1 => img_barrier(),
                        _ => dispatch(),
                    });
                }
                _ => {
                    cmds.push(hint(None, None));
                    items.push((cmds.len(), Item::Opaque));
                    cmds.push(dispatch());
                }
            }
        }
        let p = run_plan(&cmds);
        total_bars += bars.len();
        total_dropped += p.dropped.len();
        let kept: Vec<usize> = bars.iter().copied().filter(|b| !p.drops(*b)).collect();
        let between = |s: &[usize], lo: usize, hi: usize| s.iter().any(|&b| b > lo && b < hi);
        let mut all = vec![(0usize, Item::Opaque)];
        all.extend(items.into_iter().map(|(i, it)| (i + 1, it)));
        all.push((cmds.len() + 2, Item::Opaque));
        let bars_s: Vec<usize> = bars.iter().map(|b| b + 1).collect();
        let kept_s: Vec<usize> = kept.iter().map(|b| b + 1).collect();
        for (xi, (x, xit)) in all.iter().enumerate() {
            for (y, yit) in &all[xi + 1..] {
                assert!(
                    !(conflicts(xit, yit) && between(&bars_s, *x, *y) && !between(&kept_s, *x, *y)),
                    "HAZARD: {xit:?}@{x} vs {yit:?}@{y}, dropped={:?}",
                    p.dropped
                );
            }
        }
    }
    assert!(total_bars > 5000);
    assert!(total_dropped > 500, "oracle must exercise drops: {total_dropped}/{total_bars}");
}

#[test]
fn v2_switch_parser_and_reads_unknown_with_writes_hazard_matrix() {
    for v in [None, Some("0"), Some("off"), Some("false")] {
        assert!(!parse_v2(v), "{v:?}");
    }
    for v in [Some("1"), Some("on"), Some("TRUE"), Some(" true ")] {
        assert!(parse_v2(v), "{v:?}");
    }

    let r_unk_w = |w: &[Range]| [hint(Some(Access::new_with_unknown_reads(vec![], w.to_vec(), true)), None), dispatch()];
    let case = |first: [Command; 2], second: [Command; 2]| {
        let mut cmds = vec![full_fence()];
        cmds.extend(first);
        let b = cmds.len();
        cmds.push(cs_uav());
        cmds.extend(second);
        cmds.push(full_fence());
        (b, run_plan(&cmds))
    };
    let (b, p) = case(r_unk_w(&[A_BUF]), r_unk_w(&[B_BUF]));
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepRaw) == 1);
    let (b, p) = case(r_unk_w(&[A_BUF]), known(&[B_BUF], &[]));
    assert!(p.drops(b), "disjoint exact reader after reads_unknown writer drops");
    let (b, p) = case(r_unk_w(&[A_BUF]), known(&[A_BUF], &[]));
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepRaw) == 1);
    let (b, p) = case(r_unk_w(&[A_BUF]), known(&[], &[B_BUF]));
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepWar) == 1);
    let (b, p) = case(known(&[A_BUF], &[]), r_unk_w(&[B_BUF]));
    assert!(p.drops(b), "reads_unknown writer after disjoint exact reader drops");
    let (b, p) = case(known(&[A_BUF], &[]), r_unk_w(&[A_BUF]));
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepWar) == 1);
    let (b, p) = case(known(&[], &[A_BUF]), r_unk_w(&[B_BUF]));
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepRaw) == 1);
    let (b, p) = case(r_unk_w(&[A_BUF]), ro_all());
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepRaw) == 1);
    let (b, p) = case(ro_all(), r_unk_w(&[A_BUF]));
    assert!(!p.drops(b) && p.stats.count(Verdict::KeepWar) == 1);
    assert_eq!((p.stats.dispatch_reads_unknown_rw, p.stats.dispatch_read_only_all), (1, 1));
}

#[test]
fn v2_oracle_fuzz_with_reads_unknown_writers_has_zero_hazards() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut total_bars, mut total_dropped) = (0usize, 0usize);
    for _ in 0..2000 {
        let pool = 4 + rng.below(10);
        let len = 5 + rng.below(40) as usize;
        let mut cmds = Vec::new();
        let mut items = Vec::new();
        let mut bars = Vec::new();
        for _ in 0..len {
            match rng.below(12) {
                0..=3 => {
                    let r = rand_ranges(&mut rng, pool);
                    let w = rand_ranges(&mut rng, pool);
                    cmds.push(hint(Some(Access::new(r.clone(), w.clone())), None));
                    items.push((cmds.len(), Item::Known { reads: r, reads_all: false, writes: w }));
                    cmds.push(dispatch());
                }
                4..=6 => {
                    let w = rand_ranges(&mut rng, pool);
                    cmds.push(hint(Some(Access::new_with_unknown_reads(vec![], w.clone(), true)), None));
                    items.push((cmds.len(), Item::Known { reads: vec![], reads_all: true, writes: w }));
                    cmds.push(dispatch());
                }
                7..=9 => {
                    bars.push(cmds.len());
                    cmds.push(if rng.below(2) == 0 { wide_shading() } else { cs_uav() });
                }
                _ => {
                    cmds.push(hint(None, None));
                    items.push((cmds.len(), Item::Opaque));
                    cmds.push(dispatch());
                }
            }
        }
        let p = run_plan(&cmds);
        total_bars += bars.len();
        total_dropped += p.dropped.len();
        let kept: Vec<usize> = bars.iter().copied().filter(|b| !p.drops(*b)).collect();
        let between = |s: &[usize], lo: usize, hi: usize| s.iter().any(|&b| b > lo && b < hi);
        let mut all = vec![(0usize, Item::Opaque)];
        all.extend(items.into_iter().map(|(i, it)| (i + 1, it)));
        all.push((cmds.len() + 2, Item::Opaque));
        let bars_s: Vec<usize> = bars.iter().map(|b| b + 1).collect();
        let kept_s: Vec<usize> = kept.iter().map(|b| b + 1).collect();
        for (xi, (x, xit)) in all.iter().enumerate() {
            for (y, yit) in &all[xi + 1..] {
                assert!(
                    !(conflicts(xit, yit) && between(&bars_s, *x, *y) && !between(&kept_s, *x, *y)),
                    "V2 HAZARD: {xit:?}@{x} vs {yit:?}@{y}, dropped={:?}",
                    p.dropped
                );
            }
        }
    }
    assert!(total_bars > 3000 && total_dropped > 100);
}

#[test]
fn mock_gta6_compute_frame_barrier_reduction_comparison() {
    // Representative compute-heavy frame section modeled on `s60-seam-only`:
    // - wide `ALL_SHADING` barriers between compute dispatches (invisible to old `plan_v2`)
    // - mix of bindless read-only dispatches (0 UAVs), disjoint writer dispatches,
    //   conflicting RAW/WAW chains, periodic draws, and image barriers.
    let mut cmds = Vec::new();
    let mut total_title_barriers = 0usize;
    for pass in 0..8u64 {
        let base = 0x100_0000 + pass * 0x100_000;
        cmds.push(draw_cmd());
        cmds.push(full_fence());
        total_title_barriers += 1;
        // 4 read-only bindless compute dispatches separated by wide shading barriers.
        for _ in 0..4 {
            cmds.extend(ro_all());
            cmds.push(wide_shading());
            total_title_barriers += 1;
        }
        // 6 disjoint compute UAV writers separated by wide shading barriers.
        for k in 0..6u64 {
            cmds.extend(known(&[], &[(base + k * 0x1000, 0x400)]));
            cmds.push(wide_shading());
            total_title_barriers += 1;
        }
        // 2 conflicting RAW dispatches (must stay guarded!).
        cmds.extend(known(&[], &[(base + 0x9000, 0x400)]));
        cmds.push(cs_uav());
        total_title_barriers += 1;
        cmds.extend(known(&[(base + 0x9000, 0x400)], &[]));
        cmds.push(full_fence());
        total_title_barriers += 1;
    }

    let old_plan = plan_v2(&cmds, |_, _| true, true, true);
    let new_plan = run_plan(&cmds);
    let old_dropped = old_plan.dropped.len();
    let new_dropped = new_plan.dropped.len();
    println!(
        "MOCK_GTA6_WORKLOAD: total_barriers={total_title_barriers} old_dropped={old_dropped} \
         new_dropped={new_dropped} ({:.1}%) promoted_from_wide={} read_only_dispatches={} \
         kept_raw={} kept_war={} kept_waw={} kept_empty={} kept_other={} kept_uncov={} ledger_skip={}",
        100.0 * new_dropped as f64 / total_title_barriers as f64,
        new_plan.stats.promoted_from_wide,
        new_plan.stats.dispatch_read_only_all,
        new_plan.stats.count(Verdict::KeepRaw),
        new_plan.stats.count(Verdict::KeepWar),
        new_plan.stats.count(Verdict::KeepWaw),
        new_plan.stats.count(Verdict::KeepEmpty),
        new_plan.stats.count(Verdict::KeepOtherWork),
        new_plan.stats.keep_uncovered,
        new_plan.stats.ledger_dropped_skipped,
    );
    assert_eq!(old_dropped, 0, "pre-ledger baseline drops 0 wide/bindless barriers");
    assert!(new_dropped >= 50, "new disjoint elider drops >= 50/104 barriers, got {new_dropped}");
    // Verify EVERY single RAW pair (W(base+0x9000) -> R(base+0x9000)) across all 8 passes
    // still has at least one kept barrier separating them!
    let mut raw_checked = 0;
    for pass in 0..8u64 {
        let off = pass * (2 + 4 * 3 + 6 * 3 + 2 + 1 + 2 + 1);
        let cs_uav_idx = off as usize + 2 + 4 * 3 + 6 * 3 + 2;
        assert!(!new_plan.drops(cs_uav_idx), "pass {pass} RAW barrier at {cs_uav_idx} must be kept!");
        raw_checked += 1;
    }
    assert_eq!(raw_checked, 8);
}

#[test]
fn v3_switch_parser_matches_v2_semantics() {
    for v in [None, Some("0"), Some("off"), Some("false")] {
        assert!(!parse_v3(v), "{v:?}");
    }
    for v in [Some("1"), Some("on"), Some("TRUE"), Some(" true ")] {
        assert!(parse_v3(v), "{v:?}");
    }
}
