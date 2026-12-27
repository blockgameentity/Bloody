//! The recorder's rules together (`hb_live.rs`), over random streams and one of the title's shape.

use ash::vk::{self, AccessFlags2 as A, Handle, PipelineStageFlags2 as S};

use super::hb::{ATTACHMENT, Access, Accesses};
use super::hb_live::{Records, Rules, broken, record, record_lists};
use crate::command::{ALL_READS, ALL_WRITES, Barrier};
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::stream::Command;

pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    pub fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

pub const SHADING: S = S::from_raw(
    S::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::COMPUTE_SHADER.as_raw(),
);
pub const COPYING: S = S::from_raw(S::ALL_TRANSFER.as_raw() | S::COMPUTE_SHADER.as_raw());
/// Every UAV and SRV access, as `d3d12_access_to_vk` gives them.
pub const UAV: A = A::from_raw(A::SHADER_READ.as_raw() | A::SHADER_WRITE.as_raw());

pub fn barrier(src_stage: S, src_access: A, dst_stage: S, dst_access: A) -> Barrier {
    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }
}

fn address(res: u64) -> (u64, u64) {
    (0x10_0000 * (res + 1), 0x1000)
}

/// A stream with what its commands touch.
#[derive(Default)]
pub struct Title {
    pub commands: Vec<Command>,
    pub accesses: Accesses,
    pub records: Records,
    compute: u64,
}

impl Title {
    pub fn push(&mut self, c: Command) {
        self.commands.push(c);
    }

    pub fn barrier(&mut self, src: S, src_access: A, dst: S, dst_access: A) {
        self.push(Command::Barrier(vec![barrier(src, src_access, dst, dst_access)]));
    }

    pub fn bind(&mut self, point: vk::PipelineBindPoint, pipeline: u64) {
        if point == vk::PipelineBindPoint::COMPUTE {
            self.compute = pipeline;
        }
        self.push(Command::BindPipeline { point, pipeline: vk::Pipeline::from_raw(pipeline), layout: vk::PipelineLayout::from_raw(1) });
    }

    /// A dispatch of the bound pipeline; `heap`: it writes through heap-indexed UAVs, so its hint
    /// does not list them. `record`: indirect, its record in that buffer.
    pub fn dispatch(&mut self, reads: &[u64], writes: &[u64], heap: bool, record: Option<u64>) {
        let listed: Vec<(u64, u64)> = if heap { Vec::new() } else { writes.iter().map(|&w| address(w)).collect() };
        self.push(Command::DispatchHint(DispatchHint {
            writes: if heap { WriteSet::Heap(listed.into()) } else { WriteSet::Known(listed.into()) },
            args: record.map(|r| (address(r).0 + 0x40, 12)),
            args_in_uav: true,
            access: None,
        }));
        let at = self.commands.len();
        self.push(match record {
            Some(r) => Command::DispatchIndirect { buffer: vk::Buffer::from_raw(r + 1), offset: 0x40 },
            None => Command::Dispatch { x: 1, y: 1, z: 1 },
        });
        if self.compute == 0 {
            return;
        }
        if let Some(r) = record {
            self.records.insert(at, r);
        }
        let of = |res, write, access| Access { res, write, stage: S::COMPUTE_SHADER, access };
        let mut list: Vec<Access> = reads.iter().map(|&r| of(r, false, if r >= ATTACHMENT { A::SHADER_SAMPLED_READ } else { A::SHADER_STORAGE_READ })).collect();
        list.extend(writes.iter().map(|&w| of(w, true, A::SHADER_STORAGE_WRITE)));
        self.accesses.insert(at, list);
    }

    pub fn begin(&mut self, color: u64) {
        self.push(Command::BeginTarget {
            color: vec![(vk::Image::from_raw(color), vk::ImageView::null(), vk::Format::R8G8B8A8_UNORM)],
            depth: None,
            extent: vk::Extent2D { width: 4, height: 4 },
            clear: [0.0; 4],
        });
    }

    /// A draw into `color` whose pixel shader reads and writes buffers (and samples images).
    pub fn draw(&mut self, color: u64, reads: &[u64], writes: &[u64], record: Option<u64>, dropped: bool) {
        let at = self.commands.len();
        self.push(match record {
            Some(r) => Command::DrawMeshTasksIndirect { buffer: vk::Buffer::from_raw(r + 1), offset: 0x40, count: 1 },
            None => Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
        });
        if dropped {
            return;
        }
        if let Some(r) = record {
            self.records.insert(at, r);
        }
        let of = |res, write, access| Access { res, write, stage: S::FRAGMENT_SHADER, access };
        let mut list = vec![target(color)];
        list.extend(reads.iter().map(|&r| of(r, false, if r >= ATTACHMENT { A::SHADER_SAMPLED_READ } else { A::SHADER_STORAGE_READ })));
        list.extend(writes.iter().map(|&w| of(w, true, A::SHADER_STORAGE_WRITE)));
        self.accesses.insert(at, list);
    }

    pub fn copy(&mut self, res: u64, whole: bool) {
        self.accesses.insert(self.commands.len(), vec![Access { res, write: true, stage: S::COPY, access: A::TRANSFER_WRITE }]);
        let (src, dst) = (vk::Buffer::from_raw(90), vk::Buffer::from_raw(res + 1));
        self.push(if whole {
            Command::CopyMemory(crate::copy_memory::MemoryCopy { src, src_offset: 0, dst, dst_offset: 0, size: 64, note: 0 })
        } else {
            Command::CopyBuffer { src, src_offset: 0, dst, dst_offset: 0, size: 64 }
        });
    }
}

/// The lists of one submission as one stream, and where each ends.
pub fn joined(lists: Vec<Title>) -> (Title, Vec<usize>) {
    let (mut all, mut ends) = (Title::default(), Vec::new());
    for t in lists {
        let from = all.commands.len();
        all.commands.extend(t.commands);
        all.accesses.extend(t.accesses.into_iter().map(|(at, a)| (at + from, a)));
        all.records.extend(t.records.into_iter().map(|(at, r)| (at + from, r)));
        ends.push(all.commands.len());
    }
    (all, ends)
}

/// The lists of [`joined`].
pub fn split<'a>(commands: &'a [Command], ends: &[usize]) -> Vec<&'a [Command]> {
    let from = std::iter::once(0).chain(ends.iter().copied());
    from.zip(ends).map(|(a, &b)| &commands[a..b]).collect()
}

/// `t` with some of its passes bound again in the middle, most behind a barrier between attachment
/// accesses, as the title draws a shadow map.
fn rebound(rng: &mut Rng, t: Title) -> Title {
    let mut out = Title::default();
    let (mut color, mut conditional) = (None, false);
    let write = A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE;
    for (at, c) in t.commands.into_iter().enumerate() {
        match &c {
            Command::BeginTarget { color: c, .. } => color = Some(c[0].0.as_raw()),
            Command::EndRendering => color = None,
            Command::BeginConditional { .. } => conditional = true,
            Command::EndConditional => conditional = false,
            _ => {}
        }
        if let Some(color) = color
            && !conditional
            && crate::stream_opt::is_draw(&c)
            && rng.below(2) == 0
        {
            match rng.below(8) {
                0 => {}
                1 => out.barrier(S::COLOR_ATTACHMENT_OUTPUT, write, S::FRAGMENT_SHADER, A::SHADER_READ),
                _ => out.barrier(S::COLOR_ATTACHMENT_OUTPUT, write, S::COLOR_ATTACHMENT_OUTPUT, write),
            }
            out.push(Command::EndRendering);
            out.begin(color);
        }
        let now = out.commands.len();
        if let Some(a) = t.accesses.get(&at) {
            out.accesses.insert(now, a.clone());
        }
        if let Some(&r) = t.records.get(&at) {
            out.records.insert(now, r);
        }
        out.push(c);
    }
    out
}

fn target(res: u64) -> Access {
    Access { res, write: true, stage: S::COLOR_ATTACHMENT_OUTPUT, access: A::COLOR_ATTACHMENT_WRITE }
}

/// One list; shorter ones when a submission has several.
pub fn random(rng: &mut Rng, lists: u64) -> Title {
    let mut t = Title::default();
    let stages = [
        S::COMPUTE_SHADER,
        S::COMPUTE_SHADER,
        SHADING,
        SHADING,
        SHADING | S::DRAW_INDIRECT,
        COPYING,
        S::FRAGMENT_SHADER,
        S::DRAW_INDIRECT,
        S::COLOR_ATTACHMENT_OUTPUT,
        S::ALL_GRAPHICS,
        S::ALL_TRANSFER,
        S::ALL_COMMANDS,
    ];
    let accesses = [
        UAV,
        UAV,
        A::SHADER_READ,
        A::MEMORY_READ | A::MEMORY_WRITE,
        A::MEMORY_WRITE,
        A::INDIRECT_COMMAND_READ,
        A::INDIRECT_COMMAND_READ | A::SHADER_READ,
        A::TRANSFER_WRITE,
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    ];
    let some = |rng: &mut Rng| (0..rng.below(3)).map(|_| rng.below(4)).collect::<Vec<u64>>();
    let mut color = None;
    let (mut dropped, mut conditional) = (false, false);
    t.bind(vk::PipelineBindPoint::COMPUTE, 5);
    for _ in 0..(10 + rng.below(36)) / lists {
        match rng.below(24) {
            0..=3 => {
                let (r, w, heap) = (some(rng), some(rng), rng.below(3) == 0);
                t.dispatch(&r, &w, heap, None);
            }
            4..=7 => {
                let (r, w, heap, at) = (some(rng), some(rng), rng.below(3) == 0, rng.below(4));
                t.dispatch(&r, &w, heap, Some(at));
            }
            8 => {
                let image = ATTACHMENT + rng.below(2);
                let (r, w) = ([image], some(rng));
                t.dispatch(&r, &w, false, None);
            }
            9 => {
                let p = rng.pick(&[0, 5, 6, 7]);
                t.bind(vk::PipelineBindPoint::COMPUTE, p);
            }
            10 | 11 if !conditional => {
                let c = ATTACHMENT + rng.below(2);
                t.begin(c);
                color = Some(c);
            }
            12 if !conditional => {
                t.push(Command::EndRendering);
                color = None;
            }
            13 | 14 => {
                let Some(c) = color else { continue };
                let (r, w) = (some(rng), some(rng));
                t.draw(c, &r, &w, None, dropped);
            }
            15 => {
                let Some(c) = color else { continue };
                let (r, w, at) = (some(rng), some(rng), rng.below(4));
                t.draw(c, &r, &w, Some(at), dropped);
            }
            16 => {
                dropped = rng.below(4) == 0;
                t.bind(vk::PipelineBindPoint::GRAPHICS, if dropped { 0 } else { 8 });
            }
            17 if color.is_none() => {
                let (res, whole) = (rng.below(4), rng.below(2) == 0);
                t.copy(res, whole);
            }
            18 if color.is_some() && rng.below(6) == 0 && !conditional => {
                t.push(Command::BeginConditional { buffer: vk::Buffer::from_raw(77), offset: 0, inverted: false });
                conditional = true;
            }
            19 if conditional => {
                t.push(Command::EndConditional);
                conditional = false;
            }
            _ if conditional => {}
            _ => {
                let n = 1 + rng.below(2);
                let list = (0..n)
                    .map(|_| match rng.below(12) {
                        0 => Barrier::Memory { src_access: ALL_WRITES, dst_access: ALL_READS | ALL_WRITES },
                        _ => barrier(rng.pick(&stages), rng.pick(&accesses), rng.pick(&stages), rng.pick(&accesses)),
                    })
                    .collect();
                t.push(Command::Barrier(list));
            }
        }
    }
    if conditional {
        t.push(Command::EndConditional);
    }
    t
}

fn show(t: &Title) -> String {
    t.commands
        .iter()
        .enumerate()
        .map(|(i, c)| match c {
            Command::Barrier(b) => format!("{i} barrier {b:?}\n"),
            Command::DispatchHint(h) => format!("{i} hint {:?}\n", h.writes),
            Command::BindPipeline { point, pipeline, .. } => format!("{i} bind {point:?} {pipeline:?}\n"),
            Command::BeginTarget { .. } => format!("{i} begin\n"),
            Command::EndRendering => format!("{i} end\n"),
            _ => format!("{i} work {:?} record {:?}\n", t.accesses.get(&i), t.records.get(&i)),
        })
        .collect()
}

/// `BARRIER_FUZZ_SEED=<n>`: other streams, so that a long run can be cut into parts.
fn rng(seed: u64) -> Rng {
    let n: u64 = std::env::var("BARRIER_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut rng = Rng(seed ^ n.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    (0..n.min(1) * 16).for_each(|_| _ = rng.below(2));
    rng
}

/// `BARRIER_FUZZ_SCALE=20` for a long run.
fn scale() -> u64 {
    std::env::var("BARRIER_FUZZ_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// `t` without command `at`.
fn without(t: &Title, ends: &[usize], at: usize) -> (Title, Vec<usize>) {
    let to = |i: usize| i - usize::from(i > at);
    let mut out = Title { commands: t.commands.clone(), ..Title::default() };
    out.commands.remove(at);
    out.accesses = t.accesses.iter().filter(|a| *a.0 != at).map(|(&i, a)| (to(i), a.clone())).collect();
    out.records = t.records.iter().filter(|a| *a.0 != at).map(|(&i, &a)| (to(i), a)).collect();
    (out, ends.iter().map(|&e| to(e)).collect())
}

/// The shortest stream found that still loses an order under `r`.
fn shrunk(mut t: Title, mut ends: Vec<usize>, r: Rules, lap: usize) -> (Title, Vec<usize>) {
    let bad = |t: &Title, ends: &[usize]| {
        !broken(&t.commands, &t.accesses, &t.records, &record_lists(&split(&t.commands, ends), r, lap)).is_empty()
    };
    let mut at = 0;
    while at < t.commands.len() {
        let mut next = vec![without(&t, &ends, at)];
        if let Command::Barrier(list) = &t.commands[at] {
            for k in 0..if list.len() > 1 { list.len() } else { 0 } {
                let mut less = Title { commands: t.commands.clone(), accesses: t.accesses.clone(), records: t.records.clone(), compute: 0 };
                let Command::Barrier(list) = &mut less.commands[at] else { unreachable!() };
                list.remove(k);
                next.push((less, ends.clone()));
            }
        }
        match next.into_iter().find(|(t, ends)| bad(t, ends)) {
            Some(less) => ((t, ends), at) = (less, 0),
            None => at += 1,
        }
    }
    (t, ends)
}

fn fuzz(rules: &[Rules], seed: u64, streams: u64) {
    fuzz_over(rules, seed, streams, |_, t| t);
}

/// How often a pass went on over a bind of its own targets with a barrier waiting.
fn fuzz_over(rules: &[Rules], seed: u64, streams: u64, shape: impl Fn(&mut Rng, Title) -> Title) -> usize {
    let mut merged = 0;
    let mut rng = rng(seed);
    for n in 0..streams {
        // Every other time the lists of one submission.
        let lists = if n % 2 == 0 { 1 } else { 2 + rng.below(3) };
        let (t, ends) = joined(
            (0..lists)
                .map(|_| {
                    let t = random(&mut rng, lists);
                    shape(&mut rng, t)
                })
                .collect(),
        );
        let lists = split(&t.commands, &ends);
        let lap = if rng.below(8) == 0 { rng.below(t.commands.len() as u64) as usize } else { usize::MAX };
        for &r in rules {
            let live = record_lists(&lists, r, lap);
            assert!(live.epochs <= 64, "{}", live.epochs);
            merged += live.merged + live.skipped;
            let lost = broken(&t.commands, &t.accesses, &t.records, &live);
            if lost.is_empty() {
                continue;
            }
            let (t, ends) = shrunk(t, ends, r, lap);
            let live = record_lists(&split(&t.commands, &ends), r, lap);
            let lost = broken(&t.commands, &t.accesses, &t.records, &live);
            panic!(
                "stream {n} {r:?} lap {lap} lists {ends:?}\n{}\nlost {lost:#?}\n{}",
                show(&t),
                live.issued.items.iter().map(show_item).collect::<String>()
            );
        }
    }
    merged
}

/// `VICTORY_MERGE_HELD_BARRIER=1`: alone, over the ledger and with everything else.
#[test]
fn a_pass_that_goes_on_over_an_attachment_barrier_loses_nothing() {
    let (seed, n) = (0x2f3b_9a61_77c0_5e15, 12_000 * scale());
    assert_eq!(fuzz_over(&[Rules::OLD, Rules::NEW], seed, n, rebound), 0);
    let on = |r| Rules { merge: true, ..r };
    let merged = fuzz_over(&[on(Rules::OLD), on(Rules::LEDGER), on(Rules::NEW)], seed, n, rebound);
    assert!(merged as u64 > n / 10, "{merged}");
}

/// `VICTORY_PASS_SKIP_EMPTY=1`: alone, over the ledger, with everything else and with the merge.
#[test]
fn a_pass_that_is_not_opened_loses_nothing() {
    let (seed, n) = (0x6b1d_04e7_92aa_3c51, 12_000 * scale());
    let on = |r| Rules { lean: true, ..r };
    let skipped = fuzz_over(&[on(Rules::OLD), on(Rules::LEDGER), on(Rules::NEW)], seed, n, |_, t| t);
    assert!(skipped as u64 > n / 10, "{skipped}");
    fuzz_over(&[Rules { merge: true, exact: true, ..on(Rules::NEW) }], seed, n, rebound);
}

/// The title's shadow map: four binds of it, a barrier between each. One pass, and the barriers
/// come out behind its close, in front of the dispatch that reads it.
#[test]
fn a_shadow_map_bound_four_times_is_one_pass() {
    let write = A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE;
    let mut t = Title::default();
    t.bind(vk::PipelineBindPoint::COMPUTE, 5);
    t.bind(vk::PipelineBindPoint::GRAPHICS, 8);
    for _ in 0..4 {
        t.begin(ATTACHMENT);
        t.draw(ATTACHMENT, &[], &[], None, false);
        t.barrier(S::COLOR_ATTACHMENT_OUTPUT, write, S::COLOR_ATTACHMENT_OUTPUT, write);
        t.push(Command::EndRendering);
    }
    t.barrier(S::COLOR_ATTACHMENT_OUTPUT, write, S::COMPUTE_SHADER, A::SHADER_READ);
    t.dispatch(&[ATTACHMENT], &[1], false, None);
    let of = |merge| record(&t.commands, Rules { merge, ..Rules::NEW }, usize::MAX);
    let passes = |merge| of(merge).pass_of.values().collect::<std::collections::HashSet<_>>().len();
    assert_eq!((passes(false), passes(true), of(true).merged), (4, 1, 3));
    assert!(of(true).calls.len() + 3 <= of(false).calls.len(), "{:#?}", of(true).calls);
    assert!(broken(&t.commands, &t.accesses, &t.records, &of(true)).is_empty());
}

/// The rules before the ledger drop a barrier that only a chain through a second, unrelated barrier needed
/// (7 of these 20,000 streams), so the new ones are held to what the old ones keep, not to the whole promise.
#[test]
fn the_old_recorder_loses_only_a_few_orders() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let lossy = (0..20_000)
        .filter(|_| {
            let t = random(&mut rng, 1);
            let live = record(&t.commands, Rules::OLD, usize::MAX);
            !broken(&t.commands, &t.accesses, &t.records, &live).is_empty()
        })
        .count();
    assert!(lossy == 0, "{lossy}");
}

#[test]
fn every_new_rule_alone_loses_nothing_the_old_recorder_keeps() {
    let old = Rules::OLD;
    let alone = [
        Rules { ledger: true, ..old },
        Rules { join: true, ..old },
        Rules { once: true, ..old },
        Rules { ranges: true, ..old },
        Rules { share: true, ..old },
        Rules { null: true, ..old },
    ];
    fuzz(&alone, 0x0dd0_b0a5_1234_9871, 12_000 * scale());
}

/// Those that need the ledger, each over the ledger and the clamp's rules.
#[test]
fn every_rule_on_the_ledger_alone_loses_nothing() {
    let on = Rules::LEDGER;
    let alone = [
        on,
        Rules { later: true, ..on },
        Rules { later: true, in_pass: true, ..on },
        Rules { entry: true, ..on },
        Rules { null: true, ..on },
        Rules { entry: true, later: false, null: false, ..on },
        Rules { later: true, in_pass: true, entry: true, null: false, ..on },
        Rules { ledger: true, later: true, in_pass: true, entry: true, ..Rules::OLD },
    ];
    fuzz(&alone, 0x51a7_e0f1_90c3_77d1, 12_000 * scale());
}

#[test]
fn all_new_rules_together_lose_nothing_the_old_recorder_keeps() {
    fuzz(&[Rules::NEW], 0x7777_1234_0abc_4321, 60_000 * scale());
}

fn show_item(i: &super::hb::Item) -> String {
    let short = |s: S| if s.intersects(S::RESOLVE | S::MESH_SHADER_EXT) && s.as_raw().count_ones() > 12 { "MANY".to_owned() } else { format!("{s:?}") };
    match i {
        super::hb::Item::Work(w) if *w >= super::hb_live::CLAMP => format!("  clamp {}\n", w - super::hb_live::CLAMP),
        super::hb::Item::Work(w) => format!("  work {w}\n"),
        super::hb::Item::Batch(d) => {
            d.iter().map(|d| format!("  | {} -> {} {:?} -> {:?} {:?}\n", short(d.src), short(d.dst), d.src_access, d.dst_access, d.image)).collect()
        }
    }
}
