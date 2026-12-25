//! The rules of `title_barrier`, and one gap of the elision plan, against the checker of `hb`.

use ash::vk::{self, AccessFlags2 as A, Handle, PipelineStageFlags2 as S};

use super::hb::{ATTACHMENT, Access, Accesses, Issued, issue, lost};
use super::{SYNC_SPLIT, before_draws_of, drop_split_begins, is_droppable_begin, legacy_begin_only};
use crate::command::{Barrier, d3d12_access_to_vk, d3d12_sync_to_stage, enhanced_memory_barrier};
use crate::frame_graph::stages::{expand_access, expand_stages};
use crate::stream::Command;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

const STREAMS: u64 = 6000;

fn scoped(rng: &mut Rng) -> Barrier {
    if rng.below(8) == 0 {
        return Barrier::Memory { src_access: crate::command::ALL_WRITES, dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES };
    }
    let stages = [
        S::COMPUTE_SHADER,
        S::COMPUTE_SHADER,
        S::ALL_GRAPHICS,
        S::FRAGMENT_SHADER,
        S::VERTEX_SHADER,
        S::ALL_TRANSFER,
        S::DRAW_INDIRECT,
        S::ALL_COMMANDS,
    ];
    let src = rng.pick(&stages) | if rng.below(3) == 0 { rng.pick(&stages) } else { S::NONE };
    let dst = rng.pick(&stages) | if rng.below(2) == 0 { rng.pick(&stages) } else { S::NONE };
    let accesses = [A::MEMORY_WRITE, A::MEMORY_WRITE, A::SHADER_WRITE, A::TRANSFER_WRITE];
    Barrier::MemoryScoped {
        src_stage: src,
        dst_stage: dst,
        src_access: rng.pick(&accesses),
        dst_access: rng.pick(&[A::MEMORY_READ | A::MEMORY_WRITE, A::SHADER_READ | A::SHADER_WRITE, A::SHADER_READ, A::INDIRECT_COMMAND_READ]),
    }
}

/// A transition of an image the draws never name: a link of dependency chains.
fn link(rng: &mut Rng) -> Barrier {
    let stages = [S::COMPUTE_SHADER, S::ALL_TRANSFER, S::FRAGMENT_SHADER, S::DRAW_INDIRECT, S::ALL_GRAPHICS];
    Barrier::Image {
        image: vk::Image::from_raw(ATTACHMENT + 50),
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::GENERAL,
        to: vk::ImageLayout::GENERAL,
        src: rng.pick(&stages),
        dst: rng.pick(&stages),
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    }
}

fn buffers(rng: &mut Rng, stage: S, read: A, write: A) -> Vec<Access> {
    (0..1 + rng.below(2))
        .map(|_| {
            let w = rng.below(2) == 0;
            Access { res: rng.below(3), write: w, stage, access: if w { write } else { read } }
        })
        .collect()
}

fn begin(image: u64) -> Command {
    Command::BeginTarget {
        color: vec![(vk::Image::from_raw(image), vk::ImageView::null(), vk::Format::R8G8B8A8_UNORM)],
        depth: None,
        extent: vk::Extent2D { width: 4, height: 4 },
        clear: [0.0; 4],
    }
}

/// A stream the way a title list records one: compute, copies, passes (a `BeginTarget` behind an
/// `EndRendering`), state and barriers anywhere.
fn stream(rng: &mut Rng, links: bool) -> (Vec<Command>, Accesses) {
    let mut commands = Vec::new();
    let mut accesses = Accesses::new();
    let mut targeted = false;
    let (compute_r, compute_w) = (A::SHADER_STORAGE_READ, A::SHADER_STORAGE_WRITE);
    for _ in 0..8 + rng.below(24) {
        let at = commands.len();
        match rng.below(10) {
            0 => {
                commands.push(Command::Dispatch { x: 1, y: 1, z: 1 });
                accesses.insert(at, buffers(rng, S::COMPUTE_SHADER, compute_r, compute_w));
            }
            1 => {
                commands.push(Command::EndRendering);
                commands.push(begin(ATTACHMENT + rng.below(2)));
                targeted = true;
            }
            2..=4 if targeted => {
                commands.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
                let stage = rng.pick(&[S::VERTEX_SHADER, S::FRAGMENT_SHADER]);
                accesses.insert(at, buffers(rng, stage, compute_r, compute_w));
            }
            5 => {
                commands.push(Command::CopyBuffer { src: vk::Buffer::null(), src_offset: 0, dst: vk::Buffer::null(), dst_offset: 0, size: 4 });
                accesses.insert(at, buffers(rng, S::COPY, A::TRANSFER_READ, A::TRANSFER_WRITE));
            }
            6 => commands.push(Command::SetStencilReference(1)),
            7 if links => commands.push(Command::Barrier(vec![link(rng)])),
            _ => commands.push(Command::Barrier(vec![scoped(rng)])),
        }
    }
    (commands, accesses)
}

#[test]
fn barriers_recorded_before_the_pass_lose_no_ordering() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut moved, mut ordered) = (0usize, 0usize);
    for seed in 0..STREAMS {
        let (commands, accesses) = stream(&mut rng, seed % 2 == 0);
        let old = issue(&commands, false);
        let new = issue(&commands, true);
        assert_eq!(lost(&old, &new, &accesses), [], "stream {seed}{} {accesses:?}", show(&commands));
        ordered += Issued::pairs(&accesses).filter(|&(i, a, j, b)| old.orders(i, a, j, b)).count();
        moved += commands
            .iter()
            .enumerate()
            .filter(|(_, c)| matches!(c, Command::BeginTarget { .. }))
            .map(|(at, _)| before_draws_of(&commands, at, |_| false, |_, _| true).len())
            .sum::<usize>();
    }
    assert!(moved > 500 && ordered > 10_000, "the streams exercise the rule: {moved} moved, {ordered} ordered pairs");
}

/// What moving a barrier over draws would lose: why the rule stops at the first draw.
#[test]
fn the_checker_sees_an_ordering_lost_by_moving_a_barrier_over_a_draw() {
    let compute_only = Command::Barrier(vec![Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    }]);
    let draw = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
    let access = |write| Access {
        res: 0,
        write,
        stage: S::FRAGMENT_SHADER,
        access: if write { A::SHADER_STORAGE_WRITE } else { A::SHADER_STORAGE_READ },
    };
    // A draw reads, a later draw writes. The pass break between them ordered the two.
    let old = [begin(ATTACHMENT), draw.clone(), compute_only.clone(), draw.clone()];
    let moved = [compute_only, begin(ATTACHMENT), draw.clone(), draw];
    assert!(issue(&old, false).orders(1, access(false), 3, access(true)));
    assert!(!issue(&moved, false).orders(2, access(false), 3, access(true)));
}

#[test]
fn the_rule_takes_barriers_in_front_of_a_first_draw_only() {
    let bar = Command::Barrier(vec![Barrier::Memory { src_access: A::MEMORY_WRITE, dst_access: A::MEMORY_READ }]);
    let draw = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
    let state = Command::SetStencilReference(0);
    let found = |commands: &[Command]| before_draws_of(commands, 0, |_| false, |_, _| true).to_vec();
    assert_eq!(found(&[begin(100), state.clone(), bar.clone(), state.clone(), bar.clone(), draw.clone()]), [2, 4]);
    let dispatch = Command::Dispatch { x: 1, y: 1, z: 1 };
    assert_eq!(found(&[begin(100), bar.clone(), dispatch, draw.clone()]), [] as [usize; 0]);
    assert_eq!(found(&[begin(100), bar.clone(), Command::EndRendering]), [] as [usize; 0]);
    assert_eq!(found(&[begin(100), bar.clone()]), [] as [usize; 0]);
    assert_eq!(found(&[begin(100), Command::Barrier(vec![link(&mut Rng(1))]), draw.clone()]), [] as [usize; 0]);
    // A clamp batch in front of the first draw is hoisted together with the barriers before it.
    let (found_clamp, clamp_at) = super::before_draws_with_clamp_of(&[begin(100), bar.clone(), draw.clone()], 0, |i| i == 2, |_, _| true);
    assert_eq!(found_clamp.as_slice(), [1]);
    assert_eq!(clamp_at, Some(2));
    // A clamp batch in front of a non-draw command still ends the search.
    let (found_mid, clamp_mid) = super::before_draws_with_clamp_of(&[begin(100), bar.clone(), state, draw], 0, |i| i == 2, |_, _| true);
    assert!(found_mid.is_empty());
    assert_eq!(clamp_mid, None);
}

// ---- Split barriers ----

const UAV: u32 = 0x10;
const SRV: u32 = 0x80;
const INDIRECT: u32 = 0x200;
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
const NO_ACCESS: u32 = 0x8000_0000;

/// `(sync, access, the access writes)` as a title states them.
const SIDES: [(u32, u32, bool); 7] = [
    (0x80, UAV, true),
    (0x80, SRV, false),
    (0x10, UAV, true),
    (0x10, SRV, false),
    (0x200, COPY_DEST, true),
    (0x200, COPY_SOURCE, false),
    (0x800, INDIRECT, false),
];

struct Split {
    res: u64,
    before: (u32, u32, bool),
    after: (u32, u32, bool),
    begin: usize,
    end: usize,
}

/// A title work item with the stated `(sync, access)` of one side.
fn work(side: (u32, u32, bool), res: u64) -> (Command, Access) {
    let (sync, _, write) = side;
    let (command, stage, access) = match sync {
        0x80 => (Command::Dispatch { x: 1, y: 1, z: 1 }, S::COMPUTE_SHADER, if write { A::SHADER_STORAGE_WRITE } else { A::SHADER_STORAGE_READ }),
        0x10 => (Command::Dispatch { x: 2, y: 1, z: 1 }, S::FRAGMENT_SHADER, if write { A::SHADER_STORAGE_WRITE } else { A::SHADER_STORAGE_READ }),
        0x200 => (Command::Dispatch { x: 3, y: 1, z: 1 }, S::COPY, if write { A::TRANSFER_WRITE } else { A::TRANSFER_READ }),
        _ => (Command::Dispatch { x: 4, y: 1, z: 1 }, S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ),
    };
    (command, Access { res, write, stage, access })
}

/// Whether `a` lies in the scope a title states by `(sync, access)`; a read needs the stage only as
/// a source.
fn within(a: Access, sync: u32, access: u32, source: bool) -> bool {
    let stages = expand_stages(d3d12_sync_to_stage(sync)).unwrap();
    let bits = expand_access(d3d12_access_to_vk(access, source)).unwrap();
    stages.contains(a.stage) && (source && !a.write || bits.contains(a.access))
}

/// Title work and `Barrier()` calls with split barriers that obey the contract: nothing touches the
/// resource between the halves. Returns the commands with and without the begin halves.
fn split_stream(rng: &mut Rng) -> (Vec<Command>, Vec<Command>, Accesses, Vec<Split>) {
    let (mut old, mut new, mut accesses, mut splits) = (Vec::new(), Vec::new(), Accesses::new(), Vec::<Split>::new());
    let mut open: Vec<usize> = Vec::new();
    for _ in 0..10 + rng.below(20) {
        let at = old.len();
        fn held(open: &[usize], splits: &[Split], res: u64) -> bool {
            open.iter().any(|&s| splits[s].res == res)
        }
        match rng.below(8) {
            0..=3 => {
                let res = rng.below(3);
                if held(&open, &splits, res) {
                    continue;
                }
                let (command, access) = work(rng.pick(&SIDES), res);
                old.push(command.clone());
                new.push(command);
                accesses.insert(at, vec![access]);
            }
            _ => {
                let mut call: Vec<[u32; 4]> = Vec::new();
                for _ in 0..1 + rng.below(3) {
                    let (before, after) = (rng.pick(&SIDES), rng.pick(&SIDES));
                    match rng.below(3) {
                        // Whole barrier.
                        0 => call.push([before.0, after.0, before.1, after.1]),
                        // Begin half.
                        1 => {
                            let res = rng.below(3);
                            if held(&open, &splits, res) || open.iter().any(|&s| splits[s].begin == at) {
                                continue;
                            }
                            open.push(splits.len());
                            splits.push(Split { res, before, after, begin: at, end: usize::MAX });
                            call.push([before.0, SYNC_SPLIT, before.1, after.1]);
                        }
                        // End half of one already open.
                        _ => {
                            let Some(n) = open.iter().position(|&s| splits[s].begin != at) else { continue };
                            let s = &mut splits[open.remove(n)];
                            s.end = at;
                            call.push([SYNC_SPLIT, s.after.0, s.before.1, s.after.1]);
                        }
                    }
                }
                let command = |call: &[[u32; 4]]| Command::Barrier(enhanced_memory_barrier(call).into_iter().collect());
                old.push(command(&call));
                drop_split_begins(&mut call);
                new.push(command(&call));
            }
        }
    }
    (old, new, accesses, splits)
}

/// With the title obeying the split contract, every ordering it asked for stays without the begin
/// halves: for each split, from work before the begin to work after the end.
#[test]
fn without_begin_halves_every_stated_ordering_stays() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut checked = 0;
    for seed in 0..STREAMS * 6 {
        let (old, new, accesses, splits) = split_stream(&mut rng);
        let (old, new) = (issue(&old, false), issue(&new, false));
        for (i, a, j, b) in Issued::pairs(&accesses) {
            for s in splits.iter().filter(|s| s.res == a.res && s.end != usize::MAX) {
                if i < s.begin && j > s.end && within(a, s.before.0, s.before.1, true) && within(b, s.after.0, s.after.1, false) {
                    assert!(old.orders(i, a, j, b), "stream {seed}: the old recording orders {i} {j}");
                    assert!(new.orders(i, a, j, b), "stream {seed}: {i} {j} is lost");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000, "{checked} stated pairs");
}

/// The begin half also held back work between the halves. A title that needed that for another
/// resource would break: the reason the switch is off by default.
#[test]
fn a_begin_half_also_orders_work_between_the_halves() {
    let mut call = vec![[0x80, SYNC_SPLIT, UAV, SRV]];
    let (first, write) = work(SIDES[0], 7);
    let (second, read) = work(SIDES[1], 7);
    let command = |call: &[[u32; 4]]| Command::Barrier(enhanced_memory_barrier(call).into_iter().collect());
    let old = [first.clone(), command(&call), second.clone()];
    drop_split_begins(&mut call);
    let new = [first, command(&call), second];
    let accesses: Accesses = [(0, vec![write]), (2, vec![read])].into();
    assert_eq!(lost(&issue(&old, false), &issue(&new, false), &accesses), [(0, 2)]);
}

#[test]
fn only_begin_halves_with_a_sure_end_are_dropped() {
    assert!(is_droppable_begin([0x80, SYNC_SPLIT, UAV, SRV]));
    assert!(!is_droppable_begin([SYNC_SPLIT, 0x80, UAV, SRV]), "an end half");
    assert!(!is_droppable_begin([0x80, 0x80, UAV, SRV]), "a whole barrier");
    assert!(!is_droppable_begin([0x80, SYNC_SPLIT, UAV, NO_ACCESS]), "may end in SYNC_NONE");
    assert!(!is_droppable_begin([SYNC_SPLIT, SYNC_SPLIT, UAV, SRV]));
    assert!(legacy_begin_only([1u32, 1].into_iter()));
    assert!(!legacy_begin_only([1u32, 0].into_iter()));
    assert!(!legacy_begin_only([2u32].into_iter()));
    assert!(!legacy_begin_only(std::iter::empty::<u32>()));
}

// ---- The elision plan (`VICTORY_BARRIER_ELIDE`, on by default) ----

/// Previously, the elision plan dropped barrier 4 even though it continued a
/// chain through the image transition recorded after the covering barrier.
/// With transitions modelled as `Event::Dep`, the plan now keeps barrier 4.
#[test]
fn the_elision_plan_keeps_a_chain_through_a_transition() {
    let scoped = |src_stage, dst_stage| {
        Command::Barrier(vec![Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access: A::MEMORY_WRITE,
            dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
        }])
    };
    let transition = Command::Barrier(vec![Barrier::Image {
        image: vk::Image::from_raw(ATTACHMENT),
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::GENERAL,
        to: vk::ImageLayout::GENERAL,
        src: S::ALL_TRANSFER,
        dst: S::COMPUTE_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    }]);
    let copy = Command::CopyBuffer { src: vk::Buffer::null(), src_offset: 0, dst: vk::Buffer::null(), dst_offset: 0, size: 4 };
    let commands = [
        scoped(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER),
        copy.clone(),
        transition,
        copy,
        scoped(S::COMPUTE_SHADER, S::FRAGMENT_SHADER),
        Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
    ];
    let read = Access { res: 0, write: false, stage: S::COPY, access: A::TRANSFER_READ };
    let write = Access { res: 0, write: true, stage: S::FRAGMENT_SHADER, access: A::SHADER_STORAGE_WRITE };
    let plan = crate::frame_graph::elide::plan(&commands);
    assert!(plan.dropped.is_empty(), "transition must preserve barrier 4: {:?}", plan.dropped);
    let old = issue(&commands, false);
    let new = super::hb::issue_with_opts(&commands, false, |_| false, Some(&plan));
    assert!(old.orders(1, read, 5, write));
    assert!(new.orders(1, read, 5, write));
}

#[test]
fn the_elision_plan_loses_no_ordering() {
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let mut elided = 0usize;
    let mut ordered = 0usize;
    for seed in 0..STREAMS {
        let (commands, accesses) = stream(&mut rng, seed % 2 == 0);
        let has_clamp = seed % 3 == 0;
        let clamp_at: Vec<usize> = if has_clamp {
            commands
                .iter()
                .enumerate()
                .filter(|(_, c)| crate::stream_opt::is_draw(c))
                .filter(|(i, _)| (*i + seed as usize) % 2 == 0)
                .map(|(i, _)| i)
                .collect()
        } else {
            Vec::new()
        };
        let starts_batch = |i: usize| clamp_at.contains(&i);
        let plan = crate::frame_graph::elide::plan_with_clamp(&commands, |_, _| true, starts_batch);
        elided += plan.dropped.len();
        for early in [false, true] {
            let old = super::hb::issue_with_opts(&commands, early, starts_batch, None);
            let new = super::hb::issue_with_opts(&commands, early, starts_batch, Some(&plan));
            assert_eq!(
                lost(&old, &new, &accesses),
                [],
                "stream {seed} early={early} clamp={clamp_at:?} dropped={:?}{}",
                plan.dropped,
                show(&commands)
            );
            ordered += Issued::pairs(&accesses).filter(|&(i, a, j, b)| old.orders(i, a, j, b)).count();
        }
    }
    assert!(elided > 500 && ordered > 10_000, "elided {elided}, ordered {ordered}");
}

#[test]
fn early_barriers_with_clamp_lose_no_ordering() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut hoisted_clamps = 0usize;
    let mut ordered = 0usize;
    for seed in 0..STREAMS {
        let (commands, accesses) = stream(&mut rng, seed % 2 == 0);
        let clamp_at: Vec<usize> = commands
            .iter()
            .enumerate()
            .filter(|(_, c)| crate::stream_opt::is_draw(c))
            .filter(|(i, _)| (*i + seed as usize) % 2 == 0)
            .map(|(i, _)| i)
            .collect();
        let starts_batch = |i: usize| clamp_at.contains(&i);
        hoisted_clamps += commands
            .iter()
            .enumerate()
            .filter(|(_, c)| matches!(c, Command::BeginTarget { .. }))
            .filter(|(at, _)| super::before_draws_with_clamp_of(&commands, *at, starts_batch, |_, _| true).1.is_some())
            .count();
        let old = super::hb::issue_with_opts(&commands, false, starts_batch, None);
        let new = super::hb::issue_with_opts(&commands, true, starts_batch, None);
        assert_eq!(
            lost(&old, &new, &accesses),
            [],
            "stream {seed} clamp={clamp_at:?}{}",
            show(&commands)
        );
        ordered += Issued::pairs(&accesses).filter(|&(i, a, j, b)| old.orders(i, a, j, b)).count();
    }
    assert!(hoisted_clamps > 100 && ordered > 10_000, "hoisted_clamps {hoisted_clamps}, ordered {ordered}");
}

#[test]
fn enhanced_barrier_read_to_read_and_indirect_guard() {
    use crate::command::enhanced_memory_barrier_with as emb;
    const SYNC_COMPUTE: u32 = 0x80;
    const SYNC_PIXEL: u32 = 0x10;
    const SYNC_ALL_SHADING: u32 = 0x1000;
    const ACC_UAV: u32 = 0x10;
    const ACC_DS_READ: u32 = 0x40;
    const ACC_SRV: u32 = 0x80;
    const ACC_NO_ACCESS: u32 = 0x8000_0000;

    // Same-scope concrete read-to-read is dropped even with drop_cross_r2r = false.
    assert!(emb(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_SRV, ACC_SRV]], false).is_none());
    assert!(emb(&[[SYNC_ALL_SHADING, SYNC_COMPUTE, ACC_SRV, ACC_SRV]], false).is_none());

    // Cross-stage concrete read-to-read is kept when drop_cross_r2r=false (VICTORY_BARRIER_DROP_R2R=0)
    // without DRAW_INDIRECT inflation, and dropped when drop_cross_r2r=true (default).
    let Some(Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }) =
        emb(&[[SYNC_COMPUTE, SYNC_PIXEL, ACC_SRV, ACC_SRV]], false)
    else {
        panic!("expected cross-stage read-to-read to stay when drop_cross_r2r=false");
    };
    assert_eq!(src_stage, S::COMPUTE_SHADER);
    assert_eq!(dst_stage, S::FRAGMENT_SHADER);
    assert!(src_access.is_empty());
    assert_eq!(dst_access, A::SHADER_READ);
    assert!(emb(&[[SYNC_COMPUTE, SYNC_PIXEL, ACC_SRV, ACC_SRV]], true).is_none());

    // COMMON (0), DS_READ (0x40), SPLIT, and NO_ACCESS with sync are preserved.
    assert!(emb(&[[SYNC_COMPUTE, SYNC_COMPUTE, 0, 0]], true).is_some());
    assert!(emb(&[[SYNC_PIXEL, SYNC_PIXEL, ACC_DS_READ, ACC_DS_READ]], true).is_some());
    assert!(emb(&[[SYNC_COMPUTE, SYNC_SPLIT, ACC_SRV, ACC_SRV]], true).is_some());
    assert!(emb(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_NO_ACCESS, ACC_NO_ACCESS]], true).is_some());

    // Mixed read-to-read + write keeps the write barrier.
    let Some(Barrier::MemoryScoped { src_access, dst_stage, .. }) =
        emb(&[[SYNC_COMPUTE, SYNC_COMPUTE, ACC_SRV, ACC_SRV], [SYNC_COMPUTE, SYNC_COMPUTE, ACC_UAV, ACC_UAV]], true)
    else {
        panic!("expected mixed barrier to stay");
    };
    assert_eq!(src_access, A::SHADER_WRITE);
    assert!(dst_stage.contains(S::DRAW_INDIRECT));

    // ALL_COMMANDS -> ALL_COMMANDS preserves concrete access masks instead of
    // inflating SRV->SRV to ALL_WRITES -> ALL_READS | ALL_WRITES.
    const SYNC_ALL: u32 = 0x1;
    let Some(Barrier::Memory { src_access, dst_access }) =
        emb(&[[SYNC_ALL, SYNC_ALL, ACC_SRV, ACC_SRV]], true)
    else {
        panic!("expected Memory barrier for ALL->ALL SRV");
    };
    assert!(src_access.is_empty());
    assert_eq!(dst_access, A::SHADER_READ);

    let Some(Barrier::Memory { src_access, dst_access }) =
        emb(&[[SYNC_ALL, SYNC_ALL, ACC_UAV, ACC_UAV]], true)
    else {
        panic!("expected Memory barrier for ALL->ALL UAV");
    };
    assert_eq!(src_access, A::SHADER_WRITE);
    assert_eq!(dst_access, A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ);
}

#[test]
fn the_elision_plan_with_same_layout_and_clamp_loses_no_ordering() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut elided = 0usize;
    let mut ordered = 0usize;
    let stages = [S::COMPUTE_SHADER, S::ALL_TRANSFER, S::FRAGMENT_SHADER, S::DRAW_INDIRECT, S::ALL_GRAPHICS];
    for seed in 0..STREAMS {
        let (mut commands, accesses) = stream(&mut rng, seed % 2 == 0);
        // Inject same-layout image barriers (standalone and mixed with scoped barriers)
        // to exercise SameLayoutImage elision alongside pass open/close and clamp batches.
        for c in &mut commands {
            if let Command::Barrier(list) = c
                && rng.below(3) == 0
            {
                let src = rng.pick(&stages);
                let dst = rng.pick(&stages);
                list.push(Barrier::Image {
                    image: vk::Image::from_raw(ATTACHMENT + 10 + rng.below(2)),
                    aspect: vk::ImageAspectFlags::COLOR,
                    from: vk::ImageLayout::GENERAL,
                    to: vk::ImageLayout::GENERAL,
                    src,
                    dst,
                    src_access: A::MEMORY_WRITE,
                    dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
                });
            }
        }
        let clamp_at: Vec<usize> = commands
            .iter()
            .enumerate()
            .filter(|(_, c)| crate::stream_opt::is_draw(c))
            .filter(|(i, _)| (*i + seed as usize) % 2 == 0)
            .map(|(i, _)| i)
            .collect();
        let starts_batch = |i: usize| clamp_at.contains(&i);
        let plan = crate::frame_graph::elide::plan_with_clamp(&commands, |_, _| true, starts_batch);
        elided += plan.dropped.len();
        for early in [false, true] {
            let old = super::hb::issue_with_opts(&commands, early, starts_batch, None);
            let new = super::hb::issue_with_opts(&commands, early, starts_batch, Some(&plan));
            assert_eq!(
                lost(&old, &new, &accesses),
                [],
                "stream {seed} early={early} clamp={clamp_at:?} dropped={:?}{}",
                plan.dropped,
                show(&commands)
            );
            ordered += Issued::pairs(&accesses).filter(|&(i, a, j, b)| old.orders(i, a, j, b)).count();
        }
    }
    assert!(elided > 500 && ordered > 10_000, "elided {elided}, ordered {ordered}");
}

/// A stream as text, for a failure message.
fn show(commands: &[Command]) -> String {
    commands
        .iter()
        .enumerate()
        .map(|(at, c)| match c {
            Command::Barrier(b) => format!("\n{at} barrier {b:?}"),
            Command::Dispatch { .. } => format!("\n{at} dispatch"),
            Command::CopyBuffer { .. } => format!("\n{at} copy"),
            Command::BeginTarget { .. } => format!("\n{at} begin_target"),
            Command::EndRendering => format!("\n{at} end"),
            c if crate::stream_opt::is_draw(c) => format!("\n{at} draw"),
            _ => format!("\n{at} state"),
        })
        .collect()
}
