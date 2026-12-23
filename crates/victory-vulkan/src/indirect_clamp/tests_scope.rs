//! `VICTORY_CLAMP_PRE=scoped`: the drain in front of a batch (`scope::Since`) against a brute-force
//! model of "what is still unordered", and the cases a hand can name.

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use super::scope::Since;
use crate::command::Barrier;
use crate::frame_graph::stages::{GRAPHICS, TRANSFER, expand_access, expand_stages, work_stages};
use crate::stream::Command;

fn compute() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn indirect() -> Command {
    Command::DispatchIndirect { buffer: vk::Buffer::null(), offset: 0 }
}

fn draw() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn copy() -> Command {
    Command::CopyBuffer { src: vk::Buffer::null(), src_offset: 0, dst: vk::Buffer::null(), dst_offset: 0, size: 4 }
}

fn query() -> Command {
    Command::ResetQueries { pool: vk::QueryPool::null(), first: 0, count: 1 }
}

fn scoped(src: S, dst: S, sa: A, da: A) -> Barrier {
    Barrier::MemoryScoped { src_stage: src, dst_stage: dst, src_access: sa, dst_access: da }
}

fn cs_to_cs() -> Barrier {
    scoped(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ)
}

/// A stream that has just had a covering barrier over everything.
fn ordered() -> Since {
    let mut s = Since::new();
    s.barrier(&Barrier::Memory { src_access: crate::command::ALL_WRITES, dst_access: crate::command::ALL_READS });
    s
}

fn after(mut s: Since, work: &[Command]) -> Since {
    work.iter().for_each(|c| s.work(c));
    s
}

#[test]
fn a_fresh_stream_drains_everything() {
    let s = Since::new();
    let all = S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER;
    assert_eq!(s.pre(), Some((all, A::MEMORY_WRITE)));
    let b = s.barrier_for_batch(false).unwrap();
    assert!(matches!(b, Barrier::MemoryScoped { src_stage, dst_stage, .. }
        if src_stage == all && dst_stage == S::COMPUTE_SHADER));
}

#[test]
fn a_covering_barrier_with_nothing_after_it_needs_no_drain_unless_the_ring_lapped() {
    let s = ordered();
    assert_eq!(s.pre(), None);
    assert!(s.barrier_for_batch(false).is_none());
    let lapped = s.barrier_for_batch(true).unwrap();
    assert!(matches!(lapped, Barrier::MemoryScoped { src_stage, .. } if src_stage == S::ALL_COMMANDS));
}

#[test]
fn only_the_stages_that_ran_since_are_named() {
    let pre = |work: &[Command]| after(ordered(), work).pre();
    assert_eq!(pre(&[compute(), indirect()]), Some((S::COMPUTE_SHADER, A::MEMORY_WRITE)));
    assert_eq!(pre(&[draw()]), Some((S::ALL_GRAPHICS, A::MEMORY_WRITE)));
    assert_eq!(pre(&[copy()]), Some((S::ALL_TRANSFER, A::MEMORY_WRITE)));
    assert_eq!(
        pre(&[compute(), draw(), copy()]),
        Some((S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER, A::MEMORY_WRITE))
    );
    assert_eq!(
        pre(&[query()]),
        Some((S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER, A::MEMORY_WRITE)),
        "an unknown command is every stage"
    );
}

#[test]
fn a_title_barrier_orders_exactly_the_stages_and_writes_it_names() {
    // Compute -> compute reads orders compute and leaves the draw.
    let mut s = after(ordered(), &[compute(), draw()]);
    s.barrier(&cs_to_cs());
    assert_eq!(s.pre(), Some((S::ALL_GRAPHICS, A::MEMORY_WRITE)));
    // A draw may run in any graphics shader stage (geometry for rect lists, task/mesh): a barrier
    // naming vertex and fragment alone leaves the rest unordered.
    let mut s = after(ordered(), &[compute(), draw()]);
    s.barrier(&scoped(
        S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
        S::COMPUTE_SHADER,
        A::SHADER_WRITE,
        A::SHADER_READ,
    ));
    assert_eq!(s.pre(), Some((S::ALL_GRAPHICS, A::MEMORY_WRITE)));
    // Naming all of graphics orders it.
    let mut s = after(ordered(), &[compute(), draw()]);
    s.barrier(&scoped(S::ALL_GRAPHICS | S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ));
    assert_eq!(s.pre(), None, "compute and every graphics shader stage are ordered");
}

#[test]
fn a_barrier_that_does_not_reach_a_compute_read_orders_nothing() {
    let work = [compute(), draw(), copy()];
    for b in [
        // The consumer is the indirect read only (an ExecuteIndirect): not a compute storage read.
        scoped(S::ALL_COMMANDS, S::DRAW_INDIRECT, A::MEMORY_WRITE, A::INDIRECT_COMMAND_READ),
        // A vertex-stage consumer.
        scoped(S::ALL_COMMANDS, S::VERTEX_SHADER, A::MEMORY_WRITE, A::SHADER_READ),
        // Execution only: nothing made available.
        scoped(S::ALL_COMMANDS, S::ALL_COMMANDS, A::NONE, A::MEMORY_READ),
        // Writes the barrier does not name: a transfer write does not order a shader write.
        scoped(S::ALL_COMMANDS, S::COMPUTE_SHADER, A::TRANSFER_WRITE, A::SHADER_READ),
    ] {
        let mut s = after(ordered(), &work);
        let before = s;
        s.barrier(&b);
        if matches!(b, Barrier::MemoryScoped { src_access, .. } if src_access == A::TRANSFER_WRITE) {
            // It orders the copy, nothing else.
            assert_eq!(s.pre(), Some((S::ALL_GRAPHICS | S::COMPUTE_SHADER, A::MEMORY_WRITE)));
        } else {
            assert_eq!(s, before, "{b:?} left the set alone");
        }
    }
}

#[test]
fn an_image_barrier_is_not_a_memory_dependency_on_a_record() {
    let mut s = after(ordered(), &[compute()]);
    let before = s;
    s.barrier(&Barrier::Image {
        image: vk::Image::null(),
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::GENERAL,
        to: vk::ImageLayout::GENERAL,
        src: S::ALL_COMMANDS,
        dst: S::ALL_COMMANDS,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    });
    assert_eq!(s, before);
}

/// The model: every earlier command's writer stage bits that no later covering barrier named with the
/// right write access, computed per command with no running set. The drain must contain all of them.
fn unordered_bits(history: &[Item]) -> S {
    let mut out = S::empty();
    for (i, item) in history.iter().enumerate() {
        let Item::Work(c) = item else { continue };
        let w = work_stages(c);
        let mut remaining = super::scope::writers(w);
        for later in &history[i + 1..] {
            let Item::Bar(b) = later else { continue };
            if !super::covers_clamp_read(b) {
                continue;
            }
            let (src_stage, src_access) = match *b {
                Barrier::Memory { src_access, .. } => (S::ALL_COMMANDS, src_access),
                Barrier::MemoryScoped { src_stage, src_access, .. } => (src_stage, src_access),
                Barrier::Image { .. } => continue,
            };
            let (stages, access) = (expand_stages(src_stage).unwrap(), expand_access(src_access).unwrap());
            for bit in bits(remaining) {
                let transfer = TRANSFER.contains(bit);
                let writes = if transfer { A::TRANSFER_WRITE } else { A::SHADER_WRITE | A::SHADER_STORAGE_WRITE };
                if stages.contains(bit) && access.intersects(writes) {
                    remaining &= !bit;
                }
            }
        }
        out |= remaining;
    }
    out
}

fn bits(s: S) -> impl Iterator<Item = S> {
    (0..64).map(|b| S::from_raw(1u64 << b)).filter(move |b| s.contains(*b))
}

#[derive(Clone)]
enum Item {
    Work(Command),
    Bar(Barrier),
}

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn random_barrier(r: &mut u64) -> Barrier {
    let stages: [S; 8] = [
        S::ALL_COMMANDS,
        S::COMPUTE_SHADER,
        S::ALL_GRAPHICS,
        S::VERTEX_SHADER | S::FRAGMENT_SHADER,
        S::ALL_TRANSFER,
        S::COMPUTE_SHADER | S::ALL_TRANSFER,
        S::COLOR_ATTACHMENT_OUTPUT,
        S::DRAW_INDIRECT,
    ];
    const SRC: [A; 5] = [A::MEMORY_WRITE, A::SHADER_WRITE, A::TRANSFER_WRITE, A::NONE, A::SHADER_STORAGE_WRITE];
    const DST: [A; 5] = [A::MEMORY_READ, A::SHADER_READ, A::INDIRECT_COMMAND_READ, A::SHADER_SAMPLED_READ, A::TRANSFER_READ];
    let pick = |r: &mut u64, n: usize| (rng(r) % n as u64) as usize;
    if rng(r) % 6 == 0 {
        return Barrier::Memory {
            src_access: SRC[pick(r, 5)] | A::MEMORY_WRITE,
            dst_access: DST[pick(r, 5)],
        };
    }
    scoped(stages[pick(r, 8)], stages[pick(r, 8)], SRC[pick(r, 5)], DST[pick(r, 5)])
}

fn random_item(r: &mut u64) -> Item {
    match rng(r) % 9 {
        0 | 1 => Item::Work(compute()),
        2 => Item::Work(indirect()),
        3 => Item::Work(draw()),
        4 => Item::Work(copy()),
        5 => Item::Work(query()),
        _ => Item::Bar(random_barrier(r)),
    }
}

/// Over thousands of random streams, at every point: the scoped drain names every writer stage the
/// brute-force model finds unordered (it may name more), and when it is `None` the model finds none.
#[test]
fn the_scoped_drain_never_misses_a_stage_that_may_still_be_writing() {
    let mut r = 0x9e37_79b9_7f4a_7c15u64;
    let mut narrowed = 0usize;
    let mut elided = 0usize;
    let mut points = 0usize;
    for _ in 0..4000 {
        let mut s = Since::new();
        let mut history = Vec::new();
        for _ in 0..24 {
            let item = random_item(&mut r);
            match &item {
                Item::Work(c) => s.work(c),
                Item::Bar(b) => s.barrier(b),
            }
            history.push(item);
            // The model starts like the tracker: earlier submissions are unordered writers.
            let mut with_start = vec![Item::Work(query())];
            with_start.extend(history.iter().cloned());
            let need = unordered_bits(&with_start);
            points += 1;
            match s.pre() {
                None => {
                    assert!(need.is_empty(), "no drain, but {need:?} may still write: {history:?}");
                    elided += 1;
                }
                Some((stage, access)) => {
                    assert!(access.contains(A::MEMORY_WRITE));
                    let named = expand_stages(stage).unwrap();
                    assert!(named.contains(need), "drain {stage:?} misses {:?}", need & !named);
                    if stage != S::ALL_COMMANDS {
                        narrowed += 1;
                    }
                }
            }
        }
    }
    // The model is not vacuous: most points are still full drains (earlier work unordered), but a
    // real share are narrower or gone.
    assert!(elided > points / 50 && narrowed > points / 50, "elided {elided}, narrowed {narrowed} of {points}");
}

impl std::fmt::Debug for Item {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Item::Work(c) => write!(f, "work({:#x})", work_stages(c).as_raw()),
            Item::Bar(b) => write!(f, "{b:?}"),
        }
    }
}

#[test]
fn graphics_and_transfer_consts_are_what_the_mapping_assumes() {
    // `pre` names whole families: ALL_GRAPHICS covers every graphics writer, ALL_TRANSFER every transfer one.
    let g = expand_stages(S::ALL_GRAPHICS).unwrap();
    assert!(g.contains(GRAPHICS & !S::ALL_TRANSFER) || g.contains(S::VERTEX_SHADER | S::FRAGMENT_SHADER));
    let t = expand_stages(S::ALL_TRANSFER).unwrap();
    assert!(t.contains(S::COPY | S::CLEAR | S::BLIT | S::RESOLVE));
}

#[test]
fn all_shading_uav_barrier_clears_all_graphics_and_compute_stages() {
    let mut s = after(ordered(), &[compute(), draw()]);
    let b = crate::command::enhanced_memory_barrier(&[[0x1000, 0x1000, 0x10, 0x10]]).unwrap();
    s.barrier(&b);
    assert_eq!(s.pre(), None, "ALL_SHADING covers all enabled graphics and compute stages");
}
