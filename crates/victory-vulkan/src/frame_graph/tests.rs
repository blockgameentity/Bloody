//! Synthetic streams for the barrier-elision proof.

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use super::elide::plan;
use super::stages::{Scope, expand_access, expand_stages};
use crate::command::Barrier;
use crate::stream::Command;

/// The title's usual UAV barrier: every shading stage to every shading stage.
const SHADING: S = S::from_raw(0x20_0018_0888);

fn scoped(src: S, dst: S, src_access: A, dst_access: A) -> Command {
    Command::Barrier(vec![Barrier::MemoryScoped { src_stage: src, dst_stage: dst, src_access, dst_access }])
}

fn uav() -> Command {
    scoped(SHADING, SHADING | S::DRAW_INDIRECT, A::SHADER_WRITE, A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ)
}

fn compute_to_compute() -> Command {
    scoped(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ)
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn draw() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn copy() -> Command {
    Command::CopyBuffer { src: vk::Buffer::null(), src_offset: 0, dst: vk::Buffer::null(), dst_offset: 0, size: 4 }
}

/// The proof restated per work item, independently of the planner: for every
/// dropped barrier `B` and every earlier piece of work `W` running in a stage of
/// `B.src` (earlier submissions count as work in every stage before the stream;
/// a barrier while a pass may be open counts the pass's store), some kept global
/// barrier `K` between `W` and `B` orders `W`'s stages before `B.dst` with `B`'s
/// accesses.
pub(super) fn verify(commands: &[Command], plan: &super::elide::Plan) -> Result<(), String> {
    use super::stages::work_stages;
    // (index, stages) of every piece of work; index 0 stands for earlier submissions.
    let mut work: Vec<(usize, S)> = vec![(0, expand_stages(S::ALL_COMMANDS).unwrap())];
    let mut kept: Vec<(usize, Scope)> = Vec::new();
    let mut open = false;
    for (i, c) in commands.iter().enumerate() {
        let (at, work_at) = (2 * i + 2, 2 * i + 1);
        match c {
            Command::Barrier(bs) => {
                if open {
                    work.push((work_at, work_stages(&Command::EndRendering)));
                    open = false;
                }
                for (e, b) in bs.iter().enumerate() {
                    let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = *b else { continue };
                    let Some(s) = Scope::new(src_stage, dst_stage, src_access, dst_access) else { continue };
                    if plan.keeps(i, e) {
                        kept.push((at, s));
                        continue;
                    }
                    for &(w, stages) in &work {
                        let need = stages & s.src_stage;
                        if need.is_empty() {
                            continue;
                        }
                        let ok = kept.iter().any(|(k, ks)| {
                            *k > w
                                && ks.src_stage.contains(need)
                                && ks.dst_stage.contains(s.dst_stage)
                                && ks.src_access.contains(s.src_access)
                                && ks.dst_access.contains(s.dst_access)
                        });
                        if !ok {
                            return Err(format!("command {i} entry {e}: work at {w} ({:#x}) is not ordered by a kept barrier", need.as_raw()));
                        }
                    }
                }
            }
            _ => {
                let stages = work_stages(c);
                if stages.is_empty() {
                    continue;
                }
                let draw = crate::stream_opt::is_draw(c);
                let begins = matches!(c, Command::BeginTarget { .. } | Command::BeginRendering { .. });
                if open && !draw && !begins && !matches!(c, Command::EndRendering) {
                    work.push((work_at, work_stages(&Command::EndRendering)));
                }
                open = draw || begins;
                work.push((work_at, stages));
            }
        }
    }
    Ok(())
}

#[test]
fn the_independent_check_accepts_the_plans_and_refuses_a_bad_drop() {
    let streams: Vec<Vec<Command>> = vec![
        vec![dispatch(), uav(), draw(), compute_to_compute(), dispatch()],
        vec![dispatch(), uav(), draw(), compute_to_compute(), compute_to_compute()],
        vec![dispatch(), uav(), dispatch(), compute_to_compute(), dispatch()],
    ];
    for s in &streams {
        verify(s, &plan(s)).expect("the planner's drops are proven");
    }
    // Dropping the barrier after a dispatch would leave that dispatch unordered.
    let s = &streams[2];
    let bad = super::elide::Plan { dropped: vec![(3, 0)], judged: 2 };
    assert!(verify(s, &bad).is_err());
    // Dropping the first barrier leaves earlier submissions unordered.
    let bad = super::elide::Plan { dropped: vec![(1, 0)], judged: 2 };
    assert!(verify(&streams[0], &bad).is_err());
}

#[test]
fn meta_flags_expand_and_unknown_bits_refuse() {
    let g = expand_stages(S::ALL_GRAPHICS).expect("modelled");
    assert!(g.contains(S::FRAGMENT_SHADER | S::MESH_SHADER_EXT | S::DRAW_INDIRECT));
    assert!(!g.contains(S::COMPUTE_SHADER));
    assert!(expand_stages(S::ALL_COMMANDS).expect("modelled").contains(g | S::COMPUTE_SHADER | S::COPY));
    assert_eq!(expand_stages(S::TOP_OF_PIPE), None, "side-dependent bits are not judged");
    assert_eq!(expand_stages(S::HOST), None);
    assert!(expand_access(A::MEMORY_READ).expect("modelled").contains(A::SHADER_SAMPLED_READ | A::INDIRECT_COMMAND_READ));
    assert_eq!(expand_access(A::HOST_WRITE), None);
    let wide = Scope::new(S::ALL_COMMANDS, S::ALL_COMMANDS, A::MEMORY_WRITE, A::MEMORY_READ).unwrap();
    let narrow = Scope::new(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_SAMPLED_READ).unwrap();
    assert!(wide.covers(&narrow));
    assert!(!narrow.covers(&wide));
}

/// `dispatch; UAV; draw; compute->compute`: the second barrier's first scope is
/// compute work, all of it before the UAV barrier, which ordered it before every
/// shading stage already.
#[test]
fn a_barrier_whose_source_stages_did_no_work_since_a_covering_one_goes() {
    let s = [dispatch(), uav(), draw(), compute_to_compute(), dispatch()];
    let p = plan(&s);
    assert_eq!(p.dropped, vec![(3, 0)]);
    assert_eq!(p.judged, 2);
}

#[test]
fn work_in_a_source_stage_keeps_the_barrier() {
    let s = [dispatch(), uav(), dispatch(), compute_to_compute(), dispatch()];
    assert!(plan(&s).dropped.is_empty());
}

#[test]
fn a_wider_later_barrier_stays() {
    // compute->compute does not cover the UAV barrier's graphics destination.
    let s = [dispatch(), compute_to_compute(), copy(), uav(), draw()];
    assert!(plan(&s).dropped.is_empty());
}

#[test]
fn the_first_barrier_of_a_stream_and_generic_barriers_are_never_relied_on() {
    let s = [compute_to_compute(), draw()];
    assert!(plan(&s).dropped.is_empty());
    let generic = Command::Barrier(vec![Barrier::Memory { src_access: A::MEMORY_WRITE, dst_access: A::MEMORY_READ }]);
    let s = [dispatch(), uav(), generic, draw(), compute_to_compute()];
    assert!(plan(&s).dropped.is_empty(), "a generic barrier the recorder may narrow or drop forgets P");
}

#[test]
fn a_barrier_inside_an_open_pass_counts_the_store_of_the_pass() {
    let pass = Command::BeginTarget { color: vec![], depth: None, extent: vk::Extent2D { width: 4, height: 4 }, clear: [0.0; 4] };
    // UAV inside the pass, then a fragment->fragment barrier: the pass's draws ran
    // in fragment stages after the UAV barrier, so it stays.
    let frag = scoped(S::FRAGMENT_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let s = [pass.clone(), draw(), uav(), frag.clone()];
    assert_eq!(plan(&s).dropped, vec![(3, 0)], "nothing ran between them");
    let s = [pass.clone(), draw(), uav(), draw(), frag.clone()];
    assert!(plan(&s).dropped.is_empty(), "the reopened pass's draw ran fragment work");
    // A dispatch closes the open pass: its store is colour output work.
    let colour = scoped(S::COLOR_ATTACHMENT_OUTPUT, S::COMPUTE_SHADER, A::COLOR_ATTACHMENT_WRITE, A::SHADER_READ);
    let wide = scoped(S::ALL_COMMANDS, S::ALL_COMMANDS, A::MEMORY_WRITE, A::MEMORY_READ | A::MEMORY_WRITE);
    let s = [pass, draw(), wide, draw(), dispatch(), colour];
    assert!(plan(&s).dropped.is_empty(), "the store before the dispatch is in the colour barrier's scope");
}

#[test]
fn an_unmodelled_mask_is_kept_and_never_covers() {
    let top = scoped(S::TOP_OF_PIPE, S::BOTTOM_OF_PIPE, A::NONE, A::NONE);
    let s = [dispatch(), uav(), top.clone(), compute_to_compute()];
    let p = plan(&s);
    assert!(p.keeps(2, 0));
    assert!(p.keeps(3, 0), "P was forgotten at the unmodelled barrier");
    let s = [dispatch(), uav(), draw(), compute_to_compute(), compute_to_compute()];
    assert_eq!(plan(&s).dropped, vec![(3, 0), (4, 0)], "a dropped barrier is never P, the kept one stays P");
}

#[test]
fn image_barriers_are_never_dropped_and_never_cover() {
    let image = Barrier::Image {
        image: vk::Image::null(),
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::GENERAL,
        to: vk::ImageLayout::GENERAL,
        src: S::ALL_COMMANDS,
        dst: S::ALL_COMMANDS,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    };
    let s = [dispatch(), Command::Barrier(vec![image]), compute_to_compute()];
    assert!(plan(&s).dropped.is_empty());
}
