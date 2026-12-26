use super::*;
use crate::command::Barrier;

fn bind(point: vk::PipelineBindPoint, raw: u64) -> Command {
    Command::BindPipeline { point, pipeline: vk::Pipeline::from_raw(raw), layout: vk::PipelineLayout::null() }
}

fn graphics(raw: u64) -> Command {
    bind(vk::PipelineBindPoint::GRAPHICS, raw)
}

fn compute(raw: u64) -> Command {
    bind(vk::PipelineBindPoint::COMPUTE, raw)
}

fn begin(view: u64) -> Command {
    let color = vec![(vk::Image::from_raw(view), vk::ImageView::from_raw(view), vk::Format::R8G8B8A8_UNORM)];
    Command::BeginTarget { color, depth: None, extent: vk::Extent2D { width: 10, height: 20 }, clear: [0.0; 4] }
}

fn draw() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn mesh(x: u32) -> Command {
    Command::DrawMeshTasks { x, y: 1, z: 1 }
}

fn mesh_counted(max_count: u32) -> Command {
    let null = vk::Buffer::null();
    Command::DrawMeshTasksIndirectCount { buffer: null, offset: 0, count_buffer: null, count_offset: 0, max_count }
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Out {
    Open,
    Close,
    /// Its index in `Scopes::done`.
    Begin(usize),
    End(usize),
    Draw,
    Dispatch,
    Batch,
}
use Out::{Batch, Begin, Close, Dispatch, Draw, End, Open};

/// What `Stream::record_with` puts into the command buffer, as far as passes and queries go: a pass is closed by whatever
/// works outside it and by a clamp batch, and opened again by the next draw. `meshes`: the mesh pipelines.
fn replay(commands: &[Command], batches: &[usize], caps: [u32; 2], meshes: &[u64]) -> (Vec<Out>, Scopes) {
    let mut s = Scopes::new(caps);
    let mut out = Vec::new();
    let (mut pass, mut reopen) = (false, false);
    fn close(out: &mut Vec<Out>, pass: &mut bool) {
        if std::mem::take(pass) {
            out.push(Close);
        }
    }
    let index = |s: &Scopes, scope: &Scope| s.done.iter().position(|d| (d.kind, d.query) == (scope.kind, scope.query)).unwrap();
    for (i, command) in commands.iter().enumerate() {
        let batch = batches.contains(&i);
        if let Some(scope) = s.before(command, batch) {
            out.push(End(index(&s, &scope)));
        }
        if batch {
            reopen |= pass;
            close(&mut out, &mut pass);
            out.push(Batch);
        }
        match command {
            Command::BeginTarget { .. } => {
                close(&mut out, &mut pass);
                out.push(Open);
                (pass, reopen) = (true, false);
            }
            Command::EndRendering => {
                close(&mut out, &mut pass);
                reopen = false;
            }
            Command::Barrier(_) | Command::Dispatch { .. } => {
                reopen |= pass;
                close(&mut out, &mut pass);
                if matches!(command, Command::Dispatch { .. }) {
                    out.push(Dispatch);
                }
            }
            c if crate::stream_opt::is_draw(c) => {
                if !pass && std::mem::take(&mut reopen) {
                    out.push(Open);
                    pass = true;
                }
                if pass && s.graphics != 0 {
                    if let Some(scope) = s.draw(c, meshes.contains(&s.graphics), (7, 200)) {
                        out.push(Begin(index(&s, &scope)));
                    }
                    out.push(Draw);
                }
            }
            _ => {}
        }
    }
    if let Some(scope) = s.end() {
        out.push(End(index(&s, &scope)));
    }
    close(&mut out, &mut pass);
    (out, s)
}

/// Vulkan's rules for the queries of [`replay`].
fn legal(out: &[Out], s: &Scopes) {
    let (mut pass, mut open, mut begun) = (false, None, Vec::new());
    for o in out {
        match *o {
            Open => {
                assert!(!pass, "{out:?}");
                pass = true;
            }
            Close => {
                assert!(open.is_none(), "a pass closes over an open query: {out:?}");
                pass = false;
            }
            Begin(q) => {
                assert!(pass && open.is_none(), "{out:?}");
                assert!(!begun.contains(&q), "a query is used once: {out:?}");
                begun.push(q);
                open = Some(q);
            }
            End(q) => {
                assert!(pass, "{out:?}");
                assert_eq!(open.take(), Some(q), "{out:?}");
            }
            Dispatch | Batch => assert!(!pass && open.is_none(), "{out:?}"),
            Draw => {}
        }
    }
    assert!(open.is_none() && !pass, "{out:?}");
    assert_eq!(begun.len(), s.done.len());
    for kind in [Kind::Vertex, Kind::Mesh] {
        let queries: Vec<u32> = s.done.iter().filter(|d| d.kind == kind).map(|d| d.query).collect();
        assert_eq!(queries, (0..s.used[kind as usize]).collect::<Vec<_>>(), "indices without a gap, so the read is a prefix");
    }
}

#[test]
fn draws_of_one_bind_share_a_query_and_a_bind_ends_it() {
    let stream = [graphics(1), begin(1), draw(), Command::SetStencilReference(1), draw(), graphics(2), mesh(3), mesh(4), Command::EndRendering];
    let (out, s) = replay(&stream, &[], [8, 8], &[2]);
    legal(&out, &s);
    assert_eq!(out, [Open, Begin(0), Draw, Draw, End(0), Begin(1), Draw, Draw, End(1), Close]);
    assert_eq!((s.done[0].pipeline, s.done[0].kind, s.done[0].draws, s.done[0].groups), (1, Kind::Vertex, 2, None));
    assert_eq!((s.done[1].pipeline, s.done[1].kind, s.done[1].draws, s.done[1].groups), (2, Kind::Mesh, 2, Some(7)));
    assert_eq!((s.done[1].query, s.lost), (0, 0), "each kind counts its own pool");
}

#[test]
fn a_pass_split_by_a_barrier_splits_the_query() {
    let barrier = Command::Barrier(vec![Barrier::Memory { src_access: vk::AccessFlags2::MEMORY_WRITE, dst_access: vk::AccessFlags2::MEMORY_READ }]);
    let (out, s) = replay(&[graphics(1), begin(1), draw(), barrier, draw()], &[], [8, 8], &[]);
    legal(&out, &s);
    assert_eq!(out, [Open, Begin(0), Draw, End(0), Close, Open, Begin(1), Draw, End(1), Close]);
}

#[test]
fn a_dispatch_that_reopens_the_pass_has_no_query_over_it() {
    // The second draw is under pipeline 1 again without a bind of its own.
    let (out, s) = replay(&[graphics(1), begin(1), draw(), compute(9), dispatch(), draw(), dispatch()], &[], [8, 8], &[]);
    legal(&out, &s);
    assert_eq!(out, [Open, Begin(0), Draw, End(0), Close, Dispatch, Open, Begin(1), Draw, End(1), Close, Dispatch]);
    assert_eq!((s.done[1].pipeline, s.compute), (1, 9));
}

#[test]
fn a_clamp_batch_in_front_of_a_draw_ends_the_query_before_it() {
    let stream = [graphics(2), begin(1), mesh(1), mesh_counted(16), mesh_counted(16), Command::EndRendering];
    let (out, s) = replay(&stream, &[3], [8, 8], &[2]);
    legal(&out, &s);
    assert_eq!(out, [Open, Begin(0), Draw, End(0), Close, Batch, Open, Begin(1), Draw, Draw, End(1), Close]);
    assert_eq!((s.done[1].draws, s.done[1].at_most, s.done[1].groups), (32, 32, None));
}

#[test]
fn every_command_that_could_end_a_pass_ends_the_query() {
    let outside = [
        Command::EndRendering,
        begin(2),
        dispatch(),
        Command::Barrier(Vec::new()),
        Command::EndConditional,
        Command::BeginQuery { pool: vk::QueryPool::null(), index: 0, precise: false },
        graphics(1),
        compute(1),
    ];
    for command in outside {
        let mut s = Scopes::new([8, 8]);
        s.before(&graphics(1), false);
        assert!(s.draw(&draw(), false, (0, 0)).is_some());
        assert!(s.before(&command, false).is_some(), "{}", crate::stream::name_of(&command));
        assert!(s.before(&command, false).is_none(), "ended once");
    }
}

#[test]
fn a_query_of_the_stream_a_full_pool_and_a_null_pipeline_leave_draws_out() {
    let title = |begin: bool| match begin {
        true => Command::BeginQuery { pool: vk::QueryPool::null(), index: 0, precise: false },
        false => Command::EndQuery { pool: vk::QueryPool::null(), index: 0 },
    };
    let stream = [graphics(1), begin(1), title(true), draw(), title(false), draw(), graphics(3), draw(), graphics(0), draw()];
    let (out, s) = replay(&stream, &[], [1, 0], &[]);
    legal(&out, &s);
    assert_eq!((s.done.len(), s.lost), (1, 2), "{out:?}");
}

#[test]
fn the_pools_hold_a_query_for_every_draw_up_to_a_limit() {
    let stream = [draw(), mesh(1), dispatch(), mesh_counted(500), draw(), draw()];
    assert_eq!(needed(&stream), [3, 2]);
    assert_eq!((pools::capacity(1), pools::capacity(65), pools::capacity(1 << 20)), (64, 128, MAX_QUERIES));
}

#[test]
fn no_pool_counts_what_the_other_kind_of_pipeline_forbids() {
    use vk::QueryPipelineStatisticFlags as F;
    let (vertex, mesh) = (pools::statistics(Kind::Vertex), pools::statistics(Kind::Mesh));
    assert!(!vertex.intersects(F::MESH_SHADER_INVOCATIONS_EXT | F::TASK_SHADER_INVOCATIONS_EXT));
    assert!(!mesh.intersects(F::VERTEX_SHADER_INVOCATIONS | F::INPUT_ASSEMBLY_PRIMITIVES | F::INPUT_ASSEMBLY_VERTICES));
    assert_eq!((vertex.as_raw().count_ones(), mesh.as_raw().count_ones()), (4, 4), "four values a query");
    // Results come in the order of the bits.
    assert!(F::VERTEX_SHADER_INVOCATIONS.as_raw() < F::CLIPPING_INVOCATIONS.as_raw());
    assert!(F::FRAGMENT_SHADER_INVOCATIONS.as_raw() < F::MESH_SHADER_INVOCATIONS_EXT.as_raw());
    assert_eq!(Counts::of(Kind::Vertex, [1, 2, 3, 4], 0), Counts { shader: 1, prims: 2, clipped: 3, fragments: 4 });
    assert_eq!(Counts::of(Kind::Mesh, [2, 3, 4, 1], 9), Counts { shader: 1, prims: 9, clipped: 3, fragments: 4 });
}

#[test]
fn spans_that_share_a_mark_share_its_time_once() {
    let mut s = Scopes::new([8, 8]);
    for mark in [Some(1), Some(1), Some(3), None, Some(4)] {
        s.before(&graphics(1), false);
        s.draw(&draw(), false, (0, 0));
        s.marked(mark);
    }
    // Mark 4 has no mark after it: the timestamp pool was full.
    let got = times(&s.done, &[0, 1_000_000, 3_000_000, 4_000_000, 4_500_000], 1.0);
    assert_eq!(got, [Some(2.0), Some(0.0), Some(0.5), None, None]);
}

#[test]
fn a_target_without_a_view_has_no_known_size() {
    let mut open = OpenPass { extent: vk::Extent2D { width: 4, height: 5 }, ..OpenPass::default() };
    assert_eq!(target_of(&open), (0, 0));
    open.depth_view = Some(vk::ImageView::from_raw(8));
    assert_eq!(target_of(&open), (8, 20));
    open.color_views = vec![vk::ImageView::from_raw(6)];
    assert_eq!(target_of(&open), (6, 20));
}
