//! A submitted list's own draw state, put in force at the top of each of its
//! passes.

#[cfg(test)]
use smallvec::SmallVec;
use victory_vulkan::stream::{Command, Moving, Stream};

use super::draw_state::{Draw, State};
use super::once_draw::{self, Lost, Pass};

fn opens_pass(command: &Command) -> bool {
    matches!(command, Command::BeginTarget { .. } | Command::BeginRendering { .. })
}

/// `stream` with the pipeline, descriptor sets, and vertex and index binds that
/// `draw` (the state of the list `stream` was recorded on) holds, inserted
/// after each command that opens a pass.
///
/// Vulkan's state is per command buffer and a pass may open before the title
/// has bound anything on the list; the submission is the last place that can
/// still change the buffer.
///
/// The commands are moved into the result, not cloned: the stream is the
/// list's own recording, handed over for submission.
pub(crate) fn passes(mut stream: Stream, draw: &Draw, nulls: &[std::sync::Arc<State>]) -> Stream {
    crate::probe!("inject_passes");
    if draw.bind.is_none() {
        return stream;
    }
    let openings = match stream.index() {
        Some(index) => index.images().iter().filter(|&&i| opens_pass(&stream.commands()[i as usize])).count(),
        None => stream.commands().iter().filter(|c| opens_pass(c)).count(),
    };
    let has_nulls = !nulls.is_empty();
    if openings == 0 {
        // Without a pass opening `current_opening` stays `None`, so no null
        // bind can be replaced; preserve only the unmatched edge counter.
        if has_nulls && !draw.opens.is_empty() {
            edges::unmatched();
        }
        return stream;
    }
    // The state at each opening, when this list recorded one per opening: a
    // title binds its pipeline and vertex buffers and *then* opens the pass it
    // draws them in, so the list's final state (the last draw's) is the wrong
    // one for the first draws of every pass. Measured: the cached-glyph rect
    // draws (vertex stride 20) ran under the composite's pipeline and vertex
    // buffer (stride 24) and drew nothing.
    //
    // A pass whose list had no pipeline set when it opened starts without one
    // (D3D12: a draw before the first bind is invalid), not with the list's
    // final bind; a later bind in the stream is the stream's own to replay.
    let per_open = draw.opens.len() == openings;
    if !per_open {
        edges::unmatched();
    } else if !has_nulls && draw.opens.iter().all(|s| s.bind.is_none()) {
        edges::openings_without_pipeline(openings as u64);
        return stream;
    }
    let mut opened = 0usize;
    let mut null = 0usize;
    // Track indices inside `with` instead of cloning commands on every draw /
    // pass opening: descriptor-set and begin-target commands own heap `Vec`s.
    let mut last_graphics_sets_idx: Option<usize> = None;
    let mut current_opening_idx: Option<usize> = None;
    // The pass the command is in, and the bind in force when it came to no pipeline.
    let mut pass: Option<Pass> = None;
    let mut lost: Option<Lost> = None;
    let graphics_point = victory_vulkan::stream::handles::graphics();
    let widened_indirect = stream.take_widened_indirect_ordinals();
    let enhanced_ranges = stream.take_enhanced_ranges();
    // What goes in after an opening and in place of a null bind is state, nothing of note to the index.
    let mut index = stream.take_index().map(Moving::new);
    let commands = stream.into_commands();
    // These follow each opening: bind, sets, the dynamic block, vertex, index.
    let mut with = Vec::with_capacity(commands.len() + openings * (super::dynamic::BLOCK + 5));
    for (from, command) in commands.into_iter().enumerate() {
        if let Some(index) = &mut index {
            index.moved(from, with.len());
        }
        let is_gfx_sets = match &command {
            Command::PushDescriptorBuffer { point, .. }
            | Command::BindDescriptorSets { point, .. } => *point == graphics_point,
            _ => false,
        };
        let is_opening = opens_pass(&command);
        if let Some(lost) = &mut lost {
            lost.saw(&command);
        }
        if is_opening {
            pass = once_draw::opened(&command);
        }
        let is_bind = matches!(&command, Command::BindPipeline { point, .. } if *point == graphics_point);
        let mut missing = None;
        let inject_state = if is_opening {
            let at = if per_open { &*draw.opens[opened] } else { &**draw };
            opened += 1;
            if at.bind.is_none() {
                edges::opening_without_pipeline();
                None
            } else {
                Some(at)
            }
        } else {
            None
        };
        let replace = if has_nulls && null < nulls.len() && null_bind(&command, graphics_point) {
            let original = nulls.get(null).and_then(|state| {
                let (_, shaders) = state.bind.as_ref()?;
                let opening = current_opening_idx.map(|i| &with[i])?;
                super::vulkan::bind_in_at_submission(state, shaders, opening, pass.is_some_and(|p| p.once))
            });
            if original.is_none() {
                missing = nulls[null].bind.as_ref().and_then(|(_, shaders)| Lost::new(shaders, pass));
            }
            null += 1;
            original
        } else {
            None
        };
        let pushed_idx = with.len();
        let is_end_rendering = has_nulls && matches!(command, Command::EndRendering);
        with.push(replace.unwrap_or(command));
        if is_bind {
            lost = missing;
        }
        if is_gfx_sets {
            last_graphics_sets_idx = Some(pushed_idx);
        }
        if is_opening {
            lost = None;
            if let Some(at) = inject_state {
                let sets_cmd = last_graphics_sets_idx.map(|i| with[i].clone());
                if !append_at_opening(&mut with, pushed_idx, at, true, sets_cmd, pass.is_some_and(|p| p.once)) {
                    lost = at.bind.as_ref().and_then(|(_, shaders)| Lost::new(shaders, pass));
                }
            }
            if has_nulls {
                current_opening_idx = Some(pushed_idx);
            }
        } else if is_end_rendering {
            current_opening_idx = None;
        }
    }
    let mut out = Stream::from_commands(with);
    out.set_widened_indirect_ordinals(widened_indirect);
    out.set_enhanced_ranges(enhanced_ranges);
    if let Some(index) = index {
        out.set_index(index.done());
    }
    out
}

fn null_bind(command: &Command, graphics_point: ash::vk::PipelineBindPoint) -> bool {
    matches!(
        command,
        Command::BindPipeline { point, pipeline, .. }
            if *point == graphics_point
                && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
    )
}

/// Appends what goes in after the pass-opening command at `out[opening_idx]`
/// for the list state `draw` held there; whether a pipeline is bound after it. `once`: the pass is one the title does not
/// draw again (`super::once_draw`).
fn append_at_opening(
    out: &mut Vec<Command>,
    opening_idx: usize,
    draw: &State,
    submission: bool,
    stream_sets: Option<Command>,
    once: bool,
) -> bool {
    let Some((bind, shaders)) = &draw.bind else {
        return false;
    };
    let opening = &out[opening_idx];
    // The pipeline is fixed to the attachment formats of the pass it
    // was made for, so the bind this list needs is the one for *this*
    // pass -- the remembered command is right only when the formats
    // agree (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`).
    let made = if submission {
        super::vulkan::bind_in_at_submission(draw, shaders, opening, once)
    } else {
        super::vulkan::bind_in(draw, shaders, opening)
    };
    if made.is_none()
        && let Command::BindPipeline { pipeline, .. } = bind
        && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
    {
        super::unbound::note("pass_open", draw, shaders, false);
    }
    let waiting = matches!(opening, Command::BeginTarget { .. });
    let target_shape = match opening {
        Command::BeginTarget { color, depth, .. } => Some((color.len(), depth.is_some())),
        _ => None,
    };
    // P1 (`VICTORY_DESC_HEAP=1`): the title's descriptor heap, bound once per
    // pass. Vulkan's heap binding is command-buffer state like a pipeline, so
    // it has to be re-bound wherever the buffer's state is re-established —
    // which is exactly here. `bind_command` answers `None` unless the run
    // opened a mirror, so today's path emits nothing.
    if let Some(heaps) = victory_vulkan::desc_heap::bind_command() {
        out.push(heaps);
    }
    // With async compilation, `made` is also `None` while this pass's
    // pipeline is still being made. The remembered bind may have been made
    // for another pass's attachment formats, and submitting it here would
    // draw through that incompatible pipeline. As with a pending bind, use
    // no pipeline and let the next submission retry the pass-correct one.
    let put = made.unwrap_or_else(|| {
        if waiting {
            Command::unbind(victory_vulkan::stream::handles::graphics())
        } else {
            bind.clone()
        }
    });
    let bound = !null_bind(&put, victory_vulkan::stream::handles::graphics());
    out.push(put);
    // And the descriptor sets that bind belongs with: a pipeline
    // without them is `-08600`. Prefer this stream's own last graphics sets
    // so we never stomp them with another concurrently-recording list's slice.
    if let Some(sets) = stream_sets.or_else(super::vulkan::sets_command) {
        out.push(sets);
    }
    // The mask this list's draws leave pixels out by, for a twin that reads it (zero without one).
    if let Some(quad) = super::quad_mask::push_command(draw.quad_bits) {
        out.push(quad);
    }
    // The dynamic state the pipeline leaves to the list, for *this* pass:
    // topology, vertex input, blend, depth and stencil. The whole block, not
    // a change: whatever the stream set before is not this pass's to assume.
    match target_shape {
        Some((colors, has_depth)) => {
            super::dynamic::push_block_in(draw, colors, has_depth, out);
        }
        None => {
            super::dynamic::push_block(draw, out);
        }
    }
    // Without the vertex and index binds the list that draws is
    // `VUID-vkCmdDraw-None-04007`.
    if let Some(vertex) = &draw.vertex {
        out.push(vertex.clone());
    }
    if let Some(index) = &draw.index {
        out.push(index.clone());
    }
    bound
}

/// What goes in after the command `opening`, which opens a pass, for the list
/// state `draw` held there.
#[cfg(test)]
fn at_opening(
    draw: &State,
    opening: &Command,
    submission: bool,
    stream_sets: Option<&Command>,
) -> SmallVec<[Command; 16]> {
    let mut out = Vec::with_capacity(17);
    out.push(opening.clone());
    append_at_opening(&mut out, 0, draw, submission, stream_sets.cloned(), false);
    out.into_iter().skip(1).collect()
}

/// What the submission found where a list's own draw state was missing.
///
/// D3D12 state belongs to the list: a fresh list has no pipeline, and a draw
/// recorded before the first bind is invalid. Nothing here fills the gap from
/// another list or from the list's final state; the draws are refused where
/// Vulkan records them (`command::issued`: asked vs issued) and counted here.
pub(crate) mod edges {
    use std::sync::atomic::{AtomicU64, Ordering};

    use victory_vulkan::stream::{Command, Stream};

    static LISTS: AtomicU64 = AtomicU64::new(0);
    static LIST_DRAWS: AtomicU64 = AtomicU64::new(0);
    static OPENINGS: AtomicU64 = AtomicU64::new(0);
    static UNMATCHED: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn is_draw(command: &Command) -> bool {
        matches!(
            command,
            Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect { .. }
                | Command::DrawIndexedIndirect { .. }
                | Command::DrawIndirectCount { .. }
                | Command::DrawIndexedIndirectCount { .. }
                | Command::MultiDraw { .. }
                | Command::MultiDrawIndexed { .. }
                | Command::DrawMeshTasks { .. }
                | Command::DrawMeshTasksIndirect { .. }
                | Command::DrawMeshTasksIndirectCount { .. }
        )
    }

    /// `(lists, draws in them, openings, unmatched lists)` so far.
    pub(crate) fn totals() -> [u64; 4] {
        [&LISTS, &LIST_DRAWS, &OPENINGS, &UNMATCHED].map(|c| c.load(Ordering::Relaxed))
    }

    fn say(counter: &AtomicU64, what: &str) {
        let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(n, totals = ?totals(), "{what}");
        }
    }

    /// A submitted list that set no pipeline between its `Reset` and now. An
    /// empty or copy-only list is nothing to say; one that draws has its
    /// draws refused.
    pub(crate) fn list_without_pipeline(stream: &Stream) {
        let draws = stream.commands().iter().filter(|c| is_draw(c)).count() as u64;
        if draws > 0 {
            LIST_DRAWS.fetch_add(draws, Ordering::Relaxed);
            say(&LISTS, "a list drew without ever setting a pipeline: its draws are dropped");
        }
    }

    /// A pass opened with no pipeline set on its list at that moment.
    pub(crate) fn opening_without_pipeline() {
        say(&OPENINGS, "a pass opened with no pipeline set: it starts without one");
    }

    /// Multiple pass openings on a list whose openings all had no pipeline set.
    pub(crate) fn openings_without_pipeline(count: u64) {
        if count == 0 {
            return;
        }
        let prev = OPENINGS.fetch_add(count, Ordering::Relaxed);
        let next = prev + count;
        if prev < 8 || next.is_power_of_two() || prev.leading_zeros() != next.leading_zeros() {
            tracing::warn!(
                n = next,
                totals = ?totals(),
                "a pass opened with no pipeline set: it starts without one"
            );
        }
    }

    /// A list whose pass-open records and stream openings differ in number.
    pub(crate) fn unmatched() {
        say(&UNMATCHED, "a list's pass-open records and its stream's openings differ: its final state is used");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw() -> Command {
        Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
    }

    fn target() -> Command {
        Command::BeginTarget {
            color: vec![(Default::default(), Default::default(), Default::default())],
            depth: None,
            extent: Default::default(),
            clear: [0.0; 4],
        }
    }

    #[test]
    fn an_unmade_pass_bind_does_not_reuse_another_pass_pipeline() {
        let _serial = crate::test_serial::lock();
        use std::sync::Arc;
        use ash::vk::Handle as _;
        use victory_vulkan::stream::handles::{graphics, pipeline_raw};

        let stale = Command::BindPipeline {
            point: graphics(),
            pipeline: ash::vk::Pipeline::from_raw(1),
            layout: Default::default(),
        };
        let draw = State {
            bind: Some((stale, Arc::default())),
            ..State::default()
        };
        let put = at_opening(&draw, &target(), false, None);
        let Command::BindPipeline { pipeline, .. } = put[0] else {
            panic!("a pass starts with its pipeline bind");
        };
        // Async compilation answers None for empty shaders before it can
        // touch a device. The old fallback sent the non-null stale pipeline.
        assert_eq!(pipeline_raw(pipeline), 0);
    }

    #[test]
    fn a_list_without_a_pipeline_counts_its_draws_and_an_empty_one_nothing() {
        let _serial = crate::test_serial::lock();
        let before = edges::totals();
        edges::list_without_pipeline(&Stream::from_commands(Vec::new()));
        assert_eq!(edges::totals(), before);
        edges::list_without_pipeline(&Stream::from_commands(vec![draw(), draw()]));
        let after = edges::totals();
        assert_eq!(after[0], before[0] + 1);
        assert_eq!(after[1], before[1] + 2);
    }

    /// Draws under a bind that came to no pipeline are named with their programs, target and frame.
    #[test]
    fn a_lost_draw_is_named_and_one_with_a_pipeline_is_not() {
        let _serial = crate::test_serial::lock();
        use std::sync::Arc;
        use ash::vk::Handle as _;
        use victory_vulkan::stream::handles::graphics;
        let bind = |raw| Command::BindPipeline { point: graphics(), pipeline: ash::vk::Pipeline::from_raw(raw), layout: Default::default() };
        let state = State { bind: Some((bind(0), Arc::default())), ..State::default() };
        let fake_list = 0x5520usize as crate::object::This;
        crate::pipeline::draw_state::edit(fake_list, |s| *s = state.clone());
        crate::pipeline::draw_state::note_pass_open(fake_list);
        let own = crate::pipeline::draw_state::snapshot(fake_list);
        crate::pipeline::draw_state::reset(fake_list);
        once_draw::test_forget();
        let mut opening = target();
        let Command::BeginTarget { color, extent, .. } = &mut opening else { unreachable!() };
        color[0].0 = ash::vk::Image::from_raw(0x5520);
        *extent = ash::vk::Extent2D { width: 512, height: 256 };
        let mesh = Command::DrawMeshTasks { x: 1, y: 1, z: 1 };
        // Two draws under the opening's bind, one under a null bind, one under a pipeline.
        let stream = Stream::from_commands(vec![opening, draw(), mesh, bind(0), draw(), bind(9), draw(), Command::EndRendering]);
        passes(stream, &own, &[Arc::new(state)]);
        let named: Vec<_> = once_draw::test_named().into_iter().filter(|(k, _)| k.starts_with("lost_draw.at.")).collect();
        assert_eq!(named, [(format!("lost_draw.at..512x256.f{}.once", crate::frame::current()), 3)]);
        once_draw::test_forget();
    }

    #[test]
    fn a_stream_without_state_is_left_as_it_is() {
        let _serial = crate::test_serial::lock();
        let stream = Stream::from_commands(vec![draw()]);
        assert_eq!(passes(stream, &Draw::default(), &[]).len(), 1);
    }

    #[test]
    fn stream_without_pass_openings_is_noop_even_with_nulls() {
        let _serial = crate::test_serial::lock();
        use std::sync::Arc;
        use ash::vk::Handle as _;
        use victory_vulkan::stream::handles::graphics;

        let null_bind = Command::BindPipeline {
            point: graphics(),
            pipeline: ash::vk::Pipeline::from_raw(0),
            layout: Default::default(),
        };
        let state = State {
            bind: Some((
                Command::BindPipeline {
                    point: graphics(),
                    pipeline: ash::vk::Pipeline::from_raw(1),
                    layout: Default::default(),
                },
                Arc::default(),
            )),
            ..State::default()
        };
        // Seed list state with a bound pipeline using draw_state helpers.
        let fake_list = 0x5500usize as crate::object::This;
        crate::pipeline::draw_state::edit(fake_list, |s| *s = state.clone());
        let draw_state = crate::pipeline::draw_state::snapshot(fake_list);
        crate::pipeline::draw_state::reset(fake_list);

        let before_unmatched = edges::totals()[3];
        let stream = Stream::from_commands(vec![draw(), null_bind]);
        let ptr_before = stream.commands().as_ptr();
        let out = passes(stream, &draw_state, &[Arc::new(state)]);
        assert_eq!(out.commands().as_ptr(), ptr_before, "zero-copy no-op");
        assert_eq!(out.len(), 2);
        assert_eq!(edges::totals()[3], before_unmatched);
    }

    #[test]
    fn all_empty_openings_fast_path_counts_and_skips_copy() {
        let _serial = crate::test_serial::lock();
        use std::sync::Arc;
        use ash::vk::Handle as _;
        use victory_vulkan::stream::handles::graphics;

        let fake_list = 0x5508usize as crate::object::This;
        // Two openings with no pipeline set, then bind a pipeline at end.
        crate::pipeline::draw_state::note_pass_open(fake_list);
        crate::pipeline::draw_state::note_pass_open(fake_list);
        crate::pipeline::draw_state::edit(fake_list, |s| {
            s.bind = Some((
                Command::BindPipeline {
                    point: graphics(),
                    pipeline: ash::vk::Pipeline::from_raw(1),
                    layout: Default::default(),
                },
                Arc::default(),
            ));
        });
        let draw_state = crate::pipeline::draw_state::snapshot(fake_list);
        crate::pipeline::draw_state::reset(fake_list);

        let before_openings = edges::totals()[2];
        let stream = Stream::from_commands(vec![target(), Command::EndRendering, target()]);
        let ptr_before = stream.commands().as_ptr();
        let out = passes(stream, &draw_state, &[]);
        assert_eq!(out.commands().as_ptr(), ptr_before, "zero-copy no-op");
        assert_eq!(out.len(), 3);
        assert_eq!(edges::totals()[2], before_openings + 2);
    }

    #[test]
    fn passes_reinjects_latest_graphics_sets_at_each_opening_without_compute_pollution() {
        let _serial = crate::test_serial::lock();
        use std::sync::Arc;
        use ash::vk::Handle as _;
        use victory_vulkan::stream::handles::{compute, graphics};

        let fake_list = 0x5510usize as crate::object::This;
        let bind_cmd = Command::BindPipeline {
            point: graphics(),
            pipeline: ash::vk::Pipeline::from_raw(1),
            layout: Default::default(),
        };
        crate::pipeline::draw_state::edit(fake_list, |s| {
            s.bind = Some((bind_cmd.clone(), Arc::default()));
        });
        crate::pipeline::draw_state::note_pass_open(fake_list);
        crate::pipeline::draw_state::note_pass_open(fake_list);
        let draw_state = crate::pipeline::draw_state::snapshot(fake_list);
        crate::pipeline::draw_state::reset(fake_list);

        let gfx_sets_1 = Command::BindDescriptorSets {
            point: graphics(),
            layout: Default::default(),
            first_set: 0,
            sets: vec![],
            dynamic_offsets: vec![512],
        };
        let gfx_sets_2 = Command::BindDescriptorSets {
            point: graphics(),
            layout: Default::default(),
            first_set: 0,
            sets: vec![],
            dynamic_offsets: vec![1024],
        };
        let cmp_sets = Command::BindDescriptorSets {
            point: compute(),
            layout: Default::default(),
            first_set: 0,
            sets: vec![],
            dynamic_offsets: vec![9999],
        };
        let list = vec![
            gfx_sets_1,
            gfx_sets_2,
            cmp_sets,
            target(),
            draw(),
            Command::EndRendering,
            target(),
        ];
        // Recorded, it knows where its passes are, and so does the result; the commands are the same.
        let mut recorded = Stream::new();
        recorded.extend(list.iter().cloned());
        let recorded = passes(recorded, &draw_state, &[]);
        assert_eq!(recorded.index(), Some(&victory_vulkan::stream::Index::of(recorded.commands())));
        let out = passes(Stream::from_commands(list), &draw_state, &[]);
        assert!(out.commands().iter().map(Command::name).eq(recorded.commands().iter().map(Command::name)));
        let injected_offsets: Vec<u32> = out
            .commands()
            .iter()
            .skip(3) // skip original gfx_sets_1, gfx_sets_2, cmp_sets
            .filter_map(|c| match c {
                Command::BindDescriptorSets { point, dynamic_offsets, .. }
                    if *point == graphics() =>
                {
                    dynamic_offsets.first().copied()
                }
                _ => None,
            })
            .collect();
        assert_eq!(injected_offsets, vec![1024, 1024]);
    }
}
