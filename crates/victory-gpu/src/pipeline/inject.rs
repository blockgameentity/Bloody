//! A submitted list's own draw state, put in force at the top of each of its
//! passes.

use smallvec::SmallVec;
use victory_vulkan::stream::{Command, Stream};

use super::draw_state::{Draw, State};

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
pub(crate) fn passes(stream: Stream, draw: &Draw, nulls: &[std::sync::Arc<State>]) -> Stream {
    crate::probe!("inject_passes");
    if draw.bind.is_none() {
        return stream;
    }
    let openings = stream.commands().iter().filter(|c| opens_pass(c)).count();
    if openings == 0 && nulls.is_empty() {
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
    }
    let mut opened = 0usize;
    let mut null = 0usize;
    let mut last_graphics_sets: Option<Command> = None;
    let graphics_point = victory_vulkan::stream::handles::graphics();
    // The formats of the pass a recorded null bind belongs to. A title often
    // binds after `BeginTarget`, so the following command is not the opening.
    let mut current_opening: Option<Command> = None;
    let commands = stream.into_commands();
    // Up to sixteen commands follow each opening: bind, sets, the dynamic block, vertex, index.
    let mut with = Vec::with_capacity(commands.len() + openings * 16);
    for command in commands {
        match &command {
            Command::PushDescriptorBuffer { point, .. }
            | Command::BindDescriptorSets { point, .. }
                if *point == graphics_point =>
            {
                last_graphics_sets = Some(command.clone());
            }
            _ => {}
        }
        let put: SmallVec<[Command; 16]> = if opens_pass(&command) {
            let at = if per_open { &*draw.opens[opened] } else { &**draw };
            opened += 1;
            if at.bind.is_none() {
                edges::opening_without_pipeline();
                SmallVec::new()
            } else {
                at_opening(at, &command, true, last_graphics_sets.as_ref())
            }
        } else {
            SmallVec::new()
        };
        let replace = if null_bind(&command) {
            let original = nulls.get(null).and_then(|state| {
                let (_, shaders) = state.bind.as_ref()?;
                let opening = current_opening.as_ref()?;
                super::vulkan::bind_in_at_submission(state, shaders, opening)
            });
            null += 1;
            original
        } else {
            None
        };
        if opens_pass(&command) {
            current_opening = Some(command.clone());
        } else if matches!(command, Command::EndRendering) {
            current_opening = None;
        }
        with.push(replace.unwrap_or(command));
        with.extend(put);
    }
    Stream::from_commands(with)
}

fn null_bind(command: &Command) -> bool {
    matches!(
        command,
        Command::BindPipeline { point, pipeline, .. }
            if *point == victory_vulkan::stream::handles::graphics()
                && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
    )
}

/// What goes in after the command `opening`, which opens a pass, for the list
/// state `draw` held there.
fn at_opening(
    draw: &State,
    opening: &Command,
    submission: bool,
    stream_sets: Option<&Command>,
) -> SmallVec<[Command; 16]> {
    let mut put = SmallVec::new();
    let Some((bind, shaders)) = &draw.bind else {
        return put;
    };
    // The pipeline is fixed to the attachment formats of the pass it
    // was made for, so the bind this list needs is the one for *this*
    // pass -- the remembered command is right only when the formats
    // agree (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`).
    let made = if submission {
        super::vulkan::bind_in_at_submission(draw, shaders, opening)
    } else {
        super::vulkan::bind_in(draw, shaders, opening)
    };
    if made.is_none()
        && let Command::BindPipeline { pipeline, .. } = bind
        && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
    {
        super::unbound::note("pass_open", draw, shaders, false);
    }
    // P1 (`VICTORY_DESC_HEAP=1`): the title's descriptor heap, bound once per
    // pass. Vulkan's heap binding is command-buffer state like a pipeline, so
    // it has to be re-bound wherever the buffer's state is re-established —
    // which is exactly here. `bind_command` answers `None` unless the run
    // opened a mirror, so today's path emits nothing.
    if let Some(heaps) = victory_vulkan::desc_heap::bind_command() {
        put.push(heaps);
    }
    // With async compilation, `made` is also `None` while this pass's
    // pipeline is still being made. The remembered bind may have been made
    // for another pass's attachment formats, and submitting it here would
    // draw through that incompatible pipeline. As with a pending bind, use
    // no pipeline and let the next submission retry the pass-correct one.
    let waiting = matches!(opening, Command::BeginTarget { .. });
    put.push(made.unwrap_or_else(|| {
        if waiting {
            Command::unbind(victory_vulkan::stream::handles::graphics())
        } else {
            bind.clone()
        }
    }));
    // And the descriptor sets that bind belongs with: a pipeline
    // without them is `-08600`. Prefer this stream's own last graphics sets
    // so we never stomp them with another concurrently-recording list's slice.
    if let Some(sets) = stream_sets.cloned().or_else(super::vulkan::sets_command) {
        put.push(sets);
    }
    // The dynamic state the pipeline leaves to the list, for *this* pass:
    // topology, vertex input, blend, depth and stencil. The whole block, not
    // a change: whatever the stream set before is not this pass's to assume.
    let block = match opening {
        Command::BeginTarget { color, depth, .. } => super::dynamic::block_in(draw, color.len(), depth.is_some()),
        _ => super::dynamic::block(draw),
    };
    if let Some(block) = block {
        put.extend(super::dynamic::commands(&block));
    }
    // Without the vertex and index binds the list that draws is
    // `VUID-vkCmdDraw-None-04007`.
    if let Some(vertex) = &draw.vertex {
        put.push(vertex.clone());
    }
    if let Some(index) = &draw.index {
        put.push(index.clone());
    }
    put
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

    fn is_draw(command: &Command) -> bool {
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

    #[test]
    fn a_stream_without_state_is_left_as_it_is() {
        let _serial = crate::test_serial::lock();
        let stream = Stream::from_commands(vec![draw()]);
        assert_eq!(passes(stream, &Draw::default(), &[]).len(), 1);
    }
}
