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
        edges::openings_without_pipeline(openings as u64, edges::draws_without_pipeline(stream.commands()));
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
    let mut unbound_open = false;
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
        if unbound_open && edges::is_draw(&command) {
            edges::warn_opening_drew();
            unbound_open = false;
        }
        let mut missing = None;
        let inject_state = if is_opening {
            let at = if per_open { &*draw.opens[opened] } else { &**draw };
            opened += 1;
            if at.bind.is_none() {
                edges::opening_without_pipeline();
                unbound_open = true;
                None
            } else {
                unbound_open = false;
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
            unbound_open = false;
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
            unbound_open = false;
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

    /// Whether any draw appears after a pass opening before a graphics bind.
    pub(crate) fn draws_without_pipeline(commands: &[Command]) -> bool {
        let gfx = victory_vulkan::stream::handles::graphics();
        let mut unbound = false;
        for c in commands {
            if super::opens_pass(c) {
                unbound = true;
            } else if matches!(c, Command::EndRendering) {
                unbound = false;
            } else if matches!(c, Command::BindPipeline { point, pipeline, .. } if *point == gfx && victory_vulkan::stream::handles::pipeline_raw(*pipeline) != 0) {
                unbound = false;
            } else if unbound && is_draw(c) {
                return true;
            }
        }
        false
    }

    pub(crate) fn warn_opening_drew() {
        tracing::warn!(totals = ?totals(), "a pass opened with no pipeline set and drew before binding one");
    }

    /// A pass opened with no pipeline set on its list at that moment (valid in D3D12
    /// when `SetPipelineState` precedes the first draw, so WARN fires only if a draw runs).
    pub(crate) fn opening_without_pipeline() {
        let n = OPENINGS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::debug!(n, totals = ?totals(), "a pass opened with no pipeline set (waiting for SetPipelineState)");
        }
    }

    /// Multiple pass openings on a list whose openings all had no pipeline set.
    pub(crate) fn openings_without_pipeline(count: u64, drew: bool) {
        if count == 0 {
            return;
        }
        let prev = OPENINGS.fetch_add(count, Ordering::Relaxed);
        let next = prev + count;
        if drew {
            tracing::warn!(n = next, totals = ?totals(), "a pass opened with no pipeline set and drew before binding one");
        } else if prev < 8 || next.is_power_of_two() || prev.leading_zeros() != next.leading_zeros() {
            tracing::debug!(n = next, totals = ?totals(), "a pass opened with no pipeline set (no draw before bind)");
        }
    }

    /// A list whose pass-open records and stream openings differ in number.
    pub(crate) fn unmatched() {
        say(&UNMATCHED, "a list's pass-open records and its stream's openings differ: its final state is used");
    }
}

#[cfg(test)]
#[path = "inject_tests.rs"]
mod tests;
