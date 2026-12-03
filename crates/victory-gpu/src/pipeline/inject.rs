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
pub(crate) fn passes(stream: Stream, draw: &Draw) -> Stream {
    crate::probe!("inject_passes");
    if draw.bind.is_none() {
        return stream;
    }
    let openings = stream.commands().iter().filter(|c| opens_pass(c)).count();
    if openings == 0 {
        return stream;
    }
    // The state at each opening, when this list recorded one per opening: a
    // title binds its pipeline and vertex buffers and *then* opens the pass it
    // draws them in, so the list's final state (the last draw's) is the wrong
    // one for the first draws of every pass. Measured: the cached-glyph rect
    // draws (vertex stride 20) ran under the composite's pipeline and vertex
    // buffer (stride 24) and drew nothing.
    let per_open = draw.opens.len() == openings;
    let mut opened = 0usize;
    let commands = stream.into_commands();
    // Up to sixteen commands follow each opening: bind, sets, the dynamic block, vertex, index.
    let mut with = Vec::with_capacity(commands.len() + openings * 16);
    for command in commands {
        let put: SmallVec<[Command; 16]> = if opens_pass(&command) {
            let at = per_open.then(|| &*draw.opens[opened]).filter(|at| at.bind.is_some());
            opened += 1;
            at_opening(at.unwrap_or(draw), &command)
        } else {
            SmallVec::new()
        };
        with.push(command);
        with.extend(put);
    }
    Stream::from_commands(with)
}

/// What goes in after the command `opening`, which opens a pass, for the list
/// state `draw` held there.
fn at_opening(draw: &State, opening: &Command) -> SmallVec<[Command; 16]> {
    let mut put = SmallVec::new();
    let Some((bind, shaders)) = &draw.bind else {
        return put;
    };
    // The pipeline is fixed to the attachment formats of the pass it
    // was made for, so the bind this list needs is the one for *this*
    // pass -- the remembered command is right only when the formats
    // agree (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`).
    let made = super::vulkan::bind_in(draw, shaders, opening);
    if made.is_none()
        && let Command::BindPipeline { pipeline, .. } = bind
        && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
    {
        super::unbound::note("pass_open", draw, shaders, false);
    }
    put.push(made.unwrap_or_else(|| bind.clone()));
    // And the descriptor sets that bind belongs with: a pipeline
    // without them is `-08600`.
    if let Some(sets) = super::vulkan::sets_command() {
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
