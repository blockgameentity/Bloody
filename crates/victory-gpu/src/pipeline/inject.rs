//! A submitted list's own draw state, put in force at the top of each of its
//! passes.

use victory_vulkan::stream::{Command, Stream};

use super::draw_state::Draw;

fn opens_pass(command: &Command) -> bool {
    command.name() == "begin_target" || command.name() == "begin_rendering"
}

/// `stream` with the pipeline, descriptor sets, and vertex and index binds that
/// `draw` (the state of the list `stream` was recorded on) holds, inserted
/// after each command that opens a pass.
///
/// Vulkan's state is per command buffer and a pass may open before the title
/// has bound anything on the list; the submission is the last place that can
/// still change the buffer.
pub(crate) fn passes(stream: Stream, draw: &Draw) -> Stream {
    crate::probe!("inject_passes");
    let Some((bind, shaders)) = &draw.bind else {
        return stream;
    };
    if !stream.commands().iter().any(opens_pass) {
        return stream;
    }
    let mut with = Stream::new();
    // The state at each opening, when this list recorded one per opening: a
    // title binds its pipeline and vertex buffers and *then* opens the pass it
    // draws them in, so the list's final state (the last draw's) is the wrong
    // one for the first draws of every pass. Measured: the cached-glyph rect
    // draws (vertex stride 20) ran under the composite's pipeline and vertex
    // buffer (stride 24) and drew nothing.
    let openings = stream.commands().iter().filter(|c| opens_pass(c)).count();
    let per_open = draw.opens.len() == openings;
    let mut opened = 0usize;
    for command in stream.commands() {
        with.push(command.clone());
        if opens_pass(command) {
            let at = per_open.then(|| &draw.opens[opened]).filter(|at| at.bind.is_some());
            opened += 1;
            let draw = at.unwrap_or(draw);
            let Some((bind, shaders)) = &draw.bind else {
                continue;
            };
            // The pipeline is fixed to the attachment formats of the pass it
            // was made for, so the bind this list needs is the one for *this*
            // pass -- the remembered command is right only when the formats
            // agree (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`).
            let made = super::vulkan::bind_in(draw, shaders, command);
            if made.is_none()
                && let Command::BindPipeline { pipeline, .. } = bind
                && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
            {
                super::unbound::note("pass_open", draw, shaders, false);
            }
            with.push(made.unwrap_or_else(|| bind.clone()));
            // And the descriptor sets that bind belongs with: a pipeline
            // without them is `-08600`.
            if let Some(sets) = super::vulkan::sets_command() {
                with.push(sets);
            }
            // Without the vertex and index binds the list that draws is
            // `VUID-vkCmdDraw-None-04007`.
            if let Some(vertex) = &draw.vertex {
                with.push(vertex.clone());
            }
            if let Some(index) = &draw.index {
                with.push(index.clone());
            }
        }
    }
    with
}
