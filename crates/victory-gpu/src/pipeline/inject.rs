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
    let Some((bind, shaders)) = &draw.bind else {
        return stream;
    };
    if !stream.commands().iter().any(opens_pass) {
        return stream;
    }
    let mut with = Stream::new();
    for command in stream.commands() {
        with.push(command.clone());
        if opens_pass(command) {
            // The pipeline is fixed to the attachment formats of the pass it
            // was made for, so the bind this list needs is the one for *this*
            // pass -- the remembered command is right only when the formats
            // agree (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`).
            with.push(
                super::vulkan::bind_in(draw, shaders, command).unwrap_or_else(|| bind.clone()),
            );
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
