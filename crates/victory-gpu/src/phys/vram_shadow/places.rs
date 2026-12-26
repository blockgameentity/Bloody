//! The `(buffer, offset)` places by which a recorded command names title memory, by number.
//!
//! Indirect commands: 0 = the arguments, 1 = the count word. Copies: 0 = from, 1 = to. An index buffer: 0.
//! A vertex bind names no length, so it cannot be checked against the shadow's end, and is left alone.

use victory_vulkan::stream::{Command, handles};

use super::args::Place;

/// The bytes the command names at its places, where it says so (indirect commands do not).
pub(super) fn size(command: &Command) -> Option<u64> {
    match command {
        Command::CopyBuffer { size, .. } | Command::BindIndexBuffer { size, .. } => Some(*size),
        _ => None,
    }
}

pub(super) fn place(command: &Command, which: u8) -> Option<Place> {
    let (buffer, offset) = match (command, which) {
        (Command::DrawIndirect { buffer, offset, .. }, 0)
        | (Command::DrawIndexedIndirect { buffer, offset, .. }, 0)
        | (Command::DrawMeshTasksIndirect { buffer, offset, .. }, 0)
        | (Command::DispatchIndirect { buffer, offset }, 0)
        | (Command::DrawIndirectCount { buffer, offset, .. }, 0)
        | (Command::DrawIndexedIndirectCount { buffer, offset, .. }, 0)
        | (Command::DrawMeshTasksIndirectCount { buffer, offset, .. }, 0)
        | (Command::BindIndexBuffer { buffer, offset, .. }, 0) => (buffer, offset),
        (Command::DrawIndirectCount { count_buffer, count_offset, .. }, 1)
        | (Command::DrawIndexedIndirectCount { count_buffer, count_offset, .. }, 1)
        | (Command::DrawMeshTasksIndirectCount { count_buffer, count_offset, .. }, 1) => (count_buffer, count_offset),
        (Command::CopyBuffer { src, src_offset, .. }, 0) => (src, src_offset),
        (Command::CopyBuffer { dst, dst_offset, .. }, 1) => (dst, dst_offset),
        _ => return None,
    };
    Some((handles::buffer_raw(*buffer), *offset))
}

/// Whether the command has that place; it names `to` from now on.
pub(super) fn set_place(command: &mut Command, which: u8, to: Place) -> bool {
    let to = (handles::buffer(to.0), to.1);
    let (buffer, offset) = match (command, which) {
        (Command::DrawIndirect { buffer, offset, .. }, 0)
        | (Command::DrawIndexedIndirect { buffer, offset, .. }, 0)
        | (Command::DrawMeshTasksIndirect { buffer, offset, .. }, 0)
        | (Command::DispatchIndirect { buffer, offset }, 0)
        | (Command::DrawIndirectCount { buffer, offset, .. }, 0)
        | (Command::DrawIndexedIndirectCount { buffer, offset, .. }, 0)
        | (Command::DrawMeshTasksIndirectCount { buffer, offset, .. }, 0)
        | (Command::BindIndexBuffer { buffer, offset, .. }, 0) => (buffer, offset),
        (Command::DrawIndirectCount { count_buffer, count_offset, .. }, 1)
        | (Command::DrawIndexedIndirectCount { count_buffer, count_offset, .. }, 1)
        | (Command::DrawMeshTasksIndirectCount { count_buffer, count_offset, .. }, 1) => (count_buffer, count_offset),
        (Command::CopyBuffer { src, src_offset, .. }, 0) => (src, src_offset),
        (Command::CopyBuffer { dst, dst_offset, .. }, 1) => (dst, dst_offset),
        _ => return false,
    };
    (*buffer, *offset) = to;
    true
}
