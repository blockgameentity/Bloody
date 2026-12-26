//! What the stencil walk reads out of a command that names no image.

use ash::vk;
use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::stream::Command;

/// The dynamic stencil state of a command list. `None`: not set in it, so anything.
#[derive(Default)]
pub(super) struct Stencil {
    test: Option<bool>,
    write_mask: Option<u32>,
    /// Front and back: every operation is `KEEP`.
    keeps: [Option<bool>; 2],
}

impl Stencil {
    pub(super) fn note(&mut self, command: &Command) {
        let Command::Dynamic(state) = command else { return };
        match state {
            DynamicState::StencilTest(on) => self.test = Some(*on),
            DynamicState::StencilWriteMask(mask) => self.write_mask = Some(*mask),
            DynamicState::StencilOp { faces, fail, pass, depth_fail, .. } => {
                let keeps = [fail, pass, depth_fail].iter().all(|op| **op == vk::StencilOp::KEEP);
                for (at, face) in [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK].into_iter().enumerate() {
                    if faces.contains(face) {
                        self.keeps[at] = Some(keeps);
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn tests(&self) -> bool {
        self.test != Some(false)
    }

    pub(super) fn writes(&self) -> bool {
        self.tests() && self.write_mask.is_none_or(|m| m & 0xff != 0) && self.keeps != [Some(true); 2]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Draw,
    /// Sets state; samples nothing and ends no pass.
    State,
    Other,
}

pub(super) fn kind(c: &Command) -> Kind {
    match c {
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasks { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. } => Kind::Draw,
        Command::BindPipeline { .. }
        | Command::PushConstants { .. }
        | Command::BindHeaps(_)
        | Command::SetDescriptorOffsets { .. }
        | Command::BindDescriptorSets { .. }
        | Command::PushDescriptorBuffer { .. }
        | Command::SetViewport(_)
        | Command::SetScissor(_)
        | Command::SetStencilReference(_)
        | Command::Dynamic(_)
        | Command::BindVertexBuffers { .. }
        | Command::BindIndexBuffer { .. }
        | Command::DispatchHint(_)
        | Command::WriteTimestamp { .. }
        // The end itself samples nothing; what follows it gets the copy, outside the pass.
        | Command::EndRendering
        // Clears of the open pass's attachments: a copy between them and its draws would split it.
        | Command::ClearTarget { .. } => Kind::State,
        _ => Kind::Other,
    }
}
