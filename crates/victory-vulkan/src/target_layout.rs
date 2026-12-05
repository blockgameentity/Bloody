//! Where each of a title's render targets was left, so the next pass over it
//! can keep what it holds.
//!
//! A console title draws into one target in several passes, with passes on
//! other targets between them, and clears a target only when it says so
//! (`ClearRenderTargetView`, `ClearDepthStencilView`). Opening every pass with
//! a clear from `UNDEFINED` threw away what the earlier passes drew: the legal
//! screen's heading, menu and half the letters of its text were drawn in one
//! pass and wiped by the next one over the same target. A pass now loads the
//! target from the layout recorded here, and clears only a target that has
//! never been written (nothing to keep) or that the title cleared.
//!
//! Recorded when commands are recorded, which is in submission order for the
//! lists of one queue.

use std::collections::HashMap;
use std::sync::LazyLock;

use ash::vk;
use ash::vk::Handle;
use parking_lot::Mutex;

static LAYOUTS: LazyLock<Mutex<HashMap<u64, vk::ImageLayout>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The layout `image` was left in, or `UNDEFINED` for one never written.
pub fn get(image: vk::Image) -> vk::ImageLayout {
    LAYOUTS
        .lock()
        .get(&image.as_raw())
        .copied()
        .unwrap_or(vk::ImageLayout::UNDEFINED)
}

/// `image` is now in `layout`.
pub fn set(image: vk::Image, layout: vk::ImageLayout) {
    LAYOUTS.lock().insert(image.as_raw(), layout);
}

/// `image` is gone: a new image may get its handle, and starts undefined.
pub fn forget(image: vk::Image) {
    LAYOUTS.lock().remove(&image.as_raw());
}

/// What a pass does with an attachment found in `layout`: keep it, or clear
/// one that holds nothing yet.
pub fn load_op(layout: vk::ImageLayout) -> vk::AttachmentLoadOp {
    if layout == vk::ImageLayout::GENERAL {
        vk::AttachmentLoadOp::LOAD
    } else {
        vk::AttachmentLoadOp::CLEAR
    }
}

/// What a title clear writes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClearValue {
    Color([f32; 4]),
    /// `ClearDepthStencilView`: the planes its flags named.
    DepthStencil {
        depth: Option<f32>,
        stencil: Option<u8>,
    },
}

/// The pass open while a stream is replayed: its attachments, so a clear of
/// one of them happens inside it.
#[derive(Default)]
pub struct OpenPass {
    pub color: Vec<(vk::Image, vk::Format)>,
    pub depth: Option<(vk::Image, vk::Format)>,
    pub extent: vk::Extent2D,
}

impl OpenPass {
    /// Whether a clear of `image` with `value` falls on one of the pass's
    /// own attachments, and so can be done inside it.
    pub fn holds(&self, image: vk::Image, value: ClearValue) -> bool {
        match value {
            ClearValue::Color(_) => self.color.iter().any(|(i, _)| *i == image),
            ClearValue::DepthStencil { .. } => self.depth.is_some_and(|(i, _)| i == image),
        }
    }

    /// The colour attachments, done with: to `GENERAL` (what a sample, a
    /// copy, a readback or the next pass expects), recorded so.
    pub fn close(&mut self, commands: &crate::command::CommandBuffer<'_>) {
        if self.color.is_empty() {
            self.depth = None;
            return;
        }
        let barriers: Vec<crate::command::Barrier> = self
            .color
            .drain(..)
            .map(|(image, format)| {
                set(image, vk::ImageLayout::GENERAL);
                crate::command::Barrier::Image {
                    image,
                    aspect: crate::format::aspect(format),
                    from: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    to: vk::ImageLayout::GENERAL,
                    src: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ
                        | vk::AccessFlags2::TRANSFER_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                }
            })
            .collect();
        self.depth = None;
        if crate::bisect::barriers_enabled() {
            commands.barrier(&barriers);
        }
    }
}

/// Records a title clear of `image`: inside `open` when the image is one of
/// its attachments, else outside a pass as a transfer clear in `GENERAL`.
pub fn record_clear(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    open: &OpenPass,
) {
    let aspect_of = |depth: Option<f32>, stencil: Option<u8>| {
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some()
            && crate::format::aspect(format).contains(vk::ImageAspectFlags::STENCIL)
        {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        aspect
    };
    if commands.pass_is_open() {
        let attachment = match value {
            ClearValue::Color(color) => {
                open.color
                    .iter()
                    .position(|(i, _)| *i == image)
                    .map(|index| vk::ClearAttachment {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        color_attachment: index as u32,
                        clear_value: vk::ClearValue {
                            color: vk::ClearColorValue { float32: color },
                        },
                    })
            }
            ClearValue::DepthStencil { depth, stencil } => open
                .depth
                .filter(|(i, _)| *i == image)
                .map(|_| vk::ClearAttachment {
                    aspect_mask: aspect_of(depth, stencil),
                    color_attachment: 0,
                    clear_value: vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: depth.unwrap_or(1.0),
                            stencil: u32::from(stencil.unwrap_or(0)),
                        },
                    },
                }),
        };
        if let Some(attachment) = attachment {
            if !attachment.aspect_mask.is_empty() {
                commands.clear_attachments(&[attachment], open.extent);
            }
            return;
        }
        // A target the open pass does not draw into: the caller closes the
        // pass first (`OpenPass::holds`), since a transfer cannot be inside one.
        return;
    }
    let before = get(image);
    if crate::bisect::barriers_enabled() {
        commands.barrier(&[crate::command::Barrier::Image {
            image,
            aspect: crate::format::aspect(format),
            from: before,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::ALL_TRANSFER,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_access: vk::AccessFlags2::TRANSFER_WRITE,
        }]);
    }
    match value {
        ClearValue::Color(color) => {
            commands.clear_color_image(image, vk::ImageLayout::GENERAL, color)
        }
        ClearValue::DepthStencil { depth, stencil } => {
            let aspect = aspect_of(depth, stencil);
            if !aspect.is_empty() {
                commands.clear_depth_image(
                    image,
                    vk::ImageLayout::GENERAL,
                    aspect,
                    vk::ClearDepthStencilValue {
                        depth: depth.unwrap_or(1.0),
                        stencil: u32::from(stencil.unwrap_or(0)),
                    },
                );
            }
        }
    }
    set(image, vk::ImageLayout::GENERAL);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_target_is_loaded_and_a_new_one_cleared() {
        let image = vk::Image::from_raw(0x5151_0001);
        assert_eq!(get(image), vk::ImageLayout::UNDEFINED);
        assert_eq!(load_op(get(image)), vk::AttachmentLoadOp::CLEAR);
        set(image, vk::ImageLayout::GENERAL);
        assert_eq!(load_op(get(image)), vk::AttachmentLoadOp::LOAD);
        forget(image);
        assert_eq!(get(image), vk::ImageLayout::UNDEFINED);
    }
}
