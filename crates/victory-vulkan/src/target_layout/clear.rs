//! Clears and the layouts they leave.

use super::*;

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

/// Builds the pre-clear transition barrier for an outside-of-pass clear of
/// `image` using its tracked last writer stage instead of `ALL_COMMANDS`.
pub fn clear_pre_barrier(image: vk::Image, format: vk::Format) -> crate::command::Barrier {
    let (before, writer) = state_of(image);
    let (src, src_access) = writer.src_scope();
    crate::command::Barrier::Image {
        image,
        aspect: crate::format::aspect(format),
        from: before,
        to: vk::ImageLayout::GENERAL,
        src,
        dst: vk::PipelineStageFlags2::ALL_TRANSFER,
        src_access,
        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
    }
}

fn clear_aspect(format: vk::Format, depth: Option<f32>, stencil: Option<u8>) -> vk::ImageAspectFlags {
    let mut aspect = vk::ImageAspectFlags::empty();
    if depth.is_some() {
        aspect |= vk::ImageAspectFlags::DEPTH;
    }
    if stencil.is_some() && crate::format::aspect(format).contains(vk::ImageAspectFlags::STENCIL) {
        aspect |= vk::ImageAspectFlags::STENCIL;
    }
    aspect
}

/// The attachment a clear of `value` is, for `vkCmdClearAttachments`, or `None`
/// when its flags name no plane the format has.
pub fn clear_attachment(
    format: vk::Format,
    value: ClearValue,
    color_attachment: u32,
) -> Option<vk::ClearAttachment> {
    let attachment = match value {
        ClearValue::Color(color) => vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment,
            clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: color } },
        },
        ClearValue::DepthStencil { depth, stencil } => vk::ClearAttachment {
            aspect_mask: clear_aspect(format, depth, stencil),
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.unwrap_or(0.0),
                    stencil: u32::from(stencil.unwrap_or(0)),
                },
            },
        },
    };
    (!attachment.aspect_mask.is_empty()).then_some(attachment)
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
    record_clear_area(commands, image, format, value, None, open);
}

/// [`record_clear`] for a clear of the mip/slice and rectangles `area` names:
/// inside the pass only when the pass draws into that very subresource
/// (rectangles via `vkCmdClearAttachments`); outside a pass a whole-view
/// subresource clear (rectangles outside a pass are the stream's business:
/// it opens a pass over the view).
pub fn record_clear_area(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    area: Option<&crate::clear_area::ClearArea>,
    open: &OpenPass,
) {
    if commands.pass_is_open() {
        let index = match value {
            ClearValue::Color(_) => open.color_slot(image, area),
            ClearValue::DepthStencil { .. } => open.holds_clear(image, area, value).then_some(0),
        };
        if let Some(index) = index
            && let Some(attachment) = clear_attachment(format, value, index as u32)
        {
            match area.map(|a| a.rects.as_slice()).filter(|r| !r.is_empty()) {
                Some(rects) => commands.clear_attachments_rects(&[attachment], rects),
                None => commands.clear_attachments(&[attachment], open.extent),
            }
        }
        return;
    }
    if crate::bisect::barriers_enabled() {
        commands.barrier(&[clear_pre_barrier(image, format)]);
    }
    record_clear_outside_area(commands, image, format, value, area);
}

/// Records the transfer clear command (without its pre-barrier) and marks
/// `image` as `GENERAL` written by `TargetWriter::TRANSFER`.
pub fn record_clear_outside_body(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
) {
    record_clear_outside_area(commands, image, format, value, None);
}

/// [`record_clear_outside_body`] over the mip/slice `area` names (a plain
/// area or none = the whole image, as before).
pub fn record_clear_outside_area(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    area: Option<&crate::clear_area::ClearArea>,
) {
    let sub = area.filter(|a| a.mip != 0 || a.layer != 0).map(|a| (a.mip, a.layer));
    match value {
        ClearValue::Color(color) => {
            let (mip, layer) = sub.unwrap_or((0, 0));
            commands.clear_color_subresource(image, vk::ImageLayout::GENERAL, color, mip, layer)
        }
        ClearValue::DepthStencil { depth, stencil } => {
            let aspect = clear_aspect(format, depth, stencil);
            if !aspect.is_empty() {
                let value = vk::ClearDepthStencilValue {
                    depth: depth.unwrap_or(0.0),
                    stencil: u32::from(stencil.unwrap_or(0)),
                };
                match sub {
                    Some((mip, layer)) => commands.clear_depth_subresource(
                        image,
                        vk::ImageLayout::GENERAL,
                        aspect,
                        value,
                        mip,
                        layer,
                    ),
                    None => commands.clear_depth_image(image, vk::ImageLayout::GENERAL, aspect, value),
                }
            }
        }
    }
    set_writer(image, vk::ImageLayout::GENERAL, TargetWriter::TRANSFER);
}
