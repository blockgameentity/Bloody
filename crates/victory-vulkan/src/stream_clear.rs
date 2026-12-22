//! Title clears of a view's rectangles or of a mip/slice other than the one a
//! pass draws into, as the stream replays them (`Command::ClearTarget` with a
//! [`ClearArea`]).

use ash::vk;

use crate::clear_area::ClearArea;
use crate::command::CommandBuffer;
use crate::stream::{Command, record_begin_target};
use crate::target_layout::{ClearValue, OpenPass};

/// Whether the `BeginTarget` `cmd` has `image` (the very mip/slice `area`
/// names) as the attachment a clear of `value` falls on.
pub(crate) fn begin_holds(cmd: &Command, image: vk::Image, area: Option<&ClearArea>, value: ClearValue) -> bool {
    let Command::BeginTarget { color, depth, .. } = cmd else {
        return false;
    };
    let is_view = |view: vk::ImageView| {
        area.is_none_or(|a| a.view == vk::ImageView::null() || view == vk::ImageView::null() || a.view == view)
    };
    match value {
        ClearValue::Color(_) => color.iter().any(|(i, v, _)| *i == image && is_view(*v)),
        ClearValue::DepthStencil { .. } => depth.is_some_and(|(i, v, _)| i == image && is_view(v)),
    }
}

/// A clear with no pass open that has this image as an attachment.
///
/// A whole-view clear is a transfer clear of its mip/slice. Rectangles cannot
/// be a transfer clear (`vkCmdClearDepthStencilImage` has none), so they get a
/// pass of their own over the view: opened loading what it holds, cleared with
/// `vkCmdClearAttachments`, closed to `GENERAL`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn clear_outside_pass(
    commands: &CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    area: Option<&ClearArea>,
    open: &mut OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    coalesce: bool,
) {
    if let Some(area) = area.filter(|a| !a.is_full() && a.view != vk::ImageView::null()) {
        let entry = (image, area.view, format);
        let begin = match value {
            ClearValue::Color(_) => Command::BeginTarget { color: vec![entry], depth: None, extent: area.extent, clear: [0.0; 4] },
            ClearValue::DepthStencil { .. } => {
                Command::BeginTarget { color: Vec::new(), depth: Some(entry), extent: area.extent, clear: [0.0; 4] }
            }
        };
        record_begin_target(&begin, commands, &[], 0, None, None, false, open, pending, coalesce, Vec::new());
        crate::target_layout::record_clear_area(commands, image, format, value, Some(area), open);
        commands.end_rendering();
        pending.push(commands, open.close_barriers(), coalesce);
        return;
    }
    let pre = crate::target_layout::clear_pre_barrier(image, format);
    pending.push(commands, vec![pre], coalesce);
    pending.flush(commands);
    crate::target_layout::record_clear_outside_area(commands, image, format, value, area);
}

#[cfg(test)]
#[path = "stream_clear_tests.rs"]
mod tests;
