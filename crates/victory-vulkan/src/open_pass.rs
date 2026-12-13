//! The pass open while a stream is replayed (`target_layout::OpenPass`), and
//! what closing it does to its attachments.
//!
//! A pass close leaves every attachment in `GENERAL`: colour *and*
//! depth/stencil. Every title barrier is translated as a plain memory barrier
//! (no image), and every descriptor that reads a target -- a sampled or
//! `image_load`ed depth SRV, a shadow map, a copy source -- names `GENERAL`.
//! A depth target left in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` was read in the
//! wrong layout (invalid; a driver with depth compression may read compressed
//! tiles as the clear value). Two passes on one depth with nothing between them
//! pay no round trip: `PendingBarriers` collapses the close's
//! `ATTACHMENT -> GENERAL` and the next open's `GENERAL -> ATTACHMENT` into one
//! `ATTACHMENT -> ATTACHMENT` barrier when no GPU work ran in between.

use ash::vk;

use crate::target_layout::{ClearValue, TargetWriter, set_writer};

/// The pass open while a stream is replayed: its attachments, so a clear of
/// one of them happens inside it.
#[derive(Default)]
pub struct OpenPass {
    pub color: Vec<(vk::Image, vk::Format)>,
    pub depth: Option<(vk::Image, vk::Format)>,
    pub extent: vk::Extent2D,
    /// The attachment views, parallel to `color` / `depth` (empty when not
    /// known): which mip and slice of the image the pass draws into.
    pub color_views: Vec<vk::ImageView>,
    pub depth_view: Option<vk::ImageView>,
}

/// Whether the attachment view `held` is the subresource a clear's `area` names.
/// An unknown side (null view, no area) matches: that is the whole-image clear.
fn same_view(held: Option<vk::ImageView>, area: Option<&crate::clear_area::ClearArea>) -> bool {
    match (held, area) {
        (Some(held), Some(area)) => {
            held == vk::ImageView::null() || area.view == vk::ImageView::null() || held == area.view
        }
        _ => true,
    }
}

impl OpenPass {
    /// [`Self::holds`], and the pass's attachment is the very mip and slice the
    /// clear's `area` names (a clear of slice 2 does not land in a pass over slice 0).
    pub fn holds_clear(
        &self,
        image: vk::Image,
        area: Option<&crate::clear_area::ClearArea>,
        value: ClearValue,
    ) -> bool {
        match value {
            ClearValue::Color(_) => self.color_slot(image, area).is_some(),
            ClearValue::DepthStencil { .. } => {
                self.depth.is_some_and(|(i, _)| i == image) && same_view(self.depth_view, area)
            }
        }
    }

    /// The colour attachment index drawing into the subresource `area` names of `image`.
    pub fn color_slot(&self, image: vk::Image, area: Option<&crate::clear_area::ClearArea>) -> Option<usize> {
        self.color
            .iter()
            .enumerate()
            .position(|(at, (i, _))| *i == image && same_view(self.color_views.get(at).copied(), area))
    }

    /// Whether a clear of `image` with `value` falls on one of the pass's
    /// own attachments, and so can be done inside it.
    pub fn holds(&self, image: vk::Image, value: ClearValue) -> bool {
        match value {
            ClearValue::Color(_) => self.color.iter().any(|(i, _)| *i == image),
            ClearValue::DepthStencil { .. } => self.depth.is_some_and(|(i, _)| i == image),
        }
    }

    /// Whether the pass still has an attachment a close must transition.
    pub fn has_attachments(&self) -> bool {
        !self.color.is_empty() || self.depth.is_some()
    }

    /// Empties the pass, returning each attachment with the writer its close
    /// leaves recorded (colour first, then depth). The recorder
    /// ([`Self::close_barriers`]) and the layout planner
    /// (`Stream::trace_layouts`) both close through this, so the planned
    /// snapshot matches what is recorded.
    pub fn take_closing(&mut self) -> Vec<(vk::Image, vk::Format, TargetWriter)> {
        self.color_views.clear();
        self.depth_view = None;
        let mut out: Vec<_> = self
            .color
            .drain(..)
            .map(|(image, format)| (image, format, TargetWriter::COLOR))
            .collect();
        if let Some((image, format)) = self.depth.take() {
            out.push((image, format, TargetWriter::DEPTH_STENCIL));
        }
        out
    }

    /// Returns the attachments' `*_ATTACHMENT_OPTIMAL -> GENERAL` transitions
    /// (depth/stencil included, also for a depth-only pass) without recording
    /// them yet, so callers can coalesce them with adjacent barriers into one
    /// `vkCmdPipelineBarrier2`; records each image as `GENERAL`.
    pub fn close_barriers(&mut self) -> Vec<crate::command::Barrier> {
        self.take_closing()
            .into_iter()
            .map(|(image, format, writer)| {
                set_writer(image, vk::ImageLayout::GENERAL, writer);
                close_barrier(image, format, writer)
            })
            .collect()
    }

    /// The attachments, done with: to `GENERAL` (what a sample, a copy, a
    /// readback or the next pass expects), recorded so.
    pub fn close(&mut self, commands: &crate::command::CommandBuffer<'_>) {
        let barriers = self.close_barriers();
        if !barriers.is_empty() && crate::bisect::barriers_enabled() {
            commands.barrier(&barriers);
        }
    }
}

/// The close transition of one attachment last written as `writer`
/// (`COLOR` or `DEPTH_STENCIL`).
fn close_barrier(image: vk::Image, format: vk::Format, writer: TargetWriter) -> crate::command::Barrier {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let (from, src, src_access, attachment_access) = if writer == TargetWriter::DEPTH_STENCIL {
        (
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
    } else {
        (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        )
    };
    crate::command::Barrier::Image {
        image,
        aspect: crate::format::aspect(format),
        from,
        to: vk::ImageLayout::GENERAL,
        src,
        dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | attachment_access,
    }
}

#[cfg(test)]
#[path = "open_pass_tests.rs"]
mod tests;
