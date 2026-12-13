//! Record-time barrier batching (`PendingBarriers`), narrow per-target
//! `BeginTarget` transitions, and `LOAD_OP_CLEAR` fusion planning.

use ash::vk;

use crate::command::{Barrier, CommandBuffer};
use crate::stream::Command;
use crate::target_layout::ClearValue;

use super::{coalesce_barriers, is_pure_state};

/// Whether `LOAD_OP_CLEAR` fusion is enabled (default on; `VICTORY_CLEAR_FUSE=0`
/// opts out for A/B verification).
pub(crate) fn clear_fuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_CLEAR_FUSE").is_some_and(|v| v == "0"))
}

/// Cached `VICTORY_CLEAR_TEST=r,g,b,a` override, parsed once per process.
pub(crate) fn clear_test_override() -> Option<[f32; 4]> {
    static OVERRIDE: std::sync::OnceLock<Option<[f32; 4]>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let v = std::env::var("VICTORY_CLEAR_TEST").ok()?;
        let parts: Vec<f32> = v
            .split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        (parts.len() == 4).then(|| [parts[0], parts[1], parts[2], parts[3]])
    })
}

/// Record-time barrier accumulator that batches back-to-back barriers (including
/// pass-close transitions, title barriers, and next-pass `BeginTarget`
/// transitions separated only by pure state commands) into one
/// `vkCmdPipelineBarrier2` call.
#[derive(Default)]
pub struct PendingBarriers {
    barriers: Vec<Barrier>,
}

impl PendingBarriers {
    pub fn is_empty(&self) -> bool {
        self.barriers.is_empty()
    }

    /// Pushes `next` into the pending batch. If an image already has a pending
    /// transition whose `to == next.from` and same `aspect` (zero GPU work ran
    /// in between!), collapses the two transitions in place (e.g.
    /// `COLOR_ATTACHMENT -> GENERAL -> COLOR_ATTACHMENT` becomes one
    /// `COLOR_ATTACHMENT -> COLOR_ATTACHMENT` barrier). If an incompatible
    /// transition exists on the same image, flushes first.
    pub fn push(&mut self, commands: &CommandBuffer<'_>, next: Vec<Barrier>, enabled: bool) {
        if next.is_empty() {
            return;
        }
        if !enabled {
            self.flush(commands);
            if crate::bisect::barriers_enabled() {
                commands.barrier(&next);
            }
            return;
        }
        self.push_with_flusher(next, |batch| {
            if crate::bisect::barriers_enabled() {
                commands.barrier(batch);
            }
        });
    }

    /// Pure core of [`Self::push`], testable without a Vulkan device.
    pub(crate) fn push_with_flusher(
        &mut self,
        next: Vec<Barrier>,
        mut on_flush: impl FnMut(&[Barrier]),
    ) {
        for b in next {
            if let Barrier::Image {
                image,
                aspect,
                from,
                to,
                src,
                dst,
                src_access,
                dst_access,
            } = b
            {
                if let Some(pos) = self
                    .barriers
                    .iter()
                    .position(|p| matches!(p, Barrier::Image { image: pi, .. } if *pi == image))
                {
                    let collapsible = matches!(
                        self.barriers[pos],
                        Barrier::Image { to: prev_to, aspect: prev_aspect, .. }
                            if prev_to == from && prev_aspect == aspect
                    );
                    if collapsible {
                        if let Barrier::Image {
                            from: prev_from,
                            src: prev_src,
                            src_access: prev_src_access,
                            ..
                        } = self.barriers[pos]
                        {
                            self.barriers[pos] = Barrier::Image {
                                image,
                                aspect,
                                from: prev_from,
                                to,
                                src: prev_src,
                                dst,
                                src_access: prev_src_access,
                                dst_access,
                            };
                        }
                        continue;
                    }
                    if !self.barriers.is_empty() {
                        let batch = std::mem::take(&mut self.barriers);
                        on_flush(&batch);
                    }
                }
                self.barriers.push(Barrier::Image {
                    image,
                    aspect,
                    from,
                    to,
                    src,
                    dst,
                    src_access,
                    dst_access,
                });
            } else {
                coalesce_barriers(&mut self.barriers, vec![b]);
            }
        }
    }

    /// Emits all accumulated barriers in a single `vkCmdPipelineBarrier2`.
    pub fn flush(&mut self, commands: &CommandBuffer<'_>) {
        if self.barriers.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.barriers);
        if crate::bisect::barriers_enabled() {
            commands.barrier(&batch);
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> &[Barrier] {
        &self.barriers
    }
}

/// Builds narrow image transition barriers for a `BeginTarget` using each
/// image's tracked last writer stage instead of `ALL_COMMANDS / MEMORY_WRITE`,
/// returning `(barriers, color_from_layouts, depth_from_layout)`.
pub fn begin_target_barriers(
    color: &[(vk::Image, vk::ImageView, vk::Format)],
    depth: Option<(vk::Image, vk::ImageView, vk::Format)>,
) -> (Vec<Barrier>, Vec<vk::ImageLayout>, Option<vk::ImageLayout>) {
    let mut barriers = Vec::with_capacity(color.len() + usize::from(depth.is_some()));
    let mut color_from = Vec::with_capacity(color.len());
    for (image, _, format) in color {
        let (from, writer) = crate::target_layout::state_of(*image);
        let (src, src_access) = writer.src_scope();
        barriers.push(Barrier::Image {
            image: *image,
            aspect: crate::format::aspect(*format),
            from,
            to: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            src,
            dst: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            src_access,
            dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        });
        color_from.push(from);
    }
    let mut depth_from = None;
    if let Some((image, _, format)) = depth {
        let (from, writer) = crate::target_layout::state_of(image);
        let (src, src_access) = writer.src_scope();
        barriers.push(Barrier::Image {
            image,
            aspect: crate::format::aspect(format),
            from,
            to: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            src,
            dst: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            src_access,
            dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        });
        depth_from = Some(from);
    }
    (barriers, color_from, depth_from)
}

/// Result of scanning ahead from a `BeginTarget` for immediately-following
/// full-extent `ClearTarget` commands to fuse into `vkCmdBeginRendering`.
pub struct FusedPassClears {
    pub color: Vec<(vk::AttachmentLoadOp, vk::ClearValue)>,
    pub depth: Option<(
        vk::AttachmentLoadOp,
        vk::AttachmentLoadOp,
        bool,
        vk::ClearValue,
    )>,
    pub skipped_indices: Vec<usize>,
}

/// Applies one clear of `image` with `value` onto `fused` if `image` is one of
/// this pass's attachments, returning `true` when fused.
pub fn apply_clear_to_plan(
    fused: &mut FusedPassClears,
    color: &[(vk::Image, vk::ImageView, vk::Format)],
    depth: Option<(vk::Image, vk::ImageView, vk::Format)>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    area: Option<&crate::clear_area::ClearArea>,
) -> bool {
    // A clear of a rectangle is not a load op, and a clear of another mip or
    // slice of the image is not this pass's attachment.
    if area.is_some_and(|a| !a.is_full()) {
        return false;
    }
    let is_view = |view: vk::ImageView| {
        area.is_none_or(|a| a.view == vk::ImageView::null() || view == vk::ImageView::null() || a.view == view)
    };
    match value {
        ClearValue::Color(rgba) => {
            let Some(slot) = color.iter().position(|(img, view, _)| *img == image && is_view(*view)) else {
                return false;
            };
            fused.color[slot] = (
                vk::AttachmentLoadOp::CLEAR,
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: rgba },
                },
            );
            true
        }
        ClearValue::DepthStencil {
            depth: d_val,
            stencil: s_val,
        } => {
            if !depth.is_some_and(|(img, view, _)| img == image && is_view(view)) {
                return false;
            }
            if let Some((d_load, s_load, has_stencil, cv)) = fused.depth.as_mut() {
                let aspect = crate::format::aspect(format);
                // SAFETY: `cv` was initialized as `depth_stencil` by `plan_fused_clears`.
                let mut ds = unsafe { cv.depth_stencil };
                if let Some(dv) = d_val {
                    *d_load = vk::AttachmentLoadOp::CLEAR;
                    ds.depth = dv;
                }
                if let Some(sv) = s_val
                    && *has_stencil
                    && aspect.contains(vk::ImageAspectFlags::STENCIL)
                {
                    *s_load = vk::AttachmentLoadOp::CLEAR;
                    ds.stencil = u32::from(sv);
                }
                cv.depth_stencil = ds;
            }
            true
        }
    }
}

/// Plans attachment load ops and clear values for a `BeginTarget` at
/// `begin_idx`, fusing any immediately-following full-extent `ClearTarget`s on
/// the pass's own attachments before the first draw/barrier/read.
#[allow(clippy::too_many_arguments)]
pub fn plan_fused_clears(
    commands: &[Command],
    begin_idx: usize,
    color: &[(vk::Image, vk::ImageView, vk::Format)],
    depth: Option<(vk::Image, vk::ImageView, vk::Format)>,
    color_from: &[vk::ImageLayout],
    depth_from: Option<vk::ImageLayout>,
    base_clear: [f32; 4],
    default_depth: f32,
    allow_fuse: bool,
) -> FusedPassClears {
    let override_color = clear_test_override();
    let cleared = override_color.unwrap_or(base_clear);
    let color_out: Vec<(vk::AttachmentLoadOp, vk::ClearValue)> = color_from
        .iter()
        .map(|&from| {
            (
                crate::target_layout::load_op(from),
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: cleared },
                },
            )
        })
        .collect();
    let depth_out = depth.map(|(_, _, fmt)| {
        let from = depth_from.unwrap_or(vk::ImageLayout::UNDEFINED);
        let base_load = crate::target_layout::depth_load_op(from);
        let has_stencil = crate::format::aspect(fmt).contains(vk::ImageAspectFlags::STENCIL);
        (
            base_load,
            base_load,
            has_stencil,
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: default_depth,
                    stencil: 0,
                },
            },
        )
    });
    let mut fused = FusedPassClears {
        color: color_out,
        depth: depth_out,
        skipped_indices: Vec::new(),
    };
    if !allow_fuse || override_color.is_some() || !clear_fuse_enabled() {
        return fused;
    }
    for (offset, cmd) in commands[begin_idx + 1..].iter().enumerate() {
        let idx = begin_idx + 1 + offset;
        if !crate::bisect::enabled(cmd, idx) {
            continue;
        }
        match cmd {
            Command::ClearTarget {
                image,
                format,
                value,
                area,
            } => {
                if !apply_clear_to_plan(&mut fused, color, depth, *image, *format, *value, area.as_deref()) {
                    break;
                }
                fused.skipped_indices.push(idx);
            }
            c if is_pure_state(c) => continue,
            _ => break,
        }
    }
    fused
}
