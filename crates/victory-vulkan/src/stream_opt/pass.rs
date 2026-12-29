//! Record-time barrier batching (`PendingBarriers`), narrow per-target
//! `BeginTarget` transitions, and `LOAD_OP_CLEAR` fusion planning.

use ash::vk;

use crate::command::{Barrier, CommandBuffer};
use crate::stream::Command;
use crate::target_layout::ClearValue;

use std::sync::atomic::{AtomicU8, Ordering};

use super::{coalesce_one, is_pure_state};

/// Whether `LOAD_OP_CLEAR` fusion is enabled (default on; `VICTORY_CLEAR_FUSE=0`
/// opts out for A/B verification).
pub(crate) fn clear_fuse_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = !std::env::var_os("VICTORY_CLEAR_FUSE").is_some_and(|v| v == "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Cached `VICTORY_CLEAR_TEST=r,g,b,a` override, parsed once per process.
pub(crate) fn clear_test_override() -> Option<[f32; 4]> {
    static STATE: AtomicU8 = AtomicU8::new(0);
    static VALUE: std::sync::OnceLock<[f32; 4]> = std::sync::OnceLock::new();
    match STATE.load(Ordering::Acquire) {
        1 => return None,
        2 => return VALUE.get().copied(),
        _ => {}
    }
    let parsed = std::env::var("VICTORY_CLEAR_TEST").ok().and_then(|v| {
        let mut iter = v.split(',').filter_map(|p| p.trim().parse::<f32>().ok());
        let arr = [iter.next()?, iter.next()?, iter.next()?, iter.next()?];
        iter.next().is_none().then_some(arr)
    });
    if let Some(arr) = parsed {
        let _ = VALUE.set(arr);
        STATE.store(2, Ordering::Release);
    } else {
        STATE.store(1, Ordering::Relaxed);
    }
    parsed
}

/// Record-time barrier accumulator that batches back-to-back barriers (including
/// pass-close transitions, title barriers, and next-pass `BeginTarget`
/// transitions separated only by pure state commands) into one
/// `vkCmdPipelineBarrier2` call.
/// Sentinel stored in `PendingBarriers::img_handles` for non-image barriers.
#[inline]
fn img_handle(b: &Barrier) -> u64 {
    match *b {
        Barrier::Image { image, .. } => vk::Handle::as_raw(image),
        _ => u64::MAX,
    }
}

#[derive(Default)]
pub struct PendingBarriers {
    barriers: Vec<Barrier>,
    img_handles: Vec<u64>,
    track_flushed: bool,
    flushed_log: Vec<Barrier>,
}

impl PendingBarriers {
    /// Enables recording of every flushed barrier batch (used by
    /// `command::same_layout_v2::OpenTracker` when the switch is on).
    pub(crate) fn set_track_flushed(&mut self, on: bool) {
        self.track_flushed = on;
    }

    /// Drains barriers actually flushed to `CommandBuffer::barrier` since the
    /// last call (always empty unless [`Self::set_track_flushed`] is `true`).
    pub(crate) fn take_flushed(&mut self) -> std::vec::Drain<'_, Barrier> {
        self.flushed_log.drain(..)
    }

    pub fn is_empty(&self) -> bool {
        self.barriers.is_empty()
    }

    /// Whether every queued barrier has zero interaction with an indirect clamp
    /// compute pass and may remain pending across it (`VICTORY_BARRIER_TIGHT_V2`).
    pub(crate) fn can_hold_across_clamp(&self) -> bool {
        self.barriers
            .iter()
            .all(crate::command::barrier_tight_v2::can_hold_across_clamp)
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
                if self.track_flushed {
                    self.flushed_log.extend_from_slice(&next);
                }
            }
            return;
        }
        let track = self.track_flushed;
        let log = &mut self.flushed_log;
        let barriers = &mut self.barriers;
        let img_handles = &mut self.img_handles;
        Self::push_slice_into(barriers, img_handles, &next, |batch| {
            if crate::bisect::barriers_enabled() {
                commands.barrier(batch);
                if track {
                    log.extend_from_slice(batch);
                }
            }
        });
    }

    /// Pushes `next` slice into the pending batch without requiring an owned `Vec`.
    pub fn push_slice(&mut self, commands: &CommandBuffer<'_>, next: &[Barrier], enabled: bool) {
        if next.is_empty() {
            return;
        }
        if !enabled {
            self.flush(commands);
            if crate::bisect::barriers_enabled() {
                commands.barrier(next);
                if self.track_flushed {
                    self.flushed_log.extend_from_slice(next);
                }
            }
            return;
        }
        let track = self.track_flushed;
        let log = &mut self.flushed_log;
        let barriers = &mut self.barriers;
        let img_handles = &mut self.img_handles;
        Self::push_slice_into(barriers, img_handles, next, |batch| {
            if crate::bisect::barriers_enabled() {
                commands.barrier(batch);
                if track {
                    log.extend_from_slice(batch);
                }
            }
        });
    }

    /// Pure core of [`Self::push`], testable without a Vulkan device.
    #[allow(dead_code)]
    pub(crate) fn push_with_flusher(
        &mut self,
        next: Vec<Barrier>,
        on_flush: impl FnMut(&[Barrier]),
    ) {
        self.push_slice_with_flusher(&next, on_flush);
    }

    /// Pure slice-based core of [`Self::push_slice`], testable without a Vulkan device.
    #[allow(dead_code)]
    pub(crate) fn push_slice_with_flusher(
        &mut self,
        next: &[Barrier],
        on_flush: impl FnMut(&[Barrier]),
    ) {
        Self::push_slice_into(&mut self.barriers, &mut self.img_handles, next, on_flush);
    }

    fn push_slice_into(
        barriers: &mut Vec<Barrier>,
        img_handles: &mut Vec<u64>,
        next: &[Barrier],
        mut on_flush: impl FnMut(&[Barrier]),
    ) {
        let narrow_v3 = crate::command::barrier_narrow_v3::enabled();
        let sov2_on = victory_blood::stream_opt_v2::enabled();
        for &b in next {
            if narrow_v3 && super::narrow_v3::is_pending_droppable_r2r_image(&b) {
                crate::command::barrier_narrow_v3::note_pending_r2r_img_dropped();
                continue;
            }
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
                let raw = vk::Handle::as_raw(image);
                let found = if img_handles.is_empty() {
                    None
                } else if img_handles.len() >= 8 && sov2_on {
                    victory_blood::stream_opt_v2::find_image_handle(img_handles, raw)
                } else {
                    img_handles.iter().position(|&h| h == raw)
                };
                if let Some(pos) = found
                    && matches!(barriers[pos], Barrier::Image { image: pi, .. } if pi == image)
                {
                    let collapsible = matches!(
                        barriers[pos],
                        Barrier::Image { to: prev_to, aspect: prev_aspect, .. }
                            if prev_to == from && prev_aspect == aspect
                    );
                    if collapsible {
                        if let Barrier::Image {
                            from: prev_from,
                            src: prev_src,
                            src_access: prev_src_access,
                            ..
                        } = barriers[pos]
                        {
                            barriers[pos] = Barrier::Image {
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
                    on_flush(barriers);
                    barriers.clear();
                    img_handles.clear();
                }
                barriers.push(Barrier::Image {
                    image,
                    aspect,
                    from,
                    to,
                    src,
                    dst,
                    src_access,
                    dst_access,
                });
                img_handles.push(raw);
            } else {
                coalesce_one(barriers, b);
                img_handles.clear();
                img_handles.extend(barriers.iter().map(img_handle));
            }
        }
    }

    /// Emits all accumulated barriers in a single `vkCmdPipelineBarrier2`.
    pub fn flush(&mut self, commands: &CommandBuffer<'_>) {
        if self.barriers.is_empty() {
            return;
        }
        if crate::bisect::barriers_enabled() {
            commands.barrier(&self.barriers);
            if self.track_flushed {
                self.flushed_log.extend_from_slice(&self.barriers);
            }
        }
        self.barriers.clear();
        self.img_handles.clear();
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> &[Barrier] {
        &self.barriers
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.barriers.capacity()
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
    plan_fused_clears_with_tags(commands, None, begin_idx, color, depth, color_from, depth_from, base_clear, default_depth, allow_fuse)
}

/// Tag-accelerated [`plan_fused_clears`] using Blood Patch #13 `u8x32.movemask`
/// `next_non_pure` to skip pure-state spans (16.98x faster on pinned core 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_fused_clears_with_tags(
    commands: &[Command],
    tags: Option<&[u8]>,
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
    if let Some(t) = tags
        && t.len() == commands.len()
        && victory_blood::stream_opt_v2::enabled()
    {
        let mut cursor = begin_idx + 1;
        while let Some(idx) = victory_blood::stream_opt_v2::next_non_pure(t, cursor) {
            if let Command::ClearTarget { image, format, value, area } = &commands[idx] {
                if !apply_clear_to_plan(&mut fused, color, depth, *image, *format, *value, area.as_deref()) {
                    break;
                }
                fused.skipped_indices.push(idx);
                cursor = idx + 1;
            } else {
                break;
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn pending_barriers_reuses_capacity_across_flush_and_coalesces_memory_barriers() {
        use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
        let img = vk::Image::from_raw(0xC001);
        let mut pending = PendingBarriers::default();
        let mut flushed_lens = Vec::new();

        pending.push_with_flusher(
            vec![
                Barrier::Image {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    from: L::UNDEFINED,
                    to: L::COLOR_ATTACHMENT_OPTIMAL,
                    src: S::NONE,
                    dst: S::COLOR_ATTACHMENT_OUTPUT,
                    src_access: A::NONE,
                    dst_access: A::COLOR_ATTACHMENT_WRITE,
                },
                Barrier::MemoryScoped {
                    src_stage: S::COMPUTE_SHADER,
                    dst_stage: S::DRAW_INDIRECT,
                    src_access: A::SHADER_WRITE,
                    dst_access: A::INDIRECT_COMMAND_READ,
                },
            ],
            |batch| flushed_lens.push(batch.len()),
        );
        let cap_before = pending.capacity();
        assert!(cap_before >= 2);

        // Incompatible transition on same image flushes the batch while keeping capacity.
        pending.push_with_flusher(
            vec![Barrier::Image {
                image: img,
                aspect: vk::ImageAspectFlags::COLOR,
                from: L::GENERAL,
                to: L::TRANSFER_SRC_OPTIMAL,
                src: S::ALL_COMMANDS,
                dst: S::ALL_TRANSFER,
                src_access: A::MEMORY_WRITE,
                dst_access: A::TRANSFER_READ,
            }],
            |batch| flushed_lens.push(batch.len()),
        );
        assert_eq!(flushed_lens, vec![2]);
        assert_eq!(pending.snapshot().len(), 1);
        assert_eq!(pending.capacity(), cap_before, "flush retains backing buffer");
    }
}
