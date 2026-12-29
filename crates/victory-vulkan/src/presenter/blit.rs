//! A title's frame into a window: blit its image into the swapchain image,
//! scaled to fit, with bars.
//!
//! The console's `Present` has no swapchain: the title owns its images and a
//! present names the one to show. Here that image is *copied* (blitted, so the
//! format converts and the size scales) into the acquired swapchain image on
//! the title's own queue, which orders it after every submission the title made
//! before the present, and before the ones after it.

use std::time::Instant;

use ash::vk;

use super::{Presenter, Status};
use crate::submit2::{self, Sem};

/// The image a present shows, as raw handles: the caller keeps the image
/// alive for the call.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// The layout the image was left in (`UNDEFINED`: never written, nothing
    /// to show).
    pub layout: vk::ImageLayout,
}

/// Where a `sw` x `sh` picture lands in a `dw` x `dh` window: scaled by the
/// smaller ratio, centred, `(x, y, w, h)`. The aspect is the title's, so a
/// window of another shape gets bars, not a stretched picture.
pub fn fit(sw: u32, sh: u32, dw: u32, dh: u32) -> (u32, u32, u32, u32) {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return (0, 0, dw, dh);
    }
    // Compare sw/sh with dw/dh without dividing: sw*dh against dw*sh.
    let wide = u64::from(sw) * u64::from(dh) >= u64::from(dw) * u64::from(sh);
    let (w, h) = if wide {
        let h = (u64::from(sh) * u64::from(dw) / u64::from(sw)).max(1) as u32;
        (dw, h.min(dh))
    } else {
        let w = (u64::from(sw) * u64::from(dh) / u64::from(sh)).max(1) as u32;
        (w.min(dw), dh)
    };
    ((dw - w) / 2, (dh - h) / 2, w, h)
}

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}

/// Whether the swapchain image needs a black clear (and transfer->transfer barrier)
/// before blitting a region `(x, y, w, h)` into a `(dw, dh)` image.
#[inline]
fn needs_clear(x: u32, y: u32, w: u32, h: u32, dw: u32, dh: u32) -> bool {
    x != 0 || y != 0 || w != dw || h != dh
}

impl Presenter {
    /// Whether `format` can be the source of a linear-filtered blit (cached per format).
    fn blit_filter(&mut self, format: vk::Format) -> Result<vk::Filter, String> {
        if let Some((cached_fmt, cached_filter)) = self.blit_filter_cache
            && cached_fmt == format
        {
            return Ok(cached_filter);
        }
        // SAFETY: the adapter belongs to the instance.
        let props = unsafe {
            self.device
                .instance()
                .get_physical_device_format_properties(self.device.physical(), format)
        };
        let features = props.optimal_tiling_features;
        if !features.contains(vk::FormatFeatureFlags::BLIT_SRC) {
            return Err(format!("{format:?} cannot be the source of a blit"));
        }
        let filter = if features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        self.blit_filter_cache = Some((format, filter));
        Ok(filter)
    }

    /// Shows `source` in the window and presents.
    ///
    /// `window` is the window's current client size: when it differs from the
    /// swapchain's, the swapchain is rebuilt first (a minimised window, zero,
    /// presents nothing and answers `Ok`). The title's thread blocks in the
    /// acquire, which with `FIFO` is the display's pacing.
    pub fn present_image(&mut self, source: Source, window: (u32, u32)) -> Result<Status, String> {
        self.present_image_with_overlay(source, window, None, None)
    }

    /// Shows `source` in the window, optionally compositing a 2D overlay pass
    /// after the blit when `overlay` is non-empty (Rule 2: zero overhead when
    /// `None` or empty).
    pub fn present_image_with_overlay(
        &mut self,
        source: Source,
        window: (u32, u32),
        overlay: Option<&crate::overlay::OverlayDrawList>,
        atlas: Option<&crate::overlay::GlyphAtlas>,
    ) -> Result<Status, String> {
        if source.layout == vk::ImageLayout::UNDEFINED {
            return Err("the frame was never written (its image is UNDEFINED)".to_owned());
        }
        if window.0 == 0 || window.1 == 0 {
            return Ok(Status::Ok);
        }
        let began = Instant::now();
        if window != self.size {
            self.rebuild(window.0, window.1)?;
        }
        let filter = self.blit_filter(source.format)?;
        let device = self.device.device().clone();
        let smooth = super::pacing_smooth_on()
            && super::smooth::nonblocking_mode(self.swapchain.present_mode());
        let (reflex_pid, began_wait, index, acquire_status) = if smooth {
            // Acquire before Reflex sleep/markers so dropped frames never sleep or leak unpaired markers.
            let Some((blocked, index, acquire_status)) = self.smooth_begin_frame(&device, window)?
            else {
                return Ok(Status::NotReady);
            };
            let pid = self.reflex.begin_frame(&self.device, self.swapchain.handle());
            (pid, blocked, index, acquire_status)
        } else {
            let pid = self.reflex.begin_frame(&self.device, self.swapchain.handle());
            // SAFETY: the fence is ours and its last signal is waited for here.
            unsafe { device.wait_for_fences(&[self.in_flight], true, u64::MAX) }
                .map_err(|e| format!("vkWaitForFences: {e}"))?;
            let waiting = Instant::now();
            let Some((index, acquire_status)) = self.acquire_for_blit(&device)? else {
                // The display held every image past the deadline: this frame is
                // not shown, the title goes on (and so does the queue).
                self.stats.dropped += 1;
                self.stats.publish(self.size);
                return Ok(Status::NotReady);
            };
            let blocked = waiting.elapsed();
            // The semaphore this image's present waits on is free again only when that
            // present has released it.
            self.settle_present_fence(index)?;
            (pid, blocked, index, acquire_status)
        };
        let blocked = began_wait;
        let Some(&buffer) = self.buffers.get(index) else {
            return Err(format!("no command buffer for image {index}"));
        };
        // SAFETY: the fence is ours and nothing this frame submits was sent.
        unsafe { device.reset_fences(&[self.in_flight]) }
            .map_err(|e| format!("vkResetFences: {e}"))?;
        // SAFETY: the buffer is ours and its last submission completed.
        unsafe { device.reset_command_buffer(buffer, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        if let Some(capture) = self.capture.as_mut() {
            capture.write();
        }
        let sc = self.swapchain.handle();
        self.reflex
            .mark(&self.device, sc, reflex_pid, super::reflex::Marker::SimulationEnd);
        self.reflex
            .mark(&self.device, sc, reflex_pid, super::reflex::Marker::RenderSubmitStart);
        let warped = self.record_blit(buffer, index, source, filter, overlay, atlas)?;
        if warped {
            self.reflex.mark(
                &self.device,
                sc,
                reflex_pid,
                super::reflex::Marker::OutOfBandRenderSubmitStart,
            );
        }

        let queue = self.device.queue_access();
        submit2::submit(
            &self.device,
            &[buffer],
            &[],
            &[Sem::binary(self.rendered[index])],
            self.in_flight,
        )?;
        if warped {
            self.reflex.mark(
                &self.device,
                sc,
                reflex_pid,
                super::reflex::Marker::OutOfBandRenderSubmitEnd,
            );
        }
        self.reflex
            .mark(&self.device, sc, reflex_pid, super::reflex::Marker::RenderSubmitEnd);
        let extras = self.present_extras(index);
        if smooth {
            drop(queue);
            self.reflex.poll_timings(&self.device, sc, reflex_pid);
            return self.smooth_finish_frame(index, extras, acquire_status, began, blocked, reflex_pid);
        }
        self.reflex
            .mark(&self.device, sc, reflex_pid, super::reflex::Marker::PresentStart);
        let present = self.swapchain.present_with(
            self.device.queue(),
            index as u32,
            self.rendered[index],
            extras,
        );
        self.reflex
            .mark(&self.device, sc, reflex_pid, super::reflex::Marker::PresentEnd);
        self.reflex.poll_timings(&self.device, sc, reflex_pid);
        drop(queue);
        if present.is_ok() {
            self.present_queued(index);
        }
        let mut status = present?;
        if status == Status::Ok && acquire_status == Status::Suboptimal {
            status = Status::Suboptimal;
        }
        match status {
            Status::OutOfDate => self.stats.out_of_date += 1,
            Status::Suboptimal => self.stats.suboptimal += 1,
            _ => {}
        }
        self.last = status;
        self.stats.frame(began, blocked);
        self.stats.publish(self.size);
        Ok(status)
    }

    /// The next image, owned by the host before this returns: acquired with a
    /// fence that is waited on here, so the frame's submission needs no wait on
    /// the display and a display that stops answering cannot freeze the queue.
    /// `None` when none came in time (the image, if one was handed out, is kept
    /// for the next call).
    fn acquire_for_blit(
        &mut self,
        device: &ash::Device,
    ) -> Result<Option<(usize, Status)>, String> {
        let timeout = super::pacing_v3::acquire_timeout_ns(
            self.swapchain.present_mode(),
            0,
            super::pacing_v3::present_144_v3_on(),
        );
        for _ in 0..3 {
            if self.pending_acquire.is_none() {
                // SAFETY: ours, and not in use (it was waited and reset below).
                unsafe { device.reset_fences(&[self.acquire_fence]) }
                    .map_err(|e| format!("vkResetFences (acquire): {e}"))?;
                let (index, status) = self.swapchain.acquire_within(
                    vk::Semaphore::null(),
                    self.acquire_fence,
                    timeout,
                )?;
                match status {
                    Status::OutOfDate => {
                        self.stats.out_of_date += 1;
                        let (width, height) = self.size;
                        self.rebuild(width, height)?;
                        continue;
                    }
                    Status::NotReady => return Ok(None),
                    _ => self.pending_acquire = Some((index as usize, status)),
                }
            }
            // SAFETY: the fence is ours and was given to the acquire.
            match unsafe { device.wait_for_fences(&[self.acquire_fence], true, timeout) } {
                Ok(()) => return Ok(self.pending_acquire.take()),
                Err(vk::Result::TIMEOUT) => return Ok(None),
                Err(e) => return Err(format!("vkWaitForFences (acquire): {e}")),
            }
        }
        Err("the swapchain stayed out of date through three rebuilds".to_owned())
    }

    /// Records the copy of `source` into swapchain image `index`, optionally
    /// running the Reflex 2 Frame Warp compute pass before the 2D overlay.
    /// Returns `Ok(true)` when the Frame Warp compute pass executed.
    fn record_blit(
        &mut self,
        buffer: vk::CommandBuffer,
        index: usize,
        source: Source,
        filter: vk::Filter,
        overlay: Option<&crate::overlay::OverlayDrawList>,
        atlas: Option<&crate::overlay::GlyphAtlas>,
    ) -> Result<bool, String> {
        let shared = std::sync::Arc::clone(&self.device);
        let device = self.device.device().clone();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the buffer is ours, reset and not recording.
        unsafe { device.begin_command_buffer(buffer, &begin) }
            .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
        let dst = self.swapchain.images()[index];
        let (dw, dh) = (
            self.swapchain.extent().width,
            self.swapchain.extent().height,
        );
        let (x, y, w, h) = fit(source.extent.width, source.extent.height, dw, dh);

        let barrier = |image: vk::Image,
                       old: vk::ImageLayout,
                       new: vk::ImageLayout,
                       from: vk::AccessFlags,
                       to: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(from)
                .dst_access_mask(to)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range())
        };
        let src_layout = match source.layout {
            vk::ImageLayout::GENERAL | vk::ImageLayout::TRANSFER_SRC_OPTIMAL => source.layout,
            _ => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        };
        let pipe = |from: vk::PipelineStageFlags,
                    to: vk::PipelineStageFlags,
                    barriers: &[vk::ImageMemoryBarrier]| {
            // SAFETY: recording into our own buffer on the calling thread.
            unsafe {
                device.cmd_pipeline_barrier(
                    buffer,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    barriers,
                );
            }
        };
        let v3 = super::pacing_v3::present_144_v3_on();
        let dst_barrier = barrier(dst, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
        let src_barrier = barrier(source.image, source.layout, src_layout, vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_READ);
        if v3 {
            // Split dst transition out of ALL_COMMANDS so swapchain clear/copy does not wait on title work.
            pipe(vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, &[dst_barrier]);
            pipe(vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, &[src_barrier]);
        } else {
            pipe(vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, &[src_barrier, dst_barrier]);
        }
        if needs_clear(x, y, w, h, dw, dh) {
            let black = vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            };
            // SAFETY: the image is ours and in the layout the clear names.
            unsafe {
                device.cmd_clear_color_image(
                    buffer,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &black,
                    &[range()],
                );
            }
            pipe(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                &[barrier(
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
            );
        }
        let mut warped = false;
        if super::reflex::frame_warp_active() {
            let shift_uv = crate::frame_warp::sample_and_consume_uv(vk::Extent2D {
                width: w,
                height: h,
            });
            if shift_uv[0].hypot(shift_uv[1]) >= 1e-6 || crate::frame_warp::force_dispatch_on() {
                if self.frame_warp.is_none() {
                    self.frame_warp =
                        Some(crate::frame_warp::FrameWarpPass::new(std::sync::Arc::clone(&shared))?);
                }
                if let Some(pass) = self.frame_warp.as_mut() {
                    let dst_fmt = self.swapchain.format().format;
                    warped = pass.record_into_swapchain_with_format(
                        buffer, source.image, source.extent, src_layout, filter, dst, dst_fmt, (x, y, w, h), shift_uv,
                    )?;
                }
            }
        }
        if !warped {
            if v3 && super::pacing_v3::can_direct_copy(source.format, self.swapchain.format().format, source.extent, (x, y, w, h), vk::Extent2D { width: dw, height: dh }, false) {
                let copy = vk::ImageCopy::default()
                    .src_subresource(layers()).dst_subresource(layers())
                    .extent(vk::Extent3D { width: w, height: h, depth: 1 });
                // SAFETY: matching format/extent, both images in TRANSFER layouts.
                unsafe { device.cmd_copy_image(buffer, source.image, src_layout, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]); }
            } else {
            let region = vk::ImageBlit::default()
                .src_subresource(layers())
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: source.extent.width as i32,
                        y: source.extent.height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(layers())
                .dst_offsets([
                    vk::Offset3D {
                        x: x as i32,
                        y: y as i32,
                        z: 0,
                    },
                    vk::Offset3D {
                        x: (x + w) as i32,
                        y: (y + h) as i32,
                        z: 1,
                    },
                ]);
            // SAFETY: both images are in the layouts named, with the usages the
            // swapchain and the title's targets were created with.
                unsafe {
                    device.cmd_blit_image(
                        buffer,
                        source.image,
                        src_layout,
                        dst,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                        filter,
                    );
                }
            }
        }
        // The title's image goes back where it was and is free for its next
        // pass once the blit has read it; the swapchain image goes to the
        // display.
        pipe(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            &[barrier(
                source.image,
                src_layout,
                source.layout,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            )],
        );
        // The window's own image, with optional 2D overlay composited before capture/present.
        let mut dst_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let mut dst_access = vk::AccessFlags::TRANSFER_WRITE;
        let mut dst_stage = vk::PipelineStageFlags::TRANSFER;
        if let (Some(list), Some(atlas)) = (overlay.filter(|l| !l.is_empty()), atlas) {
            let format = self.swapchain.format().format;
            if self.overlay.is_none() {
                self.overlay = Some(super::overlay::OverlayRenderer::new(
                    std::sync::Arc::clone(&shared),
                    format,
                    atlas,
                )?);
            }
            if let Some(renderer) = self.overlay.as_mut() {
                pipe(
                    dst_stage,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    &[barrier(
                        dst,
                        dst_layout,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        dst_access,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )],
                );
                renderer.record(
                    buffer,
                    self.swapchain.views()[index],
                    format,
                    self.swapchain.extent(),
                    list,
                )?;
                dst_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                dst_access = vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
                dst_stage = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
            }
        }
        let bgra = matches!(
            self.swapchain.format().format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        );
        if let Some(capture) = self.capture.as_mut().filter(|c| c.due()) {
            pipe(
                dst_stage,
                vk::PipelineStageFlags::TRANSFER,
                &[barrier(
                    dst,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_access,
                    vk::AccessFlags::TRANSFER_READ,
                )],
            );
            dst_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            dst_access = vk::AccessFlags::TRANSFER_READ;
            dst_stage = vk::PipelineStageFlags::TRANSFER;
            if let Err(why) = capture.record(&shared, buffer, dst, self.swapchain.extent(), bgra) {
                tracing::warn!(%why, "the window's image cannot be copied");
            }
        }
        pipe(
            dst_stage,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            &[barrier(
                dst,
                dst_layout,
                vk::ImageLayout::PRESENT_SRC_KHR,
                dst_access,
                vk::AccessFlags::empty(),
            )],
        );
        // SAFETY: the buffer is recording.
        unsafe { device.end_command_buffer(buffer) }
            .map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
        Ok(warped)
    }
}

#[cfg(test)]
mod tests {
    use super::fit;

    #[test]
    fn a_sixteen_nine_frame_in_a_wider_window_gets_side_bars() {
        // 3840x2160 into 2000x1000: height-limited, 1777x1000, centred.
        let (x, y, w, h) = fit(3840, 2160, 2000, 1000);
        assert_eq!((y, h), (0, 1000));
        assert_eq!(w, 1777);
        assert_eq!(x, (2000 - 1777) / 2);
    }

    #[test]
    fn a_taller_window_gets_top_and_bottom_bars() {
        let (x, y, w, h) = fit(1920, 1080, 1000, 1000);
        assert_eq!((x, w), (0, 1000));
        assert_eq!(h, 562);
        assert_eq!(y, (1000 - 562) / 2);
    }

    #[test]
    fn the_same_aspect_fills_the_window() {
        assert_eq!(fit(1920, 1080, 1280, 720), (0, 0, 1280, 720));
        assert_eq!(fit(3840, 2160, 1280, 720), (0, 0, 1280, 720));
    }

    #[test]
    fn degenerate_sizes_do_not_divide_by_zero() {
        assert_eq!(fit(0, 0, 100, 100), (0, 0, 100, 100));
        assert_eq!(fit(100, 100, 0, 0), (0, 0, 0, 0));
    }

    #[test]
    fn full_image_blit_skips_clear_while_letterboxed_blit_clears() {
        let (x, y, w, h) = fit(1920, 1080, 1280, 720);
        assert!(!super::needs_clear(x, y, w, h, 1280, 720));
        let (x, y, w, h) = fit(3840, 2160, 2000, 1000);
        assert!(super::needs_clear(x, y, w, h, 2000, 1000));
        let (x, y, w, h) = fit(1920, 1080, 1000, 1000);
        assert!(super::needs_clear(x, y, w, h, 1000, 1000));
    }
}
