//! Reading an image back to the CPU: what a screenshot of a texture costs.
//!
//! The console's `ReadBack` of a texture is one `Map` of a resource the CPU
//! already owns. Vulkan has no such thing: an image is device-local and
//! cannot be mapped, so the read is the reverse of [`crate::upload`] -- a
//! host-visible buffer, a copy into it, a wait, and a map. That sequence is
//! exactly `vkCmdCopyImageToBuffer` plus two barriers, and getting it wrong
//! (from `UNDEFINED`, which *discards* the contents) is silent: the pixels
//! come back as whatever was in the memory, not as an error.
//!
//! It exists so a run can *look* at a texture rather than a number: a shader
//! that wrote the wrong channel, a format that is BGRA when the reader
//! assumed RGBA. It returns pixels the way [`crate::png::rgba_png`] wants them.
//!
//! Two limits are the existing API's, not this file's choice:
//!
//! - Only the four 8-bit RGBA formats are read, and only mip 0 of layer 0: a
//!   compressed or floating-point format would need a decode, and a wrong
//!   decode is a picture that looks plausible.
//! - `read_image_rgba` cannot know the layout the image is already in, and
//!   a barrier claiming `UNDEFINED` would throw the contents away, so it
//!   assumes [`vk::ImageLayout::GENERAL`] and [`read_image_rgba_in`] takes
//!   the layout for a caller that knows better.
//!
//! The image is left in `GENERAL`, which is the one layout every later use
//! accepts.

use ash::vk;

use crate::buffer::{Buffer, Usage};
use crate::command::Barrier;
use crate::device::Device;
use crate::footprint::ALIGNMENT;
use crate::heap::Heap;
use crate::image::Image;
use crate::resource::{Class, HEAP_ALIGNMENT};
use crate::sync::Fence;
use crate::upload::{byte_size, copy_for};

/// Per-pixel float diagnostics collected during HDR (`R32G32B32A32_SFLOAT` /
/// `R16G16B16A16_SFLOAT`) readback before tone-mapping clamps them to RGBA8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloatStats {
    pub nan_px: u64,
    pub inf_px: u64,
    pub neg_px: u64,
}

thread_local! {
    /// The `(mip, array slice)` the readers on this thread read (`with_subresource`).
    static SUB: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// The subresource being read back on this thread: `(0, 0)` unless inside [`with_subresource`].
fn current_sub() -> (u32, u32) {
    SUB.with(std::cell::Cell::get)
}

/// The size of the subresource being read.
fn sub_extent(image: &Image) -> vk::Extent2D {
    let e = image.extent();
    crate::clear_area::mip_extent(e.width, e.height, current_sub().0)
}

/// Runs `f` (a `read_image_*` call) over one mip and array slice of the image instead of
/// mip 0 / slice 0: what a pass over a sub-view of a resource drew (`VICTORY_TARGET_SUBVIEWS`).
pub fn with_subresource<R>(mip: u32, layer: u32, f: impl FnOnce() -> R) -> R {
    let before = SUB.with(|c| c.replace((mip, layer)));
    let out = f();
    SUB.with(|c| c.set(before));
    out
}

/// The pixels of `image`, as RGBA8 in row-major order, with its size.
///
/// `image` must be in [`vk::ImageLayout::GENERAL`] and have been created
/// with `TRANSFER_SRC`; the usage is checked, the layout is the caller's
/// promise because nothing in this crate tracks an image's layout.
///
/// A `B8G8R8A8` image is swizzled to RGBA here, in the one place that
/// knows the buffer's bytes are flat. Any other format is an error naming
/// the format rather than a guess at a decode.
pub fn read_image_rgba(device: &Device, image: &Image) -> Result<(u32, u32, Vec<u8>), String> {
    read_image_rgba_in(device, image, vk::ImageLayout::GENERAL)
}

/// [`read_image_rgba`] using the image's last recorded [`crate::target_layout`],
/// refusing `UNDEFINED` before submitting any barrier or copy.
pub fn read_image_rgba_tracked(
    device: &Device,
    image: &Image,
) -> Result<(u32, u32, Vec<u8>), String> {
    read_image_rgba_tracked_stats(device, image).map(|(w, h, rgba, _)| (w, h, rgba))
}

/// [`read_image_rgba_tracked`], also returning pre-tonemap [`FloatStats`] for
/// floating-point render targets (zeros for integer/UNORM formats).
pub fn read_image_rgba_tracked_stats(
    device: &Device,
    image: &Image,
) -> Result<(u32, u32, Vec<u8>, FloatStats), String> {
    let current = crate::target_layout::get(image.handle());
    if current == vk::ImageLayout::UNDEFINED {
        return Err("target layout is still UNDEFINED (not yet rendered)".to_owned());
    }
    read_image_rgba_in_stats(device, image, current)
}

/// [`read_image_rgba`] for a caller that knows the layout its image is in.
///
/// Whatever it was, the image is left in `GENERAL`.
pub fn read_image_rgba_in(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
) -> Result<(u32, u32, Vec<u8>), String> {
    read_image_rgba_in_stats(device, image, current).map(|(w, h, rgba, _)| (w, h, rgba))
}

/// The image's bytes as they are, row after row, for a format that is not a
/// picture (`R32_UINT` masks, ...), from its last recorded layout.
pub fn read_image_raw_tracked(device: &Device, image: &Image) -> Result<(u32, u32, Vec<u8>), String> {
    let current = crate::target_layout::get(image.handle());
    if current == vk::ImageLayout::UNDEFINED {
        return Err("target layout is still UNDEFINED (not yet rendered)".to_owned());
    }
    let extent = image.extent();
    let (width, height) = (extent.width, extent.height);
    if !image.description().usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        return Err(format!("a {width}x{height} {:?} image was not created with TRANSFER_SRC", image.format()));
    }
    // A depth/stencil image gives its depth aspect alone: 4 bytes a texel (D32), 2 (D16).
    let (size, aspect) = match image.format() {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => {
            (u64::from(width) * u64::from(height) * 4, vk::ImageAspectFlags::DEPTH)
        }
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => (u64::from(width) * u64::from(height) * 2, vk::ImageAspectFlags::DEPTH),
        f => (byte_size(f, width, height).ok_or_else(|| format!("{f:?} has no known byte size"))?, vk::ImageAspectFlags::COLOR),
    };
    staged_readback_aspect(device, image, current, width, height, size, aspect).map(|bytes| (width, height, bytes))
}

fn read_image_rgba_in_stats(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
) -> Result<(u32, u32, Vec<u8>, FloatStats), String> {
    let extent = sub_extent(image);
    let (width, height) = (extent.width, extent.height);
    if width == 0 || height == 0 {
        return Err(format!("a {width}x{height} image has no pixels to read"));
    }
    if !image
        .description()
        .usage
        .contains(vk::ImageUsageFlags::TRANSFER_SRC)
    {
        return Err(format!(
            "a {width}x{height} {:?} image was not created with TRANSFER_SRC, so nothing can copy \
             out of it",
            image.format()
        ));
    }
    // One channel order per format, decided once: a `B8G8R8A8` texel is the
    // same four bytes with red and blue the other way round, and every other
    // 8-bit format is not a picture this can name.
    let format = image.format();
    // The console's HDR intermediate is four floats a texel, so it takes the
    // float decode below rather than the byte-for-byte path: a linear buffer
    // written out as eight-bit channels is either black (anything under
    // 1/255) or white (anything over one), which is exactly the flat colour a
    // screenshot exists to rule out.
    let floats = matches!(
        format,
        vk::Format::R32G32B32A32_SFLOAT | vk::Format::R16G16B16A16_SFLOAT
    );
    let packed_rgb10a2 = format == vk::Format::A2B10G10R10_UNORM_PACK32;
    let swizzle = match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => false,
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => true,
        _ if floats || packed_rgb10a2 => false,
        other => {
            return Err(format!(
                "read_image_rgba: {other:?} is not an RGBA format, so its bytes are not pixels"
            ));
        }
    };
    let size = byte_size(image.format(), width, height)
        .ok_or_else(|| format!("{:?} has no known byte size", image.format()))?;

    // Vulkan 1.4 `hostImageCopy` avoids staging allocation + queue submit for
    // small/medium images, while huge 4K HDR targets (132 MiB) are far faster
    // via GPU DMA detiling (`staged_readback`: ~50 ms vs ~9 s CPU deswizzle).
    const HOST_COPY_MAX_BYTES: u64 = 4 << 20;
    let copied = if size <= HOST_COPY_MAX_BYTES
        && device.extensions.host_image_copy
        && image
            .description()
            .usage
            .contains(vk::ImageUsageFlags::HOST_TRANSFER)
    {
        host_readback(device, image, current, size as usize)?
    } else {
        staged_readback(device, image, current, width, height, size)?
    };
    let (mut rgba, float_stats) = if floats {
        float_rgba(format, &copied)
    } else if packed_rgb10a2 {
        (rgb10a2_rgba(&copied), FloatStats::default())
    } else {
        (copied, FloatStats::default())
    };
    if swizzle {
        for texel in rgba.chunks_exact_mut(4) {
            texel.swap(0, 2);
        }
    }
    Ok((width, height, rgba, float_stats))
}

/// Vulkan 1.4 `hostImageCopy` readback: waits for the queue, transitions the
/// image to `GENERAL` on the host if needed, and copies directly into CPU
/// memory with no staging heap or readback command submission.
fn host_readback(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
    size: usize,
) -> Result<Vec<u8>, String> {
    // Wait for prior GPU writes on the queue before the host reads the image.
    // SAFETY: `device.queue()` belongs to `device.device()`.
    // Held to the end: the host transition below needs the queue to stay idle.
    let _queue = device.queue_access();
    unsafe { device.device().queue_wait_idle(device.queue()) }
        .map_err(|e| format!("vkQueueWaitIdle before host readback: {e}"))?;
    if current != vk::ImageLayout::GENERAL {
        let transition = [vk::HostImageLayoutTransitionInfo::default()
            .image(image.handle())
            .old_layout(current)
            .new_layout(vk::ImageLayout::GENERAL)
            .subresource_range(image.whole())];
        // SAFETY: `host_image_copy` is enabled, the image carries
        // `HOST_TRANSFER`, and the queue is idle.
        unsafe { device.device().transition_image_layout(&transition) }
            .map_err(|e| format!("vkTransitionImageLayout (readback): {e}"))?;
    }
    let extent = sub_extent(image);
    let mut out = vec![0u8; size];
    let region = [vk::ImageToMemoryCopy::default()
        .host_pointer(out.as_mut_ptr().cast())
        .memory_row_length(0)
        .memory_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(image.aspects())
                .mip_level(current_sub().0)
                .base_array_layer(current_sub().1)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })];
    let info = vk::CopyImageToMemoryInfo::default()
        .src_image(image.handle())
        .src_image_layout(vk::ImageLayout::GENERAL)
        .regions(&region);
    // SAFETY: `out` is sized for the tightly-packed image extent and outlives
    // the synchronous host copy; the image is in `GENERAL` and idle.
    unsafe { device.device().copy_image_to_memory(&info) }
        .map_err(|e| format!("vkCopyImageToMemory: {e}"))?;
    tracing::debug!(
        width = extent.width,
        height = extent.height,
        bytes = size,
        "read back image via Vulkan 1.4 hostImageCopy"
    );
    Ok(out)
}

/// Fallback readback via a temporary host-visible staging buffer and queue
/// submission for devices without Vulkan 1.4 `hostImageCopy`.
fn staged_readback(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
    width: u32,
    height: u32,
    size: u64,
) -> Result<Vec<u8>, String> {
    staged_readback_aspect(device, image, current, width, height, size, vk::ImageAspectFlags::COLOR)
}

fn staged_readback_aspect(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
    width: u32,
    height: u32,
    size: u64,
    aspect: vk::ImageAspectFlags,
) -> Result<Vec<u8>, String> {
    // function returns; `Heap` has no `Drop` that frees, which is why the
    // `destroy` below is not optional.
    // One heap alignment on top of the pixels: `Heap` starts its cursor one
    // alignment past zero, so a heap of exactly the image's size has no room
    // for the buffer in it, and a small texture would fail rather than read.
    let mut staging = staging(device, size.saturating_add(HEAP_ALIGNMENT))?;
    // SAFETY: the heap was allocated on this device and nothing else refers
    // to it; the buffer lives in a scope that ends before the heap is
    // destroyed.
    let buffer = unsafe {
        Buffer::new(
            device.device(),
            &staging,
            size,
            // The floor a copy's offset must meet, not the heap's page size:
            // a 64 KiB-aligned buffer is one the small heaps above cannot hold.
            ALIGNMENT,
            Usage {
                transfer: true,
                ..Usage::default()
            },
        )
    }?;
    let mut in_flight: Option<Fence> = None;
    let result = (|| -> Result<Vec<u8>, String> {
        let pool = device.pool()?;
        let mut commands = pool.buffer()?;
        commands.begin()?;
        // `GENERAL` in, `TRANSFER_SRC_OPTIMAL` for the copy: a layout
        // transition named with the stages on each side, so the copy cannot
        // read before the preceding writes are visible.
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
            aspect: image.aspects(),
            from: current,
            to: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::TRANSFER,
            src_access: crate::command::ALL_WRITES,
            dst_access: vk::AccessFlags2::TRANSFER_READ,
        }]);
        // `copy_for` states the whole of mip 0, layer 0, tightly packed: the
        // buffer holds the image with no padding, which is what makes the
        // read below a straight `to_vec`.
        let mut copy = [copy_for(width, height)];
        copy[0].image_subresource.mip_level = current_sub().0;
        copy[0].image_subresource.base_array_layer = current_sub().1;
        copy[0].image_subresource.aspect_mask = aspect;
        // SAFETY: recording is open; the image is in the transfer source
        // layout the barrier just put it in and asks for `TRANSFER_SRC`
        // (checked above); the destination buffer asks for `TRANSFER_DST`
        // and is large enough for the tight extent; `copy` outlives the call.
        unsafe {
            commands.device().cmd_copy_image_to_buffer(
                commands.raw(),
                image.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.handle(),
                &copy,
            )
        };
        // Back to `GENERAL`, so a caller that samples or renders into the
        // image next is not reading a layout this left behind.
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
            aspect: image.aspects(),
            from: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::TRANSFER,
            dst: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::TRANSFER_READ,
            dst_access: crate::command::ALL_READS,
        }]);
        commands.end()?;
        // A fence rather than `vkDeviceWaitIdle`: only this submission has
        // to finish, and the wait is what makes the buffer's bytes readable.
        let fence = Fence::new(device)?;
        device.submit(&commands, &[], &[], fence.handle())?;
        in_flight = Some(fence);
        let fence = in_flight.as_ref().expect("just stored");
        // A *bounded* wait, not `vkWaitForFences(u64::MAX)`.
        //
        // Measured on this tree: the submission is accepted and the capture is
        // written, but an unbounded wait on its fence loses the device --
        // `VICTORY_READBACK_TEST=nofence` ran the same soak with no loss at
        // all. So the wait is polled with a ceiling and a stall timer of its
        // own: a fence that never signals is reported as such, with the device
        // still alive, instead of taking the whole run down with it.
        let started = std::time::Instant::now();
        const CEILING: std::time::Duration = std::time::Duration::from_millis(2000);
        loop {
            match fence.signalled_now() {
                Ok(true) => {
                    in_flight = None;
                    break;
                }
                Ok(false) => {}
                Err(why) => return Err(format!("a readback fence: {why}")),
            }
            if started.elapsed() > CEILING {
                return Err(format!(
                    "the readback's submission has not finished after {CEILING:?}: the copy is \
                     skipped rather than waited for, which is what loses the device"
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // SAFETY: the submission that wrote the buffer has finished, and
        // nothing else reads or writes this range.
        unsafe { buffer.read(0, size as usize) }
    })();
    if let Some(pending_fence) = in_flight {
        // Never free staging memory or the buffer while the submitted readback
        // command buffer's fence has not signalled (timeout or device hang).
        std::mem::forget(pending_fence);
        std::mem::forget(buffer);
        std::mem::forget(staging);
        return result;
    }
    // The heap's memory is freed only after the buffer that was bound into
    // it is dropped, so its `Drop` runs first.
    drop(buffer);
    // SAFETY: the device is the one the heap was allocated on, the GPU work
    // is finished (the fence above), and nothing else uses the memory.
    unsafe { staging.destroy(device.device()) };
    result
}

/// Unpacks `A2B10G10R10_UNORM_PACK32` (DXGI `R10G10B10A2_UNORM`, format 64)
/// into 8-bit RGBA for diagnostic `VICTORY_PASS_TARGETS=1` dumps.
fn rgb10a2_rgba(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for px in bytes.chunks_exact(4) {
        let w = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
        let r = (((w & 0x3ff) * 255 + 511) / 1023) as u8;
        let g = ((((w >> 10) & 0x3ff) * 255 + 511) / 1023) as u8;
        let b = ((((w >> 20) & 0x3ff) * 255 + 511) / 1023) as u8;
        let a = (((w >> 30) & 0x3) * 85) as u8;
        out.extend_from_slice(&[r, g, b, a]);
    }
    out
}

/// The eight-bit RGBA a float image's bytes are, tone-mapped.
///
/// The console renders into `R32G32B32A32_SFLOAT`/`R16G16B16A16_SFLOAT` at
/// the front of its pipeline, and a screenshot of a linear float buffer shown
/// without this is either black (values under 1/255) or white (anything over
/// one) -- which is exactly the "one flat clear colour" a screenshot exists to
/// rule out. The transform is the plain one: clamp to `[0, 1]`, then encode
/// with the sRGB transfer function, which is what a PNG viewer assumes.
pub fn float_rgba(format: vk::Format, bytes: &[u8]) -> (Vec<u8>, FloatStats) {
    let wide = matches!(format, vk::Format::R32G32B32A32_SFLOAT);
    let per = if wide { 16 } else { 8 };
    let lut = srgb_lut();
    let mut out = Vec::with_capacity((bytes.len() / per) * 4);
    let mut stats = FloatStats::default();
    let mut grid = crate::readback_grid::Collector::start();
    let encode_rgb = |v: f32| -> u8 {
        if v.is_finite() {
            lut[(v.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize]
        } else {
            0
        }
    };
    let encode_a = |v: f32| -> u8 {
        if v.is_finite() {
            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        } else {
            0
        }
    };
    let mut record = |r: f32, g: f32, b: f32, a: f32| {
        if r.is_nan() || g.is_nan() || b.is_nan() || a.is_nan() {
            stats.nan_px += 1;
        } else if r.is_infinite() || g.is_infinite() || b.is_infinite() || a.is_infinite() {
            stats.inf_px += 1;
        } else if r < 0.0 || g < 0.0 || b < 0.0 || a < 0.0 {
            stats.neg_px += 1;
        }
    };
    if wide {
        for px in bytes.chunks_exact(16) {
            let r = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_le_bytes([px[4], px[5], px[6], px[7]]);
            let b = f32::from_le_bytes([px[8], px[9], px[10], px[11]]);
            let a = f32::from_le_bytes([px[12], px[13], px[14], px[15]]);
            record(r, g, b, a);
            grid.add(r, g, b, a);
            out.extend_from_slice(&[encode_rgb(r), encode_rgb(g), encode_rgb(b), encode_a(a)]);
        }
    } else {
        for px in bytes.chunks_exact(8) {
            let r = half_to_float(u16::from_le_bytes([px[0], px[1]]));
            let g = half_to_float(u16::from_le_bytes([px[2], px[3]]));
            let b = half_to_float(u16::from_le_bytes([px[4], px[5]]));
            let a = half_to_float(u16::from_le_bytes([px[6], px[7]]));
            record(r, g, b, a);
            grid.add(r, g, b, a);
            out.extend_from_slice(&[encode_rgb(r), encode_rgb(g), encode_rgb(b), encode_a(a)]);
        }
    }
    grid.finish();
    (out, stats)
}

/// 12-bit-to-8-bit sRGB lookup table, computed once so 4K HDR readbacks do not
/// call `f32::powf` 25 million times per frame in debug builds.
fn srgb_lut() -> &'static [u8; 4096] {
    static LUT: std::sync::OnceLock<[u8; 4096]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; 4096];
        for (i, slot) in table.iter_mut().enumerate() {
            let v = i as f32 / 4095.0;
            *slot = (srgb_encode(v) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        table
    })
}

/// The sRGB transfer function, for one linear channel in `[0, 1]`.
fn srgb_encode(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// An IEEE half, as a float: every value a render target can hold, subnormals
/// and infinities included.
fn half_to_float(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = (half >> 10) & 0x1f;
    let mantissa = u32::from(half & 0x3ff);
    let bits = match exponent {
        0 => {
            if mantissa == 0 {
                sign
            } else {
                // A subnormal: renormalise it into a float's exponent, moving
                // the leading one left until it is where a normal half's is.
                let mut mantissa = mantissa;
                let mut exponent: i32 = 127 - 15 + 1;
                while mantissa & 0x400 == 0 {
                    mantissa <<= 1;
                    exponent -= 1;
                }
                sign | ((exponent as u32) << 23) | ((mantissa & 0x3ff) << 13)
            }
        }
        0x1f => sign | (0xff << 23) | (mantissa << 13),
        _ => sign | (u32::from(exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}
/// A host-visible heap of `size` bytes for the copy to land in.
///
/// [`Class::Readback`] is what this is: host-visible and *cached*, because
/// an uncached read of a whole image is the stall the class exists to
/// avoid. A unified-memory adapter that offers no cached host type fails
/// that requirement, so [`Class::Upload`]'s host-visible type is the
/// fallback rather than a texture that cannot be read on such a machine.
pub(crate) fn staging(device: &Device, size: u64) -> Result<Heap, String> {
    // SAFETY: the heap is used by this function's caller only, on this
    // device, and is destroyed before anything could outlive it.
    unsafe { device.heap(Class::Readback, size) }.or_else(|cached| {
        // SAFETY: as above.
        unsafe { device.heap(Class::Upload, size) }
            .map_err(|plain| format!("{cached}; and uncached: {plain}"))
    })
}
