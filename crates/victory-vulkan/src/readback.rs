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

/// [`read_image_rgba`] for a caller that knows the layout its image is in.
///
/// Whatever it was, the image is left in `GENERAL`.
pub fn read_image_rgba_in(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
) -> Result<(u32, u32, Vec<u8>), String> {
    let extent = image.extent();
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
    let swizzle = match image.format() {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => false,
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => true,
        other => {
            return Err(format!(
                "read_image_rgba: {other:?} is not an 8-bit RGBA format, so its bytes are not pixels"
            ));
        }
    };
    let size = byte_size(image.format(), width, height)
        .ok_or_else(|| format!("{:?} has no known byte size", image.format()))?;

    // The staging memory is a heap of its own and is destroyed before this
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
    let result = (|| -> Result<Vec<u8>, String> {
        let pool = device.pool()?;
        let mut commands = pool.buffer()?;
        commands.begin()?;
        // `GENERAL` in, `TRANSFER_SRC_OPTIMAL` for the copy: a layout
        // transition named with the stages on each side, so the copy cannot
        // read before the preceding writes are visible.
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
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
        let copy = [copy_for(width, height)];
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
        fence.wait()?;
        // SAFETY: the submission that wrote the buffer has finished, and
        // nothing else reads or writes this range.
        unsafe { buffer.read(0, size as usize) }
    })();
    // The heap's memory is freed only after the buffer that was bound into
    // it is dropped, so its `Drop` runs first.
    drop(buffer);
    // SAFETY: the device is the one the heap was allocated on, the GPU work
    // is finished (the fence above), and nothing else uses the memory.
    unsafe { staging.destroy(device.device()) };
    let mut rgba = result?;
    if swizzle {
        for texel in rgba.chunks_exact_mut(4) {
            texel.swap(0, 2);
        }
    }
    Ok((width, height, rgba))
}

/// A host-visible heap of `size` bytes for the copy to land in.
///
/// [`Class::Readback`] is what this is: host-visible and *cached*, because
/// an uncached read of a whole image is the stall the class exists to
/// avoid. A unified-memory adapter that offers no cached host type fails
/// that requirement, so [`Class::Upload`]'s host-visible type is the
/// fallback rather than a texture that cannot be read on such a machine.
fn staging(device: &Device, size: u64) -> Result<Heap, String> {
    // SAFETY: the heap is used by this function's caller only, on this
    // device, and is destroyed before anything could outlive it.
    unsafe { device.heap(Class::Readback, size) }.or_else(|cached| {
        // SAFETY: as above.
        unsafe { device.heap(Class::Upload, size) }
            .map_err(|plain| format!("{cached}; and uncached: {plain}"))
    })
}
