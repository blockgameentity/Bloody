//! Compute dispatch, and moving bytes between buffers and images.
//!
//! Transfers are here rather than with the drawing calls because they are
//! the half of a frame that runs with no rendering pass open: a copy must
//! be outside `begin_rendering`/`end_rendering`, and keeping the two groups
//! apart in the source is what makes that visible.
//!
//! Every copy takes the extent and the full-image range from the caller's
//! data rather than guessing: a caller that copies half an image and a
//! helper that assumes whole rows disagree in silence, and the image that
//! comes out is wrong in a way no test catches.

use ash::vk;

use super::record::{CommandBuffer, whole};

/// The subresource range of a whole colour image.
pub fn whole_image() -> vk::ImageSubresourceRange {
    whole()
}

/// One buffer-to-image copy covering `extent` from the image's origin.
///
/// `buffer_row_length` and `buffer_image_height` are zero, which Vulkan
/// reads as "tightly packed": the bytes in the buffer are exactly the image
/// with no padding between rows. A caller with a padded staging buffer
/// builds its own `vk::BufferImageCopy` — this helper is the common case,
/// stated once so it cannot be got subtly wrong per call site.
pub fn buffer_image_copy(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

impl CommandBuffer<'_> {
    /// Copies `extent` from `src` (at `src_offset`) into `image`.
    ///
    /// The image must already be in `TRANSFER_DST_OPTIMAL` (or
    /// `GENERAL`): the layout transition is a
    /// [`barrier`](CommandBuffer::barrier) the caller states, because only
    /// the caller knows what the image's previous contents were.
    pub fn copy_buffer_to_image(
        &self,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        image: vk::Image,
        extent: vk::Extent2D,
        regions: &[vk::BufferImageCopy],
    ) {
        let packed = [buffer_image_copy(extent)];
        let regions = if regions.is_empty() {
            &packed[..]
        } else {
            regions
        };
        let regions: Vec<vk::BufferImageCopy> = regions
            .iter()
            .map(|region| region.buffer_offset(region.buffer_offset + src_offset))
            .collect();
        // SAFETY: recording is open; the image is in a transfer destination
        // layout and `src` was created with `TRANSFER_SRC`, both of which
        // are the caller's obligation, and the regions borrow for the call.
        unsafe {
            self.device().cmd_copy_buffer_to_image(
                self.raw(),
                src,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
    }

    /// Copies `size` bytes from `src` to `dst`.
    pub fn copy_buffer(
        &self,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        dst: vk::Buffer,
        dst_offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        if size == 0 {
            return;
        }
        let regions = [vk::BufferCopy {
            src_offset,
            dst_offset,
            size,
        }];
        // SAFETY: recording is open; both buffers are in the layouts and
        // usages a transfer needs, and the region borrows for the call.
        unsafe {
            self.device()
                .cmd_copy_buffer(self.raw(), src, dst, &regions)
        };
    }

    /// Clears `image` to one colour, over its whole single-mip level.
    ///
    /// `layout` must be `TRANSFER_DST_OPTIMAL` or `GENERAL`; a clear is a
    /// transfer, so it cannot be recorded inside a rendering pass and the
    /// image must have been transitioned first.
    pub fn clear_color_image(&self, image: vk::Image, layout: vk::ImageLayout, color: [f32; 4]) {
        let clear = vk::ClearColorValue { float32: color };
        let ranges = [whole_image()];
        // SAFETY: recording is open, the image is in a layout a clear may
        // write, and the range and the colour borrow for the call.
        unsafe {
            self.device()
                .cmd_clear_color_image(self.raw(), image, layout, &clear, &ranges);
        }
    }

    /// Dispatches `x` by `y` by `z` workgroups.
    pub fn dispatch(&self, x: u32, y: u32, z: u32) {
        // SAFETY: recording is open with a compute pipeline bound; a zero
        // workgroup count is legal and runs nothing.
        unsafe { self.device().cmd_dispatch(self.raw(), x, y, z) };
    }
}
