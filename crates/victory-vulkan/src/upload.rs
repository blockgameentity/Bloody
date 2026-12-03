//! Uploading bytes into a texture: what `CopyTextureRegion` is for.
//!
//! A title's texture bytes arrive in CPU memory. Vulkan cannot write a
//! device-local image from the host, so the transfer is `Map`-and-copy into
//! a staging buffer, then `vkCmdCopyBufferToImage` — the same two steps a
//! console title's `CopyTextureRegion` performs, and the reason a texture's
//! `usage` must include `TRANSFER_DST`.
//!
//! Two things are easy to get wrong here and both are stated once in this
//! module rather than at each call site:
//!
//! - **The block size.** A compressed format is copied in 4x4 blocks, so a
//!   1280x720 `BC1` texture is 320x180 blocks and its row pitch is the
//!   *block* count, not the texel count. A buffer smaller than the image
//!   needs is silently read past its end by the driver.
//! - **The layout transition.** An image starts `UNDEFINED` and a copy needs
//!   `TRANSFER_DST_OPTIMAL`; the transition is a barrier the caller records,
//!   because only the caller knows whether the image had contents.
//!
//! [`upload`] does the whole sequence for the common case — one mip, one
//! layer, a fresh image — and [`Upload::whole`]/[`Upload::record`] is the
//! shape a caller with its own staging memory or its own barriers needs.

use ash::vk;

use crate::command::CommandBuffer;
use crate::device::Device;
use crate::image::Image;
use crate::resource::Class;

/// The bytes an image of `format` at `width` x `height` needs, tightly
/// packed.
///
/// Compressed formats are measured in blocks and their `size` is a *bit*
/// count, so the arithmetic is not `width * height * size`: a `BC1` block is
/// 8 bytes for 4x4 texels, and an image whose dimensions are not a multiple
/// of four still needs a whole block on each edge.
pub fn byte_size(format: vk::Format, width: u32, height: u32) -> Option<u64> {
    // One table, in [`crate::footprint`]: a second copy of the block
    // geometry is a second place to be wrong about a compressed format.
    let (block_x, block_y, bytes_per_block) = crate::footprint::block_size(format)?;
    let blocks_x = width.div_ceil(block_x) as u64;
    let blocks_y = height.div_ceil(block_y) as u64;
    Some(blocks_x * blocks_y * bytes_per_block)
}

/// The `VkBufferImageCopy` for a tightly packed image of `format`.
///
/// `buffer_row_length` and `buffer_image_height` are zero, which Vulkan
/// reads as "tightly packed": the bytes in the buffer are the image with no
/// padding between rows, which is what a packed upload has. A caller with a
/// padded staging buffer builds its own `VkBufferImageCopy` — see
/// [`crate::command::transfer::buffer_image_copy`].
pub fn copy_for(width: u32, height: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
}

/// What an upload needs: an image, the bytes, and the staging memory.
///
/// The staging heap is the caller's, so a title that uploads a hundred
/// textures from one block of memory maps it once instead of once per
/// texture. [`upload`] is the convenience for one texture.
pub struct Upload<'a> {
    /// The image the bytes go into. It must have been created with
    /// `TRANSFER_DST` in its usage, which [`crate::image::default_usage`]
    /// includes.
    pub image: &'a Image,
    /// Where in the image, and how big, as one copy.
    pub copy: vk::BufferImageCopy,
}

impl<'a> Upload<'a> {
    /// An upload of `image`'s first mip and first layer, whole.
    pub fn whole(image: &'a Image) -> Upload<'a> {
        let description = image.description();
        Upload {
            image,
            copy: copy_for(description.width, description.height),
        }
    }

    /// Records `bytes` from `staging` into `image` on `commands`.
    ///
    /// The two barriers are recorded here because the sequence is fixed: the
    /// image goes from whatever it was in to `TRANSFER_DST_OPTIMAL`, the
    /// copy runs, and it goes to `TRANSFER_DST_OPTIMAL`'s successor named by
    /// `after` (a sampled-read transition, usually) — or is left alone when
    /// `after` is `ImageLayout::UNDEFINED`, which a caller that records its
    /// own barrier wants.
    ///
    /// `commands` must be recording. `staging` must be host-visible.
    pub fn record(
        &self,
        commands: &CommandBuffer<'_>,
        staging: vk::Buffer,
        staging_offset: vk::DeviceSize,
        before: vk::ImageLayout,
        after: vk::ImageLayout,
    ) {
        let range = self.image.whole();
        commands.barrier(&[crate::command::Barrier::Image {
            image: self.image.handle(),
            aspect: crate::format::aspect(self.image.format()),
            from: before,
            to: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            src: vk::PipelineStageFlags2::TOP_OF_PIPE,
            dst: vk::PipelineStageFlags2::TRANSFER,
            src_access: vk::AccessFlags2::empty(),
            dst_access: vk::AccessFlags2::TRANSFER_WRITE,
        }]);
        let copy = [self.copy.buffer_offset(self.copy.buffer_offset + staging_offset)];
        // SAFETY: recording is open, the image is in a transfer destination
        // layout (the barrier above), and the copy borrows for the call.
        unsafe {
            commands
                .device()
                .cmd_copy_buffer_to_image(
                    commands.raw(),
                    staging,
                    self.image.handle(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy,
                )
        };
        if after != vk::ImageLayout::UNDEFINED {
            commands.barrier(&[crate::command::Barrier::Image {
                image: self.image.handle(),
                aspect: crate::format::aspect(self.image.format()),
                from: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                to: after,
                src: vk::PipelineStageFlags2::TRANSFER,
                dst: vk::PipelineStageFlags2::ALL_COMMANDS,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            }]);
        }
        let _ = range;
    }
}

/// A staging heap big enough for one image, and the upload into it.
///
/// The heap is host-visible and device-local when the machine has a
/// `BAR`-style type, and the caller keeps it alive until the copy has been
/// submitted — this function submits and waits, so it is gone by the time it
/// returns.
pub fn upload(device: &Device, image: &Image, bytes: &[u8]) -> Result<(), String> {
    let description = image.description();
    let needed = byte_size(description.format, description.width, description.height)
        .ok_or_else(|| format!("{:?} has no known byte size", description.format))?;
    if (bytes.len() as u64) < needed {
        return Err(format!(
            "{} bytes for an image that needs {needed}",
            bytes.len()
        ));
    }
    if device.extensions.host_image_copy
        && description.usage.contains(vk::ImageUsageFlags::HOST_TRANSFER)
    {
        return host_upload(device, image, &bytes[..needed as usize]);
    }
    // SAFETY: the device is live, and the heap is freed before this function
    // returns, so it cannot outlive the device.
    let staging = unsafe { device.heap(Class::Upload, needed)? };
    // SAFETY: nothing else reads or writes this range, and it was just
    // allocated for exactly this purpose.
    unsafe {
        staging
            .with(0, needed, |mapped| {
                mapped.copy_from_slice(&bytes[..needed as usize])
            })
            .ok_or_else(|| "the staging heap is not mapped".to_owned())?;
    }
    let Some(buffer) = staging.buffer() else {
        return Err("the staging heap has no buffer".to_owned());
    };
    let pool = device.pool()?;
    let mut commands = pool.buffer()?;
    commands.begin()?;
    Upload::whole(image).record(
        &commands,
        buffer,
        0,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    commands.end()?;
    device.submit(&commands, &[], &[], vk::Fence::null())?;
    // The staging memory is about to be freed and the copy reads it, so this
    // is the one place a wait is not optional.
    // SAFETY: the device is ours and idle is what a finished upload needs.
    let _queue = device.queue_access();
    unsafe { device.device().device_wait_idle() }
        .map_err(|e| format!("vkDeviceWaitIdle after upload: {e}"))?;
    drop(staging);
    Ok(())
}

/// Vulkan 1.4 `hostImageCopy` fast path: transitions the image on the host and
/// copies directly from CPU memory without a staging buffer or queue submit.
fn host_upload(device: &Device, image: &Image, bytes: &[u8]) -> Result<(), String> {
    let description = image.description();
    let transition = [vk::HostImageLayoutTransitionInfo::default()
        .image(image.handle())
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .subresource_range(image.whole())];
    // SAFETY: `host_image_copy` is enabled on `device`, the image carries
    // `HOST_TRANSFER`, and `transition` borrows for the call.
    unsafe { device.device().transition_image_layout(&transition) }
        .map_err(|e| format!("vkTransitionImageLayout (upload): {e}"))?;

    let region = [vk::MemoryToImageCopy::default()
        .host_pointer(bytes.as_ptr().cast())
        .memory_row_length(0)
        .memory_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(crate::format::aspect(description.format))
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width: description.width,
            height: description.height,
            depth: 1,
        })];
    let info = vk::CopyMemoryToImageInfo::default()
        .dst_image(image.handle())
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&region);
    // SAFETY: `bytes` covers the tightly-packed image extent and outlives the
    // synchronous host copy; the image is in `SHADER_READ_ONLY_OPTIMAL`.
    unsafe { device.device().copy_memory_to_image(&info) }
        .map_err(|e| format!("vkCopyMemoryToImage: {e}"))?;
    crate::stats::host_copy(bytes.len() as u64);
    tracing::debug!(
        width = description.width,
        height = description.height,
        bytes = bytes.len(),
        "uploaded image via Vulkan 1.4 hostImageCopy"
    );
    Ok(())
}

/// Re-copies the texel rectangle `(x, y, width, height)` of mip 0 from
/// `mip0`, the image's whole mip 0 laid out tightly as [`upload`] reads it,
/// into an image [`upload`] already filled (so it is in
/// `SHADER_READ_ONLY_OPTIMAL`). A host copy and no transition: the rest of
/// the image keeps what it has, which is what a title's `CopyTextureRegion`
/// into part of a texture means.
///
/// # Safety
///
/// `mip0` must be readable for the image's whole mip 0
/// ([`byte_size`]` (format, width, height)` bytes).
pub unsafe fn refresh_region(
    device: &Device,
    image: &Image,
    mip0: *const u8,
    (x, y, width, height): (u32, u32, u32, u32),
) -> Result<(), String> {
    let description = image.description();
    if !(device.extensions.host_image_copy
        && description.usage.contains(vk::ImageUsageFlags::HOST_TRANSFER))
    {
        return Err("no host image copy for this image".to_owned());
    }
    if x.saturating_add(width) > description.width || y.saturating_add(height) > description.height
    {
        return Err(format!(
            "({x}, {y}) + {width}x{height} is outside {}x{}",
            description.width, description.height
        ));
    }
    let (block_w, block_h, element) = crate::footprint::block_size(description.format)
        .ok_or_else(|| format!("{:?} has no known block size", description.format))?;
    let row = u64::from(description.width.div_ceil(block_w)) * element;
    let at = u64::from(y / block_h) * row + u64::from(x / block_w) * element;
    let region = [vk::MemoryToImageCopy::default()
        // SAFETY: `at` lies inside mip 0, which the caller vouches for.
        .host_pointer(unsafe { mip0.add(at as usize) }.cast())
        .memory_row_length(description.width)
        .memory_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(crate::format::aspect(description.format))
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })];
    let info = vk::CopyMemoryToImageInfo::default()
        .dst_image(image.handle())
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&region);
    // SAFETY: the rows read lie in mip 0 (checked against the extent above
    // and vouched for by the caller); the image is in the layout named.
    unsafe { device.device().copy_memory_to_image(&info) }
        .map_err(|e| format!("vkCopyMemoryToImage (region): {e}"))?;
    crate::stats::host_copy(u64::from(height.div_ceil(block_h)) * u64::from(width.div_ceil(block_w)) * element);
    Ok(())
}

/// Bytes `refresh_level` reads for mip `mip` of an image of `width` x
/// `height` texels: the mip's rows of blocks, tightly packed.
pub fn level_bytes(format: vk::Format, width: u32, height: u32, mip: u32) -> Option<u64> {
    byte_size(format, (width >> mip).max(1), (height >> mip).max(1))
}

/// Copies the whole of mip `mip`, array layer `layer`, from `rows` (tightly
/// packed rows of blocks, [`level_bytes`] long) into an image [`upload`]
/// already filled (so it is in `SHADER_READ_ONLY_OPTIMAL`, every mip of it).
/// A host copy and no transition, like [`refresh_region`]: what a title's GPU
/// wrote into the texture's memory after the image was made reaches the
/// image's own level.
pub fn refresh_level(device: &Device, image: &Image, mip: u32, layer: u32, rows: &[u8]) -> Result<(), String> {
    let description = image.description();
    if !(device.extensions.host_image_copy && description.usage.contains(vk::ImageUsageFlags::HOST_TRANSFER)) {
        return Err("no host image copy for this image".to_owned());
    }
    if mip >= description.mips || layer >= description.layers {
        return Err(format!("mip {mip} layer {layer} is outside the image"));
    }
    let (width, height) = ((description.width >> mip).max(1), (description.height >> mip).max(1));
    let needed = level_bytes(description.format, description.width, description.height, mip)
        .ok_or_else(|| format!("{:?} has no known byte size", description.format))?;
    if (rows.len() as u64) < needed {
        return Err(format!("{} bytes for a level that needs {needed}", rows.len()));
    }
    let region = [vk::MemoryToImageCopy::default()
        .host_pointer(rows.as_ptr().cast())
        .memory_row_length(0)
        .memory_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(crate::format::aspect(description.format))
                .mip_level(mip)
                .base_array_layer(layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D { width, height, depth: 1 })];
    let info = vk::CopyMemoryToImageInfo::default()
        .dst_image(image.handle())
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&region);
    // SAFETY: `rows` covers the level (checked above) and outlives the
    // synchronous host copy; the image is in the layout named, and the level
    // and layer are inside it.
    unsafe { device.device().copy_memory_to_image(&info) }.map_err(|e| format!("vkCopyMemoryToImage (level): {e}"))?;
    crate::stats::host_copy(needed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A level is the mip's own rows of blocks: mip 3 of 2048x2048 BC7 is
    /// 256x256 texels, 64x64 blocks, and mips past the last block are one
    /// block.
    #[test]
    fn a_level_is_measured_at_its_own_size() {
        let bc7 = vk::Format::BC7_UNORM_BLOCK;
        assert_eq!(level_bytes(bc7, 2048, 2048, 0), Some(512 * 512 * 16));
        assert_eq!(level_bytes(bc7, 2048, 2048, 3), Some(64 * 64 * 16));
        assert_eq!(level_bytes(bc7, 2048, 2048, 10), Some(16), "2x2 texels is one block");
        assert_eq!(level_bytes(bc7, 2048, 2048, 11), Some(16));
    }

    /// A compressed format is measured in 4x4 blocks: 1280x720 `BC1` is
    /// 320x180 blocks of 8 bytes, which is 460,800 — not 1280*720*8.
    #[test]
    fn a_compressed_format_is_measured_in_blocks() {
        assert_eq!(
            byte_size(vk::Format::BC1_RGBA_UNORM_BLOCK, 1280, 720),
            Some(320 * 180 * 8)
        );
        assert_eq!(
            byte_size(vk::Format::BC3_UNORM_BLOCK, 256, 256),
            Some(64 * 64 * 16)
        );
        // An image whose edge is not a multiple of four still needs a whole
        // block there: 5x5 BC1 is 2x2 blocks, not 1x1.
        assert_eq!(byte_size(vk::Format::BC1_RGBA_UNORM_BLOCK, 5, 5), Some(4 * 8));
    }

    #[test]
    fn an_uncompressed_format_is_one_texel_per_block() {
        assert_eq!(
            byte_size(vk::Format::R8G8B8A8_UNORM, 1920, 1080),
            Some(1920 * 1080 * 4)
        );
        assert_eq!(
            byte_size(vk::Format::R32G32B32A32_SFLOAT, 4, 4),
            Some(4 * 4 * 16)
        );
        assert_eq!(
            byte_size(vk::Format::R16G16B16A16_SFLOAT, 2, 2),
            Some(2 * 2 * 8)
        );
        // A format with no size at all is `None`, not a guess.
        assert_eq!(byte_size(vk::Format::UNDEFINED, 16, 16), None);
    }

    /// The copy states the whole image, tightly packed: a row length of zero
    /// is Vulkan for "no padding", which is what a packed upload is.
    #[test]
    fn a_copy_covers_the_whole_first_mip() {
        let copy = copy_for(640, 360);
        assert_eq!(copy.image_extent.width, 640);
        assert_eq!(copy.image_extent.height, 360);
        assert_eq!(copy.image_extent.depth, 1);
        assert_eq!(copy.image_subresource.mip_level, 0);
        assert_eq!(copy.image_subresource.base_array_layer, 0);
        assert_eq!(copy.image_subresource.layer_count, 1);
        assert_eq!(copy.buffer_row_length, 0, "zero is tightly packed");
        assert_eq!(copy.buffer_image_height, 0);
        assert_eq!(copy.buffer_offset, 0);
    }
}
