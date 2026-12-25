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

/// The bytes an image of `format` at `width` x `height` x `depth` needs,
/// tightly packed across all `depth` slices.
pub fn byte_size_3d(format: vk::Format, width: u32, height: u32, depth: u32) -> Option<u64> {
    byte_size(format, width, height)?.checked_mul(u64::from(depth))
}

/// The `VkBufferImageCopy` for a tightly packed 2D image.
///
/// `buffer_row_length` and `buffer_image_height` are zero, which Vulkan
/// reads as "tightly packed": the bytes in the buffer are the image with no
/// padding between rows, which is what a packed upload has. A caller with a
/// padded staging buffer builds its own `VkBufferImageCopy` — see
/// [`crate::command::transfer::buffer_image_copy`].
pub fn copy_for(width: u32, height: u32) -> vk::BufferImageCopy {
    copy_for_3d(width, height, 1)
}

/// The `VkBufferImageCopy` for a tightly packed image of `width` x `height` x
/// `depth` (mip 0, layer 0, `layer_count = 1`).
pub fn copy_for_3d(width: u32, height: u32, depth: u32) -> vk::BufferImageCopy {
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
            depth,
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
            copy: copy_for_3d(description.width, description.height, description.depth),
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
        let copy = [self
            .copy
            .buffer_offset(self.copy.buffer_offset + staging_offset)];
        // SAFETY: recording is open, the image is in a transfer destination
        // layout (the barrier above), and the copy borrows for the call.
        unsafe {
            commands.device().cmd_copy_buffer_to_image(
                commands.raw(),
                staging,
                self.image.handle(),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            )
        };
        if after != vk::ImageLayout::UNDEFINED {
            let mut dst = vk::PipelineStageFlags2::ALL_GRAPHICS
                | vk::PipelineStageFlags2::COMPUTE_SHADER;
            if commands
                .backend_device()
                .extensions
                .ray_tracing
                .ray_tracing_pipeline
            {
                dst |= vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR;
            }
            commands.barrier(&[crate::command::Barrier::Image {
                image: self.image.handle(),
                aspect: crate::format::aspect(self.image.format()),
                from: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                to: after,
                src: vk::PipelineStageFlags2::TRANSFER,
                dst,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            }]);
        }
        let _ = range;
    }
}

/// Bytes into mip 0 of a fresh image, which ends in
/// `SHADER_READ_ONLY_OPTIMAL`.
///
/// By default through the staging ring ([`crate::staging`]): the copy is on
/// the queue when this returns and every later submission sees the finished
/// image. An image made with `HOST_TRANSFER` (`VICTORY_HOST_IMAGE_COPY=1`)
/// is written by `vkCopyMemoryToImage` instead.
pub fn upload(device: &Device, image: &Image, bytes: &[u8]) -> Result<(), String> {
    upload_with_layout(device, image, bytes, false)
}

/// Like [`upload`], ending directly in `GENERAL` layout when `general` is
/// `true` (saving a second `transition_to_general` submission for GPU-writable
/// textures).
pub fn upload_with_layout(
    device: &Device,
    image: &Image,
    bytes: &[u8],
    general: bool,
) -> Result<(), String> {
    let description = image.description();
    let needed = byte_size_3d(
        description.format,
        description.width,
        description.height,
        description.depth,
    )
    .ok_or_else(|| format!("{:?} has no known byte size", description.format))?;
    if (bytes.len() as u64) < needed {
        return Err(format!(
            "{} bytes for an image that needs {needed}",
            bytes.len()
        ));
    }
    if crate::host_copy::usable(device, image) {
        crate::host_copy::host_upload(device, image, &bytes[..needed as usize])?;
        if general {
            transition_to_general(device, image)?;
        }
        return Ok(());
    }
    let to_layout = if general {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    };
    device
        .uploads()?
        .upload_with_layout(device, image, &bytes[..needed as usize], to_layout)
}

/// [`upload`] for every level in `levels` (`((mip, layer), tight rows of the
/// whole level)`) of a fresh image: through the staging ring in one
/// submission, or batched in one `vkCopyMemoryToImage` call with host copy.
pub fn upload_levels(
    device: &Device,
    image: &Image,
    levels: &[((u32, u32), &[u8])],
) -> Result<(), String> {
    upload_levels_with_layout(device, image, levels, false)
}

/// Like [`upload_levels`], ending directly in `GENERAL` layout when `general`
/// is `true` so GPU-writable textures avoid a second transition submission.
pub fn upload_levels_with_layout(
    device: &Device,
    image: &Image,
    levels: &[((u32, u32), &[u8])],
    general: bool,
) -> Result<(), String> {
    if crate::host_copy::usable(device, image) {
        crate::host_copy::host_upload_levels(device, image, levels)?;
        if general {
            transition_to_general(device, image)?;
        }
        return Ok(());
    }
    let to_layout = if general {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    };
    device
        .uploads()?
        .upload_levels_with_layout(device, image, levels, to_layout)
}

/// Re-copies the texel rectangle `(x, y, width, height)` of mip 0 from
/// `mip0`, the image's whole mip 0 laid out tightly as [`upload`] reads it,
/// into an image [`upload`] already filled (so it is in
/// `SHADER_READ_ONLY_OPTIMAL`). The rest of the image keeps what it has,
/// which is what a title's `CopyTextureRegion` into part of a texture means.
///
/// Through the staging ring only the rows of the rectangle travel (widened to
/// block edges), and the copy waits for submissions already on the queue on
/// the GPU; a `HOST_TRANSFER` image is written in place by the host.
///
/// # Safety
///
/// `mip0` must be readable for the image's whole mip 0
/// ([`byte_size`]` (format, width, height)` bytes).
pub unsafe fn refresh_region(
    device: &Device,
    image: &Image,
    mip0: *const u8,
    rect: (u32, u32, u32, u32),
) -> Result<(), String> {
    if crate::host_copy::usable(device, image) {
        // SAFETY: the caller's contract.
        return unsafe { crate::host_copy::host_refresh_region(device, image, mip0, rect) };
    }
    // SAFETY: the caller's contract.
    unsafe { device.uploads()?.refresh_region(device, image, mip0, rect) }
}

/// Bytes `refresh_level` reads for mip `mip` of an image of `width` x
/// `height` texels: the mip's rows of blocks, tightly packed.
pub fn level_bytes(format: vk::Format, width: u32, height: u32, mip: u32) -> Option<u64> {
    level_bytes_3d(format, width, height, 1, mip)
}

/// Bytes `refresh_level` reads for mip `mip` of a 3D (or 1D/2D with `depth=1`)
/// image of `width` x `height` x `depth` texels across all `(depth >> mip).max(1)`
/// depth slices, tightly packed.
pub fn level_bytes_3d(
    format: vk::Format,
    width: u32,
    height: u32,
    depth: u32,
    mip: u32,
) -> Option<u64> {
    let m = mip.min(31);
    byte_size_3d(
        format,
        (width >> m).max(1),
        (height >> m).max(1),
        (depth >> m).max(1),
    )
}

/// Copies the whole of mip `mip`, array layer `layer`, from `rows` (tightly
/// packed rows of blocks, [`level_bytes`] long) into an image [`upload`]
/// already filled (so it is in `SHADER_READ_ONLY_OPTIMAL`, every mip of it):
/// what a title's GPU wrote into the texture's memory after the image was
/// made reaches the image's own level.
pub fn refresh_level(
    device: &Device,
    image: &Image,
    mip: u32,
    layer: u32,
    rows: &[u8],
) -> Result<(), String> {
    if crate::host_copy::usable(device, image) {
        return crate::host_copy::host_refresh_level(device, image, mip, layer, rows);
    }
    device
        .uploads()?
        .refresh_level(device, image, mip, layer, rows)
}

/// Ensures `image` is in `VK_IMAGE_LAYOUT_GENERAL` on the graphics queue
/// (needed before binding a freshly created or uploaded image to Set 2).
pub fn transition_to_general(device: &Device, image: &Image) -> Result<(), String> {
    device.uploads()?.transition_to_general(device, image)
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
        assert_eq!(
            level_bytes(bc7, 2048, 2048, 10),
            Some(16),
            "2x2 texels is one block"
        );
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
        assert_eq!(
            byte_size(vk::Format::BC1_RGBA_UNORM_BLOCK, 5, 5),
            Some(4 * 8)
        );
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

        let copy3d = copy_for_3d(33, 33, 33);
        assert_eq!(
            copy3d.image_extent,
            vk::Extent3D {
                width: 33,
                height: 33,
                depth: 33,
            }
        );
        assert_eq!(copy3d.image_subresource.layer_count, 1);
    }

    #[test]
    fn three_d_byte_size_and_mip_levels_scale_depth() {
        let rgba = vk::Format::R8G8B8A8_UNORM;
        assert_eq!(byte_size_3d(rgba, 33, 33, 33), Some(33 * 33 * 33 * 4));
        assert_eq!(level_bytes_3d(rgba, 8, 8, 4, 0), Some(8 * 8 * 4 * 4));
        assert_eq!(level_bytes_3d(rgba, 8, 8, 4, 1), Some(4 * 4 * 2 * 4));
        assert_eq!(level_bytes_3d(rgba, 8, 8, 4, 2), Some(2 * 2 * 1 * 4));
        assert_eq!(level_bytes_3d(rgba, 8, 8, 4, 3), Some(4));
    }
}
