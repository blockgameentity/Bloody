//! The `VK_EXT_host_image_copy` paths of [`crate::upload`]: used only for an
//! image made with `HOST_TRANSFER` (`VICTORY_HOST_IMAGE_COPY=1`; see
//! [`crate::staging`] for why that is not the default).

use ash::vk;

use crate::device::Device;
use crate::image::Image;
use crate::upload::level_bytes_3d;

/// Whether `image` can be written by host image copy on `device`.
pub(crate) fn usable(device: &Device, image: &Image) -> bool {
    device.extensions.host_image_copy
        && image
            .description()
            .usage
            .contains(vk::ImageUsageFlags::HOST_TRANSFER)
}

/// Vulkan 1.4 `hostImageCopy` fast path: transitions the image on the host and
/// copies directly from CPU memory without a staging buffer or queue submit.
pub(crate) fn host_upload(device: &Device, image: &Image, bytes: &[u8]) -> Result<(), String> {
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
            depth: description.depth,
        })];
    let info = vk::CopyMemoryToImageInfo::default()
        .dst_image(image.handle())
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&region);
    // SAFETY: `bytes` covers the tightly-packed image extent and outlives the
    // synchronous host copy; the image is in `SHADER_READ_ONLY_OPTIMAL`.
    unsafe { device.device().copy_memory_to_image(&info) }
        .map_err(|e| format!("vkCopyMemoryToImage: {e}"))?;
    crate::target_layout::set_writer(
        image.handle(),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        crate::target_layout::TargetWriter::TRANSFER,
    );
    crate::stats::host_copy(bytes.len() as u64);
    tracing::debug!(
        width = description.width,
        height = description.height,
        bytes = bytes.len(),
        "uploaded image via Vulkan 1.4 hostImageCopy"
    );
    Ok(())
}

/// [`crate::upload::refresh_region`] by host copy: the rows of the rectangle,
/// written where they are, no transition.
///
/// # Safety
///
/// `mip0` must be readable for the image's whole mip 0.
pub(crate) unsafe fn host_refresh_region(
    device: &Device,
    image: &Image,
    mip0: *const u8,
    (x, y, width, height): (u32, u32, u32, u32),
) -> Result<(), String> {
    let description = image.description();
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
    crate::stats::host_copy(
        u64::from(height.div_ceil(block_h)) * u64::from(width.div_ceil(block_w)) * element,
    );
    Ok(())
}

/// [`crate::upload::refresh_level`] by host copy.
pub(crate) fn host_refresh_level(
    device: &Device,
    image: &Image,
    mip: u32,
    layer: u32,
    rows: &[u8],
) -> Result<(), String> {
    let description = image.description();
    if mip >= description.mips || layer >= description.array_layers() {
        return Err(format!("mip {mip} layer {layer} is outside the image"));
    }
    let width = (description.width >> mip.min(31)).max(1);
    let height = (description.height >> mip.min(31)).max(1);
    let depth = description.mip_depth(mip);
    let needed = level_bytes_3d(
        description.format,
        description.width,
        description.height,
        description.depth,
        mip,
    )
    .ok_or_else(|| format!("{:?} has no known byte size", description.format))?;
    if (rows.len() as u64) < needed {
        return Err(format!(
            "{} bytes for a level that needs {needed}",
            rows.len()
        ));
    }
    let region = [vk::MemoryToImageCopy::default()
        .host_pointer(rows.as_ptr().cast())
        .memory_row_length(0)
        .memory_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(crate::format::aspect(description.format))
                .mip_level(mip)
                .base_array_layer(if description.is_3d() { 0 } else { layer })
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth,
        })];
    let info = vk::CopyMemoryToImageInfo::default()
        .dst_image(image.handle())
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&region);
    // SAFETY: `rows` covers the level (checked above) and outlives the
    // synchronous host copy; the image is in the layout named, and the level
    // and layer are inside it.
    unsafe { device.device().copy_memory_to_image(&info) }
        .map_err(|e| format!("vkCopyMemoryToImage (level): {e}"))?;
    crate::stats::host_copy(needed);
    Ok(())
}

/// Batches every level in `levels` (`((mip, layer), tight rows)`) of a fresh
/// `HOST_TRANSFER` image into one layout transition and one `vkCopyMemoryToImage`
/// call instead of one driver call per mip level.
pub(crate) fn host_upload_levels(
    device: &Device,
    image: &Image,
    levels: &[((u32, u32), &[u8])],
) -> Result<(), String> {
    if levels.is_empty() {
        return Ok(());
    }
    let description = image.description();
    let aspect = crate::format::aspect(description.format);
    let mut regions: smallvec::SmallVec<[vk::MemoryToImageCopy; 16]> =
        smallvec::SmallVec::with_capacity(levels.len());
    let mut total_bytes = 0u64;
    for &((mip, layer), rows) in levels {
        if mip >= description.mips || layer >= description.array_layers() {
            return Err(format!("mip {mip} layer {layer} is outside the image"));
        }
        let width = (description.width >> mip.min(31)).max(1);
        let height = (description.height >> mip.min(31)).max(1);
        let depth = description.mip_depth(mip);
        let needed = level_bytes_3d(
            description.format,
            description.width,
            description.height,
            description.depth,
            mip,
        )
        .ok_or_else(|| format!("{:?} has no known byte size", description.format))?;
        if (rows.len() as u64) < needed {
            return Err(format!(
                "{} bytes for mip {mip} layer {layer} that needs {needed}",
                rows.len()
            ));
        }
        total_bytes += needed;
        regions.push(
            vk::MemoryToImageCopy::default()
                .host_pointer(rows.as_ptr().cast())
                .memory_row_length(0)
                .memory_image_height(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(mip)
                        .base_array_layer(if description.is_3d() { 0 } else { layer })
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth,
                }),
        );
    }
    let transition = [vk::HostImageLayoutTransitionInfo::default()
        .image(image.handle())
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .subresource_range(image.whole())];
    // SAFETY: `host_image_copy` is enabled on `device`, the image carries
    // `HOST_TRANSFER`, and `transition` borrows for the call.
    unsafe { device.device().transition_image_layout(&transition) }
        .map_err(|e| format!("vkTransitionImageLayout (upload_levels): {e}"))?;
    let info = vk::CopyMemoryToImageInfo::default()
        .dst_image(image.handle())
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&regions);
    // SAFETY: every slice in `levels` was bounds-checked against `needed` and
    // outlives this synchronous call; the image is in `SHADER_READ_ONLY_OPTIMAL`.
    unsafe { device.device().copy_memory_to_image(&info) }
        .map_err(|e| format!("vkCopyMemoryToImage (upload_levels): {e}"))?;
    crate::target_layout::set_writer(
        image.handle(),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        crate::target_layout::TargetWriter::TRANSFER,
    );
    crate::stats::host_copy(total_bytes);
    Ok(())
}
