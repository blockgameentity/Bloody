//! Putting captured contents back into an image the colour-2D upload path
//! cannot serve: a depth or stencil aspect, a 1D image, a 3D image. One
//! staging buffer, one submission, waited for; the image ends in `GENERAL`.

use ash::vk;

use super::levels::{Level, levels_of};
use crate::buffer::{Buffer, Usage};
use crate::device::Device;
use crate::image::Image;
use crate::sync::Fence;

/// Whether the plain colour-2D upload serves this image.
pub fn plain(image: &Image) -> bool {
    let d = image.description();
    d.image_type == vk::ImageType::TYPE_2D && image.aspects() == vk::ImageAspectFlags::COLOR
}

/// The copy regions that put `levels` (staged at their own offsets) into an image.
pub fn regions(levels: &[Level]) -> Vec<vk::BufferImageCopy> {
    levels
        .iter()
        .map(|l| {
            vk::BufferImageCopy::default()
                .buffer_offset(l.offset)
                .image_subresource(
                    vk::ImageSubresourceLayers::default().aspect_mask(l.aspect).mip_level(l.mip).base_array_layer(l.layer).layer_count(1),
                )
                .image_extent(vk::Extent3D { width: l.extent.0, height: l.extent.1, depth: l.extent.2 })
        })
        .collect()
}

/// `bytes` (levels tightly packed back to back, as [`super::readback`] answers)
/// spread to their staging offsets.
pub fn staged(levels: &[Level], total: u64, bytes: &[u8]) -> Result<Vec<u8>, String> {
    let want: u64 = levels.iter().map(|l| l.bytes).sum();
    if want != bytes.len() as u64 {
        return Err(format!("{} bytes of contents for an image that holds {want}", bytes.len()));
    }
    let mut out = vec![0u8; total as usize];
    let mut at = 0usize;
    for l in levels {
        out[l.offset as usize..(l.offset + l.bytes) as usize].copy_from_slice(&bytes[at..at + l.bytes as usize]);
        at += l.bytes as usize;
    }
    Ok(out)
}

/// Uploads `bytes` into every level of `image`; `None` bytes are zeros.
pub fn upload(device: &Device, image: &Image, bytes: Option<&[u8]>) -> Result<(), String> {
    let (levels, total) = levels_of(&image.description()).ok_or("the image has no known level size")?;
    let data = match bytes {
        Some(b) => staged(&levels, total, b)?,
        None => vec![0u8; total as usize],
    };
    let raw = device.device();
    let mut heap = crate::readback::staging(device, total.saturating_add(crate::resource::HEAP_ALIGNMENT))?;
    // SAFETY: the buffer is dropped before its heap is destroyed.
    let buffer = unsafe {
        Buffer::new(raw, &heap, total, crate::footprint::ALIGNMENT, Usage { transfer: true, ..Usage::default() })
    };
    let buffer = match buffer {
        Ok(b) => b,
        Err(e) => {
            // SAFETY: nothing was submitted against the heap.
            unsafe { heap.destroy(raw) };
            return Err(e);
        }
    };
    let result = (|| {
        // SAFETY: nothing else has the buffer yet.
        unsafe { buffer.write(0, &data) }?;
        submit(device, image, &buffer, &levels)
    })();
    drop(buffer);
    // SAFETY: `submit` waited for the GPU (or never submitted).
    unsafe { heap.destroy(raw) };
    result
}

fn submit(device: &Device, image: &Image, buffer: &Buffer, levels: &[Level]) -> Result<(), String> {
    let raw = device.device();
    let d = image.description();
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(device.queue_family())
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: plain creation on a live device.
    let pool = unsafe { raw.create_command_pool(&pool_info, None) }.map_err(|e| format!("vkCreateCommandPool: {e}"))?;
    let result = (|| {
        let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        // SAFETY: the pool is ours.
        let cb = unsafe { raw.allocate_command_buffers(&alloc) }.map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?[0];
        // SAFETY: recording into a fresh buffer of our pool.
        unsafe { raw.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }
            .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
        let range = vk::ImageSubresourceRange::default().aspect_mask(image.aspects()).level_count(d.mips.max(1)).layer_count(d.layers.max(1));
        let barrier = |from, to, src_access, dst_access| {
            let b = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.handle())
                .subresource_range(range)];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&b);
            // SAFETY: recording is open on `cb`.
            unsafe { raw.cmd_pipeline_barrier2(cb, &dep) };
        };
        barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags2::NONE, vk::AccessFlags2::TRANSFER_WRITE);
        // SAFETY: the image is in TRANSFER_DST_OPTIMAL (and has TRANSFER_DST), every region lies inside the buffer.
        unsafe { raw.cmd_copy_buffer_to_image(cb, buffer.handle(), image.handle(), vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions(levels)) };
        barrier(
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        // SAFETY: recording is open.
        unsafe { raw.end_command_buffer(cb) }.map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
        let fence = Fence::new(device)?;
        {
            let _queue = device.queue_access();
            crate::submit2::submit(device, &[cb], &[], &[], fence.handle())?;
        }
        let started = std::time::Instant::now();
        loop {
            match fence.signalled_now()? {
                true => return Ok(()),
                false if started.elapsed() < std::time::Duration::from_secs(60) => std::thread::sleep(std::time::Duration::from_millis(1)),
                false => return Err("the contents upload did not finish in 60 s".to_owned()),
            }
        }
    })();
    if result.is_ok() {
        // SAFETY: the submission finished.
        unsafe { raw.destroy_command_pool(pool, None) };
        // The tracker must know, or the stream's first barrier moves the image
        // from UNDEFINED and the driver may drop what was just uploaded.
        crate::target_layout::set(image.handle(), vk::ImageLayout::GENERAL);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lv(offset: u64, bytes: u64) -> Level {
        Level { mip: 0, layer: 0, aspect: vk::ImageAspectFlags::COLOR, offset, extent: (1, 1, 1), bytes }
    }

    #[test]
    fn packed_bytes_are_spread_to_their_staging_offsets() {
        let levels = [lv(0, 3), lv(64, 2)];
        let out = staged(&levels, 128, &[1, 2, 3, 9, 8]).unwrap();
        assert_eq!(&out[..4], &[1, 2, 3, 0]);
        assert_eq!(&out[64..67], &[9, 8, 0]);
        assert_eq!(out.len(), 128);
        assert!(staged(&levels, 128, &[1, 2]).unwrap_err().contains("2 bytes"));
    }

    #[test]
    fn a_region_is_made_per_level_with_its_aspect_and_depth() {
        let l = Level { mip: 2, layer: 1, aspect: vk::ImageAspectFlags::STENCIL, offset: 256, extent: (4, 4, 3), bytes: 48 };
        let r = regions(&[l]);
        assert_eq!(r[0].buffer_offset, 256);
        assert_eq!((r[0].image_subresource.aspect_mask, r[0].image_subresource.mip_level, r[0].image_subresource.base_array_layer), (vk::ImageAspectFlags::STENCIL, 2, 1));
        assert_eq!((r[0].image_extent.width, r[0].image_extent.height, r[0].image_extent.depth), (4, 4, 3));
    }
}
