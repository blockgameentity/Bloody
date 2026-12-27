//! Reading whole mip levels of an image back as raw texel/block bytes (the bytes a console layout
//! walk tiles): `vkCmdCopyImageToBuffer` per level into one staging buffer, one submission, waited.
//! For a block-compressed image the buffer holds the blocks, row after row, `ceil(w/4)` per row.
//! Used by the texture-release fault-back (`victory-gpu::devmem::texrel`); the image is left in `GENERAL`.

use ash::vk;

use crate::device::Device;
use crate::image::Image;
use crate::staging::memory::HostBuffer;

/// One level to read: `(mip, layer, bytes)`; `bytes` is what the caller's layout says it holds.
pub type Level = (u32, u32, u64);

const ALIGN: u64 = 16;

/// Reads `levels` of `image`, currently in `current` layout. Errors name the failing step.
pub fn read_levels(device: &Device, image: &Image, current: vk::ImageLayout, levels: &[Level]) -> Result<Vec<Vec<u8>>, String> {
    if current == vk::ImageLayout::UNDEFINED {
        return Err("image layout is UNDEFINED: nothing to read".into());
    }
    if !image.description().usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        return Err("image has no TRANSFER_SRC".into());
    }
    let d = image.description();
    let mut offsets = Vec::with_capacity(levels.len());
    let mut total = 0u64;
    for &(_, _, bytes) in levels {
        offsets.push(total);
        total += bytes.next_multiple_of(ALIGN);
    }
    let mut staging = HostBuffer::new(device, total.max(ALIGN))?;
    let aspect = crate::format::aspect(d.format);
    let dev = device.device();
    let mut pending: Option<(vk::CommandPool, vk::Fence)> = None;
    let result = (|| -> Result<Vec<Vec<u8>>, String> {
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(device.queue_family());
        // SAFETY: objects made here; `pending` frees them unless the wait fails; the queue is used under its lock.
        unsafe {
            let pool = dev.create_command_pool(&pool_info, None).map_err(|e| e.to_string())?;
            let cb = dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .map_err(|e| e.to_string())?[0];
            dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| e.to_string())?;
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(d.mip_levels()).layer_count(d.array_layers());
            let to = |from, to, sa, da| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(from)
                    .new_layout(to)
                    .src_access_mask(sa)
                    .dst_access_mask(da)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image.handle())
                    .subresource_range(range)
            };
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let writes = vk::AccessFlags::MEMORY_WRITE;
            let reads = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            dev.cmd_pipeline_barrier(
                cb,
                all,
                all,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to(current, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, writes, vk::AccessFlags::TRANSFER_READ)],
            );
            for (i, &(mip, layer, _)) in levels.iter().enumerate() {
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(offsets[i])
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(mip).base_array_layer(layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: (d.width >> mip).max(1), height: (d.height >> mip).max(1), depth: (d.depth >> mip).max(1) });
                dev.cmd_copy_image_to_buffer(cb, image.handle(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, staging.buffer(), &[region]);
            }
            dev.cmd_pipeline_barrier(
                cb,
                all,
                all,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL, vk::AccessFlags::TRANSFER_READ, reads)],
            );
            dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            pending = Some((pool, fence));
            let cbs = [cb];
            {
                let _q = device.queue_access();
                dev.queue_submit(device.queue(), &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(|e| e.to_string())?;
            }
            dev.wait_for_fences(&[fence], true, 20_000_000_000).map_err(|e| format!("image read: {e}"))?;
            let (pool, fence) = pending.take().expect("set above");
            dev.destroy_fence(fence, None);
            dev.destroy_command_pool(pool, None);
        }
        crate::command::barrier_tight::set_image_writer(
            image.handle(),
            vk::ImageLayout::GENERAL,
            crate::target_layout::TargetWriter::TRANSFER,
        );
        levels
            .iter()
            .enumerate()
            // SAFETY: the copy was waited for; nothing else uses the staging buffer.
            .map(|(i, &(_, _, bytes))| unsafe { staging.bytes_mut(offsets[i], bytes) }.map(|s| s.to_vec()).ok_or_else(|| "staging not mapped".to_string()))
            .collect()
    })();
    if pending.is_some() {
        // A wait that failed: the GPU may still read the staging buffer. Leak rather than free in flight.
        std::mem::forget(staging);
    } else {
        // SAFETY: waited (or never submitted).
        unsafe { staging.destroy_in_place(dev) };
    }
    result
}
