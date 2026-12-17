//! Slab allocation, staging buffer management, and batched GPU copy helpers for [`super::slabs`].

use std::time::Duration;

use ash::vk;

use super::slabs::{BatchTileUpload, SLAB_SIZE, SlabGpu, TILE_SIZE, TILES_PER_SLAB, pick_strict_device_local};
use crate::device::Device;
use crate::staging::memory::HostBuffer;

const TRANSFER_LOCK_WAIT: Duration = Duration::from_secs(2);
const FENCE_WAIT_NS: u64 = 20_000_000_000;

pub(super) fn ensure_staging<'a>(
    slot: &'a mut Option<(HostBuffer, u64)>,
    device: &Device,
    min_bytes: u64,
) -> Result<&'a mut HostBuffer, String> {
    let want = min_bytes.max(TILE_SIZE);
    let grow = slot.as_ref().is_some_and(|(_, cap)| *cap < want);
    if grow {
        if let Some((mut old, _)) = slot.take() {
            // SAFETY: every prior `submit_copy` using `old` already waited on its fence.
            unsafe { old.destroy_in_place(device.device()) };
        }
    }
    if slot.is_none() {
        let mut families = vec![device.graphics_family(), device.compute_family(), device.transfer_family()];
        families.sort_unstable();
        families.dedup();
        let fam = (families.len() > 1).then_some(families.as_slice());
        *slot = Some((HostBuffer::with_families(device, want, fam)?, want));
    }
    slot.as_mut()
        .map(|(buf, _)| buf)
        .ok_or_else(|| "staging missing".to_owned())
}

pub(super) fn create_slab(device: &Device, required_type_bits: u32) -> Result<SlabGpu, String> {
    let raw = device.device();
    let mut families = vec![device.graphics_family(), device.compute_family(), device.transfer_family()];
    families.sort_unstable();
    families.dedup();
    let mut info = vk::BufferCreateInfo::default()
        .size(SLAB_SIZE)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    if families.len() > 1 {
        info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
    }
    // SAFETY: valid create info on live device.
    let buffer = unsafe { raw.create_buffer(&info, None) }.map_err(|e| format!("slab buffer: {e}"))?;
    // SAFETY: buffer just created.
    let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let props = device.memory_properties();
    let types = &props.memory_types[..props.memory_type_count as usize];
    let allowed = req.memory_type_bits & required_type_bits;
    let Some(memory_type) = pick_strict_device_local(types, allowed) else {
        // SAFETY: buffer is unbound.
        unsafe { raw.destroy_buffer(buffer, None) };
        return Err("no strictly DEVICE_LOCAL (!HOST_VISIBLE) memory type for tile slab (0 BAR1 required)".to_owned());
    };
    let bytes = req.size.max(SLAB_SIZE);
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(memory_type);
    // SAFETY: valid allocation info.
    let memory = match unsafe { raw.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: buffer unbound.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err(format!("slab vkAllocateMemory({bytes}): {e}"));
        }
    };
    // SAFETY: `memory` satisfies `req`.
    if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: created above.
        unsafe {
            raw.destroy_buffer(buffer, None);
            raw.free_memory(memory, None);
        }
        return Err(format!("slab bind_buffer_memory: {e}"));
    }
    Ok(SlabGpu { memory, memory_type, buffer, bytes })
}

pub(super) fn upload_batch(
    staging: &parking_lot::Mutex<Option<(HostBuffer, u64)>>,
    device: &Device,
    items: &[BatchTileUpload<'_>],
) -> Result<(), String> {
    if items.is_empty() {
        return Ok(());
    }
    for chunk in items.chunks(TILES_PER_SLAB) {
        let mut copy_bytes = 0u64;
        for item in chunk {
            if let Some(b) = item.data {
                if b.len() as u64 > TILE_SIZE {
                    return Err(format!("init_tiles_batch overflow: {} > {TILE_SIZE}", b.len()));
                }
                copy_bytes += b.len() as u64;
            }
        }
        let mut guard = staging.lock();
        if copy_bytes > 0 {
            let stg = ensure_staging(&mut guard, device, copy_bytes.max(TILE_SIZE))?;
            // SAFETY: staging lock held exclusively for this batch until `submit_copy` waits.
            let dst_all = unsafe { stg.bytes_mut(0, copy_bytes) }.ok_or("staging not mapped")?;
            let mut cursor = 0u64;
            let mut fills: Vec<(vk::Buffer, u64, u64)> = Vec::new();
            let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::with_capacity(chunk.len());
            for item in chunk {
                match item.data {
                    Some(bytes) if !bytes.is_empty() => {
                        let n = bytes.len() as u64;
                        let start = cursor as usize;
                        dst_all[start..start + bytes.len()].copy_from_slice(bytes);
                        copies.push((
                            item.slot.buffer,
                            vk::BufferCopy {
                                src_offset: cursor,
                                dst_offset: item.slot.memory_offset,
                                size: n,
                            },
                        ));
                        if n < TILE_SIZE {
                            fills.push((item.slot.buffer, item.slot.memory_offset + n, TILE_SIZE - n));
                        }
                        cursor += n;
                    }
                    _ => fills.push((item.slot.buffer, item.slot.memory_offset, TILE_SIZE)),
                }
            }
            let stg_buf = stg.buffer();
            submit_copy(device, |d, cb| {
                // SAFETY: inside one-time command buffer; all offsets/sizes are 4-byte aligned.
                unsafe {
                    for &(buf, off, sz) in &fills {
                        d.cmd_fill_buffer(cb, buf, off, sz, 0);
                    }
                    record_grouped_copies(d, cb, stg_buf, &copies);
                }
            })?;
            drop(guard);
        } else {
            drop(guard);
            submit_copy(device, |d, cb| {
                // SAFETY: inside one-time command buffer; all offsets/sizes are 64 KiB aligned.
                unsafe {
                    for item in chunk {
                        d.cmd_fill_buffer(cb, item.slot.buffer, item.slot.memory_offset, TILE_SIZE, 0);
                    }
                }
            })?;
        }
    }
    Ok(())
}

unsafe fn record_grouped_copies(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    src_buf: vk::Buffer,
    copies: &[(vk::Buffer, vk::BufferCopy)],
) {
    let mut start = 0usize;
    while start < copies.len() {
        let dst = copies[start].0;
        let mut regions = Vec::with_capacity(16);
        let mut i = start;
        while i < copies.len() && copies[i].0 == dst {
            regions.push(copies[i].1);
            i += 1;
        }
        // SAFETY: caller ensures `cb` is recording and buffers/regions are valid.
        unsafe { d.cmd_copy_buffer(cb, src_buf, dst, &regions) };
        start = i;
    }
}

pub(super) fn submit_copy(
    device: &Device,
    record: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> Result<(), String> {
    let d = device.device();
    let (use_transfer, queue_guard) = match device.try_transfer_access_for(TRANSFER_LOCK_WAIT) {
        Some(g) => (true, Some(g)),
        None => (false, None),
    };
    let (family, queue, main_guard) = if use_transfer {
        (device.transfer_family(), device.transfer_queue(), None)
    } else {
        (device.queue_family(), device.queue(), Some(device.queue_access()))
    };
    // SAFETY: one-shot pool/cb/fence; `queue` locked for submission below.
    unsafe {
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
            .map_err(|e| e.to_string())?;
        let cb = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .map_err(|e| e.to_string())?[0];
        d.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(|e| e.to_string())?;
        let full = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
        record(d, cb);
        d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
        d.end_command_buffer(cb).map_err(|e| e.to_string())?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
        let cbs = [cb];
        let submitted = d
            .queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)
            .map_err(|e| e.to_string());
        drop(queue_guard);
        drop(main_guard);
        let never = submitted.is_err();
        let waited = submitted.and_then(|()| {
            d.wait_for_fences(&[fence], true, FENCE_WAIT_NS)
                .map_err(|e| format!("tile copy wait: {e}"))
        });
        if waited.is_ok() || never {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        waited
    }
}
