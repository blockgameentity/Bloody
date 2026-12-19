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
    cache: &CopyCache,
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
            submit_copy(cache, device, |d, cb| {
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
            submit_copy(cache, device, |d, cb| {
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

/// Keep one completed submission per slab pool. Take it out of the mutex
/// during recording and waiting so other copies can still make progress.
#[derive(Default)]
pub(super) struct CopyCache(parking_lot::Mutex<Option<CopyCommands>>);

struct CopyCommands {
    raw: ash::Device,
    family: u32,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Drop for CopyCommands {
    fn drop(&mut self) {
        // SAFETY: only unsubmitted or fence-complete commands are dropped.
        unsafe {
            self.raw.destroy_fence(self.fence, None);
            self.raw.destroy_command_pool(self.pool, None);
        }
    }
}

impl CopyCommands {
    fn new(d: &ash::Device, family: u32) -> Result<Self, vk::Result> {
        // SAFETY: the pool belongs to the selected queue family. A partially
        // initialized allocation owns its pool and has a null fence.
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)?;
            let mut slot = Self {
                raw: d.clone(), family, pool, cb: vk::CommandBuffer::null(), fence: vk::Fence::null(),
            };
            slot.cb = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            slot.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            Ok(slot)
        }
    }

    fn reset(self) -> Result<Self, vk::Result> {
        // SAFETY: cache insertion follows a successful fence wait. The slot
        // is exclusively owned until the next successful wait.
        unsafe {
            self.raw.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            self.raw.reset_fences(&[self.fence])?;
        }
        Ok(self)
    }
}

pub(super) fn submit_copy(
    cache: &CopyCache,
    device: &Device,
    record: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> Result<(), String> {
    let d = device.device();
    let queue_guard = device.try_transfer_access_for(TRANSFER_LOCK_WAIT);
    let (family, queue, main_guard) = if queue_guard.is_some() {
        (device.transfer_family(), device.transfer_queue(), None)
    } else {
        (device.queue_family(), device.queue(), Some(device.queue_access()))
    };
    let idle = cache.0.lock().take();
    let slot = match idle {
        Some(slot) if slot.family == family => slot.reset(),
        _ => CopyCommands::new(d, family),
    }.map_err(|e| e.to_string())?;
    let cb = slot.cb;
    // SAFETY: exclusive command pool, matching queue family, queue locked
    // through submission. A pending slot cannot be reset or destroyed.
    unsafe {
        d.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        ).map_err(|e| e.to_string())?;
        let full = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
        record(d, cb);
        d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
        d.end_command_buffer(cb).map_err(|e| e.to_string())?;
        let cbs = [cb];
        d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], slot.fence)
            .map_err(|e| e.to_string())?;
        drop(queue_guard);
        drop(main_guard);
        if let Err(e) = d.wait_for_fences(&[slot.fence], true, FENCE_WAIT_NS) {
            // As with the one-shot path, the driver may still use these objects.
            std::mem::forget(slot);
            return Err(format!("tile copy wait: {e}"));
        }
    }
    let previous = cache.0.lock().replace(slot);
    drop(previous);
    Ok(())
}

/// Alternate cold and reused commands on the same queue and allocation. Verify
/// every batch's last fill via the production readback path.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn g13_tile_copy_reuse() {
    use super::slabs::TileSlabPool;
    if !crate::gates::opted_in("G13") {
        return;
    }
    let Some(device) = crate::device::create(c"tile-copy", &[]).unwrap() else { return };
    let pool = TileSlabPool::new(&device);
    let Ok(tile) = pool.alloc_tile(&device, u32::MAX) else {
        eprintln!("G13 tile copy skipped: no dedicated VRAM type");
        return;
    };
    let cache = CopyCache::default();
    let mut timings = [Vec::new(), Vec::new()];
    let mut bytes = vec![0; TILE_SIZE as usize];
    for round in 0..12u32 {
        let mode = (round % 2) as usize;
        let begin = std::time::Instant::now();
        for n in 0..128 {
            if mode == 0 {
                drop(cache.0.lock().take());
            }
            submit_copy(&cache, &device, |d, cb| {
                // SAFETY: the live slot covers TILE_SIZE bytes of a transfer destination.
                unsafe { d.cmd_fill_buffer(cb, tile.buffer, tile.memory_offset, TILE_SIZE, round * 128 + n) };
            }).unwrap();
        }
        let ns = begin.elapsed().as_nanos() / 128;
        if round >= 2 {
            timings[mode].push(ns);
        }
        pool.readback_tile(&device, &tile, &mut bytes).unwrap();
        let expected = (round * 128 + 127).to_ne_bytes();
        assert!(bytes.chunks_exact(4).all(|word| word == expected));
    }
    pool.free_tile(tile.slab_id, tile.slot_idx);
    let [cold, reused] = timings.map(|mut v| { v.sort_unstable(); v[2] });
    eprintln!("GATE G13 PASS tile fill + fence median ns/copy fresh={cold} reused={reused}");
}

/// `TileSlabPool::upload_deltas` on the device: scattered byte segments land exactly, the bytes around
/// them are untouched (seam pages: `vram_tiles_seam.rs`). Opt-in `VICTORY_GATES=G16`.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn g16_tile_deltas() {
    use super::slabs::TileSlabPool;
    if !crate::gates::opted_in("G16") {
        return;
    }
    let Some(device) = crate::device::create(c"tile-deltas", &[]).unwrap() else { return };
    let pool = TileSlabPool::new(&device);
    let Ok(tiles) = (0..3).map(|_| pool.alloc_tile(&device, u32::MAX)).collect::<Result<Vec<_>, _>>() else {
        eprintln!("G16 skipped: no dedicated VRAM type");
        return;
    };
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut model: Vec<Vec<u8>> = tiles.iter().map(|_| (0..TILE_SIZE).map(|_| next() as u8).collect()).collect();
    for (t, m) in tiles.iter().zip(&model) {
        pool.upload_range(&device, t, 0, m).unwrap();
    }
    for round in 0..16 {
        let mut owned: Vec<Vec<(u64, Vec<u8>)>> = vec![Vec::new(); tiles.len()];
        for (i, segs) in owned.iter_mut().enumerate() {
            let mut at = (next() % 4096) as usize;
            while at + 64 < TILE_SIZE as usize && segs.len() < 40 {
                let n = 1 + (next() % 37) as usize;
                let bytes: Vec<u8> = (0..n).map(|_| next() as u8).collect();
                model[i][at..at + n].copy_from_slice(&bytes);
                segs.push((at as u64, bytes));
                at += n + 1 + (next() % 3000) as usize;
            }
        }
        let items: Vec<_> = tiles.iter().zip(&owned).map(|(t, s)| (*t, s.iter().map(|(o, b)| (*o, b.as_slice())).collect::<Vec<_>>())).collect();
        pool.upload_deltas(&device, &items).unwrap();
        let mut back = vec![0u8; 3 * TILE_SIZE as usize];
        pool.readback_tiles(&device, &tiles, &mut back).unwrap();
        for (i, m) in model.iter().enumerate() {
            assert_eq!(&back[i * TILE_SIZE as usize..(i + 1) * TILE_SIZE as usize], &m[..], "tile {i} round {round}");
        }
    }
    for t in tiles {
        pool.free_tile(t.slab_id, t.slot_idx);
    }
    eprintln!("GATE G16 PASS upload_deltas: 16 rounds x 3 tiles, scattered segments exact, neighbours untouched");
}
