//! `TileSlabPool`: 8 MiB strictly `DEVICE_LOCAL` (`!HOST_VISIBLE` = 0 BAR1) slabs carved into
//! O(1)-allocated 64 KiB tiles for the tile-backed sparse VRAM engine (`VICTORY_VRAM_TILES=1`).
//!
//! Empty slabs (`in_use == 0`) immediately unbind any leftover sparse entries and call `vkFreeMemory`,
//! scaling VRAM footprint up and down cleanly on 6 GB cards.

use std::collections::HashMap;
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;

use crate::device::Device;
use crate::staging::memory::HostBuffer;

/// Fixed sparse tile granularity: 64 KiB.
pub const TILE_SIZE: u64 = 64 << 10;
/// 128 tiles per slab = 8 MiB per `VkDeviceMemory` allocation.
pub const TILES_PER_SLAB: usize = 128;
pub const SLAB_SIZE: u64 = TILE_SIZE * TILES_PER_SLAB as u64;

const TRANSFER_LOCK_WAIT: Duration = Duration::from_secs(2);
const FENCE_WAIT_NS: u64 = 20_000_000_000;

/// Selects a strictly `DEVICE_LOCAL` memory type that is NOT `HOST_VISIBLE` (`= 0 BAR1`).
/// Never falls back to `HOST_VISIBLE` / ReBAR memory.
pub fn pick_strict_device_local(types: &[vk::MemoryType], bits: u32) -> Option<u32> {
    types
        .iter()
        .enumerate()
        .position(|(i, t)| {
            i < 32
                && bits & (1 << i) != 0
                && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .map(|i| i as u32)
}

/// One allocated 64 KiB VRAM tile inside an 8 MiB slab.
#[derive(Clone, Copy, Debug)]
pub struct TileSlot {
    pub slab_id: u32,
    pub slot_idx: u16,
    pub memory: vk::DeviceMemory,
    pub memory_type: u32,
    pub memory_offset: u64,
    pub buffer: vk::Buffer,
}

struct Slab<T> {
    payload: T,
    free_slots: Vec<u16>,
    in_use: usize,
}

/// Pure O(1) free-list allocator over fixed-size slabs (unit-testable without Vulkan).
pub struct SlabTable<T> {
    slabs: HashMap<u32, Slab<T>>,
    partial: Vec<u32>,
    next_id: u32,
    tiles_per_slab: usize,
}

impl<T> SlabTable<T> {
    pub fn new(tiles_per_slab: usize) -> Self {
        Self {
            slabs: HashMap::new(),
            partial: Vec::new(),
            next_id: 1,
            tiles_per_slab,
        }
    }

    pub fn alloc_existing(&mut self) -> Option<(u32, u16, &T)> {
        while let Some(&id) = self.partial.last() {
            if let Some(slab) = self.slabs.get_mut(&id) {
                if let Some(slot) = slab.free_slots.pop() {
                    slab.in_use += 1;
                    if slab.free_slots.is_empty() {
                        self.partial.pop();
                    }
                    let payload = &self.slabs.get(&id)?.payload;
                    return Some((id, slot, payload));
                }
            }
            self.partial.pop();
        }
        None
    }

    pub fn insert_slab_and_take_first(&mut self, payload: T) -> (u32, u16) {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let mut free_slots: Vec<u16> = (1..self.tiles_per_slab as u16).rev().collect();
        let _ = &mut free_slots;
        let has_more = !free_slots.is_empty();
        self.slabs.insert(id, Slab { payload, free_slots, in_use: 1 });
        if has_more {
            self.partial.push(id);
        }
        (id, 0)
    }

    /// Returns a free slot back to `slab_id`. If the slab becomes completely empty (`in_use == 0`),
    /// removes the slab and returns `Some(payload)` so the caller can free GPU memory.
    pub fn free_slot(&mut self, slab_id: u32, slot_idx: u16) -> Option<T> {
        let slab = self.slabs.get_mut(&slab_id)?;
        let was_full = slab.free_slots.is_empty();
        slab.in_use = slab.in_use.saturating_sub(1);
        if slab.in_use == 0 {
            self.partial.retain(|&id| id != slab_id);
            return self.slabs.remove(&slab_id).map(|s| s.payload);
        }
        slab.free_slots.push(slot_idx);
        if was_full {
            self.partial.push(slab_id);
        }
        None
    }

    pub fn stats(&self) -> (usize, usize) {
        let slabs = self.slabs.len();
        let tiles: usize = self.slabs.values().map(|s| s.in_use).sum();
        (slabs, tiles)
    }

    pub fn drain_all(&mut self) -> Vec<T> {
        self.partial.clear();
        self.slabs.drain().map(|(_, s)| s.payload).collect()
    }
}

#[derive(Clone, Copy)]
struct SlabGpu {
    memory: vk::DeviceMemory,
    memory_type: u32,
    buffer: vk::Buffer,
    bytes: u64,
}

/// Thread-safe pool of 8 MiB `DEVICE_LOCAL && !HOST_VISIBLE` slabs and a cached staging buffer.
pub struct TileSlabPool {
    raw: ash::Device,
    table: Mutex<SlabTable<SlabGpu>>,
    staging: Mutex<Option<HostBuffer>>,
    bytes_allocated: std::sync::atomic::AtomicU64,
    slabs_made: std::sync::atomic::AtomicU64,
    slabs_freed: std::sync::atomic::AtomicU64,
    tiles_in_use: std::sync::atomic::AtomicU64,
}

// SAFETY: Vulkan handles are raw handles; `table` and `staging` serialize mutation cleanly.
unsafe impl Send for TileSlabPool {}
unsafe impl Sync for TileSlabPool {}

impl TileSlabPool {
    pub fn new(device: &Device) -> Self {
        Self {
            raw: device.device().clone(),
            table: Mutex::new(SlabTable::new(TILES_PER_SLAB)),
            staging: Mutex::new(None),
            bytes_allocated: std::sync::atomic::AtomicU64::new(0),
            slabs_made: std::sync::atomic::AtomicU64::new(0),
            slabs_freed: std::sync::atomic::AtomicU64::new(0),
            tiles_in_use: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Allocates one 64 KiB tile slot in strictly `DEVICE_LOCAL && !HOST_VISIBLE` memory
    /// compatible with `required_type_bits` (0 BAR1).
    pub fn alloc_tile(&self, device: &Device, required_type_bits: u32) -> Result<TileSlot, String> {
        {
            let mut tbl = self.table.lock();
            if let Some((slab_id, slot_idx, g)) = tbl.alloc_existing() {
                self.tiles_in_use.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(TileSlot {
                    slab_id,
                    slot_idx,
                    memory: g.memory,
                    memory_type: g.memory_type,
                    memory_offset: slot_idx as u64 * TILE_SIZE,
                    buffer: g.buffer,
                });
            }
        }
        // Allocate new 8 MiB slab outside `table` lock.
        let g = create_slab(device, required_type_bits)?;
        let (slab_id, slot_idx) = {
            let mut tbl = self.table.lock();
            tbl.insert_slab_and_take_first(g)
        };
        self.bytes_allocated.fetch_add(g.bytes, std::sync::atomic::Ordering::Relaxed);
        self.slabs_made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.tiles_in_use.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(TileSlot {
            slab_id,
            slot_idx,
            memory: g.memory,
            memory_type: g.memory_type,
            memory_offset: slot_idx as u64 * TILE_SIZE,
            buffer: g.buffer,
        })
    }

    /// Returns a tile slot to its slab. If the slab becomes empty, unbinds any leftover sparse
    /// references and calls `vkFreeMemory`.
    pub fn free_tile(&self, slab_id: u32, slot_idx: u16) {
        let emptied = {
            let mut tbl = self.table.lock();
            self.tiles_in_use.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            tbl.free_slot(slab_id, slot_idx)
        };
        if let Some(g) = emptied {
            super::release_memory(g.memory);
            // SAFETY: unbinds above ensured no GPU PTE references `g.memory` and `TileLease` retired.
            unsafe {
                self.raw.destroy_buffer(g.buffer, None);
                self.raw.free_memory(g.memory, None);
            }
            self.bytes_allocated.fetch_sub(g.bytes, std::sync::atomic::Ordering::Relaxed);
            self.slabs_freed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Zeroes `slot` (if `zero_first`) and optionally uploads `data` (`len <= TILE_SIZE`) at `0`.
    pub fn init_tile(&self, device: &Device, slot: &TileSlot, data: Option<&[u8]>) -> Result<(), String> {
        if let Some(bytes) = data {
            if bytes.len() as u64 > TILE_SIZE {
                return Err(format!("init_tile overflow: {} > {TILE_SIZE}", bytes.len()));
            }
            if bytes.is_empty() {
                return self.zero_tile(device, slot);
            }
            let n = bytes.len() as u64;
            let mut guard = self.staging.lock();
            let stg = ensure_staging(&mut guard, device)?;
            // SAFETY: staging lock held exclusively for this upload.
            let dst = unsafe { stg.bytes_mut(0, n) }.ok_or("staging not mapped")?;
            dst.copy_from_slice(bytes);
            let stg_buf = stg.buffer();
            submit_copy(device, |d, cb| {
                // SAFETY: inside one-time command buffer.
                unsafe {
                    if n < TILE_SIZE {
                        d.cmd_fill_buffer(cb, slot.buffer, slot.memory_offset + n, TILE_SIZE - n, 0);
                    }
                    d.cmd_copy_buffer(
                        cb,
                        stg_buf,
                        slot.buffer,
                        &[vk::BufferCopy { src_offset: 0, dst_offset: slot.memory_offset, size: n }],
                    );
                }
            })
        } else {
            self.zero_tile(device, slot)
        }
    }

    /// Fills the 64 KiB tile slot with zeros on the GPU.
    pub fn zero_tile(&self, device: &Device, slot: &TileSlot) -> Result<(), String> {
        submit_copy(device, |d, cb| {
            // SAFETY: inside one-time command buffer; range is aligned to 4 bytes.
            unsafe { d.cmd_fill_buffer(cb, slot.buffer, slot.memory_offset, TILE_SIZE, 0) };
        })
    }

    /// Uploads `bytes` at `in_tile_off` inside `slot` (`in_tile_off + bytes.len() <= TILE_SIZE`).
    pub fn upload_range(
        &self,
        device: &Device,
        slot: &TileSlot,
        in_tile_off: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let n = bytes.len() as u64;
        if in_tile_off.saturating_add(n) > TILE_SIZE {
            return Err("upload_range past 64 KiB tile".to_owned());
        }
        let mut guard = self.staging.lock();
        let stg = ensure_staging(&mut guard, device)?;
        // SAFETY: staging lock held exclusively for this upload.
        let dst = unsafe { stg.bytes_mut(0, n) }.ok_or("staging not mapped")?;
        dst.copy_from_slice(bytes);
        let stg_buf = stg.buffer();
        submit_copy(device, |d, cb| {
            // SAFETY: inside one-time command buffer.
            unsafe {
                d.cmd_copy_buffer(
                    cb,
                    stg_buf,
                    slot.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: slot.memory_offset + in_tile_off,
                        size: n,
                    }],
                );
            }
        })
    }

    /// Reads the full 64 KiB tile (or `out.len() <= TILE_SIZE`) synchronously into `out`.
    pub fn readback_tile(
        &self,
        device: &Device,
        slot: &TileSlot,
        out: &mut [u8],
    ) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let n = out.len() as u64;
        if n > TILE_SIZE {
            return Err("readback_tile past 64 KiB tile".to_owned());
        }
        let mut guard = self.staging.lock();
        let stg = ensure_staging(&mut guard, device)?;
        let stg_buf = stg.buffer();
        submit_copy(device, |d, cb| {
            // SAFETY: inside one-time command buffer.
            unsafe {
                d.cmd_copy_buffer(
                    cb,
                    slot.buffer,
                    stg_buf,
                    &[vk::BufferCopy { src_offset: slot.memory_offset, dst_offset: 0, size: n }],
                );
            }
        })?;
        // SAFETY: copy above completed and fence waited; staging lock held.
        let src = unsafe { stg.bytes_mut(0, n) }.ok_or("staging not mapped")?;
        out.copy_from_slice(src);
        Ok(())
    }

    pub fn stats(&self) -> (usize, usize, u64, u64, u64) {
        let (slabs, _tiles) = self.table.lock().stats();
        let o = std::sync::atomic::Ordering::Relaxed;
        (
            slabs,
            self.tiles_in_use.load(o) as usize,
            self.bytes_allocated.load(o),
            self.slabs_made.load(o),
            self.slabs_freed.load(o),
        )
    }
}

impl Drop for TileSlabPool {
    fn drop(&mut self) {
        if let Some(mut stg) = self.staging.lock().take() {
            // SAFETY: pool is dropping after GPU work drained.
            unsafe { stg.destroy_in_place(&self.raw) };
        }
        let slabs = self.table.lock().drain_all();
        for g in slabs {
            super::release_memory(g.memory);
            // SAFETY: pool is dropping; all slab unbinds completed above.
            unsafe {
                self.raw.destroy_buffer(g.buffer, None);
                self.raw.free_memory(g.memory, None);
            }
        }
    }
}

fn ensure_staging<'a>(slot: &'a mut Option<HostBuffer>, device: &Device) -> Result<&'a mut HostBuffer, String> {
    if slot.is_none() {
        let mut families = vec![device.graphics_family(), device.compute_family(), device.transfer_family()];
        families.sort_unstable();
        families.dedup();
        let fam = (families.len() > 1).then_some(families.as_slice());
        *slot = Some(HostBuffer::with_families(device, TILE_SIZE, fam)?);
    }
    slot.as_mut().ok_or_else(|| "staging missing".to_owned())
}

fn create_slab(device: &Device, required_type_bits: u32) -> Result<SlabGpu, String> {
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

fn submit_copy(device: &Device, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<(), String> {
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
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).map_err(|e| e.to_string())?;
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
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
        let submitted = d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(|e| e.to_string());
        drop(queue_guard);
        drop(main_guard);
        let never = submitted.is_err();
        let waited = submitted.and_then(|()| d.wait_for_fences(&[fence], true, FENCE_WAIT_NS).map_err(|e| format!("tile copy wait: {e}")));
        if waited.is_ok() || never {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        waited
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    fn ty(f: F) -> vk::MemoryType {
        vk::MemoryType { property_flags: f, heap_index: 0 }
    }

    #[test]
    fn strict_device_local_never_picks_bar_or_host_visible() {
        let bar_only = [ty(F::HOST_VISIBLE | F::HOST_COHERENT), ty(F::DEVICE_LOCAL | F::HOST_VISIBLE)];
        assert_eq!(pick_strict_device_local(&bar_only, u32::MAX), None, "must refuse BAR/UMA host-visible types");
        let with_vram = [ty(F::HOST_VISIBLE), ty(F::DEVICE_LOCAL | F::HOST_VISIBLE), ty(F::DEVICE_LOCAL)];
        assert_eq!(pick_strict_device_local(&with_vram, u32::MAX), Some(2));
        assert_eq!(pick_strict_device_local(&with_vram, 0b011), None);
    }

    #[test]
    fn slab_table_allocates_in_o1_reuses_slots_and_frees_when_empty() {
        let mut tbl: SlabTable<u32> = SlabTable::new(4);
        let a0 = tbl.alloc_existing();
        assert!(a0.is_none());
        let (s1, t0) = tbl.insert_slab_and_take_first(100);
        assert_eq!((s1, t0), (1, 0));
        let t1 = tbl.alloc_existing().unwrap().1;
        let t2 = tbl.alloc_existing().unwrap().1;
        let t3 = tbl.alloc_existing().unwrap().1;
        assert_eq!([t0, t1, t2, t3], [0, 1, 2, 3]);
        assert!(tbl.alloc_existing().is_none(), "slab 1 is full");
        // Free one slot -> slab moves back to partial and is reused.
        assert!(tbl.free_slot(s1, 2).is_none());
        assert_eq!(tbl.alloc_existing().unwrap().1, 2);
        // Free all 4 -> slab empties and returns payload for vkFreeMemory.
        assert!(tbl.free_slot(s1, 0).is_none());
        assert!(tbl.free_slot(s1, 1).is_none());
        assert!(tbl.free_slot(s1, 2).is_none());
        assert_eq!(tbl.free_slot(s1, 3), Some(100));
        assert_eq!(tbl.stats(), (0, 0));
    }
}
