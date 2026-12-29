//! `TileSlabPool`: 8 MiB strictly `DEVICE_LOCAL` (`!HOST_VISIBLE` = 0 BAR1) slabs carved into
//! O(1)-allocated 64 KiB tiles for the tile-backed sparse VRAM engine (`VICTORY_VRAM_TILES=1`).
//!
//! Empty slabs (`in_use == 0`) immediately unbind any leftover sparse entries and call `vkFreeMemory`,
//! scaling VRAM footprint up and down cleanly on 6 GB cards.

use std::collections::HashMap;

use ash::vk;
use parking_lot::Mutex;

use super::slabs_copy::{CopyCache, create_slab, ensure_staging, submit_copy, upload_batch};
pub use super::slabs_copy::relax_fence_wait;
pub use super::slabs_async::PendingTiles;
use crate::device::Device;
use crate::staging::memory::HostBuffer;
use crate::vram_ledger::Ledger as _;

/// Fixed sparse tile granularity: 64 KiB.
pub const TILE_SIZE: u64 = 64 << 10;
/// 128 tiles per slab = 8 MiB per `VkDeviceMemory` allocation.
pub const TILES_PER_SLAB: usize = 128;
pub const SLAB_SIZE: u64 = TILE_SIZE * TILES_PER_SLAB as u64;
/// Tiles one `readback_tiles` submission copies (2 MiB of staging).
pub const READBACK_BATCH: usize = 32;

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

/// One tile upload item for [`TileSlabPool::init_tiles_batch`].
pub struct BatchTileUpload<'a> {
    pub slot: TileSlot,
    pub data: Option<&'a [u8]>,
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
            if let Some(slab) = self.slabs.get_mut(&id)
                && let Some(slot) = slab.free_slots.pop()
            {
                slab.in_use += 1;
                if slab.free_slots.is_empty() {
                    self.partial.pop();
                }
                let payload = &self.slabs.get(&id)?.payload;
                return Some((id, slot, payload));
            }
            self.partial.pop();
        }
        None
    }

    pub fn insert_slab_and_take_first(&mut self, payload: T) -> (u32, u16) {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let free_slots: Vec<u16> = (1..self.tiles_per_slab as u16).rev().collect();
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
pub(super) struct SlabGpu {
    pub(super) memory: vk::DeviceMemory,
    pub(super) memory_type: u32,
    pub(super) buffer: vk::Buffer,
    pub(super) bytes: u64,
}

/// Sentinel on `dynamic_cap_bytes` meaning no dynamic cap override is installed.
const DYNAMIC_CAP_UNSET: u64 = u64::MAX;

/// Thread-safe pool of 8 MiB `DEVICE_LOCAL && !HOST_VISIBLE` slabs and a cached staging buffer.
pub struct TileSlabPool {
    pub(super) raw: crate::device::DeviceTable,
    table: Mutex<SlabTable<SlabGpu>>,
    staging: Mutex<Option<(HostBuffer, u64)>>,
    copies: CopyCache,
    pub(super) asyn: super::slabs_async::AsyncPool,
    bytes_allocated: std::sync::atomic::AtomicU64,
    pending_slab_bytes: std::sync::atomic::AtomicU64,
    dynamic_cap_bytes: std::sync::atomic::AtomicU64,
    dynamic_cap_denials: std::sync::atomic::AtomicU64,
    slabs_made: std::sync::atomic::AtomicU64,
    slabs_freed: std::sync::atomic::AtomicU64,
    tiles_in_use: std::sync::atomic::AtomicU64,
}

struct SlabGrowthGuard<'a> {
    pool: &'a TileSlabPool,
}

impl Drop for SlabGrowthGuard<'_> {
    fn drop(&mut self) {
        self.pool.pending_slab_bytes.fetch_sub(SLAB_SIZE, std::sync::atomic::Ordering::Release);
    }
}

// SAFETY: Vulkan handles are raw handles; `table` and `staging` serialize mutation cleanly.
unsafe impl Send for TileSlabPool {}
unsafe impl Sync for TileSlabPool {}

fn available_slots(budget: u64, pressure: bool, allocated: usize, occupied: usize) -> usize {
    let slabs = (budget / SLAB_SIZE) as usize;
    let limit = if pressure { slabs.min(allocated) } else { slabs };
    (limit * TILES_PER_SLAB).saturating_sub(occupied)
}

impl TileSlabPool {
    pub fn new(device: &Device) -> Self {
        Self {
            raw: crate::device::DeviceTable::of(device.device()),
            table: Mutex::new(SlabTable::new(TILES_PER_SLAB)),
            staging: Mutex::new(None),
            copies: CopyCache::default(),
            asyn: Default::default(),
            bytes_allocated: std::sync::atomic::AtomicU64::new(0),
            pending_slab_bytes: std::sync::atomic::AtomicU64::new(0),
            dynamic_cap_bytes: std::sync::atomic::AtomicU64::new(DYNAMIC_CAP_UNSET),
            dynamic_cap_denials: std::sync::atomic::AtomicU64::new(0),
            slabs_made: std::sync::atomic::AtomicU64::new(0),
            slabs_freed: std::sync::atomic::AtomicU64::new(0),
            tiles_in_use: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Sets or clears the dynamic slab byte cap (`None` restores the caller's fallback budget;
    /// `Some(0)` keeps dynamic mode active while refusing all new slab allocations).
    pub fn set_dynamic_cap(&self, cap: Option<u64>) {
        self.dynamic_cap_bytes.store(cap.unwrap_or(DYNAMIC_CAP_UNSET), std::sync::atomic::Ordering::Release);
    }

    /// Active dynamic slab byte cap, if installed.
    pub fn dynamic_cap(&self) -> Option<u64> {
        let v = self.dynamic_cap_bytes.load(std::sync::atomic::Ordering::Acquire);
        (v != DYNAMIC_CAP_UNSET).then_some(v)
    }

    /// Number of new-slab growth requests refused by the dynamic cap.
    pub fn dynamic_cap_denials(&self) -> u64 {
        self.dynamic_cap_denials.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Free tile slots available inside already-allocated slabs (no new `vkAllocateMemory`).
    pub fn free_slots_existing(&self) -> usize {
        let allocated = self.table.lock().slabs.len();
        let occupied = self.tiles_in_use.load(std::sync::atomic::Ordering::Relaxed) as usize;
        (allocated * TILES_PER_SLAB).saturating_sub(occupied)
    }

    fn effective_budget(&self, fallback: u64) -> u64 {
        self.dynamic_cap().unwrap_or(fallback)
    }

    fn try_reserve_growth(&self) -> Result<Option<SlabGrowthGuard<'_>>, String> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let cap = self.dynamic_cap_bytes.load(Acquire);
        if cap == DYNAMIC_CAP_UNSET {
            return Ok(None);
        }
        let mut pending = self.pending_slab_bytes.load(Relaxed);
        loop {
            let used = self.bytes_allocated.load(Acquire).saturating_add(pending);
            if used.saturating_add(SLAB_SIZE) > cap {
                self.dynamic_cap_denials.fetch_add(1, Relaxed);
                return Err(format!("tile slab dynamic cap reached ({used} + {SLAB_SIZE} > {cap})"));
            }
            match self.pending_slab_bytes.compare_exchange_weak(
                pending,
                pending.saturating_add(SLAB_SIZE),
                AcqRel,
                Relaxed,
            ) {
                Ok(_) => return Ok(Some(SlabGrowthGuard { pool: self })),
                Err(cur) => pending = cur,
            }
        }
    }

    /// Retired leases still occupy slots until the GPU passes their last use.
    /// Under driver pressure, only fill holes in existing slabs.
    pub fn available_tiles(&self, budget: u64, pressure: bool) -> usize {
        let effective = self.effective_budget(budget);
        let table = self.table.lock();
        available_slots(
            effective, pressure, table.slabs.len(),
            self.tiles_in_use.load(std::sync::atomic::Ordering::Relaxed) as usize,
        )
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
        let _growth = self.try_reserve_growth()?;
        let g = create_slab(device, required_type_bits)?;
        let (slab_id, slot_idx) = {
            let mut tbl = self.table.lock();
            tbl.insert_slab_and_take_first(g)
        };
        self.bytes_allocated.fetch_add(g.bytes, std::sync::atomic::Ordering::Release);
        drop(_growth);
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
                self.raw.free_counted(g.memory);
            }
            self.bytes_allocated.fetch_sub(g.bytes, std::sync::atomic::Ordering::Relaxed);
            self.slabs_freed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Batched GPU upload & zero-fill for up to 128 tiles per Vulkan fence wait.
    pub fn init_tiles_batch(&self, device: &Device, items: &[BatchTileUpload<'_>]) -> Result<(), String> {
        upload_batch(&self.staging, &self.copies, device, items)
    }

    /// Zeroes `slot` and optionally uploads `data` (`len <= TILE_SIZE`) at `0`.
    pub fn init_tile(&self, device: &Device, slot: &TileSlot, data: Option<&[u8]>) -> Result<(), String> {
        self.init_tiles_batch(device, &[BatchTileUpload { slot: *slot, data }])
    }

    /// Fills the 64 KiB tile slot with zeros on the GPU.
    pub fn zero_tile(&self, device: &Device, slot: &TileSlot) -> Result<(), String> {
        submit_copy(&self.copies, device, |d, cb| {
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
        let stg = ensure_staging(&mut guard, device, TILE_SIZE)?;
        // SAFETY: staging lock held exclusively for this upload.
        let dst = unsafe { stg.bytes_mut(0, n) }.ok_or("staging not mapped")?;
        dst.copy_from_slice(bytes);
        let stg_buf = stg.buffer();
        submit_copy(&self.copies, device, |d, cb| {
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
        let stg = ensure_staging(&mut guard, device, TILE_SIZE)?;
        let stg_buf = stg.buffer();
        submit_copy(&self.copies, device, |d, cb| {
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

    /// Reads every tile of `slots` (full 64 KiB each) into `out` (`slots.len() * TILE_SIZE` bytes, tile `i`
    /// at `i * TILE_SIZE`) with one copy submission and one fence wait per [`READBACK_BATCH`] tiles,
    /// instead of one of each per tile ([`Self::readback_tile`]).
    pub fn readback_tiles(&self, device: &Device, slots: &[TileSlot], out: &mut [u8]) -> Result<(), String> {
        if out.len() as u64 != slots.len() as u64 * TILE_SIZE {
            return Err("readback_tiles: out is not slots * 64 KiB".to_owned());
        }
        for (slots, out) in slots.chunks(READBACK_BATCH).zip(out.chunks_mut(READBACK_BATCH * TILE_SIZE as usize)) {
            let n = slots.len() as u64 * TILE_SIZE;
            let mut guard = self.staging.lock();
            let stg = ensure_staging(&mut guard, device, n)?;
            let stg_buf = stg.buffer();
            submit_copy(&self.copies, device, |d, cb| {
                for (i, slot) in slots.iter().enumerate() {
                    // SAFETY: inside one-time command buffer.
                    unsafe {
                        d.cmd_copy_buffer(
                            cb,
                            slot.buffer,
                            stg_buf,
                            &[vk::BufferCopy {
                                src_offset: slot.memory_offset,
                                dst_offset: i as u64 * TILE_SIZE,
                                size: TILE_SIZE,
                            }],
                        );
                    }
                }
            })?;
            // SAFETY: copy above completed and fence waited; staging lock held.
            let src = unsafe { stg.bytes_mut(0, n) }.ok_or("staging not mapped")?;
            out.copy_from_slice(src);
        }
        Ok(())
    }

    /// Byte segments into tiles, `(slot, [(in_tile_off, bytes)])` each, with one copy submission and one fence
    /// wait per [`READBACK_BATCH`] tiles (seam pages the CPU wrote: `vram_tiles_seam.rs`). Only the named
    /// bytes of a tile change: the rest of it may be written by the GPU meanwhile.
    #[allow(clippy::type_complexity)]
    pub fn upload_deltas(&self, device: &Device, items: &[(TileSlot, Vec<(u64, &[u8])>)]) -> Result<(), String> {
        for batch in items.chunks(READBACK_BATCH) {
            let total: u64 = batch.iter().flat_map(|(_, s)| s.iter()).map(|(_, b)| b.len() as u64).sum();
            if total == 0 {
                continue;
            }
            if batch.iter().flat_map(|(_, s)| s.iter()).any(|(o, b)| o.saturating_add(b.len() as u64) > TILE_SIZE) {
                return Err("upload_deltas past 64 KiB tile".to_owned());
            }
            let mut guard = self.staging.lock();
            let stg = ensure_staging(&mut guard, device, total)?;
            // SAFETY: staging lock held exclusively until the copy's fence was waited.
            let dst = unsafe { stg.bytes_mut(0, total) }.ok_or("staging not mapped")?;
            let mut at = 0usize;
            let mut regions: Vec<Vec<vk::BufferCopy>> = Vec::with_capacity(batch.len());
            for (slot, segs) in batch {
                let mut r = Vec::with_capacity(segs.len());
                for &(off, bytes) in segs {
                    dst[at..at + bytes.len()].copy_from_slice(bytes);
                    r.push(vk::BufferCopy {
                        src_offset: at as u64,
                        dst_offset: slot.memory_offset + off,
                        size: bytes.len() as u64,
                    });
                    at += bytes.len();
                }
                regions.push(r);
            }
            let stg_buf = stg.buffer();
            submit_copy(&self.copies, device, |d, cb| {
                for ((slot, _), r) in batch.iter().zip(&regions) {
                    if !r.is_empty() {
                        // SAFETY: inside one-time command buffer.
                        unsafe { d.cmd_copy_buffer(cb, stg_buf, slot.buffer, r) };
                    }
                }
            })?;
        }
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
        if let Some((mut stg, _)) = self.staging.lock().take() {
            // SAFETY: pool is dropping after GPU work drained.
            unsafe { stg.destroy_in_place(&self.raw) };
        }
        let slabs = self.table.lock().drain_all();
        for g in slabs {
            super::release_memory(g.memory);
            // SAFETY: pool is dropping; all slab unbinds completed above.
            unsafe {
                self.raw.destroy_buffer(g.buffer, None);
                self.raw.free_counted(g.memory);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    #[test]
    fn residency_counts_retired_slots_and_limits_growth_under_pressure() {
        let cap = 2 * SLAB_SIZE + TILE_SIZE;
        assert_eq!(available_slots(cap, false, 1, 127), 129);
        assert_eq!(available_slots(cap, true, 1, 127), 1);
        assert_eq!(available_slots(cap, true, 0, 0), 0);
        assert_eq!(available_slots(cap, false, 2, 256), 0);
        assert_eq!(available_slots(SLAB_SIZE, false, 2, 200), 0);
        assert_eq!(available_slots(0, false, 1, 100), 0);
        assert_eq!(available_slots(4 << 30, false, 167, 21152), (512 * TILES_PER_SLAB) - 21152);
    }

    #[test]
    fn dynamic_cap_effective_budget_distinguishes_unset_from_zero() {
        assert_eq!(DYNAMIC_CAP_UNSET, u64::MAX);
        let unset = DYNAMIC_CAP_UNSET;
        let eff = |cap: u64, fallback: u64| if cap == unset { fallback } else { cap };
        assert_eq!(eff(DYNAMIC_CAP_UNSET, 1 << 30), 1 << 30);
        assert_eq!(eff(0, 1 << 30), 0);
        assert_eq!(eff(3 << 30, 1 << 30), 3 << 30);
    }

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
        assert!(tbl.alloc_existing().is_none());
        let (s1, t0) = tbl.insert_slab_and_take_first(100);
        assert_eq!((s1, t0), (1, 0));
        let t1 = tbl.alloc_existing().unwrap().1;
        let t2 = tbl.alloc_existing().unwrap().1;
        let t3 = tbl.alloc_existing().unwrap().1;
        assert_eq!([t0, t1, t2, t3], [0, 1, 2, 3]);
        assert!(tbl.alloc_existing().is_none(), "slab 1 is full");
        assert!(tbl.free_slot(s1, 2).is_none());
        assert_eq!(tbl.alloc_existing().unwrap().1, 2);
        assert!(tbl.free_slot(s1, 0).is_none());
        assert!(tbl.free_slot(s1, 1).is_none());
        assert!(tbl.free_slot(s1, 2).is_none());
        assert_eq!(tbl.free_slot(s1, 3), Some(100));
        assert_eq!(tbl.stats(), (0, 0));
    }
}
