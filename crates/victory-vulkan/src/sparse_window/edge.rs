//! Host-import memory type probing and edge shadow tiles for partial 64 KiB boundary pages.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use ash::vk;
use ash::vk::Handle;
use parking_lot::Mutex;

use super::order::{self, Mark};
use super::pending::PendingBind;
use super::plan::EdgeTile;
use super::slabs::{BatchTileUpload, TILE_SIZE, TileSlabPool, TileSlot};
use crate::device::Device;

/// Queries the exact `VkDeviceMemory` type index that `mirror::import` uses for `host_ptr`.
pub fn host_import_memory_type(device: &Device, host_ptr: usize) -> Option<u32> {
    if !device.extensions.external_memory_host || host_ptr == 0 {
        return None;
    }
    let get_props_fp = device.host_pointer_props_fp().unwrap_or_else(|| {
        ash::ext::external_memory_host::Device::load(device.instance(), device.device())
            .fp()
            .get_memory_host_pointer_properties_ext
    });
    let mut props = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: `host_ptr` is a live host pointer queried for external host allocation properties.
    let code = unsafe {
        (get_props_fp)(
            device.device().handle(),
            vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            host_ptr as *mut std::ffi::c_void,
            &mut props,
        )
    };
    if code != vk::Result::SUCCESS {
        return None;
    }
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let all = device.memory_properties();
    let types = &all.memory_types[..all.memory_type_count as usize];
    crate::resource::memory_type(props.memory_type_bits, types, want | vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|| crate::resource::memory_type(props.memory_type_bits, types, want))
}

#[derive(Clone, Copy)]
pub(super) struct EdgeTileSlot {
    pub(super) off: u64,
    pub(super) slot: TileSlot,
}

#[derive(Default)]
pub(super) struct EdgePool {
    pool: OnceLock<Arc<TileSlabPool>>,
    by_host: Mutex<HashMap<u64, Vec<EdgeTileSlot>>>,
    deferred_free: Mutex<Vec<(Mark, Vec<EdgeTileSlot>)>>,
}

impl EdgePool {
    fn slab_pool(&self, device: &Device) -> &Arc<TileSlabPool> {
        self.pool.get_or_init(|| Arc::new(TileSlabPool::new(device)))
    }

    pub(super) fn alloc_and_upload(
        &self,
        device: &Device,
        type_bits: u32,
        host_memory: u64,
        host_ptr: Option<usize>,
        edges: &[EdgeTile],
    ) -> Result<(Vec<PendingBind>, Vec<EdgeTileSlot>), String> {
        if edges.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let pool = self.slab_pool(device);
        let mut allocated: Vec<TileSlot> = Vec::with_capacity(edges.len());
        let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(edges.len());
        for &e in edges {
            let slot = match pool.alloc_tile(device, type_bits) {
                Ok(s) => s,
                Err(why) => {
                    for s in allocated {
                        pool.free_tile(s.slab_id, s.slot_idx);
                    }
                    return Err(why);
                }
            };
            allocated.push(slot);
            let mut page = vec![0u8; TILE_SIZE as usize];
            if let Some(ptr) = host_ptr.filter(|&p| p != 0) {
                let src_ptr = (ptr as u64).saturating_add(e.host_offset) as *const u8;
                let dst_off = e.in_tile_off as usize;
                let n = e.copy_len as usize;
                if dst_off + n <= page.len() {
                    // SAFETY: `host_ptr` covers the caller's imported host span `[0..host_offset+copy_len)`.
                    let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
                    page[dst_off..dst_off + n].copy_from_slice(src);
                }
            }
            bufs.push(page);
        }
        let uploads: Vec<BatchTileUpload<'_>> = allocated
            .iter()
            .zip(bufs.iter())
            .map(|(&slot, b)| BatchTileUpload { slot, data: Some(b.as_slice()) })
            .collect();
        if let Err(why) = pool.init_tiles_batch(device, &uploads) {
            for s in allocated {
                pool.free_tile(s.slab_id, s.slot_idx);
            }
            return Err(why);
        }
        let mut binds = Vec::with_capacity(edges.len());
        let mut records = Vec::with_capacity(edges.len());
        for (e, slot) in edges.iter().zip(allocated.into_iter()) {
            binds.push(PendingBind {
                off: e.off,
                len: TILE_SIZE,
                owner: slot.memory.as_raw(),
                memory_offset: slot.memory_offset,
                typed: true,
            });
            records.push(EdgeTileSlot { off: e.off, slot });
        }
        self.by_host.lock().entry(host_memory).or_default().extend(records.iter().copied());
        Ok((binds, records))
    }

    pub(super) fn rollback_records(&self, host_memory: u64, records: &[EdgeTileSlot]) {
        if records.is_empty() {
            return;
        }
        {
            let mut map = self.by_host.lock();
            if let Some(vec) = map.get_mut(&host_memory) {
                vec.retain(|e| !records.iter().any(|r| r.off == e.off && r.slot.slab_id == e.slot.slab_id && r.slot.slot_idx == e.slot.slot_idx));
                if vec.is_empty() {
                    map.remove(&host_memory);
                }
            }
        }
        self.free_slots(records);
    }

    pub(super) fn take_in_range(&self, host_memory: u64, lo: u64, hi: u64) -> Vec<EdgeTileSlot> {
        let mut map = self.by_host.lock();
        let Some(vec) = map.get_mut(&host_memory) else {
            return Vec::new();
        };
        let mut taken = Vec::new();
        let mut keep = Vec::with_capacity(vec.len());
        for e in vec.drain(..) {
            if e.off < hi && e.off + TILE_SIZE > lo {
                taken.push(e);
            } else {
                keep.push(e);
            }
        }
        if keep.is_empty() {
            map.remove(&host_memory);
        } else {
            *vec = keep;
        }
        taken
    }

    pub(super) fn take_all(&self, host_memory: u64) -> Vec<EdgeTileSlot> {
        self.by_host.lock().remove(&host_memory).unwrap_or_default()
    }

    pub(super) fn defer_free(&self, mark: Mark, slots: Vec<EdgeTileSlot>) {
        if !slots.is_empty() {
            self.deferred_free.lock().push((mark, slots));
        }
    }

    pub(super) fn has_deferred(&self) -> bool {
        !self.deferred_free.lock().is_empty()
    }

    pub(super) fn drain_deferred(&self, completed: Option<Mark>) {
        let Some(c) = completed else { return };
        let ready: Vec<Vec<EdgeTileSlot>> = {
            let mut q = self.deferred_free.lock();
            if q.is_empty() {
                return;
            }
            let mut out = Vec::new();
            let mut keep = Vec::with_capacity(q.len());
            for (m, slots) in q.drain(..) {
                if order::reached(m, c) {
                    out.push(slots);
                } else {
                    keep.push((m, slots));
                }
            }
            *q = keep;
            out
        };
        for slots in ready {
            self.free_slots(&slots);
        }
    }

    pub(super) fn free_slots(&self, slots: &[EdgeTileSlot]) {
        if let Some(pool) = self.pool.get() {
            for e in slots {
                pool.free_tile(e.slot.slab_id, e.slot.slot_idx);
            }
        }
    }
}

/// Binds a host-imported `VkDeviceMemory` range `[va, va + len)` into the sparse window,
/// handling non-64 KiB-aligned lengths (e.g. `67_166_208`) by binding the 64 KiB-aligned interior
/// directly to `memory` and shadowing up to 2 partial 64 KiB boundary pages into edge VRAM tiles.
pub fn bind_host(
    device: &Device,
    va: u64,
    len: u64,
    memory: vk::DeviceMemory,
    host_ptr: Option<usize>,
    memory_offset: u64,
) -> Option<u64> {
    if !super::requested() {
        return None;
    }
    let w = super::window(device)?;
    let mem_type = host_ptr.and_then(|p| host_import_memory_type(device, p));
    let plan = match super::plan::host_bind_plan(
        &w.geometry,
        va,
        len,
        memory.as_raw(),
        mem_type,
        w.type_bits,
        memory_offset,
    ) {
        Ok(p) => p,
        Err(super::plan::Refuse::Window) => {
            let n = super::COUNT[super::OUTSIDE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if super::direct_requested() && n < 64 {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    len,
                    "VICTORY_SPARSE_DIRECT: host range outside sparse window is unreachable"
                );
            } else if n < 8 {
                tracing::info!(
                    va = format_args!("{va:#x}"),
                    len,
                    "range outside sparse window keeps its own import"
                );
            }
            return None;
        }
        Err(super::plan::Refuse::MemoryOffset) => {
            super::COUNT[super::UNALIGNED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if super::direct_requested() {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    len,
                    memory_offset,
                    "VICTORY_SPARSE_DIRECT: host range offset phase cannot bind cleanly in sparse window"
                );
            }
            return None;
        }
        Err(super::plan::Refuse::Type) => {
            let n = super::COUNT[super::TYPE_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if super::direct_requested() && n < 16 {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    len,
                    memory_type = ?mem_type,
                    window_type_bits = format_args!("{:#x}", w.type_bits),
                    "VICTORY_SPARSE_DIRECT: host memory_type refused by sparse buffer"
                );
            }
            return None;
        }
    };

    let host_raw = memory.as_raw();
    let (edge_binds, edge_records) = if !plan.edges.is_empty() {
        match w.edge.alloc_and_upload(device, w.type_bits, host_raw, host_ptr, &plan.edges) {
            Ok(x) => x,
            Err(why) => {
                tracing::warn!(why, va = format_args!("{va:#x}"), len, "sparse_window edge tile upload failed");
                return None;
            }
        }
    } else {
        (Vec::new(), Vec::new())
    };

    let mut reqs = Vec::with_capacity(1 + edge_binds.len());
    let has_core = plan.core.is_some();
    if let Some(c) = plan.core {
        reqs.push(PendingBind {
            off: c.off,
            len: c.len,
            owner: c.memory,
            memory_offset: c.memory_offset,
            typed: true,
        });
    }
    reqs.extend(edge_binds);
    if !super::bind::push_reqs_sync(w, reqs, Some(has_core)) {
        w.edge.rollback_records(host_raw, &edge_records);
        return None;
    }
    Some(w.geometry.address(w.base, va))
}

