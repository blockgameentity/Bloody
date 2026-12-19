//! Pipelined tile uploads: submit a batch of tile copies and return at once with a [`PendingTiles`] to
//! poll or wait on, instead of blocking on the fence ([`super::slabs::TileSlabPool::init_tiles_batch`]).
//!
//! A batch owns one staging buffer and one command slot until its fence has signalled; both come from small
//! free lists (`AsyncPool`), so several batches are in flight at once (the caller bounds how many). The
//! copies go to the tile-copy queue (`lock_copy_queue`), a hardware channel of their own, so they do not
//! queue behind texture uploads. The bytes are copied into staging before `submit_tiles_async` returns:
//! the caller's source views may be unmapped at once.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;

use super::slabs::{BatchTileUpload, TILE_SIZE, TILES_PER_SLAB, TileSlabPool};
use super::slabs_copy::{
    CopyCommands, FENCE_WAIT_NS, ensure_staging, lock_copy_queue, plan_chunk, poll_until, record_and_submit,
    record_grouped_copies,
};
use crate::device::Device;
use crate::staging::memory::HostBuffer;

/// Idle objects kept for reuse (more are destroyed / dropped).
const KEEP: usize = 6;

/// Free lists of the pipelined path.
#[derive(Default)]
pub(super) struct AsyncPool {
    cmds: Mutex<Vec<CopyCommands>>,
    stages: Mutex<Vec<(HostBuffer, u64)>>,
}

/// A submitted tile batch. [`Self::is_done`] polls its fence; [`Self::wait`] sleeps until it signals and
/// recycles the staging buffer and command slot. Dropped unfinished, it waits (blocking) first.
pub struct PendingTiles {
    pool: Arc<TileSlabPool>,
    inner: Option<(CopyCommands, Option<(HostBuffer, u64)>)>,
}

impl PendingTiles {
    /// Whether the copies have completed on the GPU.
    pub fn is_done(&self) -> Result<bool, String> {
        let Some((cmds, _)) = &self.inner else { return Ok(true) };
        // SAFETY: the fence belongs to this live device and is only reset after a successful wait.
        unsafe { self.pool.raw.get_fence_status(cmds.fence) }.map_err(|e| format!("tile copy fence: {e}"))
    }

    /// Sleeps (50 us spin, then 50-500 us naps) until the copies completed, at most 20 s.
    pub fn wait(mut self) -> Result<(), String> {
        let started = std::time::Instant::now();
        let raw = self.pool.raw.clone();
        let Some((cmds, stage)) = self.inner.take() else { return Ok(()) };
        let fence = cmds.fence;
        let res = poll_until(
            // SAFETY: as in `is_done`.
            || unsafe { raw.get_fence_status(fence) },
            Duration::from_nanos(FENCE_WAIT_NS),
            std::thread::sleep,
            || started.elapsed(),
        );
        match res {
            Ok(Ok(())) => {
                self.pool.asyn.recycle(&self.pool.raw, cmds, stage);
                Ok(())
            }
            other => {
                // The driver may still use these objects: never reset or free them.
                std::mem::forget((cmds, stage));
                Err(match other {
                    Err(e) => format!("tile copy wait: {e}"),
                    _ => "tile copy wait: timed out".to_owned(),
                })
            }
        }
    }
}

impl Drop for PendingTiles {
    fn drop(&mut self) {
        let Some((cmds, stage)) = self.inner.take() else { return };
        // SAFETY: the fence belongs to this live device.
        let done = unsafe { self.pool.raw.wait_for_fences(&[cmds.fence], true, FENCE_WAIT_NS) }.is_ok();
        if done {
            self.pool.asyn.recycle(&self.pool.raw, cmds, stage);
        } else {
            std::mem::forget((cmds, stage));
        }
    }
}

impl AsyncPool {
    fn recycle(&self, raw: &ash::Device, cmds: CopyCommands, stage: Option<(HostBuffer, u64)>) {
        if let Ok(cmds) = cmds.reset() {
            let mut idle = self.cmds.lock();
            if idle.len() < KEEP {
                idle.push(cmds);
            }
        }
        if let Some(stage) = stage {
            let mut idle = self.stages.lock();
            if idle.len() < KEEP {
                idle.push(stage);
            } else {
                // SAFETY: its fence signalled, so the GPU is done with it.
                unsafe { stage.0.destroy(raw) };
            }
        }
    }
}

impl TileSlabPool {
    /// Uploads (and zero-fills) up to one slab of tiles with one submission and returns without waiting.
    /// Same bytes and fills as [`Self::init_tiles_batch`]; the data is copied to staging before this returns.
    pub fn submit_tiles_async(
        self: &Arc<Self>,
        device: &Device,
        items: &[BatchTileUpload<'_>],
    ) -> Result<PendingTiles, String> {
        if items.is_empty() || items.len() > TILES_PER_SLAB {
            return Err(format!("submit_tiles_async: {} tiles", items.len()));
        }
        let mut copy_bytes = 0u64;
        for item in items {
            if let Some(b) = item.data {
                if b.len() as u64 > TILE_SIZE {
                    return Err(format!("submit_tiles_async overflow: {} > {TILE_SIZE}", b.len()));
                }
                copy_bytes += b.len() as u64;
            }
        }
        let mut stage = self.asyn.stages.lock().pop();
        let planned = self.plan_batch(&mut stage, device, items, copy_bytes);
        let (fills, copies, stg_buf) = match planned {
            Ok(p) => p,
            Err(e) => {
                self.asyn.recycle_stage(stage);
                return Err(e);
            }
        };
        let d = device.device();
        let (family, queue, guard) = lock_copy_queue(device);
        let cmds = match self.asyn.cmds.lock().pop() {
            Some(c) if c.family == family => Ok(c),
            _ => CopyCommands::new(d, family),
        };
        let cmds = match cmds {
            Ok(c) => c,
            Err(e) => {
                self.asyn.recycle_stage(stage);
                return Err(e.to_string());
            }
        };
        // SAFETY: an idle, reset command slot of `queue`'s family, queue locked until the submit returns.
        let sent = unsafe {
            record_and_submit(d, cmds.cb, cmds.fence, queue, |d, cb| {
                // SAFETY: inside the one-time command buffer; offsets/sizes are 4-byte aligned.
                unsafe {
                    for &(buf, off, sz) in &fills {
                        d.cmd_fill_buffer(cb, buf, off, sz, 0);
                    }
                    if let Some(src) = stg_buf {
                        record_grouped_copies(d, cb, src, &copies);
                    }
                }
            })
        };
        drop(guard);
        if let Err(e) = sent {
            // Nothing was submitted: the slot is dropped (its pool destroyed), the staging goes back.
            self.asyn.recycle_stage(stage);
            return Err(e);
        }
        Ok(PendingTiles { pool: self.clone(), inner: Some((cmds, stage)) })
    }

    #[allow(clippy::type_complexity)]
    fn plan_batch(
        &self,
        stage: &mut Option<(HostBuffer, u64)>,
        device: &Device,
        items: &[BatchTileUpload<'_>],
        copy_bytes: u64,
    ) -> Result<(Vec<(vk::Buffer, u64, u64)>, Vec<(vk::Buffer, vk::BufferCopy)>, Option<vk::Buffer>), String> {
        if copy_bytes == 0 {
            let fills = items.iter().map(|i| (i.slot.buffer, i.slot.memory_offset, TILE_SIZE)).collect();
            return Ok((fills, Vec::new(), None));
        }
        let stg = ensure_staging(stage, device, copy_bytes.max(TILE_SIZE))?;
        // SAFETY: this batch owns the staging buffer until its fence signalled.
        let dst = unsafe { stg.bytes_mut(0, copy_bytes) }.ok_or("staging not mapped")?;
        let (fills, copies) = plan_chunk(dst, items);
        Ok((fills, copies, Some(stg.buffer())))
    }
}

impl AsyncPool {
    fn recycle_stage(&self, stage: Option<(HostBuffer, u64)>) {
        if let Some(stage) = stage {
            let mut idle = self.stages.lock();
            if idle.len() < KEEP {
                idle.push(stage);
            }
        }
    }
}

/// `submit_tiles_async` on the device: bytes and zero fills land exactly as with `init_tiles_batch`, several
/// batches in flight at once, and the pipelined path is timed against the blocking one (same batches).
/// Compare `VICTORY_TILE_COPY_QUEUE=0` with the default for the effect of the tile queue.
/// Opt-in `VICTORY_GATES=G17`.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn g17_tile_async_upload() {
    if !crate::gates::opted_in("G17") {
        return;
    }
    let Some(device) = crate::device::create(c"tile-async", &[]).unwrap() else { return };
    let pool = Arc::new(TileSlabPool::new(&device));
    const BATCHES: usize = 96;
    const PER: usize = 8;
    let tiles: Vec<_> = match (0..BATCHES.min(32) * PER).map(|_| pool.alloc_tile(&device, u32::MAX)).collect() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("G17 skipped: {e}");
            return;
        }
    };
    let pattern = |batch: usize, tile: usize, len: usize| -> Vec<u8> {
        (0..len).map(|i| (batch * 31 + tile * 7 + i * 13) as u8 | 1).collect()
    };
    let lens = [TILE_SIZE as usize, 4096, 0, TILE_SIZE as usize - 4];
    let make = |batch: usize| -> Vec<Vec<u8>> {
        (0..PER).map(|t| pattern(batch, t, lens[(batch + t) % lens.len()])).collect()
    };
    fn items<'a>(tiles: &[super::slabs::TileSlot], datas: &'a [Vec<u8>], base: usize) -> Vec<BatchTileUpload<'a>> {
        datas
            .iter()
            .enumerate()
            .map(|(t, d)| BatchTileUpload { slot: tiles[base + t], data: (!d.is_empty()).then_some(d.as_slice()) })
            .collect()
    }
    // Exactness: 4 batches in flight at once over disjoint tiles, then read every tile back.
    let datas: Vec<Vec<Vec<u8>>> = (0..4).map(make).collect();
    let pending: Vec<_> = datas
        .iter()
        .enumerate()
        .map(|(b, d)| pool.submit_tiles_async(&device, &items(&tiles, d, b * PER)).unwrap())
        .collect();
    for p in pending {
        p.wait().unwrap();
    }
    let mut back = vec![0u8; TILE_SIZE as usize];
    for (b, d) in datas.iter().enumerate() {
        for (t, bytes) in d.iter().enumerate() {
            pool.readback_tile(&device, &tiles[b * PER + t], &mut back).unwrap();
            assert_eq!(&back[..bytes.len()], &bytes[..], "batch {b} tile {t} bytes");
            assert!(back[bytes.len()..].iter().all(|&x| x == 0), "batch {b} tile {t} tail not zero-filled");
        }
    }
    // Throughput: BATCHES batches of PER tiles, blocking vs pipelined (depth 4).
    let datas: Vec<Vec<Vec<u8>>> = (0..BATCHES).map(make).collect();
    let t0 = std::time::Instant::now();
    for (b, d) in datas.iter().enumerate() {
        pool.init_tiles_batch(&device, &items(&tiles, d, (b % 32) * PER)).unwrap();
    }
    let sync_us = t0.elapsed().as_micros() as f64 / BATCHES as f64;
    let t0 = std::time::Instant::now();
    let mut ring = std::collections::VecDeque::new();
    for (b, d) in datas.iter().enumerate() {
        if ring.len() == 4 {
            ring.pop_front().map(PendingTiles::wait).unwrap().unwrap();
        }
        ring.push_back(pool.submit_tiles_async(&device, &items(&tiles, d, (b % 32) * PER)).unwrap());
    }
    for p in ring {
        p.wait().unwrap();
    }
    let async_us = t0.elapsed().as_micros() as f64 / BATCHES as f64;
    for t in tiles {
        pool.free_tile(t.slab_id, t.slot_idx);
    }
    eprintln!(
        "GATE G17 PASS tile batches of {PER}: blocking {sync_us:.0} us/batch, pipelined x4 {async_us:.0} us/batch \
         (tile queue: {})",
        device.tile_copy_lane().is_some()
    );
}
