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
