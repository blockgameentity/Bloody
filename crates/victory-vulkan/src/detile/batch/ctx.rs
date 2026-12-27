//! One worker thread's command pool, descriptor pools and what is still in flight from them.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;

use super::{SETS_PER_POOL, WAITED_US, sets};
use crate::detile::DetileStatic;
use crate::detile::gens::{Alloc, Gens, Graveyard};
use crate::device::Device;
use crate::image::ImageView;
use crate::sync::Timeline;

/// Pools per thread before a worker waits.
const MAX_POOLS: usize = 8;
const MAX_SPARE_VIEWS: usize = 32;

static GRAVE: Mutex<Graveyard<Orphan>> = Mutex::new(Graveyard::new());
static GRAVE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// One submitted command buffer and everything it uses.
pub(super) struct Used {
    pub(super) value: u64,
    pub(super) cb: vk::CommandBuffer,
    pub(super) views: Vec<ImageView>,
    pub(super) _keep_alive: Vec<Box<dyn Send>>,
}

/// One worker thread's pools.
pub(super) struct ThreadCtx {
    pub(super) device_raw: u64,
    pub(super) dev: crate::device::DeviceTable,
    timeline: Arc<Timeline>,
    cmd_pool: vk::CommandPool,
    pub(super) free_cbs: Vec<vk::CommandBuffer>,
    pub(super) spare_views: Vec<Vec<ImageView>>,
    pub(super) used: Vec<Used>,
    pub(super) progress: sets::BatchProgress,
    pub(super) gens: Gens<vk::DescriptorPool>,
    pub(super) sets: Vec<sets::PoolSets>,
}

/// A thread's pools after it exited, freed once the GPU passed its last batch.
struct Orphan {
    dev: crate::device::DeviceTable,
    timeline: Arc<Timeline>,
    cmd_pool: vk::CommandPool,
    pools: Vec<vk::DescriptorPool>,
    _used: Vec<Used>,
}

impl Drop for Orphan {
    fn drop(&mut self) {
        // SAFETY: the grave frees an orphan only once its last batch finished;
        // the pools are this orphan's alone.
        unsafe {
            for p in &self.pools {
                self.dev.destroy_descriptor_pool(*p, None);
            }
            self.dev.destroy_command_pool(self.cmd_pool, None);
        }
    }
}

impl Drop for ThreadCtx {
    fn drop(&mut self) {
        let value = self
            .used
            .iter()
            .map(|u| u.value)
            .max()
            .unwrap_or(0)
            .max(self.gens.last_value());
        let orphan = Orphan {
            dev: crate::device::DeviceTable::of(&self.dev),
            timeline: Arc::clone(&self.timeline),
            cmd_pool: self.cmd_pool,
            pools: self.gens.pools().collect(),
            _used: std::mem::take(&mut self.used),
        };
        GRAVE.lock().bury(value, orphan);
        GRAVE_COUNT.fetch_add(1, Relaxed);
    }
}

/// Frees the pools of exited threads the GPU is done with.
pub(super) fn reap_grave() {
    if GRAVE_COUNT.load(Relaxed) == 0 {
        return;
    }
    let reaped = {
        let mut g = GRAVE.lock();
        g.reap_if(|v, o| o.timeline.value().unwrap_or(0) >= v)
    };
    if !reaped.is_empty() {
        GRAVE_COUNT.fetch_sub(reaped.len(), Relaxed);
    }
    drop(reaped);
}

impl ThreadCtx {
    pub(super) fn new(device: &Device, st: &DetileStatic) -> Result<Self, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: valid create info on a live device.
        let cmd_pool = unsafe { st.device.create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool (detile batch): {e}"))?;
        Ok(ThreadCtx {
            device_raw: st.device_raw,
            dev: crate::device::DeviceTable::of(&st.device),
            timeline: Arc::clone(&st.timeline),
            cmd_pool,
            free_cbs: Vec::new(),
            spare_views: Vec::new(),
            used: Vec::new(),
            progress: sets::BatchProgress::default(),
            gens: Gens::new(SETS_PER_POOL, MAX_POOLS),
            sets: Vec::new(),
        })
    }

    /// Keeps an emptied view vector for a later batch.
    pub(super) fn spare(&mut self, mut views: Vec<ImageView>) {
        views.clear();
        if self.spare_views.len() < MAX_SPARE_VIEWS {
            self.spare_views.push(views);
        }
    }

    /// Frees what the GPU is done with.
    pub(super) fn reclaim(&mut self, done: u64) {
        let mut i = 0;
        while i < self.used.len() {
            if self.used[i].value <= done {
                let u = self.used.swap_remove(i);
                self.free_cbs.push(u.cb);
                self.spare(u.views);
            } else {
                i += 1;
            }
        }
    }

    pub(super) fn acquire_cb(&mut self) -> Result<vk::CommandBuffer, String> {
        if let Some(cb) = self.free_cbs.pop() {
            // SAFETY: `cb` is idle and the pool is this thread's.
            unsafe {
                self.dev
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            }
            .map_err(|e| format!("vkResetCommandBuffer (detile batch): {e}"))?;
            return Ok(cb);
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is this thread's.
        unsafe { self.dev.allocate_command_buffers(&info) }
            .map(|v| v[0])
            .map_err(|e| format!("vkAllocateCommandBuffers (detile batch): {e}"))
    }

    /// Reserves `n` descriptor sets in one pool; waits on the timeline (only
    /// this thread) when all its pools are busy.
    pub(super) fn reserve_sets_with(
        &mut self,
        n: u32,
        mut done: u64,
        timeline: &Timeline,
    ) -> Result<usize, String> {
        loop {
            match self.gens.alloc(n, done) {
                Alloc::Use { idx, resets } => {
                    for r in resets {
                        self.sets[r].rewind();
                    }
                    return Ok(idx);
                }
                Alloc::NeedPool { resets } => {
                    for r in resets {
                        self.sets[r].rewind();
                    }
                    let sizes = [vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_IMAGE)
                        .descriptor_count(self.gens.cap())];
                    let info = vk::DescriptorPoolCreateInfo::default()
                        .max_sets(self.gens.cap())
                        .pool_sizes(&sizes);
                    // SAFETY: valid create info on a live device.
                    let pool = unsafe { self.dev.create_descriptor_pool(&info, None) }
                        .map_err(|e| format!("vkCreateDescriptorPool (detile batch): {e}"))?;
                    self.gens.add(pool);
                    self.sets.push(sets::PoolSets::default());
                }
                Alloc::Wait(v) => {
                    let t = std::time::Instant::now();
                    timeline.wait(v)?;
                    WAITED_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
                }
                Alloc::TooBig => {
                    return Err(
                        "P5(b) detile batch: too many mips for one descriptor pool".to_owned()
                    );
                }
            }
            done = timeline.value().unwrap_or(0);
        }
    }
}
