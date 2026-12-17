//! Batched GPU detile (`VICTORY_DETILE_BATCH`, default on; `=0` rollback).
//!
//! The serial path (`run_detile`) holds the global `RUNNER` mutex while it
//! makes a view and a descriptor set per mip, records a command buffer and
//! does its own `vkQueueSubmit2` under `queue_access`, and it waits for the
//! GPU (with the lock held) when 4096 sets are in flight. With a busy GPU
//! that serialised every texture worker behind one wait.
//!
//! Here workers read immutable pipeline/device handles from a `RwLock`
//! (`STATIC`) and scattered page-table slots from a dedicated [`page`] ring
//! with zero `RUNNER` contention. Views, descriptor sets and the command
//! buffer come from the worker's own pools (`ThreadCtx`: command pool,
//! descriptor pools reset per generation, see `gens`), and the finished
//! command buffer goes to the [`Combiner`]: one leader submits everything
//! queued in one `vkQueueSubmit2` signalling one timeline value. A worker
//! returns when its batch was submitted, the same point the serial path
//! returned at; its resources are released when the timeline passes the batch
//! value. Every ordering rule of the serial path stays: the image is handed out
//! only after its commands are queued, source pins (`keep_alive`) live until
//! the GPU passed the batch, the queue is only touched under `queue_access`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use ash::vk;
use parking_lot::Mutex;

use super::combine::{Combiner, Submitter};
use super::gens::{Alloc, Gens, Graveyard};
use super::page;
use super::record::{self, Ctx};
use super::{DetileDispatch, DetileShaders, DetileStatic, get_static};
use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::submit2::{self, Sem};
use crate::sync::Timeline;

/// Sets per descriptor pool, and pools per thread before a worker waits.
const SETS_PER_POOL: u32 = 512;
const MAX_POOLS: usize = 8;

/// `VICTORY_DETILE_BATCH=0` turns the batched path off (default on).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_with(std::env::var("VICTORY_DETILE_BATCH").ok().as_deref()))
}

pub(super) fn enabled_with(val: Option<&str>) -> bool {
    val.is_none_or(|v| v != "0")
}

static GRAVE: Mutex<Graveyard<Orphan>> = Mutex::new(Graveyard::new());
static WAITED_US: AtomicU64 = AtomicU64::new(0);
static TOTAL_BATCHES: AtomicU64 = AtomicU64::new(0);
static TOTAL_TEXTURES: AtomicU64 = AtomicU64::new(0);

struct QueueSubmitter<'a> {
    device: &'a Device,
    timeline: vk::Semaphore,
    combiner: &'a Combiner<vk::CommandBuffer>,
}

impl Submitter<vk::CommandBuffer> for QueueSubmitter<'_> {
    fn submit(&self, items: &[vk::CommandBuffer], value: u64) -> Result<(), String> {
        let sent = {
            let _queue = self.device.queue_access();
            submit2::submit(
                self.device,
                items,
                &[],
                &[Sem::timeline(self.timeline, value)],
                vk::Fence::null(),
            )
        };
        sent?;
        let batches = TOTAL_BATCHES.fetch_add(1, Relaxed) + 1;
        let n = TOTAL_TEXTURES.fetch_add(items.len() as u64, Relaxed) + items.len() as u64;
        let _ = self.combiner;
        if batches == 1 || batches.is_power_of_two() {
            tracing::info!(
                batches,
                textures = n,
                this_batch = items.len(),
                value,
                "P5(b) detile batch: textures per vkQueueSubmit2"
            );
        }
        Ok(())
    }
}

struct Used {
    value: u64,
    cb: vk::CommandBuffer,
    _views: Vec<ImageView>,
    _keep_alive: Option<Box<dyn Send>>,
}

/// One worker thread's pools.
struct ThreadCtx {
    device_raw: u64,
    dev: ash::Device,
    timeline: Arc<Timeline>,
    cmd_pool: vk::CommandPool,
    free_cbs: Vec<vk::CommandBuffer>,
    used: Vec<Used>,
    gens: Gens<vk::DescriptorPool>,
}

/// A thread's pools after it exited, freed once the GPU passed its last batch.
struct Orphan {
    dev: ash::Device,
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
            dev: self.dev.clone(),
            timeline: Arc::clone(&self.timeline),
            cmd_pool: self.cmd_pool,
            pools: self.gens.pools().collect(),
            _used: std::mem::take(&mut self.used),
        };
        GRAVE.lock().bury(value, orphan);
    }
}

thread_local! {
    static CTX: RefCell<Option<ThreadCtx>> = const { RefCell::new(None) };
}

impl ThreadCtx {
    fn new(device: &Device, st: &DetileStatic) -> Result<Self, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: valid create info on a live device.
        let cmd_pool = unsafe { st.device.create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool (detile batch): {e}"))?;
        Ok(ThreadCtx {
            device_raw: st.device_raw,
            dev: st.device.clone(),
            timeline: Arc::clone(&st.timeline),
            cmd_pool,
            free_cbs: Vec::new(),
            used: Vec::new(),
            gens: Gens::new(SETS_PER_POOL, MAX_POOLS),
        })
    }

    /// Frees what the GPU is done with.
    fn reclaim(&mut self, done: u64) {
        let mut i = 0;
        while i < self.used.len() {
            if self.used[i].value <= done {
                let u = self.used.swap_remove(i);
                self.free_cbs.push(u.cb);
            } else {
                i += 1;
            }
        }
    }

    fn acquire_cb(&mut self) -> Result<vk::CommandBuffer, String> {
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
    fn reserve_sets(&mut self, n: u32, timeline: &Timeline) -> Result<usize, String> {
        loop {
            let done = timeline.value().unwrap_or(0);
            match self.gens.alloc(n, done) {
                Alloc::Use { idx, resets } => {
                    for r in resets {
                        // SAFETY: every set of that pool belongs to work the
                        // timeline passed (`Gens` checked), and the pool is ours.
                        unsafe {
                            self.dev.reset_descriptor_pool(
                                self.gens.pool(r),
                                vk::DescriptorPoolResetFlags::empty(),
                            )
                        }
                        .map_err(|e| format!("vkResetDescriptorPool (detile batch): {e}"))?;
                    }
                    return Ok(idx);
                }
                Alloc::NeedPool { resets } => {
                    for r in resets {
                        // SAFETY: as above.
                        unsafe {
                            self.dev.reset_descriptor_pool(
                                self.gens.pool(r),
                                vk::DescriptorPoolResetFlags::empty(),
                            )
                        }
                        .map_err(|e| format!("vkResetDescriptorPool (detile batch): {e}"))?;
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
                }
                Alloc::Wait(v) => {
                    let t = std::time::Instant::now();
                    timeline.wait(v)?;
                    WAITED_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
                }
                Alloc::TooBig => {
                    return Err("P5(b) detile batch: too many mips for one descriptor pool".to_owned());
                }
            }
        }
    }
}

/// The batched twin of `run_detile`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    device: &Device,
    image: &Image,
    view_format: vk::Format,
    shaders: DetileShaders<'_>,
    dispatches: &[DetileDispatch],
    page_bdas: &[u64],
    keep_alive: Option<Box<dyn Send>>,
    in_place: bool,
) -> Result<(), String> {
    if dispatches.is_empty() {
        return Ok(());
    }
    let st = get_static(device, shaders)?;
    let pipe = st.pipe_for(view_format)?;
    let page_slot = page::take_slot(device, &st.timeline, page_bdas)?;
    let out = CTX.with(|c| {
        let mut c = c.borrow_mut();
        if c.as_ref().is_none_or(|x| x.device_raw != st.device_raw) {
            *c = Some(ThreadCtx::new(device, &st)?);
        }
        let ctx = c.as_mut().ok_or("detile batch: no thread context")?;
        record_and_submit(
            ctx,
            device,
            &st,
            pipe,
            image,
            view_format,
            dispatches,
            page_slot.map(|(_, b)| b),
            keep_alive,
            in_place,
        )
    });
    match out {
        Ok(value) => {
            crate::target_layout::set(image.handle(), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            page::seal_slot(page_slot, value);
            Ok(())
        }
        Err(e) => {
            page::seal_slot(page_slot, 0);
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_and_submit(
    ctx: &mut ThreadCtx,
    device: &Device,
    st: &DetileStatic,
    pipe: vk::Pipeline,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    keep_alive: Option<Box<dyn Send>>,
    in_place: bool,
) -> Result<u64, String> {
    if !GRAVE.lock().is_empty() {
        let reaped = GRAVE
            .lock()
            .reap_if(|v, o| o.timeline.value().unwrap_or(0) >= v);
        drop(reaped);
    }
    ctx.reclaim(st.timeline.value().unwrap_or(0));
    let n = dispatches.len() as u32;
    let idx = ctx.reserve_sets(n, &st.timeline)?;
    let cb = match ctx.acquire_cb() {
        Ok(cb) => cb,
        Err(e) => {
            ctx.gens.abort(idx, n);
            return Err(e);
        }
    };
    let pool = ctx.gens.pool(idx);
    let layouts = [st.set_layout];
    let dev = ctx.dev.clone();
    let mut alloc_set = || -> Result<vk::DescriptorSet, String> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: the pool is this thread's and `Gens` reserved room for `n`.
        unsafe { dev.allocate_descriptor_sets(&info) }
            .map(|v| v[0])
            .map_err(|e| format!("vkAllocateDescriptorSets (detile batch): {e}"))
    };
    let rctx = Ctx {
        dev: &ctx.dev,
        pipe_layout: st.pipe_layout,
        pipe,
        in_place,
    };
    let mut views = Vec::with_capacity(dispatches.len());
    let mut sets = Vec::with_capacity(dispatches.len());
    let rec = record::record(
        &rctx,
        device,
        cb,
        image,
        view_format,
        dispatches,
        page_table_bda,
        &mut alloc_set,
        &mut views,
        &mut sets,
    );
    if let Err(e) = rec {
        ctx.gens.abort(idx, n);
        ctx.free_cbs.push(cb);
        return Err(e);
    }
    let submitter = QueueSubmitter {
        device,
        timeline: st.timeline.handle(),
        combiner: &st.combiner,
    };
    match st.combiner.submit(&submitter, cb) {
        Ok(value) => {
            ctx.gens.stamp(idx, n, value);
            ctx.used.push(Used {
                value,
                cb,
                _views: views,
                _keep_alive: keep_alive,
            });
            Ok(value)
        }
        Err(e) => {
            ctx.gens.abort(idx, n);
            ctx.free_cbs.push(cb);
            Err(e)
        }
    }
}

/// Microseconds workers spent waiting for the GPU to free a descriptor pool.
pub(super) fn pool_wait_us() -> u64 {
    WAITED_US.load(Relaxed)
}

/// `(batches, textures)` submitted by the batched path.
pub(super) fn batch_stats() -> (u64, u64) {
    (TOTAL_BATCHES.load(Relaxed), TOTAL_TEXTURES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::enabled_with;

    #[test]
    fn batched_detile_defaults_on_and_respects_zero_rollback() {
        assert!(enabled_with(None));
        assert!(enabled_with(Some("")));
        assert!(enabled_with(Some("1")));
        assert!(!enabled_with(Some("0")));
    }
}
