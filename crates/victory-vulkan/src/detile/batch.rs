//! Batched GPU detile (`VICTORY_DETILE_BATCH=1`, off by default).
//!
//! The serial path (`run_detile`) holds the global `RUNNER` mutex while it
//! makes a view and a descriptor set per mip, records a command buffer and
//! does its own `vkQueueSubmit2` under `queue_access`, and it waits for the
//! GPU (with the lock held) when 4096 sets are in flight. With a busy GPU
//! that serialised every texture worker behind one wait.
//!
//! Here a worker only takes the global lock for a few field reads (pipeline
//! handles, the scattered page-table ring). Views, descriptor sets and the
//! command buffer come from the worker's own pools (`ThreadCtx`: command pool,
//! descriptor pools reset per generation, see `gens`), and the finished
//! command buffer goes to the [`Combiner`]: one leader submits everything
//! queued in one `vkQueueSubmit2` signalling one timeline value. A worker
//! returns when its batch was submitted, the same point the serial path
//! returned at; its resources are released when the timeline passes the batch
//! value. Every ordering rule of the serial path stays: the image is handed out
//! only after its commands are queued, source pins (`keep_alive`) live until
//! the GPU passed the batch, the queue is only touched under `queue_access`.

use std::cell::RefCell;
use std::sync::LazyLock;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use super::combine::{Combiner, Submitter};
use super::gens::{Alloc, Gens, Graveyard};
use super::record::{self, Ctx};
use super::{DetileDispatch, DetileRunner, DetileShaders, PAGE_RING_BYTES, RUNNER, RUNNER_WAIT, get_or_init};
use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::submit2::{self, Sem};

/// Sets per descriptor pool, and pools per thread before a worker waits.
const SETS_PER_POOL: u32 = 512;
const MAX_POOLS: usize = 8;

/// `VICTORY_DETILE_BATCH=1` turns the batched path on.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DETILE_BATCH").is_some_and(|v| v == "1"))
}

static COMBINER: LazyLock<Combiner<vk::CommandBuffer>> = LazyLock::new(Combiner::new);
static GRAVE: Mutex<Graveyard<Orphan>> = Mutex::new(Graveyard::new());
static WAITED_US: AtomicU64 = AtomicU64::new(0);

struct QueueSubmitter<'a> {
    device: &'a Device,
    timeline: vk::Semaphore,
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
        let (batches, n) = COMBINER.stats();
        // `stats` is bumped after this returns: report the batch being made.
        let (batches, n) = (batches + 1, n + items.len() as u64);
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
    cmd_pool: vk::CommandPool,
    free_cbs: Vec<vk::CommandBuffer>,
    used: Vec<Used>,
    gens: Gens<vk::DescriptorPool>,
}

/// A thread's pools after it exited, freed once the GPU passed its last batch.
struct Orphan {
    dev: ash::Device,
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

/// What a worker reads under the global lock.
struct Shared {
    pipe: vk::Pipeline,
    pipe_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    timeline: std::sync::Arc<crate::sync::Timeline>,
    dev: Option<ash::Device>,
}

fn pipe_for(r: &DetileRunner, f: vk::Format) -> Result<vk::Pipeline, String> {
    Ok(match f {
        vk::Format::R8_UINT => r.pipe_1b,
        vk::Format::R16_UINT => r.pipe_2b,
        vk::Format::R32_UINT => r.pipe_4b,
        vk::Format::R32G32_UINT => r.pipe_8b,
        vk::Format::R32G32B32A32_UINT => r.pipe_16b,
        other => return Err(format!("unsupported P5(b) detile view format {other:?}")),
    })
}

/// Takes a slot in the page-table ring and fills it; waits for the GPU with
/// the global lock released.
fn take_page_slot(
    device: &Device,
    shaders: DetileShaders<'_>,
    page_bdas: &[u64],
) -> Result<Option<(u64, u64)>, String> {
    if page_bdas.is_empty() {
        return Ok(None);
    }
    let bytes = std::mem::size_of_val(page_bdas) as u64;
    if bytes > PAGE_RING_BYTES {
        return Err("P5(b) scattered page table exceeds ring capacity".to_owned());
    }
    for _ in 0..20_000 {
        let (oldest, timeline) = {
            let mut g = RUNNER_WAIT.lock(&RUNNER);
            let r = get_or_init(&mut g, device, shaders)?;
            r.page_ring.retire(r.timeline.value().unwrap_or(0));
            if let Some(slot) = r.page_ring.alloc(bytes, 8) {
                // SAFETY: `page.ptr` is mapped for `PAGE_RING_BYTES` and the
                // slot owns `offset .. offset + bytes` exclusively.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        page_bdas.as_ptr().cast::<u8>(),
                        r.page.ptr.add(slot.offset as usize),
                        bytes as usize,
                    );
                }
                return Ok(Some((slot.id, r.page.bda + slot.offset)));
            }
            (r.page_ring.oldest_value(), r.timeline.clone())
        };
        match oldest {
            Some(v) => timeline.wait(v)?,
            // The oldest slot belongs to a worker that has not submitted yet.
            None => std::thread::sleep(std::time::Duration::from_micros(200)),
        }
    }
    Err("P5(b) scattered page table ring stayed full".to_owned())
}

fn seal_page(slot: Option<(u64, u64)>, value: u64) {
    if let Some((id, _)) = slot
        && let Some(r) = RUNNER_WAIT.lock(&RUNNER).as_mut()
    {
        r.page_ring.seal(id, value);
    }
}

impl ThreadCtx {
    fn new(device: &Device, raw: u64, dev: ash::Device) -> Result<Self, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: valid create info on a live device.
        let cmd_pool = unsafe { dev.create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool (detile batch): {e}"))?;
        Ok(ThreadCtx {
            device_raw: raw,
            dev,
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
    fn reserve_sets(&mut self, n: u32, timeline: &crate::sync::Timeline) -> Result<usize, String> {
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
    let raw = device.device().handle().as_raw();
    let need_dev = CTX.with(|c| c.borrow().as_ref().is_none_or(|x| x.device_raw != raw));
    let shared = {
        let mut g = RUNNER_WAIT.lock(&RUNNER);
        let r = get_or_init(&mut g, device, shaders)?;
        Shared {
            pipe: pipe_for(r, view_format)?,
            pipe_layout: r.pipe_layout,
            set_layout: r.set_layout,
            timeline: r.timeline.clone(),
            dev: need_dev.then(|| r.device.clone()),
        }
    };
    let page_slot = take_page_slot(device, shaders, page_bdas)?;
    let out = CTX.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(dev) = shared.dev.clone() {
            *c = Some(ThreadCtx::new(device, raw, dev)?);
        }
        let ctx = c.as_mut().ok_or("detile batch: no thread context")?;
        record_and_submit(
            ctx,
            device,
            &shared,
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
            seal_page(page_slot, value);
            Ok(())
        }
        Err(e) => {
            seal_page(page_slot, 0);
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_and_submit(
    ctx: &mut ThreadCtx,
    device: &Device,
    shared: &Shared,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    keep_alive: Option<Box<dyn Send>>,
    in_place: bool,
) -> Result<u64, String> {
    if !GRAVE.lock().is_empty() {
        let done = shared.timeline.value().unwrap_or(0);
        drop(GRAVE.lock().reap(done));
    }
    ctx.reclaim(shared.timeline.value().unwrap_or(0));
    let n = dispatches.len() as u32;
    let idx = ctx.reserve_sets(n, &shared.timeline)?;
    let cb = match ctx.acquire_cb() {
        Ok(cb) => cb,
        Err(e) => {
            ctx.gens.abort(idx, n);
            return Err(e);
        }
    };
    let pool = ctx.gens.pool(idx);
    let layouts = [shared.set_layout];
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
        pipe_layout: shared.pipe_layout,
        pipe: shared.pipe,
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
        timeline: shared.timeline.handle(),
    };
    match COMBINER.submit(&submitter, cb) {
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
    COMBINER.stats()
}
