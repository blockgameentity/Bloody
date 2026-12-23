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
//! descriptor sets rewritten per generation, see `gens`), and the finished
//! command buffer goes to the [`Combiner`]: one leader submits everything
//! queued in one `vkQueueSubmit2` signalling one timeline value. A worker
//! returns when its batch was submitted, the same point the serial path
//! returned at; its resources are released when the timeline passes the batch
//! value. Every ordering rule of the serial path stays: the image is handed out
//! only after its commands are queued, source pins (`keep_alive`) live until
//! the GPU passed the batch, the queue is only touched under `queue_access`.

mod sets;

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;
use smallvec::SmallVec;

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
const SETS_PER_POOL: u32 = 2048;
const MAX_POOLS: usize = 8;
const MAX_BATCH_CBS: usize = 16;
const MAX_BATCH_SETS: u32 = 1024;

/// `VICTORY_DETILE_BATCH=0` turns the batched path off (default on).
pub(super) fn enabled() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = enabled_with(std::env::var("VICTORY_DETILE_BATCH").ok().as_deref());
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

pub(super) fn enabled_with(val: Option<&str>) -> bool {
    val.is_none_or(|v| v != "0")
}

static GRAVE: Mutex<Graveyard<Orphan>> = Mutex::new(Graveyard::new());
static GRAVE_COUNT: AtomicUsize = AtomicUsize::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);
static TOTAL_BATCHES: AtomicU64 = AtomicU64::new(0);
static TOTAL_TEXTURES: AtomicU64 = AtomicU64::new(0);

struct QueueSubmitter<'a> {
    device: &'a Device,
    timeline: vk::Semaphore,
}

impl Submitter<vk::CommandBuffer> for QueueSubmitter<'_> {
    fn submit(&self, items: &[vk::CommandBuffer], value: u64) -> Result<(), String> {
        let sparse_wait = crate::sparse_window::flush_for_submit(self.device);
        let waits_buf;
        let waits: &[Sem] = if let Some((sem, s_val)) = sparse_wait {
            waits_buf = [Sem::timeline(sem, s_val)];
            &waits_buf
        } else {
            &[]
        };
        let sent = {
            let _queue = self.device.queue_access();
            submit2::submit(
                self.device,
                items,
                waits,
                &[Sem::timeline(self.timeline, value)],
                vk::Fence::null(),
            )
        };
        sent?;
        let batches = TOTAL_BATCHES.fetch_add(1, Relaxed) + 1;
        let n = TOTAL_TEXTURES.fetch_add(items.len() as u64, Relaxed) + items.len() as u64;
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
    views: Vec<ImageView>,
    _keep_alive: Option<Box<dyn Send>>,
}

struct PendingCb {
    device_raw: u64,
    timeline: Arc<Timeline>,
    combiner: Arc<Combiner<vk::CommandBuffer>>,
    cb: vk::CommandBuffer,
    idx: usize,
    n_sets: u32,
    views: Vec<ImageView>,
    keep_alive: Option<Box<dyn Send>>,
    page_slot: Option<(u64, u64)>,
    image_handle: vk::Image,
}

#[derive(Default)]
struct BatchBuf {
    depth: u32,
    pending_sets: u32,
    pending_pages: u32,
    items: Vec<PendingCb>,
}

const MAX_SPARE_VIEWS: usize = 32;

/// One worker thread's pools.
struct ThreadCtx {
    device_raw: u64,
    dev: ash::Device,
    timeline: Arc<Timeline>,
    cmd_pool: vk::CommandPool,
    free_cbs: Vec<vk::CommandBuffer>,
    spare_views: Vec<Vec<ImageView>>,
    used: Vec<Used>,
    progress: sets::BatchProgress,
    gens: Gens<vk::DescriptorPool>,
    sets: Vec<sets::PoolSets>,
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
        GRAVE_COUNT.fetch_add(1, Relaxed);
    }
}

thread_local! {
    static CTX: RefCell<Option<ThreadCtx>> = const { RefCell::new(None) };
    static BATCH: RefCell<BatchBuf> = const { RefCell::new(BatchBuf { depth: 0, pending_sets: 0, pending_pages: 0, items: Vec::new() }) };
}

pub fn begin_batch() {
    BATCH.with(|b| b.borrow_mut().depth += 1);
}

pub fn in_batch() -> bool {
    BATCH.with(|b| b.borrow().depth > 0)
}

pub fn end_batch(device: &Device) -> Result<(), String> {
    let should_flush = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        b.depth = b.depth.saturating_sub(1);
        b.depth == 0 && !b.items.is_empty()
    });
    if should_flush {
        flush_batch(device)
    } else {
        Ok(())
    }
}

pub fn abort_batch() {
    let (should_abort, items) = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        b.depth = b.depth.saturating_sub(1);
        if b.depth == 0 && !b.items.is_empty() {
            b.pending_sets = 0;
            b.pending_pages = 0;
            (true, std::mem::take(&mut b.items))
        } else {
            (false, Vec::new())
        }
    });
    if should_abort {
        release_pending(items, None);
    }
}

pub fn flush_batch(device: &Device) -> Result<(), String> {
    let items = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        b.pending_sets = 0;
        b.pending_pages = 0;
        std::mem::take(&mut b.items)
    });
    if items.is_empty() {
        return Ok(());
    }
    let tl_handle = items[0].timeline.handle();
    let combiner = Arc::clone(&items[0].combiner);
    let cbs: SmallVec<[vk::CommandBuffer; MAX_BATCH_CBS]> = items.iter().map(|i| i.cb).collect();
    let submitter = QueueSubmitter {
        device,
        timeline: tl_handle,
    };
    match combiner.submit_many(&submitter, cbs) {
        Ok(value) => {
            release_pending(items, Some(value));
            Ok(())
        }
        Err(e) => {
            release_pending(items, None);
            Err(e)
        }
    }
}

fn release_item(ctx_slot: &mut Option<ThreadCtx>, item: PendingCb, submitted_value: Option<u64>) {
    if let Some(value) = submitted_value {
        crate::target_layout::set(
            item.image_handle,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        page::seal_slot(item.page_slot, value);
        if let Some(ctx) = ctx_slot.as_mut().filter(|x| x.device_raw == item.device_raw) {
            ctx.gens.stamp(item.idx, item.n_sets, value);
            ctx.used.push(Used {
                value,
                cb: item.cb,
                views: item.views,
                _keep_alive: item.keep_alive,
            });
        }
    } else {
        page::seal_slot(item.page_slot, 0);
        if let Some(ctx) = ctx_slot.as_mut().filter(|x| x.device_raw == item.device_raw) {
            ctx.gens.abort(item.idx, item.n_sets);
            ctx.free_cbs.push(item.cb);
            let mut views = item.views;
            views.clear();
            if ctx.spare_views.len() < MAX_SPARE_VIEWS {
                ctx.spare_views.push(views);
            }
        }
    }
}

fn release_one(item: PendingCb, submitted_value: Option<u64>) {
    CTX.with(|c| release_item(&mut c.borrow_mut(), item, submitted_value));
}

fn release_pending(items: Vec<PendingCb>, submitted_value: Option<u64>) {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        for item in items {
            release_item(&mut c, item, submitted_value);
        }
    });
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
            spare_views: Vec::new(),
            used: Vec::new(),
            progress: sets::BatchProgress::default(),
            gens: Gens::new(SETS_PER_POOL, MAX_POOLS),
            sets: Vec::new(),
        })
    }

    /// Frees what the GPU is done with.
    fn reclaim(&mut self, done: u64) {
        let mut i = 0;
        while i < self.used.len() {
            if self.used[i].value <= done {
                let mut u = self.used.swap_remove(i);
                self.free_cbs.push(u.cb);
                u.views.clear();
                if self.spare_views.len() < MAX_SPARE_VIEWS {
                    self.spare_views.push(u.views);
                }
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
    fn reserve_sets_with(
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
                    return Err("P5(b) detile batch: too many mips for one descriptor pool".to_owned());
                }
            }
            done = timeline.value().unwrap_or(0);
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
    let n = dispatches.len() as u32;
    let need_flush = BATCH.with(|b| {
        let b = b.borrow();
        b.depth > 0
            && !b.items.is_empty()
            && (b.items.len() >= MAX_BATCH_CBS
                || b.pending_sets + n > MAX_BATCH_SETS
                || b.items[0].device_raw != st.device_raw
                || (!page_bdas.is_empty() && b.pending_pages >= 8))
    });
    if need_flush {
        flush_batch(device)?;
    }
    let page_slot = page::take_slot(device, &st.timeline, page_bdas)?;
    let recorded = CTX.with(|c| {
        let mut c = c.borrow_mut();
        if c.as_ref().is_none_or(|x| x.device_raw != st.device_raw) {
            *c = Some(ThreadCtx::new(device, &st)?);
        }
        let ctx = c.as_mut().ok_or("detile batch: no thread context")?;
        record_one(
            ctx,
            device,
            &st,
            pipe,
            image,
            view_format,
            dispatches,
            page_slot.map(|(_, b)| b),
            in_place,
        )
    });
    let (idx, cb, views) = match recorded {
        Ok(r) => r,
        Err(e) => {
            page::seal_slot(page_slot, 0);
            return Err(e);
        }
    };
    let has_page = page_slot.is_some();
    let pending = PendingCb {
        device_raw: st.device_raw,
        timeline: Arc::clone(&st.timeline),
        combiner: Arc::clone(&st.combiner),
        cb,
        idx,
        n_sets: n,
        views,
        keep_alive,
        page_slot,
        image_handle: image.handle(),
    };
    let Some(pending) = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.depth > 0 {
            b.pending_sets += n;
            if has_page {
                b.pending_pages += 1;
            }
            b.items.push(pending);
            None
        } else {
            Some(pending)
        }
    }) else {
        return Ok(());
    };
    let submitter = QueueSubmitter {
        device,
        timeline: st.timeline.handle(),
    };
    match st.combiner.submit(&submitter, cb) {
        Ok(value) => {
            release_one(pending, Some(value));
            Ok(())
        }
        Err(e) => {
            release_one(pending, None);
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_one(
    ctx: &mut ThreadCtx,
    device: &Device,
    st: &DetileStatic,
    pipe: vk::Pipeline,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    in_place: bool,
) -> Result<(usize, vk::CommandBuffer, Vec<ImageView>), String> {
    if GRAVE_COUNT.load(Relaxed) != 0 {
        let reaped = {
            let mut g = GRAVE.lock();
            g.reap_if(|v, o| o.timeline.value().unwrap_or(0) >= v)
        };
        if !reaped.is_empty() {
            GRAVE_COUNT.fetch_sub(reaped.len(), Relaxed);
        }
        drop(reaped);
    }
    // Only the first texture of a local batch needs to poll and reclaim.
    // Pool exhaustion still waits and refreshes the timeline independently.
    let first = BATCH.with(|b| b.borrow().items.is_empty());
    let done = ctx.progress.sample(first, || st.timeline.value().unwrap_or(0));
    if first {
        ctx.reclaim(done);
    }
    let n = dispatches.len() as u32;
    let idx = ctx.reserve_sets_with(n, done, &st.timeline)?;
    let cb = match ctx.acquire_cb() {
        Ok(cb) => cb,
        Err(e) => {
            ctx.gens.abort(idx, n);
            return Err(e);
        }
    };
    let (dev, pool, set_layout) = (&ctx.dev, ctx.gens.pool(idx), st.set_layout);
    let mut alloc_sets = |count: usize, out: &mut SmallVec<[vk::DescriptorSet; 16]>| {
        ctx.sets[idx].take(count, out, |n, fresh| {
            record::alloc_sets_from_pool(dev, pool, set_layout, n, fresh, "detile batch")
        })
    };
    let rctx = Ctx {
        dev,
        pipe_layout: st.pipe_layout,
        pipe,
        in_place,
    };
    let mut views = ctx.spare_views.pop().unwrap_or_default();
    views.clear();
    views.reserve(dispatches.len());
    let rec = record::record(
        &rctx,
        device,
        cb,
        image,
        view_format,
        dispatches,
        page_table_bda,
        &mut alloc_sets,
        &mut views,
        None,
    );
    if let Err(e) = rec {
        ctx.gens.abort(idx, n);
        ctx.free_cbs.push(cb);
        views.clear();
        if ctx.spare_views.len() < MAX_SPARE_VIEWS {
            ctx.spare_views.push(views);
        }
        return Err(e);
    }
    Ok((idx, cb, views))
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
