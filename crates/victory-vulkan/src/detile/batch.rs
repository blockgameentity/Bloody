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

mod ctx;
mod sets;

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;
use smallvec::SmallVec;

use super::combine::Submitter;
use super::fast;
use super::page;
use super::scratch;
use ctx::{ThreadCtx, Used};
use super::record::{self, Ctx, Dispatch, Job};
use super::{DetileDispatch, DetileShaders, DetileStatic, get_static};
use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::submit2::{self, Sem};

/// Sets per descriptor pool.
const SETS_PER_POOL: u32 = 2048;
const MAX_BATCH_JOBS: usize = 16;
const MAX_BATCH_SETS: u32 = 1024;

pub(super) fn parse_max_batch_jobs(val: Option<&str>) -> usize {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(MAX_BATCH_JOBS, |n| n.clamp(1, 128))
}

#[cold]
fn init_max_batch_jobs(slot: &AtomicU64) -> usize {
    let n = parse_max_batch_jobs(std::env::var("VICTORY_DETILE_BATCH_MAX").ok().as_deref());
    slot.store(n as u64, Relaxed);
    n
}

#[inline]
fn max_batch_jobs() -> usize {
    static MAX: AtomicU64 = AtomicU64::new(0);
    match MAX.load(Relaxed) {
        0 => init_max_batch_jobs(&MAX),
        n => n as usize,
    }
}

/// Recording and submitting one thread's batch (`dur.detile_flush.*`). It is outside the
/// `detile_run` timer when a batch ends on its own, so read the two together.
static FLUSH: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("detile_flush");
/// Parts of it: sending the sparse binds still queued, and the queue's lock with `vkQueueSubmit2`; the rest is
/// recording and waiting for another thread's combined submission.
static FLUSH_SPARSE: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("detile_flush_sparse");
static FLUSH_SUBMIT: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("detile_flush_submit");

/// `VICTORY_DETILE_MERGE=0` records a barrier pair per texture instead of one pair for a batch.
fn merge_barriers() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = enabled_with(std::env::var("VICTORY_DETILE_MERGE").ok().as_deref());
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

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

static WAITED_US: AtomicU64 = AtomicU64::new(0);
static TOTAL_BATCHES: AtomicU64 = AtomicU64::new(0);
static TOTAL_TEXTURES: AtomicU64 = AtomicU64::new(0);

/// One thread's recorded batch.
pub(super) struct Recorded {
    cb: vk::CommandBuffer,
    /// One of its jobs writes an image that already holds texels.
    rewrites: bool,
}

struct QueueSubmitter<'a> {
    device: &'a Device,
    timeline: vk::Semaphore,
}

impl Submitter<Recorded> for QueueSubmitter<'_> {
    fn submit(&self, items: &[Recorded], value: u64) -> Result<(), String> {
        let sparse = {
            let _timed = FLUSH_SPARSE.time();
            crate::sparse_window::flush_for_submit(self.device)
        };
        let buffers: SmallVec<[vk::CommandBuffer; 32]> = items.iter().map(|r| r.cb).collect();
        let rewrites = items.iter().any(|r| r.rewrites);
        let _timed = FLUSH_SUBMIT.time();
        submit2::submit_detiles(self.device, &buffers, sparse, Sem::timeline(self.timeline, value), rewrites)?;
        TOTAL_BATCHES.fetch_add(1, Relaxed);
        Ok(())
    }
}

/// What a queued texture's job writes through, held until its batch is submitted.
enum Held {
    /// `(pool, sets)` of its storage views.
    Sets(usize, u32),
    /// Its range of the scratch buffer.
    Scratch(Box<scratch::Buffered>),
}

/// What a queued texture holds until its batch is submitted.
struct PendingItem {
    held: Held,
    keep_alive: Option<Box<dyn Send>>,
    page_slot: Option<(u64, u64)>,
}

/// The textures queued for one command buffer.
#[derive(Default)]
struct Work {
    items: Vec<PendingItem>,
    jobs: Vec<Job>,
    dispatches: Vec<Dispatch>,
    copies: Vec<vk::BufferImageCopy>,
    views: Vec<ImageView>,
    /// The device the jobs were prepared on (set with the first one).
    st: Option<Arc<DetileStatic>>,
}

#[derive(Default)]
struct BatchBuf {
    depth: u32,
    pending_sets: u32,
    pending_pages: u32,
    pending_bytes: u64,
    oldest_at: Option<std::time::Instant>,
    work: Work,
}

thread_local! {
    static CTX: RefCell<Option<ThreadCtx>> = const { RefCell::new(None) };
    static BATCH: RefCell<BatchBuf> = RefCell::new(BatchBuf::default());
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
        b.depth == 0 && !b.work.items.is_empty()
    });
    if should_flush {
        flush_batch(device)
    } else {
        Ok(())
    }
}

pub fn abort_batch() {
    let work = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        b.depth = b.depth.saturating_sub(1);
        (b.depth == 0).then(|| take_work(&mut b))
    });
    if let Some(work) = work {
        release(work, None, None);
    }
}

fn take_work(b: &mut BatchBuf) -> Work {
    b.pending_sets = 0;
    b.pending_pages = 0;
    b.pending_bytes = 0;
    b.oldest_at = None;
    std::mem::take(&mut b.work)
}

/// Records every queued texture into one command buffer and submits it. On an error no
/// queued texture was made and their resources are released.
pub fn flush_batch(device: &Device) -> Result<(), String> {
    let work = BATCH.with(|b| take_work(&mut b.borrow_mut()));
    let Some(st) = work.st.clone().filter(|_| !work.items.is_empty()) else {
        return Ok(());
    };
    let _timed = FLUSH.time();
    let textures = work.items.len() as u64;
    let fast_on = fast::enabled();
    let prep_began = fast_on.then(std::time::Instant::now);
    let recorded = CTX.with(|c| {
        let mut c = c.borrow_mut();
        let ctx = c
            .as_mut()
            .filter(|x| x.device_raw == st.device_raw)
            .ok_or("detile batch: no thread context")?;
        let cb = ctx.acquire_cb()?;
        match record::record_jobs(
            &ctx.dev,
            cb,
            &work.jobs,
            &work.dispatches,
            &work.copies,
            merge_barriers(),
        ) {
            Ok(()) => Ok(cb),
            Err(e) => {
                ctx.free_cbs.push(cb);
                Err(e)
            }
        }
    });
    if let Some(t) = prep_began {
        fast::record_prep_unlocked_us(t.elapsed().as_micros() as u64);
    }
    let cb = match recorded {
        Ok(cb) => cb,
        Err(e) => {
            release(work, None, None);
            return Err(e);
        }
    };
    let submitter = QueueSubmitter {
        device,
        timeline: st.timeline.handle(),
    };
    match st.combiner.submit(&submitter, Recorded { cb, rewrites: work.jobs.iter().any(|j| j.in_place) }) {
        Ok(value) => {
            release(work, Some(cb), Some(value));
            let n = TOTAL_TEXTURES.fetch_add(textures, Relaxed) + textures;
            let batches = TOTAL_BATCHES.load(Relaxed);
            if batches == 1 || batches.is_power_of_two() {
                tracing::info!(
                    batches,
                    textures = n,
                    this_batch = textures,
                    value,
                    "P5(b) detile batch: textures per vkQueueSubmit2"
                );
            }
            Ok(())
        }
        Err(e) => {
            release(work, Some(cb), None);
            Err(e)
        }
    }
}

/// Settles a batch: `value` is the timeline value its submission signals (`None` = it never
/// reached the queue, so `cb` and every set are free again). The emptied vectors go back to
/// the thread's batch to keep their capacity.
fn release(mut work: Work, cb: Option<vk::CommandBuffer>, value: Option<u64>) {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        let device_raw = work.st.as_ref().map(|st| st.device_raw);
        let mut ctx = c.as_mut().filter(|x| Some(x.device_raw) == device_raw);
        if value.is_some() {
            for job in &work.jobs {
                let writer = if job.buffered() {
                    crate::target_layout::TargetWriter::COMPUTE
                        .union(crate::target_layout::TargetWriter::TRANSFER)
                } else {
                    crate::target_layout::TargetWriter::COMPUTE
                };
                crate::command::barrier_tight::set_image_writer(
                    job.image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    writer,
                );
            }
        }
        let mut keep_alive = Vec::new();
        for item in work.items.drain(..) {
            page::seal_slot(item.page_slot, value.unwrap_or(0));
            match item.held {
                Held::Sets(idx, n) => {
                    if let Some(ctx) = ctx.as_deref_mut() {
                        match value {
                            Some(v) => ctx.gens.stamp(idx, n, v),
                            None => ctx.gens.abort(idx, n),
                        }
                    }
                }
                // Dropped unsealed, the range is free again.
                Held::Scratch(b) => {
                    if let Some(v) = value {
                        b.submitted(v);
                    }
                }
            }
            if value.is_some() {
                keep_alive.extend(item.keep_alive);
            }
        }
        let views = std::mem::take(&mut work.views);
        if let Some(ctx) = ctx {
            match (value, cb) {
                (Some(value), Some(cb)) => ctx.used.push(Used {
                    value,
                    cb,
                    views,
                    _keep_alive: keep_alive,
                }),
                _ => {
                    ctx.free_cbs.extend(cb);
                    ctx.spare(views);
                }
            }
        }
    });
    work.jobs.clear();
    work.dispatches.clear();
    work.copies.clear();
    work.st = None;
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.work.items.is_empty() {
            b.work = work;
        }
    });
}

/// Submits a buffer-only detile command buffer via the shared combiner/timeline.
pub(super) fn submit_external(
    device: &Device,
    st: &DetileStatic,
    cb: vk::CommandBuffer,
    rewrites: bool,
) -> Result<u64, String> {
    st.combiner.submit(&QueueSubmitter { device, timeline: st.timeline.handle() }, Recorded { cb, rewrites })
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
    let n = dispatches.len() as u32;
    let fast_on = fast::enabled();
    let est_bytes = if fast_on { fast::estimate_dispatch_bytes(dispatches) } else { 0 };
    // Jobs of one command buffer are not ordered against each other: an image already queued
    // goes out first.
    let (need_flush, capped) = BATCH.with(|b| {
        let b = b.borrow();
        let Some(queued) = b.work.st.as_ref().filter(|_| b.depth > 0) else {
            return (false, false);
        };
        let early = fast_on
            && fast::should_flush_early(
                b.work.items.len(),
                b.pending_bytes,
                est_bytes,
                b.oldest_at,
                std::time::Instant::now(),
            );
        let flush = early
            || b.work.items.len() >= max_batch_jobs()
            || b.pending_sets + n > MAX_BATCH_SETS
            || queued.device_raw != st.device_raw
            || (!page_bdas.is_empty() && b.pending_pages >= 8)
            || b.work.jobs.iter().any(|j| j.image == image.handle());
        (flush, early)
    });
    if need_flush {
        if capped {
            fast::record_flush_capped();
        }
        flush_batch(device)?;
    }
    let page_slot = page::take_slot(device, &st.timeline, page_bdas)?;
    let prep_began = fast_on.then(std::time::Instant::now);
    let prepared = CTX.with(|c| {
        let mut c = c.borrow_mut();
        if c.as_ref().is_none_or(|x| x.device_raw != st.device_raw) {
            *c = Some(ThreadCtx::new(device, &st)?);
        }
        let ctx = c.as_mut().ok_or("detile batch: no thread context")?;
        // Taken out of the thread's batch so no borrow of it is held while reclaiming drops
        // keep-alives.
        let mut work = BATCH.with(|b| std::mem::take(&mut b.borrow_mut().work));
        let added = prepare_one(
            ctx,
            &mut work,
            device,
            &st,
            image,
            view_format,
            dispatches,
            page_slot.map(|(_, bda)| bda),
            in_place,
        )
        .map(|held| {
            work.st = Some(Arc::clone(&st));
            work.items.push(PendingItem {
                held,
                keep_alive,
                page_slot,
            });
        });
        BATCH.with(|b| {
            let mut b = b.borrow_mut();
            b.work = work;
            added?;
            if b.oldest_at.is_none() {
                b.oldest_at = Some(std::time::Instant::now());
            }
            b.pending_sets += n;
            b.pending_pages += u32::from(page_slot.is_some());
            b.pending_bytes = b.pending_bytes.saturating_add(est_bytes);
            Ok::<_, String>(b.depth == 0)
        })
    });
    if let Some(t) = prep_began {
        fast::record_prep_unlocked_us(t.elapsed().as_micros() as u64);
    }
    match prepared {
        Ok(true) => flush_batch(device),
        Ok(false) => Ok(()),
        Err(e) => {
            page::seal_slot(page_slot, 0);
            Err(e)
        }
    }
}

/// Prepares one texture's job onto `work`: through the scratch buffer, else
/// through descriptor sets reserved for storage views. Returns what it holds.
#[allow(clippy::too_many_arguments)]
fn prepare_one(
    ctx: &mut ThreadCtx,
    work: &mut Work,
    device: &Device,
    st: &DetileStatic,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    in_place: bool,
) -> Result<Held, String> {
    ctx::reap_grave();
    // Only the first texture of a local batch needs to poll and reclaim.
    // Pool exhaustion still waits and refreshes the timeline independently.
    let first = work.items.is_empty();
    let done = ctx.progress.sample(first, || st.timeline.value().unwrap_or(0));
    if first {
        ctx.reclaim(done);
        if let Some(views) = ctx.spare_views.pop_if(|_| work.views.capacity() == 0) {
            work.views = views;
        }
    }
    let now = || st.timeline.value().unwrap_or(0);
    if let Some(b) = scratch::try_buffered(device, st, image, view_format, dispatches, now) {
        let rctx = Ctx {
            dev: &ctx.dev,
            pipe: b.pipe,
            layout: b.layout,
            in_place,
        };
        work.jobs.push(record::prepare_buffered(
            &rctx,
            image,
            dispatches,
            page_table_bda,
            &b.regions,
            &b.scratch,
            &mut work.dispatches,
            &mut work.copies,
        ));
        return Ok(Held::Scratch(Box::new(b)));
    }
    let pipe = st.pipe_for(view_format)?;
    let n = dispatches.len() as u32;
    let idx = ctx.reserve_sets_with(n, done, &st.timeline)?;
    let (dev, pool, set_layout) = (&ctx.dev, ctx.gens.pool(idx), st.set_layout);
    let sets = &mut ctx.sets[idx];
    let mut alloc_sets = |count: usize, out: &mut SmallVec<[vk::DescriptorSet; 16]>| {
        sets.take(count, out, |n, fresh| {
            record::alloc_sets_from_pool(dev, pool, set_layout, n, fresh, "detile batch")
        })
    };
    let rctx = Ctx {
        dev,
        pipe,
        layout: st.pipe_layout,
        in_place,
    };
    let base_views = work.views.len();
    match record::prepare(
        &rctx,
        device,
        image,
        view_format,
        dispatches,
        page_table_bda,
        &mut alloc_sets,
        &mut work.views,
        None,
        &mut work.dispatches,
    ) {
        Ok(job) => {
            work.jobs.push(job);
            Ok(Held::Sets(idx, n))
        }
        Err(e) => {
            ctx.gens.abort(idx, n);
            work.views.truncate(base_views);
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
    use super::{MAX_BATCH_JOBS, enabled_with, parse_max_batch_jobs};

    #[test]
    fn batched_detile_defaults_on_and_respects_zero_rollback() {
        assert!(enabled_with(None));
        assert!(enabled_with(Some("")));
        assert!(enabled_with(Some("1")));
        assert!(!enabled_with(Some("0")));
    }

    #[test]
    fn max_batch_jobs_defaults_and_clamps() {
        assert_eq!(parse_max_batch_jobs(None), MAX_BATCH_JOBS);
        assert_eq!(parse_max_batch_jobs(Some("")), MAX_BATCH_JOBS);
        assert_eq!(parse_max_batch_jobs(Some("bad")), MAX_BATCH_JOBS);
        assert_eq!(parse_max_batch_jobs(Some("0")), 1);
        assert_eq!(parse_max_batch_jobs(Some(" 64 ")), 64);
        assert_eq!(parse_max_batch_jobs(Some("512")), 128);
    }
}
