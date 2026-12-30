//! Buffer-only GPU texture detile runner ([`run_detile_buffered`]).
//!
//! Writes linear rows into the device-local scratch `VkBuffer` via compute
//! push constants only, emits a range-scoped `VkBufferMemoryBarrier2`, and
//! copies into any `TRANSFER_DST` `VkImage` (1D, 2D, arrays, cubemaps, 3D,
//! BCn, sRGB, non-`STORAGE`, `!block_view_compatible`) with zero storage views,
//! zero descriptor sets, and zero `STORAGE_BIT` / `MUTABLE_FORMAT` requirements.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;

use super::gens::Graveyard;
use super::scratch::{self, BufferedResult};
use super::{DetileDispatch, DetileShaders, DetileStatic, batch, get_static, page, record};
use crate::device::Device;
use crate::image::Image;
use crate::sync::Timeline;

const MAX_FULL_RETRIES: usize = 8;

static GRAVE: Mutex<Graveyard<Orphan>> = Mutex::new(Graveyard::new());
static GRAVE_COUNT: AtomicUsize = AtomicUsize::new(0);

struct UsedBuf {
    value: u64,
    cb: vk::CommandBuffer,
    _keep_alive: Option<Box<dyn Send>>,
}

struct Orphan {
    dev: crate::device::DeviceTable,
    timeline: Arc<Timeline>,
    cmd_pool: vk::CommandPool,
    _used: Vec<UsedBuf>,
}

impl Drop for Orphan {
    fn drop(&mut self) {
        // SAFETY: graveyard drops an orphan only after the timeline passed its last value.
        unsafe { self.dev.destroy_command_pool(self.cmd_pool, None) };
    }
}

struct ThreadBufCtx {
    device_raw: u64,
    dev: crate::device::DeviceTable,
    timeline: Arc<Timeline>,
    cmd_pool: vk::CommandPool,
    free_cbs: Vec<vk::CommandBuffer>,
    used: Vec<UsedBuf>,
}

impl Drop for ThreadBufCtx {
    fn drop(&mut self) {
        let value = self.used.iter().map(|u| u.value).max().unwrap_or(0);
        let orphan = Orphan {
            dev: crate::device::DeviceTable::of(&self.dev),
            timeline: Arc::clone(&self.timeline),
            cmd_pool: self.cmd_pool,
            _used: std::mem::take(&mut self.used),
        };
        GRAVE.lock().bury(value, orphan);
        GRAVE_COUNT.fetch_add(1, Relaxed);
    }
}

impl ThreadBufCtx {
    fn new(device: &Device, st: &DetileStatic) -> Result<Self, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: valid create info on a live device.
        let cmd_pool = unsafe { st.device.create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool (detile buffered): {e}"))?;
        Ok(Self {
            device_raw: st.device_raw,
            dev: crate::device::DeviceTable::of(&st.device),
            timeline: Arc::clone(&st.timeline),
            cmd_pool,
            free_cbs: Vec::new(),
            used: Vec::new(),
        })
    }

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
            // SAFETY: `cb` is idle and owned exclusively by this thread.
            unsafe {
                self.dev
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            }
            .map_err(|e| format!("vkResetCommandBuffer (detile buffered): {e}"))?;
            return Ok(cb);
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: pool is owned exclusively by this thread.
        unsafe { self.dev.allocate_command_buffers(&info) }
            .map(|v| v[0])
            .map_err(|e| format!("vkAllocateCommandBuffers (detile buffered): {e}"))
    }
}

thread_local! {
    static BUF_CTX: RefCell<Option<ThreadBufCtx>> = const { RefCell::new(None) };
}

fn reap_grave() {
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

fn reserve_with_retry(
    device: &Device,
    st: &DetileStatic,
    image: &Image,
    elem_bytes: u32,
    is_block: bool,
    dispatches: &[DetileDispatch],
) -> Result<scratch::Buffered, String> {
    let mut flushed_local = false;
    for _ in 0..=MAX_FULL_RETRIES {
        match scratch::try_buffered_forced(
            device,
            st,
            image,
            elem_bytes,
            is_block,
            dispatches,
            || st.timeline.value().unwrap_or(0),
        ) {
            BufferedResult::Ready(b) => return Ok(*b),
            BufferedResult::TooBig => {
                return Err("detile scratch ring smaller than texture".to_owned());
            }
            BufferedResult::Refused(why) => return Err(why),
            BufferedResult::Full => {
                // Flush this thread's queued batch once so its unsubmitted scratch
                // segments cannot self-deadlock a wait on the ring tail.
                if !flushed_local && batch::in_batch() {
                    flushed_local = true;
                    let _ = batch::flush_batch(device);
                    continue;
                }
                let Some(wait_val) = scratch::oldest_sealed() else {
                    return Err("detile scratch ring full with unsubmitted head".to_owned());
                };
                st.timeline.wait(wait_val)?;
            }
        }
    }
    Err("detile scratch ring remained full after retries".to_owned())
}

/// Detiles `image` purely through the device-local scratch `VkBuffer`, emitting
/// a range-scoped `VkBufferMemoryBarrier2` followed by `vkCmdCopyBufferToImage`.
///
/// Works for any single-sample `COLOR`-aspect `TRANSFER_DST` image (1D, 2D,
/// arrays, cubemaps, 3D, BCn, sRGB) with zero `STORAGE` or
/// `BLOCK_TEXEL_VIEW_COMPATIBLE` requirements. Returns the linear byte count
/// queued for copy on success.
#[allow(clippy::too_many_arguments)]
pub fn run_detile_buffered(
    device: &Device,
    image: &Image,
    elem_bytes: u32,
    is_block: bool,
    shaders: DetileShaders<'_>,
    dispatches: &[DetileDispatch],
    page_bdas: &[u64],
    keep_alive: Option<Box<dyn Send>>,
    in_place: bool,
) -> Result<u64, String> {
    if dispatches.is_empty() {
        return Ok(0);
    }
    let st = get_static(device, shaders)?;
    let buffered = reserve_with_retry(device, &st, image, elem_bytes, is_block, dispatches)?;
    let total_bytes = buffered.total_bytes();
    let page_slot = page::take_slot(device, &st.timeline, page_bdas)?;
    let page_table = page_slot.map(|(_, bda)| bda);

    reap_grave();
    let cb = BUF_CTX.with(|c| {
        let mut c = c.borrow_mut();
        if c.as_ref().is_none_or(|x| x.device_raw != st.device_raw) {
            *c = Some(ThreadBufCtx::new(device, &st)?);
        }
        let ctx = c.as_mut().ok_or("detile buffered: no thread context")?;
        let done = st.timeline.value().unwrap_or(0);
        ctx.reclaim(done);
        let cb = ctx.acquire_cb()?;
        let rctx = record::Ctx {
            dev: &ctx.dev,
            pipe: buffered.pipe,
            layout: buffered.layout,
            in_place,
        };
        let mut rec_dispatches = Vec::with_capacity(dispatches.len());
        let mut copies = Vec::with_capacity(dispatches.len());
        let job = record::prepare_buffered(
            &rctx,
            image,
            dispatches,
            page_table,
            &buffered.regions,
            &buffered.scratch,
            &mut rec_dispatches,
            &mut copies,
        );
        if let Err(e) = record::record_buffer_job(
            &ctx.dev,
            cb,
            &job,
            &rec_dispatches,
            &copies,
            buffered.scratch.offset,
            total_bytes,
        ) {
            ctx.free_cbs.push(cb);
            return Err(e);
        }
        Ok(cb)
    });
    let cb = match cb {
        Ok(cb) => cb,
        Err(e) => {
            page::seal_slot(page_slot, 0);
            return Err(e);
        }
    };

    match batch::submit_external(device, &st, cb, in_place) {
        Ok(value) => {
            crate::command::barrier_tight::set_image_writer(
                image.handle(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                crate::target_layout::TargetWriter::COMPUTE
                    .union(crate::target_layout::TargetWriter::TRANSFER),
            );
            page::seal_slot(page_slot, value);
            buffered.submitted(value);
            BUF_CTX.with(|c| {
                if let Some(ctx) = c.borrow_mut().as_mut() {
                    ctx.used.push(UsedBuf {
                        value,
                        cb,
                        _keep_alive: keep_alive,
                    });
                }
            });
            Ok(total_bytes)
        }
        Err(e) => {
            page::seal_slot(page_slot, 0);
            BUF_CTX.with(|c| {
                if let Some(ctx) = c.borrow_mut().as_mut() {
                    ctx.free_cbs.push(cb);
                }
            });
            Err(e)
        }
    }
}
