//! Texture uploads through a staging ring: the way bytes reach an image
//! without `VK_EXT_host_image_copy`.
//!
//! **Why.** A `HOST_TRANSFER` image may only live in memory type 4 on this
//! driver (`DEVICE_LOCAL | HOST_VISIBLE`, the ReBAR type) and NVIDIA charges
//! that to BAR1 at twice its size; ~26k title textures ran BAR1 out and took
//! the card down (`AGENTS.md`). An image without that usage lives in plain
//! VRAM (1x, and no BAR1 at all once its memory is a block), and the bytes
//! reach it by `vkCmdCopyBufferToImage` from host RAM staged here.
//!
//! **How.** One ring of host-visible, coherent system RAM ([`memory::pick`]:
//! never the BAR type while anything else exists), mapped for life. A caller
//! gets a range ([`ring::Ring`]), the CPU writes the rows into it
//! ([`plan::copy_rows`]: the same bytes host copy wrote), and a small command
//! buffer on **the title's own queue** copies them into the image between two
//! barriers. The submission signals this module's own timeline; the range is
//! reused once the timeline reaches it. Nothing waits for the GPU.
//!
//! **Order.** The copy is submitted before the function returns, on the one
//! queue, and its closing barrier makes the image visible to every command
//! that follows in submission order (`dst = ALL_COMMANDS`). So any title
//! submission made after the image can be named (it is published only after
//! this returns) samples the finished image: queue order is the GPU-side
//! wait, there is no CPU wait and no semaphore the title's submission would
//! have to carry. A *refresh* of an image that earlier submissions are still
//! reading waits for them on the GPU (the first barrier's source is
//! `ALL_COMMANDS`), which host copy could not: it tore.
//!
//! **Where a thread can wait.** `queue_access` for the length of one
//! `vkQueueSubmit`; this module's two mutexes for a few instructions. A full
//! ring is not waited on by a guest thread: the copy takes a one-off host
//! buffer instead (freed when the GPU is past it, capped; past the cap the
//! upload is refused and the caller tries again at the next bind). Only a
//! thread that called [`allow_waiting`] (the `tex-make-N` workers) waits for
//! the ring, up to [`RING_WAIT`].
//!
//! `VICTORY_HOST_IMAGE_COPY=1` keeps host copy for images (see
//! [`crate::image`]); this is the default and the only path on a device
//! without the extension.

mod commands;
mod levels;
mod submit;
pub mod memory;
pub mod plan;
pub mod ring;

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::Mutex;

use crate::device::Device;
use crate::image::Image;
use crate::sync::Timeline;
use memory::HostBuffer;
use plan::{Limits, Plan, Rect};
use ring::Ring;

/// How long a thread that may wait waits for ring room before it takes a
/// one-off buffer instead.
pub const RING_WAIT: Duration = Duration::from_millis(20);

/// A copy whose staging range is more than this fraction of the ring
/// (1/4) does not take ring room: it would starve everything else.
const BIG_FRACTION: u64 = 4;

thread_local! {
    static MAY_WAIT: Cell<bool> = const { Cell::new(false) };
}

/// The calling thread may wait (up to [`RING_WAIT`]) for ring room. A thread
/// that renders or records for the title must not call this.
pub fn allow_waiting() {
    MAY_WAIT.with(|w| w.set(true));
}

static UPLOADS: AtomicU64 = AtomicU64::new(0);
static REFRESHES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static OVERFLOWS: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_BYTES: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static RING_HIGH: AtomicU64 = AtomicU64::new(0);
static RING_BYTES: AtomicU64 = AtomicU64::new(0);

/// Counters for `report.json` (the stats file).
pub fn fields() -> Vec<(&'static str, u64)> {
    vec![
        ("staged_uploads", UPLOADS.load(Relaxed)),
        ("staged_refreshes", REFRESHES.load(Relaxed)),
        ("staged_bytes", BYTES.load(Relaxed)),
        ("staged_ring_bytes", RING_BYTES.load(Relaxed)),
        ("staged_ring_high_bytes", RING_HIGH.load(Relaxed)),
        ("staged_ring_waits", WAITS.load(Relaxed)),
        ("staged_overflows", OVERFLOWS.load(Relaxed)),
        ("staged_overflow_bytes", OVERFLOW_BYTES.load(Relaxed)),
        ("staged_refused", REFUSED.load(Relaxed)),
    ]
}

/// `VICTORY_HOST_IMAGE_COPY=1`: images are made with `HOST_TRANSFER` and
/// uploaded by `vkCopyMemoryToImage` (BAR1 at twice their size).
pub fn host_copy_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HOST_IMAGE_COPY").as_deref() == Ok("1"))
}

impl Device {
    /// The staging ring texture uploads go through, made on first use; the
    /// error of a failed first use is kept and returned again.
    pub fn uploads(&self) -> Result<&Uploads, String> {
        self.uploads
            .get_or_init(|| Uploads::new(self))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Whether images are made with `HOST_TRANSFER` (host image copy):
    /// `VICTORY_HOST_IMAGE_COPY=1` on a device that has the feature. Off by
    /// default: such an image lives in the BAR1-charged memory type, twice
    /// its size.
    pub fn host_copy_images(&self) -> bool {
        self.extensions.host_image_copy && host_copy_requested()
    }
}

fn env_mib(name: &str, default: u64, min: u64, max: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
        .clamp(min, max)
}

/// A one-off staging buffer for a copy that found no room in the ring.
struct Overflow {
    id: u64,
    buffer: Arc<HostBuffer>,
    /// Timeline value that frees it, `None` until the copy is submitted.
    value: Option<u64>,
}

struct State {
    ring: Ring,
    overflow: Vec<Overflow>,
    overflow_bytes: u64,
    next_overflow: u64,
}

/// Command buffers and the value counter, held across record + submit so
/// values reach the queue in order.
struct Submit {
    pool: vk::CommandPool,
    /// `(timeline value, buffer)`: reusable once the timeline reached it.
    free: Vec<(u64, vk::CommandBuffer)>,
    transfer_pool: Option<vk::CommandPool>,
    free_transfer: Vec<(u64, vk::CommandBuffer)>,
    /// Highest timeline value submitted on `device.queue()`, awaited before
    /// the next async transfer submission so signals stay strictly monotonic.
    last_graphics_value: u64,
    /// Highest timeline value submitted on `device.transfer_queue()`, awaited
    /// before the next graphics-queue staging submission even if a prior
    /// graphics frame already marked `TransferSync` waited.
    last_transfer_value: u64,
    /// Last timeline value observed complete, to avoid redundant driver queries.
    last_seen_done: u64,
    next: u64,
}

/// Where a copy's bytes are.
enum Home {
    Ring { id: u64 },
    Overflow { id: u64 },
}

struct Staged {
    buffer: Arc<HostBuffer>,
    offset: u64,
    home: Home,
}

/// The staging ring and everything that submits from it.
pub struct Uploads {
    device: ash::Device,
    limits: Limits,
    ring: Arc<HostBuffer>,
    overflow_max: u64,
    state: Mutex<State>,
    submit: Mutex<Submit>,
    timeline: Timeline,
}

/// What one copy does.
struct Job<'a> {
    image: &'a Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    sub: (u32, u32),
    plan: Plan,
    src: &'a [u8],
}

impl Uploads {
    /// The ring (`VICTORY_STAGING_MIB`, default 128) and the queue-side
    /// objects. Made on first use: a run that never uploads allocates nothing.
    pub fn new(device: &Device) -> Result<Uploads, String> {
        // SAFETY: the adapter belongs to the instance of this device.
        let props = unsafe {
            device
                .instance()
                .get_physical_device_properties(device.physical())
        };
        let limits = Limits {
            offset: props.limits.optimal_buffer_copy_offset_alignment,
            row_pitch: props.limits.optimal_buffer_copy_row_pitch_alignment,
        };
        let capacity = env_mib("VICTORY_STAGING_MIB", 128, 4, 4096) << 20;
        let ring = HostBuffer::new(device, capacity)?;
        let overflow_max = env_mib("VICTORY_STAGING_OVERFLOW_MIB", 512, 0, 16384) << 20;
        let timeline = Timeline::new(device)?;
        device.register_transfer_timeline(timeline.handle());
        let create_pool = |family: u32| -> Result<vk::CommandPool, String> {
            let info = vk::CommandPoolCreateInfo::default()
                .flags(
                    vk::CommandPoolCreateFlags::TRANSIENT
                        | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                )
                .queue_family_index(family);
            // SAFETY: `family` belongs to `device`.
            unsafe { device.device().create_command_pool(&info, None) }
                .map_err(|e| format!("vkCreateCommandPool (staging): {e}"))
        };
        let pool = create_pool(device.queue_family())?;
        let transfer_pool = if device.has_dedicated_transfer_family() {
            match create_pool(device.transfer_family()) {
                Ok(p) => Some(p),
                Err(e) => {
                    // SAFETY: `pool` was created just above and is unused.
                    unsafe { device.device().destroy_command_pool(pool, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        RING_BYTES.store(capacity, Relaxed);
        tracing::info!(
            capacity_mib = capacity >> 20,
            kind = ?ring.kind(),
            offset_align = limits.offset,
            row_pitch_align = limits.row_pitch,
            async_transfer = device.has_async_transfer(),
            dedicated_transfer_family = device.has_dedicated_transfer_family(),
            transfer_family = device.transfer_family(),
            "texture uploads: staging ring (vkCmdCopyBufferToImage, no HOST_TRANSFER)"
        );
        Ok(Uploads {
            device: device.device().clone(),
            limits,
            state: Mutex::new(State {
                ring: Ring::new(capacity),
                overflow: Vec::new(),
                overflow_bytes: 0,
                next_overflow: 0,
            }),
            ring: Arc::new(ring),
            overflow_max,
            submit: Mutex::new(Submit {
                pool,
                free: Vec::new(),
                transfer_pool,
                free_transfer: Vec::new(),
                last_graphics_value: 0,
                last_transfer_value: 0,
                last_seen_done: 0,
                next: 0,
            }),
            timeline,
        })
    }

    /// What the device recommends for buffer copies.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Mip 0 of `image`, from `bytes` (tight rows of blocks, the whole
    /// level), into an image whose contents are not wanted: the image ends in
    /// `SHADER_READ_ONLY_OPTIMAL`. When this returns the copy is on the queue;
    /// every later submission sees the finished image.
    pub fn upload(&self, device: &Device, image: &Image, bytes: &[u8]) -> Result<(), String> {
        self.upload_with_layout(device, image, bytes, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
    }

    /// The rows of `rect` of mip 0 of an image [`upload`](Self::upload)
    /// filled, from `mip0` (the whole level as tight rows): only those rows
    /// travel, widened to block edges. The image stays in
    /// `SHADER_READ_ONLY_OPTIMAL`; submissions already on the queue finish
    /// reading it before the rows land.
    ///
    /// # Safety
    ///
    /// `mip0` must be readable for the whole of mip 0 of `image`.
    pub unsafe fn refresh_region(
        &self,
        device: &Device,
        image: &Image,
        mip0: *const u8,
        (x, y, width, height): (u32, u32, u32, u32),
    ) -> Result<(), String> {
        let d = image.description();
        let level = plan::plan(
            d.format,
            d.width,
            d.height,
            Rect::whole(d.width, d.height),
            self.limits,
        )
        .ok_or_else(|| format!("{:?} has no known block size", d.format))?;
        let rect = Rect {
            x,
            y,
            width,
            height,
        };
        let plan = plan::plan(d.format, d.width, d.height, rect, self.limits).ok_or_else(|| {
            format!(
                "({x}, {y}) + {width}x{height} is outside {}x{}",
                d.width, d.height
            )
        })?;
        // SAFETY: the caller vouches for the whole of mip 0.
        let src =
            unsafe { std::slice::from_raw_parts(mip0, (level.src_pitch * level.rows) as usize) };
        self.copy(
            device,
            Job {
                image,
                from: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                to: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                sub: (0, 0),
                plan,
                src,
            },
        )?;
        REFRESHES.fetch_add(1, Relaxed);
        Ok(())
    }

    /// The whole of mip `mip`, layer `layer`, from `rows` (tight rows of
    /// blocks) into an image [`upload`](Self::upload) filled.
    pub fn refresh_level(
        &self,
        device: &Device,
        image: &Image,
        mip: u32,
        layer: u32,
        rows: &[u8],
    ) -> Result<(), String> {
        let d = image.description();
        if mip >= d.mips || layer >= d.array_layers() {
            return Err(format!("mip {mip} layer {layer} is outside the image"));
        }
        let (w, h, depth) = plan::level_extent_3d(d.width, d.height, d.depth, mip);
        let plan = plan::plan_3d(d.format, w, h, depth, Rect::whole(w, h), self.limits)
            .ok_or_else(|| format!("{:?} has no known byte size", d.format))?;
        let need = plan.src_pitch * plan.rows;
        if (rows.len() as u64) < need {
            return Err(format!(
                "{} bytes for a level that needs {need}",
                rows.len()
            ));
        }
        self.copy(
            device,
            Job {
                image,
                from: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                to: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                sub: (mip, layer),
                plan,
                src: rows,
            },
        )?;
        REFRESHES.fetch_add(1, Relaxed);
        Ok(())
    }

    /// Frees what the timeline has passed.
    fn retire(&self) {
        let Ok(done) = self.timeline.value() else {
            return;
        };
        let gone: Vec<Arc<HostBuffer>> = {
            let mut state = self.state.lock();
            state.ring.retire(done);
            let mut gone = Vec::new();
            let mut at = 0;
            while at < state.overflow.len() {
                let o = &state.overflow[at];
                // `strong_count == 1`: the writer that made it has let go
                // (it seals the buffer before it drops its handle, so a
                // sealed buffer can still be in the writer's hands).
                if o.value.is_some_and(|v| v <= done) && Arc::strong_count(&o.buffer) == 1 {
                    let o = state.overflow.swap_remove(at);
                    state.overflow_bytes -= o.buffer.size().min(state.overflow_bytes);
                    gone.push(o.buffer);
                } else {
                    at += 1;
                }
            }
            gone
        };
        for buffer in gone {
            if let Some(buffer) = Arc::into_inner(buffer) {
                // SAFETY: the timeline passed the copy that read it and the
                // list held the only handle.
                unsafe { buffer.destroy(&self.device) };
            }
        }
    }

    /// A range of `plan.size` bytes: from the ring, or a one-off buffer.
    fn reserve(&self, device: &Device, plan: &Plan) -> Result<Staged, String> {
        let size = plan.size;
        let big = size > self.ring.size() / BIG_FRACTION;
        if !big {
            // Fast path: allocate without a `vkGetSemaphoreCounterValue` ioctl
            // when the ring has ample headroom and no overflow buffers await free.
            let (fast_slot, need_retire) = {
                let mut state = self.state.lock();
                let need = !state.overflow.is_empty() || state.ring.used() > self.ring.size() / 2;
                let slot = if !need { state.ring.alloc(size, plan.align) } else { None };
                if slot.is_some() {
                    RING_HIGH.fetch_max(state.ring.used(), Relaxed);
                }
                (slot, need || slot.is_none())
            };
            if let Some(slot) = fast_slot {
                return Ok(Staged {
                    buffer: Arc::clone(&self.ring),
                    offset: slot.offset,
                    home: Home::Ring { id: slot.id },
                });
            }
            if need_retire {
                self.retire();
            }
            let started = Instant::now();
            let mut waited = false;
            loop {
                let (slot, oldest) = {
                    let mut state = self.state.lock();
                    let slot = state.ring.alloc(size, plan.align);
                    if slot.is_some() {
                        RING_HIGH.fetch_max(state.ring.used(), Relaxed);
                    }
                    (slot, state.ring.oldest_value())
                };
                if let Some(slot) = slot {
                    return Ok(Staged {
                        buffer: Arc::clone(&self.ring),
                        offset: slot.offset,
                        home: Home::Ring { id: slot.id },
                    });
                }
                if !MAY_WAIT.with(Cell::get) || started.elapsed() >= RING_WAIT {
                    break;
                }
                if !waited {
                    waited = true;
                    WAITS.fetch_add(1, Relaxed);
                }
                match oldest {
                    Some(v) => {
                        let _ = self.timeline.wait_up_to(v, Duration::from_millis(2));
                    }
                    None => std::thread::sleep(Duration::from_micros(200)),
                }
                self.retire();
            }
        } else {
            self.retire();
        }
        self.overflow(device, size)
    }

    /// A one-off host buffer of `size` bytes, if the cap allows.
    fn overflow(&self, device: &Device, size: u64) -> Result<Staged, String> {
        {
            let state = self.state.lock();
            if state.overflow_bytes + size > self.overflow_max {
                REFUSED.fetch_add(1, Relaxed);
                return Err(format!(
                    "staging ring full and {} MiB of one-off buffers in flight (VICTORY_STAGING_OVERFLOW_MIB)",
                    state.overflow_bytes >> 20
                ));
            }
        }
        // Allocated outside the lock (a vkAllocateMemory is milliseconds).
        let buffer = Arc::new(HostBuffer::new(device, size)?);
        let mut state = self.state.lock();
        let id = state.next_overflow;
        state.next_overflow += 1;
        state.overflow_bytes += buffer.size();
        state.overflow.push(Overflow {
            id,
            buffer: Arc::clone(&buffer),
            value: None,
        });
        OVERFLOWS.fetch_add(1, Relaxed);
        OVERFLOW_BYTES.fetch_add(size, Relaxed);
        Ok(Staged {
            buffer,
            offset: 0,
            home: Home::Overflow { id },
        })
    }

    fn seal(&self, home: &Home, value: u64) {
        let mut state = self.state.lock();
        match *home {
            Home::Ring { id } => state.ring.seal(id, value),
            Home::Overflow { id } => {
                if let Some(o) = state.overflow.iter_mut().find(|o| o.id == id) {
                    o.value = Some(value);
                }
            }
        }
    }

    /// Writes the rows, records the copy and puts it on the queue.
    fn copy(&self, device: &Device, job: Job<'_>) -> Result<(), String> {
        let staged = self.reserve(device, &job.plan)?;
        let written = (|| {
            // SAFETY: the ring hands this range to this call alone, and the
            // GPU reads it only after the submission below.
            let dst = unsafe { staged.buffer.bytes_mut(staged.offset, job.plan.size) }
                .ok_or_else(|| "the staging range is outside its buffer".to_owned())?;
            plan::copy_rows(&job.plan, job.src, dst)
                .ok_or_else(|| "the source is shorter than its rows".to_owned())
        })();
        let sent = written.and_then(|()| self.submit_copy(device, &job, &staged));
        match sent {
            Ok(value) => {
                self.seal(&staged.home, value);
                BYTES.fetch_add(job.plan.size, Relaxed);
                Ok(())
            }
            Err(e) => {
                // Never submitted: free at once.
                self.seal(&staged.home, 0);
                Err(e)
            }
        }
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        // SAFETY: the device is still alive (`Device::drop` drops this first);
        // everything below is ours. Idle first: a copy may still be reading.
        unsafe {
            let _ = self.device.device_wait_idle();
            let submit = self.submit.get_mut();
            self.device.destroy_command_pool(submit.pool, None);
            if let Some(pool) = submit.transfer_pool {
                self.device.destroy_command_pool(pool, None);
            }
            for o in self.state.get_mut().overflow.drain(..) {
                if let Some(buffer) = Arc::into_inner(o.buffer) {
                    buffer.destroy(&self.device);
                }
            }
        }
        // The ring buffer has no other holder at drop.
        if let Some(ring) = Arc::get_mut(&mut self.ring) {
            // SAFETY: idle above.
            unsafe { ring.destroy_in_place(&self.device) };
        }
    }
}
