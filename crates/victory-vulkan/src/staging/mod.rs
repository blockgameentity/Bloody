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
mod reserve;
mod submit;
pub mod memory;
pub mod plan;
pub mod ring;

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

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
static OVERFLOW_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_RECLAIMED: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static RING_HIGH: AtomicU64 = AtomicU64::new(0);
static RING_BYTES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of staging ring and overflow buffer telemetry for `mem_slim_v3.*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagingStats {
    pub ring_bytes: u64,
    pub ring_high_bytes: u64,
    pub overflow_live_bytes: u64,
    pub overflow_peak_bytes: u64,
    pub overflow_reclaimed: u64,
    pub overflow_reclaimed_bytes: u64,
    pub refused: u64,
}

/// Returns current staging ring and overflow buffer telemetry.
pub fn stats() -> StagingStats {
    StagingStats {
        ring_bytes: RING_BYTES.load(Relaxed),
        ring_high_bytes: RING_HIGH.load(Relaxed),
        overflow_live_bytes: OVERFLOW_LIVE_BYTES.load(Relaxed),
        overflow_peak_bytes: OVERFLOW_PEAK_BYTES.load(Relaxed),
        overflow_reclaimed: OVERFLOW_RECLAIMED.load(Relaxed),
        overflow_reclaimed_bytes: OVERFLOW_RECLAIMED_BYTES.load(Relaxed),
        refused: REFUSED.load(Relaxed),
    }
}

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
        ("staged_overflow_live_bytes", OVERFLOW_LIVE_BYTES.load(Relaxed)),
        ("staged_overflow_peak_bytes", OVERFLOW_PEAK_BYTES.load(Relaxed)),
        ("staged_overflow_reclaimed", OVERFLOW_RECLAIMED.load(Relaxed)),
        ("staged_overflow_reclaimed_bytes", OVERFLOW_RECLAIMED_BYTES.load(Relaxed)),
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

    /// Reclaims completed staging overflow buffers if the staging ring was
    /// already initialized (never allocates a ring just to sweep it).
    /// Returns `(freed_buffers, freed_bytes)`.
    pub fn reclaim_staging_if_init(&self) -> (u64, u64) {
        self.uploads
            .get()
            .and_then(|r| r.as_ref().ok())
            .map_or((0, 0), Uploads::reclaim_completed)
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
/// values reach the queue in order. Lists stay sorted by timeline value.
struct Submit {
    pool: vk::CommandPool,
    /// `(timeline value, buffer)`: reusable once the timeline reached it.
    free: VecDeque<(u64, vk::CommandBuffer)>,
    transfer_pool: Option<vk::CommandPool>,
    free_transfer: VecDeque<(u64, vk::CommandBuffer)>,
    /// Highest timeline value submitted on `device.queue()`, awaited before
    /// the next async transfer submission so signals stay strictly monotonic.
    last_graphics_value: u64,
    /// Highest timeline value submitted on `device.transfer_queue()`, awaited
    /// before the next graphics-queue staging submission even if a prior
    /// graphics frame already marked `TransferSync` waited.
    last_transfer_value: u64,
    next: u64,
}

/// Where a copy's bytes are.
enum Home {
    Ring { id: u64 },
    Overflow { id: u64 },
}

enum StagedBuffer {
    Ring,
    Overflow(Arc<HostBuffer>),
}

struct Staged {
    buffer: StagedBuffer,
    offset: u64,
    home: Home,
}

impl Staged {
    #[inline]
    fn buffer<'a>(&'a self, uploads: &'a Uploads) -> &'a HostBuffer {
        match &self.buffer {
            StagedBuffer::Ring => &uploads.ring,
            StagedBuffer::Overflow(buffer) => buffer,
        }
    }
}

/// The staging ring and everything that submits from it.
pub struct Uploads {
    device: crate::device::DeviceTable,
    limits: Limits,
    ring: HostBuffer,
    overflow_max: u64,
    state: Mutex<State>,
    submit: Mutex<Submit>,
    /// Highest timeline value observed complete across all staging callers.
    last_seen_done: AtomicU64,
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
        let profile = crate::blocks::policy::budget_profile(device.memory_properties());
        let capacity = env_mib("VICTORY_STAGING_MIB", profile.staging_ring_mib, 4, 4096) << 20;
        let ring = HostBuffer::new(device, capacity)?;
        let overflow_max =
            env_mib("VICTORY_STAGING_OVERFLOW_MIB", profile.staging_overflow_mib, 0, 16384) << 20;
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
            device: crate::device::DeviceTable::of(device.device()),
            limits,
            state: Mutex::new(State {
                ring: Ring::new(capacity),
                overflow: Vec::new(),
                overflow_bytes: 0,
                next_overflow: 0,
            }),
            ring,
            overflow_max,
            submit: Mutex::new(Submit {
                pool,
                free: VecDeque::new(),
                transfer_pool,
                free_transfer: VecDeque::new(),
                last_graphics_value: 0,
                last_transfer_value: 0,
                next: 0,
            }),
            last_seen_done: AtomicU64::new(0),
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
                let sz = o.buffer.size();
                if let Some(buffer) = Arc::into_inner(o.buffer) {
                    buffer.destroy(&self.device);
                }
                let prev = OVERFLOW_LIVE_BYTES.load(Relaxed);
                OVERFLOW_LIVE_BYTES.store(prev.saturating_sub(sz), Relaxed);
            }
            self.ring.destroy_in_place(&self.device);
        }
    }
}
