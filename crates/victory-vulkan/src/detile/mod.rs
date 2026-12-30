//! P5(b) GPU texture detile compute runner.
//!
//! Runs the `victory-spirv`-generated detile compute shaders on BC1..BC7 and
//! uncompressed color images, reading tiled or linear bytes directly from P3
//! 64-bit BDA source addresses (contiguous or scattered 64 KiB page tables)
//! with zero CPU detiling.
//!
//! The shaders write linear rows into a device-local scratch buffer and
//! `vkCmdCopyBufferToImage` moves them into the image (`scratch`, default;
//! `VICTORY_DETILE_BUFFER=0` goes back). The other path, also taken when the
//! scratch ring is full, writes through one integer storage view (`R8_UINT`,
//! `R16_UINT`, `R32_UINT`, `R32G32_UINT`, `R32G32B32A32_UINT`) per mip/layer of
//! a `BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE` image.

mod batch;
mod buffered;
mod buffers;
mod combine;
mod fast;
mod gens;
mod page;
mod plan;
mod record;
mod scratch;
mod serial;
mod tables;

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::{Mutex, RwLock};

use crate::device::Device;
use crate::image::Image;
use crate::sync::Timeline;

use serial::{DetileRunner, get_or_init};

pub use fast::{
    PublishDetileFastStats, enabled as publish_detile_fast_enabled,
    parse_switch as parse_publish_detile_fast_switch, stats as publish_detile_fast_stats,
};
pub use scratch::{BufferStats, buffer_path_enabled, buffer_stats, set_buffer_path};

/// Push-constant payload size (matches `PushParams` in `victory-gpu`: 72 bytes).
pub const PUSH_BYTES: usize = 72;

const TABLE_BUF_BYTES: u64 = 1024 * 1024;
const PAGE_RING_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DESC_SETS: u32 = 4096;

/// SPIR-V compute shaders for each element byte width (1, 2, 4, 8, 16 bytes).
#[derive(Clone, Copy)]
pub struct DetileShaders<'a> {
    /// Write a storage image at set 0, binding 0.
    pub b1: &'a [u8],
    pub b2: &'a [u8],
    pub b4: &'a [u8],
    pub b8: &'a [u8],
    pub b16: &'a [u8],
    /// Write a buffer by device address, in the same order of widths: push
    /// constants are `PushParams`, then the address at byte 72 and the row
    /// pitch in bytes at byte 80.
    pub to_buffer: [&'a [u8]; 5],
}

/// One 2D mip/layer detile compute dispatch.
#[derive(Clone, Copy, Debug)]
pub struct DetileDispatch {
    pub mip: u32,
    pub layer: u32,
    pub width_blocks: u32,
    pub height_blocks: u32,
    pub push_bytes: [u8; PUSH_BYTES],
}

/// The pipelines of the buffer path: push constants only, no descriptors.
pub(in crate::detile) struct BufferPipes {
    pub(in crate::detile) layout: vk::PipelineLayout,
    /// By element width: 1, 2, 4, 8, 16 bytes.
    pub(in crate::detile) pipes: [vk::Pipeline; 5],
}

/// Immutable per-device pipelines, layouts, timeline and batch combiner,
/// readable via `STATIC` RwLock with zero global `RUNNER` mutex contention.
pub(in crate::detile) struct DetileStatic {
    pub(in crate::detile) device_raw: u64,
    pub(in crate::detile) device: crate::device::DeviceTable,
    pub(in crate::detile) set_layout: vk::DescriptorSetLayout,
    pub(in crate::detile) pipe_layout: vk::PipelineLayout,
    pub(in crate::detile) pipe_1b: vk::Pipeline,
    pub(in crate::detile) pipe_2b: vk::Pipeline,
    pub(in crate::detile) pipe_4b: vk::Pipeline,
    pub(in crate::detile) pipe_8b: vk::Pipeline,
    pub(in crate::detile) pipe_16b: vk::Pipeline,
    pub(in crate::detile) to_buffer: Option<BufferPipes>,
    /// CPU and GPU share one memory: a storage view saves the scratch copy ([`scratch`]).
    pub(in crate::detile) unified: bool,
    pub(in crate::detile) timeline: Arc<Timeline>,
    pub(in crate::detile) combiner: Arc<combine::Combiner<batch::Recorded>>,
}

impl DetileStatic {
    pub(in crate::detile) fn pipe_for(&self, f: vk::Format) -> Result<vk::Pipeline, String> {
        Ok(match f {
            vk::Format::R8_UINT => self.pipe_1b,
            vk::Format::R16_UINT => self.pipe_2b,
            vk::Format::R32_UINT => self.pipe_4b,
            vk::Format::R32G32_UINT => self.pipe_8b,
            vk::Format::R32G32B32A32_UINT => self.pipe_16b,
            other => return Err(format!("unsupported P5(b) detile view format {other:?}")),
        })
    }
}

static STATIC: RwLock<Option<Arc<DetileStatic>>> = RwLock::new(None);
static STATIC_GEN: AtomicU64 = AtomicU64::new(0);
static RUNNER: Mutex<Option<DetileRunner>> = Mutex::new(None);
/// Waits for [`RUNNER`] (`lock.detile_runner.*`).
pub(in crate::detile) static RUNNER_WAIT: crate::waitstat::Stat = crate::waitstat::Stat::lock_named("detile_runner");

thread_local! {
    static TLS_STATIC: RefCell<(u64, Option<Arc<DetileStatic>>)> = const { RefCell::new((0, None)) };
}

/// Returns the immutable per-device state without taking `STATIC` or `RUNNER` once initialized.
pub(in crate::detile) fn get_static(
    device: &Device,
    shaders: DetileShaders<'_>,
) -> Result<Arc<DetileStatic>, String> {
    let raw = device.device().handle().as_raw();
    let epoch = STATIC_GEN.load(Acquire);
    if let Some(st) = TLS_STATIC.with(|c| {
        let b = c.borrow();
        (b.0 == epoch)
            .then_some(b.1.as_ref())
            .flatten()
            .filter(|s| s.device_raw == raw)
            .cloned()
    }) {
        return Ok(st);
    }
    if let Some(st) = STATIC.read().as_ref().filter(|s| s.device_raw == raw) {
        let st = Arc::clone(st);
        TLS_STATIC.with(|c| *c.borrow_mut() = (epoch, Some(Arc::clone(&st))));
        return Ok(st);
    }
    let mut guard = RUNNER_WAIT.lock(&RUNNER);
    let runner = get_or_init(&mut guard, device, shaders)?;
    let st = Arc::clone(&runner.shared);
    *STATIC.write() = Some(Arc::clone(&st));
    let new_epoch = STATIC_GEN.fetch_add(1, Release) + 1;
    TLS_STATIC.with(|c| *c.borrow_mut() = (new_epoch, Some(Arc::clone(&st))));
    Ok(st)
}

/// Makes the pipelines and tables' memory now, on this thread.
pub fn warm_runner(device: &Device, shaders: DetileShaders<'_>) -> Result<(), String> {
    get_static(device, shaders).map(drop)
}

/// `(batches, textures, pool wait us)` of the batched path (`VICTORY_DETILE_BATCH=1`).
pub fn batch_stats() -> (u64, u64, u64) {
    let (b, t) = batch::batch_stats();
    (b, t, batch::pool_wait_us())
}

pub use batch::{abort_batch, begin_batch, end_batch, flush_batch, in_batch};
pub use buffered::run_detile_buffered;
pub use combine::ProducerGuard;
pub use tables::upload_pattern_table;

/// Dispatches all `dispatches` for `image` in a single async command buffer,
/// transitioning `image` `UNDEFINED -> GENERAL -> SHADER_READ_ONLY_OPTIMAL`.
///
/// When `page_bdas` is non-empty, uploads the 64 KiB page BDA table into the
/// runner's timeline-synchronized BDA ring and stamps its device address into
/// `push_bytes[0..8]` (`PushParams::src_addr`) of each dispatch.
pub fn run_detile(
    device: &Device,
    image: &Image,
    view_format: vk::Format,
    shaders: DetileShaders<'_>,
    dispatches: &[DetileDispatch],
    page_bdas: &[u64],
    keep_alive: Option<Box<dyn Send>>,
) -> Result<(), String> {
    run_inner(device, image, view_format, shaders, dispatches, page_bdas, keep_alive, false)
}

/// [`run_detile`] into an image that already holds texels (it is in
/// `SHADER_READ_ONLY_OPTIMAL`, the last detile or upload of it done): its first
/// barrier waits for every earlier submission of the primary queue (they may still sample it), its
/// submission for those of the async compute queue (`device/lane_order.rs`); it
/// keeps the layout, and the image ends as before. The remake of a stale
/// texture without a new `VkImage`.
#[allow(clippy::too_many_arguments)]
pub fn run_detile_in_place(
    device: &Device,
    image: &Image,
    view_format: vk::Format,
    shaders: DetileShaders<'_>,
    dispatches: &[DetileDispatch],
    page_bdas: &[u64],
    keep_alive: Option<Box<dyn Send>>,
) -> Result<(), String> {
    run_inner(device, image, view_format, shaders, dispatches, page_bdas, keep_alive, true)
}

#[allow(clippy::too_many_arguments)]
fn run_inner(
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
    if batch::enabled() {
        return batch::run(device, image, view_format, shaders, dispatches, page_bdas, keep_alive, in_place);
    }
    serial::run(device, image, view_format, shaders, dispatches, page_bdas, keep_alive, in_place)
}

#[cfg(test)]
mod tests {
    use crate::image::{Description, block_view_format, detile_view_format};
    use ash::vk;

    #[test]
    fn block_view_description_sets_required_create_flags() {
        assert_eq!(
            block_view_format(vk::Format::BC1_RGBA_UNORM_BLOCK),
            Some(vk::Format::R32G32_UINT)
        );
        assert_eq!(
            block_view_format(vk::Format::BC7_SRGB_BLOCK),
            Some(vk::Format::R32G32B32A32_UINT)
        );
        assert_eq!(block_view_format(vk::Format::R8G8B8A8_UNORM), None);

        let d = Description::sampled_2d(vk::Format::BC7_UNORM_BLOCK, 64, 64).with_block_view();
        let ci = d.create_info();
        assert!(ci.flags.contains(vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE));
        assert!(ci.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(ci.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
    }

    #[test]
    fn detile_view_format_covers_uncompressed_color_without_block_texel_flag() {
        assert_eq!(detile_view_format(vk::Format::R8_UNORM), Some(vk::Format::R8_UINT));
        assert_eq!(detile_view_format(vk::Format::R16_SFLOAT), Some(vk::Format::R16_UINT));
        assert_eq!(detile_view_format(vk::Format::R8G8_UNORM), Some(vk::Format::R16_UINT));
        assert_eq!(detile_view_format(vk::Format::R8G8B8A8_SRGB), Some(vk::Format::R32_UINT));
        assert_eq!(detile_view_format(vk::Format::B8G8R8A8_UNORM), Some(vk::Format::R32_UINT));
        assert_eq!(detile_view_format(vk::Format::R32_SFLOAT), Some(vk::Format::R32_UINT));
        assert_eq!(
            detile_view_format(vk::Format::R16G16B16A16_SFLOAT),
            Some(vk::Format::R32G32_UINT)
        );
        assert_eq!(
            detile_view_format(vk::Format::R32G32B32A32_SFLOAT),
            Some(vk::Format::R32G32B32A32_UINT)
        );
        // Exclusions: A8_UNORM (distinct 8_BIT_ALPHA class), depth/stencil, 96-bit RGB32.
        assert_eq!(detile_view_format(vk::Format::A8_UNORM), None);
        assert_eq!(detile_view_format(vk::Format::D32_SFLOAT), None);
        assert_eq!(detile_view_format(vk::Format::D24_UNORM_S8_UINT), None);
        assert_eq!(detile_view_format(vk::Format::R32G32B32_SFLOAT), None);

        // Uncompressed detile images MUST NOT set BLOCK_TEXEL_VIEW_COMPATIBLE.
        let d = Description::sampled_2d(vk::Format::R8G8B8A8_SRGB, 256, 256).with_block_view();
        let ci = d.create_info();
        assert!(!ci.flags.contains(vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE));
        assert!(ci.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(ci.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
    }

}
