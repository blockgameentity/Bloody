//! P5(b) GPU texture detile compute runner.
//!
//! Runs the `victory-spirv`-generated detile compute shaders directly against
//! BC1..BC7 (`BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE`)
//! and uncompressed color (`MUTABLE_FORMAT | EXTENDED_USAGE`) images through
//! integer storage views (`R8_UINT`, `R16_UINT`, `R32_UINT`, `R32G32_UINT`,
//! `R32G32B32A32_UINT`), reading tiled or linear bytes directly from P3 64-bit
//! BDA source addresses (contiguous or scattered 64 KiB page tables) with zero
//! CPU detiling and zero staging buffer copies.

mod batch;
mod buffers;
mod combine;
mod gens;
mod page;
mod record;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;

use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::submit2::{self, Sem};
use crate::sync::Timeline;

use buffers::{BdaBuffer, alloc_bda_buffer, make_compute_pipeline};

/// Push-constant payload size (matches `PushParams` in `victory-gpu`: 72 bytes).
pub const PUSH_BYTES: usize = 72;

const TABLE_BUF_BYTES: u64 = 1024 * 1024;
const PAGE_RING_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DESC_SETS: u32 = 4096;

/// SPIR-V compute shaders for each element byte width (1, 2, 4, 8, 16 bytes).
#[derive(Clone, Copy)]
pub struct DetileShaders<'a> {
    pub b1: &'a [u8],
    pub b2: &'a [u8],
    pub b4: &'a [u8],
    pub b8: &'a [u8],
    pub b16: &'a [u8],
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

struct InFlight {
    value: u64,
    cb: vk::CommandBuffer,
    _views: Vec<ImageView>,
    sets: Vec<vk::DescriptorSet>,
    _keep_alive: Option<Box<dyn Send>>,
}

/// Immutable per-device pipelines, layouts, timeline and batch combiner,
/// readable via `STATIC` RwLock with zero global `RUNNER` mutex contention.
pub(in crate::detile) struct DetileStatic {
    pub(in crate::detile) device_raw: u64,
    pub(in crate::detile) device: ash::Device,
    pub(in crate::detile) set_layout: vk::DescriptorSetLayout,
    pub(in crate::detile) pipe_layout: vk::PipelineLayout,
    pub(in crate::detile) pipe_1b: vk::Pipeline,
    pub(in crate::detile) pipe_2b: vk::Pipeline,
    pub(in crate::detile) pipe_4b: vk::Pipeline,
    pub(in crate::detile) pipe_8b: vk::Pipeline,
    pub(in crate::detile) pipe_16b: vk::Pipeline,
    pub(in crate::detile) timeline: Arc<Timeline>,
    pub(in crate::detile) combiner: Arc<combine::Combiner<vk::CommandBuffer>>,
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

struct DetileRunner {
    shared: Arc<DetileStatic>,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    next: u64,
    free_cbs: Vec<vk::CommandBuffer>,
    in_flight: Vec<InFlight>,
    in_flight_sets: usize,
    // Persistent 1 MiB host-visible BDA buffer for cached pattern tables.
    table: BdaBuffer,
    table_cursor: u64,
    tables: HashMap<Vec<u32>, u64>,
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

/// `(batches, textures, pool wait us)` of the batched path (`VICTORY_DETILE_BATCH=1`).
pub fn batch_stats() -> (u64, u64, u64) {
    let (b, t) = batch::batch_stats();
    (b, t, batch::pool_wait_us())
}

pub use batch::{abort_batch, begin_batch, end_batch, flush_batch, in_batch};
pub use combine::ProducerGuard;

const TLS_TABLE_SLOTS: usize = 32;

struct TlsTableEntry {
    hash: u64,
    bda: u64,
    words: Vec<u32>,
}

struct TlsTableCache {
    epoch: u64,
    device_raw: u64,
    entries: [Option<TlsTableEntry>; TLS_TABLE_SLOTS],
}

impl TlsTableCache {
    const fn empty() -> Self {
        Self {
            epoch: 0,
            device_raw: 0,
            entries: [const { None }; TLS_TABLE_SLOTS],
        }
    }

    fn reset_if_stale(&mut self, epoch: u64, raw: u64) {
        if self.epoch != epoch || self.device_raw != raw {
            self.epoch = epoch;
            self.device_raw = raw;
            for slot in &mut self.entries {
                *slot = None;
            }
        }
    }

    fn get(&mut self, epoch: u64, raw: u64, hash: u64, words: &[u32]) -> Option<u64> {
        self.reset_if_stale(epoch, raw);
        let slot = table_slot(hash);
        let e = self.entries[slot].as_ref()?;
        (e.hash == hash && e.words.as_slice() == words).then_some(e.bda)
    }

    fn insert(&mut self, epoch: u64, raw: u64, hash: u64, words: &[u32], bda: u64) {
        self.reset_if_stale(epoch, raw);
        let slot = table_slot(hash);
        self.entries[slot] = Some(TlsTableEntry {
            hash,
            bda,
            words: words.to_vec(),
        });
    }
}

#[inline]
fn hash_table_words(words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        h = (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn table_slot(hash: u64) -> usize {
    ((hash ^ (hash >> 32)) as usize) & (TLS_TABLE_SLOTS - 1)
}

thread_local! {
    static TLS_TABLES: RefCell<TlsTableCache> = const { RefCell::new(TlsTableCache::empty()) };
}

/// Uploads (or returns the cached BDA of) a detile pattern table `[px..., py...]`.
pub fn upload_pattern_table(
    device: &Device,
    shaders: DetileShaders<'_>,
    words: &[u32],
) -> Result<u64, String> {
    // Read-mostly fast path: first check the thread-local direct-mapped cache
    // (zero RwLock traffic), then the shared map without taking the global
    // `RUNNER` lock (which a serial detile holds across its queue submit).
    // `VICTORY_TABLE_FAST=0` = old.
    let raw = device.device().handle().as_raw();
    let fast = table_fast();
    let hash = if fast { hash_table_words(words) } else { 0 };
    if fast {
        let epoch = SEEN_GEN.load(Acquire);
        if let Some(bda) = TLS_TABLES.with(|c| c.borrow_mut().get(epoch, raw, hash, words)) {
            return Ok(bda);
        }
        let hit = {
            let seen = SEEN_TABLES.read();
            if seen.0 == raw {
                seen.1.get(words).copied()
            } else {
                None
            }
        };
        if let Some(bda) = hit {
            TLS_TABLES.with(|c| c.borrow_mut().insert(epoch, raw, hash, words, bda));
            return Ok(bda);
        }
    }
    let mut guard = RUNNER_WAIT.lock(&RUNNER);
    let runner = get_or_init(&mut guard, device, shaders)?;
    if let Some(&bda) = runner.tables.get(words) {
        if fast {
            let epoch = publish_table(raw, words, bda);
            TLS_TABLES.with(|c| c.borrow_mut().insert(epoch, raw, hash, words, bda));
        }
        return Ok(bda);
    }
    let bytes = std::mem::size_of_val(words) as u64;
    let aligned = (runner.table_cursor + 15) & !15;
    if aligned + bytes > TABLE_BUF_BYTES {
        return Err("P5(b) detile pattern table buffer full".to_owned());
    }
    // SAFETY: `table.ptr` is persistently mapped for `TABLE_BUF_BYTES` and
    // `aligned + bytes <= TABLE_BUF_BYTES`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr().cast::<u8>(),
            runner.table.ptr.add(aligned as usize),
            bytes as usize,
        );
    }
    let bda = runner.table.bda + aligned;
    runner.table_cursor = aligned + bytes;
    runner.tables.insert(words.to_vec(), bda);
    if fast {
        let epoch = publish_table(raw, words, bda);
        TLS_TABLES.with(|c| c.borrow_mut().insert(epoch, raw, hash, words, bda));
    }
    Ok(bda)
}

/// `(device, table words -> device address)`, a copy of `DetileRunner::tables`
/// readable without the runner lock.
static SEEN_TABLES: std::sync::LazyLock<parking_lot::RwLock<(u64, HashMap<Vec<u32>, u64>)>> =
    std::sync::LazyLock::new(|| parking_lot::RwLock::new((0, HashMap::new())));
/// Bumped whenever `SEEN_TABLES` is cleared/reset for a new device.
static SEEN_GEN: AtomicU64 = AtomicU64::new(0);

fn table_fast() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = !std::env::var_os("VICTORY_TABLE_FAST").is_some_and(|v| v == "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

fn publish_table(raw: u64, words: &[u32], bda: u64) -> u64 {
    let mut seen = SEEN_TABLES.write();
    let epoch = if seen.0 != raw {
        *seen = (raw, HashMap::new());
        SEEN_GEN.fetch_add(1, Release) + 1
    } else {
        SEEN_GEN.load(Relaxed)
    };
    seen.1.insert(words.to_vec(), bda);
    epoch
}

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
/// barrier waits for every earlier submission (they may still sample it) and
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
    let mut guard = RUNNER_WAIT.lock(&RUNNER);
    let runner = get_or_init(&mut guard, device, shaders)?;
    let pipe = runner.shared.pipe_for(view_format)?;
    if !runner.in_flight.is_empty() {
        runner.reclaim();
    }
    while runner.in_flight_sets + dispatches.len() > (MAX_DESC_SETS as usize - 64) {
        let Some(oldest) = runner.in_flight.first().map(|f| f.value) else {
            return Err("P5(b) detile batch exceeds descriptor pool".to_owned());
        };
        runner.shared.timeline.wait(oldest)?;
        runner.reclaim();
    }

    let page_slot = page::take_slot(device, &runner.shared.timeline, page_bdas)?;

    let cb = match runner.acquire_cb() {
        Ok(cb) => cb,
        Err(e) => {
            page::seal_slot(page_slot, 0);
            return Err(e);
        }
    };
    let mut views = Vec::with_capacity(dispatches.len());
    let mut sets = Vec::with_capacity(dispatches.len());

    let rctx = record::Ctx {
        dev: &runner.shared.device,
        pipe_layout: runner.shared.pipe_layout,
        pipe,
        in_place,
    };
    let (dev, pool, set_layout) = (
        &runner.shared.device,
        runner.desc_pool,
        runner.shared.set_layout,
    );
    let mut alloc_sets = |count: usize, out: &mut SmallVec<[vk::DescriptorSet; 16]>| {
        record::alloc_sets_from_pool(dev, pool, set_layout, count, out, "detile")
    };
    let record_res = record::record(
        &rctx,
        device,
        cb,
        image,
        view_format,
        dispatches,
        page_slot.map(|(_, bda)| bda),
        &mut alloc_sets,
        &mut views,
        Some(&mut sets),
    );

    if let Err(e) = record_res {
        if !sets.is_empty() {
            // SAFETY: never submitted, safe to free immediately.
            let _ = unsafe { runner.shared.device.free_descriptor_sets(runner.desc_pool, &sets) };
        }
        page::seal_slot(page_slot, 0);
        runner.free_cbs.push(cb);
        return Err(e);
    }

    let value = runner.next + 1;
    let sparse_wait = crate::sparse_window::flush_for_submit(device);
    let waits_buf;
    let waits: &[Sem] = if let Some((sem, s_val)) = sparse_wait {
        waits_buf = [Sem::timeline(sem, s_val)];
        &waits_buf
    } else {
        &[]
    };
    let sent = {
        let _queue = device.queue_access();
        submit2::submit(
            device,
            &[cb],
            waits,
            &[Sem::timeline(runner.shared.timeline.handle(), value)],
            vk::Fence::null(),
        )
    };
    match sent {
        Ok(()) => {
            crate::target_layout::set(image.handle(), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            page::seal_slot(page_slot, value);
            runner.next = value;
            runner.in_flight_sets += sets.len();
            runner.in_flight.push(InFlight {
                value,
                cb,
                _views: views,
                sets,
                _keep_alive: keep_alive,
            });
            Ok(())
        }
        Err(e) => {
            if !sets.is_empty() {
                // SAFETY: submission failed, sets are not in use.
                let _ = unsafe { runner.shared.device.free_descriptor_sets(runner.desc_pool, &sets) };
            }
            page::seal_slot(page_slot, 0);
            runner.free_cbs.push(cb);
            Err(e)
        }
    }
}

impl DetileRunner {
    fn reclaim(&mut self) {
        let done = self.shared.timeline.value().unwrap_or(0);
        let mut i = 0;
        while i < self.in_flight.len() {
            if self.in_flight[i].value <= done {
                let item = self.in_flight.swap_remove(i);
                self.in_flight_sets = self.in_flight_sets.saturating_sub(item.sets.len());
                if !item.sets.is_empty() {
                    // SAFETY: GPU passed `item.value`, sets are idle.
                    let _ = unsafe {
                        self.shared
                            .device
                            .free_descriptor_sets(self.desc_pool, &item.sets)
                    };
                }
                self.free_cbs.push(item.cb);
            } else {
                i += 1;
            }
        }
    }

    fn acquire_cb(&mut self) -> Result<vk::CommandBuffer, String> {
        if let Some(cb) = self.free_cbs.pop() {
            // SAFETY: `cb` is idle and `cmd_pool` is locked by `RUNNER`.
            unsafe {
                self.shared
                    .device
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            }
            .map_err(|e| format!("vkResetCommandBuffer (detile): {e}"))?;
            return Ok(cb);
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` is ours and locked.
        let cbs = unsafe { self.shared.device.allocate_command_buffers(&info) }
            .map_err(|e| format!("vkAllocateCommandBuffers (detile): {e}"))?;
        Ok(cbs[0])
    }
}

fn get_or_init<'a>(
    slot: &'a mut Option<DetileRunner>,
    device: &Device,
    shaders: DetileShaders<'_>,
) -> Result<&'a mut DetileRunner, String> {
    let raw = device.device().handle().as_raw();
    if slot.as_ref().is_none_or(|r| r.shared.device_raw != raw) {
        *slot = Some(create_runner(device, shaders)?);
    }
    Ok(slot.as_mut().expect("just initialized"))
}

fn create_runner(device: &Device, shaders: DetileShaders<'_>) -> Result<DetileRunner, String> {
    let dev = device.device().clone();
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
    // SAFETY: valid create info on live device.
    let set_layout = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(|e| format!("vkCreateDescriptorSetLayout (detile): {e}"))?;

    let pc_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(PUSH_BYTES as u32)];
    let set_layouts = [set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_range);
    // SAFETY: valid create info on live device.
    let pipe_layout = unsafe { dev.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("vkCreatePipelineLayout (detile): {e}"))?;

    let pipe_1b = make_compute_pipeline(&dev, pipe_layout, shaders.b1)?;
    let pipe_2b = make_compute_pipeline(&dev, pipe_layout, shaders.b2)?;
    let pipe_4b = make_compute_pipeline(&dev, pipe_layout, shaders.b4)?;
    let pipe_8b = make_compute_pipeline(&dev, pipe_layout, shaders.b8)?;
    let pipe_16b = make_compute_pipeline(&dev, pipe_layout, shaders.b16)?;

    let cp_info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .queue_family_index(device.queue_family());
    // SAFETY: valid create info on live device.
    let cmd_pool = unsafe { dev.create_command_pool(&cp_info, None) }
        .map_err(|e| format!("vkCreateCommandPool (detile): {e}"))?;

    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(MAX_DESC_SETS)];
    let dp_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        .max_sets(MAX_DESC_SETS)
        .pool_sizes(&pool_sizes);
    // SAFETY: valid create info on live device.
    let desc_pool = unsafe { dev.create_descriptor_pool(&dp_info, None) }
        .map_err(|e| format!("vkCreateDescriptorPool (detile): {e}"))?;

    let timeline = Timeline::new(device)?;
    let table = alloc_bda_buffer(device, TABLE_BUF_BYTES, "detile tables")?;
    let shared = Arc::new(DetileStatic {
        device_raw: dev.handle().as_raw(),
        device: dev,
        set_layout,
        pipe_layout,
        pipe_1b,
        pipe_2b,
        pipe_4b,
        pipe_8b,
        pipe_16b,
        timeline: Arc::new(timeline),
        combiner: Arc::new(combine::Combiner::new()),
    });

    Ok(DetileRunner {
        shared,
        cmd_pool,
        desc_pool,
        next: 0,
        free_cbs: Vec::new(),
        in_flight: Vec::new(),
        in_flight_sets: 0,
        table,
        table_cursor: 0,
        tables: HashMap::new(),
    })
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

    #[test]
    fn tls_table_cache_hits_and_invalidates_on_gen_or_device_change() {
        use super::{TlsTableCache, hash_table_words};
        let mut cache = TlsTableCache::empty();
        let linear = [0u32, 0];
        let tiled: Vec<u32> = (0..128).collect();
        let h_lin = hash_table_words(&linear);
        let h_til = hash_table_words(&tiled);

        assert_eq!(cache.get(1, 0x100, h_lin, &linear), None);
        cache.insert(1, 0x100, h_lin, &linear, 0xAAA0);
        cache.insert(1, 0x100, h_til, &tiled, 0xBBB0);
        assert_eq!(cache.get(1, 0x100, h_lin, &linear), Some(0xAAA0));
        assert_eq!(cache.get(1, 0x100, h_til, &tiled), Some(0xBBB0));

        // Same hash, different words must miss.
        let other = [0u32, 1];
        assert_eq!(cache.get(1, 0x100, h_lin, &other), None);

        // Generation bump invalidates entries.
        assert_eq!(cache.get(2, 0x100, h_lin, &linear), None);
        assert_eq!(cache.get(2, 0x100, h_til, &tiled), None);

        // Device change invalidates entries.
        cache.insert(2, 0x100, h_lin, &linear, 0xCCC0);
        assert_eq!(cache.get(2, 0x100, h_lin, &linear), Some(0xCCC0));
        assert_eq!(cache.get(2, 0x200, h_lin, &linear), None);
    }
}
