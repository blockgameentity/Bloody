//! P5(b) GPU texture detile compute runner.
//!
//! Runs the `victory-spirv`-generated detile compute shaders directly against
//! BC1..BC7 (`BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE`)
//! and uncompressed color (`MUTABLE_FORMAT | EXTENDED_USAGE`) images through
//! integer storage views (`R8_UINT`, `R16_UINT`, `R32_UINT`, `R32G32_UINT`,
//! `R32G32B32A32_UINT`), reading tiled or linear bytes directly from P3 64-bit
//! BDA source addresses (contiguous or scattered 64 KiB page tables) with zero
//! CPU detiling and zero staging buffer copies.

mod buffers;

use std::collections::HashMap;

use ash::vk;
use parking_lot::Mutex;

use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::staging::ring::Ring;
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

struct DetileRunner {
    device_raw: u64,
    device: ash::Device,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipe_1b: vk::Pipeline,
    pipe_2b: vk::Pipeline,
    pipe_4b: vk::Pipeline,
    pipe_8b: vk::Pipeline,
    pipe_16b: vk::Pipeline,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    timeline: Timeline,
    next: u64,
    free_cbs: Vec<vk::CommandBuffer>,
    in_flight: Vec<InFlight>,
    in_flight_sets: usize,
    // Persistent 1 MiB host-visible BDA buffer for cached pattern tables.
    table: BdaBuffer,
    table_cursor: u64,
    tables: HashMap<Vec<u32>, u64>,
    // 4 MiB ring buffer for per-submission scattered 64 KiB page BDA tables.
    page: BdaBuffer,
    page_ring: Ring,
}

static RUNNER: Mutex<Option<DetileRunner>> = Mutex::new(None);

/// Uploads (or returns the cached BDA of) a detile pattern table `[px..., py...]`.
pub fn upload_pattern_table(
    device: &Device,
    shaders: DetileShaders<'_>,
    words: &[u32],
) -> Result<u64, String> {
    let mut guard = RUNNER.lock();
    let runner = get_or_init(&mut guard, device, shaders)?;
    if let Some(&bda) = runner.tables.get(words) {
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
    Ok(bda)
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
    if dispatches.is_empty() {
        return Ok(());
    }
    // Views are the driver-lock-heavy part: made before taking `RUNNER`, so
    // other texture threads are not queued behind them.
    let mut views = Vec::with_capacity(dispatches.len());
    for d in dispatches {
        let sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(d.mip)
            .level_count(1)
            .base_array_layer(d.layer)
            .layer_count(1);
        views.push(ImageView::with_range_and_usage(
            device,
            image,
            sub,
            view_format,
            vk::ImageUsageFlags::STORAGE,
        )?);
    }
    let mut guard = RUNNER.lock();
    let runner = get_or_init(&mut guard, device, shaders)?;
    let pipe = match view_format {
        vk::Format::R8_UINT => runner.pipe_1b,
        vk::Format::R16_UINT => runner.pipe_2b,
        vk::Format::R32_UINT => runner.pipe_4b,
        vk::Format::R32G32_UINT => runner.pipe_8b,
        vk::Format::R32G32B32A32_UINT => runner.pipe_16b,
        other => return Err(format!("unsupported P5(b) detile view format {other:?}")),
    };
    if !runner.in_flight.is_empty() {
        runner.reclaim();
    }
    while runner.in_flight_sets + dispatches.len() > (MAX_DESC_SETS as usize - 64) {
        let Some(oldest) = runner.in_flight.first().map(|f| f.value) else {
            return Err("P5(b) detile batch exceeds descriptor pool".to_owned());
        };
        runner.timeline.wait(oldest)?;
        runner.reclaim();
    }

    let page_slot = if page_bdas.is_empty() {
        None
    } else {
        let bytes = std::mem::size_of_val(page_bdas) as u64;
        if bytes > PAGE_RING_BYTES {
            return Err("P5(b) scattered page table exceeds ring capacity".to_owned());
        }
        let slot = loop {
            if let Some(s) = runner.page_ring.alloc(bytes, 8) {
                break s;
            }
            let Some(oldest) = runner.page_ring.oldest_value() else {
                return Err("P5(b) scattered page table ring exhausted".to_owned());
            };
            runner.timeline.wait(oldest)?;
            runner.reclaim();
        };
        // SAFETY: `page.ptr` is persistently mapped for `PAGE_RING_BYTES` and
        // `slot` owns `slot.offset .. slot.offset + bytes` exclusively.
        unsafe {
            std::ptr::copy_nonoverlapping(
                page_bdas.as_ptr().cast::<u8>(),
                runner.page.ptr.add(slot.offset as usize),
                bytes as usize,
            );
        }
        Some((slot.id, runner.page.bda + slot.offset))
    };

    let cb = match runner.acquire_cb() {
        Ok(cb) => cb,
        Err(e) => {
            if let Some((id, _)) = page_slot {
                runner.page_ring.seal(id, 0);
            }
            return Err(e);
        }
    };
    let mut sets: Vec<vk::DescriptorSet> = Vec::new();

    let record_res = (|| -> Result<(), String> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` is freshly reset or allocated and exclusively owned here.
        unsafe { runner.device.begin_command_buffer(cb, &begin) }
            .map_err(|e| format!("vkBeginCommandBuffer (detile): {e}"))?;

        let whole = image.whole();
        let to_general = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(image.handle())
            .subresource_range(whole)];
        let dep_in = vk::DependencyInfo::default().image_memory_barriers(&to_general);
        // SAFETY: `cb` is recording and `image` is live.
        unsafe {
            runner.device.cmd_pipeline_barrier2(cb, &dep_in);
            runner
                .device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        }

        // One allocation and one update for every mip's set.
        let layouts = vec![runner.set_layout; dispatches.len()];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(runner.desc_pool)
            .set_layouts(&layouts);
        // SAFETY: `desc_pool` is locked by `RUNNER` and has headroom.
        sets = unsafe { runner.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| format!("vkAllocateDescriptorSets (detile): {e}"))?;
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = views
            .iter()
            .map(|v| {
                [vk::DescriptorImageInfo::default()
                    .image_view(v.handle())
                    .image_layout(vk::ImageLayout::GENERAL)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = sets
            .iter()
            .zip(&infos)
            .map(|(set, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(info)
            })
            .collect();
        // SAFETY: every set and view is live; `infos` outlives the call.
        unsafe { runner.device.update_descriptor_sets(&writes, &[]) };
        for (d, &set) in dispatches.iter().zip(&sets) {
            let mut push = d.push_bytes;
            if let Some((_, pt_bda)) = page_slot {
                push[..8].copy_from_slice(&pt_bda.to_ne_bytes());
            }
            // SAFETY: `set` is live; `views` keeps its view alive until GPU finishes.
            unsafe {
                runner.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    runner.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                runner.device.cmd_push_constants(
                    cb,
                    runner.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                runner.device.cmd_dispatch(
                    cb,
                    d.width_blocks.div_ceil(8),
                    d.height_blocks.div_ceil(8),
                    1,
                );
            }
        }

        let to_sampled = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(image.handle())
            .subresource_range(whole)];
        let dep_out = vk::DependencyInfo::default().image_memory_barriers(&to_sampled);
        // SAFETY: `cb` is recording and `image` is live.
        unsafe {
            runner.device.cmd_pipeline_barrier2(cb, &dep_out);
            runner
                .device
                .end_command_buffer(cb)
                .map_err(|e| format!("vkEndCommandBuffer (detile): {e}"))?;
        }
        Ok(())
    })();

    if let Err(e) = record_res {
        if !sets.is_empty() {
            // SAFETY: never submitted, safe to free immediately.
            let _ = unsafe { runner.device.free_descriptor_sets(runner.desc_pool, &sets) };
        }
        if let Some((id, _)) = page_slot {
            runner.page_ring.seal(id, 0);
        }
        runner.free_cbs.push(cb);
        return Err(e);
    }

    let value = runner.next + 1;
    let sent = {
        let _queue = device.queue_access();
        submit2::submit(
            device,
            &[cb],
            &[],
            &[Sem::timeline(runner.timeline.handle(), value)],
            vk::Fence::null(),
        )
    };
    match sent {
        Ok(()) => {
            crate::target_layout::set(image.handle(), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            if let Some((id, _)) = page_slot {
                runner.page_ring.seal(id, value);
            }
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
                let _ = unsafe { runner.device.free_descriptor_sets(runner.desc_pool, &sets) };
            }
            if let Some((id, _)) = page_slot {
                runner.page_ring.seal(id, 0);
            }
            runner.free_cbs.push(cb);
            Err(e)
        }
    }
}

impl DetileRunner {
    fn reclaim(&mut self) {
        let done = self.timeline.value().unwrap_or(0);
        self.page_ring.retire(done);
        let mut i = 0;
        while i < self.in_flight.len() {
            if self.in_flight[i].value <= done {
                let item = self.in_flight.swap_remove(i);
                self.in_flight_sets = self.in_flight_sets.saturating_sub(item.sets.len());
                if !item.sets.is_empty() {
                    // SAFETY: GPU passed `item.value`, sets are idle.
                    let _ = unsafe {
                        self.device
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
                self.device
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
        let cbs = unsafe { self.device.allocate_command_buffers(&info) }
            .map_err(|e| format!("vkAllocateCommandBuffers (detile): {e}"))?;
        Ok(cbs[0])
    }
}

fn get_or_init<'a>(
    slot: &'a mut Option<DetileRunner>,
    device: &Device,
    shaders: DetileShaders<'_>,
) -> Result<&'a mut DetileRunner, String> {
    use ash::vk::Handle as _;
    let raw = device.device().handle().as_raw();
    if slot.as_ref().is_none_or(|r| r.device_raw != raw) {
        *slot = Some(create_runner(device, shaders)?);
    }
    Ok(slot.as_mut().expect("just initialized"))
}

fn create_runner(device: &Device, shaders: DetileShaders<'_>) -> Result<DetileRunner, String> {
    use ash::vk::Handle as _;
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
    let page = alloc_bda_buffer(device, PAGE_RING_BYTES, "detile page tables")?;

    Ok(DetileRunner {
        device_raw: dev.handle().as_raw(),
        device: dev,
        set_layout,
        pipe_layout,
        pipe_1b,
        pipe_2b,
        pipe_4b,
        pipe_8b,
        pipe_16b,
        cmd_pool,
        desc_pool,
        timeline,
        next: 0,
        free_cbs: Vec::new(),
        in_flight: Vec::new(),
        in_flight_sets: 0,
        table,
        table_cursor: 0,
        tables: HashMap::new(),
        page,
        page_ring: Ring::new(PAGE_RING_BYTES),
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
}
