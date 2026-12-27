//! The serial runner (`VICTORY_DETILE_BATCH=0`): one texture per command buffer
//! and `vkQueueSubmit2` under the `RUNNER` lock. The runner also owns what the
//! batched path shares: the pipelines, the timeline and the pattern tables.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use ash::vk::Handle as _;
use smallvec::SmallVec;

use super::buffers::{self, BdaBuffer, alloc_bda_buffer, make_compute_pipeline};
use super::{
    DetileDispatch, DetileShaders, DetileStatic, MAX_DESC_SETS, PUSH_BYTES, RUNNER, RUNNER_WAIT,
    TABLE_BUF_BYTES, combine, page, record, scratch,
};
use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::submit2::{self, Sem};
use crate::sync::Timeline;

struct InFlight {
    value: u64,
    cb: vk::CommandBuffer,
    _views: Vec<ImageView>,
    sets: Vec<vk::DescriptorSet>,
    _keep_alive: Option<Box<dyn Send>>,
}

pub(super) struct DetileRunner {
    pub(super) shared: Arc<DetileStatic>,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    next: u64,
    free_cbs: Vec<vk::CommandBuffer>,
    in_flight: Vec<InFlight>,
    in_flight_sets: usize,
    // Persistent 1 MiB host-visible BDA buffer for cached pattern tables.
    pub(super) table: BdaBuffer,
    pub(super) table_cursor: u64,
    pub(super) tables: HashMap<Vec<u32>, u64>,
}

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
    let mut guard = RUNNER_WAIT.lock(&RUNNER);
    let runner = get_or_init(&mut guard, device, shaders)?;
    if !runner.in_flight.is_empty() {
        runner.reclaim();
    }
    let st = Arc::clone(&runner.shared);
    let buffered = scratch::try_buffered(device, &st, image, view_format, dispatches, || {
        st.timeline.value().unwrap_or(0)
    });
    let wanted_sets = if buffered.is_some() { 0 } else { dispatches.len() };
    while runner.in_flight_sets + wanted_sets > (MAX_DESC_SETS as usize - 64) {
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
    let mut views = Vec::new();
    let mut sets = Vec::new();
    let mut recorded = Vec::with_capacity(dispatches.len());
    let mut copies = Vec::new();
    let page_table = page_slot.map(|(_, bda)| bda);

    let job = if let Some(b) = &buffered {
        let rctx = record::Ctx {
            dev: &st.device,
            pipe: b.pipe,
            layout: b.layout,
            in_place,
        };
        Ok(record::prepare_buffered(
            &rctx,
            image,
            dispatches,
            page_table,
            &b.regions,
            &b.scratch,
            &mut recorded,
            &mut copies,
        ))
    } else {
        st.pipe_for(view_format).and_then(|pipe| {
            let rctx = record::Ctx {
                dev: &st.device,
                pipe,
                layout: st.pipe_layout,
                in_place,
            };
            let pool = runner.desc_pool;
            let mut alloc_sets = |count: usize, out: &mut SmallVec<[vk::DescriptorSet; 16]>| {
                record::alloc_sets_from_pool(&st.device, pool, st.set_layout, count, out, "detile")
            };
            record::prepare(
                &rctx,
                device,
                image,
                view_format,
                dispatches,
                page_table,
                &mut alloc_sets,
                &mut views,
                Some(&mut sets),
                &mut recorded,
            )
        })
    };
    let record_res =
        job.and_then(|job| record::record_jobs(&st.device, cb, &[job], &recorded, &copies, true));

    if let Err(e) = record_res {
        if !sets.is_empty() {
            // SAFETY: never submitted, safe to free immediately.
            let _ = unsafe { st.device.free_descriptor_sets(runner.desc_pool, &sets) };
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
            &[Sem::timeline(st.timeline.handle(), value)],
            vk::Fence::null(),
        )
    };
    match sent {
        Ok(()) => {
            device.note_primary_image_work(st.timeline.handle(), value);
            let writer = if buffered.is_some() {
                crate::target_layout::TargetWriter::COMPUTE
                    .union(crate::target_layout::TargetWriter::TRANSFER)
            } else {
                crate::target_layout::TargetWriter::COMPUTE
            };
            crate::command::barrier_tight::set_image_writer(
                image.handle(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                writer,
            );
            page::seal_slot(page_slot, value);
            if let Some(b) = buffered {
                b.submitted(value);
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
                let _ = unsafe { st.device.free_descriptor_sets(runner.desc_pool, &sets) };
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

pub(super) fn get_or_init<'a>(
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
    // Every detile shader reads its source and tables by device address; without the feature ash has no such call.
    if !device.extensions.buffer_device_address {
        return Err("no bufferDeviceAddress, so textures are detiled on the CPU".to_owned());
    }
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
    let to_buffer = buffers::make_buffer_pipelines(&dev, shaders.to_buffer)
        .map_err(|why| tracing::warn!(%why, "detile buffer pipelines refused; using storage views"))
        .ok();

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
        device: crate::device::DeviceTable::of(&dev),
        set_layout,
        pipe_layout,
        pipe_1b,
        pipe_2b,
        pipe_4b,
        pipe_8b,
        pipe_16b,
        to_buffer,
        unified: scratch::unified(device),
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
