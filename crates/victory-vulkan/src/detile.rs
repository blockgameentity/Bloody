//! P5(b) GPU texture detile compute runner.
//!
//! Runs the `victory-spirv`-generated BC1..BC7 detile compute shaders directly
//! against a `BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE`
//! image (`R32G32_UINT` for 8-byte blocks, `R32G32B32A32_UINT` for 16-byte
//! blocks), reading tiled bytes directly from a P3 64-bit BDA source address
//! with zero CPU detiling and zero staging buffer copies.

use std::collections::HashMap;
use std::ffi::CStr;

use ash::vk;
use parking_lot::Mutex;

use crate::device::Device;
use crate::image::{Image, ImageView};
use crate::submit2::{self, Sem};
use crate::sync::Timeline;

/// Push-constant payload size (matches `PushParams` in `victory-gpu`: 72 bytes).
pub const PUSH_BYTES: usize = 72;

const TABLE_BUF_BYTES: u64 = 1024 * 1024;
const MAX_DESC_SETS: u32 = 4096;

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
    table_buf: vk::Buffer,
    table_mem: vk::DeviceMemory,
    table_ptr: *mut u8,
    table_bda: u64,
    table_cursor: u64,
    tables: HashMap<Vec<u32>, u64>,
}

// SAFETY: accessed exclusively under `RUNNER`'s `parking_lot::Mutex`.
unsafe impl Send for DetileRunner {}

static RUNNER: Mutex<Option<DetileRunner>> = Mutex::new(None);

/// Uploads (or returns the cached BDA of) a detile pattern table `[px..., py...]`.
pub fn upload_pattern_table(
    device: &Device,
    spirv_8b: &[u8],
    spirv_16b: &[u8],
    words: &[u32],
) -> Result<u64, String> {
    let mut guard = RUNNER.lock();
    let runner = get_or_init(&mut guard, device, spirv_8b, spirv_16b)?;
    if let Some(&bda) = runner.tables.get(words) {
        return Ok(bda);
    }
    let bytes = std::mem::size_of_val(words) as u64;
    let aligned = (runner.table_cursor + 15) & !15;
    if aligned + bytes > TABLE_BUF_BYTES {
        return Err("P5(b) detile pattern table buffer full".to_owned());
    }
    // SAFETY: `table_ptr` is persistently mapped for `TABLE_BUF_BYTES` and
    // `aligned + bytes <= TABLE_BUF_BYTES`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr().cast::<u8>(),
            runner.table_ptr.add(aligned as usize),
            bytes as usize,
        );
    }
    let bda = runner.table_bda + aligned;
    runner.table_cursor = aligned + bytes;
    runner.tables.insert(words.to_vec(), bda);
    Ok(bda)
}

/// Dispatches all `dispatches` for `image` in a single async command buffer,
/// transitioning `image` `UNDEFINED -> GENERAL -> SHADER_READ_ONLY_OPTIMAL`.
pub fn run_detile(
    device: &Device,
    image: &Image,
    view_format: vk::Format,
    spirv_8b: &[u8],
    spirv_16b: &[u8],
    dispatches: &[DetileDispatch],
    keep_alive: Option<Box<dyn Send>>,
) -> Result<(), String> {
    if dispatches.is_empty() {
        return Ok(());
    }
    let is_8b = match view_format {
        vk::Format::R32G32_UINT => true,
        vk::Format::R32G32B32A32_UINT => false,
        other => return Err(format!("unsupported P5(b) block view format {other:?}")),
    };
    let mut guard = RUNNER.lock();
    let runner = get_or_init(&mut guard, device, spirv_8b, spirv_16b)?;
    runner.reclaim();
    while runner.in_flight_sets + dispatches.len() > (MAX_DESC_SETS as usize - 64) {
        let Some(oldest) = runner.in_flight.first().map(|f| f.value) else {
            return Err("P5(b) detile batch exceeds descriptor pool".to_owned());
        };
        runner.timeline.wait(oldest)?;
        runner.reclaim();
    }

    let cb = runner.acquire_cb()?;
    let pipe = if is_8b { runner.pipe_8b } else { runner.pipe_16b };
    let mut views = Vec::with_capacity(dispatches.len());
    let mut sets = Vec::with_capacity(dispatches.len());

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

        let layouts = [runner.set_layout];
        for d in dispatches {
            let sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(d.mip)
                .level_count(1)
                .base_array_layer(d.layer)
                .layer_count(1);
            let view = ImageView::with_range_and_usage(
                device,
                image,
                sub,
                view_format,
                vk::ImageUsageFlags::STORAGE,
            )?;
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(runner.desc_pool)
                .set_layouts(&layouts);
            // SAFETY: `desc_pool` is locked by `RUNNER` and has headroom.
            let set = unsafe { runner.device.allocate_descriptor_sets(&alloc) }
                .map_err(|e| format!("vkAllocateDescriptorSets (detile): {e}"))?[0];
            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(view.handle())
                .image_layout(vk::ImageLayout::GENERAL)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&img_info)];
            // SAFETY: `set` and `view` are live; `views` keeps `view` alive until GPU finishes.
            unsafe {
                runner.device.update_descriptor_sets(&write, &[]);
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
                    &d.push_bytes,
                );
                runner.device.cmd_dispatch(
                    cb,
                    d.width_blocks.div_ceil(8),
                    d.height_blocks.div_ceil(8),
                    1,
                );
            }
            views.push(view);
            sets.push(set);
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
            runner.free_cbs.push(cb);
            Err(e)
        }
    }
}

impl DetileRunner {
    fn reclaim(&mut self) {
        let done = self.timeline.value().unwrap_or(0);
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
    spirv_8b: &[u8],
    spirv_16b: &[u8],
) -> Result<&'a mut DetileRunner, String> {
    use ash::vk::Handle as _;
    let raw = device.device().handle().as_raw();
    if slot.as_ref().is_none_or(|r| r.device_raw != raw) {
        *slot = Some(create_runner(device, spirv_8b, spirv_16b)?);
    }
    Ok(slot.as_mut().expect("just initialized"))
}

fn create_runner(
    device: &Device,
    spirv_8b: &[u8],
    spirv_16b: &[u8],
) -> Result<DetileRunner, String> {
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

    let pipe_8b = make_compute_pipeline(&dev, pipe_layout, spirv_8b)?;
    let pipe_16b = make_compute_pipeline(&dev, pipe_layout, spirv_16b)?;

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
    let (table_buf, table_mem, table_ptr, table_bda) = alloc_table_buffer(device)?;

    Ok(DetileRunner {
        device_raw: dev.handle().as_raw(),
        device: dev,
        set_layout,
        pipe_layout,
        pipe_8b,
        pipe_16b,
        cmd_pool,
        desc_pool,
        timeline,
        next: 0,
        free_cbs: Vec::new(),
        in_flight: Vec::new(),
        in_flight_sets: 0,
        table_buf,
        table_mem,
        table_ptr,
        table_bda,
        table_cursor: 0,
        tables: HashMap::new(),
    })
}

fn make_compute_pipeline(
    dev: &ash::Device,
    layout: vk::PipelineLayout,
    spirv: &[u8],
) -> Result<vk::Pipeline, String> {
    let words: &[u32] = bytemuck::try_cast_slice(spirv)
        .map_err(|e| format!("detile SPIR-V alignment: {e}"))?;
    let sm_info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` is valid SPIR-V (verified by `spirv-val` unit test).
    let module = unsafe { dev.create_shader_module(&sm_info, None) }
        .map_err(|e| format!("vkCreateShaderModule (detile): {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(CStr::from_bytes_with_nul(b"main\0").unwrap());
    let cp_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    // SAFETY: `module` and `layout` are valid on `dev`.
    let res = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) };
    // SAFETY: shader module is no longer needed once pipeline is created.
    unsafe { dev.destroy_shader_module(module, None) };
    match res {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, e)) => Err(format!("vkCreateComputePipelines (detile): {e}")),
    }
}

fn alloc_table_buffer(
    device: &Device,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8, u64), String> {
    let dev = device.device();
    let buf_info = vk::BufferCreateInfo::default()
        .size(TABLE_BUF_BYTES)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: valid create info on live device.
    let buf = unsafe { dev.create_buffer(&buf_info, None) }
        .map_err(|e| format!("vkCreateBuffer (detile tables): {e}"))?;
    // SAFETY: `buf` was just created on `dev`.
    let req = unsafe { dev.get_buffer_memory_requirements(buf) };
    // SAFETY: `physical()` belongs to `instance()`.
    let props = unsafe {
        device
            .instance()
            .get_physical_device_memory_properties(device.physical())
    };
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mem_type = (0..props.memory_type_count)
        .find(|&i| {
            (req.memory_type_bits & (1 << i)) != 0
                && props.memory_types[i as usize].property_flags.contains(want)
        })
        .ok_or_else(|| "no HOST_VISIBLE|HOST_COHERENT memory type for detile tables".to_owned())?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    alloc.p_next = std::ptr::from_mut(&mut flags).cast();
    // SAFETY: valid allocate info with DEVICE_ADDRESS flag.
    let mem = unsafe { dev.allocate_memory(&alloc, None) }
        .map_err(|e| format!("vkAllocateMemory (detile tables): {e}"))?;
    // SAFETY: `mem` satisfies `req` for `buf`.
    unsafe { dev.bind_buffer_memory(buf, mem, 0) }
        .map_err(|e| format!("vkBindBufferMemory (detile tables): {e}"))?;
    // SAFETY: `mem` is HOST_VISIBLE.
    let ptr = unsafe { dev.map_memory(mem, 0, TABLE_BUF_BYTES, vk::MemoryMapFlags::empty()) }
        .map_err(|e| format!("vkMapMemory (detile tables): {e}"))?
        .cast::<u8>();
    let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buf);
    // SAFETY: `buf` was created with `SHADER_DEVICE_ADDRESS` and bound to `DEVICE_ADDRESS` memory.
    let bda = unsafe { dev.get_buffer_device_address(&bda_info) };
    Ok((buf, mem, ptr, bda))
}

#[cfg(test)]
mod tests {
    use crate::image::{Description, block_view_format};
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
}
