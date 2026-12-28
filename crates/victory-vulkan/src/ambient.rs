//! Runtime Vulkan compute fallback for RT-off / Pascal / no-BVH indirect light
//! (`VICTORY_AMBIENT`, `docs/fork-ray-tracing.md`, `docs/rt-plan.md` step 11).
//!
//! Zero warm cost and zero cache-key churn: runs directly after the title's
//! `CS_CacheScreenSpaceRadiance`, `CS_ScreenProbes_TemporalResolve_*`, and
//! (optionally) `CS_AccumulateLocalLightInscatteringVolume` dispatches.
//! Uses `VK_KHR_push_descriptor` (core in Vulkan 1.4) so no descriptor pools
//! or per-frame sets are allocated.

pub mod math;
#[path = "ambient/spv_a.rs"]
mod spv_a;
#[path = "ambient/spv_b.rs"]
mod spv_b;
#[path = "ambient/spv_raise.rs"]
mod spv_raise;

#[cfg(test)]
#[path = "ambient/tests.rs"]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use crate::command::{Barrier, CommandBuffer};
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

pub use math::{AmbientParams, Config, Mode};

/// Cell grid dimensions (`CS_CacheScreenSpaceRadiance` downsampled).
pub const CX: u32 = 64;
pub const CY: u32 = 36;
pub const CELLS: u64 = (CX * CY) as u64;
/// Directional first-order SH point grid dimensions.
pub const PX: u32 = 160;
pub const PY: u32 = 90;

/// Byte sizes of the persistent device-local `cells` and `points` buffers (~765 KiB total).
const CELL_BYTES: u64 = (2 * CELLS + 1) * 16;
const POINT_BYTES: u64 = (PX * PY) as u64 * 3 * 16;

/// Which pass of the indirect-light fallback to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmbientKind {
    /// Captures `CS_CacheScreenSpaceRadiance` into 64x36 cells + slow temporal mean.
    Keep,
    /// Places cells from depth, gathers 160x90 SH points (estimate mode only),
    /// and raises/bounds `CS_ScreenProbes_TemporalResolve_*`.
    Resolve,
    /// Caps 3D volumetric scattering luminance (`VICTORY_AMBIENT_AIR`).
    Air,
}

/// Self-contained stream command parameters for one ambient fallback dispatch.
#[derive(Clone, Copy, Debug)]
pub struct AmbientOp {
    pub kind: AmbientKind,
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub depth_image: vk::Image,
    pub depth_view: vk::ImageView,
    pub extent: [u32; 3],
    pub depth_extent: [u32; 2],
    pub params: AmbientParams,
}

impl AmbientOp {
    pub fn name(&self) -> &'static str {
        match self.kind {
            AmbientKind::Keep => "ambient_keep",
            AmbientKind::Resolve => "ambient_resolve",
            AmbientKind::Air => "ambient_air",
        }
    }
}

struct State {
    device_raw: u64,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    keep: vk::Pipeline,
    mean: vk::Pipeline,
    place: vk::Pipeline,
    gather: vk::Pipeline,
    raise: vk::Pipeline,
    air: vk::Pipeline,
    cells_buf: vk::Buffer,
    points_buf: vk::Buffer,
    _memory: vk::DeviceMemory,
    initialized: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static RECORDED: AtomicU64 = AtomicU64::new(0);

fn align_up(v: u64, align: u64) -> u64 {
    let mask = align.max(1) - 1;
    (v + mask) & !mask
}

fn find_memory_type(device: &Device, type_bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    // SAFETY: valid physical device owned by `device`.
    let props = unsafe {
        device
            .instance()
            .get_physical_device_memory_properties(device.physical())
    };
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(want)
    })
}

fn make_pipeline(
    dev: &ash::Device,
    layout: vk::PipelineLayout,
    words: &[u32],
    label: &str,
) -> Result<vk::Pipeline, String> {
    let mod_info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` is a spirv-val-verified module matching `layout`.
    let module = unsafe { dev.create_shader_module(&mod_info, None) }
        .map_err(|e| format!("vkCreateShaderModule ({label}): {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .layout(layout)
        .stage(stage);
    // SAFETY: module lives through pipeline creation.
    let res = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
    // SAFETY: pipeline creation consumed the module synchronously.
    unsafe { dev.destroy_shader_module(module, None) };
    match res {
        Ok(mut list) => Ok(list.pop().unwrap_or_else(vk::Pipeline::null)),
        Err((partial, e)) => {
            for p in partial {
                // SAFETY: owned partial pipeline.
                unsafe { dev.destroy_pipeline(p, None) };
            }
            Err(format!("vkCreateComputePipelines ({label}): {e}"))
        }
    }
}

fn init_state(device: &Device) -> Result<State, String> {
    if !device.extensions.push_descriptor {
        return Err("ambient: push_descriptor not available".to_owned());
    }
    let dev = device.device();
    let samp_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    // SAFETY: plain immutable nearest-clamp sampler creation.
    let sampler = unsafe { dev.create_sampler(&samp_info, None) }
        .map_err(|e| format!("ambient vkCreateSampler: {e}"))?;
    let imm_samplers = [sampler];
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .immutable_samplers(&imm_samplers),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
        .bindings(&bindings);
    // SAFETY: `bindings` outlives call; `push_descriptor` is enabled.
    let set_layout = unsafe { dev.create_descriptor_set_layout(&set_info, None) }
        .map_err(|e| format!("ambient vkCreateDescriptorSetLayout: {e}"))?;
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(size_of::<AmbientParams>() as u32)];
    let layouts = [set_layout];
    let pipe_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&layouts)
        .push_constant_ranges(&push_range);
    // SAFETY: `layouts` and `push_range` outlive call.
    let pipe_layout = unsafe { dev.create_pipeline_layout(&pipe_info, None) }
        .map_err(|e| format!("ambient vkCreatePipelineLayout: {e}"))?;

    let keep = make_pipeline(dev, pipe_layout, spv_a::KEEP_SPV, "ambient_keep")?;
    let mean = make_pipeline(dev, pipe_layout, spv_a::MEAN_SPV, "ambient_mean")?;
    let place = make_pipeline(dev, pipe_layout, spv_a::PLACE_SPV, "ambient_place")?;
    let gather = make_pipeline(dev, pipe_layout, spv_b::GATHER_SPV, "ambient_gather")?;
    let raise = make_pipeline(dev, pipe_layout, spv_raise::RAISE_SPV, "ambient_raise")?;
    let air = make_pipeline(dev, pipe_layout, spv_b::AIR_SPV, "ambient_air")?;

    let make_buf = |size: u64| -> Result<(vk::Buffer, vk::MemoryRequirements), String> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: plain buffer creation.
        let buf = unsafe { dev.create_buffer(&info, None) }
            .map_err(|e| format!("ambient vkCreateBuffer({size}): {e}"))?;
        let req = unsafe { dev.get_buffer_memory_requirements(buf) };
        Ok((buf, req))
    };
    let (cells_buf, cells_req) = make_buf(CELL_BYTES)?;
    let (points_buf, points_req) = make_buf(POINT_BYTES)?;
    let points_off = align_up(cells_req.size, points_req.alignment);
    let total_bytes = points_off + points_req.size;
    let type_bits = cells_req.memory_type_bits & points_req.memory_type_bits;
    let mem_type = find_memory_type(device, type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|| find_memory_type(device, type_bits, vk::MemoryPropertyFlags::empty()))
        .ok_or_else(|| "ambient: no compatible memory type for SSBOs".to_owned())?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(total_bytes)
        .memory_type_index(mem_type);
    // SAFETY: valid memory type and non-zero size.
    let memory = unsafe { dev.allocate_named(&alloc, "ambient") }
        .map_err(|e| format!("ambient vkAllocateMemory({total_bytes}): {e}"))?;
    // SAFETY: disjoint aligned ranges inside `memory`.
    unsafe {
        dev.bind_buffer_memory(cells_buf, memory, 0)
            .map_err(|e| format!("ambient bind cells: {e}"))?;
        dev.bind_buffer_memory(points_buf, memory, points_off)
            .map_err(|e| format!("ambient bind points: {e}"))?;
    }

    Ok(State {
        device_raw: dev.handle().as_raw(),
        sampler,
        set_layout,
        pipe_layout,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        cells_buf,
        points_buf,
        _memory: memory,
        initialized: false,
    })
}

fn compute_barrier(commands: &CommandBuffer<'_>) {
    commands.barrier(&[Barrier::Memory {
        src_access: vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
        dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
    }]);
}

/// Records one ambient fallback op outside an active rendering pass.
pub fn record(commands: &CommandBuffer<'_>, op: &AmbientOp) {
    if commands.pass_is_open() {
        return;
    }
    if op.image_view == vk::ImageView::null() || op.extent[0] == 0 || op.extent[1] == 0 {
        return;
    }
    if op.kind == AmbientKind::Resolve
        && (op.depth_view == vk::ImageView::null()
            || op.depth_extent[0] == 0
            || op.depth_extent[1] == 0)
    {
        return;
    }
    let device = commands.backend_device();
    let dev_raw = device.device().handle().as_raw();
    let mut guard = STATE.lock();
    if guard.as_ref().is_some_and(|s| s.device_raw != dev_raw) {
        *guard = None;
    }
    if guard.is_none() {
        match init_state(device) {
            Ok(st) => {
                tracing::info!(
                    cell_bytes = CELL_BYTES,
                    point_bytes = POINT_BYTES,
                    "VICTORY_AMBIENT Vulkan compute pipelines initialized"
                );
                *guard = Some(st);
            }
            Err(err) => {
                tracing::warn!(%err, "VICTORY_AMBIENT unavailable on this device");
                return;
            }
        }
    }
    let Some(st) = guard.as_mut() else {
        return;
    };
    let dev = device.device();
    let cb = commands.raw();
    // SAFETY: valid device/command buffer outside any render pass.
    if !st.initialized {
        unsafe {
            dev.cmd_fill_buffer(cb, st.cells_buf, 0, vk::WHOLE_SIZE, 0);
            dev.cmd_fill_buffer(cb, st.points_buf, 0, vk::WHOLE_SIZE, 0);
        }
        st.initialized = true;
    }

    let push = op.params.as_words();
    let cells_info = [vk::DescriptorBufferInfo::default()
        .buffer(st.cells_buf)
        .offset(0)
        .range(CELL_BYTES)];
    let points_info = [vk::DescriptorBufferInfo::default()
        .buffer(st.points_buf)
        .offset(0)
        .range(POINT_BYTES)];
    let img_info = [vk::DescriptorImageInfo::default()
        .image_view(op.image_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let depth_info = [vk::DescriptorImageInfo::default()
        .sampler(st.sampler)
        .image_view(op.depth_view)
        .image_layout(vk::ImageLayout::GENERAL)];

    compute_barrier(commands);
    // SAFETY: all views and buffers are live in GENERAL layout / device-local memory;
    // descriptor layout matches every shader's bindings.
    unsafe {
        let push_desc = |writes: &[vk::WriteDescriptorSet<'_>]| {
            dev.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, st.pipe_layout, 0, writes);
        };
        let run = |pipe: vk::Pipeline, x: u32, y: u32, z: u32| {
            commands.bind_compute_pipeline(pipe, st.pipe_layout);
            commands.push_constants(st.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            dev.cmd_dispatch(cb, x, y, z);
            compute_barrier(commands);
        };
        match op.kind {
            AmbientKind::Keep => {
                push_desc(&[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&cells_info),
                ]);
                run(st.keep, CX.div_ceil(8), CY.div_ceil(4), 1);
                run(st.mean, 1, 1, 1);
            }
            AmbientKind::Resolve => {
                push_desc(&[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&depth_info),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&cells_info),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&points_info),
                ]);
                if op.params.constant_level <= 0.0 {
                    run(st.place, CX.div_ceil(8), CY.div_ceil(4), 1);
                    run(st.gather, PX.div_ceil(8), PY.div_ceil(8), 1);
                }
                run(st.raise, op.extent[0].div_ceil(8), op.extent[1].div_ceil(8), 1);
            }
            AmbientKind::Air => {
                push_desc(&[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&cells_info),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&points_info),
                ]);
                run(
                    st.air,
                    op.extent[0].div_ceil(8),
                    op.extent[1].div_ceil(8),
                    op.extent[2].max(1).div_ceil(2),
                );
            }
        }
    }
    let _ = st.set_layout;
    let n = RECORDED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::info!(
            n,
            kind = op.name(),
            extent = ?op.extent,
            depth_extent = ?op.depth_extent,
            level = op.params.level,
            constant = op.params.constant_level,
            "VICTORY_AMBIENT pass recorded"
        );
    }
}

/// How many ambient fallback passes have been recorded so far.
pub fn recorded_count() -> u64 {
    RECORDED.load(Ordering::Relaxed)
}
