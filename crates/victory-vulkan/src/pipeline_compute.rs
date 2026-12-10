//! Compute pipelines from one module, and the cache-only probe a giant
//! compile tries first.
//!
//! A world load queued 200+ giant (> 1 MiB SPIR-V) compute pipelines behind
//! three compile permits, cold compiles taking 28-60 s each, while most of
//! them were already in the driver's cache (`CS_RaytracingResolve`
//! `59b962889ac5b4bf`: 28 of 39 builds over past runs under 1 s). Core 1.3
//! `pipelineCreationCacheControl` lets a create ask the driver to answer from
//! its cache only: `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`
//! returns `VK_PIPELINE_COMPILE_REQUIRED` (and no pipeline) instead of
//! compiling. [`Pipeline::compute_cached`] is that probe; only a miss needs
//! the slow path.

use ash::vk;

use super::{Layout, PARAMETERS_SET, Pipeline, Stage};
use crate::device::{Device, ShaderModule};

/// What a cache-only create answered.
pub enum Probe {
    /// The driver had it: the pipeline, made without a compile.
    Hit(Pipeline),
    /// `VK_PIPELINE_COMPILE_REQUIRED`: not in any cache the driver reads.
    Miss,
    /// The device cannot ask (no `pipelineCreationCacheControl`, or pipeline
    /// binaries are in use and own the create): compile as before.
    Unsupported,
}

/// Whether [`Pipeline::compute_cached`] can ask the driver at all.
pub fn probe_supported(device: &Device) -> bool {
    device.extensions.pipeline_creation_cache_control && !crate::pipeline_binary::active(device)
}

/// A create's failure: the text callers log, and the driver's code when the
/// driver answered one.
struct Failed {
    why: String,
    code: Option<vk::Result>,
}

impl Pipeline {
    /// A heap-form compute pipeline (`VICTORY_DESC_HEAP`): no layout, the block
    /// by push data, Sets 1 and 2 mapped into the heap's reserved region.
    pub fn compute_heap(device: &Device, module: &ShaderModule) -> Result<Pipeline, String> {
        let raw = device.device().clone();
        let pipeline = crate::desc_heap::pipeline::make_raw_inline(&raw, module.handle(), module.inline_code())?;
        crate::desc_heap::pipeline::register(pipeline);
        Ok(Pipeline {
            device: raw,
            pipeline,
            layout: vk::PipelineLayout::null(),
            point: vk::PipelineBindPoint::COMPUTE,
            first_set: PARAMETERS_SET,
        })
    }

    /// A compute pipeline from one module.
    ///
    /// `cache` is the run's pipeline cache ([`crate::cache::Cache`]): the
    /// driver's compiled code outlives the process through it, so a title's
    /// tens of thousands of pipelines cost their first run once. Pass
    /// `vk::PipelineCache::null()` for a run that wants none.
    pub fn compute(
        device: &Device,
        layout: &Layout,
        module: &ShaderModule,
        cache: vk::PipelineCache,
    ) -> Result<Pipeline, String> {
        create(device, layout, module, cache, vk::PipelineCreateFlags::empty()).map_err(|f| f.why)
    }

    /// The same pipeline as [`Pipeline::compute`] (same create info, plus
    /// `FAIL_ON_PIPELINE_COMPILE_REQUIRED`), only if the driver can make it
    /// without compiling: from `cache` or its own disk cache.
    pub fn compute_cached(
        device: &Device,
        layout: &Layout,
        module: &ShaderModule,
        cache: vk::PipelineCache,
    ) -> Result<Probe, String> {
        if !probe_supported(device) {
            return Ok(Probe::Unsupported);
        }
        let flag = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        match create(device, layout, module, cache, flag) {
            Ok(pipeline) => Ok(Probe::Hit(pipeline)),
            Err(Failed { code: Some(vk::Result::PIPELINE_COMPILE_REQUIRED), .. }) => Ok(Probe::Miss),
            Err(f) => Err(f.why),
        }
    }
}

fn create(
    device: &Device,
    layout: &Layout,
    module: &ShaderModule,
    cache: vk::PipelineCache,
    extra: vk::PipelineCreateFlags,
) -> Result<Pipeline, Failed> {
    let stage = Stage { stage: vk::ShaderStageFlags::COMPUTE, module };
    let mut inline_module = module.inline_code().map(|code| vk::ShaderModuleCreateInfo::default().code(code));
    let mut stage_info = stage.info();
    if let Some(ref mut smci) = inline_module {
        stage_info.p_next = std::ptr::from_mut(smci).cast::<std::ffi::c_void>();
    }
    let mut info = vk::ComputePipelineCreateInfo::default()
        .flags(layout.pipeline_create_flags() | crate::shader_stats::flags(device) | extra)
        .stage(stage_info)
        .layout(layout.handle());
    // Vulkan 1.4 `pipelineRobustness`: a title compute pass is the one
    // place this backend runs title code that writes through descriptors
    // with nothing drawn to show it went wrong, so its buffer accesses are
    // bounds-checked per pipeline (`robustBufferAccess2`, which the
    // device has when `robustness2` is on) without asking every graphics
    // pipeline to pay for it.
    let mut robust = vk::PipelineRobustnessCreateInfo::default()
        .storage_buffers(vk::PipelineRobustnessBufferBehavior::ROBUST_BUFFER_ACCESS_2)
        .uniform_buffers(vk::PipelineRobustnessBufferBehavior::ROBUST_BUFFER_ACCESS_2)
        .vertex_inputs(vk::PipelineRobustnessBufferBehavior::DEVICE_DEFAULT)
        .images(vk::PipelineRobustnessImageBehavior::DEVICE_DEFAULT);
    if device.extensions.pipeline_robustness && device.extensions.robustness2 {
        info.p_next = std::ptr::from_mut(&mut robust).cast::<std::ffi::c_void>();
    }
    let raw = device.device().clone();
    let original_p_next = info.p_next;
    let failed = |(_, e): (Vec<vk::Pipeline>, vk::Result)| Failed {
        why: format!("vkCreateComputePipelines: {e}"),
        code: Some(e),
    };
    let created = if extra.is_empty() && crate::pipeline_binary::active(device) {
        let description = crate::pipeline_binary::Description::compute(layout, module);
        let mut pipeline_create = vk::PipelineCreateInfoKHR::default();
        pipeline_create.p_next = std::ptr::from_mut(&mut info).cast::<std::ffi::c_void>();
        crate::pipeline_binary::create(device, &description, &pipeline_create, original_p_next, |p_next| {
            info.p_next = p_next;
            // SAFETY: the stage borrows a live module, the layout was
            // made by this device, and the cache belongs to it.
            unsafe { raw.create_compute_pipelines(cache, &[info], None) }
                .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
        })
        .map_err(|why| Failed { why, code: None })
    } else {
        // SAFETY: the stage borrows a live module, the layout was
        // made by this device, and the cache belongs to it. A
        // `PIPELINE_COMPILE_REQUIRED` answer leaves the handle null.
        unsafe { raw.create_compute_pipelines(cache, &[info], None) }.map_err(failed)
    };
    let pipelines = created?;
    match pipelines.first() {
        Some(pipeline) if *pipeline != vk::Pipeline::null() => Ok(Pipeline {
            device: device.device().clone(),
            pipeline: *pipeline,
            layout: layout.handle(),
            point: vk::PipelineBindPoint::COMPUTE,
            first_set: PARAMETERS_SET,
        }),
        _ => Err(Failed { why: "vkCreateComputePipelines made nothing".to_owned(), code: None }),
    }
}
