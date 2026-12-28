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
    /// The device cannot ask (no `pipelineCreationCacheControl` and no
    /// pipeline binary store): compile as before. With the binary store
    /// (`VICTORY_PIPELINE_STORE=binary`) the probe asks the store alone.
    Unsupported,
}

/// Whether [`Pipeline::compute_cached`] can ask the driver at all.
pub fn probe_supported(device: &Device) -> bool {
    device.extensions.pipeline_creation_cache_control || crate::pipeline_binary::active(device)
}

/// A create's failure: the text callers log, and the driver's code when the
/// driver answered one.
struct Failed {
    why: String,
    code: Option<vk::Result>,
}

impl Pipeline {
    /// Every `Pipeline` is made here: counted by kind with the bytes of the binary it was
    /// imported from (`pipeline_binary::take_import_bytes`, set by the create just before).
    pub(crate) fn new(
        device: &Device,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        point: vk::PipelineBindPoint,
        kind: crate::pipeline_live::LiveKind,
    ) -> Pipeline {
        let binary_bytes = crate::pipeline_binary::take_import_bytes();
        crate::pipeline_live::note_made(pipeline, kind, binary_bytes);
        Pipeline {
            device: crate::device::DeviceTable::of(device.device()),
            pipeline,
            layout,
            point,
            first_set: PARAMETERS_SET,
            kind,
            binary_bytes,
            gone: std::sync::atomic::AtomicBool::new(false),
            is_mesh: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// What it is, for the live counts.
    pub fn kind(&self) -> crate::pipeline_live::LiveKind {
        self.kind
    }

    /// Destroys the driver object now, before the last owner lets go (a superseded fast link,
    /// once no submission can name it). The handle must never be bound again: a bind of it goes
    /// through [`crate::pipeline_live::redirect`]. Idempotent; the drop then does nothing.
    pub fn destroy_early(&self) {
        if self.gone.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        crate::desc_heap::pipeline::unregister(self.pipeline);
        crate::wg_fold::forget(self.pipeline);
        if self.is_mesh.swap(false, std::sync::atomic::Ordering::AcqRel) {
            super::unregister_mesh_pipeline(self.pipeline);
        }
        crate::pipeline_live::note_destroyed(self.kind, self.binary_bytes);
        // SAFETY: this object created the pipeline on this device, and `gone` made this the one
        // destroy; the caller says no submission names it.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }

    /// A heap-form compute pipeline (`VICTORY_DESC_HEAP`): no layout, the block
    /// by push data, Sets 1 and 2 mapped into the heap's reserved region.
    pub fn compute_heap(device: &Device, module: &ShaderModule) -> Result<Pipeline, String> {
        let _ = crate::pipeline_binary::take_import_bytes();
        let raw = device.device().clone();
        let pipeline = crate::desc_heap::pipeline::make_raw_inline(&raw, module.handle(), module.inline_code())?;
        crate::desc_heap::pipeline::register(pipeline);
        Ok(Pipeline::new(
            device,
            pipeline,
            vk::PipelineLayout::null(),
            vk::PipelineBindPoint::COMPUTE,
            crate::pipeline_live::LiveKind::Compute,
        ))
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

    /// [`Pipeline::compute`] with no pipeline cache: the driver compiles it now (offline measurement,
    /// `victory shader-stats`).
    pub fn compute_uncached(device: &Device, layout: &Layout, module: &ShaderModule) -> Result<Pipeline, String> {
        Self::compute(device, layout, module, vk::PipelineCache::null())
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
    let binaries = crate::pipeline_binary::active(device);
    let probe = extra.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED);
    let created = if binaries {
        // The pipeline store (`crate::pipeline_binary`). The cache-only probe
        // asks the store alone: a binary there is a create without a compile,
        // and no binary may be combined with FAIL_ON_PIPELINE_COMPILE_REQUIRED
        // (VUID-vkCreateComputePipelines-binaryCount-09622).
        info.flags &= !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let flags = info.flags;
        let pipeline_create = vk::PipelineCreateInfoKHR {
            p_next: std::ptr::from_ref(&info).cast::<std::ffi::c_void>().cast_mut(),
            ..Default::default()
        };
        let mut chained = info;
        let make = |p_next: *const std::ffi::c_void, cached: bool| {
            chained.p_next = p_next;
            let cache = if cached { cache } else { vk::PipelineCache::null() };
            // SAFETY: the stage borrows a live module, the layout was
            // made by this device, and the cache belongs to it.
            unsafe { raw.create_compute_pipelines(cache, &[chained], None) }
                .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
        };
        if probe {
            match crate::pipeline_binary::from_store_only(device, &pipeline_create, original_p_next, make) {
                Ok(Some(pipelines)) => Ok(pipelines),
                Ok(None) => Err(Failed {
                    why: "not in the pipeline binary store".to_owned(),
                    code: Some(vk::Result::PIPELINE_COMPILE_REQUIRED),
                }),
                Err(why) => Err(Failed { why, code: None }),
            }
        } else {
            crate::pipeline_binary::create(device, &pipeline_create, flags, original_p_next, make)
                .map_err(|why| Failed { why, code: None })
        }
    } else {
        // SAFETY: the stage borrows a live module, the layout was
        // made by this device, and the cache belongs to it. A
        // `PIPELINE_COMPILE_REQUIRED` answer leaves the handle null.
        unsafe { raw.create_compute_pipelines(cache, &[info], None) }.map_err(failed)
    };
    let pipelines = created?;
    match pipelines.first() {
        Some(pipeline) if *pipeline != vk::Pipeline::null() => {
            // `VICTORY_DISPATCH_BARRIERS=exact` asks what a pipeline may write.
            crate::indirect_clamp::writes::register(vk::Handle::as_raw(*pipeline), module.code());
            Ok(Pipeline::new(
                device,
                *pipeline,
                layout.handle(),
                vk::PipelineBindPoint::COMPUTE,
                crate::pipeline_live::LiveKind::Compute,
            ))
        }
        _ => Err(Failed { why: "vkCreateComputePipelines made nothing".to_owned(), code: None }),
    }
}
