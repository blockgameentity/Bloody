//! Export and store publication for `VK_KHR_pipeline_binary`.
//!
//! A pipeline created with `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR` can have
//! its driver binary extracted via `vkCreatePipelineBinariesKHR` +
//! `vkGetPipelineBinaryDataKHR` and stored in `BinaryStore`. Captured data held
//! on the `VkPipeline` is always released via `vkReleaseCapturedPipelineDataKHR`.

use std::ffi::c_void;

use ash::vk;

use super::{Description, Shared, key_for, shared};
use crate::device::{Device, ShaderModule};
use crate::pipeline::{Layout, Stage};

/// Adds `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR` to `flags` for a pipeline
/// whose driver binary will be exported after creation.
pub fn capture_flags(flags: vk::PipelineCreateFlags) -> vk::PipelineCreateFlags2 {
    vk::PipelineCreateFlags2::from_raw(u64::from(flags.as_raw()))
        | vk::PipelineCreateFlags2::CAPTURE_DATA_KHR
}

/// Exports the driver binary of `pipeline` (must have been created with
/// `CAPTURE_DATA_KHR`), publishes it under `description`, and always releases
/// captured data on `pipeline`.
///
/// Returns `Ok(true)` if a new binary was written, `Ok(false)` if binaries are
/// disabled/unsupported or an entry already existed in the store.
pub fn publish(
    device: &Device,
    description: &Description,
    pipeline: vk::Pipeline,
) -> Result<bool, String> {
    let Some(shared) = shared(device) else {
        return Ok(false);
    };
    let translation = description.translation();
    let desc_bytes = description.bytes();
    let name = key_for(&translation, &desc_bytes);
    let already_stored = shared.store.contains(&shared.driver, &name, &desc_bytes);
    publish_with_bytes(
        already_stored,
        || export_bytes(device, shared, pipeline),
        |bytes| {
            shared
                .store
                .publish(&shared.driver, &name, &desc_bytes, bytes)
                .map(|_| ())
                .map_err(|e| format!("{e}"))
        },
        || release_captured_data(device, shared, pipeline),
    )
}

/// Compiles `module` as a capture-enabled compute pipeline and publishes its
/// binary when `VICTORY_PIPELINE_BINARIES=1` and not already in the store.
///
/// Skips compilation and returns `Ok(false)` when binaries are inactive or the
/// store already holds an entry for `(layout, module)`.
pub fn publish_compute(
    device: &Device,
    layout: &Layout,
    module: &ShaderModule,
    cache: vk::PipelineCache,
) -> Result<bool, String> {
    let Some(shared) = shared(device) else {
        return Ok(false);
    };
    let description = Description::compute(layout, module);
    let translation = description.translation();
    let desc_bytes = description.bytes();
    let name = key_for(&translation, &desc_bytes);
    if shared.store.contains(&shared.driver, &name, &desc_bytes) {
        return Ok(false);
    }
    let stage = Stage {
        stage: vk::ShaderStageFlags::COMPUTE,
        module,
    };
    let mut inline_module = module
        .inline_code()
        .map(|code| vk::ShaderModuleCreateInfo::default().code(code));
    let mut stage_info = stage.info();
    if let Some(ref mut smci) = inline_module {
        stage_info.p_next = std::ptr::from_mut(smci).cast::<c_void>();
    }
    let mut flags2 = vk::PipelineCreateFlags2CreateInfo::default()
        .flags(capture_flags(vk::PipelineCreateFlags::empty()));
    let mut robust = vk::PipelineRobustnessCreateInfo::default()
        .storage_buffers(vk::PipelineRobustnessBufferBehavior::ROBUST_BUFFER_ACCESS_2)
        .uniform_buffers(vk::PipelineRobustnessBufferBehavior::ROBUST_BUFFER_ACCESS_2)
        .vertex_inputs(vk::PipelineRobustnessBufferBehavior::DEVICE_DEFAULT)
        .images(vk::PipelineRobustnessImageBehavior::DEVICE_DEFAULT);
    let mut p_next = std::ptr::from_mut(&mut flags2).cast::<c_void>();
    if device.extensions.pipeline_robustness && device.extensions.robustness2 {
        robust.p_next = p_next;
        p_next = std::ptr::from_mut(&mut robust).cast::<c_void>();
    }
    let mut info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(layout.handle());
    info.p_next = p_next;
    // SAFETY: `stage_info`, `flags2`, and `robust` outlive the call; `layout`
    // and `cache` belong to `device`.
    let pipelines = unsafe {
        device
            .device()
            .create_compute_pipelines(cache, &[info], None)
    }
    .map_err(|(_, e)| format!("vkCreateComputePipelines (capture): {e}"))?;
    let Some(&pipeline) = pipelines.first() else {
        return Err("vkCreateComputePipelines (capture) made nothing".to_owned());
    };
    let result = publish(device, &description, pipeline);
    // SAFETY: `pipeline` was just created above and has no external borrowers.
    unsafe { device.device().destroy_pipeline(pipeline, None) };
    result
}

/// Device-independent publication seam: skips export if already present,
/// rejects empty payloads, and always calls `release` after accessing the
/// pipeline.
pub(super) fn publish_with_bytes(
    already_stored: bool,
    export: impl FnOnce() -> Result<Vec<u8>, String>,
    store_publish: impl FnOnce(&[u8]) -> Result<(), String>,
    release: impl FnOnce(),
) -> Result<bool, String> {
    if already_stored {
        release();
        return Ok(false);
    }
    let exported = export();
    release();
    let bytes = exported?;
    if bytes.is_empty() {
        return Err("pipeline binary export produced 0 bytes".to_owned());
    }
    store_publish(&bytes)?;
    Ok(true)
}

/// Extracts the single binary payload from a capture-enabled `VkPipeline`.
fn export_bytes(
    device: &Device,
    shared: &Shared,
    pipeline: vk::Pipeline,
) -> Result<Vec<u8>, String> {
    let dev = device.device().handle();
    let creating = vk::PipelineBinaryCreateInfoKHR::default().pipeline(pipeline);
    let mut count_info = vk::PipelineBinaryHandlesInfoKHR::default();
    // SAFETY: `creating` and `count_info` live across the call; passing null
    // `p_pipeline_binaries` queries `pipeline_binary_count`.
    let result = unsafe {
        (shared.api.fp().create_pipeline_binaries_khr)(
            dev,
            &creating,
            std::ptr::null(),
            &mut count_info,
        )
    };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkCreatePipelineBinariesKHR (count): {result}"));
    }
    if count_info.pipeline_binary_count == 0 {
        return Err("vkCreatePipelineBinariesKHR returned 0 binaries".to_owned());
    }
    let mut handles = vec![vk::PipelineBinaryKHR::null(); count_info.pipeline_binary_count as usize];
    let mut guard = HandlesGuard {
        dev,
        api: &shared.api,
        handles: &mut handles,
    };
    let count = {
        let mut output = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(guard.handles);
        // SAFETY: `handles` has space for `count_info.pipeline_binary_count` handles.
        let result = unsafe {
            (shared.api.fp().create_pipeline_binaries_khr)(
                dev,
                &creating,
                std::ptr::null(),
                &mut output,
            )
        };
        if result != vk::Result::SUCCESS {
            return Err(format!("vkCreatePipelineBinariesKHR (export): {result}"));
        }
        output.pipeline_binary_count
    };
    let binary = guard.handles[0];
    if count != 1 || binary == vk::PipelineBinaryKHR::null() {
        return Err(format!(
            "vkCreatePipelineBinariesKHR returned {count} binaries (expected 1)"
        ));
    }
    let data_info = vk::PipelineBinaryDataInfoKHR::default().pipeline_binary(binary);
    let mut key = vk::PipelineBinaryKeyKHR::default();
    let mut size = 0usize;
    // SAFETY: passing null `p_pipeline_binary_data` queries the byte length.
    let result = unsafe {
        (shared.api.fp().get_pipeline_binary_data_khr)(
            dev,
            &data_info,
            &mut key,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineBinaryDataKHR (size): {result}"));
    }
    if size == 0 {
        return Err("vkGetPipelineBinaryDataKHR returned 0 bytes".to_owned());
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: `bytes` has capacity `size` and outlives the call.
    let result = unsafe {
        (shared.api.fp().get_pipeline_binary_data_khr)(
            dev,
            &data_info,
            &mut key,
            &mut size,
            bytes.as_mut_ptr().cast::<c_void>(),
        )
    };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineBinaryDataKHR (data): {result}"));
    }
    bytes.truncate(size);
    Ok(bytes)
}

fn release_captured_data(device: &Device, shared: &Shared, pipeline: vk::Pipeline) {
    let info = vk::ReleaseCapturedPipelineDataInfoKHR::default().pipeline(pipeline);
    // SAFETY: `pipeline` belongs to `device` and is valid for the call.
    let result = unsafe {
        (shared.api.fp().release_captured_pipeline_data_khr)(
            device.device().handle(),
            &info,
            std::ptr::null(),
        )
    };
    if result != vk::Result::SUCCESS {
        tracing::debug!(?result, "vkReleaseCapturedPipelineDataKHR returned non-success");
    }
}

struct HandlesGuard<'a> {
    dev: vk::Device,
    api: &'a ash::khr::pipeline_binary::Device,
    handles: &'a mut [vk::PipelineBinaryKHR],
}

impl Drop for HandlesGuard<'_> {
    fn drop(&mut self) {
        for &handle in self.handles.iter() {
            if handle != vk::PipelineBinaryKHR::null() {
                // SAFETY: each non-null handle was returned by `create_pipeline_binaries_khr`.
                unsafe {
                    (self.api.fp().destroy_pipeline_binary_khr)(self.dev, handle, std::ptr::null());
                }
            }
        }
    }
}
