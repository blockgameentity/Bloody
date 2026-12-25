//! The clamp's compute pipelines: a layout with one push range, and a module on it.

use ash::vk;

use super::table::{self, TABLE_PUSH_BYTES};
use crate::device::Device;

/// A layout with one compute push range of `bytes`.
pub(super) fn push_layout(device: &Device, bytes: u32) -> Result<vk::PipelineLayout, String> {
    let range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(bytes)];
    let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
    // SAFETY: `range` outlives the call.
    unsafe { device.device().create_pipeline_layout(&info, None) }
        .map_err(|e| format!("vkCreatePipelineLayout: {e}"))
}

/// The table form, when it is on and the device takes its push block.
pub(super) fn table_pipeline(device: &Device) -> Option<(vk::PipelineLayout, vk::Pipeline)> {
    if !table::enabled() {
        return None;
    }
    // SAFETY: a plain property query on the device's own adapter.
    let max = unsafe { device.instance().get_physical_device_properties(device.physical()) }
        .limits
        .max_push_constants_size;
    if max < TABLE_PUSH_BYTES {
        tracing::info!(max, "indirect clamp: push constants too small for a range table");
        return None;
    }
    push_layout(device, TABLE_PUSH_BYTES)
        .and_then(|layout| Ok((layout, pipeline(device, super::table_shader::SPIRV, layout)?)))
        .inspect_err(|why| tracing::warn!(%why, "indirect clamp: no range-table shader, one dispatch a range"))
        .ok()
}

/// The extended upload-ring table form (`VICTORY_CLAMP_BIG_TABLE`).
pub(super) fn big_table_pipeline(device: &Device) -> Option<(vk::PipelineLayout, vk::Pipeline)> {
    if !super::big_table::enabled() {
        return None;
    }
    let need = super::big_table::PUSH_BYTES;
    // SAFETY: a plain property query on the device's own adapter.
    let max = unsafe { device.instance().get_physical_device_properties(device.physical()) }
        .limits
        .max_push_constants_size;
    if max < need {
        tracing::info!(max, need, "indirect clamp: push constants too small for big range table");
        return None;
    }
    push_layout(device, need)
        .and_then(|layout| Ok((layout, pipeline(device, super::big_table_shader::SPIRV, layout)?)))
        .inspect_err(|why| tracing::warn!(%why, "indirect clamp: no big range-table shader, using 13-slot table"))
        .ok()
}

/// A compute pipeline of `spirv` on `layout`.
pub(super) fn pipeline(device: &Device, spirv: &[u32], layout: vk::PipelineLayout) -> Result<vk::Pipeline, String> {
    let raw = device.device();
    let info = vk::ShaderModuleCreateInfo::default().code(spirv);
    // SAFETY: the clamp modules are spirv-val checked (tests).
    let module = unsafe { raw.create_shader_module(&info, None) }
        .map_err(|e| format!("vkCreateShaderModule: {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: the module and layout were made on this device.
    let made = unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None) };
    // SAFETY: a module is not needed once the pipeline exists (or failed).
    unsafe { raw.destroy_shader_module(module, None) };
    made.map(|p| p[0]).map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
}
