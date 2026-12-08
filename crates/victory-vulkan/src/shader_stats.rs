//! The driver's statistics of the code it compiled (`VICTORY_SHADER_STATS=1`).
//!
//! `VK_KHR_pipeline_executable_properties`: for each executable of a pipeline
//! (a stage, as the driver split it), the numbers it reports -- on NVIDIA the
//! register count, local-memory (spill) bytes, instruction count and the like.
//! This is the measurement for "near-native code": a translated program whose
//! compiled form spills, or is many times the size of the console program,
//! costs that much per invocation (`ps_light_proxy_conservative`: 2 s for one
//! draw, `target/loop/world-rel-167-ts`).
//!
//! A stats run makes whole pipelines (`VICTORY_GPL=0`): a pipeline linked from
//! libraries reports its parts as they were compiled, if at all.

use ash::vk;

use crate::device::Device;

/// The create flag that asks the driver to keep statistics, or none.
pub fn flags(device: &Device) -> vk::PipelineCreateFlags {
    if device.extensions.extras.shader_stats {
        vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

/// One statistic as text.
fn value(stat: &vk::PipelineExecutableStatisticKHR<'_>) -> String {
    // SAFETY: `format` names the union member the driver wrote.
    unsafe {
        match stat.format {
            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => (stat.value.b32 != 0).to_string(),
            vk::PipelineExecutableStatisticFormatKHR::INT64 => stat.value.i64.to_string(),
            vk::PipelineExecutableStatisticFormatKHR::UINT64 => stat.value.u64.to_string(),
            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{:.2}", stat.value.f64),
            _ => "?".to_owned(),
        }
    }
}

/// Logs every executable's statistics of `pipeline`, named `label`.
pub fn log(device: &Device, pipeline: vk::Pipeline, label: &str) {
    if !device.extensions.extras.shader_stats {
        return;
    }
    let ext = ash::khr::pipeline_executable_properties::Device::load(device.instance(), device.device());
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    // SAFETY: a pipeline this device made with `CAPTURE_STATISTICS_KHR`.
    // SAFETY: as above (the two-call form: the count, then the entries).
    let Ok(count) = (unsafe { ext.get_pipeline_executable_properties_len(&info) }) else {
        return;
    };
    let mut executables = vec![vk::PipelineExecutablePropertiesKHR::default(); count];
    // SAFETY: `executables` holds `count` default-initialised entries.
    if unsafe { ext.get_pipeline_executable_properties(&info, &mut executables) }.is_err() {
        return;
    }
    for (index, exe) in executables.iter().enumerate() {
        let at = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(index as u32);
        // SAFETY: as above, `index` is one the driver listed.
        let Ok(n) = (unsafe { ext.get_pipeline_executable_statistics_len(&at) }) else {
            continue;
        };
        let mut stats = vec![vk::PipelineExecutableStatisticKHR::default(); n];
        // SAFETY: `stats` holds `n` default-initialised entries.
        if unsafe { ext.get_pipeline_executable_statistics(&at, &mut stats) }.is_err() {
            continue;
        }
        let name = exe.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let list: Vec<String> = stats
            .iter()
            .map(|s| {
                let n = s.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                format!("{n}={}", value(s))
            })
            .collect();
        tracing::info!(pipeline = label, executable = %name, stats = %list.join(", "), "shader stats");
    }
}
