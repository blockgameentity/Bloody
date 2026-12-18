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
//! A line keeps the driver's own `stats=` text and adds `stages=` (the exact
//! `VkShaderStageFlags` of the executable, not a guess from its name) and the
//! decoded counters `regs`, `binary_b`, `stack_b`, `local_b` (the NVIDIA offset
//! removed), `scratch_b`, `shared_b`, `vgprs`, `sgprs`, `spilled_vgprs`,
//! `spilled_sgprs`, each only when the driver gave it. `stack_b` > 0 means a
//! call that was not inlined; `local_b` alone is not proof of a spill.
//!
//! A stats run makes whole pipelines (`VICTORY_GPL=0`): a pipeline linked from
//! libraries reports its parts as they were compiled, if at all.

mod summary;

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::Device;
use summary::{stage_names, Counters, Value};

/// Pipelines whose statistics could not be read, or that listed none.
static MISSED: AtomicU64 = AtomicU64::new(0);

/// A pipeline that gave no statistics, told at the 1st, 2nd, 4th... miss so a
/// run that wanted them says why `shader stats` lines are absent.
fn missed(label: &str, why: &str) {
    let n = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            pipeline = label,
            why,
            misses = n,
            "shader stats unavailable"
        );
    }
}

/// The create flag that asks the driver to keep statistics, or none.
pub fn flags(device: &Device) -> vk::PipelineCreateFlags {
    if device.extensions.extras.shader_stats {
        let mut f = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        if std::env::var_os("VICTORY_SASS_DUMP").is_some() {
            f |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
        }
        f
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

/// One statistic's value, by the format the driver named.
fn value_of(stat: &vk::PipelineExecutableStatisticKHR<'_>) -> Value {
    // SAFETY: `format` names the union member the driver wrote.
    unsafe {
        match stat.format {
            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => Value::Bool(stat.value.b32 != 0),
            vk::PipelineExecutableStatisticFormatKHR::INT64 => Value::Int(stat.value.i64),
            vk::PipelineExecutableStatisticFormatKHR::UINT64 => Value::Uint(stat.value.u64),
            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => Value::Float(stat.value.f64),
            _ => Value::Unknown,
        }
    }
}

/// Logs every executable's statistics of `pipeline`, named `label`.
pub fn log(device: &Device, pipeline: vk::Pipeline, label: &str) {
    let Some(ext) = &device.executable_info else { return };
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    // SAFETY: a pipeline this device made with `CAPTURE_STATISTICS_KHR`
    // (the two-call form: the count, then the entries).
    let count = match unsafe { ext.get_pipeline_executable_properties_len(&info) } {
        Ok(0) => return missed(label, "the driver lists no executables"),
        Ok(n) => n,
        Err(_) => return missed(label, "executable count refused"),
    };
    let mut executables = vec![vk::PipelineExecutablePropertiesKHR::default(); count];
    // SAFETY: `executables` holds `count` default-initialised entries.
    if unsafe { ext.get_pipeline_executable_properties(&info, &mut executables) }.is_err() {
        return missed(label, "executable properties refused");
    }
    let mut stats = Vec::new();
    let mut list = String::new();
    let mut values = Vec::new();
    for (index, exe) in executables.iter().enumerate() {
        let at = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(index as u32);
        // SAFETY: as above, `index` is one the driver listed.
        let Ok(n) = (unsafe { ext.get_pipeline_executable_statistics_len(&at) }) else {
            missed(label, "statistics count refused");
            continue;
        };
        stats.clear();
        stats.resize(n, vk::PipelineExecutableStatisticKHR::default());
        // SAFETY: `stats` holds `n` default-initialised entries.
        if unsafe { ext.get_pipeline_executable_statistics(&at, &mut stats) }.is_err() {
            missed(label, "statistics refused");
            continue;
        }
        let name = exe.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        list.clear();
        values.clear();
        for stat in &stats {
            if !list.is_empty() {
                list.push_str(", ");
            }
            let key = stat
                .name_as_c_str()
                .map(|k| k.to_string_lossy().into_owned())
                .unwrap_or_default();
            let value = value_of(stat);
            let _ = write!(list, "{key}={value}");
            values.push((key, value));
        }
        let c = Counters::from_stats(values.iter().map(|(k, v)| (k.as_str(), *v)));
        tracing::info!(
            pipeline = label,
            executable = %name,
            stats = %list,
            exec_index = index,
            subgroup = exe.subgroup_size,
            stages = %stage_names(exe.stages.as_raw()),
            regs = c.regs,
            binary_b = c.binary,
            stack_b = c.stack,
            local_b = c.local,
            scratch_b = c.scratch,
            shared_b = c.shared,
            vgprs = c.vgprs,
            sgprs = c.sgprs,
            spilled_vgprs = c.spilled_vgprs,
            spilled_sgprs = c.spilled_sgprs,
            "shader stats"
        );
        dump_representations(ext, pipeline, index as u32, &name, label);
    }
}

/// `VICTORY_SASS_DUMP=<dir>`: writes each executable's internal representations
/// (NVIDIA: the compiled binary, `nvdisasm`-able when it is a cubin, and text
/// forms) as `<dir>/<label>.<executable>.<n>.<name>`; characters outside
/// `[A-Za-z0-9-]` in names become `_`.
fn dump_representations(
    ext: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
    index: u32,
    exe: &str,
    label: &str,
) {
    let Some(dir) = std::env::var_os("VICTORY_SASS_DUMP") else {
        return;
    };
    let at = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(index);
    // SAFETY: the two-call form; the first call fills names and sizes.
    let Ok(n) = (unsafe { ext.get_pipeline_executable_internal_representations_len(&at) }) else {
        return;
    };
    let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); n];
    // SAFETY: `reps` holds `n` default entries; `p_data` is null so only sizes come back.
    if unsafe { ext.get_pipeline_executable_internal_representations(&at, &mut reps) }.is_err() {
        return;
    }
    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
    for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
        r.p_data = b.as_mut_ptr().cast();
    }
    // SAFETY: each `p_data` points at a buffer of its `data_size`.
    if unsafe { ext.get_pipeline_executable_internal_representations(&at, &mut reps) }.is_err() {
        return;
    }
    let clean = |s: &str| {
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>()
    };
    let label = clean(&label.chars().take(150).collect::<String>());
    let _ = std::fs::create_dir_all(&dir);
    for (i, (r, b)) in reps.iter().zip(&bufs).enumerate() {
        let name = r.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let path = std::path::Path::new(&dir).join(format!("{label}.{exe}.{i}.{}", clean(&name)));
        let _ = std::fs::write(path, &b[..r.data_size.min(b.len())]);
    }
}
