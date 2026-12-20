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
pub mod table;

use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::Device;
pub use summary::{Counters, NVIDIA_LOCAL_BIAS, Value, local_bytes, stage_names};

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

/// One internal representation of an executable (`VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR`).
/// NVIDIA: the compiled binary and text forms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Representation {
    pub name: String,
    pub description: String,
    /// The driver says the bytes are NUL-terminated text.
    pub is_text: bool,
    pub data: Vec<u8>,
}

impl Representation {
    /// The bytes as text when they are (a trailing NUL dropped).
    pub fn text(&self) -> Option<String> {
        if !self.is_text {
            return None;
        }
        let end = self.data.iter().position(|b| *b == 0).unwrap_or(self.data.len());
        Some(String::from_utf8_lossy(&self.data[..end]).into_owned())
    }
}

/// What the driver says of one executable of a pipeline.
#[derive(Clone, Debug, Default)]
pub struct ExecutableStats {
    pub index: u32,
    /// The driver's own label (`CS`, `FS`, ...).
    pub name: String,
    pub subgroup: u32,
    /// `VkShaderStageFlags` bits.
    pub stages: u32,
    /// Every statistic by the driver's name.
    pub stats: Vec<(String, Value)>,
    pub counters: Counters,
    /// Only when asked for (and the pipeline was created to capture them).
    pub representations: Vec<Representation>,
}

/// The executables of `pipeline`, which must have been created with
/// `CAPTURE_STATISTICS_KHR` ([`flags`]). `Err` names why the driver listed
/// none; `.1` lists the executables it listed but would not give statistics for.
pub fn collect(
    device: &Device,
    pipeline: vk::Pipeline,
    representations: bool,
) -> Result<(Vec<ExecutableStats>, Vec<&'static str>), &'static str> {
    let Some(ext) = &device.executable_info else { return Err("VK_KHR_pipeline_executable_properties is not enabled (VICTORY_SHADER_STATS=1)") };
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    // SAFETY: a pipeline this device made with `CAPTURE_STATISTICS_KHR`
    // (the two-call form: the count, then the entries).
    let count = match unsafe { ext.get_pipeline_executable_properties_len(&info) } {
        Ok(0) => return Err("the driver lists no executables"),
        Ok(n) => n,
        Err(_) => return Err("executable count refused"),
    };
    let mut executables = vec![vk::PipelineExecutablePropertiesKHR::default(); count];
    // SAFETY: `executables` holds `count` default-initialised entries.
    if unsafe { ext.get_pipeline_executable_properties(&info, &mut executables) }.is_err() {
        return Err("executable properties refused");
    }
    let (mut out, mut errors) = (Vec::new(), Vec::new());
    let mut stats = Vec::new();
    for (index, exe) in executables.iter().enumerate() {
        let at = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(index as u32);
        // SAFETY: as above, `index` is one the driver listed.
        let Ok(n) = (unsafe { ext.get_pipeline_executable_statistics_len(&at) }) else {
            errors.push("statistics count refused");
            continue;
        };
        stats.clear();
        stats.resize(n, vk::PipelineExecutableStatisticKHR::default());
        // SAFETY: `stats` holds `n` default-initialised entries.
        if unsafe { ext.get_pipeline_executable_statistics(&at, &mut stats) }.is_err() {
            errors.push("statistics refused");
            continue;
        }
        let values: Vec<(String, Value)> = stats
            .iter()
            .map(|stat| {
                let key = stat.name_as_c_str().map(|k| k.to_string_lossy().into_owned()).unwrap_or_default();
                (key, value_of(stat))
            })
            .collect();
        let counters = Counters::from_stats(values.iter().map(|(k, v)| (k.as_str(), *v)));
        out.push(ExecutableStats {
            index: index as u32,
            name: exe.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default(),
            subgroup: exe.subgroup_size,
            stages: exe.stages.as_raw(),
            stats: values,
            counters,
            representations: if representations { read_representations(ext, pipeline, index as u32) } else { Vec::new() },
        });
    }
    Ok((out, errors))
}

/// Receives every pipeline [`log`] sees, with the label it was made under:
/// how an offline tool collects the statistics of pipelines made by the
/// runtime's own paths (`victory shader-stats --graphics`).
type Sink = Box<dyn Fn(&str, &[ExecutableStats]) + Send + Sync>;
static SINK: OnceLock<Sink> = OnceLock::new();

/// Installs the sink (once per process; a second call is ignored).
pub fn set_sink(sink: impl Fn(&str, &[ExecutableStats]) + Send + Sync + 'static) {
    let _ = SINK.set(Box::new(sink));
}

/// Logs every executable's statistics of `pipeline`, named `label`.
pub fn log(device: &Device, pipeline: vk::Pipeline, label: &str) {
    let (executables, errors) = match collect(device, pipeline, false) {
        Ok(found) => found,
        Err(why) => return missed(label, why),
    };
    for why in errors {
        missed(label, why);
    }
    if let Some(sink) = SINK.get() {
        sink(label, &executables);
    }
    let mut list = String::new();
    for e in &executables {
        list.clear();
        for (key, value) in &e.stats {
            if !list.is_empty() {
                list.push_str(", ");
            }
            let _ = write!(list, "{key}={value}");
        }
        let c = &e.counters;
        tracing::info!(
            pipeline = label,
            executable = %e.name,
            stats = %list,
            exec_index = e.index,
            subgroup = e.subgroup,
            stages = %stage_names(e.stages),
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
        dump_representations(device, pipeline, e.index, &e.name, label);
    }
}

/// The internal representations of executable `index` (none when the pipeline
/// did not capture them or the driver refuses).
fn read_representations(
    ext: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
    index: u32,
) -> Vec<Representation> {
    let at = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(index);
    // SAFETY: the two-call form; the first call fills names and sizes.
    let Ok(n) = (unsafe { ext.get_pipeline_executable_internal_representations_len(&at) }) else {
        return Vec::new();
    };
    let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); n];
    // SAFETY: `reps` holds `n` default entries; `p_data` is null so only sizes come back.
    if unsafe { ext.get_pipeline_executable_internal_representations(&at, &mut reps) }.is_err() {
        return Vec::new();
    }
    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
    for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
        r.p_data = b.as_mut_ptr().cast();
    }
    // SAFETY: each `p_data` points at a buffer of its `data_size`.
    if unsafe { ext.get_pipeline_executable_internal_representations(&at, &mut reps) }.is_err() {
        return Vec::new();
    }
    reps.iter()
        .zip(bufs)
        .map(|(r, mut data)| {
            data.truncate(r.data_size);
            Representation {
                name: r.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default(),
                description: r.description_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default(),
                is_text: r.is_text != 0,
                data,
            }
        })
        .collect()
}

/// `VICTORY_SASS_DUMP=<dir>`: writes each executable's internal representations
/// (NVIDIA: the compiled binary, `nvdisasm`-able when it is a cubin, and text
/// forms) as `<dir>/<label>.<executable>.<n>.<name>`; characters outside
/// `[A-Za-z0-9-]` in names become `_`.
fn dump_representations(device: &Device, pipeline: vk::Pipeline, index: u32, exe: &str, label: &str) {
    let Some(dir) = std::env::var_os("VICTORY_SASS_DUMP") else {
        return;
    };
    let Some(ext) = &device.executable_info else { return };
    write_representations(std::path::Path::new(&dir), &read_representations(ext, pipeline, index), exe, label);
}

/// Writes representations as `<dir>/<label>.<executable>.<n>.<name>` (see [`dump_representations`]).
pub fn write_representations(dir: &std::path::Path, reps: &[Representation], exe: &str, label: &str) {
    let clean = |s: &str| {
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>()
    };
    let label = clean(&label.chars().take(150).collect::<String>());
    let _ = std::fs::create_dir_all(dir);
    for (i, r) in reps.iter().enumerate() {
        let path = dir.join(format!("{label}.{}.{i}.{}", clean(exe), clean(&r.name)));
        let _ = std::fs::write(path, &r.data);
    }
}
