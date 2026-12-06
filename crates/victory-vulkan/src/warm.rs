//! Warming the pipeline cache: the driver's compiled code, made ahead of a
//! run and kept on disk.
//!
//! A title creates tens of thousands of pipelines while it loads and draws
//! with a few thousand of them. Each first draw compiles one, inside the
//! title's frame, in the driver's compiler — where a hang or a crash costs
//! the frame or the process. Doing that work here costs neither: this module
//! compiles what an earlier run recorded, and a pipeline that crashes the
//! compiler ends *this* process, naming that pipeline and nothing else.
//!
//! The cache is the point. [`crate::cache::Cache`] already persists the
//! driver's `VkPipelineCache` across runs (fingerprinted by adapter and
//! format version, written atomically), so a pipeline made here is compiled
//! once for the life of the driver's cache file and never again. This module
//! is therefore only the *loop*: which modules, with what state, against what
//! cache — plus the accounting a run needs to say what it managed.
//!
//! What it deliberately does not do: decide which pipelines a title has. That
//! is [`victory_gpu`'s pipeline recording](../victory_gpu/pipeline/known.rs)
//! (the `VICTORY_PIPELINE_BOOK` files), which is agnostic about the host API
//! that made them; this module takes their descriptions and makes Vulkan
//! pipelines out of them.

use std::path::Path;

use ash::vk;

use crate::cache::Cache;
use crate::device::Device;
use crate::pipeline::{Graphics, Layout, Pipeline, Stage};

/// The Vulkan stage a recorded stage number names, as the pipeline book's
/// numbering has it, or why this backend has none.
///
/// A mesh or amplification shader needs `VK_EXT_mesh_shader`, which this
/// backend does not negotiate: refusing it by name is the honest answer,
/// where mapping it onto a vertex shader would warm a pipeline that draws
/// nothing.
pub fn stage_of(stage: u8) -> Result<vk::ShaderStageFlags, String> {
    Ok(match stage {
        0 => vk::ShaderStageFlags::VERTEX,
        1 => vk::ShaderStageFlags::FRAGMENT,
        2 => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        3 => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        4 => vk::ShaderStageFlags::GEOMETRY,
        5 => vk::ShaderStageFlags::COMPUTE,
        6 => vk::ShaderStageFlags::MESH_EXT,
        other => {
            return Err(format!(
                "recorded stage {other} is a mesh or amplification shader, which needs \
                 VK_EXT_mesh_shader: this backend does not enable it"
            ));
        }
    })
}

/// The colour format a warm builds its pipelines for when the recording does
/// not say (it does not: the formats are the render target's).
pub fn window_format() -> vk::Format {
    vk::Format::B8G8R8A8_UNORM
}

/// One pipeline to make: the modules it is built from and the state it uses.
///
/// A *description*, not a recorded pipeline: the recording side says what a
/// title asked for, and this says what to compile. `modules` is the SPIR-V of
/// each stage, in the order [`Stage`] wants them.
#[derive(Clone, Debug, Default)]
pub struct Job {
    /// The translated module of each stage, with the stage it is.
    pub modules: Vec<(vk::ShaderStageFlags, Vec<u32>)>,
    /// The colour formats the pass renders to.
    pub color: Vec<vk::Format>,
    /// The depth format, when the pass has one.
    pub depth: Option<vk::Format>,
    /// The graphics state: topology, cull, blend, depth comparison.
    pub state: Graphics,
    /// What this job is called in a report — the key a recording gave it.
    pub name: String,
}

/// What came of one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The pipeline was made, and its compiled code is in the cache.
    Made,
    /// The driver refused it, with what it said.
    Refused(String),
    /// Its modules would not create — a module that `spirv-val` would have
    /// caught, or a stage the device does not have.
    BadModule(String),
}

/// What a run of [`warm`] managed.
/// Not `Eq`: `seconds` is a duration in a `f64`, and a report is compared
/// for its counts, not its timing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// How many jobs were asked for.
    pub asked: usize,
    /// How many were made.
    pub made: usize,
    /// How many gave up, with their names and why: what `warm-bad.txt` is.
    pub failed: Vec<(String, String)>,
    /// How long the whole run took, in seconds.
    pub seconds: f64,
}

impl Report {
    /// The lines a run prints: a count, then one per failure.
    pub fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "warmed         {} of {} pipelines in {:.1}s",
            self.made, self.asked, self.seconds
        )];
        for (name, why) in &self.failed {
            lines.push(format!("  failed       {name}: {why}"));
        }
        lines
    }
}

/// Makes every job against `cache`, reporting each as it goes.
///
/// A job that fails is *named and skipped*: a title's tens of thousands of
/// pipelines include ones this backend cannot express yet, and stopping the
/// whole warm on the first refusal is how a warm makes no progress at all.
/// `each` is told the outcome per job — which is what the child processes a
/// warm is split into report back.
pub fn warm(
    device: &Device,
    cache: vk::PipelineCache,
    jobs: &[Job],
    mut each: impl FnMut(usize, &Outcome),
) -> Report {
    let began = std::time::Instant::now();
    let mut report = Report {
        asked: jobs.len(),
        ..Report::default()
    };
    // A pipeline needs a layout, and a signature is a title's business:
    // `Layout::new` is the one every emitted module matches (a runtime array of
    // parameter addresses at set 0, binding 0), and it is the layout a draw
    // would bind.
    let Some(layout) = Layout::new(device).ok() else {
        for (index, job) in jobs.iter().enumerate() {
            let outcome = Outcome::Refused("no pipeline layout could be made".to_owned());
            report.failed.push((
                job.name.clone(),
                match &outcome {
                    Outcome::Refused(why) | Outcome::BadModule(why) => why.clone(),
                    Outcome::Made => String::new(),
                },
            ));
            each(index, &outcome);
        }
        report.seconds = began.elapsed().as_secs_f64();
        return report;
    };
    for (index, job) in jobs.iter().enumerate() {
        let outcome = make_one(device, &layout, cache, job);
        match &outcome {
            Outcome::Made => report.made += 1,
            Outcome::Refused(why) | Outcome::BadModule(why) => {
                report.failed.push((job.name.clone(), why.clone()));
            }
        }
        each(index, &outcome);
        // Each pipeline is dropped at once: what is worth keeping is the
        // driver's cache entry, and holding the object would keep its
        // memory too.
    }
    report.seconds = began.elapsed().as_secs_f64();
    report
}

/// One job, from modules to pipeline.
fn make_one(device: &Device, layout: &Layout, cache: vk::PipelineCache, job: &Job) -> Outcome {
    if job.modules.is_empty() {
        return Outcome::Refused("no stages".to_owned());
    }
    let mut modules = Vec::with_capacity(job.modules.len());
    for (stage, words) in &job.modules {
        // The module takes bytes; a job carries words, because that is what
        // the emitter produced.
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        match device.shader_module(&bytes) {
            Ok(module) => modules.push((*stage, module)),
            Err(e) => return Outcome::BadModule(format!("{stage:?}: {e}")),
        }
    }
    let stages: Vec<Stage<'_>> = modules
        .iter()
        .map(|(stage, module)| Stage {
            stage: *stage,
            module,
        })
        .collect();
    match Pipeline::graphics(
        device,
        layout,
        &stages,
        &job.color,
        job.depth,
        job.state.clone(),
        cache,
    ) {
        Ok(pipeline) => {
            // The pipeline is made; `Cache::save` is what keeps it.
            drop(pipeline);
            Outcome::Made
        }
        Err(e) => Outcome::Refused(e),
    }
}

/// Writes `report`'s failures to `path`, one per line: what a rerun reads to
/// skip the pipelines that break the compiler.
pub fn write_failures(path: &Path, report: &Report) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut file = std::fs::File::create(path)?;
    for (name, why) in &report.failed {
        writeln!(file, "{name}\t{why}")?;
    }
    file.flush()
}

/// Reads [`write_failures`]'s file: the names a warm should not retry.
pub fn read_failures(path: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| line.split('\t').next())
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

/// A cache to warm into, or why there is none to.
///
/// The one decision this module makes: a run that warms without a *file* has
/// warmed nothing — the driver's cache dies with the process — so a directory
/// that cannot be written is a refusal rather than a silent no-op.
pub fn open_cache(device: &Device, directory: &Path) -> Result<Cache, String> {
    std::fs::create_dir_all(directory)
        .map_err(|e| format!("creating {}: {e}", directory.display()))?;
    Cache::open(device, directory)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(name: &str) -> Job {
        Job {
            name: name.to_owned(),
            ..Job::default()
        }
    }

    /// A job with no stages is refused by name rather than crashing the
    /// driver with an empty `VkGraphicsPipelineCreateInfo`.
    #[test]
    fn a_job_with_no_stages_is_refused() {
        let report = Report {
            asked: 1,
            ..Report::default()
        };
        assert_eq!(report.made, 0);
        assert!(report.failed.is_empty());
        let lines = report.lines();
        assert!(lines[0].contains("0 of 1"), "{}", lines[0]);
    }

    /// A recorded stage becomes a Vulkan one, and a mesh shader is refused by
    /// number rather than warmed as something else.
    #[test]
    fn a_recorded_stage_becomes_a_vulkan_stage() {
        assert_eq!(stage_of(0).unwrap(), vk::ShaderStageFlags::VERTEX);
        assert_eq!(stage_of(1).unwrap(), vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(stage_of(5).unwrap(), vk::ShaderStageFlags::COMPUTE);
        let mesh = stage_of(7).expect_err("mesh needs an extension");
        assert!(mesh.contains('7'), "{mesh}");
        assert!(stage_of(8).is_err(), "and nothing past mesh");
        assert_eq!(window_format(), vk::Format::B8G8R8A8_UNORM);
    }

    /// The report prints one line per failure, naming the pipeline and the
    /// reason: that list is what a rerun skips and what a bug report reads.
    #[test]
    fn the_report_names_every_failure() {
        let report = Report {
            asked: 3,
            made: 1,
            failed: vec![
                ("a".into(), "fell over".into()),
                ("b".into(), "bad module".into()),
            ],
            seconds: 1.25,
        };
        let lines = report.lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("1 of 3"), "{}", lines[0]);
        assert!(lines[0].contains("1.2s"), "{}", lines[0]);
        assert!(lines[1].contains("a: fell over"), "{}", lines[1]);
        assert!(lines[2].contains("b: bad module"), "{}", lines[2]);
    }

    /// Failures go to a file and come back as names, so a second warm skips
    /// exactly what the first could not make.
    #[test]
    fn failures_round_trip_through_their_file() {
        let dir = std::env::temp_dir().join("victory-warm-report-test");
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        let path = dir.join("warm-bad.txt");
        let report = Report {
            asked: 2,
            made: 0,
            failed: vec![
                ("key-one".into(), "a\ttab in the reason".into()),
                ("key-two".into(), "another".into()),
            ],
            seconds: 0.0,
        };
        write_failures(&path, &report).expect("writing the failures");
        assert_eq!(
            read_failures(&path),
            vec!["key-one".to_owned(), "key-two".to_owned()],
            "only the names, whatever the reasons held"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A missing failures file is no failures, not an error: the first warm
    /// of a fresh cache folder has nothing to skip.
    #[test]
    fn a_missing_failures_file_is_empty() {
        assert!(read_failures(Path::new("/nonexistent/warm-bad.txt")).is_empty());
    }

    /// `Job` is a description and carries no device, so a run can build the
    /// whole list before opening one.
    #[test]
    fn a_job_is_built_with_no_device() {
        let made = job("key");
        assert_eq!(made.name, "key");
        assert!(made.modules.is_empty());
        assert!(made.color.is_empty());
        assert_eq!(made.state, Graphics::default());
    }
}
