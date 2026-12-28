//! Warms the *Vulkan* pipeline cache a run reads
//! (`victory_gpu::pipeline::run_pipeline_cache`): `victory precompile`'s last
//! step on every host but Windows.
//!
//! Two things go in. First the pipeline-library parts of every translated
//! shader (`victory_gpu::pipeline::library_precompile`): they depend on the
//! shader alone, so they need no recording. Then, when a run has recorded the
//! title's pipelines ([`victory_gpu::pipeline::record`], the same two files a
//! Windows run writes), those as whole `VkPipeline`s. A translation that fails
//! is named and skipped, so one shader the emitter cannot handle costs one
//! pipeline rather than the whole warm.

use std::path::PathBuf;

use anyhow::{Context, Result};
use rayon::prelude::*;
use victory_gpu::pipeline::record::{Book, Recording};
use victory_vulkan::device::Device;

/// The folder the recording is in: the cache folder's `pipelines` neighbour,
/// which is where `VICTORY_PIPELINE_BOOK=1` writes `known-shaders.bin` and
/// `known-pipelines.bin`.
pub fn recording_folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders").map_err(anyhow::Error::msg)?;
    Ok(shaders.with_file_name("pipelines"))
}

/// Makes the recorded pipelines on `device`, into the run's cache, and
/// writes the cache out.
///
/// `which` limits the work to those pipelines by their number in the book;
/// `limit` caps how many are attempted at all.
fn run(device: &Device, which: Option<&[usize]>, limit: Option<usize>) -> Result<()> {
    let folder = recording_folder()?;
    let mut book = Book::open(&folder);
    let recorded = book.pipelines();
    if recorded == 0 {
        anyhow::bail!(
            "nothing recorded in {}: a run with VICTORY_PIPELINE_BOOK=1 writes the title's \
             pipelines there",
            folder.display()
        );
    }
    let cfg = victory_core::Config::load()?;
    // A shader is translated once and kept: the emitter's cache is what makes
    // a second warm cheap, and it is the same folder a run uses.
    let shaders = cfg.cache_subdir("shaders").map_err(anyhow::Error::msg)?;
    victory_gpu::pipeline::record::use_translations(shaders);
    let cache = run_cache(device)?;
    println!(
        "recorded       {recorded} pipelines in {}",
        folder.display()
    );
    let mut jobs = Vec::new();
    let mut skipped = Vec::new();
    let cap = limit.unwrap_or(usize::MAX);
    // The recordings first, then their containers: `for_each` borrows the
    // book, and `job_of` needs it to read the shader bytes.
    let mut wanted: Vec<(usize, Recording)> = Vec::new();
    book.for_each(|number, recording| {
        if which.is_some_and(|which| !which.contains(&number)) {
            return true;
        }
        if wanted.len() >= cap {
            return false;
        }
        wanted.push((number, recording.clone()));
        wanted.len() < cap
    });
    // One thread per core, because this half is the emitter — pure CPU, one
    // container at a time, no shared state. The containers are pre-read so
    // the parallel half touches no file handle.
    type ContainerSet = Vec<(u8, Vec<u8>)>;
    let containers: Vec<Result<ContainerSet>> = wanted
        .iter()
        .map(|(_, recording)| {
            recording
                .shaders
                .iter()
                .map(|(stage, hash)| {
                    book.container(hash)
                        .map(|bytes| (*stage, bytes))
                        .with_context(|| format!("shader {hash:02x?} is not in the book"))
                })
                .collect()
        })
        .collect();
    let outcomes: Vec<Result<victory_vulkan::warm::Job>> = containers
        .into_par_iter()
        .zip(wanted.par_iter())
        .map(|(shaders, (_, recording))| job_of(shaders?, recording))
        .collect();
    for (outcome, (_, recording)) in outcomes.into_iter().zip(&wanted) {
        match outcome {
            Ok(job) => jobs.push(job),
            // A pipeline whose stages the emitter refuses is named and
            // skipped: a title's book holds ones this backend cannot express
            // yet, and stopping at the first is a warm that makes nothing.
            Err(why) => skipped.push(format!("{}: {why}", recording.key)),
        }
    }
    let report = victory_vulkan::warm::warm(device, cache.handle(), &jobs, |_, _| {});
    let asked = report.asked;
    for line in report.lines() {
        println!("{line}");
    }
    for line in &skipped {
        println!("  skipped      {line}");
    }
    // The driver's cache, written out: the whole point of the exercise.
    let written = cache.save().map_err(anyhow::Error::msg)?;
    let bytes = cache.data().map_err(anyhow::Error::msg)?.len();
    println!(
        "cache          {} ({bytes} bytes{})",
        cache
            .path()
            .map_or_else(|| "(no file)".into(), |p| p.display().to_string()),
        if written {
            ", written"
        } else {
            ", nothing to write"
        }
    );
    // `warm-bad.txt` is what a second warm (and a bug report) reads, so it
    // holds both what the driver refused and what the emitter could not
    // translate at all.
    let mut all = report.failed;
    all.extend(
        skipped
            .iter()
            .filter_map(|line| line.split_once(": "))
            .map(|(key, why)| (key.to_owned(), why.to_owned())),
    );
    all.sort();
    let file = victory_vulkan::warm::Report {
        asked: asked + skipped.len(),
        made: report.made,
        failed: all,
        seconds: report.seconds,
    };
    victory_vulkan::warm::write_failures(&folder.join("warm-bad.txt"), &file)?;
    Ok(())
}

/// One recording as a job, or why not. The containers are already read, so
/// this is pure CPU and can run on any thread.
fn job_of(shaders: Vec<(u8, Vec<u8>)>, recording: &Recording) -> Result<victory_vulkan::warm::Job> {
    let mut modules = Vec::with_capacity(shaders.len());
    for (stage, container) in &shaders {
        let translated = victory_spirv_emit::driver::translate(container).map_err(|e| {
            anyhow::anyhow!(
                "{}: {e}",
                victory_gpu::pipeline::record::STAGES
                    .get(usize::from(*stage))
                    .unwrap_or(&"?")
            )
        })?;
        let words: Vec<u32> = translated
            .spirv
            .as_chunks::<4>().0.iter()
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        modules.push((
            victory_vulkan::warm::stage_of(*stage).map_err(anyhow::Error::msg)?,
            words,
        ));
    }
    Ok(victory_vulkan::warm::Job {
        color: vec![victory_vulkan::warm::window_format()],
        // A recording does not carry the pass's formats (they are the render
        // target's), so the depth target is the one thing a warm cannot know:
        // a pipeline with one is warmed again by the run that first uses it.
        depth: None,
        modules,
        state: recording
            .state
            .map_or_else(victory_vulkan::pipeline::Graphics::default, state_of),
        name: recording.key.clone(),
    })
}

/// A recorded state as the Vulkan one, through the same translation a draw
/// uses.
fn state_of(state: victory_gpu::pipeline::record::State) -> victory_vulkan::pipeline::Graphics {
    use victory_vulkan::translate;
    let (enable, src, dst, op) = state.blend;
    let blend = if enable && translate::blends(src, dst) {
        match (
            translate::blend_factor(src),
            translate::blend_factor(dst),
            translate::blend_op(op),
        ) {
            (Ok(src), Ok(dst), Ok(op)) => Some(victory_vulkan::pipeline::Blend {
                src,
                dst,
                op,
                alpha: None,
            }),
            // A factor this backend cannot express is no blend rather than the
            // wrong one: the run will make the pipeline itself if it needs it.
            _ => None,
        }
    } else {
        None
    };
    victory_vulkan::pipeline::Graphics {
        vertex: Default::default(),
        topology: translate::topology(state.topology).ok(),
        cull: translate::cull(state.cull).unwrap_or_default(),
        depth: state
            .depth_enable
            .then(|| translate::compare(state.depth_func).ok())
            .flatten(),
        blend,
        // Not recorded with the pipeline yet: a warmed pipeline of a
        // described depth state is made again by the run.
        depth_stencil: None,
    }
}

/// The run's pipeline cache on `device`, or why there is none.
fn run_cache(device: &Device) -> Result<&'static victory_vulkan::cache::Cache> {
    victory_gpu::pipeline::run_pipeline_cache(device).context(
        "no pipeline cache file to warm (VICTORY_PIPELINE_CACHE=0, or no cache folder configured)",
    )
}

/// `precompile`'s Vulkan step: the library parts of every translated shader,
/// then the recorded pipelines. A machine where no run recorded its pipelines
/// yet has none of those to build, which is a line, not a failure; a device
/// without pipeline libraries skips the first half the same way.
pub fn precompile(limit: Option<usize>, jobs: Option<usize>) -> Result<()> {
    let Some(device) =
        victory_vulkan::device::create(c"victory precompile", &[]).map_err(anyhow::Error::msg)?
    else {
        anyhow::bail!("no Vulkan device on this machine, so there is no cache to warm");
    };
    victory_vulkan::guard_form::settle(&device);
    let subgroup_size = device.subgroup_size();
    if subgroup_size != 0 && victory_shader::emit::host_max_wave() == 0 {
        victory_shader::emit::set_host_max_wave(subgroup_size);
    }
    victory_shader::interlock::set_supported(device.extensions.fragment_shader_interlock);
    victory_shader::float_mode::set_float_controls(victory_vulkan::device::float_controls::query(
        device.instance(),
        device.physical(),
    ));
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    match victory_gpu::pipeline::library_precompile::libraries(&device, threads, limit) {
        Ok(report) => report.lines().iter().for_each(|line| println!("{line}")),
        Err(why) => println!("libraries      none made: {why}"),
    }
    let folder = recording_folder()?;
    if Book::open(&folder).pipelines() == 0 {
        println!(
            "no pipelines recorded in {} yet: a run with VICTORY_PIPELINE_BOOK=1 writes them, \
             and the next precompile builds them",
            folder.display()
        );
        return Ok(());
    }
    run(&device, None, limit)
}
