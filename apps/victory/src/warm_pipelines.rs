//! `translate --warm-pipelines <hot-pipelines.txt>`: after the shaders are
//! translated, build the pipelines a previous run recorded into the Vulkan
//! pipeline cache the next run loads (graphics with their GPL parts, and
//! compute), so its async compiles hit the driver's cache. One path on every host.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::Result;

pub use victory_gpu::pipeline::hot_pipelines::Entry;

/// The entries of `file` (a `hot-pipelines.txt` or a run log), or none.
pub fn load(file: Option<&Path>) -> Result<Vec<Entry>> {
    if let Some(file) = file {
        let entries = victory_gpu::pipeline::hot_pipelines::parse_text(&std::fs::read_to_string(file)?);
        println!("pipelines     {} recorded in {}", entries.len(), file.display());
        return Ok(entries);
    }
    Ok(Vec::new())
}

/// Shader hashes the entries need containers for.
pub fn needed(entries: &[Entry]) -> BTreeSet<String> {
    victory_gpu::pipeline::hot_pipelines::hashes(entries)
}

/// Builds the entries on `threads` threads (each is a driver compile; the
/// giant-compile locks still serialise the biggest) and writes the caches.
pub fn build(entries: &[Entry], containers: HashMap<String, Vec<u8>>, threads: usize) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    // Each is a driver compile with its own IR memory: cap it below "every core".
    let cap = std::env::var("VICTORY_WARM_PIPELINE_JOBS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12usize);
    let report = victory_gpu::pipeline::hot_pipelines::build(entries, &containers, threads.min(cap));
    if let Some(line) = report.workers_line() {
        println!("{line}");
    }
    println!("{}", report.line());
    for line in report.slow_lines() {
        println!("{line}");
    }
    if report.left > 0 {
        return again(report.left, report.made);
    }
    Ok(())
}

/// The warm goes on in a fresh process with the same arguments: the driver of this one trained its dictionary, and nothing it
/// compiles is stored any more. Ends the loop when a process stored nothing new.
fn again(left: usize, made: usize) -> Result<()> {
    const ROUND: &str = "VICTORY_WARM_ROUND";
    let round = std::env::var(ROUND).ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(1);
    anyhow::ensure!(made > 0 && round < 100, "the warm stopped getting on in round {round}: {left} pipelines left");
    println!("warm-up      round {round} done, {left} pipelines left: going on in a fresh process");
    let mut next = std::process::Command::new(std::env::current_exe()?);
    next.args(std::env::args_os().skip(1)).env(ROUND, (round + 1).to_string());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // The process id stays: `warmd` and the soak wait for it and signal it.
        Err(next.exec().into())
    }
    #[cfg(not(unix))]
    {
        let status = next.status()?;
        anyhow::ensure!(status.success(), "warm round {}: {status}", round + 1);
        Ok(())
    }
}

/// Prints each entry with a shader that has no container among `kept`.
pub fn report_missing(entries: &[Entry], kept: &HashMap<String, Vec<u8>>) {
    for line in victory_gpu::pipeline::hot_pipelines::missing_lines(entries, kept) {
        println!("pipelines     missing: {line}");
    }
}

/// The shader hashes one entry is built from.
pub fn hashes_of(entry: &Entry) -> Vec<String> {
    entry.hashes().into_iter().map(str::to_owned).collect()
}

/// `entries` less the computes a run would skip as ray tracing (by the title's shader name),
/// when `raytracing` is off; unchanged when it is on or no name is known.
pub fn without_rt_when_off(
    entries: Vec<victory_gpu::pipeline::hot_pipelines::Entry>,
    raytracing: bool,
) -> Vec<victory_gpu::pipeline::hot_pipelines::Entry> {
    use victory_gpu::pipeline::hot_pipelines::Entry;
    if raytracing {
        return entries;
    }
    let before = entries.len();
    let kept: Vec<Entry> = entries
        .into_iter()
        .filter(|e| match e {
            Entry::Compute { hash } => !victory_shaders::names::name_of(hash)
                .is_some_and(|n| victory_gpu::pipeline::pc_graphics::is_skipped_when_rt_off(&n)),
            _ => true,
        })
        .collect();
    if kept.len() < before {
        println!("warm-up      {} ray-tracing pipelines left out: ray tracing is off (VICTORY_RAYTRACING)", before - kept.len());
    }
    kept
}
