//! `translate --warm-pipelines <hot-pipelines.txt>`: after the shaders are
//! translated, build the pipelines a previous run recorded into the Vulkan
//! pipeline cache the next run loads (graphics with their GPL parts, and
//! compute), so its async compiles hit the driver's cache.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::Result;

#[cfg(not(windows))]
pub use victory_gpu::pipeline::hot_pipelines::Entry;
#[cfg(windows)]
pub enum Entry {}

/// The entries of `file` (a `hot-pipelines.txt` or a run log), or none.
pub fn load(file: Option<&Path>) -> Result<Vec<Entry>> {
    #[cfg(not(windows))]
    if let Some(file) = file {
        let entries = victory_gpu::pipeline::hot_pipelines::parse_text(&std::fs::read_to_string(file)?);
        println!("pipelines     {} recorded in {}", entries.len(), file.display());
        return Ok(entries);
    }
    let _ = file;
    Ok(Vec::new())
}

/// Shader hashes the entries need containers for.
pub fn needed(entries: &[Entry]) -> BTreeSet<String> {
    #[cfg(not(windows))]
    return victory_gpu::pipeline::hot_pipelines::hashes(entries);
    #[cfg(windows)]
    {
        let _ = entries;
        BTreeSet::new()
    }
}

/// Builds the entries on `threads` threads (each is a driver compile; the
/// giant-compile locks still serialise the biggest) and writes the caches.
pub fn build(entries: &[Entry], containers: HashMap<String, Vec<u8>>, threads: usize) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        // Each is a driver compile with its own IR memory: cap it below "every core".
        let cap = std::env::var("VICTORY_WARM_PIPELINE_JOBS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12usize);
        let report = victory_gpu::pipeline::hot_pipelines::build(entries, &containers, threads.min(cap));
        println!("{}", report.line());
        for line in report.slow_lines() {
            println!("{line}");
        }
    }
    #[cfg(windows)]
    {
        let _ = (containers, threads);
    }
    Ok(())
}

/// Prints each entry with a shader that has no container among `kept`.
pub fn report_missing(entries: &[Entry], kept: &HashMap<String, Vec<u8>>) {
    #[cfg(not(windows))]
    for line in victory_gpu::pipeline::hot_pipelines::missing_lines(entries, kept) {
        println!("pipelines     missing: {line}");
    }
    #[cfg(windows)]
    let _ = (entries, kept);
}

/// The shader hashes one entry is built from.
pub fn hashes_of(entry: &Entry) -> Vec<String> {
    #[cfg(not(windows))]
    return entry.hashes().into_iter().map(str::to_owned).collect();
    #[cfg(windows)]
    match *entry {}
}
