//! `victory precompile`'s compute step: every compute pipeline a run has seen,
//! built into the compute pipeline cache a run reads
//! (`victory_gpu::pipeline::compute_warm`), without booting the title.
//!
//! Where the hashes come from: `hot-shaders.txt` and `hot-pipelines.txt` in
//! the cache folder, plus whatever `--compute-from` names (a file, or a
//! folder holding `hot-*.txt` / `run-*.log`). The pipeline book is not a
//! source: it is the D3D12 recording and a Linux run never writes compute
//! entries to it; a run logs `a title compute pipeline is being compiled
//! hash=... spirv_bytes=...` instead, which is what a run log gives here.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;
use victory_gpu::pipeline::compute_warm::{self, Job, Wanted};

use crate::shader::{MAX_FILE, sources};

/// Files of `from` that can name hashes: the file itself, or a folder's
/// `hot-*.txt` and `run-*.log` (one level).
pub fn source_files(from: &Path) -> Vec<PathBuf> {
    if from.is_file() {
        return vec![from.to_owned()];
    }
    let mut out: Vec<PathBuf> = std::fs::read_dir(from)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            (name.starts_with("hot-") && name.ends_with(".txt"))
                || (name.starts_with("run-") && name.ends_with(".log"))
        })
        .collect();
    out.sort();
    out
}

/// The hashes of every file in `files`, merged (the larger size wins).
pub fn wanted_from(files: &[PathBuf]) -> Vec<Wanted> {
    let mut all: HashMap<String, Option<usize>> = HashMap::new();
    for file in files {
        let Ok(bytes) = std::fs::read(file) else { continue };
        for w in compute_warm::extract_hashes(&String::from_utf8_lossy(&bytes)) {
            let slot = all.entry(w.hash).or_default();
            *slot = (*slot).max(w.spirv_bytes);
        }
    }
    let mut out: Vec<Wanted> =
        all.into_iter().map(|(hash, spirv_bytes)| Wanted { hash, spirv_bytes }).collect();
    out.sort_by(|a, b| a.hash.cmp(&b.hash));
    out
}

/// The compute containers among `wanted` found under `paths`.
fn find_containers(paths: &[PathBuf], wanted: &[Wanted]) -> Vec<Job> {
    let want: HashMap<&str, &Wanted> = wanted.iter().map(|w| (w.hash.as_str(), w)).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut jobs = Vec::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else { continue };
            let found: Vec<Job> = sources(&data)
                .par_iter()
                .filter_map(|source| {
                    let bytes = source.bytes()?;
                    let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
                    let w = want.get(hash.as_str())?;
                    compute_warm::is_compute(&bytes).then(|| Job::new(w, bytes.into_owned()))
                })
                .collect();
            for job in found {
                if seen.insert(job.hash.clone()) {
                    jobs.push(job);
                }
            }
        }
    }
    jobs
}

/// Builds the compute pipelines of the hashes in the cache folder and in
/// `from`, on `jobs` threads, into the compute cache.
pub fn run(
    paths: Vec<PathBuf>,
    from: &[PathBuf],
    jobs: Option<usize>,
    limit: Option<usize>,
    giants: bool,
) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let mut files: Vec<PathBuf> = Vec::new();
    for name in ["hot-shaders.txt", "hot-pipelines.txt"] {
        let p = cfg.cache_dir.join(name);
        if p.is_file() {
            files.push(p);
        }
    }
    for f in from {
        anyhow::ensure!(f.exists(), "--compute-from {} does not exist", f.display());
        files.extend(source_files(f));
    }
    let wanted = wanted_from(&files);
    println!("compute        {} hashes named in {} files", wanted.len(), files.len());
    if wanted.is_empty() {
        return Ok(());
    }
    let paths = crate::default_paths(paths)?;
    let mut list = find_containers(&paths, &wanted);
    println!(
        "compute        {} are compute programs found in the title's files ({} MiB of containers)",
        list.len(),
        list.iter().map(|j| j.container.len()).sum::<usize>() >> 20
    );
    // The shaders must be translated as a run would: the host's wave width.
    let queue = victory_gpu::record::shared()
        .context("no Vulkan device on this machine, so there is no cache to warm")?;
    let lanes = queue.device().subgroup_size();
    if lanes != 0 && victory_shader::emit::host_max_wave() == 0 {
        victory_shader::emit::set_host_max_wave(lanes);
    }
    victory_vulkan::device::float_controls::state_from_adapter();
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    if giants {
        let (kept, refused) = compute_warm::keep_giants(std::mem::take(&mut list), cores);
        println!("compute        {} giants (SPIR-V > 1 MiB), {refused} did not translate", kept.len());
        list = kept;
    }
    // Same SPIR-V + state as a pipeline already built (under any translator build): no driver call.
    let (kept, unchanged) = compute_warm::skip_built(std::mem::take(&mut list), cores);
    println!("compute        {unchanged} unchanged: same SPIR-V + state already in the built index");
    list = kept;
    compute_warm::order_biggest_first(&mut list);
    if let Some(n) = limit {
        list.truncate(n);
    }
    let threads = jobs.unwrap_or(cores).max(1);
    let began = std::time::Instant::now();
    let cold = std::sync::atomic::AtomicUsize::new(0);
    println!("compute        building on {threads} threads, biggest first, saving every 60 s");
    let report = compute_warm::build(&list, threads, |d| {
        // A giant already in the cache comes back from the probe in ms.
        let n_cold = cold.fetch_add(usize::from(d.ok && d.ms >= 2000.0), std::sync::atomic::Ordering::Relaxed)
            + usize::from(d.ok && d.ms >= 2000.0);
        if giants || d.ms >= 1000.0 || d.finished.is_multiple_of(25) || d.finished == d.total {
            let (hits, misses) = compute_warm::probe_counts();
            let hours = began.elapsed().as_secs_f64() / 3600.0;
            println!(
                "compute        {}/{} {} size {} {} in {:.0} ms  [{} s: {n_cold} compiled cold ({:.0}/h), probe {hits} hit {misses} miss, rss {} MiB, peak {} MiB]",
                d.finished,
                d.total,
                d.hash,
                d.size,
                if d.ok { "ok" } else { "REFUSED" },
                d.ms,
                began.elapsed().as_secs(),
                n_cold as f64 / hours.max(1e-9),
                compute_warm::rss_mib().map_or(0, |r| r.0),
                compute_warm::rss_mib().map_or(0, |r| r.1),
            );
        }
    });
    println!("{}", report.line());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_gives_its_hot_files_and_run_logs_only() {
        let dir = std::env::temp_dir().join(format!("cwarm-src-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["hot-shaders.txt", "run-1.log", "run-1.log.probes", "report.txt", "hot-pipelines.txt"] {
            std::fs::write(dir.join(n), "5fdfc8d9993a7b3b\n").unwrap();
        }
        let names: Vec<_> = source_files(&dir)
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["hot-pipelines.txt", "hot-shaders.txt", "run-1.log"]);
        let merged = wanted_from(&source_files(&dir));
        assert_eq!(merged.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
