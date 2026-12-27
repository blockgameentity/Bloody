//! `translate --warm-parts <book>`: prepares programs no load has bound yet, by family, for a limited time
//! (`victory_gpu::pipeline::warm_parts`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Context, Result};
use parking_lot::Mutex;
use victory_gpu::pipeline::warm_parts;

/// Milliseconds the processes before this one used, and how many there were.
const CARRY: &str = "VICTORY_WARM_PARTS_CARRY";
const MAX_ROUNDS: u64 = 100;

fn carried(value: Option<&str>) -> (u64, u64) {
    value.and_then(|v| v.split_once(',')).and_then(|(ms, n)| Some((ms.parse().ok()?, n.parse().ok()?))).unwrap_or((0, 0))
}

pub fn run(paths: Vec<PathBuf>, book: &Path, runs: Option<&Path>, jobs: Option<usize>) -> Result<()> {
    let began = std::time::Instant::now();
    let budget = warm_parts::budget_s(std::env::var("VICTORY_WARM_PARTS_S").ok().as_deref());
    if budget == 0 {
        println!("warm-parts   off (VICTORY_WARM_PARTS_S=0)");
        return Ok(());
    }
    let (spent, round) = carried(std::env::var(CARRY).ok().as_deref());
    let left = Duration::from_secs(budget).saturating_sub(Duration::from_millis(spent));
    let cfg = victory_core::Config::load()?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let named = paths.into_iter().find(|p| p.is_file());
    let archive = named.or_else(|| cfg.game_dir.as_ref().map(|d| d.join("shaders.rpf"))).context("no shaders.rpf")?;
    let names = victory_shaders::names::install(victory_shaders::names::index_path(&cfg).ok(), &archive).context("no shader names")?;
    let entries = victory_gpu::pipeline::hot_pipelines::parse_text(&std::fs::read_to_string(book)?);
    let raytracing = crate::run::pc_graphics::PcGraphicsConfig::load().raytracing;
    let gains = warm_parts::gains(&runs.map(loads).transpose()?.unwrap_or_default(), names);
    let plan = warm_parts::plan(names, &entries, &gains, |n| !raytracing && victory_gpu::pipeline::pc_graphics::is_skipped_when_rt_off(n));
    let threads = jobs.unwrap_or(4).max(1);
    let data = std::fs::read(&archive)?;
    let report = warm_parts::run(&plan, |wanted| containers(&data, wanted, threads), threads, left).map_err(anyhow::Error::msg)?;
    println!("warm-parts   {}", report.line());
    let bpp = report.run_part_bytes.checked_div(report.run_part_count).unwrap_or(0);
    println!(
        "warm-parts   this process: {} programs, {} parts ({} stored, {} B/part, {} MiB parts, {} MiB SPIR-V), {} refused, {} s",
        report.prepared,
        report.parts,
        report.run_part_count,
        bpp,
        report.run_part_bytes >> 20,
        report.run_spirv_bytes >> 20,
        report.refused,
        report.seconds
    );
    if report.stuck > 0 {
        use std::io::Write;
        let _ = std::io::stdout().flush();
        // Threads are still inside the driver or the translator: tearing the device down under them would crash.
        #[cfg(unix)]
        // SAFETY: ends the process; every file was written before.
        unsafe {
            libc::_exit(0)
        }
    }
    if report.again && report.prepared > 0 && round < MAX_ROUNDS {
        return again(spent + began.elapsed().as_millis() as u64, round + 1);
    }
    Ok(())
}

/// What each load of `list` bound, oldest first. A run directory deleted meanwhile is left out.
fn loads(list: &Path) -> Result<Vec<HashSet<String>>> {
    let text = std::fs::read_to_string(list).with_context(|| list.display().to_string())?;
    let mut files: Vec<_> = text.lines().filter_map(|p| Some((std::fs::metadata(p).ok()?.modified().ok()?, p))).collect();
    files.sort();
    let hashes = |text: String| text.split(|c: char| !c.is_ascii_hexdigit()).filter(|w| w.len() == 16).map(str::to_owned).collect();
    Ok(files.into_iter().filter_map(|(_, p)| std::fs::read_to_string(p).ok()).map(hashes).collect())
}

/// The driver of this process trained its dictionary and nothing it compiles is stored any more: a fresh one goes on.
fn again(spent_ms: u64, round: u64) -> Result<()> {
    let mut next = std::process::Command::new(std::env::current_exe()?);
    next.args(std::env::args_os().skip(1)).env(CARRY, format!("{spent_ms},{round}"));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // The process id stays: `scripts/warmd` waits for it and signals it.
        Err(next.exec().into())
    }
    #[cfg(not(unix))]
    {
        anyhow::ensure!(next.status()?.success(), "warm-parts round {round} failed");
        Ok(())
    }
}

/// The containers of `wanted` in the archive `data`.
fn containers(data: &[u8], wanted: &BTreeSet<String>, threads: usize) -> HashMap<String, Vec<u8>> {
    let sources = victory_shaders::sources::sources(data);
    let (next, found) = (AtomicUsize::new(0), Mutex::new(HashMap::new()));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(bytes) = source.bytes() else { continue };
                    let hash = victory_shaders::names::hash16(&bytes);
                    if wanted.contains(&hash) {
                        found.lock().insert(hash, bytes.into_owned());
                    }
                }
            });
        }
    });
    found.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_loads_come_oldest_first() {
        let dir = std::env::temp_dir().join(format!("warm-parts-loads-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (old, new, list) = (dir.join("old"), dir.join("new"), dir.join("list"));
        std::fs::write(&old, "hot-pipeline|c|00000000000000aa\n").unwrap();
        std::fs::write(&new, "hot-pipeline|g|97|0|4|-|mesh:00000000000000bb,pixel:00000000000000cc@q3\n").unwrap();
        std::fs::File::options().append(true).open(&old).unwrap().set_modified(std::time::UNIX_EPOCH).unwrap();
        std::fs::write(&list, format!("{}\n{}\n{}\n", new.display(), dir.join("gone").display(), old.display())).unwrap();
        let of = |h: &[&str]| h.iter().map(|h| (*h).to_owned()).collect::<HashSet<_>>();
        assert_eq!(loads(&list).unwrap(), [of(&["00000000000000aa"]), of(&["00000000000000bb", "00000000000000cc"])]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_fresh_process_goes_on_with_the_time_that_is_left() {
        assert_eq!(carried(None), (0, 0));
        assert_eq!(carried(Some("61000,3")), (61_000, 3));
        assert_eq!(carried(Some("junk")), (0, 0));
    }
}
