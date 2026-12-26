//! The warm's `victory translate --warm` child: started at nice 19, watched
//! for memory, silence and interrupts, and its printed summary read.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use parking_lot::Mutex;

use crate::cli::Options;

/// What a `translate --warm` printed: the counts and the slowest compiles.
pub struct Built {
    pub counts: (usize, usize, usize, usize),
    pub slowest: Vec<(u64, String)>,
}

/// `pipelines     slow 12345 ms compute:HASH` -> (12345, "compute:HASH").
pub fn parse_slow_line(line: &str) -> Option<(u64, String)> {
    let rest = line.trim().strip_prefix("pipelines     slow ")?;
    let (ms, what) = rest.split_once(" ms ")?;
    Some((ms.trim().parse().ok()?, what.trim().to_owned()))
}

/// Counts out of translate's `pipelines     N asked, M built ..., K refused, L missing a shader; T s`.
pub fn parse_build_line(line: &str) -> Option<(usize, usize, usize, usize)> {
    let rest = line.split_once("pipelines ")?.1.trim();
    let n = |key: &str| -> Option<usize> {
        let at = rest.find(key)?;
        rest[..at].rsplit(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    Some((n(" asked")?, n(" built")?, n(" refused")?, n(" missing")?))
}

/// Warm threads: every core, but at most one per 768 MiB of the RSS ceiling (was 1.5 GiB: 13 threads
/// at 20 GiB on 28 cores; `scripts/warmd` runs 28 jobs under 22 GiB, and compiles are gated by
/// `warm_memory`'s headroom check anyway). Before that:
/// (a 24-thread warm reached 21 GB anon).
pub(crate) fn warm_jobs(cores: usize, max_rss_mib: u64) -> usize {
    if max_rss_mib == 0 {
        return cores.max(1);
    }
    cores.min((max_rss_mib / 768).max(1) as usize).max(1)
}

/// True when `rss_bytes` is above a ceiling of `max_rss_mib` (0 = off).
pub(crate) fn over_ceiling(rss_bytes: u64, max_rss_mib: u64) -> bool {
    max_rss_mib > 0 && rss_bytes > max_rss_mib << 20
}

/// Runs `victory translate --warm` at nice 19 on every core, echoing its output.
pub(super) fn run_translate(options: &Options, shaders: &Path, pipes: &Path, env: &[(String, String)]) -> Result<Option<Built>> {
    let bin = crate::hot_shaders::resolve_victory_bin(&options.command);
    let jobs = warm_jobs(std::thread::available_parallelism().map_or(8, |n| n.get()), options.max_rss).to_string();
    // Windows has no `nice`: the same effect is IDLE_PRIORITY_CLASS, set by `die_with_soak` below.
    #[cfg(windows)]
    let mut cmd = Command::new(&bin);
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("nice");
        c.args(["-n", "19"]).arg(&bin);
        c
    };
    cmd.arg("translate").arg("--warm").arg(shaders).arg("--jobs").arg(&jobs);
    cmd.arg("--warm-pipelines").arg(pipes);
    if let Some(rpf) = crate::hot_shaders::find_shaders_rpf(&options.command) {
        cmd.arg(rpf);
    }
    for (k, v) in [("VICTORY_HOST_MAX_WAVE", "32"), ("VICTORY_HOST_WAVE", "32")] {
        if std::env::var_os(k).is_none() {
            cmd.env(k, v);
        }
    }
    cmd.envs(env.iter().map(|(k, v)| (k, v)));
    let timings = crate::shader_times::warm_log(&mut cmd, &options.out);
    cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());
    // It must not outlive a soak killed during the warm: it inherits scripts/gpu's flock (fd 9).
    // (Linux PDEATHSIG; Windows a kill-on-close Job Object, joined right after the spawn.)
    crate::run::die_with_soak(&mut cmd, true);
    println!("warm          translate --warm on {jobs} threads at nice 19, ceiling {} MiB, via {}", options.max_rss, bin.display());
    let mut child = cmd.spawn().with_context(|| format!("running {} translate --warm", bin.display()))?;
    crate::run::adopt(&child, 0).context("putting translate --warm in its Job Object")?;
    let stdout = child.stdout.take().context("no stdout")?;
    let began = Instant::now();
    let last_line_ms = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let last_text = std::sync::Arc::new(Mutex::new(String::new()));
    let (seen_ms, seen_text) = (last_line_ms.clone(), last_text.clone());
    let reader = std::thread::spawn(move || {
        let mut found = None;
        let mut slow = Vec::new();
        for line in BufReader::new(stdout).lines().map_while(std::result::Result::ok) {
            println!("{line}");
            seen_ms.store(began.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
            line.clone_into(&mut seen_text.lock());
            if let Some(c) = parse_build_line(&line) {
                found = Some(c);
            }
            slow.extend(parse_slow_line(&line));
        }
        found.map(|c| Built { counts: c, slowest: slow })
    });
    loop {
        if let Some(status) = child.try_wait()? {
            let found = reader.join().ok().flatten();
            crate::shader_times::show_warm(timings.as_deref());
            anyhow::ensure!(status.success(), "translate --warm exited {status}");
            return Ok(found);
        }
        // The soak's RSS guard only watches the game child; the warm is a child
        // too (one 21 GB anon run took the cgroup down), so it gets the ceiling.
        if over_ceiling(crate::procfs::resident_of(child.id()), options.max_rss) {
            crate::run::end(&mut child);
            let _ = child.wait();
            anyhow::bail!("translate --warm passed --max-rss {} MiB and was stopped", options.max_rss);
        }
        let silent = began.elapsed().saturating_sub(Duration::from_millis(last_line_ms.load(std::sync::atomic::Ordering::Relaxed)));
        let stall = crate::warm_stall::limit();
        if crate::warm_stall::stalled(silent, stall) {
            crate::run::end(&mut child);
            let _ = child.wait();
            anyhow::bail!("{}", crate::warm_stall::message(stall.unwrap_or_default(), &last_text.lock()));
        }
        if crate::interrupt::requested().is_some() {
            crate::run::end(&mut child);
            let _ = child.wait();
            anyhow::bail!("interrupted during the warm");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}
