//! The seed loop: mutate a recorded session, run trials in parallel,
//! deduplicate identical failures before shrinking, and keep what reproduces.

use std::collections::{HashSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

use anyhow::{Context, Result};
use parking_lot::Mutex;
use victory_core::scenario::{Scenario, mutate};

use crate::procfs;
use crate::run::end;

/// Maximum output lines kept per trial (bounded ring buffer, never unbounded String).
const TRIAL_TAIL_LINES: usize = 512;
/// Consecutive admission refusals tolerated before stopping the pool.
const STARVE_LIMIT: u64 = 2000;

/// What one trial came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Fine,
    Crashed { why: String },
    Stalled { detail: String },
    Leaked { peak: u64 },
    TimedOut,
}

impl Verdict {
    pub fn interesting(&self) -> bool {
        !matches!(self, Verdict::Fine)
    }

    pub fn line(&self) -> String {
        match self {
            Verdict::Fine => "fine".to_owned(),
            Verdict::Crashed { why } => format!("crashed: {why}"),
            Verdict::Stalled { detail } if detail.is_empty() => "stalled".to_owned(),
            Verdict::Stalled { detail } => format!("stalled: {detail}"),
            Verdict::Leaked { peak } => format!("leaked: {} MiB", peak >> 20),
            Verdict::TimedOut => "timed out".to_owned(),
        }
    }

    /// Stable deduplication key so identical failures are only shrunk once.
    pub fn signature(&self) -> String {
        match self {
            Verdict::Fine => "fine".to_owned(),
            Verdict::Crashed { why } => format!("crash:{}", why.trim()),
            Verdict::Stalled { detail } => format!("stall:{}", detail.trim()),
            Verdict::Leaked { .. } => "leak".to_owned(),
            Verdict::TimedOut => "timeout".to_owned(),
        }
    }
}

/// How a search is run.
pub struct Search {
    pub command: Vec<std::ffi::OsString>,
    pub base: Scenario,
    pub first_seed: u64,
    pub trials: u64,
    pub out: PathBuf,
    pub per_trial: Duration,
    pub stall: Duration,
    pub leak: u64,
    pub shrink_rounds: u32,
    pub dedup: bool,
    pub budget: crate::budget::Budget,
    /// Passed to the child as `VICTORY_SKIP_MOVIE` (see
    /// `cli::Options::skip_movie`).
    pub skip_movie: Option<String>,
    /// `VICTORY_SPEED` for the child (see `cli::Options::speed_setting`).
    pub speed: Option<String>,
    /// `VICTORY_SCREENSHOT` for the child (see `cli::Options::screenshot`):
    /// a seed search that keeps a fault's frame is what a Status wants.
    pub screenshot: Option<String>,
}

/// What a search found.
#[derive(Default)]
pub struct Found {
    pub elapsed: Duration,
    pub tried: u64,
    pub interesting: u64,
    pub deduped: u64,
    pub kept: Vec<(u64, PathBuf, Verdict)>,
}

impl Found {
    pub fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "tried         {} sessions, {} interesting ({:.1}%), {} unique kept ({} deduped)",
            self.tried,
            self.interesting,
            if self.tried == 0 {
                0.0
            } else {
                100.0 * self.interesting as f64 / self.tried as f64
            },
            self.kept.len(),
            self.deduped,
        )];
        let seconds = self.elapsed.as_secs_f64();
        if self.tried > 0 && seconds > 0.0 {
            lines.push(format!(
                "rate          {:.1} trials/s ({:.2}s for {} trials, {:.1} ms each)",
                self.tried as f64 / seconds,
                seconds,
                self.tried,
                seconds * 1000.0 / self.tried as f64
            ));
        }
        for (seed, path, verdict) in &self.kept {
            lines.push(format!(
                "  seed {seed:>6}  {}  {}",
                verdict.line(),
                path.display()
            ));
        }
        lines
    }
}

/// Runs the search: mutate, run, deduplicate, shrink, keep.
pub fn search(search: &Search) -> Result<Found> {
    std::fs::create_dir_all(&search.out)
        .with_context(|| format!("creating {}", search.out.display()))?;
    let findings = search.out.join("findings");
    std::fs::create_dir_all(&findings)?;
    let began = Instant::now();
    if search.budget.slots > 1 && search.trials > 1 {
        return pool(search, &findings, began);
    }
    let mut found = Found::default();
    let mut seen_sigs: HashSet<String> = HashSet::new();
    for offset in 0..search.trials {
        let seed = search.first_seed.wrapping_add(offset);
        let session = mutate(&search.base, seed);
        let place = match crate::budget::admit(&search.budget) {
            Ok(place) => place,
            Err(why) => {
                tracing::warn!(seed, %why, "stopping the search: the host is full");
                break;
            }
        };
        let verdict = trial(search, &session)?;
        drop(place);
        found.tried += 1;
        if !verdict.interesting() {
            continue;
        }
        found.interesting += 1;
        if search.dedup && !seen_sigs.insert(verdict.signature()) {
            found.deduped += 1;
            continue;
        }
        let smallest = shrink(search, &session, &verdict);
        let path = findings.join(format!("seed-{seed}.txt"));
        smallest.save(&path)?;
        found.kept.push((seed, path, verdict));
    }
    found.elapsed = began.elapsed();
    Ok(found)
}

fn pool(search: &Search, findings: &Path, began: Instant) -> Result<Found> {
    let next = AtomicU64::new(0);
    let found = Mutex::new(Found::default());
    let seen_sigs: Mutex<HashSet<String>> = Mutex::new(HashSet::new());
    let stop = AtomicBool::new(false);
    let starve = AtomicU64::new(0);
    let workers = search.budget.slots.max(1) as usize;

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = &next;
            let found = &found;
            let seen_sigs = &seen_sigs;
            let stop = &stop;
            let starve = &starve;
            scope.spawn(move || {
                loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    // Check if work remains before admitting.
                    if next.load(Ordering::Relaxed) >= search.trials {
                        return;
                    }
                    // Admit BEFORE claiming a seed so a refusal never races `next`
                    // (avoids duplicate/skipped seeds under contention).
                    let place = match crate::budget::admit_reserved(&search.budget) {
                        Ok(place) => {
                            starve.store(0, Ordering::Relaxed);
                            place
                        }
                        Err(why) => {
                            if starve.fetch_add(1, Ordering::Relaxed) + 1 > STARVE_LIMIT {
                                tracing::warn!(%why, "the search stopped: the host stayed full");
                                stop.store(true, Ordering::Relaxed);
                                return;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                    };
                    let offset = next.fetch_add(1, Ordering::Relaxed);
                    if offset >= search.trials {
                        drop(place);
                        return;
                    }
                    let seed = search.first_seed.wrapping_add(offset);
                    let session = mutate(&search.base, seed);
                    let verdict = match trial(search, &session) {
                        Ok(verdict) => verdict,
                        Err(why) => {
                            tracing::warn!(seed, %why, "a trial could not start");
                            drop(place);
                            continue;
                        }
                    };
                    let should_shrink = {
                        let mut f = found.lock();
                        f.tried += 1;
                        if !verdict.interesting() {
                            false
                        } else {
                            f.interesting += 1;
                            if search.dedup && !seen_sigs.lock().insert(verdict.signature()) {
                                f.deduped += 1;
                                false
                            } else {
                                true
                            }
                        }
                    };
                    if !should_shrink {
                        drop(place);
                        continue;
                    }
                    let smallest = shrink(search, &session, &verdict);
                    let path = findings.join(format!("seed-{seed}.txt"));
                    if let Err(why) = smallest.save(&path) {
                        tracing::warn!(seed, %why, "a finding could not be written");
                        drop(place);
                        continue;
                    }
                    tracing::info!(
                        seed,
                        verdict = verdict.line(),
                        path = %path.display(),
                        events = smallest.events.len(),
                        "kept a finding"
                    );
                    found.lock().kept.push((seed, path, verdict));
                    drop(place);
                }
            });
        }
    });

    let mut found = found.into_inner();
    found.elapsed = began.elapsed();
    tracing::info!(
        tried = found.tried,
        interesting = found.interesting,
        kept = found.kept.len(),
        deduped = found.deduped,
        seconds = began.elapsed().as_secs(),
        workers,
        "the search finished"
    );
    Ok(found)
}

/// Runs one session and classifies it.
fn trial(search: &Search, session: &Scenario) -> Result<Verdict> {
    let path = search.out.join(format!("trial-{}.txt", session.seed));
    session.save(&path)?;
    let began = Instant::now();
    let mut cmd = Command::new(&search.command[0]);
    cmd.args(&search.command[1..])
        .env("VICTORY_SCENARIO", &path)
        .envs(crate::headless_setting().map(|v| ("VICTORY_HEADLESS", v)))
        .envs(
            search
                .screenshot
                .as_ref()
                .map(|v| ("VICTORY_SCREENSHOT", v)),
        )
        .envs(
            search
                .skip_movie
                .as_ref()
                .map(|v| ("VICTORY_SKIP_MOVIE", v)),
        )
        .envs(search.speed.as_ref().map(|v| ("VICTORY_SPEED", v)))
        .env(
            "VICTORY_TRACE_FILE",
            search.out.join(format!("calls-{}.txt", session.seed)),
        )
        .env("RUST_BACKTRACE", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    crate::run::prepare(&mut cmd);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning {}", search.command[0].to_string_lossy()))?;
    crate::run::adopt(&child, 0).context("putting the child in its Job Object")?;

    let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let last = Arc::new(Mutex::new(Instant::now()));
    let mut sinks: Vec<Box<dyn std::io::Read + Send>> = Vec::new();
    if let Some(out) = child.stdout.take() {
        sinks.push(Box::new(out));
    }
    if let Some(err) = child.stderr.take() {
        sinks.push(Box::new(err));
    }
    let running = Arc::new(AtomicUsize::new(sinks.len()));
    let readers: Vec<_> = sinks
        .into_iter()
        .map(|sink| {
            let tail = Arc::clone(&tail);
            let last = Arc::clone(&last);
            let running = Arc::clone(&running);
            std::thread::spawn(move || {
                let mut reader = BufReader::new(sink);
                let mut line = Vec::new();
                loop {
                    line.clear();
                    match reader.read_until(b'\n', &mut line) {
                        Ok(0) | Err(_) => {
                            running.fetch_sub(1, Ordering::AcqRel);
                            return;
                        }
                        Ok(_) => {
                            *last.lock() = Instant::now();
                            let s = String::from_utf8_lossy(&line).into_owned();
                            let mut t = tail.lock();
                            if t.len() == TRIAL_TAIL_LINES {
                                t.pop_front();
                            }
                            t.push_back(s);
                        }
                    }
                }
            })
        })
        .collect();

    let mut peak = 0u64;
    let mut sampled = Instant::now();
    let mut stalled = false;
    let mut stall_detail = String::new();
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = crate::run::poll_exit(&mut child)? {
            break Some(status);
        }
        if sampled.elapsed() >= Duration::from_millis(20) {
            peak = peak.max(procfs::resident_of(child.id()));
            sampled = Instant::now();
        }
        if began.elapsed() > search.per_trial {
            timed_out = true;
            end(&mut child);
            break crate::run::reap(&mut child);
        }
        if last.lock().elapsed() > search.stall {
            stalled = true;
            let wchan = procfs::wchan_of(child.id());
            let threads = procfs::threads_of(child.id());
            stall_detail = if !wchan.is_empty() && wchan != "0" {
                format!("{wchan} ({} waiting)", threads.len())
            } else if let Some(first) = threads.first() {
                first.clone()
            } else {
                String::new()
            };
            end(&mut child);
            break crate::run::reap(&mut child);
        }
        std::thread::sleep(if began.elapsed() < Duration::from_millis(500) {
            Duration::from_millis(1)
        } else {
            Duration::from_millis(50)
        });
    };

    let grace = Instant::now() + Duration::from_millis(50);
    while running.load(Ordering::Acquire) > 0 && Instant::now() < grace {
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(readers);
    let _ = std::fs::remove_file(&path);

    let lines = tail.lock().clone();
    // Windows has no signals: a crash is an NTSTATUS exit code (`0xC0000005`), which the
    // `failed` test below already sees.
    let signal: Option<i32> = status.and_then(|s| {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            s.signal()
        }
        #[cfg(not(unix))]
        {
            let _ = s;
            None
        }
    });
    let panicked = lines.iter().any(|l| l.contains("panicked at"));
    let failed = status.and_then(|s| s.code()).is_some_and(|code| code != 0);

    let verdict = if timed_out {
        Verdict::TimedOut
    } else if stalled {
        Verdict::Stalled {
            detail: stall_detail,
        }
    } else if let Some(signal) = signal {
        Verdict::Crashed {
            why: format!("signal {signal}"),
        }
    } else if panicked {
        let line = lines
            .iter()
            .find(|l| l.contains("panicked at"))
            .map(|l| l.trim().to_owned())
            .unwrap_or_else(|| "panicked".to_owned());
        Verdict::Crashed { why: line }
    } else if failed {
        let code = status.and_then(|s| s.code()).unwrap_or(-1);
        let why = lines
            .iter()
            .find(|l| l.contains("VIctory:"))
            .or_else(|| lines.iter().rev().find(|l| !l.trim().is_empty()))
            .map(|l| l.trim().to_owned())
            .unwrap_or_else(|| "no output".to_owned());
        Verdict::Crashed {
            why: format!("exit {code}: {why}"),
        }
    } else if peak > search.leak && search.leak > 0 {
        Verdict::Leaked { peak }
    } else {
        Verdict::Fine
    };
    Ok(verdict)
}

/// Reduces `session` towards the smallest session that still fails the same way.
pub fn shrink(search: &Search, session: &Scenario, original: &Verdict) -> Scenario {
    let mut best = session.clone();
    let mut budget = search.shrink_rounds;
    let mut step = best.events.len() / 2;
    while budget > 0 && step > 0 && !best.events.is_empty() {
        budget -= 1;
        let mut changed = false;
        let mut at = 0;
        while at < best.events.len() && budget > 0 {
            let mut candidate = best.clone();
            let end_idx = (at + step).min(candidate.events.len());
            candidate.events.drain(at..end_idx);
            if let Ok(verdict) = trial(search, &candidate) {
                budget = budget.saturating_sub(1);
                if std::mem::discriminant(&verdict) == std::mem::discriminant(original) {
                    best = candidate;
                    changed = true;
                    continue;
                }
            }
            at += step;
        }
        if !changed {
            step /= 2;
        }
    }
    best
}
