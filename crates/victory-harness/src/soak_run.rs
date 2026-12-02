//! Single-run execution engine: spawns the child, watches liveness, RSS,
//! `--watch` memory targets, and captures stall stacks before killing.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

use anyhow::{Context, Result};
use parking_lot::Mutex;

use crate::cli::{Options, WatchSpec};
use crate::gpu_lines::GpuSummary;
use crate::procfs::{self, MemReader};
use crate::report::{Progress, Report, WatchReport, strip_ansi};
use crate::run::end;
use crate::{headless_setting, sample};

/// How many of the child's last lines the report keeps.
const TAIL_LINES: usize = 2000;
/// How often the reader thread samples the child's RSS.
const RSS_SAMPLE: Duration = Duration::from_millis(50);
/// How often a run's CPU and I/O counters are read while it is alive.
const SAMPLE_CLOCK: Duration = Duration::from_millis(10);
/// How long a child may sit at zero resident memory before the harness takes
/// it for gone and stops watching. Long enough that a genuinely empty page set
/// (a process that has just forked) is not mistaken for one, short enough that
/// a reaped child never costs a stall timeout.
const EMPTY_GRACE: Duration = Duration::from_secs(1);
/// Unique trace sequence so parallel runs never collide on the same `calls-*.txt`.
static TRACE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Runs the workload once and returns its report.
pub fn soak(options: &Options, max_rss: u64, attempt_id: u64) -> Result<Report> {
    soak_with_env(options, max_rss, attempt_id, &[])
}

/// Runs the workload once with additional child environment variables.
pub fn soak_with_env(
    options: &Options,
    max_rss: u64,
    attempt_id: u64,
    extra_env: &[(&str, &str)],
) -> Result<Report> {
    let rss_start = resident();
    let began = Instant::now();
    let seq = TRACE_SEQ.fetch_add(1, Ordering::Relaxed);
    let trace_file = options.out.join(format!(
        "calls-{attempt_id}-{}-{seq}.txt",
        std::process::id()
    ));

    // The whole log, beside the report: the report keeps a filtered tail, and
    // the INFO line that says what a run was doing is usually not in it. A
    // caller that named a log file keeps its own.
    let log_file = std::env::var_os("VICTORY_LOG_FILE").unwrap_or_else(|| {
        let ours = options.out.join(format!("run-{attempt_id}-{seq}.log"));
        // The child appends; a file left by an earlier soak into this folder
        // would make two runs one log.
        let _ = std::fs::remove_file(&ours);
        ours.into_os_string()
    });

    let seh_trace = std::env::var_os("VICTORY_SEH_TRACE")
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_else(|| "1".to_owned());

    let frame_dump_path = options.frame_dump.then(|| {
        let p = options.out.join("frame-dump.txt");
        let _ = std::fs::remove_file(&p);
        p
    });

    let mut cmd = Command::new(&options.command[0]);
    cmd.args(&options.command[1..])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("RUST_BACKTRACE", "1")
        .env("VICTORY_SEH_TRACE", seh_trace)
        .envs(headless_setting().map(|v| ("VICTORY_HEADLESS", v)))
        .env("VICTORY_TRACE_FILE", &trace_file)
        .env("VICTORY_LOG_FILE", &log_file)
        .envs(frame_dump_path.as_ref().map(|p| ("VICTORY_FRAME_DUMP", p)))
        .envs(
            options
                .scenario
                .as_ref()
                .map(|path| ("VICTORY_SCENARIO", path)),
        )
        .envs(
            options
                .break_rva
                .as_ref()
                .map(|v| ("VICTORY_BREAK_RVA", v)),
        )
        .envs(options.hle_ret.as_ref().map(|v| ("VICTORY_HLE_RET", v)))
        .envs(options.patch.as_ref().map(|v| ("VICTORY_TITLE_PATCH", v)))
        .envs(options.screenshot.as_ref().map(|v| ("VICTORY_SCREENSHOT", v)))
        // The directory is always stated, never left to the child's default
        // ("."): `Report::picture` reads `current.png` from this directory, and
        // a run whose capture landed in the child's working directory was a run
        // the harness reported as "no picture" while the file existed.
        .envs(
            options
                .screenshot
                .as_ref()
                .map(|_| ("VICTORY_SCREENSHOT_DIR", screenshot_dir(options))),
        )
        .envs(options.skip_movie.as_ref().map(|v| ("VICTORY_SKIP_MOVIE", v)))
        .envs(options.speed_setting().map(|v| ("VICTORY_SPEED", v)))
        .envs(
            options
                .draw_limit
                .map(|n| ("VICTORY_DRAW_LIMIT", n.to_string())),
        )
        .envs(options.dump_passes.then_some(("VICTORY_PASS_TARGETS", "1")))
        .envs(extra_env.iter().copied());
    // Said here as well as by the child: the harness is what decided it, and
    // a run whose report keeps only the child's last lines would otherwise
    // never show which way movies were asked for.
    println!(
        "movies         VICTORY_SKIP_MOVIE={}",
        options.skip_movie.as_deref().unwrap_or("(unset: the title's own)")
    );
    println!(
        "speed          VICTORY_SPEED={}",
        options.speed_setting().unwrap_or_else(|| "1 (real time)".to_owned())
    );
    #[cfg(unix)]
    cmd.process_group(0);
    // No core dump: a crash is a report, not a 9 GiB file.
    //
    // The title's address space is the whole console's, so a fault in it makes
    // the kernel write gigabytes of core before the process is reapable --
    // seconds to minutes during which the run looks exactly like a stall (the
    // threads sit in `coredump_task_exit`, at 0% CPU, writing nothing to the
    // pipe) and the harness waits out its stall timer for a process that had
    // already died. Its RSS is the whole point: the run is over at the fault,
    // and the trace, the stacks and the fault site are all in the report.
    #[cfg(unix)]
    unsafe {
        use std::os::unix::process::CommandExt;
        cmd.pre_exec(|| {
            let none = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: `setrlimit` on our own process, in the child between
            // fork and exec, where nothing else is running.
            if libc::setrlimit(libc::RLIMIT_CORE, &none) != 0 {
                tracing::debug!("could not turn core dumps off for the run");
            }
            Ok(())
        });
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning {}", options.command[0].to_string_lossy()))?;

    let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let last = Arc::new(Mutex::new(Instant::now()));
    let peak = Arc::new(AtomicU64::new(0));
    let image_base = Arc::new(AtomicU64::new(0));
    let active_readers = Arc::new(AtomicUsize::new(0));
    let stop_matched = Arc::new(AtomicBool::new(false));
    let stop_on: Arc<Option<String>> = Arc::new(options.stop_on.clone());
    let until_frame = options.until_frame;
    let wait_shot = options.screenshot.is_some();

    let watch_specs: Arc<Vec<WatchSpec>> = Arc::new(options.watches.clone());
    let seen_mappings: Arc<Mutex<Vec<Option<String>>>> =
        Arc::new(Mutex::new(vec![None; options.watches.len()]));
    let mut seen_words: Vec<Vec<u64>> = vec![Vec::new(); options.watches.len()];

    let collector = spawn_collector(
        &mut child,
        Arc::clone(&tail),
        Arc::clone(&last),
        Arc::clone(&peak),
        Arc::clone(&image_base),
        Arc::clone(&active_readers),
        Arc::clone(&stop_on),
        until_frame,
        wait_shot,
        Arc::clone(&stop_matched),
        Arc::clone(&watch_specs),
        Arc::clone(&seen_mappings),
    );

    let profiled = options.cpu.then(|| crate::env_banner::Hotspots::start(options));
    let cost_start = sample::Sample::take(child.id()).unwrap_or_default();
    let mut cost_last = cost_start;
    let mut cost_sampled = Instant::now();
    let mut mem_reader = MemReader::new(child.id());
    let mut rss_peak = rss_start.max(cost_start.rss);
    let vram_sampler = crate::vram_proc::Sampler::start(child.id());
    let mut stalled = false;
    let mut stall_kind = String::new();
    let mut waiting_in = String::new();
    let mut waiting_threads: Vec<String> = Vec::new();
    let mut stall_stacks: Vec<String> = Vec::new();
    let mut snapshots: Vec<crate::stacks_at::Snapshot> = Vec::new();
    let mut stopped = None;
    let mut passed_early = false;
    let mut empty_since: Option<Instant> = None;

    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if stop_matched.load(Ordering::Acquire) {
            passed_early = true;
            stopped = Some(if until_frame.is_some() {
                "reached --until-frame"
            } else {
                "reached --stop-on"
            });
            end(&mut child);
            break crate::run::reap(&mut child);
        }
        if cost_sampled.elapsed() >= SAMPLE_CLOCK {
            if let Some(now) = sample::Sample::take(child.id()) {
                cost_last = now;
            }
            cost_sampled = Instant::now();
        }
        // Reuse `/proc/<pid>/stat`'s RSS instead of opening `/proc/<pid>/status` twice per poll.
        let current_rss = if cost_last.rss > 0 {
            cost_last.rss
        } else {
            procfs::resident_of(child.id())
        };
        rss_peak = rss_peak
            .max(current_rss)
            .max(peak.load(Ordering::Relaxed));

        if !options.watches.is_empty() {
            let base = {
                let b = image_base.load(Ordering::Acquire);
                (b != 0).then_some(b)
            };
            for (idx, spec) in options.watches.iter().enumerate() {
                if let Some(addr) = spec.resolve(base)
                    && let Some(word) = mem_reader.read_word(addr)
                    && seen_words[idx].last() != Some(&word)
                {
                    seen_words[idx].push(word);
                }
            }
        }

        if max_rss > 0 && current_rss > max_rss {
            tracing::warn!(ceiling = max_rss, "killed a run past its RSS ceiling");
            end(&mut child);
            stopped = Some("past its RSS ceiling");
            break crate::run::reap(&mut child);
        }
        // RSS at zero is a child with no resident pages, and in practice that
        // is a child that is gone: `/proc/<pid>/stat` stops answering the
        // moment the process is reaped by someone else, `resident_of` answers
        // 0, and the poll loop below would keep waiting for output that
        // nothing left alive can write. Tried `try_wait` first, so this is a
        // child the kernel still lists (a zombie of ours) or one whose stat
        // has gone: either way there is no run left to watch, and waiting on
        // it is the hang.
        if current_rss == 0 && rss_start > 0 {
            if empty_since.is_none() {
                empty_since = Some(Instant::now());
            } else if empty_since.is_some_and(|at| at.elapsed() > EMPTY_GRACE) {
                end(&mut child);
                stopped = Some("the child held no memory: nothing left to watch");
                break crate::run::reap(&mut child);
            }
        } else {
            empty_since = None;
        }
        if let Some(&at) = options.stacks_at.get(snapshots.len())
            && began.elapsed() >= at
        {
            snapshots.push(crate::stacks_at::take(child.id(), began.elapsed(), &tail));
        }
        if began.elapsed() > options.for_duration {
            end(&mut child);
            stopped = Some("ran past --for");
            break crate::run::reap(&mut child);
        }
        if last.lock().elapsed() > options.stall {
            stalled = true;
            let probe_before = sample::Sample::take(child.id()).unwrap_or(cost_last);
            std::thread::sleep(Duration::from_millis(150));
            let probe_after = sample::Sample::take(child.id()).unwrap_or(probe_before);
            let delta = probe_after.since(&probe_before);
            stall_kind = crate::stall_fmt::classify_stall(delta.cpu_ticks, delta.read_bytes);
            waiting_in = procfs::wchan_of(child.id());
            waiting_threads = procfs::threads_of(child.id());
            stall_stacks = crate::stall_fmt::format_stall_stacks(
                &options.command,
                &procfs::capture_stall_stacks(child.id(), &tail),
            );
            end(&mut child);
            stopped = Some("stalled: no output");
            break crate::run::reap(&mut child);
        }
        std::thread::sleep(if options.period_set || began.elapsed() >= Duration::from_secs(2) {
            options.period
        } else {
            options.period.min(Duration::from_millis(5))
        });
    };

    let ran = began.elapsed();
    let vram = vram_sampler.finish();
    // Wait for reader threads to drain the final fault/backtrace lines BEFORE cloning `tail`.
    // Bounded grace prevents a leaked grandchild fd from hanging the harness.
    let drain_deadline = Instant::now() + Duration::from_millis(1000);
    while active_readers.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    if active_readers.load(Ordering::Acquire) == 0 {
        let _ = collector.join();
    }

    let rss_peak = rss_peak
        .max(peak.load(Ordering::Relaxed))
        .max(cost_last.rss);
    let rss_end = if rss_peak > 0 { rss_peak } else { rss_start };
    let cost = cost_last.since(&cost_start);
    let frames = options
        .timeline
        .as_deref()
        .map(sample::Frames::load)
        .unwrap_or_default();
    let tail = tail.lock().clone();

    let signal = status.and_then(|s| {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            s.signal()
        }
        #[cfg(not(unix))]
        {
            None
        }
    });
    let panicked = tail.iter().any(|l| l.contains("panicked at"));
    let crashed = (stopped.is_none()
        && (signal.is_some() || status.is_some_and(|s| !s.success())))
        || panicked;

    if let Some(profiler) = profiled {
        profiler.stop();
    }

    let base = {
        let b = image_base.load(Ordering::Acquire);
        (b != 0).then_some(b)
    };
    let mappings = seen_mappings.lock().clone();
    let watches: Vec<WatchReport> = options
        .watches
        .iter()
        .enumerate()
        .map(|(i, spec)| WatchReport {
            spec: spec.label(),
            address: spec.resolve(base),
            mapping: mappings.get(i).cloned().flatten(),
            words: std::mem::take(&mut seen_words[i]),
        })
        .collect();

    let trace_opt = trace_file.exists().then_some(trace_file);
    let progress = Progress::from_output(&tail, trace_opt.as_deref(), ran, crashed);
    let gpu = GpuSummary::from_output(&tail);
    // A lost device and a blank picture are the two facts a run's frames and
    // exit code cannot state, and both are read from what the run left behind.
    let lost = crate::picture::losses(tail.iter());
    let capture = (
        options.screenshot.clone(),
        tail.iter().filter(|l| l.contains("a screenshot was written")).count(),
        tail.iter()
            .filter(|l| l.contains("a screenshot could not be written"))
            .count(),
    );
    let picture = options
        .screenshot
        .as_ref()
        .and_then(|_| screenshot_file(options))
        .and_then(|path| match crate::picture::picture(&path) {
            Ok(picture) => Some(picture),
            Err(why) => {
                tracing::debug!(%why, "the captured frame could not be read back");
                None
            }
        });

    let frame_dump = frame_dump_path
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|text| text.lines().map(str::to_owned).collect())
        .unwrap_or_default();

    Ok(Report {
        ran,
        status,
        crashed,
        stopped,
        passed_early,
        tail,
        stalled,
        stall_kind,
        waiting_in,
        waiting_threads,
        stall_stacks,
        stacks_at: crate::stacks_at::report(&options.command, &snapshots),
        rss_start,
        rss_end,
        rss_peak,
        vram,
        cost,
        frames,
        gpu,
        signal,
        watches,
        progress,
        trace_file: trace_opt,
        lost,
        picture,
        capture,
        overrides: crate::env_banner::collect(options),
        frame_dump,
    })
}

/// The directory a `--screenshot` writes into: `--screenshot-dir` when given,
/// and the run's own `--out` otherwise.
fn screenshot_dir(options: &Options) -> std::ffi::OsString {
    options
        .screenshot_dir
        .clone()
        .map(std::ffi::OsString::from)
        .unwrap_or_else(|| options.out.clone().into_os_string())
}

/// The file a `--screenshot` wrote, from the flag and the directory it was
/// given: the child names it `current.png`, in `--screenshot-dir` or beside the
/// report (`VICTORY_SCREENSHOT_DIR` default).
fn screenshot_file(options: &Options) -> Option<PathBuf> {
    options.screenshot.as_ref()?;
    let path = PathBuf::from(screenshot_dir(options)).join("current.png");
    path.exists().then_some(path)
}

#[allow(clippy::too_many_arguments)]
fn spawn_collector(
    child: &mut std::process::Child,
    tail: Arc<Mutex<VecDeque<String>>>,
    last: Arc<Mutex<Instant>>,
    peak: Arc<AtomicU64>,
    image_base: Arc<AtomicU64>,
    active_readers: Arc<AtomicUsize>,
    stop_on: Arc<Option<String>>,
    until_frame: Option<u64>,
    wait_shot: bool,
    stop_matched: Arc<AtomicBool>,
    watch_specs: Arc<Vec<WatchSpec>>,
    seen_mappings: Arc<Mutex<Vec<Option<String>>>>,
) -> std::thread::JoinHandle<()> {
    let pid = child.id();
    let frame_reached = Arc::new(AtomicBool::new(false));
    let mut sinks: Vec<Box<dyn std::io::Read + Send>> = Vec::new();
    if let Some(out) = child.stdout.take() {
        sinks.push(Box::new(out));
    }
    if let Some(err) = child.stderr.take() {
        sinks.push(Box::new(err));
    }
    active_readers.store(sinks.len(), Ordering::Release);
    std::thread::spawn(move || {
        let readers: Vec<_> = sinks
            .into_iter()
            .map(|sink| {
                let tail = Arc::clone(&tail);
                let last = Arc::clone(&last);
                let peak = Arc::clone(&peak);
                let image_base = Arc::clone(&image_base);
                let active_readers = Arc::clone(&active_readers);
                let stop_on = Arc::clone(&stop_on);
                let stop_matched = Arc::clone(&stop_matched);
                let frame_reached = Arc::clone(&frame_reached);
                let watch_specs = Arc::clone(&watch_specs);
                let seen_mappings = Arc::clone(&seen_mappings);
                std::thread::spawn(move || {
                    let mut last_sample = Instant::now() - RSS_SAMPLE;
                    for line in BufReader::new(sink).lines() {
                        let Ok(line) = line else { break };
                        // Matched on the line as it reads, not as it is coloured:
                        // the child's log puts ANSI codes around every
                        // `field=value`, so `reads=16384` was never in the raw line.
                        if let Some(needle) = stop_on.as_deref()
                            && (line.contains(needle)
                                || (line.contains('\x1b') && strip_ansi(&line).contains(needle)))
                        {
                            stop_matched.store(true, Ordering::Release);
                        }
                        if let Some(target) = until_frame {
                            let clean = strip_ansi(&line);
                            if let Some(f) = crate::env_banner::parse_frame_number(&clean)
                                && f >= target
                            {
                                frame_reached.store(true, Ordering::Release);
                                if !wait_shot || clean.contains("a screenshot was written") {
                                    stop_matched.store(true, Ordering::Release);
                                }
                            } else if wait_shot
                                && frame_reached.load(Ordering::Acquire)
                                && clean.contains("a screenshot was written")
                            {
                                stop_matched.store(true, Ordering::Release);
                            }
                        }
                        if last_sample.elapsed() >= RSS_SAMPLE {
                            peak.fetch_max(procfs::resident_of(pid), Ordering::Relaxed);
                            last_sample = Instant::now();
                        }
                        if image_base.load(Ordering::Relaxed) == 0
                            && let Some(base) = parse_mapped_base(&line)
                        {
                            image_base.store(base, Ordering::Release);
                        }
                        if !watch_specs.is_empty() {
                            let base = {
                                let b = image_base.load(Ordering::Acquire);
                                (b != 0).then_some(b)
                            };
                            let mut maps = seen_mappings.lock();
                            for (idx, spec) in watch_specs.iter().enumerate() {
                                if maps[idx].is_none()
                                    && let Some(addr) = spec.resolve(base)
                                    && let Some(what) = procfs::mapping_of(pid, addr)
                                {
                                    maps[idx] = Some(what);
                                }
                            }
                        }
                        *last.lock() = Instant::now();
                        let mut tail = tail.lock();
                        if tail.len() == TAIL_LINES {
                            tail.pop_front();
                        }
                        tail.push_back(line);
                    }
                    active_readers.fetch_sub(1, Ordering::AcqRel);
                })
            })
            .collect();
        for reader in readers {
            let _ = reader.join();
        }
    })
}

/// Parses `mapped at      0x140000000 (preferred ...)` from `victory run` stdout.
fn parse_mapped_base(line: &str) -> Option<u64> {
    let clean = strip_ansi(line);
    let rest = clean.trim().strip_prefix("mapped at")?;
    let tok = rest.split_whitespace().next()?;
    let hex = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

fn resident() -> u64 {
    memory_stats::memory_stats()
        .map(|stats| stats.physical_mem as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mapped_base_line() {
        assert_eq!(
            parse_mapped_base("mapped at      0x140000000 (preferred 0x140000000)"),
            Some(0x140000000)
        );
        assert_eq!(parse_mapped_base("other line"), None);
    }
}
