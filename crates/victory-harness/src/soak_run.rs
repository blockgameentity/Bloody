//! Single-run execution engine: spawns the child, watches liveness, RSS,
//! `--watch` memory targets, and captures stall stacks before killing.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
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
use crate::report::{Progress, Report, WatchReport};
use crate::run::{end, end_gracefully};
use crate::soak_paths::{resident, screenshot_dir, screenshot_file};
use crate::{headless_setting, sample};

/// How often a run's CPU and I/O counters are read while it is alive.
const SAMPLE_CLOCK: Duration = Duration::from_millis(10);
/// How often `/proc/<pid>/smaps_rollup` is sampled for the child's
/// proportional set size (PSS) ceiling check and report.
const PSS_CLOCK: Duration = Duration::from_secs(1);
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
    // Every run starts right away without per-boot GPU guard lockouts.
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

    let timeline_path = options.timeline.as_ref().map(|path| {
        if path.is_absolute() {
            path.clone()
        } else {
            options.out.join(path)
        }
    });
    let _ = timeline_path
        .as_ref()
        .map(|path| std::fs::remove_file(path));

    let frame_dump_path = options.frame_dump.then(|| {
        let p = options.out.join("frame-dump.txt");
        let _ = std::fs::remove_file(&p);
        p
    });

    let frame_capture_dir = options.frame_capture.is_some().then(|| options.out.join("capture"));
    let frame_capture_env: Vec<(&str, String)> = match (&options.frame_capture, &frame_capture_dir) {
        (Some(pick), Some(dir)) => {
            let _ = std::fs::create_dir_all(dir);
            let mut env = crate::frame_capture::Pick::parse(pick).map(|p| p.env(dir)).unwrap_or_default();
            env.push(("VICTORY_CAPTURE_MAX_MIB", std::env::var("VICTORY_CAPTURE_MAX_MIB").unwrap_or_else(|_| crate::frame_capture::Pick::MAX_MIB.to_string())));
            env
        }
        _ => Vec::new(),
    };
    let paths = crate::soak_paths::RunPaths::new(options, attempt_id, seq);
    let pipeline_stats = &paths.pipeline_stats;
    let gpu_stats_path = &paths.gpu_stats;
    let counters_path = &paths.counters;
    let window_stats_path = &paths.window_stats;
    let fault_path = &paths.device_fault;
    let range_probe_path = &paths.range_probe;
    let trace_dt_path = &paths.trace_dt;
    let seeded_data = match options.seed_data.as_deref() {
        Some(src) => {
            let dst = crate::data_dir::seeded_dest(&options.out, attempt_id);
            crate::data_dir::seed_into(src, &dst)?;
            Some(dst)
        }
        None => None,
    };

    let mut cmd = Command::new(&options.command[0]);
    // `--window` is the one way a soak child is not headless: it says nothing, and
    // an exported `VICTORY_HEADLESS` does not leak in.
    let headless = (!options.window).then(crate::headless_setting).flatten();
    cmd.args(&options.command[1..])
        .current_dir(options.cwd.as_deref().unwrap_or_else(|| Path::new(".")))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("RUST_BACKTRACE", "1")
        .env_remove("VICTORY_HEADLESS")
        .envs(headless.map(|v| ("VICTORY_HEADLESS", v)))
        .envs(
            // A windowed run with `VICTORY_PAD` unset reads the real devices (live input),
            // so nothing presses A and the title sits on its start screen: a soak
            // keeps the scripted pad unless the caller chose one.
            (options.window && std::env::var_os("VICTORY_PAD").is_none())
                .then_some(("VICTORY_PAD", "default")),
        )
        .env("VICTORY_SEH_TRACE", seh_trace)
        .env("VICTORY_TRACE_FILE", &trace_file)
        .env("VICTORY_WINDOW_STATS", &window_stats_path)
        .env("VICTORY_LOG_FILE", &log_file)
        .env("VICTORY_PIPELINE_STATS", &pipeline_stats)
        .env("VICTORY_GPU_STATS", &gpu_stats_path)
        .env("VICTORY_COUNTERS", &counters_path)
        .env("VICTORY_DEVICE_FAULT", &fault_path)
        .env("MIMALLOC_PURGE_DELAY", std::env::var("MIMALLOC_PURGE_DELAY").unwrap_or("10".into()))
        .env("MIMALLOC_ARENA_EAGER_COMMIT", std::env::var("MIMALLOC_ARENA_EAGER_COMMIT").unwrap_or("0".into()))
        .envs(seeded_data.as_ref().map(|p| ("VICTORY_DATA_DIR", p)))
        .envs(frame_dump_path.as_ref().map(|p| ("VICTORY_FRAME_DUMP", p)))
        .envs(frame_capture_env.iter().map(|(k, v)| (*k, v)))
        .envs(options.pass_dump.map(|f| ("VICTORY_PASS_DUMP", f.to_string())))
        .envs((options.validate || options.gpu_av).then_some((
            "VK_INSTANCE_LAYERS",
            "VK_LAYER_KHRONOS_validation",
        )))
        .envs(options.gpu_av.then_some((
            "VK_LAYER_ENABLES",
            "VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT",
        )))
        .envs(
            range_probe_path
                .as_ref()
                .map(|p| (crate::report_range_probe::SWITCH, p)),
        )
        .envs(
            trace_dt_path
                .as_ref()
                .map(|p| (crate::report_trace_dt::SWITCH, p)),
        )
        .envs(timeline_path.as_ref().map(|p| ("VICTORY_TIMELINE", p)))
        .envs(
            options
                .scenario
                .as_ref()
                .map(|path| ("VICTORY_SCENARIO", path)),
        )
        .envs(options.break_rva.as_ref().map(|v| ("VICTORY_BREAK_RVA", v)))
        .envs(
            options
                .watch_write
                .as_ref()
                .map(|v| ("VICTORY_WATCH_WRITE", v)),
        )
        .envs(options.hle_ret.as_ref().map(|v| ("VICTORY_HLE_RET", v)))
        .envs(options.patch.as_ref().map(|v| ("VICTORY_TITLE_PATCH", v)))
        .envs(
            options
                .screenshot
                .as_ref()
                .map(|v| ("VICTORY_SCREENSHOT", v)),
        )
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
        // A windowed run with a capture also keeps what the window was given
        // (`window.png`, once a second), next to the title's own `current.png`.
        .envs((options.window && options.screenshot.is_some()).then(|| {
            (
                "VICTORY_WINDOW_CAPTURE",
                PathBuf::from(screenshot_dir(options)).join("window.png"),
            )
        }))
        .envs(
            options
                .skip_movie
                .as_ref()
                .map(|v| ("VICTORY_SKIP_MOVIE", v)),
        )
        .envs(options.speed_setting().map(|v| ("VICTORY_SPEED", v)))
        .envs(
            options
                .frame_step
                .map(|ms| ("VICTORY_FRAME_STEP", ms.to_string())),
        )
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
        options
            .skip_movie
            .as_deref()
            .unwrap_or("(unset: the title's own)")
    );
    if let (Some(src), Some(dst)) = (options.seed_data.as_deref(), seeded_data.as_deref()) {
        println!(
            "data dir       seeded {} -> {}",
            src.display(),
            dst.display()
        );
    } else if let Some(line) = crate::data_dir::warning() {
        println!("{line}");
    }
    println!(
        "speed          VICTORY_SPEED={}",
        options
            .speed_setting()
            .unwrap_or_else(|| "1 (real time)".to_owned())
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
            // Die with the soak: an orphan keeps the GPU and `scripts/gpu`'s flock (fd 9).
            // SAFETY: prctl on our own process between fork and exec; the forking
            // thread waits on this child below, so it outlives it.
            #[cfg(target_os = "linux")]
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning {}", options.command[0].to_string_lossy()))?;

    let child_began = Instant::now();
    let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let last = Arc::new(Mutex::new(Instant::now()));
    let peak = Arc::new(AtomicU64::new(0));
    let image_base = Arc::new(AtomicU64::new(0));
    let active_readers = Arc::new(AtomicUsize::new(0));
    let stop_matched = Arc::new(AtomicBool::new(false));
    let stop_on: Arc<Option<String>> = Arc::new(options.stop_on.clone().or_else(|| options.frame_capture.is_some().then(|| crate::frame_capture::WRITTEN_LINE.to_owned())));
    let until_frame = options.until_frame;
    let wait_shot = options.screenshot.is_some();

    let watch_specs: Arc<Vec<WatchSpec>> = Arc::new(options.watches.clone());
    let seen_mappings: Arc<Mutex<Vec<Option<String>>>> =
        Arc::new(Mutex::new(vec![None; options.watches.len()]));
    let mut seen_words: Vec<Vec<u64>> = vec![Vec::new(); options.watches.len()];
    let timeline_wait = Arc::new(AtomicU64::new(0));

    let collector = crate::collector::spawn_collector(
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
        Arc::clone(&timeline_wait),
    );

    let profiled = options
        .cpu
        .then(|| crate::env_banner::Hotspots::start(options));
    let cost_start = sample::Sample::take(child.id()).unwrap_or_default();
    let mut cost_last = cost_start;
    let mut cost_sampled = Instant::now();
    let mut mem_reader = MemReader::new(child.id());
    let mut rss_peak = rss_start.max(cost_start.rss);
    let pss_start = {
        let p = procfs::pss_of(child.id());
        if p > 0 { p } else { rss_peak }
    };
    let mut current_pss = pss_start;
    let mut pss_peak = pss_start;
    let mut pss_sampled = Instant::now();
    let vram_sampler = crate::vram_proc::Sampler::start(child.id());
    let mut thread_cpu = crate::thread_cpu::Sampler::start(child.id(), Some(window_stats_path.as_path()));
    let mut stalled = false;
    let mut stall_kind = String::new();
    let mut waiting_in = String::new();
    let mut waiting_threads: Vec<String> = Vec::new();
    let mut stall_stacks: Vec<String> = Vec::new();
    let mut snapshots: Vec<crate::stacks_at::Snapshot> = Vec::new();
    let mut stopped = None;
    let mut passed_early = false;
    let mut empty_since: Option<Instant> = None;

    let mut stop_matched_at: Option<Instant> = None;
    let mut world_tracker = options
        .stop_on_world
        .map(crate::bisect_world::WorldStopTracker::new);
    let mut world_reached_at: Option<Instant> = None;
    let passes_md_path = options.out.join("passes.md");
    let status = loop {
        if let Some(status) = child.try_wait()? {
            // The child ended on its own: with no reason recorded, one run's
            // report read `exit still running` and every later line was a
            // post-mortem of a process that was already gone. Said here, where
            // the exit is first seen, so `stopped` always names the end.
            if stopped.is_none() {
                stopped = Some(if status.success() {
                    "exited on its own (success)"
                } else {
                    "exited on its own (non-zero)"
                });
            }
            break Some(status);
        }
        if let Some(tracker) = world_tracker.as_mut() {
            if world_reached_at.is_none()
                && tracker.poll(frame_dump_path.as_deref(), &passes_md_path, &tail.lock())
            {
                world_reached_at = Some(Instant::now());
            }
            if let Some(reached_at) = world_reached_at {
                // Allow a short capture grace window so final frame-dump & screenshot land.
                let grace = if options.frame_dump || options.screenshot.is_some() || options.frame_capture.is_some() {
                    options.stop_after.max(Duration::from_secs(2))
                } else {
                    options.stop_after
                };
                if reached_at.elapsed() >= grace {
                    passed_early = true;
                    stopped = Some("reached --stop-on-world");
                    end_gracefully(&mut child);
                    break crate::run::reap(&mut child);
                }
            }
        }
        if stop_matched.load(Ordering::Acquire) {
            let matched_at = *stop_matched_at.get_or_insert_with(Instant::now);
            if matched_at.elapsed() >= options.stop_after {
                passed_early = true;
                stopped = Some(if until_frame.is_some() {
                    "reached --until-frame"
                } else {
                    "reached --stop-on"
                });
                end_gracefully(&mut child);
                break crate::run::reap(&mut child);
            }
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
        rss_peak = rss_peak.max(current_rss).max(peak.load(Ordering::Relaxed));
        if pss_sampled.elapsed() >= PSS_CLOCK {
            let p = procfs::pss_of(child.id());
            current_pss = if p > 0 { p } else { current_rss };
            pss_peak = pss_peak.max(current_pss);
            pss_sampled = Instant::now();
        }
        thread_cpu.tick(child.id(), Some(window_stats_path.as_path()));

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

        if max_rss > 0 && current_pss > max_rss {
            tracing::warn!(
                pss_mib = current_pss >> 20,
                rss_mib = current_rss >> 20,
                ceiling_mib = max_rss >> 20,
                "killed a run past its PSS ceiling"
            );
            end(&mut child);
            stopped = Some("past its PSS ceiling");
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
        if let Some(sig) = crate::interrupt::requested() {
            println!(
                "interrupted   {} to the soak: stopping the run, writing the report from what it has",
                crate::interrupt::name(sig)
            );
            end_gracefully(&mut child);
            stopped = Some("interrupted by a signal");
            break crate::run::reap(&mut child);
        }
        if !options.max_wall.is_zero() && child_began.elapsed() > options.max_wall {
            end_gracefully(&mut child);
            stopped = Some("ran past --max-wall");
            break crate::run::reap(&mut child);
        }
        if began.elapsed() > options.for_duration {
            end_gracefully(&mut child);
            stopped = Some("ran past --for");
            break crate::run::reap(&mut child);
        }
        // A GPU timeline stuck on one value is a stall however much the
        // child logs: its "still waiting" lines every 2 s kept the stall
        // timer from ever firing, and a hung channel (kernel Xid 109) burned
        // the whole --for.
        let frozen = !options.frozen_after.is_zero()
            && timeline_wait.load(Ordering::Acquire) >= options.frozen_after.as_millis() as u64;
        if frozen || last.lock().elapsed() > options.stall {
            stalled = true;
            let probe_before = sample::Sample::take(child.id()).unwrap_or(cost_last);
            std::thread::sleep(Duration::from_millis(150));
            let probe_after = sample::Sample::take(child.id()).unwrap_or(probe_before);
            let delta = probe_after.since(&probe_before);
            stall_kind = crate::stall_fmt::classify_stall(delta.cpu_ticks, delta.read_bytes);
            if frozen {
                let ms = timeline_wait.load(Ordering::Acquire);
                stall_kind =
                    format!("GPU TIMELINE FROZEN ({ms} ms on one submission; {stall_kind})");
                vram_sampler.halt();
            }
            waiting_in = procfs::wchan_of(child.id());
            waiting_threads = procfs::threads_of(child.id());
            stall_stacks = crate::stall_fmt::format_stall_stacks(
                &options.command,
                &procfs::capture_stall_stacks(child.id(), &tail),
            );
            end(&mut child);
            stopped = Some(if frozen {
                "stalled: GPU timeline frozen"
            } else {
                "stalled: no output"
            });
            break crate::run::reap(&mut child);
        }
        std::thread::sleep(
            if options.period_set || began.elapsed() >= Duration::from_secs(2) {
                options.period
            } else {
                options.period.min(Duration::from_millis(5))
            },
        );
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
    let pss_peak = pss_peak.max(pss_start);
    let pss_end = if current_pss > 0 { current_pss } else { pss_peak };
    let cost = cost_last.since(&cost_start);
    let frames = timeline_path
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
    let crashed = (stopped.is_none() && (signal.is_some() || status.is_some_and(|s| !s.success())))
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
    let progress = Progress::from_output(
        &tail,
        Some(std::path::Path::new(&log_file)),
        trace_opt.as_deref(),
        ran,
        crashed,
    );
    let gpu = GpuSummary::from_output(&tail);
    // A lost device and a blank picture are the two facts a run's frames and
    // exit code cannot state, and both are read from what the run left behind.
    let mut lost = crate::picture::losses(tail.iter());
    let capture = (
        options.screenshot.clone(),
        tail.iter()
            .filter(|l| l.contains("a screenshot was written"))
            .count(),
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

    let pipelines = crate::report_pipelines::PipelineStats::load(
        &pipeline_stats,
        Some(std::path::Path::new(&log_file)),
    );

    let gpu_stats = crate::report_gpu::GpuStats::load(&gpu_stats_path);
    let counters = crate::report_counters::Counters::load(&counters_path);
    let triage = crate::report_triage::PipelineTriage::load(std::path::Path::new(&log_file));
    let zero_pass = crate::zero_pass_triage::ZeroPassTriage::load(
        &options.out,
        Some(std::path::Path::new(&log_file)),
        pipelines.as_ref(),
        triage.as_ref(),
    );
    let hazards = crate::report_hazards::Hazards::load(counters.as_ref(), std::path::Path::new(&log_file));
    let vuids = crate::report_progress::VuidSummary::load(std::path::Path::new(&log_file));
    if let Err(why) = crate::hot_shaders::extract_from_log(
        std::path::Path::new(&log_file),
        &options.out.join("hot-shaders.txt"),
    ) {
        tracing::debug!(%why, "could not write hot-shaders.txt");
    }
    if let Err(why) = crate::hot_pipelines::extract_from_log(
        std::path::Path::new(&log_file),
        &options.out.join(crate::hot_pipelines::FILE),
    ) {
        tracing::debug!(%why, "could not write hot-pipelines.txt");
    } else if let Err(why) = crate::warm_auto::update_book_from_run(&options.out) {
        tracing::debug!(%why, "could not update the hot-pipelines book");
    }
    let shown_path = picture
        .as_ref()
        .and_then(|p| match crate::picture_diff::write_shown(&p.path) {
            Ok(shown) => Some(shown),
            Err(why) => {
                tracing::debug!(%why, "shown.png could not be written");
                None
            }
        });
    if let Some(sheet) = crate::contact_sheet::build_for_dir(&options.out) {
        tracing::info!(path = %sheet.display(), "wrote contact-sheet.png");
    }
    let golden = options.golden.as_deref().and_then(|ref_png| {
        let pic = picture.as_ref()?;
        match crate::picture_diff::compare_golden(
            ref_png,
            shown_path.as_deref(),
            &pic.path,
            &options.out.join("golden-diff.png"),
        ) {
            Ok(diff) => Some(diff),
            Err(why) => {
                tracing::warn!(%why, "golden diff failed");
                None
            }
        }
    });
    let log_text = std::fs::read_to_string(&log_file).unwrap_or_default();
    let presented_log = crate::report::presented_in(log_text.lines());
    let perf = {
        let mut names = std::collections::HashMap::new();
        crate::blocker_parse::load_names_file(&mut names);
        let window_now = crate::report_window::WindowStats::load(&window_stats_path);
        crate::perf::compute(&crate::perf::Inputs {
            log: &log_text,
            window: window_now.as_ref(),
            snaps: &thread_cpu.snaps,
            names: &names,
            ran_s: ran.as_secs_f64(),
        })
    };
    let stuck_log = crate::report_stuck::first_in(log_text.lines());
    drop(log_text);
    let window = crate::report_window::WindowStats::load(&window_stats_path);
    let device_fault: Vec<String> = std::fs::read_to_string(&fault_path)
        .map(|t| t.lines().map(str::to_owned).collect())
        .unwrap_or_default();
    // The driver's fault report is itself proof of a loss: a run that stopped
    // submitting after it (the title's later lists are no-ops) leaves no
    // "has been lost" line in the tail the counter reads.
    if lost.count == 0 && !device_fault.is_empty() {
        lost.count = 1;
        lost.first = device_fault[0].chars().take(160).collect();
    }

    let frame_dump = frame_dump_path
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|text| text.lines().map(str::to_owned).collect())
        .unwrap_or_default();

    let footprint = crate::footprint::Footprint::load(counters.as_ref());
    let mut report = Report {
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
        pss_start,
        pss_end,
        pss_peak,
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
        overrides: {
            // The trace's path is decided here, not by an option, so the
            // banner's entry is added where the file is: a reader of the
            // report can then find the one the child was told to write.
            let mut overrides = crate::env_banner::collect(options);
            overrides.extend(crate::env_banner::trace_dt_entry(trace_dt_path.as_deref()));
            overrides.sort();
            overrides.dedup();
            overrides
        },
        frame_dump,
        pipelines,
        gpu_stats,
        counters,
        presented_log,
        stuck_log,
        window,
        range_probe: range_probe_path
            .as_deref()
            .and_then(crate::report_range_probe::RangeProbe::load),
        trace_dt: trace_dt_path
            .as_deref()
            .and_then(crate::report_trace_dt::TraceDt::load),
        device_fault,
        triage,
        zero_pass,
        hazards,
        milestones: crate::milestones::Milestones::from_log(std::path::Path::new(&log_file)),
        vuids,
        vs_lines: Vec::new(),
        frame_capture: options
            .frame_capture
            .as_deref()
            .zip(frame_capture_dir.as_deref())
            .map(|(asked, dir)| crate::frame_capture::FrameCapture::collect(asked, dir)),
        golden,
        blocker: (options.frame_dump || passes_md_path.exists())
            .then(|| crate::blocker::Blocker::load(&options.out, Some(std::path::Path::new(&log_file)))),
        gpu_lock: crate::gpu_lock::GpuLock::from_env(),
        warm: crate::warm_auto::last(),
        footprint,
        lit_world: crate::lit_world::LitWorld::load(&options.out),
        perf: Some(perf),
        revision: crate::revision::current(),
    };
    report.vs_lines = crate::report_progress::vs_lines(options.vs.as_deref(), &options.out, &report);
    Ok(report)
}
