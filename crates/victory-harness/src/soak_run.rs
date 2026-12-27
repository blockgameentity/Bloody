//! Single-run execution engine: spawns the child, watches liveness, RSS,
//! `--watch` memory targets, and captures stall stacks before killing.

use std::collections::VecDeque;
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
use crate::soak_paths::{resident, screenshot_file};
use crate::sample;

/// How often a run's CPU and I/O counters are read while it is alive.
const SAMPLE_CLOCK: Duration = Duration::from_millis(10);
/// How often the once-a-second probes run (`crate::pss_clock` says when the PSS walk does).
const PROBE_CLOCK: Duration = Duration::from_secs(1);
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
    crate::recent_book::seed_before(options);
    let setup = crate::soak_setup::Setup::prepare(options, attempt_id, seq)?;
    let trace_file = setup.trace_file.clone();
    let log_file = setup.log_file.clone();
    let timeline_path = setup.timeline_path.clone();
    let frame_dump_path = setup.frame_dump_path.clone();
    let frame_capture_dir = setup.frame_capture_dir.clone();
    let paths = &setup.paths;
    let window_stats_path = &paths.window_stats;
    let fault_path = &paths.device_fault;
    let range_probe_path = &paths.range_probe;
    let trace_dt_path = &paths.trace_dt;
    let seeded_data = setup.seeded_data.clone();
    let mut cmd = setup.command(options, extra_env);
    let ab_path = options.inrun.hand_to(&mut cmd, &options.out, attempt_id);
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
    // A process group (Linux) / a Job Object (Windows) so the whole tree ends with the run.
    crate::run::prepare(&mut cmd);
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
    // Windows: into its Job Object (hard commit limit 150 % of --max-rss), then it runs.
    crate::run::adopt(&child, max_rss).context("putting the child in its Job Object")?;

    let child_began = Instant::now();
    let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let last = Arc::new(Mutex::new(Instant::now()));
    let peak = Arc::new(AtomicU64::new(0));
    let image_base = Arc::new(AtomicU64::new(0));
    let active_readers = Arc::new(AtomicUsize::new(0));
    let stop_matched = Arc::new(AtomicBool::new(false));
    let stop_on: Arc<Option<String>> = Arc::new(crate::frame_capture::default_stop(options));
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
    let (mut pss_sampled, mut pss_rss) = (Instant::now(), rss_peak);
    let vram_sampler = crate::vram_proc::Sampler::start(child.id());
    let mut thread_cpu = crate::thread_cpu::Sampler::start(child.id(), Some(window_stats_path.as_path())).with_counters(paths.counters.clone());
    let (mut idle_probe, mut vram_watch, mut profiler) = (crate::idle_probe::Probe::new(&options.idle_probe, options.for_duration / 2), crate::vram_watch::Watch::new(options.max_vram), crate::profiler::Profiler::new(&options.profile_threads, options.profile_hz, options.for_duration / 2));
    let mut lit_clock = crate::lit_clock::LitClock::new(&options.out, options.lit_threshold);
    let (mut lit_sampled, mut stalled) = (Instant::now(), false);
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
        if let Some(status) = crate::run::poll_exit(&mut child)? {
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
        if crate::pss_clock::due(pss_sampled.elapsed(), current_pss, pss_rss, current_rss, max_rss) {
            let p = procfs::pss_of(child.id());
            current_pss = if p > 0 { p } else { current_rss };
            pss_peak = pss_peak.max(current_pss);
            (pss_sampled, pss_rss) = (Instant::now(), current_rss);
        }
        thread_cpu.tick(child.id(), Some(window_stats_path.as_path()));
        if lit_sampled.elapsed() >= PROBE_CLOCK {
            lit_sampled = Instant::now();
            idle_probe.tick(child.id(), began.elapsed());
            profiler.tick(child.id(), began.elapsed());
            lit_clock.poll(child_began.elapsed().as_secs_f64());
        }

        if !options.watches.is_empty() {
            let base = Some(image_base.load(Ordering::Acquire)).filter(|b| *b != 0);
            for (idx, spec) in options.watches.iter().enumerate() {
                if let Some(addr) = spec.resolve(base)
                    && let Some(word) = mem_reader.read_word(addr)
                    && seen_words[idx].last() != Some(&word)
                {
                    seen_words[idx].push(word);
                }
            }
        }

        if vram_watch.tick(child.id(), timeline_wait.load(Ordering::Acquire) > 0, &tail) {
            tracing::warn!(why = ?vram_watch.breach, "killed a run past its VRAM ceiling");
            (end(&mut child), stopped = Some("past its VRAM ceiling"));
            break crate::run::reap(&mut child);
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
            #[cfg(windows)]
            if waiting_in.is_empty() {
                waiting_in = "not on Windows (no kernel wait channel per thread; the suspend-scan stacks below show where each thread is)".to_owned();
            }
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
    let profile = profiler.finish(&options.out);
    let (vram, clock_samples) = vram_sampler.finish_with_clocks();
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
    let crate::soak_setup::Loaded { pipelines, gpu_stats, counters, triage, zero_pass, hazards, vuids } =
        crate::soak_setup::load(options, paths, &log_file);
    let golden = crate::soak_setup::artefacts(options, &log_file, picture.as_ref());
    let log_text = std::fs::read_to_string(&log_file).unwrap_or_default();
    let presented_log = crate::report::presented_in(log_text.lines());
    let refusals = crate::report::Refusals::from_run(&log_text, &tail);
    lit_clock.poll(child_began.elapsed().as_secs_f64());
    let timeline = std::fs::read_to_string(crate::queue_timeline::path_for(&paths.counters)).unwrap_or_default();
    let (mut perf, timeline) = {
        let mut names = std::collections::HashMap::new();
        crate::blocker_parse::load_names_file(&mut names);
        let window_now = crate::report_window::WindowStats::load(&window_stats_path);
        // With a `VICTORY_FREE_HOOKS` window: of the run before it, the window's own lines added.
        crate::free_hooks::perf(&crate::perf::Inputs {
            log: &log_text,
            window: window_now.as_ref(),
            snaps: &thread_cpu.snaps,
            names: &names,
            ran_s: ran.as_secs_f64(),
        }, timeline, &paths.counters)
    };
    if let Some((from, to)) = perf.steady_window {
        perf.queue = crate::queue_timeline::compute(&timeline, from, to, perf.steady_frames);
    }
    crate::queue_timeline::attach_ring(perf.queue.as_mut(), &paths.counters, perf.steady_frames.zip(perf.steady_window).map(|(n, (a, b))| n / (b - a).max(1e-9)));
    crate::scene::attach(&mut perf, &timeline, &log_text, &thread_cpu.snaps, &paths.counters);
    lit_clock.apply(&mut perf, &options.out, std::path::Path::new(&log_file));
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

    // A bounded digest, never the file: a diagnostic dump reaches hundreds of MB.
    let frame_dump = frame_dump_path.as_deref().map(crate::frame_dump_digest::digest_file).unwrap_or_default();

    let mut footprint = crate::footprint::Footprint::load(counters.as_ref());
    crate::footprint::attach(&mut footprint, &idle_probe.done, &vram_watch);
    if let Some(l) = crate::gpu_clocks::line(&clock_samples) {
        footprint.get_or_insert_with(Default::default).clocks = Some(l);
    }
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
        overrides: crate::env_banner::for_run(options, trace_dt_path.as_deref()),
        frame_dump,
        pipelines,
        gpu_stats,
        counters,
        presented_log,
        refusals,
        stuck_log,
        window,
        range_probe: range_probe_path.as_deref().and_then(crate::report_range_probe::RangeProbe::load),
        trace_dt: trace_dt_path.as_deref().and_then(crate::report_trace_dt::TraceDt::load),
        device_fault,
        triage,
        zero_pass,
        hazards,
        milestones: crate::milestones::Milestones::from_log(std::path::Path::new(&log_file)),
        vuids,
        vs_lines: Vec::new(),
        frame_capture: options.frame_capture.as_deref().zip(frame_capture_dir.as_deref()).map(|(asked, dir)| crate::frame_capture::FrameCapture::collect(asked, dir)),
        golden,
        profile,
        pending_at: crate::pending_at::PendingAt::load(std::path::Path::new(&log_file)),
        shader_times: None,
        waits: crate::report_waits::Waits::load(std::path::Path::new(&log_file)),
        blocker: (options.frame_dump || passes_md_path.exists())
            .then(|| crate::blocker::Blocker::load(&options.out, Some(std::path::Path::new(&log_file)))),
        gpu_lock: crate::gpu_lock::GpuLock::from_env(),
        warm: crate::warm_auto::last(),
        footprint,
        lit_world: crate::lit_world::LitWorld::load(&options.out),
        srv_mapping: crate::srv_mapping::SrvMapping::load(std::path::Path::new(&log_file)),
        perf: Some(perf),
        score: None,
        tax: None,
        placement: None, inrun: None, world_clock: crate::world_clock::WorldClock::load(std::path::Path::new(&log_file), std::path::Path::new(&crate::soak_paths::screenshot_dir(options))),
        warm_parts: None,
        draw_stats: Vec::new(),
        revision: crate::revision::current(),
        host_notes: crate::host_notes::lines(options),
    };
    report.inrun = options.inrun.enabled().then(|| crate::inrun_report::Section::load(&ab_path, options.inrun.from_s));
    crate::report_score::attach(&mut report, std::path::Path::new(&log_file));
    report.vs_lines = crate::report_progress::vs_lines(options.vs.as_deref(), &options.out, &report);
    Ok(report)
}
