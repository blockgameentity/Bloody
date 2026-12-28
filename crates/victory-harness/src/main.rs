//! `victory-soak`: run something, headless, and report what went wrong.

// Many modules are compiled in both `lib.rs` and `main.rs`; items only used by
// the library (or tests) look unused from the binary crate root.
#![allow(dead_code, unused_imports)]

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::time::Duration;

use anyhow::{Context, Result};
use victory_core::scenario;

mod ab_live;
mod ab_fixed_work;
mod ab_report;
mod ab_sides;
mod bisect_blank;
mod bisect_hidden;
mod bisect_world;
mod budget;
mod cli;
mod critpath;
mod frame_capture;
mod frame_dump_digest;
mod collector;
mod contact_sheet;
mod data_dir;
mod draw_stats;
mod warm_parts;
mod env_banner;
mod gpu_bisect;
mod gpu_guard;
mod gpu_lines;
mod gpu_strikes;
mod hot_pipelines;
mod inrun;
mod inrun_base;
mod inrun_report;
mod inrun_total;
mod host_notes;
mod hot_shaders;
mod idle_probe;
mod lit_clock;
mod pending_at;
mod world_clock;
mod recent_book;
mod report_waits;
mod profile_fold;
mod guest_images;
mod profiler;
mod vram_watch;
mod ab_misses;
mod milestones;
mod null_binds;
mod milestones_report;
mod kernel_events;
mod kernel_fault;
mod gpu_clocks;
mod footprint;
mod footprint_driver;
mod footprint_vram;
mod free_hooks;
mod lit_shown;
mod lit_world;
mod pass_channels;
mod srv_mapping;
mod rereport;
mod rereport_perf;
mod history;
mod pipe_key;
mod placement;
mod placement_used;
mod placement_views;
mod report_score;
mod cache_state;
mod score_valid;
mod scoreboard;
mod tax;
mod tax_find;
mod tax_native;
mod tax_spirv;
mod perf;
mod perf_frame;
mod perf_host;
mod perf_memory;
mod perf_pmc;
mod perf_log;
mod perf_mode;
mod perf_tail;
mod perf_world;
mod queue_timeline;
mod scene;
mod thread_cpu;
mod picture;
mod picture_diff;
mod picture_stats;
mod shown_dumps;
mod procfs;
mod pss_clock;
mod ptrace_frames;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod ptrace_stop;
mod repeat;
mod report;
mod report_text;
mod report_gates;
mod report_json;
mod report_header;
mod report_counters;
mod report_hazards;
mod report_dxr;
mod report_work;
mod report_diff;
mod report_extra;
mod report_gpu;
mod report_pipelines;
mod shader_times;
mod report_progress;
mod report_range_probe;
mod report_stuck;
mod report_trace_dt;
mod report_triage;
mod report_window;
mod revision;
mod revision_bisect;
mod run;
mod sample;
mod screenshot;
mod soak;
mod soak_paths;
mod soak_run;
mod soak_setup;
mod stacks_at;
mod stall_fmt;
mod vram;
mod vram_proc;
mod warm;
#[cfg(windows)]
mod winhost;
mod zero_pass_triage;
mod blocker;
mod blocker_parse;
mod warm_auto;
mod warm_stall;
mod interrupt;
mod gpu_lock;

use run::{EXIT_ERROR, EXIT_OK, Watchdog};

// The two that are not a module: the binary's own `crate::headless_setting`
// is the library's, so `soak` has one definition to compile against.
pub(crate) use victory_harness::headless_setting;

fn main() {
    let code = match std::panic::catch_unwind(run) {
        Ok(Ok(())) => EXIT_OK,
        Ok(Err(why)) => {
            eprintln!("VIctory: {why:#}");
            EXIT_ERROR
        }
        Err(panic) => {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".into());
            eprintln!(
                "VIctory: the harness panicked ({what}); exiting {}",
                EXIT_ERROR
            );
            EXIT_ERROR
        }
    };
    std::process::exit(code);
}

fn run() -> Result<()> {
    // Before the child exists: the run inherits this process's arena cap, and
    // glibc hands an arena out on a thread's first allocation (PLAN §16 P10).
    victory_core::limit_arenas();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    // `victory-soak picture <png>` prints a thumbnail and stats of a frame
    // already written by --screenshot, without running anything.
    if std::env::args().nth(1).as_deref() == Some("picture") {
        let path = std::env::args().nth(2).context("picture <png>")?;
        return picture::show(&path);
    }
    // `victory-soak gpu-check`: kept as a no-op compatibility command (never
    // blocks or reads the strike ledger).
    if std::env::args().nth(1).as_deref() == Some("gpu-check") {
        return gpu_guard::preflight();
    }
    // Offline report modes (`--tax DIR`, `--history [N]`, `--history-add DIR...`): no run.
    if let Some(done) = report_score::dispatch() {
        return done;
    }
    let options = cli::parse(std::env::args_os().skip(1))?;
    if let Some(dir) = &options.rereport {
        let score = report_score::rereport_lines(dir, options.vs.as_deref());
        for line in score.iter().take_while(|l| !l.starts_with("tax ")).chain(&rereport::lines(dir, options.vs.as_deref())) {
            println!("{line}");
        }
        for line in score.iter().skip_while(|l| !l.starts_with("tax ")) {
            println!("{line}");
        }
        return Ok(());
    }
    if options.build {
        let t0 = std::time::Instant::now();
        let output = std::process::Command::new("nix")
            .args([
                "develop",
                "--impure",
                "--command",
                "cargo",
                "build",
                "-p",
                "victory",
            ])
            .output()
            .context("running --build")?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            eprint!("{err}");
            anyhow::bail!("--build failed with {}", output.status);
        }
        eprintln!("build         ok ({:.2}s)", t0.elapsed().as_secs_f64());
    } else if let Some(bin) = options.command.first()
        && let Some(warning) = report_extra::check_stale_binary(bin)
    {
        eprintln!("{warning}");
    }
    std::fs::create_dir_all(&options.out)
        .with_context(|| format!("creating {}", options.out.display()))?;
    interrupt::install();
    if let Some(dir) = &options.blocker_of {
        let log = newest_log(dir);
        for line in blocker::Blocker::load(dir, log.as_deref()).lines() {
            println!("{line}");
        }
        return Ok(());
    }
    println!("{}", gpu_lock::line_or_unknown(gpu_lock::GpuLock::from_env().as_ref()));
    // Before the watchdog arms: the warm is not part of the run's clock.
    if options.ab.sides.is_empty() {
        options.inrun.warm(&options);
    }
    if options.ab.sides.is_empty()
        && let Err(why) = warm_auto::auto(&options)
    {
        println!("warm          skipped: {why:#}");
    }

    {
        let per_trial = (options.for_duration + options.stall).max(options.max_wall);
        let trials = options
            .trials
            .unwrap_or(options.repeat.unwrap_or(1))
            .saturating_add(u64::from(options.bisect.is_some()) * 8)
            .saturating_add(options.ab.sides.len() as u64);
        let work = per_trial.saturating_mul(u32::try_from(trials).unwrap_or(u32::MAX));
        let budget = work.saturating_add(Duration::from_secs(if options.bisect.is_some() {
            3600
        } else if !options.ab.sides.is_empty() {
            // A warm per side (16+ min each when the hashes are cold) and the RAM waits.
            (3600 + options.ab.ram_wait.as_secs()) * options.ab.sides.len() as u64
        } else {
            60
        }));
        let _watchdog = Watchdog::arm(budget);
    }

    if let Some(trials) = options.trials {
        let base = match &options.scenario {
            Some(path) => scenario::Scenario::load(path)
                .map_err(|why| anyhow::anyhow!("--scenario: {why}"))?,
            None => anyhow::bail!(
                "--trials needs --scenario: a search mutates a recorded session, so there \
                 has to be one to mutate"
            ),
        };
        let search = soak::Search {
            command: options.command.clone(),
            base,
            first_seed: options.seed,
            trials,
            out: options.out.clone(),
            per_trial: options.for_duration,
            stall: options.stall,
            leak: options.leak_mib << 20,
            shrink_rounds: options.shrink,
            dedup: options.dedup,
            budget: budget::Budget {
                vram: options.vram.unwrap_or(0),
                ram: options.ram,
                reserve_ram: options.reserve_ram,
                slots: options.slots,
                max_rss: options.max_rss,
            },
            skip_movie: options.skip_movie.clone(),
            speed: options.speed_setting(),
            screenshot: options.screenshot.clone(),
        };
        let found = soak::search(&search)?;
        for line in found.lines() {
            println!("{line}");
        }
        std::fs::write(options.out.join("search.txt"), found.lines().join("\n"))?;
        return Ok(());
    }

    if let Some(reserve) = options.vram.filter(|reserve| *reserve > 0) {
        vram::may_run(reserve).map_err(|why| anyhow::anyhow!("--vram {reserve}: {why}"))?;
        if let Some(card) = vram::cached() {
            println!(
                "vram          {} MiB free of {} MiB (reserving {reserve})",
                card.free(),
                card.total
            );
        }
    }

    let budget = budget::Budget {
        vram: options.vram.unwrap_or(0),
        ram: options.ram,
        reserve_ram: options.reserve_ram,
        slots: options.slots,
        max_rss: options.max_rss,
    };
    for line in budget::lines(&budget) {
        println!("{line}");
    }
    warm::warm_all(&options)?;

    if let Some(good) = options.bisect.as_deref() {
        let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
        let res = revision_bisect::run(&options, &budget, good, &options.bisect_bad);
        drop(place);
        return res;
    }
    if options.bisect_gpu {
        let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
        let res = gpu_bisect::run(&options, &budget);
        drop(place);
        return res;
    }
    if !options.ab.sides.is_empty() {
        return ab_live::run(&options, &budget);
    }
    if options.bisect_hidden.is_some() {
        return bisect_hidden::run(&options, budget.max_rss << 20);
    }
    if options.bisect_world {
        let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
        let res = bisect_world::run(&options, budget.max_rss << 20);
        drop(place);
        return res;
    }
    if options.bisect_blank {
        let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
        let res = bisect_blank::run(&options, &budget);
        drop(place);
        return res;
    }

    if let Some(times) = options.repeat
        && times > 1
    {
        return repeat::repeat(&options, &budget, times);
    }

    let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
    let report = soak_run::soak(&options, budget.max_rss << 20, 1)?;
    drop(place);
    let disasm = if options.disasm && report.crashed {
        report
            .fault_site()
            .map(|site| report_extra::disasm_fault(&options.command, &site))
            .unwrap_or_default()
    } else if options.disasm && report.stalled {
        report_extra::disasm_stall(&options.command, &report.stall_stacks)
    } else {
        Vec::new()
    };
    let calls = if report.crashed || report.stalled {
        report_extra::call_tail(report.trace_file.as_deref(), 20)
    } else {
        Vec::new()
    };
    report::write_report(&options.out, &report, &disasm, &calls)?;
    for line in report_extra::terminal_lines(&options.command, &report, &disasm, &calls) {
        println!("{line}");
    }
    // The gates, last, so they are the lines a reader's eye lands on: a run
    // that passed its gates says so, and one that did not fails the process.
    let mut gated = true;
    for line in report.gates(&options) {
        gated &= line.contains("PASSED");
        println!("{line}");
    }
    let before = options
        .diff
        .as_deref()
        .or(options.baseline.as_deref().and_then(|path| path.to_str()));
    if let Some(before) = before {
        for line in report_diff::against(std::path::Path::new(before), &report) {
            println!("{line}");
        }
        // The two frames, as shown: the picture numbers alone did not move
        // when half the menu text appeared.
        if let Some(picture) = &report.picture {
            let before = std::path::Path::new(before);
            let dir = if before.is_dir() {
                before
            } else {
                before.parent().unwrap_or(before)
            };
            let old = dir.join(picture.path.file_name().unwrap_or_default());
            let line = match picture_diff::compare(
                &old,
                &picture.path,
                &options.out.join("picture-diff.png"),
            ) {
                Ok(moved) => moved.line(&old),
                Err(why) => format!("diff picture  not compared: {why}"),
            };
            println!("{line}");
        }
    }
    if !gated {
        std::process::exit(EXIT_ERROR);
    }
    if !report.passed_early
        && (report.crashed || report.stalled || report.status.is_none_or(|s| !s.success()))
    {
        std::process::exit(EXIT_ERROR);
    }
    Ok(())
}

/// The newest `run-*.log` in a previous `--out`, for `--blocker-of`.
fn newest_log(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("run-") && n.ends_with(".log"))
        })
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
}
