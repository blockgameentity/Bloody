//! What a soak run needs on disk and on the command line before the child
//! starts: output paths, the capture env, the seeded data dir and the child's
//! `Command`. Moved out of `soak_run.rs`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::Result;

use crate::cli::Options;
use crate::soak_paths::screenshot_dir;

pub struct Setup {
    pub trace_file: PathBuf,
    pub log_file: OsString,
    pub seh_trace: String,
    pub timeline_path: Option<PathBuf>,
    pub frame_dump_path: Option<PathBuf>,
    pub frame_capture_dir: Option<PathBuf>,
    pub frame_capture_env: Vec<(&'static str, String)>,
    pub paths: crate::soak_paths::RunPaths,
    pub seeded_data: Option<PathBuf>,
}

impl Setup {
    pub fn prepare(options: &Options, attempt_id: u64, seq: u64) -> Result<Setup> {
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
    let seeded_data = match options.seed_data.as_deref() {
        Some(src) => {
            let dst = crate::data_dir::seeded_dest(&options.out, attempt_id);
            crate::data_dir::seed_into(src, &dst)?;
            Some(dst)
        }
        None => None,
    };
    Ok(Setup { trace_file, log_file, seh_trace, timeline_path, frame_dump_path, frame_capture_dir, frame_capture_env, paths, seeded_data })
    }

    /// The child's command line and environment.
    pub fn command(&self, options: &Options, extra_env: &[(&str, &str)]) -> Command {
        let trace_file = &self.trace_file;
        let log_file = &self.log_file;
        let seh_trace = self.seh_trace.clone();
        let timeline_path = &self.timeline_path;
        let frame_dump_path = &self.frame_dump_path;
        let frame_capture_env = &self.frame_capture_env;
        let pipeline_stats = &self.paths.pipeline_stats;
        let gpu_stats_path = &self.paths.gpu_stats;
        let counters_path = &self.paths.counters;
        let window_stats_path = &self.paths.window_stats;
        let fault_path = &self.paths.device_fault;
        let range_probe_path = &self.paths.range_probe;
        let trace_dt_path = &self.paths.trace_dt;
        let seeded_data = &self.seeded_data;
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
        // The ceiling the soak enforces (MiB of PSS): a dump round reads it to skip itself instead of
        // crossing it (`victory_gpu::dump_mem`). The caller's own value wins.
        .envs(
            (options.max_rss > 0 && std::env::var_os("VICTORY_PSS_CEILING_MIB").is_none())
                .then(|| ("VICTORY_PSS_CEILING_MIB", options.max_rss.to_string())),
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
        .envs((options.dump_passes || options.dump_at_settled || !options.dump_at_times.is_empty() || !options.dump_at_scene.is_empty()).then_some(("VICTORY_PASS_TARGETS", "1")))
        .envs(dump_at_env(options).map(|v| ("VICTORY_DUMP_AT", v)))
        .envs(options.shots.as_ref().map(|v| ("VICTORY_SHOTS", v)))
        .envs(
            ((options.dump_at_settled || !options.dump_at_times.is_empty() || crate::world_clock::wants_folder(options)) && options.screenshot.is_none())
                .then(|| ("VICTORY_SCREENSHOT_DIR", screenshot_dir(options))),
        )
        .envs(extra_env.iter().copied());
    cmd
    }
}

/// After the run: the hot-shader and hot-pipeline lists, `shown.png`, the
/// contact sheet and the golden comparison. Returns the golden diff.
pub fn artefacts(
    options: &Options,
    log_file: &OsString,
    picture: Option<&crate::picture::Picture>,
) -> Option<crate::picture_diff::GoldenDiff> {
    let picture = picture.cloned();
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
    // What this load bound is what the next one's boot prefetch makes ready.
    if crate::warm_auto::loads_game(&options.command)
        && let Some(book) = crate::recent_book::path()
        && let Err(why) = crate::recent_book::update(&options.out, &book)
    {
        tracing::warn!(%why, "could not write recent-pipelines.txt");
    }
    // What the frames waited on goes first in the next warm (`warm_auto::merged_tokens`).
    if let Some(waits) = crate::report_waits::Waits::load(std::path::Path::new(&log_file))
        && let Err(why) = crate::report_waits::persist(&waits, &options.out, crate::report_waits::book_path().as_deref())
    {
        tracing::debug!(%why, "could not write waited-pipelines.txt");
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
    golden
}

/// What the run's side files and log say, loaded once the child is gone.
pub struct Loaded {
    pub pipelines: Option<crate::report_pipelines::PipelineStats>,
    pub gpu_stats: Option<crate::report_gpu::GpuStats>,
    pub counters: Option<crate::report_counters::Counters>,
    pub triage: Option<crate::report_triage::PipelineTriage>,
    pub zero_pass: Option<crate::zero_pass_triage::ZeroPassTriage>,
    pub hazards: Option<crate::report_hazards::Hazards>,
    pub vuids: crate::report_progress::VuidSummary,
}

pub fn load(options: &Options, paths: &crate::soak_paths::RunPaths, log_file: &OsString) -> Loaded {
    let log = Path::new(log_file);
    let pipelines = crate::report_pipelines::PipelineStats::load(&paths.pipeline_stats, Some(log));
    let gpu_stats = crate::report_gpu::GpuStats::load(&paths.gpu_stats);
    let counters = crate::report_counters::Counters::load(&paths.counters);
    let triage = crate::report_triage::PipelineTriage::load(log);
    let zero_pass = crate::zero_pass_triage::ZeroPassTriage::load(&options.out, Some(log), pipelines.as_ref(), triage.as_ref());
    let hazards = crate::report_hazards::Hazards::load(counters.as_ref(), log);
    let vuids = crate::report_progress::VuidSummary::load(log);
    Loaded { pipelines, gpu_stats, counters, triage, zero_pass, hazards, vuids }
}

/// `VICTORY_DUMP_AT` for `--dump-at`: `settled`, or `t:60,90` for timed dumps.
fn dump_at_env(options: &Options) -> Option<String> {
    if options.dump_at_world {
        return Some("world".to_owned());
    }
    if options.dump_at_settled {
        return Some("settled".to_owned());
    }
    if !options.dump_at_scene.is_empty() {
        return crate::world_clock::dump_at_env(options);
    }
    (!options.dump_at_times.is_empty()).then(|| {
        let at: Vec<String> = options.dump_at_times.iter().map(f64::to_string).collect();
        format!("t:{}", at.join(","))
    })
}
