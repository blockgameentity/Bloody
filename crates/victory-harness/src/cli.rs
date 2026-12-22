//! Command-line parsing for `victory-soak`.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};

use crate::budget;
use crate::run::EXIT_OK;

/// An address to watch in the child's address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchSpec {
    /// Absolute virtual address (`0x1471c1560`).
    Absolute(u64),
    /// RVA relative to the title's `mapped at 0x...` base (`+0x123456`).
    Rva(u64),
}

impl WatchSpec {
    pub fn parse(text: &str) -> Result<Self> {
        let trimmed = text.trim();
        if let Some(rest) = trimmed.strip_prefix('+') {
            let hex = rest.trim_start_matches("0x").trim_start_matches("0X");
            let rva = u64::from_str_radix(hex, 16)
                .with_context(|| format!("--watch wants a hex RVA after '+', not `{text}`"))?;
            return Ok(WatchSpec::Rva(rva));
        }
        let hex = trimmed.trim_start_matches("0x").trim_start_matches("0X");
        let addr = u64::from_str_radix(hex, 16)
            .with_context(|| format!("--watch wants a hex address or +RVA, not `{text}`"))?;
        Ok(WatchSpec::Absolute(addr))
    }

    pub fn label(&self) -> String {
        match self {
            WatchSpec::Absolute(addr) => format!("{addr:#x}"),
            WatchSpec::Rva(rva) => format!("+{rva:#x}"),
        }
    }

    pub fn resolve(&self, image_base: Option<u64>) -> Option<u64> {
        match self {
            WatchSpec::Absolute(addr) => Some(*addr),
            WatchSpec::Rva(rva) => image_base.map(|base| base.wrapping_add(*rva)),
        }
    }
}

/// What a run is asked to do.
#[derive(Clone)]
pub struct Options {
    pub command: Vec<std::ffi::OsString>,
    pub for_duration: Duration,
    pub stall: Duration,
    /// `--frozen-after SECONDS`: a run whose GPU timeline has waited this long
    /// for one value is stalled, however much it logs (0: never). 8 s by
    /// default: longer than the 2-4 s a healthy run waits while *another*
    /// run's hung channel holds the card.
    pub frozen_after: Duration,
    pub out: PathBuf,
    pub cpu: bool,
    pub heap: bool,
    pub scenario: Option<PathBuf>,
    pub trials: Option<u64>,
    pub seed: u64,
    pub slots: u64,
    pub ram: u64,
    pub reserve_ram: u64,
    pub max_rss: u64,
    /// `(asked, clamped)` MiB when `--max-rss` exceeded the safe ceiling.
    pub rss_clamped: Option<(u64, u64)>,
    pub leak_mib: u64,
    pub shrink: u32,
    pub dedup: bool,
    pub vram: Option<u64>,
    /// `--max-vram MiB`: stop the run when the card's used VRAM (or the child's own) passes it (`vram_watch`).
    pub max_vram: Option<u64>,
    /// `--profile-threads <glob,...>` and `--profile-hz` (`profiler`).
    pub profile_threads: Vec<String>,
    pub profile_hz: u32,
    pub timeline: Option<PathBuf>,
    pub period: Duration,
    pub period_set: bool,
    pub watches: Vec<WatchSpec>,
    pub stop_on: Option<String>,
    /// `--stop-after <secs>`: grace period after `--stop-on` matches before
    /// ending the run (lets pipeline caches flush and a final screenshot land).
    pub stop_after: Duration,
    pub fail_fast: bool,
    pub repeat: Option<u64>,
    pub baseline: Option<PathBuf>,
    pub parallel: u64,
    pub disasm: bool,
    pub break_rva: Option<String>,
    /// `--watch-write`: hardware write watchpoints (`VICTORY_WATCH_WRITE`).
    pub watch_write: Option<String>,
    pub hle_ret: Option<String>,
    pub patch: Option<String>,
    pub build: bool,
    /// What to do with the title's Bink **movies**: `all` skips every one of
    /// them, `1` only those that play once (logos, intros), unset means the
    /// title's own behaviour. Passed to the child as `VICTORY_SKIP_MOVIE`.
    ///
    /// This skips the movie, not Bink2: the title's own DLL stays loaded, every
    /// export is bound and every open still happens — a skipped movie is put on
    /// its last frame before its first is shown and no frame of it is decoded,
    /// so the title's own end-of-movie check ends it at once. Nothing is left
    /// to be surprised by in a decoder a headless box has no use for.
    pub skip_movie: Option<String>,
    /// How much faster than the host the title's own clock should run
    /// (`VICTORY_SPEED`): 2 reaches a title's later states in half the
    /// wall-clock time. `None` is 1, the title's real speed.
    pub speed: Option<f64>,
    /// `--frame-step <ms>`: the title clock moves this much per present
    /// (`VICTORY_FRAME_STEP`, PLAN §24 R1). `None`: real time.
    pub frame_step: Option<f64>,
    /// `--window`: the child is not told `VICTORY_HEADLESS`, so it opens a
    /// window and a swapchain, and the report gains the present statistics.
    /// One window at a time: refused with `--parallel` above 1.
    pub window: bool,
    /// Which frames to write as PNGs (`--screenshot <N|all|every:N>`).
    /// Passed to the child as `VICTORY_SCREENSHOT`.
    ///
    /// A report's numbers cannot tell a wrong picture from a missing one -- a
    /// shader that compiles and draws nothing, a texture in the wrong format
    /// (purple or pink), a vertex buffer at the wrong stride all present
    /// frames. The image is the only answer, and for a *status* what matters
    /// is the frame that shows what is blocking, not a pretty one.
    pub screenshot: Option<String>,
    /// Where those PNGs land (`--screenshot-dir`), or beside the report.
    pub screenshot_dir: Option<String>,
    /// Child working directory (used by isolated revision bisection).
    pub cwd: Option<PathBuf>,
    /// A picture the run must produce (`--assert-picture drawn|not-blank`):
    /// the bring-up goal as a gate rather than a line to read.
    pub assert_picture: Option<String>,
    /// Enable Khronos validation layer + `--fail-on-vuid` (`--validate`).
    pub validate: bool,
    /// Fail on any validation layer error (`--fail-on-vuid`): a tree that
    /// reintroduces a VUID is a red run, not a footnote.
    pub fail_on_vuid: bool,
    /// Enable Vulkan GPU-Assisted Validation (`--gpu-av`, R8): attaches
    /// `VK_LAYER_KHRONOS_validation` with `VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT`.
    pub gpu_av: bool,
    /// How many frames a run must present to count (`--min-frames N`): a run
    /// that presents fewer is `INCONCLUSIVE`, not a stall lookalike.
    pub min_frames: Option<u64>,
    /// A previous `report.json` to compare against (`--diff`), printed as the
    /// numbers that moved.
    pub diff: Option<String>,
    /// When to dump every thread's stack mid-run (`--stacks-at 25,30`), from the
    /// start: two or more say which threads did not move between them, which is
    /// what a title that runs but never advances is stuck on.
    pub stacks_at: Vec<Duration>,
    /// Dump one presented frame's render passes, draws, and presented shaders
    /// (`--frame-dump`, child `VICTORY_FRAME_DUMP=<out>/frame-dump.txt`).
    pub frame_dump: bool,
    /// Write one frame as a replayable capture (`--capture <frame|needle|auto>`, child
    /// `VICTORY_CAPTURE=<out>/capture`): see `frame_capture`.
    pub frame_capture: Option<String>,
    /// R3: Dump per-pass target images and HTML index for a specific frame
    /// (`--pass-dump <frame>`, child `VICTORY_PASS_DUMP=<frame>`).
    pub pass_dump: Option<u64>,
    /// Trace the deltas the title derived its frame times from (`--trace-dt`,
    /// PLAN §24 Physics), child `VICTORY_TRACE_DT=<out>/trace-dt-<n>.txt`: one
    /// `<frame> <dt_ns>` line per frame, summarised in the report. A frame the
    /// title barely advanced reads as a stall of the title's own clock, which
    /// no host-side sample can tell from a slow one.
    pub trace_dt: bool,
    /// Run the automated 4-stage blank-screen bisect ladder (`--bisect-blank`).
    pub bisect_blank: bool,
    /// Run the "content that is not drawn" ladder (`--bisect-hidden
    /// [VAR=v;VAR=v...]`): a baseline, a second one for its own noise, and
    /// one run per switch, each diffed against the baseline as shown.
    /// `Some(empty)` takes the default switches.
    pub bisect_hidden: Option<Vec<String>>,
    /// Find the first bad commit after this known-good revision.
    pub bisect: Option<String>,
    /// Historical bad revision; defaults to HEAD when omitted.
    pub bisect_bad: String,
    /// Isolate the GPU commands whose removal clears a failing run.
    pub bisect_gpu: bool,
    /// Run the 3D world visibility bisect ladder (`--bisect-world`).
    pub bisect_world: bool,
    /// Stop cleanly as soon as the title presents frame N (`--until-frame N`).
    pub until_frame: Option<u64>,
    /// Stop cleanly once N 3D world frames have presented (`--stop-on-world N`).
    pub stop_on_world: Option<u64>,
    /// Cap draws per render pass (`--draw-limit N`, child `VICTORY_DRAW_LIMIT=N`).
    pub draw_limit: Option<usize>,
    /// Also dump offscreen pass targets alongside `current.png` (`--dump-passes`).
    pub dump_passes: bool,
    /// `--dump-at settled`: dump the pass targets on the first settled frame (`VICTORY_DUMP_AT`).
    pub dump_at_settled: bool,
    /// `--dump-at world`: `settled` (also set) but the first non-movie frame whose G-buffer ran.
    pub dump_at_world: bool,
    /// `--dump-at 60,90`: pass targets at these seconds into the run (`VICTORY_DUMP_AT=t:..`), into `at-<s>/`.
    pub dump_at_times: Vec<f64>,
    /// Pre-warm shader cache before launching the title from a `hot-shaders.txt`
    /// file or previous soak `--out` directory (`--warm-from <path>`).
    pub warm_from: Option<PathBuf>,
    /// Also warm every shader the pipeline book references (`--warm-all-used`).
    pub warm_all_used: bool,
    /// Run the automatic pipeline warm before a game-loading run (`--warm-auto`; off by default, it is heavy).
    pub warm_auto: bool,
    /// `--ab-live` and its helpers: the sides and how they are warmed and loaded.
    pub ab: crate::ab_sides::AbOptions,
    /// `--ab-variants` / `--ab-switches`: paired A/B inside one load (`inrun`).
    pub inrun: crate::inrun::Flags,
    /// `--idle-probe 5,15,30`: read idle anonymous memory at these offsets after the midpoint.
    pub idle_probe: Vec<u64>,
    /// `--lit-threshold PCT`: lit HDR % that counts as a lit frame (time to first lit frame).
    pub lit_threshold: f64,
    /// Do not seed an empty `VICTORY_PIPELINE_CACHE_DIR` from the shared cache (`--cold-cache`).
    pub cold_cache: bool,
    /// Wall-clock cap counted from child start (`--max-wall SECONDS`), 0 = none.
    pub max_wall: Duration,
    /// Print the blocker analysis of a previous `--out` and exit (`--blocker-of DIR`).
    pub blocker_of: Option<PathBuf>,
    /// Re-run the picture/lit-world/SRV report code on a previous `--out` and exit (`--rereport DIR`).
    pub rereport: Option<PathBuf>,
    /// Copy `<dir>` into a fresh temp `VICTORY_DATA_DIR` outside the repo (`--seed-data <dir>`).
    pub seed_data: Option<PathBuf>,
    /// Diff the run's captured `shown.png` against `<ref.png>` (`--golden <ref.png>`).
    pub golden: Option<PathBuf>,
    /// Show a 3-line progress scoreboard against `<dir>` or newest sibling (`--vs <dir|latest>`).
    pub vs: Option<PathBuf>,
}

impl Options {
    /// `VICTORY_SPEED` for the child, or `None` when it is 1: a value the run
    /// does not need to be told about is better left unset, so a soak's own
    /// environment stays out of the title's.
    pub fn speed_setting(&self) -> Option<String> {
        let speed = self.speed.filter(|v| (*v - 1.0).abs() > f64::EPSILON)?;
        Some(format!("{speed}"))
    }
}

/// Parses CLI arguments for `victory-soak`.
pub fn parse(argv: impl Iterator<Item = std::ffi::OsString>) -> Result<Options> {
    let default_budget = budget::Budget::default();
    let mut options = Options {
        command: Vec::new(),
        for_duration: Duration::from_secs(60),
        stall: Duration::from_secs(20),
        frozen_after: Duration::from_secs(8),
        out: PathBuf::from("soak"),
        // Opt-in: `hotpath` instruments `victory-soak` itself, not the child.
        cpu: false,
        heap: false,
        scenario: None,
        trials: None,
        seed: 1,
        leak_mib: 4096,
        shrink: 40,
        dedup: true,
        slots: default_budget.slots,
        ram: default_budget.ram,
        reserve_ram: default_budget.reserve_ram,
        max_rss: default_budget.max_rss,
        rss_clamped: None,
        vram: Some(1024),
        max_vram: None,
        profile_threads: Vec::new(),
        profile_hz: crate::profiler::DEFAULT_HZ,
        timeline: None,
        period: Duration::from_millis(250),
        period_set: false,
        watches: Vec::new(),
        stop_on: None,
        stop_after: Duration::ZERO,
        fail_fast: false,
        repeat: None,
        parallel: 1,
        baseline: None,
        disasm: true,
        break_rva: None,
        watch_write: None,
        hle_ret: None,
        patch: None,
        build: false,
        // No pictures unless asked: a screenshot costs a readback and a file,
        // and a soak that is not being looked at should not pay for either.
        screenshot: None,
        screenshot_dir: None,
        cwd: None,
        assert_picture: None,
        validate: false,
        fail_on_vuid: false,
        gpu_av: false,
        min_frames: None,
        diff: None,
        stacks_at: Vec::new(),
        frame_dump: false,
        frame_capture: None,
        pass_dump: None,
        bisect_blank: false,
        trace_dt: false,
        bisect_hidden: None,
        bisect: None,
        bisect_bad: "HEAD".to_owned(),
        bisect_gpu: false,
        bisect_world: false,
        until_frame: None,
        stop_on_world: None,
        draw_limit: None,
        dump_passes: false,
        dump_at_settled: false,
        dump_at_world: false,
        dump_at_times: Vec::new(),
        warm_from: None,
        warm_all_used: false,
        warm_auto: false,
        ab: crate::ab_sides::AbOptions::default(),
        inrun: Default::default(),
        idle_probe: Vec::new(),
        lit_threshold: crate::lit_clock::DEFAULT_PCT,
        cold_cache: false,
        max_wall: Duration::ZERO,
        blocker_of: None,
        rereport: None,
        seed_data: None,
        golden: None,
        vs: None,
        // A headless run has nothing to show a movie on, and a movie that is
        // decoding is a decoder (and a frame buffer) a soak does not need: the
        // default skips every movie, which skips the decoding and leaves Bink2
        // itself loaded and bound. `--no-skip-movie` asks for the title's own
        // behaviour, `--skip-movie 1` for the intros only.
        skip_movie: Some("all".to_owned()),
        speed: None,
        frame_step: None,
        window: false,
    };
    let mut argv = argv.peekable();
    while let Some(arg) = argv.next() {
        let arg = arg.to_string_lossy().into_owned();
        let mut value = |what: &str| -> Result<String> {
            argv.next()
                .map(|v| v.to_string_lossy().into_owned())
                .with_context(|| format!("{what} needs a value"))
        };
        let mut seconds = |what: &str| -> Result<Duration> { duration_of(what, &value(what)?) };
        match arg.as_str() {
            "--" => {
                options.command.extend(argv);
                break;
            }
            "--for" => options.for_duration = seconds("--for")?,
            "--stall" => options.stall = seconds("--stall")?,
            "--frozen-after" => options.frozen_after = seconds("--frozen-after")?,
            "--out" => options.out = PathBuf::from(value("--out")?),
            "--timeline" => options.timeline = Some(PathBuf::from(value("--timeline")?)),
            "--period" => {
                options.period = Duration::from_millis(value("--period")?.parse()?);
                options.period_set = true;
            }
            "--watch" => {
                let text = value("--watch")?;
                for part in text.split(',').filter(|p| !p.trim().is_empty()) {
                    options.watches.push(WatchSpec::parse(part)?);
                }
            }
            "--repeat" => options.repeat = Some(value("--repeat")?.parse()?),
            "--parallel" => options.parallel = value("--parallel")?.parse::<u64>()?.max(1),
            "--stop-on" => options.stop_on = Some(value("--stop-on")?),
            "--stop-after" => {
                options.stop_after = Duration::from_secs_f64(value("--stop-after")?.parse::<f64>()?.max(0.0));
            }
            "--fail-fast" => options.fail_fast = true,
            "--baseline" => options.baseline = Some(PathBuf::from(value("--baseline")?)),
            "--scenario" => options.scenario = Some(PathBuf::from(value("--scenario")?)),
            "--trials" => options.trials = Some(value("--trials")?.parse()?),
            "--seed" => options.seed = value("--seed")?.parse()?,
            "--leak" => options.leak_mib = value("--leak")?.parse()?,
            "--shrink" => options.shrink = value("--shrink")?.parse()?,
            "--dedup" => options.dedup = true,
            "--no-dedup" => options.dedup = false,
            "--slots" => options.slots = value("--slots")?.parse()?,
            "--ram" => options.ram = value("--ram")?.parse()?,
            "--reserve-ram" => options.reserve_ram = value("--reserve-ram")?.parse()?,
            "--max-rss" | "--max-pss" => options.max_rss = value("--max-rss")?.parse()?,
            "--vram" => options.vram = Some(value("--vram")?.parse()?),
            "--no-vram" => options.vram = None,
            "--profile-threads" => options.profile_threads = value("--profile-threads")?.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect(),
            "--profile-hz" => options.profile_hz = value("--profile-hz")?.trim().parse().context("--profile-hz wants Hz")?,
            "--max-vram" => options.max_vram = Some(value("--max-vram")?.trim().parse().context("--max-vram wants MiB")?),
            "--cpu" => options.cpu = true,
            "--window" => options.window = true,
            "--no-cpu" => options.cpu = false,
            "--disasm" => options.disasm = true,
            "--no-disasm" => options.disasm = false,
            "--break" => options.break_rva = Some(value("--break")?),
            "--watch-write" => options.watch_write = Some(value("--watch-write")?),
            "--hle-ret" => options.hle_ret = Some(value("--hle-ret")?),
            "--patch" => options.patch = Some(value("--patch")?),
            "--screenshot" => options.screenshot = Some(value("--screenshot")?),
            "--screenshot-dir" => options.screenshot_dir = Some(value("--screenshot-dir")?),
            "--cwd" => options.cwd = Some(PathBuf::from(value("--cwd")?)),
            "--assert-picture" => options.assert_picture = Some(value("--assert-picture")?),
            "--validate" => {
                options.validate = true;
                options.fail_on_vuid = true;
            }
            "--fail-on-vuid" => options.fail_on_vuid = true,
            "--gpu-av" => options.gpu_av = true,
            "--min-frames" => {
                let n = value("--min-frames")?;
                options.min_frames = Some(n.trim().parse().map_err(|_| {
                    anyhow::anyhow!("--min-frames wants a whole frame count, not `{n}`")
                })?);
            }
            "--diff" => options.diff = Some(value("--diff")?),
            "--frame-dump" => options.frame_dump = true,
            "--capture" => {
                let v = value("--capture")?;
                crate::frame_capture::Pick::parse(&v)?;
                options.frame_capture = Some(v);
            }
            "--pass-dump" => {
                let n = value("--pass-dump")?;
                options.pass_dump = Some(n.trim().parse().map_err(|_| {
                    anyhow::anyhow!("--pass-dump wants a whole frame number, not `{n}`")
                })?);
            }
            "--trace-dt" => options.trace_dt = true,
            "--bisect-blank" => options.bisect_blank = true,
            "--bisect-world" => options.bisect_world = true,
            "--stop-on-world" => {
                let n = value("--stop-on-world")?;
                let frames: u64 = n.trim().parse().map_err(|_| {
                    anyhow::anyhow!("--stop-on-world wants a positive frame count, not `{n}`")
                })?;
                if frames == 0 {
                    anyhow::bail!("--stop-on-world wants a positive frame count (>= 1)");
                }
                options.stop_on_world = Some(frames);
            }
            "--bisect-hidden" => {
                let spec = value("--bisect-hidden")?;
                options.bisect_hidden = Some(if spec == "default" {
                    Vec::new()
                } else {
                    spec.split(';')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect()
                });
            }
            "--bisect" => options.bisect = Some(value("--bisect")?),
            "--bisect-bad" => options.bisect_bad = value("--bisect-bad")?,
            "--bisect-gpu" => options.bisect_gpu = true,
            "--until-frame" => {
                let n = value("--until-frame")?;
                options.until_frame = Some(n.trim().parse().map_err(|_| {
                    anyhow::anyhow!("--until-frame wants a whole frame count, not `{n}`")
                })?);
            }
            "--draw-limit" => {
                let n = value("--draw-limit")?;
                options.draw_limit = Some(n.trim().parse().map_err(|_| {
                    anyhow::anyhow!("--draw-limit wants a whole draw count, not `{n}`")
                })?);
            }
            "--dump-passes" => options.dump_passes = true,
            "--dump-at" => match value("--dump-at")?.trim() {
                "settled" => options.dump_at_settled = true,
                "world" => {
                    options.dump_at_settled = true;
                    options.dump_at_world = true;
                }
                other => {
                    options.dump_at_times = other
                        .split(',')
                        .map(|s| s.trim().parse::<f64>())
                        .collect::<Result<_, _>>()
                        .map_err(|_| anyhow::anyhow!("--dump-at wants `settled` or seconds like `60,90`, not `{other}`"))?;
                }
            },
            "--warm-from" => options.warm_from = Some(PathBuf::from(value("--warm-from")?)),
            "--warm-all-used" => options.warm_all_used = true,
            "--idle-probe" => options.idle_probe = crate::idle_probe::parse_offsets(&value("--idle-probe")?).map_err(anyhow::Error::msg)?,
            "--lit-threshold" => options.lit_threshold = value("--lit-threshold")?.trim().parse().context("--lit-threshold wants a percentage")?,
            "--ab-variants" | "--ab-hashes" | "--ab-variant-block" | "--ab-switches" | "--ab-switch-block" | "--ab-switch-settle" | "--ab-from" => {
                let text = value(&arg)?;
                options.inrun.flag(&arg, &text)?;
            }
            "--ab-live" => options.ab.sides = crate::ab_sides::parse_sides(&value("--ab-live")?)?,
            "--ab-skip-warm" => options.ab.skip_warm = true,
            "--ab-allow-cold" => options.ab.allow_cold = true,
            "--ab-warm-only" => options.ab.warm_only = true,
            "--ab-passes" => options.ab.passes = true,
            "--ab-need-gib" => options.ab.need_gib = value("--ab-need-gib")?.trim().parse().context("--ab-need-gib wants whole GiB")?,
            "--ab-max-misses" => options.ab.max_misses = value("--ab-max-misses")?.trim().parse().context("--ab-max-misses wants a whole count")?,
            "--ab-ram-wait" => options.ab.ram_wait = seconds("--ab-ram-wait")?,
            "--warm-auto" => options.warm_auto = true,
            "--no-warm" => options.warm_auto = false,
            "--cold-cache" => options.cold_cache = true,
            "--max-wall" => options.max_wall = seconds("--max-wall")?,
            "--blocker-of" => options.blocker_of = Some(PathBuf::from(value("--blocker-of")?)),
            "--rereport" => options.rereport = Some(PathBuf::from(value("--rereport")?)),
            "--seed-data" => options.seed_data = Some(PathBuf::from(value("--seed-data")?)),
            "--golden" => options.golden = Some(PathBuf::from(value("--golden")?)),
            "--vs" => options.vs = Some(PathBuf::from(value("--vs")?)),
            "--stacks-at" => {
                for part in value("--stacks-at")?
                    .split(',')
                    .filter(|p| !p.trim().is_empty())
                {
                    options
                        .stacks_at
                        .push(duration_of("--stacks-at", part.trim())?);
                }
                options.stacks_at.sort();
            }
            "--skip-movie" | "--skip-bink" => options.skip_movie = Some(value("--skip-movie")?),
            "--no-skip-movie" | "--no-skip-bink" => options.skip_movie = None,
            "--speed" => {
                let text = value("--speed")?;
                let speed: f64 = text
                    .parse()
                    .with_context(|| format!("--speed wants a number, not `{text}`"))?;
                if !(speed.is_finite() && speed > 0.0 && speed <= 1000.0) {
                    anyhow::bail!("--speed wants 0 < N <= 1000, not `{text}`");
                }
                options.speed = Some(speed);
            }
            "--frame-step" => {
                let text = value("--frame-step")?;
                let ms = victory_core::frame_clock::parse_step(Some(&text)).with_context(|| {
                    format!("--frame-step wants milliseconds per present (>= 0.01), not `{text}`")
                })?;
                options.frame_step = Some(ms);
            }
            "--build" => options.build = true,
            "--heap" => options.heap = true,
            "--help" | "-h" => {
                println!(
                    "victory-soak --for SECONDS --stall SECONDS --out DIR [--repeat N] [--parallel N] \
                     [--baseline PATH] [--watch ADDR|+RVA[,...]] [--watch-write [*]ADDR|+RVA[+OFF][:LEN[:N]],...] [--cpu | --no-cpu] [--heap] \
                     [--scenario FILE] [--trials N] [--seed N] [--leak MiB] [--shrink N] \
                     [--dedup | --no-dedup] [--vram MiB | --no-vram] [--slots N] \
                     [--ram MiB] [--reserve-ram MiB] [--max-rss|--max-pss MiB] [--frozen-after SECONDS] [--period MS] \
                     [--skip-movie 1|all | --no-skip-movie] [--speed N] [--frame-step MS] [--window] [--trace-dt] \
                     [--warm-from PATH|latest] [--warm-all-used] [--warm-auto] [--cold-cache] [--max-wall SECONDS] [--blocker-of DIR] [--rereport DIR] [--shader-times LOG|DIR [--sort work|translate|compile|graphics|queue] [--top N] [--json]] [--ab-variants SIDES --ab-hashes H|@FILE [--ab-variant-block N]] [--ab-switches SIDES [--ab-switch-block N] [--ab-switch-settle N] [--ab-from S]] [--seed-data DIR] [--golden PNG] [--validate] [--vs DIR|latest] [--stop-on-world N] \
                     [--bisect GOOD [--bisect-bad REV] | --bisect-gpu | --bisect-blank | --bisect-hidden default|VAR=v;... | --bisect-world] \
                     -- COMMAND [ARGS...]"
                );
                std::process::exit(EXIT_OK);
            }
            other => anyhow::bail!("unknown argument {other}: see --help"),
        }
    }
    if options.window && options.parallel > 1 {
        anyhow::bail!(
            "--window opens a real window on the desktop: one at a time, so --parallel stays 1 (got {})",
            options.parallel
        );
    }
    let modes = usize::from(options.bisect_blank)
        + usize::from(options.bisect_hidden.is_some())
        + usize::from(options.bisect.is_some())
        + usize::from(options.bisect_gpu)
        + usize::from(options.bisect_world)
        + usize::from(!options.ab.sides.is_empty());
    if modes > 1 {
        anyhow::bail!(
            "--bisect, --bisect-gpu, --bisect-blank, --bisect-hidden and --bisect-world are separate modes"
        );
    }
    if modes > 0 && (options.repeat.is_some() || options.trials.is_some()) {
        anyhow::bail!("bisection runs one command at a time, not --repeat or --trials");
    }
    options.inrun.check(options.ab.sides.is_empty())?;
    if options.golden.is_some() && options.screenshot.is_none() {
        options.screenshot = Some("last".to_owned());
    }
    if options.command.is_empty() && options.rereport.is_none() && options.blocker_of.is_none() {
        anyhow::bail!("no command: pass `-- COMMAND [ARGS...]`");
    }
    if let Some(total) = crate::budget::total_ram() {
        let (rss, moved) = crate::budget::clamp_rss(options.max_rss, total);
        if moved {
            eprintln!(
                "WARNING: --max-rss {} MiB exceeds MemTotal - 8 GiB; clamped to {rss} MiB",
                options.max_rss
            );
            options.rss_clamped = Some((options.max_rss, rss));
            options.max_rss = rss;
        }
    }
    Ok(options)
}

/// `text` as a duration in seconds, fractions included.
pub fn duration_of(what: &str, text: &str) -> Result<Duration> {
    let secs: f64 = text
        .parse()
        .with_context(|| format!("{what} wants a number of seconds, not `{text}`"))?;
    if !(secs.is_finite() && secs >= 0.0) {
        anyhow::bail!("{what} wants a number of seconds >= 0, not `{text}`");
    }
    Ok(Duration::from_secs_f64(secs))
}

#[cfg(test)]
#[path = "cli_tests.rs"]
mod tests;
