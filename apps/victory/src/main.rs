//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

#[cfg(not(feature = "alloc-probe"))]
#[global_allocator]
static GLOBAL: victory_core::heap_sample::Sampling<mimalloc::MiMalloc> =
    victory_core::heap_sample::Sampling(mimalloc::MiMalloc);
#[cfg(feature = "alloc-probe")]
#[global_allocator]
static GLOBAL: victory_gpu::alloc_probe::Counting<mimalloc::MiMalloc> =
    victory_gpu::alloc_probe::Counting(mimalloc::MiMalloc);

mod args;
mod audio_ux;
mod census;
mod descriptions;
mod frames;
#[cfg(target_os = "linux")]
mod heap_arena;
#[cfg(all(test, target_os = "linux", not(feature = "alloc-probe")))]
mod heap_walk_live;
mod hud;
mod inspect;
mod keybinds_ui;
mod replay;
mod replay_ab;
mod replay_diff;
mod run;
mod ui_font;
mod ui_font_cmd;
mod ui_sprites;
mod settings_screen;
mod shader;
mod shader_find;
mod shader_names;
mod thread_roles;
mod translate;
mod sass_board;
mod shader_stats;
mod ux_context;
mod ux_polish;
mod ux_runtime;
#[cfg(test)]
mod overlay_renders;
#[allow(unexpected_cfgs)]
#[cfg(victory_pgo)]
mod pgo;
mod windowed;
// The Vulkan warm is one path on every host (the Windows D3D12 `warm` went with the host D3D12).
mod warm_compute;
mod warm_parts;
mod warm_pipelines;
mod warm_translate;
mod warm_vulkan;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// Parsed once at start: the size of its largest variant does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
        /// Print the bytes at an RVA (hex, `0x` optional) as hex and as
        /// instruction boundaries, e.g. `--disasm 0x56a1ec8:64`.
        ///
        /// The offset from RVA to file position is the image's own, from the
        /// section table, so this cannot be wrong the way a hand-computed
        /// offset can: reading a PE by arithmetic outside this program is how
        /// several hours of this project's bring-up were spent on addresses
        /// that were simply not the ones meant.
        #[arg(long, value_name = "RVA[:LEN]")]
        disasm: Option<String>,
        /// Find `.pdata` functions referencing an IAT import, export, or hex RVA;
        /// `disp:<hex>` finds a displacement or immediate (an object field).
        #[arg(long, value_name = "SYMBOL|RVA")]
        xrefs: Option<String>,
        /// Search sections for an ASCII/UTF-8 or UTF-16LE string and print its RVAs.
        #[arg(long, value_name = "TEXT")]
        find_string: Option<String>,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// Read a `VICTORY_DESCRIPTION_DUMP` folder: the distinct pipeline state
    /// blocks of one kind, which word offsets vary and with what values, or
    /// (`--words`) how chosen offsets occur together.
    Descriptions {
        dir: PathBuf,
        /// The blocks whose first word starts with these hex digits (the
        /// graphics-state block by default).
        #[arg(long, default_value = "4005d8")]
        block: String,
        /// Comma-separated byte offsets to tabulate together, e.g.
        /// `184,188,192,208`.
        #[arg(long)]
        words: Option<String>,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// SASS scoreboard from a stats run (`VICTORY_GPL=0 VICTORY_SHADER_STATS=1`).
    SassBoard(sass_board::Args),
    /// The driver's compiled-code statistics (SASS) for chosen pipelines: offline, a device but no title.
    ShaderStats(shader_stats::Args),
    /// Converts a `VICTORY_UI_FONT_CAPTURE=1` capture (`<cache>/ui-font/stream.tee`) to the
    /// title's UI movies and lists their fonts; the overlay then draws with the chosen one.
    UiFont {
        /// The capture directory (default `<cache>/ui-font`).
        dir: Option<PathBuf>,
    },
    /// The title's names for its shader containers, by the hash a run's log
    /// prints (`PLAN` §24 R2). Builds (or reuses) the table beside the shader
    /// cache, then answers for each hash given.
    ShaderNames {
        /// The title's `shaders.rpf` (default: found under the configured game
        /// folder).
        rpf: Option<PathBuf>,
        /// Hashes (16 hex digits, a prefix of one, or a `hash=` line's value)
        /// to name. None: build the table and print where it is.
        hashes: Vec<String>,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Warm the run's shader cache: a file of shader hashes (the 16
        /// hex digits a run's log names a shader by, anywhere in a line);
        /// the containers with those hashes are translated into the
        /// cache and nothing else is done. Set `VICTORY_HOST_WAVE` and
        /// `VICTORY_VIEW_LIMIT` to what the run's log says of the host.
        #[arg(long)]
        warm: Option<PathBuf>,
        /// With `--warm`: also build the pipelines a run recorded
        /// (`hot-pipelines.txt`, graphics and compute) into the Vulkan
        /// pipeline cache a run loads, on `--jobs` threads. Needs a Vulkan
        /// device; run inside the dev shell.
        #[arg(long, requires = "warm")]
        warm_pipelines: Option<PathBuf>,
        /// Prepare programs no load has bound yet: `<file>` is the warm book
        /// (`hot-pipelines.txt`), whose families come first. Translations and
        /// pipeline-library parts only, for `VICTORY_WARM_PARTS_S` (180) seconds; the next
        /// call goes on. Needs a Vulkan device and `VICTORY_PIPELINE_STORE=binary`.
        #[arg(long, conflicts_with = "warm")]
        warm_parts: Option<PathBuf>,
        /// A file that names the `hot-pipelines.txt` of earlier loads, one a line: families
        /// that gained a program often come before the others.
        #[arg(long, requires = "warm_parts")]
        warm_parts_runs: Option<PathBuf>,
        /// Print the translator build id (what a cached translation is keyed by)
        /// and exit: static, no device, no archive.
        #[arg(long)]
        translator_id: bool,
        /// Print the folder whose sources that id was taken from, and exit.
        #[arg(long)]
        translator_from: bool,
        /// Print every environment switch a cached translation is keyed by, one per
        /// line, and exit: static, no device, no archive.
        #[arg(long)]
        key_vars: bool,
    },
    /// Everything made ahead of a run, so that no run makes it mid-frame:
    /// every shader container in the title's folder translated into the
    /// shader cache, their native programs indexed for the console's
    /// pipeline descriptions, then the host pipeline of every pipeline a run
    /// recorded (`VICTORY_PIPELINE_BOOK=1`) built into the driver's cache.
    /// Once per change of the translator or the driver; stopped, it goes on
    /// where it was the next time.
    Precompile(args::Precompile),
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
    /// Run a frame captured with `VICTORY_CAPTURE=<dir>` again: rebuild its
    /// pipelines and memory on a Vulkan device and execute its command streams.
    /// `--inspect` needs no device. Through `scripts/gpu`, never bare.
    Replay(replay::Args),
    /// Open a window and present frames into it for a while: the smallest
    /// path to a picture, and what a frame-time measurement needs. Refused
    /// by name under `VICTORY_HEADLESS`, which is how a soak stays headless.
    Frames {
        /// Seconds to present for.
        #[arg(long, default_value_t = 3.0)]
        for_seconds: f64,
        /// The colour to clear to, as `r,g,b,a` in 0..1.
        #[arg(long, default_value = "0.1,0.2,0.3,1.0")]
        clear: String,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// Turns off address-space randomisation where this host allows it.
///
/// A console has one memory map, so a title that computes a size from an
/// address — "give me the rest of the space from my scratch page" — computes
/// the same size on every boot. On Linux the scratch page moves with ASLR, so
/// that size changes per run, and a title that hashes it takes a different
/// path each time: here, an `int3` in one run and a hang in the next from the
/// identical command. `VICTORY_NO_ASLR=1` fixes the layout so a bring-up loop
/// measures the title instead of the loader.
///
/// This is the process's own personality and needs no privilege; it only
/// affects this run. Best-effort: where the host refuses, the run continues
/// randomised and says so.
#[cfg(target_os = "linux")]
fn pin_layout() {
    if std::env::var_os("VICTORY_NO_ASLR").is_none() {
        return;
    }
    // SAFETY: `personality` takes an integer command and no pointers; 0x0040000
    // is ADDR_NO_RANDOMIZE, and the second argument is ignored for it.
    let previous = unsafe { libc::personality(0x004_0000) };
    if previous == -1 {
        eprintln!("VICTORY_NO_ASLR: this host refused it; the layout stays randomised");
    }
}

fn main() -> Result<()> {
    #[cfg(target_os = "linux")]
    pin_layout();
    #[allow(unexpected_cfgs)]
    #[cfg(victory_pgo)]
    pgo::start();
    // SAFETY: nothing has started a thread or loaded Vulkan yet.
    unsafe { victory_vulkan::pipeline_binary::driver_cache::turn_off_for_store() };

    victory_core::thp::init();

    // PLAN §16 P10: glibc gives each thread its own arena and the soak measured

    // 25 of them holding 1.5 GiB (PLAN §3). `VICTORY_ARENA_MAX` caps that, and

    // glibc hands an arena out on a thread's first allocation, so this has to

    // be before the title's threads exist. Unset: nothing changes.

    victory_core::limit_arenas();
    victory_core::arena::register_heap_numbers(victory_core::heap_sample::mi_numbers);
    victory_core::arena::register_heap_purge(|| {
        unsafe extern "C" {
            fn mi_collect(force: bool);
        }
        // SAFETY: `mimalloc` (`MiMalloc`) is this binary's global allocator and
        // statically links `mi_collect`. `force = true` purges unused segments
        // back to the OS immediately after large shader/cache bursts.
        unsafe {
            mi_collect(true);
        }
    });

    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if std::env::var_os("VICTORY_AUDIO_CAPTURE").is_some() {
        victory_core::logging::init("info");
        if victory_hle::modules::audio::capture::child() {
            return Ok(());
        }
    }
    let cli = Cli::parse();
    victory_core::logging::init("info");
    // Windows process tuning (docs/windows-tuning.md): EcoQoS off, timer resolution where there
    // is no high-resolution timer, large-page probe. One `tune ...` log line each; the guard
    // restores the timer resolution when `main` ends.
    #[cfg(windows)]
    let _tune = victory_windows::tune::init_process();
    victory_core::heap_sample::start_from_env();
    #[cfg(windows)]
    tracing::info!("the Rust heap arena: not used on Windows (mimalloc's own OS allocation; glibc arenas do not exist here)");
    #[cfg(target_os = "linux")]
    {
        let (status, start, len) = heap_arena::status();
        tracing::info!(status, start = format_args!("{start:#x}"), gib = len >> 30, probe = format_args!("{:#x}", heap_arena::in_use().unwrap_or(0)), "the Rust heap arena (status 4 = below the sparse window ceiling)");
    }
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
            disasm,
            xrefs,
            find_string,
        } => inspect::run(
            &file,
            imports,
            exports,
            disasm.as_deref(),
            xrefs.as_deref(),
            find_string.as_deref(),
        ),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::Descriptions { dir, block, words } => {
            descriptions::run(&dir, &block, words.as_deref())
        }
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::ShaderNames { rpf, hashes } => shader_names::run(rpf, hashes),
        Command::UiFont { dir } => ui_font_cmd::run(dir),
        Command::SassBoard(a) => std::process::exit(sass_board::run(a)?),
        Command::ShaderStats(a) => std::process::exit(shader_stats::run(a)?),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            warm,
            warm_pipelines,
            warm_parts,
            warm_parts_runs,
            translator_id,
            translator_from,
            key_vars,
        } => {
            if key_vars {
                let mut all: Vec<&str> = victory_shaders::fast_cache::key_vars().iter().chain(victory_shaders::emitter::key_vars()).copied().collect();
                all.sort_unstable();
                all.dedup();
                for v in all {
                    println!("{v}");
                }
                return Ok(());
            }
            if translator_from {
                println!("{}", victory_shaders::fast_cache::TRANSLATOR_FROM);
                return Ok(());
            }
            if translator_id {
                println!("{}", victory_shaders::fast_cache::TRANSLATOR_HASH);
                return Ok(());
            }
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_HOST_MAX_WAVE=32` (or legacy `VICTORY_HOST_WAVE=32`):
            // translate as for a GPU whose waves are at most 32 lanes.
            if let Some(n) = std::env::var("VICTORY_HOST_MAX_WAVE")
                .or_else(|_| std::env::var("VICTORY_HOST_WAVE"))
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_host_max_wave(n);
            }
            // The denormal execution modes a run on this machine's adapter declares.
            victory_vulkan::device::float_controls::state_from_adapter();
            if let Some(book) = warm_parts {
                return warm_parts::run(paths, &book, warm_parts_runs.as_deref(), jobs);
            }
            if let Some(file) = warm {
                return translate::warm(paths, &file, jobs, warm_pipelines.as_deref());
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Precompile(options) => precompile(options),
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args,
        } => {
            victory_hle::runtime::set_title_args(title_args);
            run::run(&exe, unimplemented, strict, execute, console)
        }
        Command::Config => show_config(),
        Command::Replay(args) => replay::run(&args),
        Command::Frames { for_seconds, clear } => {
            let parts: Vec<f32> = clear
                .split(',')
                .map(|part| part.trim().parse::<f32>())
                .collect::<Result<_, _>>()
                .map_err(|why| anyhow::anyhow!("--clear {clear}: {why}"))?;
            let colour: [f32; 4] = parts
                .try_into()
                .map_err(|_| anyhow::anyhow!("--clear {clear}: needs four components, r,g,b,a"))?;
            // A window when there is one to draw into, and a window-less
            // surface otherwise: a host with no display can still measure the
            // cost of a frame, and that is what `frame-time` names.
            let frames = match frames::present_for(for_seconds, colour) {
                Ok(frames) => frames,
                Err(why) if std::env::var_os("VICTORY_HEADLESS").is_none() => {
                    eprintln!("no window: {why}");
                    eprintln!("falling back to a headless surface");
                    frames::present_headless(for_seconds, colour, (1280, 720))
                        .map_err(|why| anyhow::anyhow!("frames: {why}"))?
                }
                Err(why) => return Err(anyhow::anyhow!("frames: {why}")),
            };
            println!(
                "presented     {} frames in {:.1}s ({:.1} fps) at {}x{}",
                frames.presented,
                frames.ran.as_secs_f64(),
                frames.per_second(),
                frames.size.0,
                frames.size.1
            );
            Ok(())
        }
    }
}

/// `victory precompile`: the shader cache, the native-program index and the
/// driver's pipeline cache, in that order (each step needs the one before).
fn precompile(options: args::Precompile) -> Result<()> {
    let jobs = options
        .jobs
        .or_else(|| {
            std::env::var("VICTORY_PRELOAD_JOBS")
                .ok()?
                .trim()
                .parse()
                .ok()
        })
        .filter(|&n| n > 0);
    if let Some(n) = jobs {
        println!("Precompiling on {n} threads at a time (VICTORY_PRELOAD_JOBS / --jobs).");
    }
    if options.compute_only || options.giants {
        return warm_compute::run(options.paths, &options.compute_from, jobs, options.limit, options.giants);
    }
    translate::precompile(options.paths.clone(), jobs)?;
    // The Vulkan pipelines: the recording is the same two files on every host. `--again` and
    // `--used` are the old D3D12 step's bookkeeping; the Vulkan cache is the driver's, so it
    // decides what to skip.
    let _ = (options.again, options.used, options.these);
    warm_vulkan::precompile(options.limit, jobs)?;
    warm_compute::run(options.paths, &options.compute_from, jobs, options.limit, false)
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}
