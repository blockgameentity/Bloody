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
mod translate;
mod sass_board;
mod ux_context;
mod ux_polish;
mod ux_runtime;
mod windowed;
// The Vulkan half of precompile: every host but Windows, which builds D3D12.
#[cfg(windows)]
mod warm;
#[cfg(not(windows))]
mod warm_compute;
mod warm_pipelines;
mod warm_translate;
#[cfg(not(windows))]
mod warm_vulkan;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// The Direct3D 12 runtime this program asks Windows for: Microsoft's D3D12
/// Agility SDK 1.614, from `D3D12\D3D12Core.dll` beside victory.exe where it
/// is there (exported by build.rs). Windows uses it only where its own is
/// older: Windows 10's stops at shader model 6.5, and the translated shaders
/// are 6.6 (`victory play` fetches it there; 2026-11-27, an RTX 3060 on
/// Windows 10 22H2 had every pipeline refused). Without the folder, nothing changes.
///
/// A `D3D12Core.dll` there of another version (other forks' guides put 1.618
/// or 1.620 there) made Windows refuse Direct3D 12 altogether, "the D3D12 SDK
/// version configuration of the host exe is invalid" (0x887E0003; 2026-11-27,
/// an RTX 5080 and an RTX 3080 Ti on Windows 11): [`match_d3d12_core`] asks
/// for the version of the file that is there, before Direct3D 12 is loaded.
///
/// Without the folder, it asks for [`os_runtime`]: Windows' own runtime,
/// whatever its version. Asking for 614 there made a Windows 11 whose own
/// runtime is older (22H2, build 22623, 11-27) look for 1.614 in the missing
/// folder and refuse Direct3D 12 the same way (0x887E0003; releases before
/// v2026.11.27.2, which asked for nothing, ran there).
/// Windows reads it when `d3d12.dll` is loaded, so build.rs has that load
/// wait for the first use: imported the usual way, it was loaded before
/// `main`, and v2026.11.27.4 and .5 asked for 614 whatever was set here.
/// (An atomic: the same bytes as a `u32`, in memory that can be written.)
#[cfg(windows)]
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static D3D12SDKVersion: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(614);

/// The Agility SDK version of a `D3D12Core.dll` (its file version is
/// `1.<sdk>.<patch>.0`, e.g. 1.614.1.0): from the file's VS_FIXEDFILEINFO.
fn agility_version(dll: &[u8]) -> Option<u32> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let most = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let (major, minor) = (most >> 16, most & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

/// The `D3D12SDKVersion` a `D3D12Core.dll` exports: Windows' own in
/// System32 says which version it is (616 on Windows 11 25H2), as Microsoft's do.
fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(dll.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(dll.get(at..at + 4)?.try_into().ok()?));
    let pe = u32_at(0x3c)? as usize;
    (dll.get(pe..pe + 4)? == b"PE\0\0").then_some(())?;
    let sections = usize::from(u16_at(pe + 6)?);
    let optional = pe + 24;
    let table = optional + usize::from(u16_at(pe + 20)?);
    // PE32+ only: the export directory is the first data directory, at 112.
    (u16_at(optional)? == 0x20b).then_some(())?;
    let offset = |rva: u32| -> Option<usize> {
        (0..sections).find_map(|i| {
            let s = table + i * 40;
            let (size, va, raw_size, raw) = (
                u32_at(s + 8)?,
                u32_at(s + 12)?,
                u32_at(s + 16)?,
                u32_at(s + 20)?,
            );
            (va <= rva && rva < va + size.max(raw_size)).then(|| (rva - va + raw) as usize)
        })
    };
    let exports = offset(u32_at(optional + 112)?)?;
    // NumberOfNames, AddressOfFunctions, AddressOfNames, AddressOfNameOrdinals
    let count = u32_at(exports + 24)? as usize;
    let functions_at = offset(u32_at(exports + 28)?)?;
    let names_at = offset(u32_at(exports + 32)?)?;
    let ordinals_at = offset(u32_at(exports + 36)?)?;
    (0..count).find_map(|i| {
        let name = offset(u32_at(names_at + 4 * i)?)?;
        if dll.get(name..name + 16)? != b"D3D12SDKVersion\0" {
            return None;
        }
        let ordinal = usize::from(u16_at(ordinals_at + 2 * i)?);
        u32_at(offset(u32_at(functions_at + 4 * ordinal)?)?)
    })
}

/// The version asked for where no `D3D12\D3D12Core.dll` is beside this
/// program: Windows' own runtime's (from System32's `D3D12Core.dll`), so
/// Windows keeps it, at most 614, the version the exe is tested with.
///
/// It was 4 (the first Agility SDK's) in v2026.11.27.5, but Windows then
/// turned off what came after it: once Direct3D 12 read the version set
/// here, frames held at 14 fps with a white window (Windows 11 25H2,
/// whose own is 616; muted runs, 2026-11-27). Where the file is missing or
/// unreadable (Windows older than 10 2004 reads no `D3D12SDKVersion`), 4.
#[cfg(windows)]
fn os_runtime() -> u32 {
    let system = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| r"C:\Windows".into());
    std::fs::read(system.join("System32").join("D3D12Core.dll"))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        .map_or(4, |v| v.min(614))
}

/// Windows' build number (19045 is Windows 10 22H2, 22000 and up Windows
/// 11), from `RtlGetVersion`, which no compatibility shim changes.
/// `VICTORY_WINDOWS_BUILD` stands in for it (to try Windows 10's path).
#[cfg(windows)]
pub(crate) fn windows_build() -> Option<u32> {
    if let Some(build) = std::env::var("VICTORY_WINDOWS_BUILD")
        .ok()
        .and_then(|v| v.trim().parse().ok())
    {
        return Some(build);
    }
    #[repr(C)]
    struct OsVersionInfo {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        service_pack: [u16; 128],
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(info: *mut OsVersionInfo) -> i32;
    }
    let mut info = OsVersionInfo {
        size: size_of::<OsVersionInfo>() as u32,
        major: 0,
        minor: 0,
        build: 0,
        platform: 0,
        service_pack: [0; 128],
    };
    // SAFETY: `info` is an OSVERSIONINFOW with its size set, as RtlGetVersion takes.
    (unsafe { RtlGetVersion(&mut info) } == 0).then_some(info.build)
}

/// Whether this runs under Wine (Proton included): its ntdll exports
/// `wine_get_version`. Wine reports Windows 10 by default, but its Direct3D
/// 12 is vkd3d-proton, not Microsoft's.
#[cfg(windows)]
pub(crate) fn on_wine() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut core::ffi::c_void;
        fn GetProcAddress(
            module: *mut core::ffi::c_void,
            name: *const u8,
        ) -> *const core::ffi::c_void;
    }
    let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: both names end in NUL; ntdll is loaded in every process.
    unsafe {
        let module = GetModuleHandleW(ntdll.as_ptr());
        !module.is_null() && !GetProcAddress(module, c"wine_get_version".as_ptr().cast()).is_null()
    }
}

/// Asks Windows for the Agility SDK version of the `D3D12\D3D12Core.dll`
/// beside this program, or for its own runtime where there is none. First
/// thing in `main`, and again after `victory play` fetched the file: Windows
/// reads `D3D12SDKVersion` when Direct3D 12 is first used.
#[cfg(windows)]
pub(crate) fn match_d3d12_core() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(core) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("D3D12").join("D3D12Core.dll")))
    else {
        return;
    };
    let Ok(bytes) = std::fs::read(&core) else {
        D3D12SDKVersion.store(os_runtime(), Relaxed);
        return;
    };
    match agility_version(&bytes) {
        Some(v) => {
            if v != 614 {
                println!(
                    "{} is the D3D12 Agility SDK 1.{v}: asking Windows for that version.",
                    core.display()
                );
            }
            D3D12SDKVersion.store(v, Relaxed);
        }
        None => {
            D3D12SDKVersion.store(os_runtime(), Relaxed);
            println!(
                "{} is not a D3D12 Agility SDK runtime Windows can use: Windows' own is used.",
                core.display()
            );
        }
    }
}

/// `D3D12SDKPath`'s value: a pointer to a C string.
#[cfg(windows)]
#[repr(transparent)]
pub struct SdkPath(*const std::ffi::c_char);
// SAFETY: it points at a string literal, never written.
#[cfg(windows)]
unsafe impl Sync for SdkPath {}

/// Where `D3D12Core.dll` is, from victory.exe's folder.
#[cfg(windows)]
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr());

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
        /// Print the translator build id (what a cached translation is keyed by)
        /// and exit: static, no device, no archive.
        #[arg(long)]
        translator_id: bool,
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

    // PLAN §16 P10: glibc gives each thread its own arena and the soak measured

    // 25 of them holding 1.5 GiB (PLAN §3). `VICTORY_ARENA_MAX` caps that, and

    // glibc hands an arena out on a thread's first allocation, so this has to

    // be before the title's threads exist. Unset: nothing changes.

    victory_core::limit_arenas();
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

    #[cfg(windows)]
    match_d3d12_core();
    // Before anything else can take the address space it needs.
    #[cfg(windows)]
    victory_hle::reserve_upload_space();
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
    victory_core::heap_sample::start_from_env();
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
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            warm,
            warm_pipelines,
            translator_id,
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
    // The D3D12 pipeline step runs its batches in processes of their own,
    // started as `precompile --these <numbers>`.
    #[cfg(windows)]
    if options.these.is_some() {
        return warm::run(
            options.jobs,
            options.limit,
            options.again,
            options.used,
            options.these,
        );
    }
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
    #[cfg(not(windows))]
    if options.compute_only || options.giants {
        return warm_compute::run(options.paths, &options.compute_from, jobs, options.limit, options.giants);
    }
    translate::precompile(options.paths.clone(), jobs)?;
    #[cfg(windows)]
    {
        warm::run(jobs, options.limit, options.again, options.used, None)?;
        warm::into_library(jobs)
    }
    // Every other host builds the *Vulkan* pipelines: the recording is the
    // same two files a Windows run writes. `--again` and `--used` are the
    // D3D12 step's bookkeeping; the Vulkan cache is the driver's, so it
    // decides what to skip.
    #[cfg(not(windows))]
    {
        let _ = (options.again, options.used, options.these);
        warm_vulkan::precompile(options.limit, jobs)?;
        warm_compute::run(options.paths, &options.compute_from, jobs, options.limit, false)
    }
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

#[cfg(test)]
mod tests {
    /// Real Windows is not Wine, so the Direct3D 12 check still runs here.
    /// (A host that is not Windows has no `on_wine` to ask: the Direct3D 12
    /// check is Windows-only, so neither is the question.)
    #[cfg(windows)]
    #[test]
    fn windows_is_not_wine() {
        assert!(!super::on_wine());
    }

    /// A D3D12Core.dll's VS_FIXEDFILEINFO: signature, structure version, then
    /// the file version's high and low words (1.620.2.0 here).
    fn core_bytes(major: u32, minor: u32) -> Vec<u8> {
        let mut b = vec![0u8; 40];
        for w in [0xFEEF_04BD_u32, 0x0001_0000, (major << 16) | minor, 2 << 16] {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b.extend_from_slice(&[0u8; 16]);
        b
    }

    #[test]
    fn agility_versions_are_read_from_the_file() {
        assert_eq!(super::agility_version(&core_bytes(1, 620)), Some(620));
        assert_eq!(super::agility_version(&core_bytes(1, 614)), Some(614));
        // Windows' own D3D12Core.dll (10.0.x) and files without the structure are not one.
        assert_eq!(super::agility_version(&core_bytes(10, 0)), None);
        assert_eq!(super::agility_version(&[0u8; 64]), None);
        assert_eq!(super::agility_version(&core_bytes(1, 620)[..48]), None);
    }

    #[cfg(windows)]
    #[test]
    fn windows_own_runtime_tells_its_version() {
        let system = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap();
        if let Ok(dll) = std::fs::read(system.join("System32").join("D3D12Core.dll")) {
            let v = super::exported_sdk_version(&dll)
                .expect("System32's D3D12Core.dll exports D3D12SDKVersion");
            // Older Windows runtimes may export versions below 4.
            assert_eq!(super::os_runtime(), v.min(614));
        }
        assert_eq!(super::exported_sdk_version(&[0u8; 64]), None);
        assert_eq!(super::exported_sdk_version(b"MZ"), None);
    }
}
