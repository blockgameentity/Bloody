//! The few steps of a run that differ by host: how the image is mapped, which probes and crash
//! handler are installed, how the package drives are mounted. Everything else is `run.rs`, one
//! path for both: Vulkan, the Linux pipeline cache, the same HLE.

use std::path::Path;

use anyhow::Result;

#[cfg(not(windows))]
pub(super) use victory_loader::{BindReport, LoadedImage, WithTitleDlls, load_title_dlls};
#[cfg(windows)]
pub(super) use victory_windows::{BindReport, LoadedImage, WithTitleDlls, load_title_dlls};

/// The mapped main image, and the name of the patched copy it was mapped from (Windows maps a
/// copy written to the image cache; Linux maps the file itself and leaves this empty).
pub(super) struct Main {
    pub image: LoadedImage,
    pub copy_name: String,
}

fn print_build(hash: &str) -> Option<&'static victory_game::KnownBuild> {
    let build = victory_game::identify(hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }
    build
}

fn print_patches(patches: &[(u32, Vec<u8>, Vec<u8>)], names: Vec<String>) {
    for ((rva, old, new), name) in patches.iter().zip(names) {
        println!(
            "title patch    +{rva:#x} {name}: {} -> {}",
            super::hex_str(old),
            super::hex_str(new)
        );
    }
}

/// The PC graphics settings' title-code patches (`VICTORY_RAYTRACING=off`, the shadow/reflection
/// cap, LOD), read from the original image and added to the build's list, so both hosts apply
/// the one definition with the same old-bytes check (`pc_graphics::title_patches`).
fn with_pc_graphics(
    patches: &mut Vec<(u32, Vec<u8>, Vec<u8>)>,
    names: &mut Vec<String>,
    hash: &str,
    original: &[u8],
    info: &victory_pe::ImageInfo,
) {
    let cfg = super::pc_graphics::PcGraphicsConfig::load();
    for p in super::pc_graphics::title_patches(hash, original, info, cfg) {
        patches.push((p.rva, p.old, p.new));
        names.push(format!("pc_graphics {}", p.name));
    }
}

/// Windows: prepare a copy of the image (a DLL without entry point, imports or TLS callbacks),
/// patch it, write it under `images` and let the Windows loader map it.
#[cfg(windows)]
pub(super) fn load_main(exe: &Path, images: &Path) -> Result<Main> {
    use anyhow::Context;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let mut prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = print_build(&hash);
    let (mut patches, mut names) = super::collect_title_patches(build, true)?;
    with_pc_graphics(&mut patches, &mut names, &hash, &original, &prepared.info);
    if !patches.is_empty() {
        prepared.patch(&patches)?;
        print_patches(&patches, names);
    }
    let image = victory_windows::load(&prepared, images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes and their patched
    // copy are not held for the whole run (two blocks of 114.7 MB each).
    let copy_name = prepared.file_name();
    Ok(Main { image, copy_name })
}

/// Linux: map the file, hash it (cached by size and mtime) and map it again with the patches.
#[cfg(not(windows))]
pub(super) fn load_main(exe: &Path, images: &Path) -> Result<Main> {
    let mapped = victory_loader::linux::image::map_file(exe)?;
    let hash = super::cached_exe_hash(exe, &mapped, images).to_hex();
    let build = print_build(&hash);
    let (mut patches, mut names) = super::collect_title_patches(build, true)?;
    let info = victory_pe::ImageInfo::parse(&mapped)?;
    with_pc_graphics(&mut patches, &mut names, &hash, &mapped, &info);
    let image = victory_loader::linux::image::load_with_patches(&mapped, info, exe, &patches)?;
    print_patches(&patches, names);
    Ok(Main {
        image,
        copy_name: String::new(),
    })
}

/// `--break`, `--watch-write` (and on Linux the UI font tee): after the code patches, because a
/// write leaves its page R+X and a probe needs its page writable to re-arm.
pub(super) fn install_probes(base: usize, size: usize) {
    #[cfg(windows)]
    {
        victory_windows::probes::install(base, size);
        victory_windows::watchpoints::install(base, size);
        println!(
            "probes         --break / --watch-write installed (Windows: vectored handler + debug registers)"
        );
    }
    #[cfg(not(windows))]
    {
        victory_loader::linux::probes::install(base, size);
        victory_loader::linux::tee::install(base, size);
        victory_loader::linux::watchpoints::install(base, size);
    }
}

/// `VICTORY_WRITE_SITES` (Windows only: the Linux half has `--watch-write`).
pub(super) fn write_sites(copy_name: &str, base: usize, size: usize) {
    #[cfg(windows)]
    // SAFETY: the image stays mapped, and nothing of it has run yet.
    unsafe {
        victory_windows::write_sites::apply_asked(copy_name, base, size)
    };
    #[cfg(not(windows))]
    let _ = (copy_name, base, size);
}

/// The fault handler: from here on the title's own code runs, and a fault in it has to become a
/// report rather than a bare signal or a Windows error box.
pub(super) fn install_crash_handler(cfg: &victory_core::Config, temp: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        victory_windows::report_crashes();
        victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
        victory_hle::runtime::use_console_timers();
    }
    #[cfg(not(windows))]
    {
        let _ = temp;
        victory_loader::linux::seh::report_crashes();
        let temp = cfg.data_subdir(&format!("{:08X}/temp", 0))?;
        victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    }
    #[cfg(windows)]
    let _ = cfg;
    Ok(())
}

/// The console's fixed drives: the package as `G:`, temporary files `T:`.
pub(super) fn mount_drives(title_dir: &Path, temp: &Path) {
    #[cfg(windows)]
    {
        victory_hle::modules::files::mount_at('G', title_dir);
        victory_hle::modules::files::mount_at('T', temp);
    }
    // The drive model is portable (`victory_hle::volumes`): without this the shims hand the host
    // the title's own spelling (`G:\appdata0.rpf`) as a literal file name and the title stops on
    // its first startup check (the `int3` at +0x2237178).
    #[cfg(not(windows))]
    {
        victory_hle::volumes::mount_at('G', title_dir);
        victory_hle::volumes::mount_at('T', temp);
    }
}

/// Windows passes imports the runtime does not serve through to the real `System32` unless
/// `--strict`; Linux has none, so every other DLL comes from the title's own folder.
pub(super) fn host_policy(strict: bool) -> victory_hle::HostPolicy {
    #[cfg(windows)]
    if !strict {
        return victory_hle::HostPolicy::default();
    }
    let _ = strict;
    victory_hle::HostPolicy::none()
}

/// Whether a missing DLL is one the platform provides (no `System32` to ask on Linux).
pub(super) fn platform_provides(dll: &str) -> bool {
    #[cfg(windows)]
    {
        let _ = dll;
        false
    }
    #[cfg(not(windows))]
    {
        victory_hle::registry().iter().any(|m| m.serves(dll)) || super::run_dlls::system_dll(dll)
    }
}

/// Windows: a title that relaunched itself needs the old process gone first.
pub(super) fn before_start() {
    #[cfg(windows)]
    victory_hle::modules::lifecycle::wait_for_previous();
}
