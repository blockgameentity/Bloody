//! `victory run`: prepare, map and bind a title, then run it. One path on every host (Vulkan,
//! the Linux pipeline cache, the same HLE); `run_host.rs` holds the few steps that differ.

use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[path = "boot_patch_run.rs"]
mod boot_patch_run;
#[path = "native_1440p.rs"]
#[allow(dead_code)]
mod native_1440p;
#[path = "pc_graphics.rs"]
pub(crate) mod pc_graphics;
#[path = "run_dlls.rs"]
mod run_dlls;
#[cfg(all(windows, feature = "diagnostics"))]
#[path = "run_diag.rs"]
mod run_diag;
#[path = "run_host.rs"]
mod run_host;
#[cfg(windows)]
#[path = "run_late.rs"]
mod run_late;

use run_dlls::{BuilderWatch, absent_title_dlls, title_dll};
use run_host::{BindReport, WithTitleDlls};

const SKIP_CPU_CHECK_ENV: &str = "VICTORY_SKIP_CPU_CHECK";

fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}


fn title_executable(given: &Path) -> Result<std::path::PathBuf> {
    if !given.is_dir() {
        anyhow::ensure!(
            given.exists(),
            "{} does not exist: give the title's executable, or the folder it is in",
            given.display()
        );
        return Ok(given.to_path_buf());
    }
    let mut exes: Vec<std::path::PathBuf> = std::fs::read_dir(given)
        .with_context(|| format!("listing {}", given.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")))
        .collect();
    exes.sort();
    let game = |p: &std::path::PathBuf| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().starts_with("game"))
    };
    if exes.len() > 1 && exes.iter().filter(|p| game(p)).count() == 1 {
        exes.retain(game);
    }
    match exes.as_slice() {
        [one] => Ok(one.clone()),
        [] => anyhow::bail!(
            "{} is a folder with no executable in it: give the title's executable, or the folder it is in",
            given.display()
        ),
        _ => anyhow::bail!(
            "{} is a folder with {} executables in it: give the title's own",
            given.display(),
            exes.len()
        ),
    }
}

/// Prepare, map and bind a title, then run it (`--execute`).
///
/// Windows and Linux take the same steps in the same order. The title's own DLLs come from its
/// folder, every other import from the HLE (and on Windows, unless `--strict`, the real system
/// DLLs); the host differences are `run_host`'s.
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::HleResolver;
    use victory_loader::UnimplementedPolicy;

    if execute {
        check_cpu_features()?;
    }
    run_host::before_start();
    let cfg = victory_core::Config::load()?;
    println!("data           cache {}, data {}", cfg.cache_dir.display(), cfg.data_dir.display());
    // `VICTORY_UI_FONT_CAPTURE=1`: tee the plain bytes the title's Scaleform loader reads
    // (`victory_loader::linux::tee`) into `<cache>/ui-font/stream.tee`; `victory ui-font`
    // converts. The RVA is this build's `File::Read` thunk (override: `VICTORY_TEE_RVA`).
    #[cfg(not(windows))]
    if std::env::var("VICTORY_UI_FONT_CAPTURE").as_deref() == Ok("1")
        && let Ok(dir) = cfg.cache_subdir("ui-font")
    {
        // SAFETY: still single-threaded here, before the title or any worker exists.
        unsafe {
            if std::env::var_os("VICTORY_TEE_RVA").is_none() {
                std::env::set_var("VICTORY_TEE_RVA", "6af050");
            }
            std::env::set_var("VICTORY_TEE_FILE", dir.join("stream.tee"));
        }
        let _ = std::fs::remove_file(dir.join("stream.tee"));
    }
    #[cfg(windows)]
    if std::env::var("VICTORY_UI_FONT_CAPTURE").as_deref() == Ok("1") {
        println!("ui font        VICTORY_UI_FONT_CAPTURE is Linux-only (the stream tee has no Windows half): ignored");
    }
    let found = title_executable(exe)?;
    let exe = found.as_path();
    // The title's own shader archive, indexed by native program on a thread of
    // its own: a console pipeline description hands over bare code, and this
    // is where that code's container is (`pipeline::native_index`).
    pc_graphics::apply_gates();
    if let Some(folder) = exe.parent() {
        victory_gpu::pipeline::use_shader_archive(
            folder.join("shaders.rpf"),
            cfg.cache_subdir("native-index")
                .ok()
                .map(|d| d.join("shaders.rpf.bin")),
        );
        // The same archive, by name: every hash a log, a frame dump or a
        // refusal prints is answered with the effect the title calls it
        // (`shader names`, PLAN §24 R2). Off a thread of its own, so nothing
        // in the run waits for 26,599 records to be unpacked.
        victory_shaders::names::use_archive(
            victory_shaders::names::index_path(&cfg).ok(),
            folder.join("shaders.rpf"),
        );
        if execute {
            victory_gpu::pipeline::bg_precompile::start(
                folder.join("shaders.rpf"),
                crate::windowed::requested(),
            );
        }
    }
    // Prefetch `pipeline.cache` (~277 MiB) + `compute/pipeline.cache` before
    // Vulkan device creation so disk reads overlap instance/device/PE init.
    if execute {
        victory_gpu::pipeline::vk_cache::prefetch();
        let _ = std::thread::Builder::new()
            .name("vulkan-init".into())
            .spawn(|| {
                let _ = victory_gpu::record::shared();
            });
    }
    let images = cfg.cache_subdir("images")?;
    let main_image = run_host::load_main(exe, &images)?;
    let image = main_image.image;
    // Code patches before the probes: a write puts its page's own
    // protection back, and a probe needs its page writable to re-arm.
    let size = image.info().size_of_image as usize;
    if execute {
        boot_patch_run::apply_boot_patches(image.base(), size);
        boot_patch_run::apply_turn_limit(image.base(), size);
        boot_patch_run::apply_table_fill_hook(image.base(), size);
        apply_frame_rate(image.base(), size);
        boot_patch_run::apply_ultrawide(image.base(), size, matches!(console, Console::SeriesX))?;
        run_host::write_sites(&main_image.copy_name, image.base(), size);
    }
    run_host::install_probes(image.base(), size);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(run_host::host_policy(strict));
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // `MicrosoftGame.Config` is the spelling the package ships. Asking for
    // `MicrosoftGame.config` is the same file on Windows and a missing one
    // elsewhere: the read failed and the title booted with id 0 and no storage
    // quota, which is a startup check a shipping title fails fatally. Both are
    // tried; a package can ship either.
    let manifest = ["MicrosoftGame.Config", "MicrosoftGame.config"]
        .iter()
        .find_map(|name| std::fs::read_to_string(title_dir.join(name)).ok())
        .unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    run_host::mount_drives(title_dir, &temp);
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    let dlls = run_host::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    // A DLL is only *missing* when the title must ship it, it is not in the folder, and nothing
    // serves its imports (on Linux `HostPolicy::none()` allows no pass-through, so asking the
    // policy alone would read every API set as the title's).
    let absent: Vec<String> = absent_title_dlls(&imported, &mapped, &wanted)
        .into_iter()
        .filter(|dll| !run_host::platform_provides(dll))
        .collect();
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor VIctory provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (build 1.0.2.1, at +0x2237178 during System Init) with
        // nothing saying why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }
    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the movie skipper (`VICTORY_SKIP_MOVIE`, the soak's
    // default); without it every soak sat through the intro movie in real time.
    victory_hle::modules::bink::announce();
    let with_dlls = victory_hle::modules::bink::SkipMovies { inner: &with_dlls };
    // The builder's two methods get the size-answering wrappers (`VICTORY_BVH_BUILDER=1`).
    #[cfg(target_arch = "x86_64")]
    let with_dlls = BuilderWatch(&with_dlls);
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    run_host::install_crash_handler(&cfg, &temp)?;
    #[cfg(all(windows, feature = "diagnostics"))]
    run_diag::diagnostics(&image, &cfg);
    // `LoadLibrary` of a title DLL nothing imports (the upscaler behind its FidelityFX loader):
    // mapped and bound here, as the Windows loader would.
    #[cfg(windows)]
    {
        let late = run_late::LateDlls {
            host: resolver.host.clone(),
            title_dir: title_dir.to_owned(),
            cache_dir: images,
            policy,
            // `parking_lot`: an unwind from a `DllMain` on another thread must
            // not make every later `LoadLibrary` see a poisoned lock (AGENTS.md).
            mapped: parking_lot::Mutex::new(dlls.clone()),
            lock: run_late::LoaderLock::default(),
        };
        victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
            late.load(file, show).map_err(|e| format!("{e:#}"))
        }));
    }
    if crate::windowed::requested() {
        crate::windowed::prepare();
    }
    // SAFETY: every import is bound and the image stays mapped.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    // A window unless the run is headless (`VICTORY_HEADLESS`, which `victory-soak` sets unless
    // it is given `--window`). The loop owns this thread; the title is already running on its
    // own and presents into the window as soon as it exists.
    let main = if crate::windowed::requested() {
        match crate::windowed::host(main) {
            crate::windowed::Hosted::Done(result) => return finish(result),
            crate::windowed::Hosted::Closed => {
                victory_gpu::pipeline::bg_precompile::stop();
                victory_gpu::pipeline::boot_warm::flush();
                println!("window closed: the title is stopped");
                std::process::exit(0);
            }
            // No display, or the window would not open: the title carries on
            // headless, which is what it was doing until now.
            crate::windowed::Hosted::Unavailable(main, why) => {
                eprintln!("no window ({why}): running headless");
                main
            }
        }
    } else {
        main
    };
    finish(main.join())
}

/// The title's end: its exit code, or the failure that stopped it.
fn finish(joined: std::thread::Result<Result<u32>>) -> Result<()> {
    victory_gpu::pipeline::bg_precompile::stop();
    victory_gpu::pipeline::boot_warm::flush();
    let code = joined.map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

#[cfg(not(windows))]
fn cached_exe_hash(exe: &Path, bytes: &[u8], images: &Path) -> victory_core::hash::Hash {
    let stamp = std::fs::metadata(exe).ok().and_then(|m| {
        let dur = m
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        Some((m.len(), dur.as_secs(), dur.subsec_nanos()))
    });
    let cache = images.join("exe-hash.bin");
    if let Some((len, secs, nanos)) = stamp
        && let Ok(raw) = std::fs::read(&cache)
        && raw.len() == 36
    {
        let c_len = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        let c_secs = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let c_nanos = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        if (c_len, c_secs, c_nanos) == (len, secs, nanos) {
            let hash_bytes: [u8; 16] = raw[20..36].try_into().unwrap();
            return victory_core::hash::Hash::from_bytes(hash_bytes);
        }
    }
    let hash = victory_core::hash::hash(bytes);
    if let Some((len, secs, nanos)) = stamp {
        let mut out = [0u8; 36];
        out[0..8].copy_from_slice(&len.to_le_bytes());
        out[8..16].copy_from_slice(&secs.to_le_bytes());
        out[16..20].copy_from_slice(&nanos.to_le_bytes());
        out[20..36].copy_from_slice(hash.as_bytes());
        let _ = std::fs::write(&cache, out);
    }
    hash
}

/// Bytes as lower-case hex.
fn hex_str(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

type PatchBytes = (u32, Vec<u8>, Vec<u8>);

fn collect_title_patches(
    build: Option<&victory_game::KnownBuild>,
    own_upscaler: bool,
) -> Result<(Vec<PatchBytes>, Vec<String>)> {
    let mut patches = Vec::new();
    let mut names = Vec::new();
    if !own_upscaler && build.is_some_and(|b| !b.patches.is_empty()) {
        println!(
            "title patch    none: the title's FidelityFX path is asked for, its choice of upscaler is left to it"
        );
    } else if std::env::var("VICTORY_TITLE_PATCHES").as_deref() != Ok("0") {
        for p in build.map_or(&[][..], |b| b.patches) {
            patches.push((p.rva, p.expect.to_vec(), p.write.to_vec()));
            names.push(p.name.to_owned());
        }
    }
    let spec = std::env::var("VICTORY_TITLE_PATCH").unwrap_or_default();
    for one in spec.split(',').filter(|p| !p.trim().is_empty()) {
        let parts: Vec<&str> = one.split(':').collect();
        anyhow::ensure!(
            parts.len() == 3,
            "VICTORY_TITLE_PATCH entry is not <rva>:<old>:<new>: {one}"
        );
        let rva = u32::from_str_radix(parts[0].trim().trim_start_matches("0x"), 16)?;
        patches.push((rva, from_hex(parts[1])?, from_hex(parts[2])?));
        names.push("VICTORY_TITLE_PATCH".to_owned());
    }
    Ok((patches, names))
}

/// Patches the title's internal frame-rate setting reads so its own limiter
/// matches our frame clock (uncapped by default; `VICTORY_FRAME_INTERVAL_MS=title`
/// or `VICTORY_TITLE_FPS=off` leaves the title's 30 fps setting untouched).
#[cfg(any(windows, target_os = "linux"))]
fn apply_frame_rate(base: usize, size: usize) {
    use victory_loader::frame_rate::{
        Patched, SITES, apply, asked_interval_ms, asked_interval_us, title_interval_us, title_rate,
    };
    if std::env::var("VICTORY_FRAME_INTERVAL_MS")
        .is_ok_and(|s| s.trim().eq_ignore_ascii_case("title"))
    {
        println!("frame rate: following the title's own rate (VICTORY_FRAME_INTERVAL_MS=title)");
        return;
    }
    let (ms, from) = asked_interval_ms()
        .map(|ms| (ms, "VICTORY_FRAME_INTERVAL_MS"))
        .or_else(|| asked_interval_us().map(|us| (us as f64 / 1000.0, "VICTORY_FRAME_INTERVAL_US")))
        .unwrap_or((0.0, "default uncapped"));
    let asked = std::env::var("VICTORY_TITLE_FPS").ok();
    match title_rate(ms, asked.as_deref()) {
        Some(rate) => {
            // SAFETY: the image stays mapped and nothing of it has run yet.
            let done = unsafe { apply(base, size, rate, &SITES) };
            let patched = done.iter().filter(|d| **d == Patched::Done).count();
            println!(
                "frame rate: our clock {ms} ms ({from}); the title's rate {rate} ({patched} of {} reads of its setting patched; it asks for {} us at 60 Hz)",
                SITES.len(),
                title_interval_us(rate, false)
            );
        }
        None => println!(
            "frame rate: our clock {ms} ms ({from}); the title's own rate (30) left as it is"
        ),
    }
}

/// Bytes from hex digits.
fn from_hex(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    anyhow::ensure!(s.len().is_multiple_of(2), "odd hex length: {s}");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(anyhow::Error::from))
        .collect()
}
#[cfg(test)]
#[path = "patch_ranges_tests.rs"]
mod patch_ranges_tests;
#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }
}
