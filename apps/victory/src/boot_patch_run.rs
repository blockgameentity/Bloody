//! Applies `victory_loader::boot_patches` to a loaded image and says what
//! became of each site.

/// Patches the title's slow boot steps (`VICTORY_BOOT_PATCHES=0` leaves
/// them as they are).
#[cfg(any(windows, target_os = "linux"))]
pub fn apply_boot_patches(base: usize, size: usize) {
    use victory_loader::boot_patches::{Patched, SITES, apply};
    // SAFETY: the image stays mapped and nothing of it has run yet.
    let done = unsafe { apply(base, size, &SITES) };
    for (site, done) in SITES.iter().zip(done) {
        let what = match done {
            Patched::Done => "applied".to_owned(),
            Patched::Off => "off (VICTORY_BOOT_PATCHES)".to_owned(),
            Patched::Differs(found) => {
                format!("left alone: not the bytes expected, they hash to {found} (another build?)")
            }
            Patched::Failed(why) => format!("left alone: {why}"),
        };
        println!("boot patch     +{:#x} {}: {what}", site.at, site.name);
    }
}

/// `VICTORY_TURN_LIMIT=0` (off by default): a fast camera turn is no longer taken for a camera cut
/// (`victory_loader::turn_limit`).
#[cfg(any(windows, target_os = "linux"))]
pub fn apply_turn_limit(base: usize, size: usize) {
    use victory_loader::turn_limit::{SITE, lift, lifted};
    if !lifted(std::env::var("VICTORY_TURN_LIMIT").ok().as_deref()) {
        return;
    }
    // SAFETY: the image stays mapped and nothing of it has run yet.
    let done = unsafe { lift(base, size) };
    println!("turn limit     +{:#x}: {done:?} (VICTORY_TURN_LIMIT=0)", SITE.at);
}

/// `VICTORY_TABLE_FILL_HOOK=0` disables it (on by default): the title's
/// descriptor-table fills tell `victory_gpu` each table's slot count and
/// fill generation, so a table is stamped over its own slots with zero WC
/// verification reads on cache hits.
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
pub fn apply_table_fill_hook(base: usize, size: usize) {
    use victory_loader::table_fill::{FILLS, hook};
    if std::env::var("VICTORY_TABLE_FILL_HOOK").as_deref() == Ok("0") {
        return;
    }
    // SAFETY: the image stays mapped and nothing of it has run yet.
    let done = unsafe { hook(base, size, &FILLS, victory_gpu::list::table_fill_note) };
    for (fill, done) in FILLS.iter().zip(done) {
        println!("table fill     +{:#x} {}: {done:?}", fill.at, fill.name);
    }
}

/// Applies `VICTORY_OUTPUT=WxH` or `VICTORY_OUTPUT_SIZE` (`native`/`4k` = native 3840x2160 1:1,
/// `1440p` = 2560x1440 1:1, `1080p` = 1920x1080 1:1, `stock` = console 1440p->4K upscaling).
/// Explicit `VICTORY_OUTPUT` always takes precedence.
#[cfg(any(windows, target_os = "linux"))]
pub fn apply_ultrawide(base: usize, size: usize, series_x: bool) -> anyhow::Result<()> {
    use victory_loader::ultrawide::{NATIVE_4K_HEAP, Output, apply, apply_native_4k, asked};

    // Explicit `VICTORY_OUTPUT=3840x2160` uses the lean 16:9 native 4K patch.
    let explicit_raw = std::env::var("VICTORY_OUTPUT").ok();
    if let Some(ref raw) = explicit_raw
        && victory_core::output::parse_size(raw) == Some((3840, 2160))
    {
        if !series_x {
            anyhow::bail!("VICTORY_OUTPUT=3840x2160 needs the Series X profile");
        }
        // SAFETY: image mapped and no title threads running yet.
        let done = unsafe { apply_native_4k(base, size) }
            .map_err(|why| anyhow::anyhow!("VICTORY_OUTPUT=3840x2160: {why}"))?;
        victory_core::output::expect_target_heap(NATIVE_4K_HEAP);
        println!(
            "output         native 4K 3840x2160 (1:1 scene, not upscaled from 1440p), {} sites patched, \
             page pool at {:#x}, render-target heap {} MiB",
            done.sites,
            done.block,
            NATIVE_4K_HEAP >> 20
        );
        return Ok(());
    }

    let asked = asked(|name| std::env::var(name).ok(), series_x).map_err(anyhow::Error::msg)?;
    if let Some(output) = asked {
        // SAFETY: the image stays mapped and nothing of it has run yet.
        let done = unsafe { apply(base, size, output) }
            .map_err(|why| anyhow::anyhow!("VICTORY_OUTPUT: {why}"))?;
        victory_core::output::expect_target_heap(output.target_heap());
        println!(
            "ultrawide      output and scene {}x{} (native, temporal pass at 1:1), {} places of the title changed, \
             our code at {:#x}, render-target heap {} MiB",
            output.width,
            output.height,
            done.sites,
            done.block,
            output.target_heap() >> 20
        );
        return Ok(());
    }

    if !series_x {
        return Ok(());
    }
    let on = |name: &str| {
        std::env::var(name)
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "off" | "false"))
    };
    if on("VICTORY_NATIVE_1440P") || on("VICTORY_RENDER_1080P") {
        return Ok(());
    }
    if std::env::var("VICTORY_NATIVE_4K")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "0" | "off" | "false"))
    {
        return Ok(());
    }

    let preset = victory_settings::SettingsStore::open_default(victory_settings::Capabilities::default())
        .ok()
        .and_then(|store| store.snapshot().value("VICTORY_OUTPUT_SIZE").map(str::to_owned))
        .or_else(|| std::env::var("VICTORY_OUTPUT_SIZE").ok())
        .unwrap_or_else(|| "native".to_owned())
        .trim()
        .to_ascii_lowercase();
    match preset.as_str() {
        "native" | "4k" | "3840x2160" | "" => {
            // SAFETY: image mapped and no title threads running yet.
            match unsafe { apply_native_4k(base, size) } {
                Ok(done) => {
                    victory_core::output::expect_target_heap(NATIVE_4K_HEAP);
                    println!(
                        "output         native 4K 3840x2160 (1:1 scene, VICTORY_OUTPUT_SIZE={preset}), {} sites patched, \
                         page pool at {:#x}, render-target heap {} MiB",
                        done.sites,
                        done.block,
                        NATIVE_4K_HEAP >> 20
                    );
                }
                Err(why) => {
                    tracing::warn!(%why, "native 4K patch skipped; running stock build output");
                }
            }
        }
        "1440p" | "2560x1440" => {
            let output = Output::parse("2560x1440").map_err(anyhow::Error::msg)?;
            // SAFETY: image mapped and no title threads running yet.
            let done = unsafe { apply(base, size, output) }
                .map_err(|why| anyhow::anyhow!("VICTORY_OUTPUT_SIZE=1440p: {why}"))?;
            victory_core::output::expect_target_heap(output.target_heap());
            println!(
                "output         native 1440p 2560x1440 (1:1 scene, VICTORY_OUTPUT_SIZE=1440p), {} sites patched",
                done.sites
            );
        }
        "1080p" | "1920x1080" => {
            let output = Output::parse("1920x1080").map_err(anyhow::Error::msg)?;
            // SAFETY: image mapped and no title threads running yet.
            let done = unsafe { apply(base, size, output) }
                .map_err(|why| anyhow::anyhow!("VICTORY_OUTPUT_SIZE=1080p: {why}"))?;
            victory_core::output::expect_target_heap(output.target_heap());
            println!(
                "output         native 1080p 1920x1080 (1:1 scene, VICTORY_OUTPUT_SIZE=1080p), {} sites patched",
                done.sites
            );
        }
        "stock" | "console" => {
            println!("output         stock Series X (2560x1440 scene upscaled to 3840x2160, VICTORY_OUTPUT_SIZE={preset})");
        }
        other => {
            tracing::warn!(preset = other, "unknown VICTORY_OUTPUT_SIZE value; keeping stock output");
        }
    }
    Ok(())
}
