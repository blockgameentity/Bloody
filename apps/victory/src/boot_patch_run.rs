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

/// `VICTORY_OUTPUT=3440x1440` (off by default): the title renders and shows its picture at that size
/// (`docs/ultrawide.md`). A size or a build it cannot serve ends the run: a stock 16:9 run in its
/// place would look like a broken one.
#[cfg(any(windows, target_os = "linux"))]
pub fn apply_ultrawide(base: usize, size: usize, series_x: bool) -> anyhow::Result<()> {
    use victory_loader::ultrawide::{apply, asked};
    let asked = asked(|name| std::env::var(name).ok(), series_x).map_err(anyhow::Error::msg)?;
    let Some(output) = asked else {
        return Ok(());
    };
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
    Ok(())
}
