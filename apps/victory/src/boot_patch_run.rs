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
